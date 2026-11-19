"""Stochastic v2 trajectory qualification without importing Isaac Sim."""

import ast
import json
from types import SimpleNamespace

import pytest
import torch

from quadcopter_waypoint.landing_v2.backends.isaac import DeckDriver
from quadcopter_waypoint.landing_v2.contracts import KinematicState, OBS_SCHEMA, SensorPacket, VehicleModel
from quadcopter_waypoint.landing_v2.geometry import contact_state
from quadcopter_waypoint.landing_v2.motion import CONFIG_ROOT, DeckTrajectory
from quadcopter_waypoint.landing_v2 import sea_deck_motion as motion
from quadcopter_waypoint.utils.sea_state_profiles import load_sea_state_profiles
from quadcopter_waypoint.landing_v2.observation import ControlMemory, ObservationEncoder, ObservationProvider
from quadcopter_waypoint.utils.physical_deck_attitude_math import (
    quat_apply,
    quat_apply_inverse,
    quat_from_euler_xyz,
    world_angular_velocity_from_quat_delta,
)

SEED = 62000
DTYPE = torch.float64
IDS = torch.tensor([0])


def make_trajectory(direction, *, seeds=(SEED,), origin=None):
    """Build one or more independent rows from JSON-round-tripped waves and return them."""
    config = motion.nominal_sea_state_config()
    waves = {seed: json.loads(json.dumps(motion.make_wave(seed, config))) for seed in seeds}
    trajectory = motion.make_trajectory(
        len(seeds), "cpu", motion.SEA_DECK_PROFILES[direction], sea_waves=waves, sea_config=config
    )
    if origin is None:
        origin = torch.zeros(len(seeds), 3, dtype=DTYPE)
    trajectory.reset(torch.arange(len(seeds)), seeds, origin)
    return trajectory


def test_frozen_waves_and_directional_scaling():
    """Validate wave identity, nominal limits and independent per-axis historical scaling."""
    config = motion.nominal_sea_state_config()
    wave = motion.make_wave(SEED, config)
    assert wave == motion.make_wave(SEED, config)
    assert wave != motion.make_wave(SEED + 1, config)
    assert len(wave["omega_rad_s"]) == len(wave["amplitudes_m"]) == len(wave["phases_rad"]) == 24
    assert (sum(a * a for a in wave["amplitudes_m"]) / 2) ** 0.5 == pytest.approx(wave["hs_m"] / 4)
    assert 0.18 <= wave["hs_m"] <= 0.30
    assert 3.8 <= wave["tp_s"] <= 5.8
    assert 2.5 <= wave["gamma"] <= 4.0

    statistics = [make_trajectory(angle, seeds=(SEED + 1,)).statistics() for angle in (0, 45, 90)]
    assert statistics[0]["dofs"]["heave"] == statistics[1]["dofs"]["heave"] == statistics[2]["dofs"]["heave"]
    assert statistics[0]["dofs"]["heave"]["scale_factor"] < 1
    assert statistics[0]["dofs"]["roll"]["unscaled"]["component_bound"] == 0
    assert statistics[2]["dofs"]["pitch"]["unscaled"]["component_bound"] < 1e-15
    assert statistics[1]["dofs"]["roll"]["unscaled"]["component_bound"] > 0
    assert statistics[1]["dofs"]["pitch"]["unscaled"]["component_bound"] > 0
    for scene in statistics:
        for response in scene["dofs"].values():
            raw = response["unscaled"]["component_bound"]
            assert response["scale_factor"] == pytest.approx(min(1.0, response["envelope"] / raw) if raw else 1.0)
            assert response["scaled"]["component_bound"] == pytest.approx(raw * response["scale_factor"])
            assert response["scaled"]["max_abs_value"] <= response["envelope"] + 1e-15
        assert 0.04 < scene["clearance_lower_bound_m"] <= scene["ground_clearance_min_m"]
        assert scene["max_sampled_com_step_m"] < 0.006
        assert scene["max_sampled_angle_step_rad"] < 0.006


def test_nominal_configuration_matches_historical_profile_and_task_defaults():
    """Check defaults by source inspection because loading the historical task requires Kit."""
    task_dir = CONFIG_ROOT.parents[1] / "source/quadcopter_waypoint/quadcopter_waypoint/tasks/direct"
    task = task_dir / "quadrotor_ship_landing_sea_state/quadrotor_ship_landing_sea_state_env.py"
    tree = ast.parse(task.read_text())
    cfg = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name.endswith("EnvCfg"))
    source_defaults = {
        assignment.targets[0].id: ast.literal_eval(assignment.value)
        for assignment in cfg.body
        if isinstance(assignment, ast.Assign)
        and isinstance(assignment.targets[0], ast.Name)
        and assignment.targets[0].id.startswith("sea_state_")
        and assignment.targets[0].id != "sea_state_benchmark_profile"
    }
    nominal = load_sea_state_profiles(motion.SEA_STATE_PROFILE_PATH)["nominal_stochastic"]["env"]
    assert motion.nominal_sea_state_config() == {
        "source_profile": "nominal_stochastic",
        "env": source_defaults | nominal,
    }


def test_motion_profile_dispatch_preserves_legacy_and_rejects_missing_or_wrong_waves():
    """Check that historical profile stays on its class and new resets require declared waves."""
    assert type(motion.make_trajectory(1, "cpu", "combined_centered_h090")) is DeckTrajectory
    profile = motion.SEA_DECK_PROFILES[45]
    config = motion.nominal_sea_state_config()
    with pytest.raises(ValueError, match="frozen wave"):
        motion.make_trajectory(1, "cpu", profile)
    wave = motion.make_wave(SEED, config)
    trajectory = motion.make_trajectory(
        1, "cpu", profile, sea_waves={SEED + 1: wave}, sea_config=config
    )
    with pytest.raises(ValueError, match="frozen wave"):
        trajectory.reset(IDS, [SEED + 1], torch.zeros(1, 3))


def test_analytic_twist_matches_pose_and_world_transformed_contact_points():
    """Reject Euler rates as world angular rates and separate physical velocity from rotating e-dot."""
    trajectory = make_trajectory(45)
    model = VehicleModel(r_dc_m=(0.04, -0.03, 0.0))
    body_origin = torch.tensor([[-0.62, -0.08, 0.81]], dtype=DTYPE)
    body_v = torch.tensor([[0.13, -0.03, -0.08]], dtype=DTYPE)
    roll_rate = torch.tensor([0.4], dtype=DTYPE)
    zeros = torch.zeros(1, dtype=DTYPE)
    driver = object.__new__(DeckDriver)

    def states(t):
        """Evaluate independently prescribed vehicle motion and convert the deck COM to top-centre."""
        time = torch.tensor([t], dtype=DTYPE)
        pose, twist = trajectory.sample(time)
        # Read through the actual driver; only the raw PhysX view is substituted.
        driver.view = SimpleNamespace(
            get_transforms=lambda: pose[:, [0, 1, 2, 4, 5, 6, 3]],
            get_velocities=lambda: twist,
        )
        deck = driver.read_state()
        body = KinematicState(
            body_origin + body_v * t,
            quat_from_euler_xyz(roll_rate * t, zeros, zeros),
            body_v,
            torch.stack((roll_rate, zeros, zeros), dim=-1),
        )
        return pose, twist, body, deck

    t, delta = 4.0, 1e-5
    p0, twist, body, deck = states(t)
    assert abs(twist[0, 5]) > 1e-5
    before = states(t - delta)
    after = states(t + delta)
    torch.testing.assert_close((after[0][:, :3] - before[0][:, :3]) / (2 * delta), twist[:, :3])
    torch.testing.assert_close(
        world_angular_velocity_from_quat_delta(before[0][:, 3:], after[0][:, 3:], 2 * delta),
        twist[:, 3:],
        rtol=0, atol=1e-9,
    )

    c = contact_state(body, deck, model)
    torch.testing.assert_close(c.p_c_w, p0[:, :3] + quat_apply(deck.q_w, p0.new_tensor([[0.04, -0.03, 0.02]])))
    c_before = contact_state(*before[2:], model)
    c_after = contact_state(*after[2:], model)
    for p_attr, v_attr in (("p_c_w", "v_c_w"), ("p_f_w", "v_f_w")):
        derivative = (getattr(c_after, p_attr) - getattr(c_before, p_attr)) / (2 * delta)
        torch.testing.assert_close(derivative, getattr(c, v_attr))
    torch.testing.assert_close((c_after.e_d - c_before.e_d) / (2 * delta), c.e_dot_d)
    torch.testing.assert_close(quat_apply_inverse(deck.q_w, c.v_f_w - c.v_c_w), c.u_d)
    assert (c.e_dot_d - c.u_d).norm() > 1e-3


def test_reused_route_has_repeatable_zero_time_and_causal_reset_observation():
    """Prove seeded indexed reset and verify that stale motion cannot enter the reset observation."""
    origins = torch.tensor([[1.0, -2.0, 0.0], [3.0, 1.0, 0.0]], dtype=DTYPE)
    trajectory = make_trajectory(45, seeds=(SEED, SEED + 1), origin=origins)
    times = torch.tensor([0., 2.5], dtype=DTYPE)
    first = trajectory.sample(times)
    assert first[0][0, :2].tolist() == [0.25, -2.0]
    trajectory.reset(IDS, [SEED + 1], origins[:1])
    assert not torch.equal(trajectory.sample(times)[0][0], first[0][0])
    trajectory.reset(IDS, [SEED], origins[:1])
    for a, b in zip(trajectory.sample(times), first):
        assert torch.equal(a, b)
    later, _ = trajectory.sample(times + 0.01)
    torch.testing.assert_close((later[:, :2] - first[0][:, :2]) / 0.01, first[1][:, :2])
    assert first[1][0].norm() > 0.14  # The model's right derivative is distinct from native reset twist.

    model = VehicleModel(r_dc_m=(0.04, -0.03, 0.0))
    provider = ObservationProvider(model)
    pose, _ = first
    pose = pose[:1]
    zero = torch.zeros(1, 3, dtype=DTYPE)
    body_q = pose.new_tensor([[1., 0., 0., 0.]])
    deck = KinematicState(
        pose[:, :3] + quat_apply(pose[:, 3:], pose.new_tensor([[0., 0., 0.02]])), pose[:, 3:], zero, zero
    )
    body = KinematicState(
        deck.p_w + quat_apply(deck.q_w, pose.new_tensor([[0.04, -0.03, 0.55]])), body_q, zero, zero
    )
    valid = torch.tensor([True])
    provider.update(SensorPacket(0., 0., body, deck, zero, zero, valid), 0.)
    moving = KinematicState(deck.p_w + 0.05, deck.q_w, zero + 1., zero + 0.1)
    provider.update(SensorPacket(0.01, 0.03, body, moving, zero, zero, valid), 0.01)
    provider.reset(IDS)
    estimate = provider.update(SensorPacket(0.01, 0.01, body, deck, zero, zero, valid, valid), 0.01)
    obs = ObservationEncoder(model).encode(estimate, ControlMemory.zeros(1, "cpu"), torch.tensor([10.]))
    assert obs.shape == (1, 39) and torch.isfinite(obs).all()
    torch.testing.assert_close(obs[:, OBS_SCHEMA.slices["u_d"]], zero)
    torch.testing.assert_close(estimate.deck.p_w, deck.p_w)
    torch.testing.assert_close(provider.update(None, 0.03).deck.p_w, deck.p_w)
