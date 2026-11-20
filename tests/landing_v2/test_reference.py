"""Catch unbounded rigid compensation and incompatible thrust/attitude claims."""

import pytest
import torch
from quadcopter_waypoint.landing_v2.reference import (
    ReferencePlanner,
    TerminalCoordinator,
    ControlLimits,
    check_feasibility,
)
from quadcopter_waypoint.landing_v2.observation import (
    ObservationProvider,
    ControlMemory,
)
from quadcopter_waypoint.landing_v2.contracts import SensorPacket, VehicleModel
from test_geometry import state


def estimate(deck=None):
    """Return a public state with extreme measured deck motion to exercise full-reference limits."""
    return ObservationProvider(VehicleModel(r_dc_m=(0.1, 0, 0))).update(
        SensorPacket(
            0,
            0,
            state(p=(0, 0, 0.2)),
            deck or state(v=(5, 0, 0), w=(0, 0, 2)),
            torch.zeros(1, 3, dtype=torch.float64),
            torch.zeros(1, 3, dtype=torch.float64),
            torch.tensor([True]),
        ),
        0,
    )


def test_complete_reference_and_reference_derivatives_are_limited():
    """Large target velocity cannot bypass the world speed/acceleration/jerk limits."""
    limits = ControlLimits()
    planner = ReferencePlanner(VehicleModel(r_dc_m=(0.1, 0, 0)), limits)
    memory = ControlMemory.zeros(1, "cpu", torch.float64)
    result = planner.step(
        torch.tensor([[0.0, 0.0, 0.0, 1.0]], dtype=torch.float64),
        estimate(),
        memory,
        0.01,
        0.0,
    )
    assert result.raw_velocity.norm() > 4
    assert result.command.v_enu_mps.norm() <= limits.max_speed
    assert memory.acceleration.norm() <= limits.max_reference_acceleration
    assert result.saturated.item()
    initial = memory.stage.clone()
    planner.step(
        torch.tensor([[0.0, 0.0, 0.0, -1.0]], dtype=torch.float64),
        estimate(),
        memory,
        0.01,
        0.01,
    )
    assert memory.stage < initial


def test_hover_cannot_exactly_match_large_deck_tilt():
    """Feasibility reports conflict rather than pairing independent SLERP with hover thrust."""
    up = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float64)
    tilted = torch.tensor([[0.5, 0.0, 0.8660254038]], dtype=torch.float64)
    assert not check_feasibility(torch.zeros_like(up), tilted, 0.05).item()
    assert check_feasibility(torch.zeros_like(up), up, 0.05).item()
    c = TerminalCoordinator(ControlLimits())
    acc, q, diag = c.coordinate(
        torch.zeros_like(up), tilted, torch.ones(1), torch.zeros(1)
    )
    assert acc.norm() <= 0.350001
    assert diag["attitude_residual_rad"].item() > 0.4
    assert torch.isfinite(q).all()


def test_compatible_tilt_improves_without_breaking_acceleration_bounds():
    """A small feasible deck tilt improves force direction within declared velocity slack."""
    c = TerminalCoordinator(ControlLimits())
    normal = torch.tensor([[0.02, 0.0, 0.9998]], dtype=torch.float64)
    acc, _, diag = c.coordinate(
        torch.zeros(1, 3, dtype=torch.float64), normal, torch.ones(1), torch.zeros(1)
    )
    assert acc[0, 0] > 0.1
    assert diag["attitude_residual_rad"].item() < 0.002


def test_constant_reference_converges_without_jerk_limited_limit_cycle():
    """A held command must converge, rather than accelerate bang-bang through its target forever."""
    model = VehicleModel()
    planner = ReferencePlanner(model)
    memory = ControlMemory.zeros(1, "cpu", torch.float64)
    e = estimate(deck=state())
    history = []
    for i in range(500):
        planner.step(
            torch.tensor([[0.308625, 0.0, 0.0, 1.0]], dtype=torch.float64),
            e,
            memory,
            0.01,
            i * 0.01,
        )
        history.append(float(memory.velocity[0, 0]))
    assert max(history) < 0.12445
    assert max(history[-100:]) - min(history[-100:]) < 1e-3
    assert abs(history[-1] - 0.12345) < 1e-3


@pytest.mark.parametrize(
    ("action_z", "original_z", "ablation_z"),
    [
        (-0.6, [-0.08523, -0.08766, -0.09009, -0.09252], -0.18),
        (0.0, [0.0] * 4, 0.0),
        (0.6, [0.18] * 4, 0.18),
    ],
)
def test_descent_decoupling_only_omits_negative_z_stage_scaling(action_z, original_z, ablation_z):
    """Check four substeps of a held action with independently calculated flat-deck references."""
    model = VehicleModel()
    default = ReferencePlanner(model)
    ablated = ReferencePlanner(model, descent_decoupled=True)
    original_memory, ablated_memory = (
        ControlMemory.zeros(1, "cpu", torch.float64) for _ in range(2)
    )
    for memory in (original_memory, ablated_memory):
        memory.stage.fill_(0.4)
    action = torch.tensor([[0.3, -0.4, action_z, 0.5]], dtype=torch.float64)
    e = estimate(deck=state())

    for tick, (stage, coupled_z) in enumerate(zip([0.415, 0.43, 0.445, 0.46], original_z)):
        original = default.step(action, e, original_memory, 0.01, tick * 0.01)
        experimental = ablated.step(action, e, ablated_memory, 0.01, tick * 0.01)
        assert original_memory.stage.item() == pytest.approx(stage)
        torch.testing.assert_close(ablated_memory.stage, original_memory.stage, rtol=0, atol=0)
        assert original.raw_velocity[0].tolist() == pytest.approx([0.12, -0.16, coupled_z])
        assert experimental.raw_velocity[0].tolist() == pytest.approx([0.12, -0.16, ablation_z])
        if action_z >= 0:
            torch.testing.assert_close(experimental.command.v_enu_mps, original.command.v_enu_mps)
            torch.testing.assert_close(experimental.final_acceleration, original.final_acceleration)
            torch.testing.assert_close(experimental.attitude_wxyz, original.attitude_wxyz)
            torch.testing.assert_close(experimental.loading_mps2, original.loading_mps2)
