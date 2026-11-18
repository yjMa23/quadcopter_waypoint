"""Motion envelope and analytic-twist tests; native reset integration runs in check_runtime."""

import math
import pytest
import torch
from quadcopter_waypoint.landing_v2.motion import DeckTrajectory
from quadcopter_waypoint.utils.physical_deck_attitude_math import (
    world_angular_velocity_from_quat_delta,
)


@pytest.mark.parametrize(
    "profile",
    [
        "static_easy",
        "translation_easy",
        "heave_easy",
        "approach_static",
        "moving_warm",
        "rotating_warm",
        "combined_warm",
        "legacy_mixed_stress",
    ],
)
def test_sampled_trajectory_derivatives_and_ground_clearance(profile):
    """Angular derivatives must match composed roll/pitch/yaw, even with eccentric targets."""
    trajectory = DeckTrajectory(16, "cpu", profile)
    trajectory.reset(torch.arange(16), list(range(1000, 1016)), torch.zeros(16, 3))
    t = torch.full((16,), 2.0, dtype=torch.float64)
    pose, twist = trajectory.sample(t)
    later, _ = trajectory.sample(t + 1e-4)
    torch.testing.assert_close(
        (later[:, :3] - pose[:, :3]) / 1e-4, twist[:, :3], atol=3e-5, rtol=0
    )
    torch.testing.assert_close(
        world_angular_velocity_from_quat_delta(pose[:, 3:], later[:, 3:], 1e-4),
        twist[:, 3:],
        atol=3e-5,
        rtol=0,
    )
    envelope = trajectory.check_envelope()
    assert envelope["ground_clearance_min_m"] > 0.04
    assert envelope["max_speed_mps"] < 0.5
    assert envelope["max_angular_speed_rps"] < 0.4
    if profile == "static_easy":
        assert twist.abs().max() == 0
    if profile == "translation_easy":
        torch.testing.assert_close(
            twist[:, 0], torch.full((16,), 0.1, dtype=torch.float64)
        )


def test_partial_parameter_reset_is_indexed_and_history_independent():
    """Unsorted reset IDs cannot modify any unselected trajectory or global clock."""
    trajectory = DeckTrajectory(16, "cpu", "combined_warm")
    trajectory.reset(torch.arange(16), list(range(1000, 1016)), torch.zeros(16, 3))
    before = trajectory.sample(torch.ones(16, dtype=torch.float64))[0]
    trajectory.reset(torch.tensor([15, 1]), [1015, 1001], torch.zeros(2, 3))
    torch.testing.assert_close(
        trajectory.sample(torch.ones(16, dtype=torch.float64))[0],
        before,
        atol=0,
        rtol=0,
    )


def test_legacy_stress_preserves_original_heave_distribution():
    """The replay profile cannot silently narrow the original 0.08–0.12 m, 0.18–0.30 Hz range."""
    trajectory = DeckTrajectory(16, "cpu", "legacy_mixed_stress")
    trajectory.reset(torch.arange(16), list(range(145, 161)), torch.zeros(16, 3))
    heights = []
    for t in torch.linspace(0, 20, 401, dtype=torch.float64):
        heights.append(trajectory.sample(t.expand(16))[0][:, 2])
    amplitude = (
        torch.stack(heights).max(0).values - torch.stack(heights).min(0).values
    ) * 0.5
    assert (amplitude > 0.0799).all() and (amplitude < 0.1201).all()
    assert ((trajectory.omega[:, 0] / (2 * torch.pi)) >= 0.18).all()


def test_combined_warm_matches_frozen_seed_trajectory():
    """Keep the old absolute pose/twist bit-exact at the archived seed and sample times."""
    trajectory = DeckTrajectory(1, "cpu", "combined_warm")
    trajectory.reset(torch.tensor([0]), [4100], torch.tensor([[1.0, -2.0, 0.0]]))
    for seconds, expected_pose, expected_twist in FROZEN_COMBINED:
        pose, twist = trajectory.sample(torch.tensor([seconds], dtype=torch.float64))
        assert pose[0].tolist() == expected_pose
        assert twist[0].tolist() == expected_twist


def test_centered_combined_only_offsets_xy_and_indexed_reset_is_idempotent():
    """Compare same-seed float64 samples and repeat an unsorted reset with nonzero origins."""
    old = DeckTrajectory(3, "cpu", "combined_warm")
    centered = DeckTrajectory(3, "cpu", "combined_centered_v015")
    ids = torch.arange(3)
    origins = torch.tensor([[1., 2., 0.], [3., 1., 0.], [-2., 0., 0.]])
    seeds = [4100, 4001, 4015]
    for trajectory in (old, centered):
        trajectory.reset(ids, seeds, origins)
    for name in ("velocity", "amplitude", "phase", "omega"):
        assert torch.equal(getattr(old, name), getattr(centered, name))
    assert torch.equal(old.origin, centered.origin)
    for seconds in (0., 1.17, 5., 10.):
        t = torch.full((3,), seconds, dtype=torch.float64)
        pose_old, twist_old = old.sample(t)
        pose, twist = centered.sample(t)
        torch.testing.assert_close(
            pose[:, :2] - pose_old[:, :2], -5 * old.velocity[:, :2], rtol=0, atol=1e-15
        )
        assert torch.equal(pose[:, 2:], pose_old[:, 2:])
        assert torch.equal(twist, twist_old)
    for _ in range(2):
        centered.reset(ids[[2, 0]], [seeds[2], seeds[0]], origins[[2, 0]])
        actual_pose, actual_twist = centered.sample(t)
        assert torch.equal(actual_pose, pose)
        assert torch.equal(actual_twist, twist)


FROZEN_COMBINED = (
    (0.0,
     [1.0, -2.0, 0.270609895717123, 0.999276172016799, 0.018197216834918428, 0.003944093276880771, -0.03317284231324156],
     [-0.1114090072063488, 0.1181397324895149, 0.02806203997319657, -0.014263450370763316, -0.03528248029337574, 0.05059433882263917]),
    (0.01,
     [0.9988859099279365, -1.998818602675105, 0.27089132677458055, 0.9992865186300897, 0.018130525692478146, 0.003769888030851164, -0.03291695105116636],
     [-0.1114090072063488, 0.1181397324895149, 0.028223911936657763, -0.014376746741400893, -0.03534279306836861, 0.05066245053065394]),
    (5.0,
     [0.44295496396825595, -1.4093013375524255, 0.3040061413584046, 0.9965390020450203, -0.02069845440412617, 0.014492503660235901, 0.07919317348138913],
     [-0.1114090072063488, 0.1181397324895149, -0.03544892283126323, 0.003976195438836712, 0.026416342309402062, 0.017755574235202617]),
    (10.0,
     [-0.11409007206348809, -0.818602675104851, 0.32267939966391174, 0.9993205593640619, 0.020817477183535087, -0.021035390779917885, 0.02196735329409512],
     [-0.1114090072063488, 0.1181397324895149, 0.031318603119196695, -0.0044350284522573806, 0.009149724444856967, -0.05329672381783835]),
)
