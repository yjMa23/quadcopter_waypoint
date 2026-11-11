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
