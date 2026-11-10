"""Exercise a seed-independent baseline using only public observations."""

import pytest
import torch
from quadcopter_waypoint.utils.reference_landing_baseline import reference_action
from quadcopter_waypoint.utils.continuous_landing_stage import (
    filter_landing_stage,
    normalized_stage_action,
    map_stage_conditioned_relative_velocity,
)


def observation():
    """Return a finite aligned, flying 42D sample at 0.25 m clearance."""
    obs = torch.zeros(1, 42)
    obs[:, 8] = -1
    obs[:, 18] = 1
    obs[:, 24] = 0.25
    obs[:, 31] = 1
    obs[:, 35] = 1
    return obs


def test_determinism_bounds_sign_and_near_contact():
    """Feedback opposes signed deck error; descent stays bounded near contact."""
    obs = observation()
    obs[:, 22:24] = torch.tensor([[0.02, -0.02]])
    action = reference_action(obs)
    torch.testing.assert_close(action, reference_action(obs.clone()), rtol=0, atol=0)
    assert torch.isfinite(action).all() and action.abs().max() <= 1
    assert action[0, 0] < 0 and action[0, 1] > 0 and action[0, 2] < 0
    obs[:, 24] = 0.005
    action = reference_action(obs)
    stage = filter_landing_stage(
        normalized_stage_action(action[:, 3]), obs[:, 15], 0.04
    )
    decoded = map_stage_conditioned_relative_velocity(action[:, :3], stage)
    assert -0.081 <= decoded[0, 2] < 0


def test_far_misaligned_does_not_descend_and_terminal_action_is_legal():
    """Poor alignment holds altitude; handover phases do not request flight authority."""
    obs = observation()
    obs[:, 22] = 0.5
    assert reference_action(obs)[0, 2] == 0
    obs[:, 35:39] = torch.tensor([[0.0, 0.0, 1.0, 0.0]])
    assert reference_action(obs).abs().max() == 0


def test_wrong_schema_rejected():
    """Legacy 22D observations cannot be accidentally interpreted as the new interface."""
    with pytest.raises(ValueError, match="42"):
        reference_action(torch.zeros(1, 22))


def test_near_contact_requests_enough_support_load_with_existing_controller():
    """A bounded terminal reference must generate measurable support instead of almost hovering."""
    obs = observation()
    obs[:, 15] = 1.0
    obs[:, 24] = -0.02
    action = reference_action(obs)
    decoded = map_stage_conditioned_relative_velocity(action[:, :3], obs[:, 15])
    # Frozen vehicle/controller: 32 g * 2.5 /s * 0.30 m/s = 0.024 N, above 0.02 N.
    assert decoded[0, 2] == pytest.approx(-0.30)
