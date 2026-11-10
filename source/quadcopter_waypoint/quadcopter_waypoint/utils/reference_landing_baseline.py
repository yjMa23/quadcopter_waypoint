"""Deterministic public-observation velocity baseline; no simulator or seed access."""

import torch
from quadcopter_waypoint.utils.continuous_landing_stage import (
    ContinuousLandingGuidanceConfig,
    filter_landing_stage,
    stage_conditioned_velocity_limits,
)


def reference_action(
    observation: torch.Tensor, config=ContinuousLandingGuidanceConfig()
) -> torch.Tensor:
    """Map N x 42 SI observations to normalized N x 4 actions at 25 Hz, with bounded descent."""
    if (
        observation.ndim != 2
        or observation.shape[1] != 42
        or not torch.isfinite(observation).all()
    ):
        raise ValueError("baseline requires finite N x 42 policy observations")
    error, velocity = observation[:, 22:25], observation[:, 25:28]
    aligned = (
        (error[:, :2].norm(dim=-1) < 0.08)
        & (velocity[:, :2].norm(dim=-1) < 0.12)
        & (observation[:, 18] > 0.95)
    )
    target_stage = aligned.to(observation.dtype)
    next_stage = filter_landing_stage(target_stage, observation[:, 15], 0.04, config)
    tangent, descent, _ = stage_conditioned_velocity_limits(next_stage, config)
    desired_xy = -0.8 * error[:, :2] - 0.3 * velocity[:, :2]
    # Keep pressing softly into support instead of requesting an ever faster approach at zero clearance.
    desired_z = torch.where(
        error[:, 2] < 0.03,
        -config.max_descent_speed,
        -torch.clamp(0.4 * error[:, 2] + 0.08, min=0.08, max=0.12),
    )
    action = torch.zeros(
        observation.shape[0], 4, device=observation.device, dtype=observation.dtype
    )
    action[:, :2] = desired_xy / tangent[:, None]
    action[:, 2] = torch.where(aligned, desired_z / descent.clamp_min(1e-9), 0.0)
    action[:, 3] = 2 * target_stage - 1
    action[observation[:, 37:39].sum(dim=-1) > 0.5] = 0
    return action.clamp(-1, 1)
