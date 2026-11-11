"""Public schema-only rules and fixed-stage controls; no simulator, seed or trajectory access."""

import torch
from .contracts import OBS_SCHEMA


def baseline_action(observation, mode="rules"):
    """Return normalized N×4 velocity/stage actions from finite schema observations."""
    if (
        observation.ndim != 2
        or observation.shape[1] != OBS_SCHEMA.dim
        or not torch.isfinite(observation).all()
    ):
        raise ValueError("Finite schema-shaped observation required")
    s = OBS_SCHEMA.slices
    e, u = observation[:, s["e_d"]], observation[:, s["u_d"]]
    aligned = (e[:, :2].norm(dim=-1) < 0.08) & (u[:, :2].norm(dim=-1) < 0.12)
    desired_xy = -0.8 * e[:, :2] - 0.3 * u[:, :2]
    descent = torch.where(e[:, 2] < 0.06, -0.30, -0.22)
    action = torch.zeros(
        len(observation), 4, device=observation.device, dtype=observation.dtype
    )
    action[:, :2] = desired_xy / 0.4
    action[:, 2] = torch.where(aligned, descent / 0.3, torch.zeros_like(descent))
    action[:, 3] = aligned.float() * 2 - 1
    if mode == "fixed_stage":
        action[:, 3] = 1
    elif mode == "wait":
        action[:, 2:] = action.new_tensor([0.0, -1.0])
    elif mode == "failure":
        action[:] = action.new_tensor([1.0, 1.0, -1.0, 1.0])
    elif mode != "rules":
        raise ValueError("Unknown baseline")
    return action.clamp(-1, 1)


def teacher_action_for_active_rows(observation, completed):
    """Return baseline actions for active attempts and non-descending parking actions for completed rows."""
    action = baseline_action(observation)
    action[completed] = action.new_tensor([0.0, 0.0, 0.0, -1.0])
    return action


class FixedStagePolicy:
    """Action-interface stage ablation around a public-observation neural policy."""

    def __init__(self, policy):
        """Keep the same policy and velocity outputs; request maximal fixed stage only."""
        self.policy = policy

    def action(self, observation):
        """Return unchanged normalized xyz velocity actions with fourth action fixed at +1."""
        action = self.policy.action(observation).clone()
        action[:, 3] = 1.0
        return action
