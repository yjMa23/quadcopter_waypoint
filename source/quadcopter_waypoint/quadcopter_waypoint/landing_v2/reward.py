"""Frozen, state-progress reward independent of policy-declared stage and control authority."""

import torch
import yaml
from .motion import CONFIG_ROOT


class RewardModel:
    """Compute SI-normalized physical transition terms; terminal inputs are one-shot events."""

    def __init__(self, cfg=None):
        """Load frozen coefficients without inheriting any old environment reward method."""
        self.cfg = cfg or yaml.safe_load((CONFIG_ROOT / "reward.yaml").read_text())

    def transition(
        self,
        before,
        after,
        velocity,
        angle,
        angular_speed,
        saturated,
        recovery,
        success,
        failure,
        dt,
    ):
        """Return N rewards and named terms; callers supply event edges, never latched flags."""
        c = self.cfg
        xy = after[:, :2].norm(dim=-1)
        near = (1 - after[:, 2].clamp_min(0) / c["near_height"]).clamp(0, 1)
        terms = dict(
            progress=c["progress"] * (before.norm(dim=-1) - after.norm(dim=-1)),
            time=torch.full_like(xy, -c["time"] * dt),
            horizontal=-c["horizontal"] * xy * dt,
            precision=-near
            * (
                c["precision_linear"] * xy
                + c["precision_square"] * xy.square()
                + c["clearance"] * (after[:, 2] - c["clearance_target"]).abs()
            )
            * dt,
            velocity=-near
            * (
                c["tangent_velocity"] * velocity[:, :2].square().sum(-1)
                + c["descent_excess"]
                * (-velocity[:, 2] - c["descent_limit"]).clamp_min(0).square()
            )
            * dt,
            attitude=-near * c["angle"] * angle.square() * dt,
            angular=-near * c["angular"] * angular_speed.square() * dt,
            saturation=-c["saturation"] * saturated.float() * dt,
            recovery=-c["recovery"] * recovery.float(),
            terminal=c["success"] * success.float() + c["failure"] * failure.float(),
        )
        return sum(terms.values()), terms
