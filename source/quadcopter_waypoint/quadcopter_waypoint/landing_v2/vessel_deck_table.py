"""Drive one preregistered vessel scene from exact 100 Hz COM endpoints."""

import numpy as np
import torch

from quadcopter_waypoint.utils.physical_deck_attitude_math import quat_apply, quat_multiply


class VesselDeckTable:
    """Adapt one archived trajectory to DeckDriver without extrapolation or interpolation."""

    def __init__(self, time_s, com_pose, com_twist, cfg):
        """Own the 0–10 s COM pose (xyz/wxyz) and analytic world twist, in SI units."""
        if (np.shape(time_s) != (1001,) or np.shape(com_pose) != (1001, 7)
                or np.shape(com_twist) != (1001, 6)
                or not np.allclose(time_s, np.arange(1001) / 100, atol=1e-12, rtol=0)
                or not np.all(np.isfinite(com_pose)) or not np.all(np.isfinite(com_twist))
                or not np.allclose(np.linalg.norm(com_pose[:, 3:], axis=1), 1, atol=1e-12, rtol=0)):
            raise ValueError("Invalid 100 Hz vessel COM table")
        self.poses = torch.tensor(com_pose, dtype=torch.float64)
        self.twists = torch.tensor(com_twist, dtype=torch.float64)
        self.cfg = dict(cfg)

    def reset(self, ids, seeds, origins):
        """Confirm the one-scene world datum and template seed on each native reset."""
        if ids.tolist() != [0] or origins.shape != (1, 3) or origins.any():
            raise ValueError("Vessel motion requires one CPU scene at the registered world datum")
        if "initial_state_seed" in self.cfg and seeds != [self.cfg["initial_state_seed"]]:
            raise ValueError("Vessel reset seed differs from its relative-state template")

    def sample(self, time_s):
        """Return the exact COM endpoint and its analytic twist at one float64 native clock."""
        tick = torch.round(time_s * 100).to(torch.long)
        if (time_s.shape != (1,) or time_s.device.type != "cpu"
                or not torch.isfinite(time_s).all() or (tick < 0).any() or (tick > 1000).any()
                or not torch.allclose(time_s * 100, tick.to(time_s.dtype), atol=1e-8, rtol=0)):
            raise ValueError("Vessel clock lies outside the registered 100 Hz ticks")
        return self.poses[tick], self.twists[tick]


def vessel_reset_pose(deck_top_pose, template):
    """Return world root pose/twist from one deck-top xyz/wxyz pose and zero-twist template."""
    offset = deck_top_pose.new_tensor(template["root_offset_d_m"])
    orientation = deck_top_pose.new_tensor(template["root_orientation_d_wxyz"])
    twist = deck_top_pose.new_tensor(template["root_twist_d"])
    if (offset.shape != (3,) or orientation.shape != (4,) or twist.shape != (6,)
            or not torch.isfinite(offset).all() or not torch.isfinite(orientation).all()
            or not torch.isclose(orientation.norm(), orientation.new_tensor(1), atol=1e-7, rtol=0)
            or twist.any()):
        raise ValueError("Invalid vessel relative reset template")
    # Reset native deck twist is zero. Recompose the fixed relative attitude before
    # placing the root so the foot clearance is independent of the wave at t=0.
    deck_q = deck_top_pose[:, 3:]
    position = deck_top_pose[:, :3] + quat_apply(deck_q, offset.expand_as(deck_top_pose[:, :3]))
    attitude = quat_multiply(deck_q, orientation.expand_as(deck_q))
    return torch.cat((position, attitude, twist.expand(len(deck_q), 6)), dim=1)
