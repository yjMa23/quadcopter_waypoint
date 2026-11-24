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


class BatchedVesselDeckTable:
    """Expose one immutable archived N1 vessel table for each environment slot."""

    def __init__(self, tables, cfg):
        """Validate and bind ordered CPU float64 tables and their registered seeds."""
        if not tables or any(not isinstance(table, VesselDeckTable) for table in tables):
            raise ValueError("Batched vessel motion requires ordered N1 tables")
        target = list(cfg.get("target_xy_m", []))
        if cfg.get("easy") is not False or target != [0.04, -0.03]:
            raise ValueError("Invalid batched vessel geometry")
        if any(table.poses.device.type != "cpu" or table.poses.dtype != torch.float64
               or table.twists.device.type != "cpu" or table.twists.dtype != torch.float64
               or table.poses.shape != (1001, 7) or table.twists.shape != (1001, 6)
               or table.cfg.get("easy") is not False
               or table.cfg.get("target_xy_m") != target
               or "scenario_id" not in table.cfg
               or "initial_state_seed" not in table.cfg for table in tables):
            raise ValueError("Invalid N1 table binding")
        self.tables = tuple(tables)
        self.num_envs = len(self.tables)
        self.initial_state_seeds = tuple(
            int(table.cfg["initial_state_seed"]) for table in self.tables
        )
        self.cfg = dict(cfg)
        self.origins = torch.zeros((self.num_envs, 3), dtype=torch.float64)

    def reset(self, ids, seeds, origins):
        """Validate a selected reset atomically, then store only its world origins."""
        valid_ids = (torch.is_tensor(ids) and ids.device.type == "cpu" and ids.ndim == 1
                     and ids.dtype in (torch.int32, torch.int64))
        valid_origins = (torch.is_tensor(origins) and origins.device.type == "cpu"
                         and origins.dtype in (torch.float32, torch.float64)
                         and origins.shape == (len(ids), 3)
                         and torch.isfinite(origins).all()) if valid_ids else False
        if (not valid_ids or not valid_origins or ids.unique().numel() != len(ids)
                or ((ids < 0) | (ids >= self.num_envs)).any() or len(seeds) != len(ids)):
            raise ValueError("Invalid batched vessel reset")
        rows = ids.tolist()
        if [int(seed) for seed in seeds] != [self.initial_state_seeds[row] for row in rows]:
            raise ValueError("Vessel reset seed differs from its registered row")
        for row, seed in zip(rows, seeds):
            self.tables[row].reset(torch.tensor([0]), [seed], torch.zeros((1, 3)))
        self.origins[ids] = origins.to(torch.float64)

    def sample(self, time_s):
        """Sample every row at its own exact 100 Hz clock and translate xyz only."""
        if (not torch.is_tensor(time_s) or time_s.device.type != "cpu"
                or time_s.dtype != torch.float64 or time_s.shape != (self.num_envs,)):
            raise ValueError("Batched vessel clocks require one CPU float64 value per row")
        poses = []
        twists = []
        for row, table in enumerate(self.tables):
            pose, twist = table.sample(time_s[row:row + 1])
            pose = pose.clone()
            pose[:, :3] += self.origins[row]
            poses.append(pose)
            twists.append(twist.clone())
        return torch.cat(poses), torch.cat(twists)


def batched_vessel_reset_pose(deck_top_pose, templates, env_ids):
    """Build selected root states using templates indexed by real environment IDs."""
    if (not torch.is_tensor(env_ids) or env_ids.ndim != 1
            or deck_top_pose.shape != (len(env_ids), 7) or len(templates) <= 0):
        raise ValueError("Invalid selected vessel reset")
    rows = env_ids.tolist()
    if len(templates) <= max(rows, default=-1):
        raise ValueError("Missing vessel reset template")
    return torch.cat([
        vessel_reset_pose(deck_top_pose[index:index + 1], templates[row])
        for index, row in enumerate(rows)
    ]) if rows else deck_top_pose.new_empty((0, 13))
