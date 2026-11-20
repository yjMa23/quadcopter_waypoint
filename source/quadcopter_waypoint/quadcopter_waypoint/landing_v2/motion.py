"""Absolute trajectory sampling separated from the qualified CPU physics driver."""

from pathlib import Path
import math
import numpy as np
import torch
import yaml
from quadcopter_waypoint.utils.physical_deck_attitude_math import (
    quat_from_euler_xyz,
    world_angular_velocity_from_xyz_rates,
)

CONFIG_ROOT = Path(__file__).resolve().parents[4] / "configs/landing_v2"


def initial_root_offset(seed, easy, target_xy_m):
    """Return the legacy seeded root offset in deck FLU metres, from top centre."""
    rng = np.random.default_rng(seed + 901)
    radius = rng.uniform(0, 0.02 if easy else 0.30)
    theta = rng.uniform(-np.pi, np.pi)
    clearance = 0.25 if easy else rng.uniform(0.4, 1.0)
    return [
        radius * np.cos(theta) + target_xy_m[0],
        radius * np.sin(theta) + target_xy_m[1],
        clearance + 0.035,
    ]


class DeckTrajectory:
    """Seeded constant translation plus sinusoidal heave/XYZ attitude, sampled without writes."""

    def __init__(self, n, device, profile):
        """Load one declared distribution and allocate float64 SI trajectory parameters."""
        self.profile = profile
        self.cfg = yaml.safe_load((CONFIG_ROOT / "profiles.yaml").read_text())[profile]
        self.origin = torch.zeros(n, 3, device=device, dtype=torch.float64)
        self.velocity = torch.zeros_like(self.origin)
        self.amplitude = torch.zeros(n, 4, device=device, dtype=torch.float64)
        self.omega = torch.zeros_like(self.amplitude)
        self.phase = torch.zeros_like(self.amplitude)

    def reset(self, ids, seeds, origins):
        """Sample selected rows using scene seeds; no global RNG or simulation time is advanced."""
        self.origin[ids] = origins.to(torch.float64)
        self.origin[ids, 2] += 0.30
        for row, seed in zip(ids.tolist(), seeds):
            rng = np.random.default_rng(int(seed))
            cfg = self.cfg
            v = rng.uniform(-cfg["velocity"], cfg["velocity"], 2)
            if self.profile == "translation_easy":
                v = [0.1, 0]
            self.velocity[row, :2] = torch.as_tensor(v, device=self.origin.device)
            upper = [
                cfg["heave"],
                math.radians(cfg["tilt_deg"]),
                math.radians(cfg["tilt_deg"]),
                math.radians(cfg["yaw_deg"]),
            ]
            amp = np.array(upper) * rng.uniform(0.5, 1.0, 4)
            freq = rng.uniform([0.08, 0.08, 0.08, 0.04], [0.20, 0.15, 0.15, 0.08])
            if self.profile == "legacy_mixed_stress":
                # Replay retains the frozen mixed heave and tilt ranges, independent of warm curriculum.
                amp[0] = rng.uniform(0.08, 0.12)
                amp[1:3] = rng.uniform(0, math.radians(5), 2)
                freq[0] = rng.uniform(0.18, 0.30)
            if self.cfg["easy"]:

                amp[0], freq[0] = cfg["heave"], 0.20
            self.amplitude[row] = torch.as_tensor(amp, device=self.origin.device)
            self.omega[row] = torch.as_tensor(
                2 * math.pi * freq, device=self.origin.device
            )
            self.phase[row] = torch.as_tensor(
                rng.uniform(0, 2 * math.pi, 4), device=self.origin.device
            )

    def sample(self, time_s):
        """Return COM xyz/wxyz pose and world twist at per-row seconds from reset."""
        phase = self.phase + self.omega * time_s[:, None]
        values = self.amplitude * torch.sin(phase)
        rates = self.amplitude * self.omega * torch.cos(phase)
        pose = torch.zeros(len(time_s), 7, device=time_s.device, dtype=torch.float64)
        pose[:, :3] = self.origin + self.velocity * time_s[:, None]
        if "center_translation_s" in self.cfg:
            # Shift only world placement; indexed reset keeps the original terrain origins.
            linear_time = time_s - self.cfg["center_translation_s"]
            pose[:, :2] = self.origin[:, :2] + self.velocity[:, :2] * linear_time[:, None]
        pose[:, 2] += values[:, 0]
        pose[:, 3:] = quat_from_euler_xyz(*values[:, 1:].unbind(-1))
        twist = torch.cat(
            (
                self.velocity.clone(),
                world_angular_velocity_from_xyz_rates(
                    *values[:, 1:].unbind(-1), *rates[:, 1:].unbind(-1)
                ),
            ),
            -1,
        )
        twist[:, 2] = rates[:, 0]
        return pose, twist

    def check_envelope(self):
        """Measure sampled 10 s speed/acceleration/angular/ground-corner bounds for evidence."""
        from quadcopter_waypoint.utils.physical_deck_attitude_math import quat_apply

        max_v = max_w = max_a = 0.0
        min_z = float("inf")
        previous = None
        for t in torch.linspace(
            0, 10, 251, device=self.origin.device, dtype=torch.float64
        ):
            pose, twist = self.sample(t.expand(len(self.origin)))
            max_v = max(max_v, float(twist[:, :3].norm(dim=-1).max()))
            max_w = max(max_w, float(twist[:, 3:].norm(dim=-1).max()))
            if previous is not None:
                max_a = max(
                    max_a, float(((twist[:, :3] - previous) / 0.04).norm(dim=-1).max())
                )
            previous = twist[:, :3]
            for x, y in ((-0.25, -0.25), (-0.25, 0.25), (0.25, -0.25), (0.25, 0.25)):
                bottom = pose[:, :3] + quat_apply(
                    pose[:, 3:], pose.new_tensor([x, y, -0.02]).expand(len(pose), 3)
                )
                min_z = min(min_z, float((bottom[:, 2] - 0.01).min()))
        return dict(
            max_speed_mps=max_v,
            max_acceleration_mps2=max_a,
            max_angular_speed_rps=max_w,
            ground_clearance_min_m=min_z,
        )
