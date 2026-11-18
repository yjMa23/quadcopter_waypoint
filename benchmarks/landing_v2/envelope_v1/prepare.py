"""Freeze the envelope-v1 scenario list and check its 10 s geometry without stepping Isaac."""

import csv
import gzip
import hashlib
import json
from pathlib import Path
import re
import subprocess

import numpy as np
import torch
import yaml

from quadcopter_waypoint.landing_v2.motion import CONFIG_ROOT, DeckTrajectory
from quadcopter_waypoint.utils.physical_deck_attitude_math import quat_apply

BENCH = Path(__file__).parent
ROOT = Path("outputs/landing_v2/envelope_v1")
CHECKPOINT = Path("outputs/landing_v2/support_load_ppo_v1/fixed/u020.pth")
SHA256 = "1dc03e8b91227b6ab3c5fe60fbe347363e39e8be18b053c881f815bcd8d34b56"
NOMINAL = ["approach_static", "moving_warm", "rotating_warm", "combined_warm"]
SCREEN = ["combined_warm", "combined_centered_v015"]
AXES = [["combined_centered_" + suffix for suffix in pair]
        for pair in [("v020", "v025"), ("h075", "h090"), ("tilt4", "tilt5")]]
SEED_KEYS = {"seed", "scenario_seed", "scenario_seeds", "training_scene_seeds",
             "scenario_train", "scene_seed", "scene_seeds", "seed_offset"}


def file_sha(path):
    """Return SHA256 for a small source, config, or checkpoint file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def seed_fields(value, selected=False):
    """Yield structured scenario/seed fields from archived JSON objects or arrays."""
    if isinstance(value, dict):
        for key, child in value.items():
            yield from seed_fields(child, key in SEED_KEYS)
    elif isinstance(value, (list, tuple)):
        for child in value:
            yield from seed_fields(child, selected)
    elif selected and type(value) is int:
        yield value


def audit_seeds():
    """Return seed-to-file evidence from tracked and local landing archives before this run."""
    hits = {}
    files_read = 0
    for area in (Path("outputs/landing_v2"), Path("benchmarks/landing_v2"), Path("docs/landing_v2")):
        for path in sorted(area.rglob("*")):
            if not path.is_file() or ROOT in path.parents or BENCH.resolve() in path.resolve().parents:
                continue
            key = path.name.removesuffix(".gz")
            if key not in {"updates.jsonl", "checkpoints.jsonl"} and Path(key).suffix not in {
                ".csv", ".json", ".sh", ".log", ".md"
            }:
                continue
            open_text = gzip.open if path.suffix == ".gz" else open
            with open_text(path, "rt", errors="replace") as stream:
                raw = stream.read()
            seeds = set(map(int, re.findall(r"--seed(?:=|\s+)(\d+)", raw)))
            if key.endswith(".json"):
                try:
                    seeds.update(seed_fields(json.loads(raw)))
                except json.JSONDecodeError:
                    seeds.update(map(int, re.findall(r'"(?:scenario_seed|seed)"\s*:\s*(\d+)', raw)))
            if key.endswith(".jsonl"):
                for line in raw.splitlines():
                    seeds.update(seed_fields(json.loads(line)))
            if key.endswith(".csv"):
                for row in csv.DictReader(raw.splitlines()):
                    seeds.update(int(row[k]) for k in SEED_KEYS & row.keys()
                                 if row[k] and row[k].isdigit())
            files_read += 1
            for seed in sorted(seeds & set(range(3000, 4200))):
                hits.setdefault(seed, []).append(str(path))
    return dict(files_read=files_read, hits=hits)


def initial_root(trajectory, seeds):
    """Calculate requested reset root xyz from seed offsets in the rotated top-deck frame."""
    pose, _ = trajectory.sample(torch.zeros(len(seeds), dtype=torch.float64))
    initial = []
    for seed in seeds:
        rng = np.random.default_rng(seed + 901)
        radius, theta, clearance = rng.uniform(0., .30), rng.uniform(-np.pi, np.pi), rng.uniform(.4, 1.)
        xy = trajectory.cfg.get("target_xy_m", [0., 0.])
        initial.append([xy[0] + radius * np.cos(theta), xy[1] + radius * np.sin(theta), clearance + .055])
    return pose[:, :3] + quat_apply(pose[:, 3:], torch.tensor(initial, dtype=torch.float64))


def diagnostics(hits):
    """Select the same-seed pair, maximum sampled speed, and a low-clearance slab-exterior miss."""
    available = [seed for seed in range(4100, 4200) if seed not in hits]
    pair, *seeds = available
    t = DeckTrajectory(len(seeds), "cpu", "combined_centered_v025")
    t.reset(torch.arange(len(seeds)), seeds, torch.zeros(len(seeds), 3))
    root = initial_root(t, seeds)
    high = int(t.velocity.norm(dim=1).argmax())
    axis = root[:, :2].abs().argmax(dim=1)
    major = root[torch.arange(len(seeds)), axis]
    candidates = [i for i in range(len(seeds)) if i != high and abs(major[i]) >= 1.20]
    miss = min(candidates, key=lambda i: float(root[i, 2]))
    # Cancel nominal inward drift tangentially and move modestly outward in the major axis.
    miss_xy = (-t.velocity[miss, :2] / .4).tolist()
    miss_xy[int(axis[miss])] += .20 * float(torch.sign(major[miss]))
    return [
        dict(group="diagnostic", profile=NOMINAL[-1], seeds=[pair], label="pair_original"),
        dict(group="diagnostic", profile=SCREEN[1], seeds=[pair], label="pair_centered"),
        dict(group="diagnostic", profile=AXES[0][1], seeds=[seeds[high]], label="high_speed"),
        dict(group="diagnostic", profile=AXES[0][1], seeds=[seeds[miss]], label="slab_negative",
             public_action=[*miss_xy, -1., 1.]),
    ]


def geometry(profile, seeds, radius_limit):
    """Sample COM, target and corners on the 100 Hz grid and compute continuous upper bounds."""
    n = len(seeds)
    t = DeckTrajectory(n, "cpu", profile)
    t.reset(torch.arange(n), seeds, torch.zeros(n, 3))
    x, y = t.cfg.get("target_xy_m", [0., 0.])
    offsets = torch.tensor([[x, y, .02]] + [[i, j, -.02] for i in (-.25, .25)
                                            for j in (-.25, .25)], dtype=torch.float64)
    positions, speeds, angular = [], [], []
    for sec in torch.linspace(0, 10, 1001, dtype=torch.float64):
        pose, twist = t.sample(sec.expand(n))
        rotated = quat_apply(pose[:, None, 3:].expand(n, 5, 4),
                             offsets.expand(n, 5, 3))
        positions.append(torch.cat([pose[:, None, :3], pose[:, None, :3] + rotated], dim=1))
        speeds.append(twist[:, :3] + torch.cross(twist[:, 3:], rotated[:, 0], dim=1))
        angular.append(twist[:, 3:].norm(dim=1))
    p = torch.stack(positions)
    v = torch.stack(speeds)
    radii = p[..., :2].norm(dim=-1).amax(dim=0)
    w = (t.amplitude[:, 1:] * t.omega[:, 1:]).sum(dim=1)
    alpha = (t.amplitude[:, 1:] * t.omega[:, 1:].square()).sum(dim=1) + w.square()
    extent_s = max(t.cfg.get("center_translation_s", 0.), 10. - t.cfg.get("center_translation_s", 0.))
    center_radius_bound = t.velocity[:, :2].norm(dim=1) * extent_s
    target_arm = offsets[0].norm()
    corner_arm = offsets[-1].norm()
    clearance_bound = (.30 - t.amplitude[:, 0] - .02 - .01
                       - .25 * t.amplitude[:, 1:3].sin().sum(dim=1))
    return dict(
        seeds=seeds, sampled_min_xyz_m=p.amin(dim=0).tolist(), sampled_max_xyz_m=p.amax(dim=0).tolist(),
        point_order=["COM", "target", "corner--", "corner-+", "corner+-", "corner++"],
        translation_velocity_xy_mps=t.velocity[:, :2].tolist(),
        initial_robot_xyz_m=initial_root(t, seeds).tolist(),
        sampled_world_radius_max_m=radii.tolist(),
        sampled_world_margin_min_m=(radius_limit - radii.max(dim=1).values).tolist(),
        sampled_clearance_min_m=(p[:, :, 2:, 2].amin(dim=(0, 2)) - .01).tolist(),
        sampled_target_speed_max_mps=v.norm(dim=-1).amax(dim=0).tolist(),
        sampled_target_interval_accel_max_mps2=(v.diff(dim=0) / .01).norm(dim=-1).amax(dim=0).tolist(),
        sampled_angular_speed_max_rps=torch.stack(angular).amax(dim=0).tolist(),
        analytical_clearance_lower_m=clearance_bound.tolist(),
        analytical_target_world_margin_lower_m=(radius_limit - center_radius_bound - target_arm).tolist(),
        analytical_corner_world_margin_lower_m=(radius_limit - center_radius_bound - corner_arm).tolist(),
        analytical_target_speed_upper_mps=(
            torch.hypot(t.velocity.norm(dim=1), t.amplitude[:, 0] * t.omega[:, 0]) + w * target_arm
        ).tolist(),
        analytical_target_accel_upper_mps2=(
            t.amplitude[:, 0] * t.omega[:, 0].square() + (alpha + w.square()) * target_arm
        ).tolist(),
        analytical_angular_speed_upper_rps=w.tolist(),
    )


def main():
    """Write an exclusive preregistration and all seed-specific no-physics evidence."""
    torch.set_num_threads(1)
    if file_sha(CHECKPOINT) != SHA256:
        raise ValueError("Frozen checkpoint SHA256 mismatch")
    evidence = audit_seeds()
    hits = set(evidence["hits"])
    nominal = list(range(3000, 3064))
    screen = list(range(4000, 4016))
    if hits.intersection(nominal + screen):
        raise ValueError(f"Used seed evidence requires preregistering a replacement: {evidence['hits']}")
    diag = diagnostics(hits)
    configs = [CONFIG_ROOT / name for name in (
        "profiles.yaml", "control.yaml", "evaluator.yaml", "reward.yaml", "obs_schema_v2.json"
    )]
    rows = diag + [dict(group="nominal", profile=name, seeds=nominal, label=name) for name in NOMINAL]
    rows += [dict(group="screen", profile=name, seeds=screen, label=name) for name in SCREEN + sum(AXES, [])]
    profiles = yaml.safe_load(configs[0].read_text())
    radius = yaml.safe_load(configs[2].read_text())["max_xy_distance_m"]
    envelopes = {name: geometry(name, sorted({seed for row in rows if row["profile"] == name
                                              for seed in row["seeds"]}), radius)
                 for name in dict.fromkeys(row["profile"] for row in rows)}
    for name, envelope in envelopes.items():
        if (min(envelope["analytical_clearance_lower_m"]) <= 0
                or min(envelope["analytical_target_world_margin_lower_m"]) <= 0
                or min(envelope["sampled_world_margin_min_m"]) <= 0
                or np.linalg.norm(envelope["initial_robot_xyz_m"], axis=1).max() > radius):
            raise ValueError(f"Spatial validation failed for {name}")
    old_budgets = sorted(Path("outputs/landing_v2").glob("*/budget.json"))
    plan = dict(
        start_commit=subprocess.check_output(["git", "rev-parse", "9d3a130"], text=True).strip(),
        checkpoint=str(CHECKPOINT.resolve()), checkpoint_sha256=SHA256,
        config_sha256={str(path.relative_to(Path.cwd())): file_sha(path) for path in configs},
        old_budgets={str(path): dict(sha256=file_sha(path), mtime_ns=path.stat().st_mtime_ns,
                                    status=json.loads(path.read_text())["status"]) for path in old_budgets},
        runtime=dict(device="cpu", num_envs=1, state_source="sensor_emulated", physics_dt=.01,
                     policy_dt=.04, deadline_s=10., stage_mode="learned"),
        cap=dict(diagnostic=4, nominal=256, screen=128, transitions_per_attempt=250,
                 reserved_transitions=97000, ppo=0, teacher=0, bc=0),
        gates=dict(nominal_successes=61, screen_successes=15,
                   pair_initial_relative_atol=2e-6, pair_initial_observation_atol=2e-6,
                   pair_initial_action_atol=2e-5, pair_abs_mean_time_delta_s=.12,
                   pair_max_time_delta_s=.40, pair_max_contact_delta_s=.30),
        seed_audit=evidence, profiles={name: profiles[name] for name in envelopes}, rows=rows,
        axes=AXES,
    )
    with (BENCH / "plan.json").open("x") as stream:
        json.dump(plan, stream, indent=2)
        stream.write("\n")
    with (ROOT / "geometry.json").open("x") as stream:
        json.dump(envelopes, stream, separators=(",", ":"))
    print(json.dumps(dict(audit=evidence, diagnostics=diag,
                          geometry_sha256=file_sha(ROOT / "geometry.json")), indent=2))


if __name__ == "__main__":
    main()
