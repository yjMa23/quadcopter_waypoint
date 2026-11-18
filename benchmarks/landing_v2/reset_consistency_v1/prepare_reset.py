"""Freeze the reset probes, nominal seeds, contracts, and new budget before launching Kit."""

import ast
from datetime import datetime
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
from zoneinfo import ZoneInfo

BENCH = Path(__file__).resolve().parent
BASE = Path("/home/wlsea1/quadcopter_waypoint")


def freeze():
    """Audit the original registration archive and write this run's exclusive manifest."""
    previous = json.loads((BASE / "benchmarks/landing_v2/envelope_v1/summary.json").read_text())
    checkpoint = Path(previous["checkpoint"])
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != previous["checkpoint_sha256"]:
        raise ValueError("Frozen checkpoint SHA mismatch")
    cfg = Path("source/quadcopter_waypoint/quadcopter_waypoint/tasks/direct/ship_landing_v2/env_cfg.py")
    cls = next(node for node in ast.parse(cfg.read_text()).body if isinstance(node, ast.ClassDef))
    settings = {node.targets[0].id: node.value for node in cls.body if isinstance(node, ast.Assign)}
    dt = next(keyword.value.value for node in cls.body if isinstance(node, ast.AnnAssign)
              and node.target.id == "sim" for keyword in node.value.keywords if keyword.arg == "dt")
    decimation = settings["decimation"].value
    deadline = settings["episode_length_s"].value
    maximum = math.ceil(deadline / (dt * decimation))
    profiles = ("approach_static", "moving_warm", "rotating_warm", "combined_warm")
    seeds = list(range(52100, 52132))
    candidates = re.compile(rb"(?<![\d.])(?:521[01]\d|5212\d|5213[01])(?![\d.])")
    hits = []
    scanned = 0
    suffixes = {".csv", ".json", ".jsonl", ".md", ".txt", ".sh", ".log", ".yml", ".yaml", ".py"}
    roots = ("benchmarks/landing_v2", "outputs/landing_v2", "docs/landing_v2",
             "configs/landing_v2", "scripts/landing")
    for root in roots:
        for path in sorted((BASE / root).rglob("*")):
            if not path.is_file() or Path(path.name.removesuffix(".gz")).suffix not in suffixes:
                continue
            if "trace" in path.name or "geometry" in path.name:
                continue
            # Check plain integer tokens in registrations, manifests, episode tables and logs.
            with (gzip.open if path.suffix == ".gz" else open)(path, "rb") as stream:
                found = set()
                for line in stream:
                    matches = candidates.findall(line)
                    if matches:
                        found.update(int(match) for match in matches)
                if found:
                    hits.append(dict(file=str(path.relative_to(BASE)), candidates=sorted(found)))
            scanned += 1
    hold = {seed for hit in hits for seed in hit["candidates"]}
    if hold:
        raise ValueError(f"Candidate seed numbers need audit: {hits}")
    budgets = {}
    for path in sorted((BASE / "outputs/landing_v2").glob("*/budget.json")):
        budgets[str(path.relative_to(BASE))] = dict(
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(), mtime_ns=path.stat().st_mtime_ns,
            status=json.loads(path.read_text()).get("status"))
    manifest = dict(
        registered_at=datetime.now(ZoneInfo("Asia/Hong_Kong")).isoformat(timespec="seconds"),
        baseline="6db68bf0040579a1ed4c7ab0e48e6dd7bbdb463f",
        prior_physics_commit=previous["execution_commit"],
        previous_status=previous["status"], checkpoint=str(checkpoint),
        checkpoint_sha256=previous["checkpoint_sha256"],
        config_sha256=previous["config_sha256"], old_budgets=budgets,
        isaaclab="37ddf626871758333d6ed89cf64ad702aef127d0",
        runtime=dict(physics_dt=dt, policy_dt=dt * decimation, decimation=decimation,
                     deadline_s=deadline, max_episode_steps=maximum, device="cpu",
                     state_source="sensor_emulated", stage_mode="learned",
                     durations_s=[.12, .40, 1.]),
        tolerances=dict(twist=1e-6, obs=1e-5, action=1e-6, pose=2e-6, packet=2e-6),
        diagnosis=dict(profile="combined_warm", centered_profile="combined_centered_v015",
                       seeds=list(range(4100, 4116)), history_a=[.42, -.31, .19, .7, -.6, .41],
                       history_b=[-.67, .57, -.24, -.55, .32, -.49],
                       indexed_ids=[12, 3, 7], rows=["full_n1", "pair_4100", "full_n16",
                                                       "indexed_n16", "auto_indexed_n16"],
                       per_version_vector_steps=4, auto_method="request_external_truncation",
                       fixed_policy_probe="checkpoint's stored 3x39 probe"),
        nominal=[dict(profile=profile, original=list(range(3000, 3008)),
                      fresh=seeds[8 * i:8 * (i + 1)]) for i, profile in enumerate(profiles)],
        seed_audit=dict(roots=roots, files_scanned=scanned, candidate_hits=hits,
                        checked_interval=[52100, 52131]),
        budget=dict(diagnostic_transitions=1024, nominal_attempts=64,
                    total_transitions=1024 + 64 * maximum, ppo=0, teacher=0, bc=0, screen=0),
    )
    with (BENCH / "manifest.json").open("x") as stream:
        json.dump(manifest, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    freeze()
