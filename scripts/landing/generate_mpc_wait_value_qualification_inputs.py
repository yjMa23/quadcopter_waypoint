#!/usr/bin/env python3
"""Reproduce source-bound Otter acquisition inputs without starting Isaac."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
SOURCE_ROOT = ROOT / "benchmarks/landing_v2/vessel_motion_source_v1"
SOURCE_MANIFEST = SOURCE_ROOT / "source_manifest.json"
SOURCE_MANIFEST_SHA256 = "77357088afe83b7170b65789aa5175dfa5284e235b25bd5443eef7e5b1012f57"
SOURCE_MAT_SHA256 = "778e7e7a9965c8f6e832fd2aa34b34d862bcf6ccd7d3ab5ca9c748d0a4c7833a"
WAVE_SEEDS = (64210, 64211, 64212, 64213)
INITIAL_SEED = 62210
EXPECTED_ARRAY = (
    "02062c1254283512d701d2cbee9dfb79bdd8038fc7bfa280bf08a070d58e872b",
    "671302194d63ecc92bface42fd08f2368bca9d9848b9f6bda879c0566e90b459",
    "63e2bf22112d71b31f387fc6f8e92d650ee768eaef1b776c0ef747a944c2817f",
    "8d66e0732bfd4ba26606290be7005dbb8f3589c91aef0f1c61a4fb324f0bd70f",
)
EXPECTED_WAVE = (
    "8004487283bed6535394e5ed665ed047198d524b30d65cbeef18cd29de35de4a",
    "c9cff2bf395ec1f1edad1ef27d08d5f99a4ed1fee06d412b0c0565eef9471cf5",
    "f17310141af7ab3c4bd0cee55338a0fc86bff45ce04358e2c310d246dd21f946",
    "e685efc274624e17930d19be041a4f24e41e14907bacd897a055a24c7351c5b4",
)
EXPECTED_TEMPLATE = "0688dc435a7e591610a2bc531e0b59a5b695ebc09c734ee288aab412b2835f32"


def _digest(path: Path) -> str:
    """Return the SHA-256 identity of one immutable file."""
    return sha256(path.read_bytes()).hexdigest()


def verify_source() -> tuple[dict, Path]:
    """Verify the manifest and every listed immutable file before numerical imports."""
    if _digest(SOURCE_MANIFEST) != SOURCE_MANIFEST_SHA256:
        raise ValueError("pinned source manifest identity differs")
    manifest = json.loads(SOURCE_MANIFEST.read_bytes())
    for item in manifest["immutable_files"]:
        path = SOURCE_ROOT / item["archive_path"]
        if (not path.is_file() or path.stat().st_size != item["bytes"]
                or _digest(path) != item["sha256"]):
            raise ValueError(f"immutable source identity differs: {path}")
    mat = SOURCE_ROOT / "source/otter_80kg.mat"
    if _digest(mat) != SOURCE_MAT_SHA256:
        raise ValueError("pinned Otter MAT identity differs")
    return manifest, mat


def _modules():
    """Import numerical dependencies only after source verification succeeds."""
    sys.path[:0] = [str(ROOT / "scripts/landing"), str(ROOT / "source/quadcopter_waypoint")]
    import numpy as np
    import torch
    import otter_learning_inputs_v1 as original
    from vessel_motion_registration import trajectory_artifact
    from vessel_motion_source_checks import _digest_wave
    from quadcopter_waypoint.landing_v2.vessel_motion import load_otter, make_wave
    torch.set_num_threads(1)
    return np, original, trajectory_artifact, _digest_wave, load_otter, make_wave


def generate_inputs(output: Path | None = None, *, authorized: bool = False) -> dict:
    """Compute nine pinned digests and optionally materialize one exclusive archive."""
    manifest, mat = verify_source()
    np, original, trajectory_artifact, digest_wave, load_otter, make_wave = _modules()
    rao = load_otter(mat)
    waves = {seed: make_wave(seed, rao) for seed in WAVE_SEEDS}
    template = original.initial_templates([INITIAL_SEED])[str(INITIAL_SEED)]
    time_s = np.arange(1001, dtype=np.float64) / 100.0
    rows, archives = [], {}
    for index, seed in enumerate(WAVE_SEEDS):
        archive = trajectory_artifact(seed, 90, {seed: waves[seed]}, time_s)
        row = {"seed": seed, "samples": len(time_s),
               "array_sha256": original.canonical_array_digest(archive),
               "wave_digest": digest_wave(waves[seed])}
        if (row["array_sha256"], row["wave_digest"]) != (EXPECTED_ARRAY[index], EXPECTED_WAVE[index]):
            raise ValueError(f"independent digest mismatch for {seed}")
        rows.append(row)
        archives[seed] = archive
    if template["sha256"] != EXPECTED_TEMPLATE:
        raise ValueError("initial template digest mismatch")
    source_path = SOURCE_MANIFEST.relative_to(ROOT).as_posix()
    result = {"schema": "MPC_WAIT_OBSERVED_INPUTS_V1", "direction_deg": 90,
              "sample_dt_s": 0.01, "samples": 1001, "rows": rows,
              "splits": {"calibration": list(WAVE_SEEDS[:2]),
                         "independent_validation": list(WAVE_SEEDS[2:])},
              "initial_seed": INITIAL_SEED, "initial_template_digest": template["sha256"],
              "source": {"manifest_path": source_path,
                         "manifest_sha256": SOURCE_MANIFEST_SHA256,
                         "mat_path": mat.relative_to(ROOT).as_posix(),
                         "mat_sha256": SOURCE_MAT_SHA256,
                         "repository": manifest["repository"], "commit": manifest["commit"]},
              "installation": dict(original.GEOMETRY), "native_admission": False}
    if output is not None:
        if not authorized or not output.is_absolute() or output.exists():
            raise ValueError("generation requires authorization and an absent absolute output")
        output.mkdir(mode=0o700)
        for split, seeds in result["splits"].items():
            directory = output / split
            directory.mkdir()
            for seed in seeds:
                original.save_json(directory / f"wave_{seed}.json", waves[seed])
                original.stable_npz(directory / f"trajectory_{seed}_dir090.npz", archives[seed])
        original.save_json(output / "initial_template_62210.json", template)
        result["files_sha256"] = {p.relative_to(output).as_posix(): _digest(p)
                                  for p in sorted(output.rglob("*")) if p.is_file()}
        original.save_json(output / "manifest.json", result)
    return result


def main() -> int:
    """Run compute-only verification or explicitly authorized materialization."""
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--compute-only", action="store_true")
    mode.add_argument("--generate", action="store_true")
    parser.add_argument("--owner-authorized", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.generate and args.output_dir is None:
        parser.error("--generate requires --output-dir")
    print(json.dumps(generate_inputs(args.output_dir if args.generate else None,
                                     authorized=args.owner_authorized), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
