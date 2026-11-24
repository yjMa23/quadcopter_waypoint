"""Generate disjoint, source-derived Otter learning inputs after owner authorization."""

import sys

sys.dont_write_bytecode = True

import argparse
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import shutil
import zipfile


ROOT = Path(__file__).resolve().parents[2]
SOURCE_ROOT = ROOT / "benchmarks/landing_v2/vessel_motion_source_v1"
OUTPUT_ROOT = ROOT / "benchmarks/landing_v2/otter_learning_inputs_v1"
SOURCE_MANIFEST_SHA256 = "77357088afe83b7170b65789aa5175dfa5284e235b25bd5443eef7e5b1012f57"
SOURCE_MAT_SHA256 = "778e7e7a9965c8f6e832fd2aa34b34d862bcf6ccd7d3ab5ca9c748d0a4c7833a"
TIMES = (0.23, 1.17, 3.45, 7.89)
GEOMETRY = dict(cg_to_top_flu_m=[0.0, 0.0, 0.30], cuboid_thickness_m=0.04,
                size_xy_m=[0.50, 0.50], target_xy_m=[0.04, -0.03],
                cg_to_com_flu_m=[0.0, 0.0, 0.28],
                static_translation_enu_m=[0.0, 0.0, 0.0],
                status="VIRTUAL_EXPERIMENT_INSTALLATION")


def registered_splits():
    """Return the exact disjoint wave, initialization, and direction registrations."""
    return {
        "train": {"wave_seeds": list(range(64100, 64108)),
                  "initial_seeds": [62100, 62101], "directions_deg": [0, 45, 90]},
        "validation": {"wave_seeds": [64200, 64201],
                       "initial_seeds": [62200, 62201], "directions_deg": [0, 45, 90]},
        "heldout": {"wave_seeds": list(range(64300, 64304)),
                    "initial_seeds": [62300, 62301], "directions_deg": [0, 45, 90]},
    }


def file_sha256(path):
    """Return the SHA256 identity of one file."""
    return sha256(path.read_bytes()).hexdigest()


def save_json(path, value):
    """Write stable strict JSON and return its byte identity."""
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return file_sha256(path)


def stable_npz(path, arrays):
    """Write NumPy arrays in a ZIP with fixed metadata for deterministic file bytes."""
    import numpy as np

    with zipfile.ZipFile(path, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name in sorted(arrays):
            buffer = io.BytesIO()
            np.lib.format.write_array(buffer, np.asarray(arrays[name]), allow_pickle=False)
            item = zipfile.ZipInfo(name + ".npy", (1980, 1, 1, 0, 0, 0))
            item.compress_type = zipfile.ZIP_DEFLATED
            item.external_attr = 0o600 << 16
            archive.writestr(item, buffer.getvalue(), compress_type=zipfile.ZIP_DEFLATED,
                             compresslevel=9)
    return file_sha256(path)


def configuration_digest(value):
    """Match checkpoint.digest and the training adapter's stable configuration digest."""
    digest = sha256()

    def visit(item):
        """Append one nested collection or scalar in stable order."""
        if isinstance(item, dict):
            for key in sorted(item, key=str):
                digest.update(str(key).encode())
                visit(item[key])
        elif isinstance(item, (list, tuple)):
            for child in item:
                visit(child)
        else:
            digest.update(str(item).encode())

    visit(value)
    return digest.hexdigest()


def validate_registration():
    """Reject historical seeds, duplicate split identities, or changed registration sizes."""
    splits = registered_splits()
    old = {64000, 64001, 62000, 62003}
    for key in ("wave_seeds", "initial_seeds"):
        sets = [set(spec[key]) for spec in splits.values()]
        if any(sets[i] & sets[j] for i in range(3) for j in range(i)) or set.union(*sets) & old:
            raise ValueError(f"Non-disjoint or historical {key}")
    counts = [len(row["wave_seeds"]) * len(row["initial_seeds"]) *
              len(row["directions_deg"]) for row in splits.values()]
    if counts != [48, 12, 24]:
        raise ValueError("Registered scene counts differ")
    return splits


def copy_source(split_root, original):
    """Verify every pinned immutable source and copy it into one isolated split root."""
    destination = split_root / "source"
    destination.mkdir()
    copied = json.loads(json.dumps(original))
    for item in copied["immutable_files"]:
        source = SOURCE_ROOT / item["archive_path"]
        if (not source.is_file() or source.stat().st_size != item["bytes"]
                or file_sha256(source) != item["sha256"]):
            raise ValueError(f"Source archive identity differs: {source}")
        target = split_root / item["archive_path"]
        shutil.copyfile(source, target)
        if file_sha256(target) != item["sha256"]:
            raise ValueError(f"Copied source identity differs: {target}")
    copied["generated_archive_root"] = split_root.relative_to(ROOT).as_posix()
    copied["original_source_manifest_sha256"] = SOURCE_MANIFEST_SHA256
    return save_json(split_root / "source_manifest.json", copied)


def initial_templates(seeds):
    """Create the six exact seed+901 reset templates and checkpoint-compatible digests."""
    from quadcopter_waypoint.landing_v2.checkpoint import digest
    from quadcopter_waypoint.landing_v2.motion import initial_root_offset

    templates = {}
    xy = GEOMETRY["target_xy_m"]
    for seed in seeds:
        offset = list(map(float, initial_root_offset(seed, False, xy)))
        data = dict(initial_state_seed=seed, rng_seed=seed + 901, root_offset_d_m=offset,
                    root_orientation_d_wxyz=[1.0, 0.0, 0.0, 0.0], root_twist_d=[0.0] * 6,
                    initial_foot_error_d_m=[offset[0] - xy[0], offset[1] - xy[1], offset[2] - 0.035],
                    initial_foot_physical_relative_velocity_d_mps=[0.0] * 3)
        observed = digest(data)
        if observed != configuration_digest(data):
            raise ValueError("Template digest implementations differ")
        templates[str(seed)] = dict(data, sha256=observed)
    return templates


def canonical_array_digest(archive):
    """Hash the canonical little-endian float64 trajectory matrix."""
    import numpy as np

    columns = [archive["time_s"][:, None], archive["source_values_fsd"],
               archive["source_rates_fsd"]]
    for point in ("cg", "top", "com", "target"):
        columns.extend((archive[point + "_pose"], archive[point + "_twist"]))
    matrix = np.ascontiguousarray(np.column_stack(columns), dtype="<f8")
    return sha256(matrix.tobytes()).hexdigest()


def validate_trajectory(source, raw, headings, rao, wave, direction, archive):
    """Apply independent scalar, spectrum, finite, shape, digest, and geometry checks."""
    import numpy as np
    from vessel_motion_registration import coordinates, corner_vertical_speed_bound
    from vessel_motion_source_checks import (_artifact, _digest_wave, _reference_frames,
                                             _rotation, _spectrum_checks)
    from quadcopter_waypoint.landing_v2.vessel_motion import source_direction_rad

    expected_shapes = {"time_s": (1001,), "source_values_fsd": (1001, 6),
                       "source_rates_fsd": (1001, 6)}
    expected_shapes.update({point + suffix: (1001, width)
                            for point in ("cg", "top", "com", "target")
                            for suffix, width in (("_pose", 7), ("_twist", 6))})
    if (set(archive) != set(expected_shapes)
            or any(np.asarray(archive[key]).shape != shape for key, shape in expected_shapes.items())
            or not np.array_equal(archive["time_s"], np.arange(1001, dtype=np.float64) / 100.0)
            or not all(np.isfinite(value).all() for value in archive.values())):
        raise ValueError("Trajectory shape, time, keys, or finiteness differs")
    rotation, omega, points = _reference_frames(raw, headings, wave, np.asarray(TIMES),
                                                 (0.0, 0.0, 0.0), direction)
    indices = [int(round(value * 100)) for value in TIMES]
    errors = {}
    for point, (position, velocity) in points.items():
        pose, twist = archive[point + "_pose"][indices], archive[point + "_twist"][indices]
        values = {
            "position": np.max(np.abs(pose[:, :3] - position)),
            "rotation": np.max(np.abs(_rotation(pose[:, 3:]) - rotation)),
            "linear_velocity": np.max(np.abs(twist[:, :3] - velocity)),
            "angular_velocity": np.max(np.abs(twist[:, 3:] - omega)),
        }
        if any(value > 2e-12 for value in values.values()):
            raise ValueError(f"Independent scalar frame check failed: {direction}/{point}")
        errors[point] = {key: float(value) for key, value in values.items()}
    spectrum = _spectrum_checks(wave, raw["w"][[0, -1]])
    if not spectrum["passed"]:
        raise ValueError("Independent spectrum check failed")
    corners = coordinates(archive)
    speed = corner_vertical_speed_bound(rao, wave, source_direction_rad(direction))
    conservative = float(corners[..., 2].min() - 0.005 * speed - 0.01)
    if conservative < 0.01 or np.linalg.norm(corners[..., :2], axis=-1).max() >= 2.5:
        raise ValueError("Trajectory violates fixed deck clearance or XY geometry")
    digest = canonical_array_digest(archive)
    regenerated, _ = _artifact(source, wave, direction, 0.0)
    if regenerated != digest:
        raise ValueError("Deterministic trajectory recomputation differs")
    return dict(wave_digest=_digest_wave(wave), array_sha256=digest, scalar_errors=errors,
                spectrum=spectrum, corner_vertical_speed_bound_mps=speed,
                conservative_minimum_clearance_over_slab_m=conservative,
                maximum_corner_xy_radius_m=float(np.linalg.norm(corners[..., :2], axis=-1).max()))


def generate_split(name, spec, source_manifest, rao, raw, headings, waves):
    """Generate and byte-bind all source, numerical, trajectory, and scene files for one split."""
    from vessel_motion_registration import scenario_key, trajectory_artifact, world_reset
    from quadcopter_waypoint.landing_v2.checkpoint import digest

    split_root = OUTPUT_ROOT / name
    split_root.mkdir()
    inputs = split_root / "inputs"
    inputs.mkdir()
    source_sha = copy_source(split_root, source_manifest)
    templates = initial_templates(spec["initial_seeds"])
    wave_refs, trajectories, checks = {}, {}, {}
    time_s = __import__("numpy").arange(1001, dtype="float64") / 100.0
    for seed in spec["wave_seeds"]:
        wave_path = inputs / f"wave_{seed}.json"
        wave_sha = save_json(wave_path, waves[seed])
        wave_refs[seed] = dict(path=wave_path.relative_to(ROOT).as_posix(), sha256=wave_sha)
        for direction in spec["directions_deg"]:
            archive = trajectory_artifact(seed, direction, {seed: waves[seed]}, time_s)
            check = validate_trajectory(SOURCE_ROOT / "source/otter_80kg.mat", raw, headings,
                                        rao, waves[seed], direction, archive)
            path = inputs / f"trajectory_{seed}_dir{direction:03}.npz"
            file_sha = stable_npz(path, archive)
            key = f"{seed}/{direction:03}"
            trajectories[(seed, direction)] = (archive, dict(
                path=path.relative_to(ROOT).as_posix(), sha256=file_sha,
                canonical_array_sha256=check["array_sha256"]))
            checks[key] = check
    numerical = dict(status="PASS", split=name, sample_count=1001, sample_rate_hz=100,
                     scalar_times_s=list(TIMES), absolute_tolerance=2e-12,
                     source_computation_only=True, trajectories=checks)
    numerical_path = split_root / "numerical_validation.json"
    numerical_sha = save_json(numerical_path, numerical)
    common = dict(installation=GEOMETRY, sample_dt_s=0.01, forward_speed_mps=0.0,
                  fixed_mean_heading_enu_deg=0.0, source_computation_only=True)
    scenarios = {}
    for wave_seed in spec["wave_seeds"]:
        for initial_seed in spec["initial_seeds"]:
            for direction in spec["directions_deg"]:
                scenario_id = scenario_key(wave_seed, initial_seed, direction)
                archive, trajectory = trajectories[(wave_seed, direction)]
                template = templates[str(initial_seed)]
                expected = world_reset(archive, template)
                if (math.hypot(*expected["robot_position_enu_m"][:2]) >= 2.5
                        or expected["robot_position_enu_m"][2] >= 2.5):
                    raise ValueError("Expected native reset exceeds the fixed geometry")
                scene = dict(wave_seed=wave_seed, initial_state_seed=initial_seed,
                             direction_deg=direction, trajectory=trajectory,
                             wave=wave_refs[wave_seed], wave_sha256=wave_refs[wave_seed]["sha256"],
                             initial_template_sha256=template["sha256"], expected_native_reset=expected)
                scenarios[scenario_id] = dict(scene, scene_fingerprint=digest(dict(scene=scene, common=common)))
    bindings = {
        (split_root / "source_manifest.json").relative_to(ROOT).as_posix(): source_sha,
        numerical_path.relative_to(ROOT).as_posix(): numerical_sha,
    }
    for reference in list(wave_refs.values()) + [item[1] for item in trajectories.values()]:
        bindings[reference["path"]] = reference["sha256"]
    manifest = dict(**common, split=name, initial_templates=templates, scenarios=scenarios,
                    bindings=bindings, profile="otter_source_batched_v1")
    manifest_path = split_root / "manifest.json"
    manifest_sha = save_json(manifest_path, manifest)
    return dict(scene_count=len(scenarios), wave_count=len(spec["wave_seeds"]),
                trajectory_count=len(trajectories), manifest_path=manifest_path.relative_to(ROOT).as_posix(),
                manifest_sha256=manifest_sha, source_manifest_sha256=source_sha,
                numerical_validation_sha256=numerical_sha)


def generate():
    """Perform one bounded owner-authorized generation into the exclusive output root."""
    import scipy.io
    import torch
    from quadcopter_waypoint.landing_v2.vessel_motion import load_otter, make_wave

    splits = validate_registration()
    source_path = SOURCE_ROOT / "source_manifest.json"
    if file_sha256(source_path) != SOURCE_MANIFEST_SHA256:
        raise ValueError("Pinned source manifest identity differs")
    source_manifest = json.loads(source_path.read_text())
    mat = SOURCE_ROOT / "source/otter_80kg.mat"
    if file_sha256(mat) != SOURCE_MAT_SHA256:
        raise ValueError("Pinned Otter MAT identity differs")
    torch.set_num_threads(1)
    rao = load_otter(mat)
    vessel = scipy.io.loadmat(mat, simplify_cells=True)["vessel"]
    raw, headings = vessel["motionRAO"], vessel["headings"]
    seeds = [seed for spec in splits.values() for seed in spec["wave_seeds"]]
    waves = {seed: make_wave(seed, rao) for seed in seeds}
    duplicates = {seed: make_wave(seed, rao) for seed in seeds}
    from vessel_motion_source_checks import _digest_wave
    if any(_digest_wave(waves[seed]) != _digest_wave(duplicates[seed]) for seed in seeds):
        raise ValueError("Deterministic wave recomputation differs")
    summaries = {name: generate_split(name, spec, source_manifest, rao, raw, headings, waves)
                 for name, spec in splits.items()}
    save_json(OUTPUT_ROOT / "split_summary.json", dict(
        status="SOURCE_COMPUTATION_ONLY", final_method="NOT_COMPLETE", waves=14, trajectories=42,
        scenes=84, native_qualification=False, training_claim=False, split_registration=splits,
        splits=summaries,
        owner_review_required="Separately registered CPU budget, array/hash review, and CPU from_spec acceptance."))


def main():
    """Parse the sole CLI option and enforce a new exact repository output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if not args.output_dir.is_absolute() or args.output_dir.resolve() != OUTPUT_ROOT:
        parser.error(f"--output-dir must be the absolute new path {OUTPUT_ROOT}")
    OUTPUT_ROOT.mkdir(parents=False, exist_ok=False)
    try:
        generate()
    except Exception as error:
        if OUTPUT_ROOT.is_dir():
            save_json(OUTPUT_ROOT / "generation_failure.json", dict(
                status="FAIL", error_type=type(error).__name__, reason=str(error),
                final_method="NOT_COMPLETE"))
        raise


if __name__ == "__main__":
    main()
