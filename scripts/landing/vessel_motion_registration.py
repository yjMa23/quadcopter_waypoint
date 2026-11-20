"""Prepare and preregister the fixed Otter wave, initialization, and slot product without Kit."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from cold_start_recovery_v1 import identity
from sea_deck_gap_v1 import ROOT, git, save_json, sha256, slot_of, source_hashes


BENCH = ROOT / "benchmarks/landing_v2/vessel_motion_source_v1"
REGISTRATION = BENCH / "manifest.json"
HISTORY = BENCH.with_name("descent_stage_ablation_v1")
BASE = "08a38eaca4841f4db125974d19fdd81671f0ea11"
METHODS = ("u020", "u020_descent_decoupled", "rules")
WAVE_SEEDS = (64000, 64001)
INITIAL_SEEDS = (62000, 62003)
DIRECTIONS = (0, 45, 90)
BUDGET = dict(attempts=40, technical=4, formal=36, transitions=10000, physical=42000)
HISTORY_COUNTS = dict(attempts=128, transitions=20205, physical=80858)
GEOMETRY = dict(cg_to_top_flu_m=[0., 0., .30], cuboid_thickness_m=.04, size_xy_m=[.50, .50],
                target_xy_m=[.04, -.03], cg_to_com_flu_m=[0., 0., .28],
                status="VIRTUAL_EXPERIMENT_INSTALLATION")


def read(path):
    """Read one strict repository JSON artifact."""
    return json.loads(path.read_bytes())


def common_translation(bottom, initial_height):
    """Find the smallest shared +U shift achieving 1 cm above the 1 cm ground slab."""
    shift = max(0., .02 - float(np.min(bottom)))
    if np.max(initial_height) + shift >= 2.5:
        raise ValueError("No common placement within the frozen maximum flight height")
    return shift


def scenario_key(wave, initial, direction):
    """Return the scene's stable ID independently of the three method identities."""
    return f"w{wave}-i{initial}-d{direction:03}"


def schedule(scenarios):
    """Order 36 formal rows in contiguous triplets and admit two separate startup probes."""
    def spec(kind, scene_id, method):
        """Bind the legacy runner seed to the initial-state seed and add immutable scene identity."""
        scene = scenarios[scene_id]
        initial, wave, direction = (scene[k] for k in ("initial_state_seed", "wave_seed", "direction_deg"))
        return dict(slot_of(kind, f"vessel_motion_w{wave}_dir{direction:03}", initial, method),
                    scenario_id=scene_id, initial_state_seed=initial, wave_seed=wave,
                    direction_deg=direction, scene_fingerprint=scene["scene_fingerprint"])

    cold = spec("technical", scenario_key(64000, 62000, 45), "u020")
    warm = spec("technical", scenario_key(64001, 62003, 90), "u020")
    return dict(qualification=[dict(cold, max_transitions=5, startup="cold"),
                               dict(warm, max_transitions=5, startup="warm")],
                formal=[spec("formal", key, method) for key in scenarios for method in METHODS])


def binding(path, archived_path):
    """Name an archive input by its canonical repository path and actual file digest."""
    return dict(path=archived_path.relative_to(ROOT).as_posix(), sha256=sha256(path))


def initial_templates():
    """Recreate the legacy seed+901 spawn draws in a neutral deck FLU frame."""
    from quadcopter_waypoint.landing_v2.checkpoint import digest
    from quadcopter_waypoint.landing_v2.motion import initial_root_offset

    templates = {}
    xy = GEOMETRY["target_xy_m"]
    for seed in INITIAL_SEEDS:
        offset = list(map(float, initial_root_offset(seed, False, xy)))
        # Body and deck coincide in attitude in the neutral frame. The virtual foot is 35 mm below the root.
        data = dict(initial_state_seed=seed, rng_seed=seed + 901, root_offset_d_m=offset,
                    root_orientation_d_wxyz=[1., 0., 0., 0.], root_twist_d=[0.] * 6,
                    initial_foot_error_d_m=[offset[0] - xy[0], offset[1] - xy[1], offset[2] - .035],
                    initial_foot_physical_relative_velocity_d_mps=[0.] * 3)
        templates[str(seed)] = dict(data, sha256=digest(data))
    return templates


def world_reset(archive, template):
    """Compose the neutral relative pose onto the native top frame, whose reset twist is zero."""
    p, q = archive["top_pose"][0, :3], archive["top_pose"][0, 3:]
    rotation = Rotation.from_quat(q[[1, 2, 3, 0]])
    robot_position = p + rotation.apply(template["root_offset_d_m"])
    return dict(robot_position_enu_m=robot_position.tolist(), robot_orientation_wxyz=q.tolist(),
                robot_twist_enu=[0.] * 6, deck_native_reset_twist_enu=[0.] * 6)


def coordinates(archive):
    """Return all cuboid-corner coordinates in ENU with the native COM as cuboid centre."""
    from itertools import product

    half = [.25, .25, .02]
    local = np.array(list(product(*[(-a, a) for a in half])))
    pose = archive["com_pose"]
    rotation = Rotation.from_quat(pose[:, [4, 5, 6, 3]])
    return pose[:, None, :3] + np.einsum("tij,kj->tki", rotation.as_matrix(), local)


def corner_vertical_speed_bound(rao, wave, source_direction):
    """Bound whole-window corner speed to extend sampled clearance between 100 Hz endpoints."""
    omega = np.asarray(wave["omega_rad_s"])
    slopes = np.abs(rao.interpolate(omega, source_direction)) * omega[:, None]
    maxima = (slopes * np.asarray(wave["amplitudes_m"])[:, None]).sum(axis=0)
    # Use the longest CG-to-corner arm and the sum of the three Euler-rate bounds.
    arm = math.hypot(.25, .25, .30)
    return float(maxima[2] + arm * maxima[3:].sum())


def trajectory_artifact(seed, direction, waves, time_s):
    """Sample four rigid points and the source six-axis response on the exact 100 Hz grid."""
    import torch
    from quadcopter_waypoint.landing_v2.vessel_motion import VesselDeckTrajectory

    motion = VesselDeckTrajectory(1, "cpu", direction, waves)
    motion.reset(torch.tensor([0]), [seed], torch.zeros((1, 3), dtype=torch.float64))
    time = torch.from_numpy(time_s)
    result = dict(time_s=time_s)
    for point, (pose, twist) in motion.sample_points(time).items():
        result[point + "_pose"] = pose.numpy()
        result[point + "_twist"] = twist.numpy()
    values, rates = motion.sample_source(time)
    result.update(source_values_fsd=values.numpy(), source_rates_fsd=rates.numpy())
    return result


def prepare(destination):
    """Build reproducible wave, pose and initial-state artifacts before any native startup."""
    import torch
    from quadcopter_waypoint.landing_v2.checkpoint import digest
    from quadcopter_waypoint.landing_v2.vessel_motion import load_otter, make_wave, source_direction_rad

    torch.set_num_threads(1)
    inputs = destination / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    rao = load_otter()
    waves = {seed: make_wave(seed, rao) for seed in WAVE_SEEDS}
    wave_refs = {}
    for seed, wave in waves.items():
        name = f"wave_{seed}.json"
        save_json(inputs / name, wave)
        wave_refs[seed] = binding(inputs / name, BENCH / "inputs" / name)

    templates = initial_templates()
    time = np.arange(1001, dtype=np.float64) / 100.
    archives = {(seed, direction): trajectory_artifact(seed, direction, waves, time)
                for seed in WAVE_SEEDS for direction in DIRECTIONS}
    bottom = {key: float(coordinates(row)[..., 2].min()) for key, row in archives.items()}
    speed_bound = {key: corner_vertical_speed_bound(rao, waves[key[0]], source_direction_rad(key[1]))
                   for key in archives}
    continuous_bottom = {key: bottom[key] - .005 * speed_bound[key] for key in archives}
    initial_height = np.array([world_reset(row, template)["robot_position_enu_m"][2]
                               for row in archives.values() for template in templates.values()])
    shift = common_translation(list(continuous_bottom.values()), initial_height)
    installation = dict(GEOMETRY, static_translation_enu_m=[0., 0., shift],
                        lowest_corner_before_shift_m=min(bottom.values()),
                        conservative_minimum_clearance_over_slab_m=min(continuous_bottom.values()) + shift - .01,
                        sampled_maximum_initial_root_height_m=float(initial_height.max() + shift))

    motions = {}
    for (seed, direction), archive in archives.items():
        for point in ("cg", "top", "com", "target"):
            archive[point + "_pose"][:, 2] += shift
        corner = coordinates(archive)
        if (not all(np.isfinite(row).all() for row in archive.values())
                or np.linalg.norm(corner[..., :2], axis=-1).max() >= 2.5):
            raise ValueError("Non-finite trajectory or deck corners outside the qualified XY boundary")
        name = f"trajectory_{seed}_dir{direction:03}.npz"
        np.savez_compressed(inputs / name, **archive)
        target_twist = archive["target_twist"]
        stats = dict(
            time_samples=len(time),
            deck_bottom_min_clearance_over_slab_m=float(corner[..., 2].min() - .01),
            corner_vertical_speed_upper_bound_mps=speed_bound[(seed, direction)],
            conservative_minimum_clearance_over_slab_m=continuous_bottom[(seed, direction)] + shift - .01,
            target_speed_max_mps=float(np.linalg.norm(target_twist[:, :3], axis=1).max()),
            target_angular_speed_max_rad_s=float(np.linalg.norm(target_twist[:, 3:], axis=1).max()),
            target_acceleration_fd_max_mps2=float(
                np.linalg.norm(np.diff(target_twist[:, :3], axis=0) * 100, axis=1).max()),
            source_motion_min=archive["source_values_fsd"].min(axis=0).tolist(),
            source_motion_max=archive["source_values_fsd"].max(axis=0).tolist(),
        )
        motions[(seed, direction)] = binding(inputs / name, BENCH / "inputs" / name), stats

    common = dict(installation=installation, sample_dt_s=.01, action_dt_s=.04, state_latency_s=.02,
                  deadline_s=10., required_hold_s=1., observation_dim=39, forward_speed_mps=0.,
                  fixed_mean_heading_enu_deg=0.)
    scenarios = {}
    for wave in WAVE_SEEDS:
        for initial in INITIAL_SEEDS:
            for direction in DIRECTIONS:
                template = templates[str(initial)]
                archive = archives[(wave, direction)]
                trajectory, stats = motions[(wave, direction)]
                expected = world_reset(archive, template)
                if np.linalg.norm(expected["robot_position_enu_m"][:2]) >= 2.5:
                    raise ValueError("Aircraft reset position outside the qualified XY boundary")
                scene = dict(wave_seed=wave, initial_state_seed=initial, direction_deg=direction,
                             source_direction_deg=round(math.degrees(source_direction_rad(direction)), 10),
                             trajectory=trajectory, wave=wave_refs[wave], wave_sha256=wave_refs[wave]["sha256"],
                             initial_template_sha256=template["sha256"], expected_native_reset=expected,
                             motion_statistics=stats)
                scenarios[scenario_key(wave, initial, direction)] = dict(
                    scene, scene_fingerprint=digest(dict(scene=scene, common=common)))
    slots = schedule(scenarios)
    registry = dict(common, initial_templates=templates, scenarios=scenarios, schedule=slots)
    save_json(destination / "scenarios.json", registry)
    with (destination / "slots.csv").open("w", newline="") as output:
        columns = list(slots["formal"][0]) + ["max_transitions", "startup"]
        writer = csv.DictWriter(output, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(slots["qualification"] + slots["formal"])
    return registry


def freeze(registered_source):
    """Bind reviewed source, passed preconditions and exact ordered slots before Kit may start."""
    first_manifest = BENCH / "initial_manifest.json"
    if REGISTRATION.exists() and (not first_manifest.is_file() or REGISTRATION.read_bytes() != first_manifest.read_bytes()):
        raise FileExistsError(REGISTRATION)
    if git("diff", "--name-only", registered_source, "--", "source", "configs", "scripts", "tests").strip():
        raise ValueError("Execution files differ from the registration's source commit")
    baseline_inputs = {}
    for name in ("manifest.json", "summary.json"):
        previous = HISTORY / name
        relative = previous.relative_to(ROOT).as_posix()
        if previous.read_bytes() != git("show", f"{BASE}:{relative}"):
            raise ValueError(f"Historical archive changed: {relative}")
        baseline_inputs[name] = read(previous)
    cumulative = baseline_inputs["summary.json"]["budget"]["cumulative"]
    if any(cumulative[key] != value for key, value in HISTORY_COUNTS.items()):
        raise ValueError("Historical accounting baseline differs")
    prior = baseline_inputs["manifest.json"]
    policy = identity(prior)
    observed = read(BENCH / "numerical_validation.json")
    if observed["status"] != "PASS":
        raise ValueError("Independent CPU numerical validation did not pass")
    registry = read(BENCH / "scenarios.json")
    sources = ("source_manifest.json", "numerical_validation.json", "directed.txt", "scenarios.json",
               "slots.csv", "inputs/wave_64000.json", "inputs/wave_64001.json")
    bindings = {str((BENCH / name).relative_to(ROOT)): sha256(BENCH / name) for name in sources}
    provenance = read(BENCH / "source_manifest.json")
    for artifact in provenance["immutable_files"]:
        path = BENCH / artifact["archive_path"]
        if sha256(path) != artifact["sha256"]:
            raise ValueError(f"Source archive identity differs: {path}")
        bindings[path.relative_to(ROOT).as_posix()] = artifact["sha256"]
    continuity = {}
    worst_case = dict(attempts=38, technical=2, formal=36, transitions=9010, physical=36044)
    if first_manifest.is_file():
        first = read(first_manifest)
        prior_gate = BENCH / "qualification_export_stop.json"
        exported = BENCH / "recorded" / "qualification-export-stop"
        stopped = read(prior_gate)
        charges = dict(attempts=2, technical=2, transitions=10, physical=42)
        if (stopped["status"] != "TECHNICAL_STOP" or stopped["manifest_sha256"] != sha256(first_manifest)
                or stopped["qualification"]["delta"] != charges
                or any(first[key] != value for key, value in registry.items())):
            raise ValueError("Technical continuation must preserve the original formal and qualification inputs")
        for path in (first_manifest, prior_gate, *sorted(exported.iterdir())):
            bindings[path.relative_to(ROOT).as_posix()] = sha256(path)
        continuity["qualification_export_stop"] = dict(
            initial_manifest_sha256=sha256(first_manifest), charges=charges,
            repair="Seal native gzip before Kit shutdown, then rerun the same two technical probes once.",
        )
        for key, spent in charges.items():
            worst_case[key] += spent
    inherited = ("checkpoint", "runtime_hashes", "model", "dependencies", "interpreter",
                 "interpreter_version", "isaaclab_commit", "tolerance", "methods")
    save_json(REGISTRATION, dict(
        **registry, **{k: prior[k] for k in inherited},
        protocol="LANDING_V2_VESSEL_MOTION_SOURCE_V1", source_commit=registered_source,
        baseline=BASE, source_sha256=source_hashes(), bindings=bindings, checkpoint_identity=policy,
        contact_audit_version=2, budget=BUDGET, historical_charges=HISTORY_COUNTS,
        method_order=list(METHODS), worker_order=["qualification", "formal"],
        initialization=dict(raw_solves_per_worker=2, flush_added_solves=0, public_reset_solves=0),
        worst_case=worst_case, **continuity,
        on_technical_failure="Stop remaining physics; preserve and reconcile the prefix. No implicit retries.",
        on_policy_failure="Keep the valid terminal outcome. Never substitute or rerun a slot.",
    ))


def main():
    """Dispatch CPU-only scenario generation or immutable preregistration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("prepare", "freeze"))
    parser.add_argument("--output-dir", type=Path, default=BENCH)
    parser.add_argument("--source-commit")
    args = parser.parse_args()
    if args.operation == "prepare":
        registry = prepare(args.output_dir)
        print(json.dumps(registry["installation"], sort_keys=True))
    else:
        if not args.source_commit:
            parser.error("freeze requires --source-commit")
        freeze(args.source_commit)


if __name__ == "__main__":
    main()
