"""Freeze, qualify, run, or reconstruct the bounded sea-deck diagnostic."""

import argparse
from collections import Counter
import fcntl
import gzip
import importlib.metadata
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import traceback

from _runtime import ROOT, bootstrap
from method_value_v1 import load_policy, policy_identity, sha256

BENCH = ROOT / "benchmarks/landing_v2/sea_deck_gap_v1"
HISTORY = ROOT / "benchmarks/landing_v2/stage_confirmation_v1"
HISTORIC_SHA = "7b633dc65ec20d74c32d81bb2656f9869fe482f1"
BUDGET = dict(formal=48, anchor=8, technical=4, attempts=60, transitions=15000, physical=64000)
INIT_RESERVE = 128
METHODS = ("u020", "rules")
ANCHORS = {"combined_centered_h090": [60000, 60001], "combined_centered_tilt5": [60039, 60049]}
DEPS = ("isaaclab", "isaacsim", "isaacsim-core", "torch", "numpy", "PyYAML", "rl-games",
        "gymnasium", "scipy", "matplotlib", "pytest")
ANCHOR_EVENTS = ("touch", "support_confirmed", "supervisor_lock", "unload_start", "unload_complete",
                 "zero_output", "hold_start", "hold_complete", "estimated_touch")


def save_json(path, value):
    """Write strict JSON and publish the artifact atomically once its content is complete."""
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def git(*args, cwd=ROOT):
    """Return stdout from a checked Git command in the requested checkout."""
    return subprocess.check_output(("git", *map(str, args)), cwd=cwd)


def slot_of(kind, profile, seed, method):
    """Build an immutable registration key with the fields repeated in every slot event."""
    return dict(kind=kind, profile=profile, seed=seed, method=method,
                slot=f"{kind}/{profile}/{seed}/{method}")


def slots(profiles, seeds):
    """Schedule adjacent paired methods for each seed in each registered cell."""
    return [slot_of("formal", profiles[str(direction)], seed, method)
            for direction in (0, 45, 90) for seed in seeds for method in METHODS]


def source_hashes():
    """Hash all tracked runtime source, configs, runner entry points, and directed tests."""
    paths = git("ls-files", "-z", "source", "configs", "scripts/landing", "scripts/rl_games",
                "benchmarks/sea_state/profiles.yaml", "tests/landing_v2",
                "tests/test_sea_state_motion.py", "tests/test_sea_state_profiles.py",
                "tests/test_sea_state_task_contract.py").decode().rstrip("\0").split("\0")
    return {path: sha256(ROOT / path) for path in paths}


def offline_identity(historic):
    """Verify checkpoint file/schema, exact CPU probe, model and both RMS hashes without Kit."""
    from quadcopter_waypoint.landing_v2.checkpoint import metadata

    expected = metadata()
    expected["physics_hash"] = historic["runtime_hashes"]["physics_hash"]
    if any(expected[key] != val for key, val in historic["runtime_hashes"].items()):
        raise ValueError("Offline schema and control differ from the historical contract")
    spec = historic["policies"]
    _, identity = load_policy(spec["candidate"], expected, spec["actor_input_rms_sha256"])
    return identity


def freeze(seeds, inventory_path, tests_path):
    """Write the independent registration from verified source, tests, history and common waves."""
    import torch
    from quadcopter_waypoint.landing_v2.sea_deck_motion import (
        SEA_DECK_PROFILES, make_wave, nominal_sea_state_config, make_trajectory,
    )

    if (BENCH / "manifest.json").exists():
        raise FileExistsError("Registration already frozen")
    torch.set_num_threads(1)
    inventory = json.loads(inventory_path.read_bytes())
    used = set(inventory["used_seeds"])
    first = next(n for n in range(62000, max(62000, max(used, default=0) + 1) + 1)
                 if not used.intersection(range(n, n + 8)))
    if seeds != list(range(first, first + 8)):
        raise ValueError("Seeds must be the first unused contiguous block in the inventory")
    historic = json.loads(git("show", f"{HISTORIC_SHA}:{HISTORY.relative_to(ROOT)}/manifest.json"))
    old_ledger = git("show", f"{HISTORIC_SHA}:{HISTORY.relative_to(ROOT)}/episodes.jsonl.gz")
    anchor_rows = {}
    for line in gzip.decompress(old_ledger).splitlines():
        saved = json.loads(line)
        name, seed, method = (saved[k] for k in ("profile", "seed", "method"))
        if seed not in ANCHORS.get(name, ()) or method not in ("candidate", "rules"):
            continue
        key = slot_of("anchor", name, seed, "u020" if method == "candidate" else method)["slot"]
        row = saved["terminal"]
        events = dict(saved["stage"]["events_s"])
        events["estimated_touch"] = (row["first_estimated_contact_s"]
                                     if row["first_estimated_contact_s"] >= 0 else None)
        anchor_rows[key] = dict(row={k: row[k] for k in ("success", "reason", "terminated",
                                "truncated", "first_contact_seen", "elapsed_s", "support_s",
                                "unload_s", "retention_s")}, events_s={k: events[k] for k in ANCHOR_EVENTS},
                                terminal_remaining_s=row["terminal_observation"][-1],
                                initial=saved["initial"], transitions=saved["returned"])
    anchor_slots = [slot_of("anchor", profile, seed, method)
                    for profile, group in ANCHORS.items() for method in METHODS for seed in group]
    if set(anchor_rows) != {slot["slot"] for slot in anchor_slots}:
        raise ValueError("Frozen historical anchor rows are missing")
    profiles = {str(k): v for k, v in SEA_DECK_PROFILES.items()}
    config = nominal_sea_state_config()
    waves = {str(n): make_wave(n, config) for n in seeds}
    motion_stats = {}
    for profile in profiles.values():
        motion_stats[profile] = {}
        for seed in seeds:
            trajectory = make_trajectory(1, "cpu", profile, sea_waves={seed: waves[str(seed)]},
                                         sea_config=config)
            trajectory.reset(torch.tensor([0]), [seed], torch.zeros(1, 3))
            stats = trajectory.statistics(0)
            if (not 0.04 < stats["clearance_lower_bound_m"] <= stats["ground_clearance_min_m"]
                    or stats["max_sampled_com_step_m"] >= .006
                    or stats["max_sampled_angle_step_rad"] >= .006):
                raise ValueError(f"Analytic geometry/continuity failed: {profile}/{seed}")
            motion_stats[profile][str(seed)] = stats
    if sys.executable != historic["interpreter"]:
        raise ValueError("Freeze requires the qualified interpreter")
    identity = offline_identity(historic)
    test_record = json.loads(tests_path.read_bytes())
    hashes = source_hashes()
    if test_record.get("exit_code") != 0 or test_record.get("source_sha256") != hashes:
        raise ValueError("Directed tests did not pass on the source being frozen")
    import hashlib
    manifest = dict(
        source_commit=git("rev-parse", "HEAD").decode().strip(), source_sha256=hashes,
        historical_commit=HISTORIC_SHA, historical_ledger_sha256=hashlib.sha256(old_ledger).hexdigest(),
        directed_tests=dict(path=str(tests_path.relative_to(ROOT)), sha256=sha256(tests_path)),
        seed_inventory=dict(path=str(inventory_path.relative_to(ROOT)), sha256=sha256(inventory_path)),
        checkpoint=historic["policies"], checkpoint_identity=identity,
        model=historic["model"], runtime_hashes=historic["runtime_hashes"],
        interpreter=historic["interpreter"], interpreter_version=sys.version,
        isaaclab_commit=historic["isaaclab_commit"], dependencies={p: importlib.metadata.version(p) for p in DEPS},
        profiles=profiles, seeds=seeds, sea_state=config, waves=waves, motion_stats=motion_stats,
        anchor_slots=anchor_slots, anchor_expected=anchor_rows, anchor_profiles=historic["profiles"],
        historical_missing_fields={"qualified_support_first_s": "NOT_AVAILABLE in frozen episode ledger"},
        formal_slots=slots(profiles, seeds), budget=BUDGET,
        technical_slots=[slot_of("technical", name, seeds[0], "zero-action-probe")
                         for name in profiles.values()],
        initialization_reserve_per_worker=INIT_RESERVE,
        tolerance=dict(pose=2e-6, twist=1e-6, observation=1e-5, reset_s=1e-6,
                       **dict(native_pose=1e-5, native_twist=2e-4,
                              event_s=.01, public_end_steps=1)),
        evidence_grade="ENGINEERING_SURROGATE_ONLY",
        stage="v2 CPU single environment, headless, sensor_emulated .02 s, .01/.04 s, 10 s",
        training=dict(PPO=0, BC=0, teacher=0, checkpoint_search=0, stage_special_comparison=0),
    )
    save_json(BENCH / "manifest.json", manifest)


def anchor_errors(actual, expected, tolerance):
    """Compare old events within one solve and enforce the stored category/reset contracts."""
    errors = []
    event_s = tolerance.get("event_s", .01) + 1e-6  # Float32 event timestamps.
    for key, value in expected["row"].items():
        got = actual["row"][key]
        same = (math.isclose(got, value, rel_tol=0, abs_tol=event_s)
                if isinstance(value, float) else got == value)
        if not same:
            errors.append(key)
    for key, value in expected["events_s"].items():
        got = actual["metrics"]["events_s"][key]
        if ((got is None) != (value is None)
                or got is not None and abs(got - value) > event_s):
            errors.append("events." + key)
    if abs(actual["transitions"] - expected["transitions"]) > tolerance.get("public_end_steps", 1):
        errors.append("transitions")
    if ("terminal_remaining_s" in expected and abs(actual["row"]["terminal_observation"][-1]
            - expected["terminal_remaining_s"]) > event_s):
        errors.append("terminal_remaining_s")
    got, prior = actual["initial"], expected["initial"]
    for key in ("sensor", "trajectory"):
        if key in prior and got[key] != prior[key]:
            errors.append("initial." + key)
    for label, fields in (("pose", ("robot_pose", "deck_pose")),
                          ("twist", ("robot_twist", "deck_twist")), ("reset_s", ("clock",))):
        for key in fields:
            if key in prior.get("initial", {}):
                a, b = got["initial"][key], prior["initial"][key]
                delta = (abs(a - b) if key == "clock" else
                         max(abs(x - y) for x, y in zip(a, b, strict=True)))
                if delta > tolerance[label]:
                    errors.append("initial." + key)
    if max(abs(x - y) for x, y in zip(got["observation"], prior["observation"], strict=True)
           ) > tolerance["observation"]:
        errors.append("observation")
    return errors


class Ledger:
    """Track native solves and reserve slots and public calls before those operations."""

    def __init__(self, stream, used, limits=None):
        """Bind the append-only stream and counts inherited from completed or interrupted phases."""
        self.stream = stream
        self.counts = Counter(used)
        self.limits = BUDGET if limits is None else limits
        self.active = None
        self.phase = "initialization"
        self.native_ticks = 0
        self.step_end = None
        self.seen = set()
        self.reset_error = None

    def record(self, event, **fields):
        """Append an event with slot identity while a slot is active."""
        row = {"event": event, **(self.active or {}), **fields}
        self.stream.write(json.dumps(row, allow_nan=False) + "\n")

    def begin(self, spec):
        """Reserve the next attempt before reset and reject duplicate or over-budget entries."""
        kind = spec["kind"]
        if self.counts["attempts"] >= self.limits["attempts"] or self.counts[kind] >= self.limits[kind]:
            raise ValueError("Attempt cap reached")
        if self.active or spec["slot"] in self.seen:
            raise ValueError("Duplicate or concurrent slot admission")
        self.active = spec
        self.seen.add(spec["slot"])
        self.phase = "reset"
        self.started_at = self.native_ticks
        self.invoked = self.returned = 0
        self.terminal = None
        self.record("admit")
        self.counts.update((kind, "attempts"))

    def on_physics(self, step_s):
        """Count raw positive-time PhysX steps, including startup and unexpected reset work."""
        if not math.isclose(step_s, .01, rel_tol=0, abs_tol=1e-7):
            self.reset_error = f"Unexpected PhysX solve dt: {step_s}"
        self.native_ticks += 1
        self.counts["physical"] += 1
        if self.counts["physical"] > self.limits["physical"]:
            self.reset_error = "Unexpected native step exceeded booked physical sample capacity"
        self.record("physical", slot=self.active["slot"] if self.active else None,
                    phase=self.phase, dt_s=step_s, ordinal=self.native_ticks)

    def reserve_policy_step(self):
        """Reserve one public call with room for all four physics solves."""
        if (not self.active or self.step_end is not None or self.invoked >= self.active.get("max_transitions", 250)
                or self.counts["transitions"] >= self.limits["transitions"]
                or self.counts["physical"] + 4 > self.limits["physical"]):
            raise ValueError("Transition or physical sample cap reached")
        self.counts["transitions"] += 1
        self.invoked += 1
        self.phase = "policy_step"
        self.step_end = self.native_ticks + 4
        self.record("invoke", step=self.invoked)

    def return_policy_step(self, task):
        """Reconcile four native callbacks against four ordered task sample records."""
        samples = task.extras["physics"]
        if (self.reset_error or self.native_ticks != self.step_end or len(samples) != 4
                or [s["sample_id"] for s in samples] != list(range(task._sim_step_counter - 3,
                                                                   task._sim_step_counter + 1))):
            raise ValueError("Native and task physics sample accounting disagree")
        self.returned += 1
        self.record("return", step=self.returned)
        self.step_end = None
        self.phase = "between_steps"

    def end(self):
        """Release the active slot after its completion event has been saved."""
        self.active = None
        self.step_end = None
        self.phase = "between_slots"

    def evaluation_step(self, panel, profile, seed, returned):
        """Implement the public runner ledger interface for precisely one admitted slot."""
        if (panel, profile, seed) != tuple(self.active[k] for k in ("slot", "profile", "seed")):
            raise ValueError("Public step does not belong to the active slot")
        if returned:
            self.return_policy_step(self.task)
        else:
            self.reserve_policy_step()

    def admit_episode(self, panel, profile, seed):
        """Save raw initial state and prevent unmatched second episodes before policy entry."""
        if (panel, profile, seed) != tuple(self.active[k] for k in ("slot", "profile", "seed")):
            raise ValueError("Unexpected public runner slot")
        self.initial = self.capture_initial_state()
        pair = (profile, seed)
        fingerprint = self.initial["fingerprint"]
        self.record("initial", **self.initial)
        if self.pairs.setdefault(pair, fingerprint) != fingerprint:
            raise ValueError(f"Reset/scenario pairing mismatch for {pair}")

    def capture_initial_state(self):
        """Return the realized reset fingerprint for the active historical profile."""
        return initial_state(self.task, self.active, self.manifest)

    def finish_episode(self, panel, profile, seed, success):
        """Capture the original end row while the task still owns terminal diagnostics."""
        row, = self.task.extras["episodes"]
        if row["success"] != success or self.invoked != self.returned:
            raise ValueError("Public and original terminal evidence disagree")
        self.terminal = row


def initial_state(task, spec, manifest, *, trajectory=None):
    """Fingerprint the native reset and causal observation alongside its motion registration."""
    from quadcopter_waypoint.landing_v2.checkpoint import digest

    state = task.get_debug_state()
    initial = {k: state[k][0].tolist() for k in ("robot_pose", "robot_twist", "deck_pose",
                                                "deck_twist", "clock")}
    obs = task._get_observations()["policy"][0].tolist()
    sensor = dict(mode=task.cfg.state_source, latency_s=task.cfg.sensor_latency_s,
                  reset_age_s=float(task.estimate.age_s[0]), explicit_noise="none")
    profile, seed = spec["profile"], spec["seed"]
    if (seed != int(task.scene_seed[0]) or initial["clock"] or any(initial["robot_twist"])
            or any(initial["deck_twist"]) or sensor["reset_age_s"] or len(obs) != 39
            or not all(map(math.isfinite, obs)) or obs[-1] != 10.0):
        raise ValueError("First-frame/native reset contract mismatch")
    if trajectory is None:
        if profile in manifest["profiles"].values():
            trajectory = dict(profile=task.trajectory.cfg, wave=manifest["waves"][str(seed)],
                              response=manifest["sea_state"], statistics=task.trajectory.statistics(0))
            if trajectory["statistics"] != manifest["motion_stats"][profile][str(seed)]:
                raise ValueError("The realized motion differs from its frozen metrics")
        else:
            trajectory = {k: getattr(task.trajectory, k)[0].tolist()
                          for k in ("origin", "velocity", "amplitude", "omega", "phase")}
            trajectory["profile"] = task.trajectory.cfg
    fields = dict(initial=initial, trajectory=trajectory, sensor=sensor, observation=obs)
    return dict(**fields, fingerprint=digest(fields))


def profile_options(manifest, spec):
    """Return the already serialized common wave only for new stochastic profiles."""
    seed = spec["seed"]
    if spec["profile"] in manifest["profiles"].values():
        return dict(sea_waves={seed: manifest["waves"][str(seed)]}, sea_config=manifest["sea_state"])
    return {}


def qualify_probe(env, journal, spec, manifest, destination):
    """Exercise full public reset and three native policy intervals for one stochastic direction."""
    import torch
    from quadcopter_waypoint.landing_v2.geometry import contact_state

    task = env.unwrapped
    seed, profile = spec["seed"], spec["profile"]
    journal.begin(spec)
    task.set_profile(profile, [seed], **profile_options(manifest, spec))
    tolerances = manifest["tolerance"]
    obs, _ = env.reset(seed=seed)
    first = initial_state(task, spec, manifest)
    pose, model_twist = task.trajectory.sample(task.driver.clock)
    state = task.get_debug_state()
    torch.testing.assert_close(state["deck_pose"], pose[:, [0, 1, 2, 4, 5, 6, 3]].float(),
                               atol=tolerances["pose"], rtol=0)
    native_before = task.driver.read_state()
    point = contact_state(task.estimate.body, native_before, task.vehicle)
    torch.testing.assert_close(point.e_d, obs["policy"][:, :3], atol=2e-6, rtol=0)
    torch.testing.assert_close(point.u_d, obs["policy"][:, 3:6], atol=2e-6, rtol=0)
    journal.record("initial", **first)
    samples = []
    for index in range(3):
        journal.reserve_policy_step()
        obs, reward, term, trunc, info = env.step(torch.zeros(1, 4))
        journal.return_policy_step(task)
        samples.append(dict(step=index, observation=obs["policy"].tolist(), physics=info["physics"]))
        check = task.get_debug_state()
        torch.testing.assert_close(check["deck_pose"], task.driver.targets,
                                   atol=tolerances["native_pose"], rtol=0)
        torch.testing.assert_close(check["deck_twist"], task.driver.twist,
                                   atol=tolerances["native_twist"], rtol=0)
        if (term.any() or trunc.any() or not torch.isfinite(obs["policy"]).all()
                or not math.isclose(float(task.driver.clock[0]), (index + 1) * .04, abs_tol=1e-9)
                or not math.isclose(float(task.estimate.age_s[0]), .02, abs_tol=1e-6)):
            raise ValueError("Native timeline, sensor delay or finite observation check failed")
    before_repeat = journal.native_ticks
    env.reset(seed=seed)
    repeat = initial_state(task, spec, manifest)
    if (repeat["fingerprint"] != first["fingerprint"] or before_repeat != journal.native_ticks
            or journal.native_ticks - journal.started_at != 3 * 4):
        raise ValueError("The repeated reset or reset physical sampling differs")
    destination.mkdir(parents=True)
    trace = destination / "probe.jsonl.gz"
    with gzip.open(trace, "wt") as stream:
        for sample in samples:
            stream.write(json.dumps(sample, allow_nan=False) + "\n")
    journal.record("technical_end", checks="PASS", analytic_reset_twist=model_twist[0].tolist(),
                   native_reset_twist=first["initial"]["deck_twist"],
                   physical_samples=journal.native_ticks - journal.started_at,
                   transitions=journal.returned, trace=str(trace.relative_to(destination.parents[3])),
                   trace_sha256=sha256(trace))
    journal.end()


def run_slot(env, journal, spec, policy, manifest, output):
    """Run an ordinary one-episode evaluation, then link its trace and derived terminal metrics."""
    from quadcopter_waypoint.landing_v2.runner import evaluate
    from _sea_deck_gap_analysis import episode_metrics

    journal.begin(spec)
    destination = output / spec["slot"]
    kwargs = profile_options(manifest, spec)
    evidence = evaluate(env, spec["profile"], policy, 1, spec["seed"], destination,
                        ledger=journal, panel=spec["slot"], profile_options=kwargs)
    trace = destination / "trace.jsonl.gz"
    with gzip.open(trace, "rt") as stream:
        metrics = episode_metrics([json.loads(line) for line in stream], journal.terminal)
    physical = journal.native_ticks - journal.started_at
    if not evidence["run_completed"] or physical != journal.returned * 4:
        raise ValueError("Slot completion or reset/solve accounting discrepancy")
    end = dict(row=journal.terminal, metrics=metrics, transitions=journal.returned,
               physical_samples=physical, trace=str(trace.relative_to(output)), trace_sha256=sha256(trace))
    journal.record("terminal", **end)
    if spec["kind"] == "anchor":
        errors = anchor_errors(dict(**end, initial=journal.initial),
                               manifest["anchor_expected"][spec["slot"]], manifest["tolerance"])
        journal.record("anchor_check", errors=errors)
        if errors:
            raise ValueError(f"Historical anchor mismatch: {spec['slot']} {errors}")
    journal.end()


def get_runtime(args, task, manifest):
    """Require the archived SDK and interpreter, resolved v2 contracts and unchanged vehicle."""
    import carb.settings
    import isaaclab
    from isaacsim.core.simulation_manager import SimulationManager
    from quadcopter_waypoint.landing_v2.checkpoint import metadata
    from quadcopter_waypoint.utils.deck_kinematic_motion import require_cpu_target_backend

    sdk = Path(isaaclab.__file__).resolve().parent
    sdk_commit = git("rev-parse", "HEAD", cwd=sdk).decode().strip()
    deps = {p: importlib.metadata.version(p) for p in DEPS}
    expected = metadata(task.cfg.to_dict())
    hashes = {k: expected[k] for k in manifest["runtime_hashes"]}
    model = dict(mass_kg=float(task.mass), gravity_mps2=list(task.cfg.sim.gravity))
    gpu_dynamics = SimulationManager.is_gpu_dynamics_enabled()
    suppress_readback = carb.settings.get_settings().get_as_bool("/physics/suppressReadback")
    require_cpu_target_backend(task.device, gpu_dynamics, suppress_readback)
    if (sdk_commit != manifest["isaaclab_commit"] or git("status", "--porcelain", cwd=sdk)
            or sys.executable != manifest["interpreter"] or deps != manifest["dependencies"]
            or sys.version != manifest["interpreter_version"] or not args.headless or args.video
            or task.sim.has_gui() or args.device != "cpu" or task.device != "cpu" or task.num_envs != 1
            or task.cfg.state_source != "sensor_emulated" or task.cfg.sensor_latency_s != .02
            or task.cfg.observation_noise_model is not None or task.cfg.action_noise_model is not None
            or (task.physics_dt, task.step_dt, task.cfg.episode_length_s, task.max_episode_length,
                task.evaluator.durations) != (.01, .04, 10., 250, (.12, .40, 1.))
            or hashes != manifest["runtime_hashes"] or model != manifest["model"]):
        raise ValueError("Resolved runtime differs from its frozen CPU/vehicle/control contract")
    return expected, dict(isaaclab=str(sdk), sdk_commit=sdk_commit, dependencies=deps,
                          interpreter=sys.executable, python=sys.version, hashes=hashes, model=model,
                          gpu_dynamics=gpu_dynamics, suppress_readback=suppress_readback,
                          args=sys.argv, resolved_config=task.cfg.to_dict())


def after_kit_launch(journal):
    """Subscribe to native step events before the task creates or resets the physics context."""
    from omni.physx import get_physx_interface

    if journal.counts["physical"] + INIT_RESERVE > BUDGET["physical"]:
        raise ValueError("Insufficient physics budget for initialization")
    journal.subscription = get_physx_interface().subscribe_physics_step_events(journal.on_physics)


def worker_options(parser):
    """Declare parent-supplied options consumed alongside the ordinary Kit arguments."""
    parser.add_argument("--sea-deck-worker", choices=("qualification", "formal"), required=True)
    parser.add_argument("--prior-counts", required=True)


def worker():
    """Execute a qualified phase and publish completion only after reconciling raw evidence."""
    parser = argparse.ArgumentParser(add_help=False)
    worker_options(parser)
    parser.add_argument("--output-dir", type=Path, required=True)
    raw, _ = parser.parse_known_args()
    output, stage = raw.output_dir, raw.sea_deck_worker
    manifest = json.loads((BENCH / "manifest.json").read_bytes())
    result = dict(run_completed=False, stage=stage)
    with (output / "events.jsonl").open("x", buffering=1) as stream:
        journal = Ledger(stream, json.loads(raw.prior_counts))
        journal.manifest = manifest
        journal.pairs = {}
        app = env = None
        try:
            args, app, env = bootstrap(worker_options, after_launch=lambda: after_kit_launch(journal))
            task = journal.task = env.unwrapped
            start_ticks = journal.native_ticks
            start_sdk = task.sim.current_time_step_index
            journal.record("initialization", physical_samples=start_ticks, sdk_steps=start_sdk)
            if not 1 <= start_ticks <= INIT_RESERVE or start_ticks != start_sdk or journal.reset_error:
                raise ValueError("Initialization physics accounting is not independently confirmed")
            expected, runtime = get_runtime(args, task, manifest)
            journal.record("runtime", details=json.loads(json.dumps(runtime, default=str)))
            policy_spec = manifest["checkpoint"]
            policy, identity = load_policy(policy_spec["candidate"], expected, policy_spec["actor_input_rms_sha256"])
            if identity != manifest["checkpoint_identity"]:
                raise ValueError("Strict offline and live checkpoint identity differ")
            journal.record("policy", identity=identity)
            task.envelope_diagnostics = True
            if stage == "qualification":
                for spec in manifest["technical_slots"]:
                    qualify_probe(env, journal, spec, manifest, output / spec["slot"])
                schedule = manifest["anchor_slots"]
            else:
                schedule = manifest["formal_slots"]
            for spec in schedule:
                run_slot(env, journal, spec, policy if spec["method"] == "u020" else "rules", manifest, output)
            if policy_identity(policy) != identity:
                raise ValueError("Frozen weights or RMS changed")
            if task.sim.current_time_step_index - start_sdk != journal.native_ticks - start_ticks:
                raise ValueError("Native physics totals differ from SDK simulation steps")
            before_close = journal.native_ticks
            journal.phase = "shutdown"
            env.close()
            env = None
            if journal.native_ticks != before_close:
                raise ValueError("Unexpected native solves while closing the environment")
            journal.record("session_end", counts=dict(journal.counts), native_ticks=journal.native_ticks)
            result.update(run_completed=True, counts=dict(journal.counts), source=manifest["source_commit"])
        except Exception as error:
            if not journal.seen and journal.counts["technical"] < BUDGET["technical"]:
                journal.begin(slot_of("technical", "initialization", -1, stage))
            journal.record("technical_error", error=repr(error), traceback=traceback.format_exc())
            traceback.print_exc()
            result["error"] = repr(error)
        finally:
            save_json(output / "completion.json", result)
            if env is not None:
                env.close()
            if app is not None:
                app.close()


def load_events(output):
    """Return the complete records in a journal, refusing truncated or malformed files."""
    return [json.loads(line) for line in (output / "events.jsonl").read_text().splitlines()]


def totals(events):
    """Compute all resource consumption from admissions, invokes and raw PhysX callbacks."""
    counts = Counter()
    for e in events:
        if e["event"] == "admit":
            counts.update((e["kind"], "attempts"))
        elif e["event"] == "invoke":
            counts["transitions"] += 1
        elif e["event"] == "physical":
            counts["physical"] += 1
    return dict(counts)


def validate_source(manifest):
    """Reject post-freeze source/test changes even when the current branch has new reports."""
    if source_hashes() != manifest["source_sha256"]:
        raise ValueError("Execution source, tests or config changed since freeze")
    for spec in (manifest["directed_tests"], manifest["seed_inventory"]):
        if sha256(ROOT / spec["path"]) != spec["sha256"]:
            raise ValueError("Independent pre-registration evidence changed")
    if git("status", "--porcelain", "--", "source", "configs", "scripts/landing", "scripts/rl_games"):
        raise ValueError("Execution source must be committed")


def phase_evidence(output, stage, manifest, prior):
    """Admit a completed phase from marked artifacts, full schedule, trace hashes and raw budgets."""
    events = load_events(output)
    spent = Counter(prior) + Counter(totals(events))
    summary = json.loads((output / "completion.json").read_bytes())
    if (not summary.get("run_completed") or summary.get("stage") != stage
            or summary.get("source") != manifest["source_commit"] or summary["counts"] != dict(spent)
            or any(spent[key] > limit for key, limit in BUDGET.items())
            or events[-1]["event"] != "session_end"
            or any(e["event"] == "technical_error" for e in events)):
        raise ValueError(f"{stage} has no valid worker completion and accounting evidence")
    registered = (manifest["technical_slots"] + manifest["anchor_slots"]
                  if stage == "qualification" else manifest["formal_slots"])
    if [e["slot"] for e in events if e["event"] == "admit"] != [s["slot"] for s in registered]:
        raise ValueError("Reached slots differ from the registration")
    completed = [e for e in events if e["event"] in ("terminal", "technical_end")]
    if [e["slot"] for e in completed] != [s["slot"] for s in registered]:
        raise ValueError("Terminal evidence differs from the registration")
    if any(sha256(output / e["trace"]) != e["trace_sha256"] for e in completed):
        raise ValueError("A required trajectory does not match its completion hash")
    checks = [e for e in events if e["event"] == "anchor_check"]
    if stage == "qualification" and ([e["slot"] for e in checks] !=
            [s["slot"] for s in manifest["anchor_slots"]] or any(e["errors"] for e in checks)):
        raise ValueError("Historical anchors did not pass")
    return dict(stage=stage, status="PASS", counts=dict(spent),
                ledger_sha256=sha256(output / "events.jsonl"), marker_sha256=sha256(output / "completion.json"),
                manifest_sha256=sha256(BENCH / "manifest.json"), source=manifest["source_commit"])


def run_phase(stage, output):
    """Run one exclusive Kit worker and require published, verifiable qualification and phase evidence."""
    manifest = json.loads((BENCH / "manifest.json").read_bytes())
    validate_source(manifest)
    if sha256(manifest["checkpoint"]["candidate"]["path"]) != manifest["checkpoint"]["candidate"]["sha256"]:
        raise ValueError("BLOCKED_CHECKPOINT: frozen checkpoint file changed")
    output.mkdir(parents=True, exist_ok=True)
    destination = output / stage
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prior = {}
        qualification = output / "qualification.json"
        if stage == "formal":
            evidence = phase_evidence(output / "qualification", "qualification", manifest, {})
            if json.loads(qualification.read_bytes()) != evidence:
                raise ValueError("Formal start requires unchanged, independently frozen qualification")
            prior = evidence["counts"]
            if (prior.get("transitions", 0) + 48 * 250 > BUDGET["transitions"]
                    or prior.get("physical", 0) + 48 * 1000 + INIT_RESERVE > BUDGET["physical"]):
                raise ValueError("Remaining budget cannot reserve all formal slots")
        destination.mkdir()
        first = manifest["anchor_slots"][0]
        command = [sys.executable, __file__, "--sea-deck-worker", stage, "--prior-counts",
                   json.dumps(prior), "--headless", "--device", "cpu", "--num-envs", "1",
                   "--profile", first["profile"], "--state-source", "sensor_emulated",
                   "--seed", str(first["seed"]), "--output-dir", str(destination)]
        save_json(destination / "launch.json", dict(command=command, cwd=str(ROOT)))
        with (destination / "kit.log").open("x") as log:
            process = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        save_json(destination / "exit.json", {"returncode": process.returncode})
        result = phase_evidence(destination, stage, manifest, prior)
        if process.returncode != 0:
            raise RuntimeError(f"{stage} worker also reported exit {process.returncode}")
        save_json(output / f"{stage}.json", result)


def main():
    """Dispatch a physics-independent freeze, test or rebuild, or a protected live phase."""
    if "--sea-deck-worker" in sys.argv:
        worker()
        return
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    frozen = commands.add_parser("freeze")
    frozen.add_argument("--seeds", nargs=8, type=int, required=True)
    frozen.add_argument("--inventory", type=lambda p: Path(p).resolve(), required=True)
    frozen.add_argument("--tests", type=lambda p: Path(p).resolve(), required=True)
    directed = commands.add_parser("directed")
    directed.add_argument("--record", type=Path, required=True)
    for name in ("qualification", "formal", "rebuild"):
        cmd = commands.add_parser(name)
        cmd.add_argument("--output-dir", type=lambda p: Path(p).resolve(), required=True)
        if name == "rebuild":
            cmd.add_argument("--report-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "freeze":
        freeze(args.seeds, args.inventory, args.tests)
    elif args.command == "directed":
        command = [sys.executable, "-m", "pytest", "-q", "tests/landing_v2",
                   "--ignore=tests/landing_v2/test_training.py",
                   "--ignore=tests/landing_v2/test_support_load_ppo.py",
                   "tests/test_deck_kinematic_motion.py",
                   "tests/test_sea_state_motion.py", "tests/test_sea_state_profiles.py",
                   "tests/test_sea_state_task_contract.py"]
        process = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
        sys.stdout.write(process.stdout + process.stderr)
        save_json(args.record, dict(command=command, exit_code=process.returncode,
                  stdout=process.stdout, stderr=process.stderr, source_sha256=source_hashes()))
        raise SystemExit(process.returncode)
    elif args.command == "rebuild":
        from _sea_deck_gap_analysis import rebuild

        rebuild(json.loads((BENCH / "manifest.json").read_bytes()),
                [args.output_dir / "qualification", args.output_dir / "formal"], args.report_dir)
    else:
        run_phase(args.command, args.output_dir)


if __name__ == "__main__":
    main()
