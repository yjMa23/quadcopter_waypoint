"""Freeze, execute and replay the bounded descent-stage mapping experiment."""

import argparse
from collections import Counter
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import traceback
import zlib

from _formal_export_recovery import recover_export_failure
from _sea_deck_gap_analysis import episode_metrics
from cold_start_recovery_v1 import (
    CONTACT_BENCH, EXPORT_RECEIPT, H090, RecoveryLedger, evidence, evaluate_slot,
    identity, inherited, lines, read_json, reservation, trace_rows, verify_sync,
)
from sea_deck_gap_v1 import (
    ROOT, bootstrap, get_runtime, git, load_policy, policy_identity, save_json,
    sha256, slot_of, source_hashes, totals,
)

BENCH = CONTACT_BENCH.with_name("descent_stage_ablation_v1")
RECORDED = BENCH / "recorded"
REGISTRATION = BENCH / "manifest.json"
DEVELOPMENT_GATE = BENCH / "development_gate.json"
BASE = "61a00d60d3876a141155dc2d1e6ad36050fea219"
BUDGET = dict(development=6, independent=36, technical=2, attempts=44,
              transitions=11000, physical=46000)
HISTORY_COUNTS = dict(attempts=86, transitions=11890, physical=47594)
CANDIDATE = "u020_descent_decoupled"
METHODS = ("u020", CANDIDATE, "rules")
METHOD_IDENTITIES = {
    method: dict(policy="rules" if method == "rules" else "u020",
                 descent_decoupled=method == CANDIDATE) for method in METHODS
}
PHASES = ("development", "independent")
ANGLES = ("0", "45", "90")
DEV_SEEDS = (62003, 62000)
EVIDENCE_ERRORS = (OSError, EOFError, ValueError, KeyError, TypeError, IndexError, zlib.error)


def file_binding(path):
    """Return the repository-relative path and exact SHA-256 for an input artifact."""
    return dict(path=str(path.relative_to(ROOT)), sha256=sha256(path))


def frozen_history():
    """Read the closed qualification and export registration from the specified baseline."""
    old = inherited()
    bindings = {}
    documents = {}
    for name in ("manifest.json", "qualification.json", "summary.json", EXPORT_RECEIPT):
        path = CONTACT_BENCH / name
        binding = file_binding(path)
        if hashlib.sha256(git("show", f"{BASE}:{binding['path']}")).hexdigest() != binding["sha256"]:
            raise ValueError(f"Archived qualification binding changed: {path}")
        bindings[name], documents[name] = binding, read_json(path)
    registration, qualification, summary, receipt = (
        documents[name] for name in ("manifest.json", "qualification.json", "summary.json", EXPORT_RECEIPT)
    )
    if (qualification["status"] != "PASS" or registration["contact_audit_version"] != 2
            or qualification["physics_candidate_sha256"] != registration["physics_candidate_sha256"]
            or any(registration[k] != old[k] for k in ("runtime_hashes", "checkpoint_identity", "tolerance"))
            or receipt["manifest_sha256"] != bindings["manifest.json"]["sha256"]
            or receipt["remaining_slots"] != old["formal_slots"][1:]
            or any(summary["cross_round"][k] != value for k, value in HISTORY_COUNTS.items())):
        raise ValueError("Baseline qualification or 48-slot export gate is incompatible")
    return old, bindings, documents


def historical_development(manifest):
    """Return the verified archived controls and locations for only the six development pairs."""
    from quadcopter_waypoint.landing_v2.checkpoint import digest

    old, bindings, documents = frozen_history()
    if manifest.get("history", bindings) != bindings:
        raise ValueError("Paired controls differ from the frozen archive binding")
    prior, receipt, summary = (documents[name] for name in ("manifest.json", EXPORT_RECEIPT, "summary.json"))
    wanted = {slot_of("formal", manifest["profiles"][angle], seed, method)["slot"]
              for seed in DEV_SEEDS for angle in ANGLES for method in ("u020", "rules")}
    archive = CONTACT_BENCH / "recorded"
    first = archive / "formal"
    first_events = list(lines(first / "events.jsonl"))
    first_terminal, proof = recover_export_failure(
        first, old["formal_slots"], read_json(first / "launch.json")["prior"],
        {**old, **prior}, first_events,
    )
    if proof != receipt["first_slot"]:
        raise ValueError("Archived recovered control differs from its export receipt")
    [first_initial] = [row for row in first_events if row["event"] == "initial"]
    settled = {proof["slot"]: dict(initial=first_initial, terminal=first_terminal,
                                   directory=str(first.relative_to(ROOT)))}
    resumed = archive / "formal-resume"
    recorded = summary["runs"]["formal-resume"]
    for name, expected in recorded["artifact_sha256"].items():
        if sha256(resumed / name) != expected:
            raise ValueError(f"Archived formal evidence hash differs: {name}")
    for row in lines(resumed / "events.jsonl"):
        if row["event"] in ("initial", "terminal") and row["slot"] in wanted:
            group = settled.setdefault(row["slot"], dict(directory=str(resumed.relative_to(ROOT))))
            if row["event"] in group:
                raise ValueError(f"Duplicate archived control evidence: {row['slot']}")
            group[row["event"]] = row
    if settled.keys() != wanted:
        raise ValueError("Missing or additional archived development controls")
    for slot, attempt in settled.items():
        initial, terminal = attempt["initial"], attempt["terminal"]
        seed = str(initial["seed"])
        fields = {k: initial[k] for k in ("initial", "trajectory", "sensor", "observation")}
        trajectory = fields["trajectory"]
        if (initial["fingerprint"] != digest(fields) or trajectory["wave"] != old["waves"][seed]
                or trajectory["response"] != old["sea_state"]
                or trajectory["statistics"] != old["motion_stats"][initial["profile"]][seed]
                or terminal["row"]["scenario_seed"] != initial["seed"]
                or sha256(ROOT / attempt["directory"] / terminal["trace"]) != terminal["trace_sha256"]):
            raise ValueError(f"Archived control identity is inconsistent: {slot}")
    return settled


def development_fingerprints(manifest):
    """Verify that the two archived controls share each development enrollment fingerprint."""
    pairs = {}
    for attempt in historical_development(manifest).values():
        row = attempt["initial"]
        pair = (row["profile"], row["seed"])
        if pairs.setdefault(pair, row["fingerprint"]) != row["fingerprint"]:
            raise ValueError(f"Archived development reset fingerprints differ for {pair}")
    return pairs


def seed_inventory():
    """Search related archived and local run ledgers for the first unused block from 63000."""
    worktrees = [Path(row.removeprefix("worktree ")) for row in
                 git("worktree", "list", "--porcelain").decode().splitlines()
                 if row.startswith("worktree ")]
    roots = [root / dirname for root in worktrees for dirname in
             ("benchmarks/landing_v2", "benchmarks/sea_state", "outputs/landing_v2")]
    matches = {}
    scanned = 0
    seed_field = re.compile(r'"[\w-]*seed[\w-]*"\s*:\s*(\[[\d,\s-]*\]|\d+)')
    for root in roots:
        for path in root.rglob("*"):
            if (not path.is_file() or path.is_relative_to(BENCH)
                    or not re.fullmatch(r".*(?:manifest|inventory|summary|events|ledger|episodes|plan|launch)"
                                        r"\.(?:json|jsonl)(?:\.gz)?", path.name)):
                continue
            opener = gzip.open if path.suffix == ".gz" else open
            scanned += 1
            with opener(path, "rt") as stream:
                # Read pretty-printed seed lists across lines and stream large JSONL ledgers.
                records = stream if ".jsonl" in path.suffixes else [stream.read()]
                for record in records:
                    for field in seed_field.findall(record):
                        for token in re.findall(r"\d+", field):
                            if int(token) >= 63000:
                                matches.setdefault(token, set()).add(str(path))
    used = set(map(int, matches))
    first = next(seed for seed in range(63000, max(used | {63000}) + 2)
                 if not used.intersection(range(seed, seed + 4)))
    return list(range(first, first + 4)), dict(
        roots=[str(root) for root in roots], scanned_files=scanned,
        matches={k: sorted(value) for k, value in matches.items()})


def schedule(profiles, independent_seeds):
    """Return six development slots and 36 contiguous, three-method independent slots."""
    return {
        PHASES[0]: [slot_of(PHASES[0], profiles[angle], seed, CANDIDATE)
                    for seed in DEV_SEEDS for angle in ANGLES],
        PHASES[1]: [slot_of(PHASES[1], profiles[angle], seed, method)
                    for seed in independent_seeds for angle in ANGLES for method in METHODS],
    }


def common_source(hashes, historical):
    """Require the qualified common source except for the planner and explicit method dispatch."""
    exceptions = {
        "source/quadcopter_waypoint/quadcopter_waypoint/landing_v2/reference.py",
        "scripts/landing/cold_start_recovery_v1.py",
    }
    for path, expected in historical.items():
        if not path.startswith("tests/") and path not in exceptions and hashes.get(path) != expected:
            raise ValueError(f"Qualified common execution source changed: {path}")


def freeze(directed):
    """Freeze executable source, offline mechanism gate, waves, method identities and ordered outputs."""
    import torch
    from quadcopter_waypoint.landing_v2.checkpoint import digest
    from quadcopter_waypoint.landing_v2.sea_deck_motion import (
        make_trajectory, make_wave, nominal_sea_state_config,
    )

    if REGISTRATION.exists():
        raise FileExistsError(REGISTRATION)
    hashes = source_hashes()
    tests = read_json(directed)
    offline = BENCH / "offline_decomposition.json"
    decomposition = read_json(offline)
    if (tests["exit_code"] != 0 or tests["source_sha256"] != hashes
            or decomposition["qualification"]["status"] != "PASS" or len(decomposition["pairs"]) != 24
            or git("status", "--porcelain", "--", "source", "configs", "scripts/landing", "scripts/rl_games", "tests")):
        raise ValueError("Freeze requires committed execution source and passed directed and offline checks")
    torch.set_num_threads(1)
    old, bindings, documents = frozen_history()
    common_source(hashes, documents[EXPORT_RECEIPT]["source_sha256"])
    identity(old)
    if sys.executable != old["interpreter"] or nominal_sea_state_config() != old["sea_state"]:
        raise ValueError("Independent waves require the qualified interpreter and frozen response configuration")
    dev_fingerprints = development_fingerprints(old)
    seeds, inventory = seed_inventory()
    waves = {str(seed): make_wave(seed, old["sea_state"]) for seed in seeds}
    motion_stats = {profile: {} for profile in old["profiles"].values()}
    for profile, statistics in motion_stats.items():
        for seed in seeds:
            trajectory = make_trajectory(1, "cpu", profile, sea_waves={seed: waves[str(seed)]},
                                         sea_config=old["sea_state"])
            trajectory.reset(torch.tensor([0]), [seed], torch.zeros(1, 3))
            stats = trajectory.statistics(0)
            if (not .04 < stats["clearance_lower_bound_m"] <= stats["ground_clearance_min_m"]
                    or stats["max_sampled_com_step_m"] >= .006
                    or stats["max_sampled_angle_step_rad"] >= .006):
                raise ValueError(f"Analytic wave geometry or continuity differs for {profile}/{seed}")
            statistics[str(seed)] = stats
    planned = schedule(old["profiles"], seeds)
    projected = reservation({}, planned[PHASES[0]] + planned[PHASES[1]], len(PHASES), BUDGET)
    shared = {k: old[k] for k in (
        "profiles", "sea_state", "checkpoint", "checkpoint_identity", "runtime_hashes", "model",
        "interpreter", "interpreter_version", "isaaclab_commit", "dependencies", "tolerance", "training",
    )}
    manifest = dict(
        shared, protocol=BENCH.name, baseline=BASE, history=bindings, historical_charges=HISTORY_COUNTS,
        initialization=documents["manifest.json"]["initialization"], contact_audit_version=2,
        source_commit=git("rev-parse", "HEAD").decode().strip(), source_sha256=hashes,
        directed=file_binding(directed), offline=file_binding(offline), seed_inventory=inventory,
        development_seeds=list(DEV_SEEDS), independent_seeds=seeds, schedule=planned,
        method_order=list(METHODS), methods=METHOD_IDENTITIES, budget=BUDGET, worst_case=dict(projected),
        waves={**{str(n): old["waves"][str(n)] for n in DEV_SEEDS}, **waves},
        wave_sha256={k: digest(value) for k, value in waves.items()},
        motion_stats={profile: {**{str(n): old["motion_stats"][profile][str(n)] for n in DEV_SEEDS}, **stats}
                      for profile, stats in motion_stats.items()},
        archived_initial={f"{profile}/{seed}": fingerprint
                          for (profile, seed), fingerprint in dev_fingerprints.items()},
        outputs={phase: str((RECORDED / phase).relative_to(ROOT)) for phase in PHASES},
        evidence_grade="ENGINEERING_SURROGATE_ONLY",
    )
    save_json(REGISTRATION, manifest)
    return manifest


def validate(manifest):
    """Recheck frozen source, wave bytes, fixed schedule and physical execution bindings."""
    from quadcopter_waypoint.landing_v2.checkpoint import digest

    seeds = manifest["independent_seeds"]
    old = inherited()
    if (manifest["protocol"] != BENCH.name or manifest["baseline"] != BASE
            or manifest["source_sha256"] != source_hashes()
            or git("status", "--porcelain", "--", "source", "configs", "scripts/landing", "scripts/rl_games", "tests")
            or any(sha256(ROOT / spec["path"]) != spec["sha256"]
                   for spec in (manifest["directed"], manifest["offline"], *manifest["history"].values()))
            or sha256(manifest["checkpoint"]["candidate"]["path"]) != manifest["checkpoint"]["candidate"]["sha256"]
            or manifest["budget"] != BUDGET or manifest["contact_audit_version"] != 2
            or manifest["methods"] != METHOD_IDENTITIES or manifest["method_order"] != list(METHODS)
            or any(manifest[k] != old[k] for k in ("profiles", "sea_state", "checkpoint",
                                                   "checkpoint_identity", "runtime_hashes"))
            or manifest["development_seeds"] != list(DEV_SEEDS)
            or len(seeds) != 4 or seeds[0] < 63000 or seeds != list(range(seeds[0], seeds[0] + 4))
            or set(manifest["wave_sha256"]) != set(map(str, seeds))
            or manifest["schedule"] != schedule(manifest["profiles"], seeds)
            or any(manifest["waves"][str(seed)] != old["waves"][str(seed)] for seed in DEV_SEEDS)
            or any(digest(manifest["waves"][key]) != value for key, value in manifest["wave_sha256"].items())
            or manifest["outputs"] != {phase: str((RECORDED / phase).relative_to(ROOT)) for phase in PHASES}):
        raise ValueError("Experiment source, inputs, output paths or registration changed after freeze")


def worker_options(parser):
    """Declare the private worker phase for the existing bootstrap."""
    parser.add_argument("--ablation-worker", choices=PHASES, required=True)


def worker():
    """Run one admitted phase with the qualified native audit and a per-slot method switch."""
    parser = argparse.ArgumentParser(add_help=False)
    worker_options(parser)
    parser.add_argument("--output-dir", type=Path, required=True)
    raw, _ = parser.parse_known_args()
    phase, output = raw.ablation_worker, raw.output_dir
    manifest = read_json(REGISTRATION)
    validate(manifest)
    launch = read_json(output / "launch.json")
    if (output != ROOT / manifest["outputs"][phase] or launch["parent_pid"] != os.getppid()
            or launch["cwd"] != str(ROOT) or launch["command"][2:] != sys.argv[1:]
            or launch["manifest_sha256"] != sha256(REGISTRATION) or launch["slots"] != manifest["schedule"][phase]):
        raise ValueError("The worker requires a canonical frozen parent admission")
    if phase == PHASES[1]:
        gate = read_json(DEVELOPMENT_GATE)
        if (launch["development_gate_sha256"] != sha256(DEVELOPMENT_GATE)
                or gate["manifest_sha256"] != launch["manifest_sha256"]
                or gate["new_charges"] != launch["prior"] or gate["development"]["status"] != "PASS"):
            raise ValueError("Independent worker requires the frozen, passed development run")
    reservation(launch["prior"], launch["slots"], 1, BUDGET)
    result = dict(worker=phase, run_completed=False, source=manifest["source_commit"])
    app = env = None
    with (output / "events.jsonl").open("x", buffering=1) as log, gzip.open(
        output / "samples.jsonl.gz", "xt", compresslevel=3
    ) as audit:
        journal = RecoveryLedger(log, audit, launch["prior"], manifest)
        if phase == PHASES[0]:
            journal.pairs.update({(slot["profile"], slot["seed"]):
                                  manifest["archived_initial"][f"{slot['profile']}/{slot['seed']}"]
                                  for slot in launch["slots"]})
        try:
            def subscribe():
                """Count completed native physics steps before the task creates its scene."""
                from omni.physx import get_physx_interface

                journal.subscription = get_physx_interface().subscribe_physics_on_step_events(
                    journal.on_physics, False, 0
                )

            args, app, env = bootstrap(worker_options, after_launch=subscribe)
            task = journal.task = env.unwrapped
            verify_sync(task.cold_start_sync, task.sim.current_time,
                        task.sim.current_time_step_index, journal.native_ticks)
            journal.record("initialization", sync=task.cold_start_sync, physical_samples=journal.native_ticks,
                           sdk_steps=task.sim.current_time_step_index, sdk_time_s=task.sim.current_time)
            expected, runtime = get_runtime(args, task, manifest)
            journal.record("runtime", details=json.loads(json.dumps(runtime, default=str)))
            spec = manifest["checkpoint"]
            policy, got = load_policy(spec["candidate"], expected, spec["actor_input_rms_sha256"])
            if got != manifest["checkpoint_identity"] or task.planner.descent_decoupled:
                raise ValueError("Strict policy or default planner identity differs")
            journal.record("policy", identity=got)
            task.cold_start_audit = journal.audit
            task.envelope_diagnostics = True
            for slot in launch["slots"]:
                journal.begin(slot)
                method = manifest["methods"][slot["method"]]
                task.planner.descent_decoupled = method["descent_decoupled"]
                journal.record("method", identity=method)
                try:
                    evaluator_policy = "rules" if method["policy"] == "rules" else policy
                    evaluate_slot(env, journal, slot, policy, output, evaluator_policy=evaluator_policy)
                finally:
                    task.planner.descent_decoupled = False
                journal.end()
            if policy_identity(policy) != got or task.sim.current_time_step_index != journal.native_ticks:
                raise ValueError("Policy identity or SDK physics count changed")
            journal.phase = "shutdown"
            before = journal.native_ticks
            env.close()
            env = None
            if before != journal.native_ticks or journal.reset_error:
                raise ValueError("Unexpected native solve during shutdown")
            journal.record("session_end", counts=dict(journal.counts))
            result.update(run_completed=True, counts=dict(journal.counts))
        except Exception as error:
            if not journal.seen:
                journal.begin(launch["slots"][0])
            # Save fault context and leave technical reserve unused after any phase failure.
            journal.record("technical_error", error=repr(error), traceback=traceback.format_exc())
            result["error"] = repr(error)
            traceback.print_exc()
        finally:
            if env is not None:
                env.close()
            audit.close()
            journal.subscription = None
            save_json(output / "completion.json", result)
            if app is not None:
                app.close()


def branch_proof(directory, settled):
    """Replay the recorded raw/applied mapping and confirm eligible negative actions exercised it."""
    from _descent_stage_analysis import analyze_approach, native_episodes

    proof = {}
    for slot, samples in native_episodes(directory / "samples.jsonl.gz", settled):
        terminal = settled[slot]["terminal"]
        decoupled = terminal["method"] == CANDIDATE
        analysis, ticks = analyze_approach(samples, trace_rows(directory, terminal), decoupled=decoupled)
        exercised = sum(row["raw_a_z"] < -1e-6 and row["filtered_stage"] < 1 - 1e-6 for row in ticks)
        proof[slot] = dict(descent_decoupled=decoupled, eligible_negative_samples=exercised,
                           max_reconstruction_error=analysis.get("max_reconstruction_error"))
    if proof.keys() != settled.keys():
        raise ValueError("Incomplete method-mapping replay")
    return proof


def ledger_prefix(path, *, slot_kinds=(*PHASES, "technical")):
    """Read complete events through the first read or schema error for the registered slot kinds."""
    rows = []
    try:
        for row in lines(path):
            if not isinstance(row, dict) or not isinstance(row.get("event"), str):
                raise ValueError("Invalid event record")
            if row["event"] == "admit" and row.get("kind") not in slot_kinds:
                raise ValueError("Invalid slot admission record")
            rows.append(row)
    except EVIDENCE_ERRORS as error:
        return rows, f"Ledger stopped after {len(rows)} complete events: {error}"
    return rows, None


def stopped_phase(phase, directory, planned, errors):
    """Count observable work and retain verified trace terminals from before a technical stop."""
    events, bad_row = ledger_prefix(directory / "events.jsonl",
                                    slot_kinds={spec["kind"] for spec in planned})
    spent = Counter(totals(events))
    if not spent["attempts"] and (directory / "launch.json").is_file():
        # The parent reserved the first attempt before allowing the child to construct Kit.
        spent.update(("attempts", planned[0]["kind"]))
    errors = [*errors] + ([bad_row] if bad_row else [])
    returned = Counter(row.get("slot") for row in events if row["event"] == "return")
    physical = Counter(row.get("slot") for row in events if row["event"] == "physical")
    expected = {spec["slot"]: spec for spec in planned}
    finished = {}
    for terminal in (row for row in events if row["event"] == "terminal"):
        slot = terminal.get("slot")
        try:
            if (slot not in expected or any(terminal[k] != value for k, value in expected[slot].items())
                    or terminal["transitions"] != returned[slot]
                    or terminal["physical_samples"] != physical[slot]
                    or episode_metrics(trace_rows(directory, terminal), terminal["row"]) != terminal["metrics"]):
                raise ValueError("Trace terminal, registered slot or per-slot counts differ")
            finished[slot] = {k: terminal[k] for k in (
                "row", "metrics", "trace", "trace_sha256", "transitions", "physical_samples",
            )}
        except EVIDENCE_ERRORS as error:
            errors.append(f"Could not recover trace terminal {slot}: {error}")
    exit_path = directory / "exit.json"
    try:
        exit_status = read_json(exit_path) if exit_path.is_file() else {}
    except EVIDENCE_ERRORS as error:
        errors.append(f"Unreadable worker exit: {error}")
        exit_status = {}
    hashes = {path.name: sha256(path) for path in directory.iterdir() if path.is_file()}
    return dict(worker=phase, delta=dict(spent), errors=errors, returned=sum(returned.values()),
                physical_by_phase=dict(Counter(row.get("phase", "unknown") for row in events
                                               if row["event"] == "physical")),
                observed_counts_only=bool(bad_row or exit_status.get("returncode") != 0),
                artifact_sha256=hashes, exit=exit_status, trace_terminals_before_stop=finished)


def collect(manifest, *, replay=False):
    """Reconcile new attempts and raw counts, optionally replaying every native causal check."""
    counts, settled, runs = Counter(), {}, {}
    for phase in PHASES:
        directory = ROOT / manifest["outputs"][phase]
        if not directory.exists():
            break
        slots = manifest["schedule"][phase]
        prior = counts
        try:
            if phase == PHASES[1]:
                launch = read_json(directory / "launch.json")
                if launch["development_gate_sha256"] != sha256(DEVELOPMENT_GATE):
                    raise ValueError("Archived independent launch no longer binds the development gate")
            counts, completed, _, run = evidence(
                phase, directory, slots, prior, manifest, replay=replay, manifest_path=REGISTRATION,
            )
        except EVIDENCE_ERRORS as error:
            completed, run = {}, {"errors": [f"Phase reconciliation stopped: {error}"]}
        if not run["errors"]:
            methods = [row for row in lines(directory / "events.jsonl") if row["event"] == "method"]
            expected = [dict(slot, event="method", identity=manifest["methods"][slot["method"]]) for slot in slots]
            if methods != expected:
                run["errors"].append(f"Recorded method admissions differ in {phase}")
            pairs = dict(manifest["archived_initial"]) if phase == PHASES[0] else {}
            for slot, attempt in completed.items():
                initial = attempt["initial"]
                pair = f"{initial['profile']}/{initial['seed']}"
                if pairs.setdefault(pair, initial["fingerprint"]) != initial["fingerprint"]:
                    run["errors"].append(f"Rebuilt reset/exogenous fingerprint mismatch: {pair}")
                attempt["directory"] = str(directory.relative_to(ROOT))
            if not run["errors"]:
                try:
                    run["mapping_replay"] = branch_proof(directory, completed)
                except EVIDENCE_ERRORS as error:
                    run["errors"].append(f"Recorded mapping verification failed: {error}")
        if run["errors"]:
            run = stopped_phase(phase, directory, slots, run["errors"])
            counts = Counter(prior) + Counter(run["delta"])
        runs[phase] = dict(run, directory=str(directory.relative_to(ROOT)),
                           status="TECHNICAL_STOP" if run["errors"] else "PASS")
        if run["errors"]:
            break
        settled.update(completed)
    return counts, settled, runs


def development_gate(run):
    """Construct the immutable independent admission from settled development evidence."""
    return dict(development=run, new_charges=run["delta"], manifest_sha256=sha256(REGISTRATION))


def report_qualification(manifest, *, replay, destination=BENCH, publish_gate=False, gate_error=None):
    """Publish phase and historical qualification receipts with reported charges and artifact hashes."""
    counts, _, runs = collect(manifest, replay=replay)
    if PHASES[0] in runs and runs[PHASES[0]]["status"] == "PASS":
        gate = development_gate(runs[PHASES[0]])
        try:
            if DEVELOPMENT_GATE.is_file():
                if read_json(DEVELOPMENT_GATE) != gate:
                    raise ValueError("Persisted gate differs from settled development evidence")
            elif publish_gate:
                save_json(DEVELOPMENT_GATE, gate)
            else:
                raise ValueError("Persisted development gate is missing")
        except EVIDENCE_ERRORS as error:
            gate_error = gate_error or f"Development gate verification failed: {error}"
    status = "TECHNICAL_STOP" if gate_error or any(run["errors"] for run in runs.values()) else (
        "PASS" if len(runs) == len(PHASES) else "PENDING")
    report = dict(status=status, initialization=manifest["initialization"], contact_audit_version=2,
                  runs=runs, new_charges=dict(counts),
                  historical_charges=manifest["historical_charges"],
                  lifetime={k: counts[k] + value for k, value in manifest["historical_charges"].items()},
                  budget=BUDGET, manifest_sha256=sha256(REGISTRATION))
    if gate_error:
        report["gate_error"] = gate_error
    destination.mkdir(parents=True, exist_ok=True)
    save_json(destination / "qualification.json", report)
    return report


def run(phase):
    """Reserve worst-case charges, launch one worker, and stop on technical or pairing errors."""
    manifest = read_json(REGISTRATION)
    validate(manifest)
    RECORDED.mkdir(exist_ok=True)
    output = ROOT / manifest["outputs"][phase]
    with (ROOT / ".git").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        counts, _, runs = collect(manifest)
        required = list(PHASES[:PHASES.index(phase)])
        if list(runs) != required or any(run["errors"] for run in runs.values()):
            raise ValueError("An independent phase requires a settled development phase and no prior technical stop")
        gate = {}
        if phase == PHASES[1]:
            try:
                if read_json(DEVELOPMENT_GATE) != development_gate(runs[PHASES[0]]):
                    raise ValueError("The development gate differs from replayed prior evidence")
                gate["development_gate_sha256"] = sha256(DEVELOPMENT_GATE)
            except EVIDENCE_ERRORS as error:
                message = f"Independent admission refused: {error}"
                report_qualification(manifest, replay=False, gate_error=message)
                raise ValueError(message) from error
        remaining = PHASES[PHASES.index(phase):]
        reservation(counts, [slot for key in remaining for slot in manifest["schedule"][key]],
                    len(remaining), BUDGET)
        slots = manifest["schedule"][phase]
        output.mkdir()
        command = [sys.executable, str(Path(__file__).resolve()), "--ablation-worker", phase, "--headless",
                   "--device", "cpu", "--num-envs", "1", "--profile", H090, "--seed", str(slots[0]["seed"]),
                   "--output-dir", str(output)]
        save_json(output / "launch.json", dict(command=command, parent_pid=os.getpid(), cwd=str(ROOT),
                                               slots=slots, prior=dict(counts), manifest_sha256=sha256(REGISTRATION),
                                               **gate))
        log_dir = ROOT / "outputs/landing_v2" / BENCH.name
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / f"{phase}.log"
        with log_path.open("x") as log:
            try:
                exit_status = dict(returncode=subprocess.run(
                    command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                ).returncode)
            except OSError as error:
                exit_status = dict(returncode=None, error=str(error))
        save_json(output / "exit.json", exit_status)
        receipt = report_qualification(manifest, replay=phase == PHASES[0],
                                       publish_gate=phase == PHASES[0])
        print(json.dumps(dict(phase=phase, receipt=receipt["runs"][phase], kit_log=str(log_path))), flush=True)
        if receipt["status"] == "TECHNICAL_STOP":
            raise SystemExit(1)


def main():
    """Dispatch immutable offline freeze, offline replay, or a serialized live phase."""
    if "--ablation-worker" in sys.argv:
        worker()
        return
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    register = commands.add_parser("freeze")
    register.add_argument("--directed", type=lambda path: Path(path).resolve(), required=True)
    live = commands.add_parser("run")
    live.add_argument("phase", choices=PHASES)
    rebuild = commands.add_parser("rebuild")
    rebuild.add_argument("--report-dir", type=Path, default=BENCH)
    args = parser.parse_args()
    if args.command == "freeze":
        manifest = freeze(args.directed)
        print(REGISTRATION, json.dumps(manifest["worst_case"]))
    elif args.command == "run":
        run(args.phase)
    else:
        report = report_qualification(read_json(REGISTRATION), replay=True, destination=args.report_dir)
        print(report["status"], json.dumps(report["new_charges"]))
        raise SystemExit(report["status"] != "PASS")


if __name__ == "__main__":
    main()
