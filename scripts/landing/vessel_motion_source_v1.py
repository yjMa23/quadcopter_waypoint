"""Run registered vessel native qualification and frozen paired diagnostics."""

import argparse
from collections import Counter, deque
import fcntl
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
import zlib

import numpy as np
from scipy.spatial.transform import Rotation

from _cold_start_checks import check_sample, interval_twist, native_pose_error, vector_error
from cold_start_recovery_v1 import (
    H090, RecoveryLedger, evidence, evaluate_slot, identity, lines, probe, read_json,
    reservation, verify_sync,
)
from descent_stage_ablation_v1 import (
    BENCH as ABLATION_BENCH, EVIDENCE_ERRORS, METHOD_IDENTITIES, METHODS,
    ledger_prefix, stopped_phase,
)
from sea_deck_gap_v1 import (
    ROOT, bootstrap, get_runtime, git, initial_state, load_policy, policy_identity,
    save_json, sha256, source_hashes,
)

BENCH = ROOT / "benchmarks/landing_v2/vessel_motion_source_v1"
REGISTRATION = BENCH / "manifest.json"
GATE = BENCH / "qualification.json"
PHASES = ("qualification", "formal")
BUDGET = dict(attempts=40, technical=4, transitions=10000, physical=42000, formal=36)
BASE = "08a38eaca4841f4db125974d19fdd81671f0ea11"
HISTORICAL_CHARGES = dict(attempts=128, transitions=20205, physical=80858)
RAW = BENCH / "recorded"


def xyzw(pose):
    """Reorder an xyz/wxyz pose to the native PhysX xyz/xyzw layout."""
    return [*pose[:3], *pose[4:], pose[3]]


def check_vessel_sample(row, previous, tolerance, *, source, table, template):
    """Confirm one native row against the frozen motion and causal packet lineage."""
    residuals = check_sample(row, previous, tolerance, source=source)

    def check(label, actual, expected, limit, error=vector_error):
        """Apply the inherited absolute tolerance and retain this maximum component error."""
        value = error(actual, expected)
        if value > tolerance[limit]:
            raise ValueError(f"{label}: error={value:.9g} at {row.get('slot', '')} "
                             f"sample {row['episode_sample_id']}")
        residuals[label] = value

    index = row["episode_sample_id"]
    pose = xyzw(table["com_pose"][index])
    top = xyzw(table["top_pose"][index])
    check("registered COM pose", row["deck_pose_xyzw"], pose, "native_pose", native_pose_error)
    check("registered COM target", row["target_pose_xyzw"], pose, "native_pose", native_pose_error)
    check("registered deck-top pose", xyzw([*row["deck_top"]["p_w"], *row["deck_top"]["q_w"]]),
          top, "native_pose", native_pose_error)
    check("registered analytic COM twist", row["analytic_twist_w"], table["com_twist"][index], "native_twist")
    # Frozen float32 endpoints are what PhysX receives. Their SE(3) difference is
    # a separate velocity contract from the differentiated float64 RAO trajectory.
    twist = np.zeros(6) if index == 0 else interval_twist(
        np.asarray(xyzw(table["com_pose"][index - 1]), dtype=np.float32),
        np.asarray(pose, dtype=np.float32), .01,
    )
    check("registered interval twist", row["deck_twist_w"], twist, "native_twist")
    if index == 0:
        deck_rotation = Rotation.from_quat(top[3:])
        q = template["root_orientation_d_wxyz"]
        body_rotation = deck_rotation * Rotation.from_quat([*q[1:], q[0]])
        body_position = np.asarray(top[:3]) + deck_rotation.apply(template["root_offset_d_m"])
        check("registered reset root pose", row["body_pose_xyzw"], [*body_position, *body_rotation.as_quat()],
              "native_pose", native_pose_error)
    return residuals


class VesselInputs:
    """Load byte-bound endpoint artifacts and share the same comparisons in live and offline use."""

    def __init__(self, manifest):
        """Resolve registered slots and load their table axes from the archived NPZ files."""
        from quadcopter_waypoint.landing_v2.vessel_deck_table import VesselDeckTable

        self.manifest = manifest
        self.slots = {spec["slot"]: spec for phase in PHASES for spec in manifest["schedule"][phase]}
        self.tables = {}
        for scenario in manifest["scenarios"].values():
            binding = scenario["trajectory"]
            path = ROOT / binding["path"]
            if path in self.tables:
                continue
            if sha256(path) != binding["sha256"]:
                raise ValueError(f"Changed registered endpoints {path}")
            with np.load(path, allow_pickle=False) as artifact:
                table = {key: artifact[key] for key in ("time_s", "com_pose", "com_twist", "top_pose")}
            VesselDeckTable(table["time_s"], table["com_pose"], table["com_twist"], {})
            if table["top_pose"].shape != (1001, 7) or not np.isfinite(table["top_pose"]).all():
                raise ValueError(f"Invalid registered top poses {path}")
            self.tables[path] = table

    def scenario(self, spec):
        """Return the registered exogenous scenario for the supplied slot spec."""
        return self.manifest["scenarios"][spec["scenario_id"]]

    def template(self, spec):
        """Return the flight initialization template keyed separately from the wave seed."""
        return self.manifest["initial_templates"][str(spec["initial_state_seed"])]

    def table(self, spec):
        """Return the read-only-by-convention arrays for this slot's registered wave and angle."""
        return self.tables[ROOT / self.scenario(spec)["trajectory"]["path"]]

    def options(self, spec):
        """Bind one registered trajectory and template directly to the ordinary runner profile."""
        from quadcopter_waypoint.landing_v2.vessel_deck_table import VesselDeckTable

        scenario, table = self.scenario(spec), self.table(spec)
        cfg = dict(easy=False, target_xy_m=self.manifest["installation"]["target_xy_m"],
                   scenario_id=spec["scenario_id"], scene_fingerprint=spec["scene_fingerprint"],
                   wave_seed=spec["wave_seed"], initial_state_seed=spec["initial_state_seed"],
                   direction_deg=spec["direction_deg"], registered_table=scenario["trajectory"])
        return dict(vessel_trajectory=VesselDeckTable(table["time_s"], table["com_pose"], table["com_twist"], cfg),
                    vessel_initial_template=self.template(spec))

    def check(self, row, previous, tolerance, *, source):
        """Resolve slot evidence and apply independent native endpoint and packet comparisons."""
        spec = self.slots[row["slot"]]
        return check_vessel_sample(row, previous, tolerance, source=source,
                                   table=self.table(spec), template=self.template(spec))


class VesselLedger(RecoveryLedger):
    """Retain existing budget and causal audit semantics with archive-bound reset provenance."""

    def capture_initial_state(self):
        """Bind the realized native reset and public observation to the committed scene definition."""
        spec = self.active
        return initial_state(self.task, spec, self.manifest, trajectory={
            **self.manifest["scenarios"][spec["scenario_id"]], "profile": self.task.trajectory.cfg,
        })


def validate_registration(manifest):
    """Require committed inputs, passing numerical validation and the frozen schedule before Kit."""
    import torch

    prior = json.loads(git("show", f"{BASE}:{(ABLATION_BENCH / 'manifest.json').relative_to(ROOT)}"))
    shared = ("runtime_hashes", "checkpoint_identity", "checkpoint", "model", "interpreter",
              "interpreter_version", "isaaclab_commit", "dependencies", "tolerance")
    schedule = manifest["schedule"]
    registered = git("show", f"HEAD:{REGISTRATION.relative_to(ROOT)}")
    source_manifest = BENCH / "source_manifest.json"
    numerical = BENCH / "numerical_validation.json"
    if (REGISTRATION.read_bytes() != registered
            or any(manifest[key] != prior[key] for key in shared)
            or manifest["budget"] != BUDGET or manifest["contact_audit_version"] != 2
            or manifest["historical_charges"] != HISTORICAL_CHARGES
            or manifest["source_sha256"] != source_hashes()
            or any(sha256(ROOT / filename) != expected for filename, expected in manifest["bindings"].items())
            or any(str(path.relative_to(ROOT)) not in manifest["bindings"] for path in (source_manifest, numerical))
            or read_json(numerical)["status"] != "PASS"
            or manifest["methods"] != METHOD_IDENTITIES or manifest["method_order"] != list(METHODS)
            or len(schedule["qualification"]) != 2 or len(schedule["formal"]) != 36
            or sys.executable != manifest["interpreter"]):
        raise ValueError("Runtime, source, registration or numerical prerequisites differ")
    scenarios = manifest["scenarios"]
    formal = [(spec["scenario_id"], spec["method"]) for spec in schedule["formal"]]
    if (len(scenarios) != 12 or len(set(formal)) != 36
            or formal != [(key, method) for key in sorted(scenarios) for method in METHODS]
            or any(spec["kind"] != "formal" for spec in schedule["formal"])
            or [spec["startup"] for spec in schedule["qualification"]] != ["cold", "warm"]
            or any((spec["kind"], spec["method"], spec["max_transitions"]) != ("technical", "u020", 5)
                   for spec in schedule["qualification"])):
        raise ValueError("Vessel slot identity or pairing differs from the preregistered matrix")
    for spec in schedule["qualification"] + schedule["formal"]:
        scenario = scenarios[spec["scenario_id"]]
        keys = ("scene_fingerprint", "wave_seed", "initial_state_seed", "direction_deg")
        if spec["seed"] != spec["initial_state_seed"] or any(spec[key] != scenario[key] for key in keys):
            raise ValueError("Vessel slot and scenario fingerprints differ")
    torch.set_num_threads(1)
    identity(manifest)


def worker_options(parser):
    """Add the parent-authorized vessel phase argument to the existing Kit bootstrap."""
    parser.add_argument("--vessel-worker", choices=PHASES, required=True)


def worker():
    """Execute one admitted Kit phase with exact solve and public-step accounting."""
    parser = argparse.ArgumentParser(add_help=False)
    worker_options(parser)
    parser.add_argument("--output-dir", type=Path, required=True)
    raw, _ = parser.parse_known_args()
    phase, output = raw.vessel_worker, raw.output_dir
    manifest = read_json(REGISTRATION)
    launch = read_json(output / "launch.json")
    if (output != RAW / phase or launch["parent_pid"] != os.getppid() or launch["cwd"] != str(ROOT)
            or launch["command"][2:] != sys.argv[1:] or launch["manifest_sha256"] != sha256(REGISTRATION)
            or launch["slots"] != manifest["schedule"][phase]
            or (phase == "formal" and launch["qualification_sha256"] != sha256(GATE))):
        raise ValueError("The worker requires a committed and parent-admitted vessel phase")
    reservation(launch["prior"], launch["slots"], 1, BUDGET)
    inputs = VesselInputs(manifest)
    app = env = None
    result = dict(worker=phase, run_completed=False, source=manifest["source_commit"])
    with (output / "events.jsonl").open("x", buffering=1) as events, gzip.open(
        output / "samples.jsonl.gz", "xt", compresslevel=3,
    ) as audit:
        journal = VesselLedger(events, audit, launch["prior"], manifest, sample_check=inputs.check)
        try:
            def subscribe():
                """Count all completed native solves, starting before the task creates its scene."""
                from omni.physx import get_physx_interface

                journal.subscription = get_physx_interface().subscribe_physics_on_step_events(
                    journal.on_physics, False, 0,
                )

            args, app, env = bootstrap(worker_options, after_launch=subscribe)
            task = journal.task = env.unwrapped
            verify_sync(task.cold_start_sync, task.sim.current_time,
                        task.sim.current_time_step_index, journal.native_ticks)
            journal.record("initialization", sync=task.cold_start_sync, physical_samples=journal.native_ticks,
                           sdk_steps=task.sim.current_time_step_index, sdk_time_s=task.sim.current_time)
            expected, runtime = get_runtime(args, task, manifest)
            journal.record("runtime", details=json.loads(json.dumps(runtime, default=str)))
            checkpoint = manifest["checkpoint"]
            policy, observed_identity = load_policy(checkpoint["candidate"], expected,
                                                    checkpoint["actor_input_rms_sha256"])
            if observed_identity != manifest["checkpoint_identity"] or task.planner.descent_decoupled:
                raise ValueError("Strict frozen policy identity or default dispatch differs")
            journal.record("policy", identity=observed_identity)
            task.cold_start_audit = journal.audit
            task.envelope_diagnostics = True
            for spec in launch["slots"]:
                journal.begin(spec)
                method = manifest["methods"][spec["method"]]
                journal.record("method", identity=method)
                options = inputs.options(spec)
                task.planner.descent_decoupled = method["descent_decoupled"]
                try:
                    if phase == "qualification":
                        probe(env, journal, spec, policy, profile_settings=options)
                    else:
                        selected = "rules" if method["policy"] == "rules" else policy
                        evaluate_slot(env, journal, spec, policy, output, evaluator_policy=selected,
                                      profile_settings=options)
                finally:
                    task.planner.descent_decoupled = False
                journal.end()
            if policy_identity(policy) != observed_identity or task.sim.current_time_step_index != journal.native_ticks:
                raise ValueError("Frozen policy tensors or native solve accounting changed")
            journal.phase = "shutdown"
            before = journal.native_ticks
            env.close()
            env = None
            if before != journal.native_ticks or journal.reset_error:
                raise ValueError("Unexpected native solve during shutdown")
            journal.record("session_end", counts=dict(journal.counts))
            result.update(run_completed=True, counts=dict(journal.counts))
        except Exception as error:
            journal.record("technical_error", error=repr(error), traceback=traceback.format_exc())
            result["error"] = repr(error)
            traceback.print_exc()
        finally:
            if env is not None:
                env.close()
            journal.subscription = None
            # Kit can exit the process during app.close, so seal the audit before handing it control.
            audit.close()
            save_json(output / "completion.json", result)
            if app is not None:
                app.close()


def export_stop(manifest, inputs):
    """Charge and independently validate the observable prefix of the original qualification."""
    archived = RAW / "qualification-export-stop"
    original = BENCH / "initial_manifest.json"
    previous = read_json(original)
    planned = previous["schedule"]["qualification"]
    if planned != manifest["schedule"]["qualification"]:
        raise ValueError("Qualification retry must reuse the original probes")
    launch = read_json(archived / "launch.json")
    original_gate = read_json(BENCH / "qualification_export_stop.json")
    completion = read_json(archived / "completion.json")
    events = list(lines(archived / "events.jsonl"))
    admissions = [row["slot"] for row in events if row["event"] == "admit"]
    technical_ends = {row["slot"]: row for row in events if row["event"] == "technical_end"}
    spent = Counter(manifest["qualification_export_stop"]["charges"])
    data = stopped_phase("qualification-export-stop", archived, planned, original_gate["qualification"]["errors"])
    if (launch["manifest_sha256"] != sha256(original) or launch["slots"] != planned
            or completion["source"] != previous["source_commit"] or not completion["run_completed"]
            or completion["counts"] != dict(spent) or data["delta"] != dict(spent)
            or read_json(archived / "exit.json")["returncode"] != 0
            or admissions != [spec["slot"] for spec in planned]
            or [item["checks"] for item in technical_ends.values()] != ["PASS", "PASS"]
            or events[-1]["event"] != "session_end"):
        raise ValueError("Archived first qualification charges or online checks differ")
    decoder = zlib.decompressobj(wbits=31)
    payload = decoder.decompress((archived / "samples.jsonl.gz").read_bytes())
    complete_lines = payload.split(b"\n")[:-1]  # Discard the one incomplete final JSON record.
    if decoder.eof or len(complete_lines) != 41:
        raise ValueError("Archived gzip no longer matches the original export failure")
    previous_row = None
    recent = deque(maxlen=3)
    prefixes = {}
    residuals = {}
    for line in complete_lines:
        row = json.loads(line)
        index, slot = row["episode_sample_id"], row["slot"]
        if index == 0:
            recent.clear()
        prefix = prefixes.setdefault(slot, [])
        if index != len(prefix):
            raise ValueError("Unexpected gap in archived qualification samples")
        source = recent[-min(2, len(recent))] if recent else None
        observed = inputs.check(row, previous_row, manifest["tolerance"], source=source)
        maxima = residuals.setdefault(slot, {})
        for key, value in observed.items():
            maxima[key] = max(maxima.get(key, 0.), value)
        prefix.append(index)
        previous_row = row
        recent.append(row)
    if list(map(len, prefixes.values())) != [21, 20] or residuals[admissions[0]] != technical_ends[admissions[0]]["residuals"]:
        raise ValueError("Archived qualification prefix disagrees with the original cold check")
    data.update(directory=str(archived.relative_to(ROOT)), status="TECHNICAL_STOP",
                replayed_samples_by_slot={slot: len(indexes) - 1 for slot, indexes in prefixes.items()},
                native_online_check="PASS", warm_samples_missing_from_archive=[20])
    return spent, data


def collect(manifest, *, replay=True):
    """Reconcile both phases, retaining the valid prefix and stopping at technical failure."""
    counts, settled, runs = Counter(), {}, {}
    inputs = VesselInputs(manifest)
    if "qualification_export_stop" in manifest:
        counts, runs["qualification-export-stop"] = export_stop(manifest, inputs)
    for phase in PHASES:
        directory = RAW / phase
        if not directory.exists():
            break
        slots = manifest["schedule"][phase]
        try:
            if phase == "formal" and read_json(directory / "launch.json")["qualification_sha256"] != sha256(GATE):
                raise ValueError("Formal launch differs from qualification gate")
            new_counts, completed, previews, run = evidence(
                phase, directory, slots, counts, manifest, replay=replay,
                manifest_path=REGISTRATION, sample_check=inputs.check,
            )
            if not run["errors"]:
                expected_methods = [dict(spec, event="method", identity=manifest["methods"][spec["method"]])
                                    for spec in slots]
                if [row for row in lines(directory / "events.jsonl") if row["event"] == "method"] != expected_methods:
                    raise ValueError("Method admission and registered dispatch differ")
                pair_hashes = {}
                for attempt in completed.values():
                    entry = attempt["initial"]
                    scenario_id = entry["scenario_id"]
                    if (entry["trajectory"]["scene_fingerprint"] != inputs.scenario(entry)["scene_fingerprint"]
                            or pair_hashes.setdefault(scenario_id, entry["fingerprint"]) != entry["fingerprint"]):
                        raise ValueError(f"Unpaired realized reset {scenario_id}")
                    attempt["directory"] = str(directory.relative_to(ROOT))
                if phase == "qualification":
                    fields = ("episode_sample_id", "global_sample_id", "deck_pose_xyzw", "deck_twist_w",
                              "analytic_twist_w", "command_interval_twist_w", "estimate")
                    run["reset_and_first_two_solves"] = {
                        slot: [{key: row[key] for key in fields} for row in group[:3]]
                        for slot, group in previews.items()
                    }
        except EVIDENCE_ERRORS as error:
            run = {"errors": [f"Phase reconciliation stopped: {error}"]}
        if run["errors"]:
            run = stopped_phase(phase, directory, slots, run["errors"])
            counts = counts + Counter(run["delta"])
            # Preserve auditable terminal prefixes without rerunning any admitted policy slot.
            entries, _ = ledger_prefix(directory / "events.jsonl", slot_kinds={spec["kind"] for spec in slots})
            initial = {row["slot"]: row for row in entries if row["event"] == "initial"}
            for row in entries:
                slot = row.get("slot")
                if row["event"] == "terminal" and slot in run["trace_terminals_before_stop"] and slot in initial:
                    settled[slot] = dict(initial=initial[slot], terminal=row,
                                         directory=str(directory.relative_to(ROOT)))
        else:
            counts = new_counts
            settled.update(completed)
        runs[phase] = dict(run, directory=str(directory.relative_to(ROOT)),
                           status="TECHNICAL_STOP" if run["errors"] else "PASS")
        if run["errors"]:
            break
    return counts, settled, runs


def gate_for(runs):
    """Return the immutable qualification receipt derived only from the technical phase."""
    run = runs.get("qualification")
    if run is None:
        return dict(status="PENDING", manifest_sha256=sha256(REGISTRATION))
    return dict(status=run["status"], manifest_sha256=sha256(REGISTRATION),
                native_tolerance=read_json(REGISTRATION)["tolerance"], qualification=run,
                first_export_stop=runs.get("qualification-export-stop"))


def run(phase):
    """Reserve startup and slot charges, then admit one exclusive frozen worker."""
    manifest = read_json(REGISTRATION)
    validate_registration(manifest)
    VesselInputs(manifest)
    RAW.mkdir(exist_ok=True)
    output = RAW / phase
    with (ROOT / ".git").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prior, _, runs = collect(manifest)
        fields = {}
        active = [name for name in runs if name in PHASES]
        if phase == "formal":
            if active != ["qualification"] or gate_for(runs)["status"] != "PASS" or read_json(GATE) != gate_for(runs):
                raise ValueError("Formal phase requires the replayed, passing native qualification")
            fields["qualification_sha256"] = sha256(GATE)
        elif active:
            raise ValueError("Native qualification already attempted")
        pending = PHASES[PHASES.index(phase):]
        reservation(prior, [spec for key in pending for spec in manifest["schedule"][key]], len(pending), BUDGET)
        specs = manifest["schedule"][phase]
        output.mkdir()
        command = [sys.executable, str(Path(__file__).resolve()), "--vessel-worker", phase, "--headless",
                   "--device", "cpu", "--num-envs", "1", "--profile", H090, "--seed", str(specs[0]["seed"]),
                   "--output-dir", str(output)]
        save_json(output / "launch.json", dict(command=command, parent_pid=os.getpid(), cwd=str(ROOT),
                                               slots=specs, prior=dict(prior), manifest_sha256=sha256(REGISTRATION),
                                               **fields))
        log_dir = ROOT / "outputs/landing_v2" / BENCH.name
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / f"{phase}.log"
        with log_path.open("x") as log:
            try:
                exit_status = dict(returncode=subprocess.run(command, cwd=ROOT, stdout=log,
                                                              stderr=subprocess.STDOUT).returncode)
            except OSError as error:
                exit_status = dict(returncode=None, error=str(error))
        save_json(output / "exit.json", exit_status)
        counts, _, runs = collect(manifest)
        if phase == "qualification":
            save_json(GATE, gate_for(runs))
        print(json.dumps(dict(phase=phase, status=runs[phase]["status"], errors=runs[phase]["errors"],
                              charges=dict(counts), kit_log=str(log_path)), allow_nan=False), flush=True)
        if runs[phase]["errors"]:
            raise SystemExit(1)


def main():
    """Dispatch one live phase, or rebuild native evidence without launching Kit."""
    if "--vessel-worker" in sys.argv:
        worker()
        return
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    live = commands.add_parser("run")
    live.add_argument("phase", choices=PHASES)
    rebuild = commands.add_parser("rebuild")
    rebuild.add_argument("--report-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "run":
        run(args.phase)
    else:
        counts, _, runs = collect(read_json(REGISTRATION))
        args.report_dir.mkdir(parents=True, exist_ok=True)
        save_json(args.report_dir / GATE.name, gate_for(runs))
        print(json.dumps(dict(charges=dict(counts), phases={k: v["status"] for k, v in runs.items()})))


if __name__ == "__main__":
    main()
