"""Read-only recovery of a fully returned formal episode whose later export failed."""

import csv
import gzip
import hashlib
import json
import math
from pathlib import Path

from _cold_start_checks import check_sample
from _sea_deck_gap_analysis import episode_metrics

FIRST_SLOT = "formal/sea_deck_gap_dir000/62000/u020"
EXPORT_ERROR = repr(AttributeError("'int' object has no attribute 'startswith'"))


def _require(condition, detail):
    """Reject incomplete or conflicting evidence with its archival boundary."""
    if not condition:
        raise ValueError(f"Unverifiable formal export failure: {detail}")


def _read(path):
    """Read one saved JSON artifact."""
    return json.loads(path.read_text())


def _rows(path):
    """Read completed plain or gzip JSON lines, including the end-of-stream check."""
    with (gzip.open(path, "rt") if path.suffix == ".gz" else path.open()) as stream:
        return [json.loads(line) for line in stream]


def _sha256(path):
    """Hash the immutable artifact bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _verify_calls(events, spec):
    """Derive public calls from strict invoke, four callbacks, return groups."""
    prefix = ["physical", "physical", "initialization", "runtime", "policy", "admit", "initial"]
    _require([event["event"] for event in events[:len(prefix)]] == prefix,
             "unexpected initialization or first admission sequence")
    _require(all(events[i]["slot"] is None and events[i]["phase"] == "initialization"
                 for i in range(2)), "initialization callback phase")
    marker = events[2]
    _require(marker["physical_samples"] == marker["sdk_steps"] == 2
             and abs(marker["sdk_time_s"] - .02) <= 1e-7
             and marker["sync"]["before"] == marker["sync"]["after"],
             "startup solve accounting or synchronization")
    batch = events[len(prefix):-1]
    transitions = len(batch) // 6
    _require(1 <= transitions <= 250 and len(batch) == transitions * 6, "incomplete final call")
    for step in range(transitions):
        invoke, *physical, returned = batch[step * 6:step * 6 + 6]
        _require((invoke["event"], returned["event"]) == ("invoke", "return")
                 and invoke["step"] == returned["step"] == step + 1,
                 f"call {step + 1} lacks a matching return")
        _require(all(row["event"] == "physical" and row["phase"] == "policy_step"
                     for row in physical), f"call {step + 1} lacks four policy solves")
    _require(all(all(row[k] == v for k, v in spec.items()) for row in events[5:]),
             "duplicate or mixed admitted slot")
    native = [row for row in events if row["event"] == "physical"]
    _require(all(row["ordinal"] == i and abs(row["dt_s"] - .01) <= 1e-7
                 for i, row in enumerate(native, 1)), "native ordinal or duration")
    return transitions


def _verify_samples(samples, steps, initial, terminal, slot, prior_physical, tolerance):
    """Replay the complete native stream and link each original policy input and output."""
    solved = len(steps) * 4
    _require(len(samples) == solved + 2, "native audit lacks either reset or a solve")
    first, ending, reset = samples[0], samples[-2], samples[-1]
    _require((first["kind"], first["reset_kind"], first["episode_id"]) == ("reset", "public", 1)
             and (reset["kind"], reset["reset_kind"], reset["episode_id"]) == ("reset", "automatic", 2)
             and first["global_sample_id"] == 2 and reset["global_sample_id"] == ending["global_sample_id"],
             "missing initial or no-solve terminal reset")
    _require(first["observation"] == initial["observation"]
             and ending["observation"] == terminal["terminal_observation"],
             "first or terminal observation differs from native audit")
    state = {key: first[field] for key, field in (
        ("robot_pose", "body_pose_xyzw"), ("robot_twist", "body_twist_w"),
        ("deck_pose", "deck_pose_xyzw"), ("deck_twist", "deck_twist_w"), ("clock", "episode_time_s"),
    )}
    _require(state == initial["initial"], "admission state differs from audited reset")
    _require(terminal["success"] is True and terminal["reason"] == "success"
             and terminal["terminated"] is True and terminal["truncated"] is False
             and terminal["success_event_count"] == 1 and terminal["failure_event_count"] == 0
             and ending["evaluator"]["success"] and not ending["evaluator"]["failure"]
             and ending["evaluator"]["elapsed_s"] == terminal["elapsed_s"]
             and ending["truth"]["e_d"] == terminal["error_m"]
             and ending["truth"]["u_d"] == terminal["velocity_mps"],
             "terminal settlement differs from the last solved sample")

    residuals = {}
    for i, row in enumerate(samples):
        native_id = min(i, solved) + 2
        _require(row["slot"] == slot and row["contact_audit_version"] == 2
                 and row["global_sample_id"] == row["native_worker_ordinal"] == native_id
                 and row["total_native_physical"] == prior_physical + native_id
                 and row["sample_id"] == min(i, solved), "audit source or native charge differs")
        previous = samples[i - 1] if i else None
        source = None if row["kind"] == "reset" else samples[max(0, i - 2)]
        for key, value in check_sample(row, previous, tolerance, source=source).items():
            residuals[key] = max(residuals.get(key, 0.), value)

    for i, step in enumerate(steps):
        _require(step["step"] == i and step["observation"] == [samples[i * 4]["observation"]]
                 and len(step["physics"]) == 4, f"call {i + 1} trace input or solve count")
        for j, (saved, row) in enumerate(zip(step["physics"], samples[i * 4 + 1:i * 4 + 5], strict=True)):
            _require(row["kind"] == "solved" and row["invoked"] == i + 1 and row["returned"] == i
                     and step["action"] == [row["action"]], f"call {i + 1} action or audit phase")
            _require(
                saved["sample_id"] == row["sample_id"]
                and saved["force"] == [row["raw_contact_force_n"]]
                and saved["contact"] == [row["contact"]]
                and saved["ground_slab_force_n"] == [row["contact_readback"]["force_n"][1]]
                and saved["ground_slab_contact"] == [row["ground_contact"]]
                and saved["estimated_contact"] == [row["estimate"]["contact_estimate"]]
                and saved["estimate_sample_time_s"] == [row["consumed"]["sample_time_s"]]
                and saved["applied_force_b_n"] == [row["force_b_n"]]
                and saved["applied_torque_b_nm"] == [row["torque_b_nm"]],
                f"call {i + 1} substep {j + 1} trace/native mismatch",
            )
            _require(saved["success_event"] == [i == len(steps) - 1 and j == 3]
                     and saved["failed_terminal_event"] == [False],
                     "terminal event was not settled once on the final returned step")
    _require(math.isclose(math.fsum(step["reward"][0] for step in steps), terminal["return_"], abs_tol=1e-4),
             "public rewards differ from the terminal return")
    return residuals


def recover_export_failure(output, planned, prior, manifest, events):
    """Verify the first formal slot from its original complete pre-export artifacts."""
    from quadcopter_waypoint.landing_v2.checkpoint import digest

    output = Path(output)
    spec = planned[0]
    slot = spec["slot"]
    launch = _read(output / "launch.json")
    completion = _read(output / "completion.json")
    _require(slot == FIRST_SLOT and spec["kind"] == "formal" and spec["method"] == "u020"
             and manifest["contact_audit_version"] == 2
             and launch["slots"] == planned == manifest["formal_slots"]
             and launch["prior"] == dict(prior), "unexpected schedule or incoming ledger")
    _require(completion == dict(worker="formal", run_completed=False, source=manifest["source_commit"],
                               error=EXPORT_ERROR)
             and _read(output / "exit.json") == {"returncode": 0}, "different worker exit")
    log_path = output / "events.jsonl"
    _require(events == _rows(log_path), "caller event stream differs from archive")
    error = events[-1]
    stack = error.get("traceback", "")
    _require(error.get("event") == "technical_error" and error.get("error") == EXPORT_ERROR
             and all(fragment in stack for fragment in (
                 "landing_v2/runner.py", "in evaluate\n    config=task.cfg.to_dict(),",
                 "isaaclab/utils/dict.py", 'if key.startswith("__"):',
                 "AttributeError: 'int' object has no attribute 'startswith'",
             )), "different failure site")
    transitions = _verify_calls(events, spec)
    runtime, policy, initial = events[3]["details"], events[4], events[6]
    _require(policy["identity"] == manifest["checkpoint_identity"]
             and runtime["hashes"] == manifest["runtime_hashes"]
             and runtime["sdk_commit"] == manifest["isaaclab_commit"]
             and runtime["dependencies"] == manifest["dependencies"]
             and runtime["interpreter"] == manifest["interpreter"]
             and runtime["python"] == manifest["interpreter_version"]
             and runtime["model"] == manifest["model"]
             and runtime["args"] == launch["command"][1:]
             and runtime["gpu_dynamics"] is False and runtime["suppress_readback"] is False,
             "runtime or frozen checkpoint identity")
    seed = str(spec["seed"])
    trajectory = initial["trajectory"]
    _require(trajectory["wave"] == manifest["waves"][seed] and trajectory["response"] == manifest["sea_state"]
             and trajectory["statistics"] == manifest["motion_stats"][spec["profile"]][seed]
             and initial["sensor"] == dict(mode="sensor_emulated", latency_s=.02, reset_age_s=0., explicit_noise="none")
             and initial["fingerprint"] == digest(
                 {key: initial[key] for key in ("initial", "trajectory", "sensor", "observation")}
             ), "frozen input or replay fingerprint")

    episode_dir = output / slot
    episode_path, csv_path, trace_path = (episode_dir / name for name in (
        "episodes.json", "episodes.csv", "trace.jsonl.gz",
    ))
    _require(not (episode_dir / "manifest.json").exists() and not (episode_dir / "summary.json").exists(),
             "export did not fail at the recorded boundary")
    [terminal] = _read(episode_path)
    with csv_path.open(newline="") as stream:
        csv_rows = list(csv.DictReader(stream))
    _require(terminal["scenario_seed"] == spec["seed"] and terminal["env_id"] == 0
             and csv_rows == [{k: "" if v is None else str(v) for k, v in terminal.items()}],
             "original public terminal result or CSV differs")
    samples_path = output / "samples.jsonl.gz"
    samples, steps = _rows(samples_path), _rows(trace_path)
    _require(len(steps) == transitions, "public trace is truncated")
    residuals = _verify_samples(samples, steps, initial, terminal, slot, prior["physical"], manifest["tolerance"])
    metrics = episode_metrics(steps, terminal)
    proof = dict(
        status="RECOVERED_POST_EPISODE_SERIALIZATION", slot=slot, error=EXPORT_ERROR,
        transitions=transitions, physical=2 + 4 * transitions, initial_fingerprint=initial["fingerprint"],
        artifact_sha256={str(path.relative_to(output)): _sha256(path) for path in (
            output / "launch.json", log_path, samples_path, output / "completion.json", output / "exit.json",
            episode_path, csv_path, trace_path,
        )},
    )
    event = dict(
        spec, event="terminal", row=terminal, metrics=metrics, transitions=transitions,
        residuals=residuals, physical_samples=4 * transitions, trace=str(trace_path.relative_to(output)),
        trace_sha256=proof["artifact_sha256"][str(trace_path.relative_to(output))],
    )
    return event, proof
