"""Verify solved evidence and close the reset-consistency ledger without running Isaac."""

from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import sys

from prepare_reset import BASE, BENCH

sys.path.insert(0, str(BENCH.parent / "envelope_v1"))
from analyze import episode_metrics, stats

OUT = BENCH.parents[2] / "outputs/landing_v2/reset_consistency_v1"
MANIFEST = json.loads((BENCH / "manifest.json").read_text())
SESSIONS = ("before_n1", "before_n16", "after_n1", "after_n16", "nominal")


def save_json(name, value):
    """Serialize one derived audit artifact without changing the source logs."""
    (BENCH / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def save_gzip(name, rows):
    """Save deterministic gzip JSONL for evidence that is large or append-structured."""
    with (BENCH / name).open("wb") as file, gzip.GzipFile(fileobj=file, mode="wb", mtime=0) as stream:
        for row in rows:
            stream.write((json.dumps(row, allow_nan=False) + "\n").encode())


def read_session(session):
    """Reconstruct charged task activity and verify SDK solves and same-timestamp resets."""
    path = OUT / session
    runtime = json.loads((path / "summary.json").read_text()) if (path / "summary.json").exists() else {}
    ledger = path / "ledger.jsonl"
    events = [json.loads(line) for line in ledger.read_text().splitlines()] if ledger.exists() else []
    totals = Counter()
    open_step = open_reset = None
    startup = None
    for event in events:
        kind = event["event"]
        if kind == "start":
            startup = event
        elif kind == "step_invoke":
            if open_step is not None:
                raise ValueError("Overlapping policy steps")
            open_step = event
            totals["step_calls"] += 1
            totals["charged_transitions"] += event["envs"]
        elif kind == "step_exit":
            if open_step is None or open_step["attempt"] != event["attempt"]:
                raise ValueError("Policy step accounting mismatch")
            if event["returned"]:
                totals["returned_transitions"] += event["envs"]
                n = MANIFEST["runtime"]["decimation"]
                if (event["physics_calls"] != n or event["physics_returns"] != n
                        or event["physics_counter"] - open_step["physics_counter"] != n
                        or abs(event["sim_time_s"] - open_step["sim_time_s"] - .04) > 1e-7):
                    raise ValueError("Public step's solved interval does not match the frozen configuration")
            totals["physics_calls"] += event["physics_calls"]
            totals["physics_returns"] += event["physics_returns"]
            totals["solved_row_intervals"] += event["physics_returns"] * event["envs"]
            open_step = None
        elif kind == "reset_invoke":
            if open_reset is not None:
                raise ValueError("Overlapping task resets")
            open_reset = event
            totals["reset_calls"] += 1
            totals["reset_affected_rows"] += len(event["ids"])
            totals["auto_reset_calls"] += int(open_step is not None)
        elif kind == "reset_exit":
            if open_reset is None or open_reset["ids"] != event["ids"]:
                raise ValueError("Task reset accounting mismatch")
            if event["returned"]:
                totals["reset_returns"] += 1
                if any(event[k] != open_reset[k] for k in ("physics_counter", "sim_time_s")):
                    raise ValueError("Reset advanced the simulation")
            open_reset = None
    totals["outstanding_steps"] = int(open_step is not None)
    totals["outstanding_resets"] = int(open_reset is not None)
    return dict(phase=session, runtime=runtime, events=events, totals=dict(totals),
                startup_sim_time_s=startup["sim_time_s"] if startup else None)


def chain(steps):
    """Verify and keep contiguous physical support, unload and zero-wrench hold intervals."""
    samples = [sample for step in steps for sample in step["physics"]]
    start = next(i for i, s in enumerate(samples) if s["actual_unload_s"][0] > 0.)
    end = next(i for i, s in enumerate(samples) if s["actual_unload_s"][0] >= .40 - 1e-9
               and s["scale"][0] <= 1e-7)
    hold = next(i for i, s in enumerate(samples) if s["zero_output_retention_s"][0] >= 1.0 - 1e-9)
    support = samples[start - 11:start + 1]
    unloading = samples[start:end + 1]
    retaining = samples[end + 1:hold + 1]
    if not (len(support) == 12 and all(s["safe"][0] for s in support)
            and support[-1]["true_support_s"][0] >= .12 - 1e-9
            and len(unloading) >= 40 and all(
                s["applied_terminal"][0] and s["contact"][0] for s in unloading)
            and len(retaining) == 100 and all(
                s["safe"][0] and s["scale"][0] <= 1e-7
                and max(map(abs, s["applied_force_b_n"][0])) <= 1e-12
                and max(map(abs, s["applied_torque_b_nm"][0])) <= 1e-12 for s in retaining)):
        raise ValueError("Physical success requires the full consecutive support, unload and retention chain")
    fields = ("safe", "contact", "applied_terminal", "scale", "true_support_s", "actual_unload_s",
              "zero_output_retention_s", "applied_force_b_n", "applied_torque_b_nm")
    return dict(fields=["sample_id", *fields], support_samples=len(support),
                unload_samples=len(unloading), retention_samples=len(retaining),
                samples=[[s["sample_id"], *[s[key][0] for key in fields]]
                         for s in samples[start - 11:hold + 1]])


def task_phase(samples):
    """Classify the phase at first fatal or the terminal solved sample."""
    if not samples:
        return "setup_or_reset"
    sample = next((row for row in samples if row["fatal"][0]), samples[-1])
    if sample["zero_output_retention_s"][0]:
        return "retention"
    if sample["actual_unload_s"][0] or sample["applied_terminal"][0]:
        return "handover_or_unload"
    return "contact_acquisition" if sample["contact"][0] else "approach"


def nominal_rows(session):
    """Join all 64 registered attempts with the original runner results and preserved traces."""
    registered = {(group["profile"], seed): (cohort, f'{group["profile"]}_{cohort}')
                  for group in MANIFEST["nominal"] for cohort in ("original", "fresh") for seed in group[cohort]}
    attempts, results, problems, exits = set(), {}, {}, Counter()
    for event in session["events"]:
        kind = event["event"]
        if kind == "attempt":
            key = (event["profile"], event["scenario_seed"])
            if key not in registered or key in attempts:
                raise ValueError(f"Unexpected or duplicate nominal attempt: {key}")
            attempts.add(key)
        elif kind == "terminal":
            key = (event["profile"], event["row"]["scenario_seed"])
            if key not in attempts or key in results:
                raise ValueError(f"Unexpected or duplicate nominal outcome: {key}")
            results[key] = event["row"]
        elif kind == "step_invoke":
            exits[tuple(event["attempt"])] += event["envs"]
        elif kind == "technical_error":
            if event["attempt"] is not None:
                problems[tuple(event["attempt"])] = event["error"]

    rows, chains, traces = [], [], {}
    path = OUT / "nominal"
    current_panel = None
    cursor = 0
    steps = []
    for (profile, seed), (cohort, panel) in registered.items():
        key = (profile, seed)
        if current_panel != panel:
            current_panel, cursor, steps = panel, 0, []
            trace = path / panel / "trace.jsonl.gz"
            if trace.exists():
                with gzip.open(trace, "rt") as stream:
                    steps = [json.loads(line) for line in stream]
                traces[panel] = dict(sha256=hashlib.sha256(trace.read_bytes()).hexdigest(),
                                     policy_steps=len(steps))
                if any(step["step"] != i or len(step["physics"]) != 4 for i, step in enumerate(steps)):
                    raise ValueError(f"Malformed trace for {panel}")
        default = dict(profile=profile, cohort=cohort, scenario_seed=seed,
                       transitions=exits[key], success=False, physical_chain_verified=False)
        if key in results:
            row = results[key]
            stop = cursor + row["transitions"]
            part = steps[cursor:stop]
            cursor = stop
            if row["transitions"] != exits[key] or not 0 < exits[key] <= MANIFEST["runtime"]["max_episode_steps"]:
                raise ValueError("Per-attempt cap or trace accounting mismatch")
            try:
                metrics = episode_metrics(row, part)
                if row["success"]:
                    chains.append(dict(profile=profile, scenario_seed=seed, **chain(part)))
                rows.append(dict(**(default | metrics | dict(physical_chain_verified=row["success"])),
                                 status="COMPLETED", terminal=row,
                                 failure_stage=(None if row["success"] else task_phase(
                                     [sample for step in part for sample in step["physics"]]))))
            except (ValueError, StopIteration) as exc:
                rows.append(dict(**(default | dict(success=bool(row["success"]))),
                                 status="EVIDENCE_ERROR", terminal=row, reason=row["reason"],
                                 error=repr(exc), failure_stage="evidence_verification"))
        elif key in attempts:
            rows.append(dict(**default, status="TECHNICAL_ERROR", reason="technical_error",
                             failure_stage="policy_or_step" if exits[key] else "setup_or_reset",
                             error=problems.get(key, "Attempt interrupted before terminal evidence"),
                             completion_time_s=MANIFEST["runtime"]["deadline_s"],
                             completion_time_margin_s=0.))
        else:
            rows.append(dict(**default, status="NOT_RUN"))
    if sum(row["transitions"] for row in rows) != session["totals"].get("charged_transitions", 0):
        raise ValueError("Unattributed nominal transition")
    return rows, chains, traces


def summarize(rows):
    """Report original/fresh coverage, terminal counts, failure stages and deadline margins."""
    tried = [row for row in rows if row["status"] != "NOT_RUN"]
    good = [row for row in tried if row["success"]]
    completed = [row for row in tried if row["status"] == "COMPLETED"]
    return dict(
        attempted=len(tried), successes=len(good), failures=len(tried) - len(good),
        not_run=len(rows) - len(tried), physical_chain_verified=sum(row["physical_chain_verified"] for row in tried),
        fatal=sum(row.get("reason") == "fatal" for row in tried),
        premature=sum(row.get("reason") == "premature_estimated_handover" for row in tried),
        non_success_control_abort=sum(row.get("terminal", {}).get("control_abort", False)
                                      and not row["success"] for row in tried),
        technical_or_evidence_errors=len(tried) - len(completed),
        failure_stages=dict(Counter(row["failure_stage"] for row in tried if row.get("failure_stage"))),
        completion_time_s=stats(row.get("completion_time_s") for row in tried),
        min_margin_s=min((row["completion_time_margin_s"] for row in tried
                          if "completion_time_margin_s" in row), default=None),
        by_cohort={cohort: dict(attempts=sum(row["cohort"] == cohort for row in tried),
                               successes=sum(row["cohort"] == cohort for row in good))
                   for cohort in ("original", "fresh")},
    )


def main():
    """Write checks, per-attempt records, and an immutable projection of the budget ledger."""
    sessions = [read_session(name) for name in SESSIONS]
    events = [dict(session=run["phase"], **event) for run in sessions for event in run["events"]]
    totals = sum((Counter(run["totals"]) for run in sessions), Counter())
    diagnostic = sum(run["totals"].get("charged_transitions", 0) for run in sessions[:-1])
    caps = MANIFEST["budget"]
    if diagnostic > caps["diagnostic_transitions"] or totals["charged_transitions"] > caps["total_transitions"]:
        raise ValueError("Run exceeded the registered budget")
    for path, old in MANIFEST["old_budgets"].items():
        file = BASE / path
        if hashlib.sha256(file.read_bytes()).hexdigest() != old["sha256"] or file.stat().st_mtime_ns != old["mtime_ns"]:
            raise ValueError(f"Prior budget changed: {path}")
    before = [{**run["runtime"], "session": run["phase"]} for run in sessions[:2]]
    after = [{**run["runtime"], "session": run["phase"]} for run in sessions[2:4]]
    evidence = [run["runtime"] for run in sessions if run["runtime"].get("run_completed")]
    frozen = all(run["frozen_after"] == run["frozen_before"] == evidence[0]["frozen_before"]
                 for run in evidence) if evidence else False
    reset_passed = (frozen and all(run.get("run_completed") and run.get("passed") is False for run in before)
                    and all(run.get("run_completed") and run.get("passed") is True for run in after))
    attempts, chains, traces = nominal_rows(sessions[-1])
    overall = summarize(attempts)
    if overall["attempted"] > caps["nominal_attempts"]:
        raise ValueError("Nominal attempt cap exceeded")
    nominal_passed = (reset_passed and sessions[-1]["runtime"].get("run_completed")
                      and overall["successes"] == overall["physical_chain_verified"] == caps["nominal_attempts"]
                      and not any(overall[key] for key in ("fatal", "premature", "non_success_control_abort",
                                                          "technical_or_evidence_errors")))
    summary = dict(
        reset_consistency="PASS" if reset_passed else "FAIL",
        nominal_regression=("PASS" if nominal_passed else "FAIL"
                            if overall["attempted"] or sessions[-1]["runtime"] else "NOT_RUN"),
        old_envelope_status=MANIFEST["previous_status"], qualification="SIM_MODEL_ONLY",
        previous_budgets_verified=True, frozen_policy_verified=frozen,
        frozen_policy=evidence[0]["frozen_before"] if frozen else None,
        diagnostic_transitions=diagnostic, nominal_transitions=totals["charged_transitions"] - diagnostic,
        totals=dict(totals), cap=caps, nominal=overall, raw_trace_sha256=traces,
        profiles={group["profile"]: summarize([row for row in attempts if row["profile"] == group["profile"]])
                  for group in MANIFEST["nominal"]},
        sessions=[{k: v for k, v in run.items() if k != "events"} for run in sessions],
    )
    for name, runs in (("before", before), ("after", after)):
        labels = {run["session"] for run in runs}
        save_json(f"{name}.json", dict(
            sessions=runs, samples=[row for row in events if row["session"] in labels and row["event"] == "probe"],
            comparisons=[row for row in events if row["session"] in labels and row["event"] == "comparison"]))
    save_json("episodes.json", attempts)
    save_json("summary.json", summary)
    save_gzip("ledger.jsonl.gz", events)
    save_gzip("success_chain.jsonl.gz", chains)
    print(json.dumps({k: summary[k] for k in ("reset_consistency", "nominal_regression",
                                              "diagnostic_transitions", "nominal_transitions", "totals")}, indent=2))


if __name__ == "__main__":
    main()
