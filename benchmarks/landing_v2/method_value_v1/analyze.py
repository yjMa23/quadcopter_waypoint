"""Reconcile registered slots and solved traces, then rebuild method-value summaries."""

import argparse
from collections import Counter
import gzip
import hashlib
import itertools
import json
import math
from pathlib import Path
import statistics

BENCH = Path(__file__).resolve().parent
CONTACT_METRICS = ("position_norm_m", "lateral_m", "height_m", "normal_mps",
                   "normal_abs_mps", "tangent_mps", "angle_rad", "angular_rps",
                   "force_n", "load_proxy_n", "peak_force_n")
PHASE_METRICS = ("contact_s", "support_confirmed_s", "supervisor_lock_s", "unload_start_s",
                 "unload_complete_s", "hold_complete_s", "support_final_s", "support_max_s",
                 "unload_actual_s", "hold_actual_s", "actor_authority_s",
                 "reference_restricted_fraction", "reference_speed_peak_mps",
                 "reference_accel_peak_mps2", "requested_z_active_mean", "requested_stage_active_mean",
                 "realized_stage_active_mean", "applied_velocity_z_active_mean_mps",
                 "qualified_interruptions", "max_world_radius_m")
FATAL_FLAGS = ("ground_slab_contact", "hard_deck_contact", "missed_deck_footprint",
               "world_height_low", "world_height_high", "world_radius_exceeded")


def file_sha(path):
    """Return SHA-256 for a file without retaining the whole artifact in memory."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_lines(stream):
    """Yield nonblank lines as JSON objects from a text stream."""
    for line in stream:
        if line.strip():
            yield json.loads(line)


def record_journal(raw):
    """Validate each budget event and preserve partial admissions for offline reconciliation."""
    attempts, evidence = {}, {"policies": {}}
    active = None
    path = raw / "events.jsonl"
    if not path.exists():
        return attempts, evidence
    with path.open() as stream:
        for line in stream:
            if not line.endswith("\n"):
                evidence["truncated_journal"] = True
                break
            row = json.loads(line)
            event = row["event"]
            if event == "admit":
                key = row["label"], row["seed"]
                if active or key in attempts or row["reserved"] != 250:
                    raise ValueError(f"Invalid episode admission {key}")
                active = key
                attempts[key] = dict(called=0, returned=0)
            elif event in {"initial", "invoke", "return", "terminal"}:
                key = row["label"], row["seed"]
                if key != active:
                    raise ValueError(f"No matching active episode {key}")
                attempt = attempts[key]
                called, returned = attempt["called"], attempt["returned"]
                if event == "invoke":
                    if called != returned or row["step"] != called + 1 or called >= 250:
                        raise ValueError(f"Invalid step call {key}")
                    attempt["called"] = row["step"]
                elif event == "return":
                    if called != returned + 1 or row["step"] != called:
                        raise ValueError(f"Invalid step return {key}")
                    attempt["returned"] = row["step"]
                elif event == "initial":
                    if "initial" in attempt or called:
                        raise ValueError(f"Unexpected initial evidence {key}")
                    attempt["initial"] = row
                else:
                    if called != returned or row["transitions"] != returned:
                        raise ValueError(f"Inconsistent terminal {key}")
                    attempt["terminal"] = row["row"]
                    active = None
            elif event == "policy":
                evidence["policies"][row["method"]] = row
            elif event in {"runtime", "session_end", "technical_error", "parent_blocked"}:
                evidence[event] = row
    evidence["journal_sha256"] = file_sha(path)
    return attempts, evidence


def first_index(samples, condition):
    """Return the zero-based solved-sample index of the first match, or None."""
    return next((i for i, sample in enumerate(samples) if condition(sample)), None)


def time_of(index):
    """Return episode-relative solved-sample time in seconds, including the first 10 ms."""
    return None if index is None else (index + 1) / 100.


def contact_snapshot(sample, index):
    """Return one solved sample's goal-point error, physical relative speed and load in SI units."""
    return dict(time_s=time_of(index), sample_id=sample["sample_id"],
                position_d_m=sample["error"], velocity_d_mps=sample["velocity"],
                position_norm_m=math.hypot(*sample["error"]), lateral_m=math.hypot(*sample["error"][:2]),
                height_m=sample["error"][2], normal_mps=sample["velocity"][2],
                normal_abs_mps=abs(sample["velocity"][2]), tangent_mps=math.hypot(*sample["velocity"][:2]),
                angle_rad=sample["angle"], angular_rps=sample["angular_speed"],
                force_n=sample.get("force"), load_proxy_n=sample["load_proxy_n"] if sample["load_valid"] else None)


def audit_episode(row, initial, steps, seed, fixed_stage, *, check_force=True):
    """Audit a settled N1 episode and derive contact, control and timing evidence from its trace.

    Pass check_force=False only to audit outcomes with unavailable force telemetry.
    """
    if not (steps and row["scenario_seed"] == seed and row["terminated"] and not row["truncated"]
            and len(initial["observation"]) == 39
            and steps[0]["observation"][0] == initial["observation"]):
        raise ValueError("Initial observation or terminal admission mismatch")
    if fixed_stage and any(step["action"][0][3] != 1. for step in steps):
        raise ValueError("Fixed-stage public action mismatch")
    samples = [{key: value[0] if isinstance(value, list) else value for key, value in sample.items()}
               for step in steps for sample in step["physics"]]
    sensor_age = initial["sensor"]["latency_s"]
    for index, sample in enumerate(samples):
        if (sample["sample_id"] != samples[0]["sample_id"] + index
                or not math.isclose(sample["estimate_age_s"], min(time_of(index), sensor_age),
                                    abs_tol=1e-7)):
            raise ValueError("Solved sample index or realized sensor delay mismatch")
    won = int(row["success"])
    if ((row["success_event_count"], row["failure_event_count"]) != (won, 1 - won)
            or sum(s["success_event"] for s in samples) != won
            or sum(s["failed_terminal_event"] for s in samples) != 1 - won
            or not (samples[-1]["success_event"] or samples[-1]["failed_terminal_event"])
            or (row["reason"] == "success") != row["success"]
            or not math.isclose(sum(step["reward"][0] for step in steps), row["return_"],
                                rel_tol=1e-6, abs_tol=5e-4)):
        raise ValueError("Policy-boundary terminal event or reward mismatch")

    touch = first_index(samples, lambda s: s["contact"])
    contact = contact_snapshot(samples[touch], touch) if touch is not None else None
    preceding = contact_snapshot(samples[touch - 1], touch - 1) if touch else None
    if (bool(contact) != row["first_contact_seen"]
            or (contact and (not math.isclose(contact["time_s"], row["first_contact_s"], abs_tol=1e-6)
                             or contact["position_d_m"] != row["first_contact_error_m"]
                             or contact["velocity_d_mps"] != row["first_contact_velocity_mps"]))):
        raise ValueError("First detected contact disagrees with the original episode row")
    if contact:
        contact["peak_force_n"] = row["max_force_n"] if check_force else None

    support = first_index(samples, lambda s: s["true_support_s"] >= .12 - 1e-9)
    lock = first_index(samples, lambda s: not s["next_authority"] and not s["aborted"])
    unload = first_index(samples, lambda s: s["actual_unload_s"] > 0)
    unloaded = first_index(samples, lambda s: s["actual_unload_s"] >= .40 - 1e-9 and s["scale"] <= 1e-7)
    kept = first_index(samples, lambda s: s["zero_output_retention_s"] >= 1. - 1e-9)
    # Timers can remain latched for the remainder of a policy step after success.
    holding = [s for i, s in enumerate(samples) if s["zero_output_retention_s"] > 0.
               and (kept is None or i <= kept)]
    zero_safe = all(s["safe"] and not any(s["applied_force_b_n"] + s["applied_torque_b_nm"])
                    for s in holding)
    if won and not (None not in (support, lock, unload, unloaded, kept)
                    and support <= unload <= unloaded < kept and lock < unload
                    and len(holding) == 100 and zero_safe
                    and math.isclose(row["elapsed_s"], time_of(kept), abs_tol=1e-9)):
        raise ValueError("Original support, unload and zero-wrench success chain is unverified")

    failure_stage = None
    failure = {}
    if not won:
        # Physical verdicts use the judge's latched time; an abort is a supervisor transition.
        abort = first_index(samples, lambda s: s["aborted"])
        i = abort if row["reason"] == "control_abort" and abort is not None else round(row["elapsed_s"] * 100) - 1
        last = samples[i]
        flags = [flag for flag in FATAL_FLAGS if last[flag]]
        if unloaded is not None and unloaded <= i:
            failure_stage = "retention"
        elif last["applied_terminal"] or last["actual_unload_s"] > 0:
            failure_stage = "unload"
        elif any(s["true_support_s"] > 0. or s["qualified_support"] for s in samples[:i + 1]):
            failure_stage = "support"
        elif (touch is not None and touch <= i) or any(
                flag in flags for flag in ("missed_deck_footprint", "hard_deck_contact")):
            failure_stage = "contact"
        else:
            failure_stage = "approach"
        failure = dict(phase=failure_stage, predicate_flags=flags, abort_reason=row["abort_reason"],
                       **contact_snapshot(last, i))

    flight = [(step["action"][0], s) for step in steps for s in step["physics"]
              if s["actual_authority"][0]]
    restricted = sum(s["reference_limited"][0] for _, s in flight)
    if not math.isclose(restricted / len(samples), row["saturation_fraction"], abs_tol=1e-7):
        raise ValueError("Reference restriction counter mismatch")
    if check_force and not math.isclose(max(s["force"] for s in samples), row["max_force_n"], abs_tol=1e-7):
        raise ValueError("Peak force counter mismatch")
    return dict(
        time_score_s=time_of(kept) if won else 10.,
        first_contact=contact, previous_solved=preceding, contact_s=time_of(touch),
        support_confirmed_s=time_of(support), supervisor_lock_s=time_of(lock), unload_start_s=time_of(unload),
        unload_complete_s=time_of(unloaded), hold_complete_s=time_of(kept),
        support_final_s=row["support_s"], support_max_s=max(s["true_support_s"] for s in samples),
        unload_actual_s=row["unload_s"], hold_actual_s=row["retention_s"],
        zero_wrench_safe=zero_safe if holding else None,
        actor_authority_s=len(flight) / 100., reference_restricted_fraction=restricted / len(flight) if flight else None,
        reference_speed_peak_mps=max((math.hypot(*s["applied_reference"][0]) for _, s in flight), default=None),
        reference_accel_peak_mps2=max((math.hypot(*s["acceleration"][0]) for _, s in flight), default=None),
        requested_z_active_mean=statistics.mean(a[2] for a, _ in flight) if flight else None,
        requested_stage_active_mean=statistics.mean((a[3] + 1.) / 2 for a, _ in flight) if flight else None,
        realized_stage_active_mean=statistics.mean(s["stage"][0] for _, s in flight) if flight else None,
        applied_velocity_z_active_mean_mps=statistics.mean(s["applied_reference"][0][2] for _, s in flight) if flight else None,
        qualified_interruptions=sum(a["qualified_support"] and not b["qualified_support"]
                                    for a, b in itertools.pairwise(samples)),
        max_world_radius_m=max(s["world_radius_m"] for s in samples),
        failure=failure, first_sample_id=samples[0]["sample_id"], last_sample_id=samples[-1]["sample_id"],
    )


def trace_rows(path):
    """Yield each available trace step, failing downstream on any missing or invalid evidence."""
    if path.exists():
        with gzip.open(path, "rt") as stream:
            yield from json_lines(stream)


def reconcile(manifest, raw):
    """Materialize all registered episode slots from actual calls, terminal rows and raw trace."""
    attempts, evidence = record_journal(raw)
    slots = [(f'{spec["method"]}/{spec["profile"]}', seed)
             for spec in manifest["cells"] for seed in spec["seeds"]]
    admissible = [key for key in slots if key in attempts]
    if list(attempts) != admissible or admissible != slots[:len(admissible)]:
        raise ValueError("Attempt ledger deviates from the frozen ordering")
    rows = []
    trace_hashes = {}
    for spec in manifest["cells"]:
        method, profile = spec["method"], spec["profile"]
        label = f"{method}/{profile}"
        cell = raw / label
        trace = cell / "trace.jsonl.gz"
        hashes = {p.name: file_sha(p) for p in sorted(cell.glob("*")) if p.is_file()}
        trace_hashes[label] = hashes
        steps = trace_rows(trace)
        offset = 0
        for seed in spec["seeds"]:
            attempt = attempts.get((label, seed))
            row = dict(method=method, profile=profile, seed=seed, status="missing", called=0,
                       returned=0, physics_samples=0)
            rows.append(row)
            if attempt is None:
                continue
            actual = attempt["returned"]
            row.update(called=attempt["called"], returned=actual, status="invalid",
                       trace_path=str(trace), trace_step_start=offset, trace_step_stop=offset + actual)
            offset += actual
            row["initial"] = attempt.get("initial")
            if row["initial"]:
                row["fingerprint"] = row["initial"]["fingerprint"]
            terminal = attempt.get("terminal")
            row["terminal"] = terminal
            try:
                window = list(itertools.islice(steps, actual))
                row["physics_samples"] = sum(len(step["physics"]) for step in window)
                if (len(window) != actual or any(
                        step["step"] != j or len(step["physics"]) != 4
                        for j, step in enumerate(window, row["trace_step_start"]))):
                    raise ValueError("Trace window length/step mismatch")
                if terminal is None:
                    raise ValueError("No settled terminal after admission")
                row["metrics"] = audit_episode(terminal, row["initial"], window, seed, method == "fixed-stage")
                row.update(status="valid", success=terminal["success"], reason=terminal["reason"])
            except (ValueError, OSError, EOFError) as error:
                row["invalid_reason"] = str(error)
        try:
            if next(steps, None) is not None:
                raise ValueError(f"Unaccounted raw trace steps in {label}")
        except (OSError, EOFError) as error:
            evidence.setdefault("trace_errors", {})[label] = str(error)
    evidence["cell_artifact_sha256"] = trace_hashes
    if (raw / "summary.json").exists():
        evidence["worker_summary"] = json.loads((raw / "summary.json").read_text())
    if (raw.parent / "launch.jsonl").exists():
        with (raw.parent / "launch.jsonl").open() as stream:
            evidence["launch"] = list(json_lines(stream))
    return rows, evidence


def describe(values):
    """Return count, mean, median, interpolated P95 and observed endpoints for finite scalars."""
    values = sorted(value for value in values if value is not None)
    if not values:
        return dict(n=0, mean=None, median=None, p95=None, min=None, max=None)
    if not all(map(math.isfinite, values)):
        raise ValueError("Nonfinite metric")
    index = .95 * (len(values) - 1)
    low, high = math.floor(index), math.ceil(index)
    return dict(n=len(values), mean=statistics.mean(values), median=statistics.median(values),
                p95=values[low] + (index - low) * (values[high] - values[low]),
                min=values[0], max=values[-1])


def wilson(wins, n):
    """Return the two-sided Wilson 95% success interval, or None for no valid attempts."""
    if not n:
        return None
    z = 1.959963984540054
    p = wins / n
    center = p + z * z / (2 * n)
    radius = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)
    return [max(0., (center - radius) / (1 + z * z / n)),
            min(1., (center + radius) / (1 + z * z / n))]


def cell_summary(rows):
    """Summarize every valid attempt and report missing or infrastructure-invalid counts."""
    valid = [row for row in rows if row["status"] == "valid"]
    wins = [row for row in valid if row["success"]]
    losses = [row for row in valid if not row["success"]]
    metrics = [row["metrics"] for row in valid]
    return dict(
        statuses=dict(Counter(row["status"] for row in rows)),
        success=len(wins), n=len(valid), success_wilson95=wilson(len(wins), len(valid)),
        terminal_reasons=dict(Counter(row["reason"] for row in valid)),
        failure_phases=dict(Counter(row["metrics"]["failure"]["phase"] for row in losses)),
        all_valid_time_s=describe(m["time_score_s"] for m in metrics),
        success_time_s=describe(row["metrics"]["time_score_s"] for row in wins),
        first_contact={key: describe((m["first_contact"] or {}).get(key) for m in metrics)
                       for key in CONTACT_METRICS},
        prev_solved={key: describe((m["previous_solved"] or {}).get(key) for m in metrics)
                     for key in CONTACT_METRICS if key != "peak_force_n"},
        stages_and_controls={key: describe(m[key] for m in metrics) for key in PHASE_METRICS},
    )


def pair_cell(rows, method, seeds):
    """Compare jointly valid and fingerprint-matched same-seed slots, including joint contacts."""
    outcomes = Counter(gained=0, lost=0, both_success=0, both_failure=0)
    excluded, pairs = {}, []
    labels = {(True, False): "gained", (False, True): "lost",
              (True, True): "both_success", (False, False): "both_failure"}
    for seed in seeds:
        a, b = (rows.get((label, seed)) for label in ("candidate", method))
        if not all(row and row["status"] == "valid" for row in (a, b)):
            excluded[str(seed)] = "incomplete"
            continue
        if a["fingerprint"] != b["fingerprint"]:
            excluded[str(seed)] = "fingerprint_mismatch"
            continue
        label = labels[a["success"], b["success"]]
        outcomes[label] += 1
        ma, mb = a["metrics"], b["metrics"]
        ca, cb = ma.get("first_contact"), mb.get("first_contact")
        joint = None
        if ca is not None and cb is not None:
            joint = {key: ca[key] - cb[key] for key in CONTACT_METRICS
                     if ca.get(key) is not None and cb.get(key) is not None}
        pairs.append(dict(seed=seed, outcome=label, fingerprint=a["fingerprint"],
                          time_difference_s=ma["time_score_s"] - mb["time_score_s"], joint_contact=joint))
    n = len(pairs)
    return dict(
        matched_n=n, outcomes=dict(outcomes), excluded=excluded, pairs=pairs,
        success_difference_pp=100 * (outcomes["gained"] - outcomes["lost"]) / n if n else None,
        time_difference_s=describe(p["time_difference_s"] for p in pairs),
        common_contact_n=sum(p["joint_contact"] is not None for p in pairs),
        common_contact_difference={key: describe((p["joint_contact"] or {}).get(key) for p in pairs)
                                   for key in CONTACT_METRICS},
    )


def summarize(manifest, rows):
    """Rebuild budget, cell metrics, pair effects and representative trace index from the ledger."""
    cells, pairs, indexed, examples = {}, {}, {}, []
    registered = [(c["method"], c["profile"], seed) for c in manifest["cells"] for seed in c["seeds"]]
    if [(r["method"], r["profile"], r["seed"]) for r in rows] != registered:
        raise ValueError("Episode ledger does not cover exactly the registered slots in order")
    for row in rows:
        method, profile, seed = row["method"], row["profile"], row["seed"]
        indexed.setdefault(profile, {})[method, seed] = row
        if row["status"] == "valid" and not row["success"]:
            failure = row["metrics"]["failure"]
            key = (method, profile, row["reason"], failure["phase"])
            if not any(e["key"] == list(key) for e in examples):
                examples.append(dict(key=list(key), seed=seed, terminal= failure,
                                     **{k: row[k] for k in
                                        ("trace_path", "trace_step_start", "trace_step_stop")}))
    for spec in manifest["cells"]:
        method, profile, seeds = (spec[k] for k in ("method", "profile", "seeds"))
        by_profile = indexed[profile]
        cells[f"{method}/{profile}"] = cell_summary([by_profile[method, seed] for seed in seeds])
        if method != "candidate":
            pairs[f"{method}/{profile}"] = pair_cell(by_profile, method, seeds)
    counts = Counter(row["status"] for row in rows)
    called, returned = (sum(row[key] for row in rows) for key in ("called", "returned"))
    admitted = counts["valid"] + counts["invalid"]
    if admitted > 324 or called > 81000 or any(not (0 <= r["returned"] <= r["called"] <= 250) for r in rows):
        raise ValueError("Frozen run exceeded episode or step budget")
    return dict(
        budget=dict(reused=0, new=admitted, valid=counts["valid"], invalid=counts["invalid"],
                    missing=counts["missing"], invoked=called, returned=returned,
                    solved_traced=sum(row["physics_samples"] for row in rows),
                    reserved=250 * admitted, smoke=0),
        cells=cells, comparisons=pairs, representative_failures=examples,
    )


def main():
    """Reconcile raw output once or rebuild a summary from the compact episode ledger alone."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--from-ledger", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if bool(args.raw) == bool(args.from_ledger):
        parser.error("provide exactly one input source")
    manifest = json.loads((BENCH / "manifest.json").read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    if args.raw:
        rows, evidence = reconcile(manifest, args.raw)
        with (args.output / "episodes.jsonl.gz").open("xb") as destination:
            with gzip.GzipFile(fileobj=destination, filename="", mode="wb", mtime=0) as stream:
                for row in rows:
                    stream.write((json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n").encode())
        (args.output / "run_evidence.json").write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n")
    else:
        with gzip.open(args.from_ledger, "rt") as stream:
            rows = list(json_lines(stream))
    result = summarize(manifest, rows)
    (args.output / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result["budget"]))


if __name__ == "__main__":
    main()
