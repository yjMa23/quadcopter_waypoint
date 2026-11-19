"""Summarize the frozen single-env gap diagnostic without launching a simulator."""

from collections import Counter, defaultdict
import gzip
import json
import math
from pathlib import Path
from statistics import fmean


PHYSICS_DT = .01
DECIMATION = 4
FATAL_FLAGS = ("ground_slab_contact", "hard_deck_contact", "missed_deck_footprint",
               "world_height_low", "world_height_high", "world_radius_exceeded")
STAGES = ("approach", "contact", "support", "unload", "retention")
METHODS = ("u020", "rules")


def episode_metrics(steps, terminal):
    """Return event times, observed failure phase and SI metrics from a settled N=1 trace."""
    if not steps or any(len(step["physics"]) != DECIMATION for step in steps):
        raise ValueError("Missing solved sample in public transition")
    samples = [{key: value[0] if isinstance(value, list) else value for key, value in row.items()}
               for step in steps for row in step["physics"]]
    start = samples[0]["sample_id"]
    if any(s["sample_id"] != start + i for i, s in enumerate(samples)):
        raise ValueError("Non-consecutive solved sample IDs")

    def first(predicate):
        """Find the first solved index satisfying the supplied observable predicate."""
        return next((i for i, row in enumerate(samples) if predicate(row)), None)

    def seconds(index):
        """Convert a zero-based solved index to episode-relative time, or preserve missing events."""
        return None if index is None else (index + 1) / 100.

    # Use the frozen evaluator and supervisor thresholds on the trace, with estimated
    # contact, qualified support and truth support computed as independent observations.
    won = terminal["success"]
    touch = first(lambda s: s["contact"])
    estimate = first(lambda s: s["estimated_contact"])
    qualified = first(lambda s: s["qualified_support"])
    support = first(lambda s: s["true_support_s"] >= .12 - 1e-9)
    lock = first(lambda s: not s["next_authority"] and not s["aborted"])
    unload = first(lambda s: s["applied_terminal"])
    complete = first(lambda s: s["actual_unload_s"] >= .40 - 1e-9 and s["scale"] <= 1e-7)
    zero = first(lambda s: s["applied_terminal"] and not any(s["applied_force_b_n"] + s["applied_torque_b_nm"]))
    hold = first(lambda s: s["zero_output_retention_s"] > 0.)
    retained = first(lambda s: won and s["zero_output_retention_s"] >= 1. - 1e-9)
    events = {event: seconds(index) for event, index in zip(
        ("touch", "estimated_touch", "qualified_support", "support_confirmed", "supervisor_lock",
         "unload_start", "unload_complete", "zero_output", "hold_start", "hold_complete"),
        (touch, estimate, qualified, support, lock, unload, complete, zero, hold, retained), strict=True)}
    verdict = round(terminal["elapsed_s"] / PHYSICS_DT) - 1
    if terminal["reason"] == "control_abort":
        abort = first(lambda s: s["aborted"])
        if abort is not None:
            verdict = abort
    if not 0 <= verdict < len(samples) or (terminal["reason"] == "success") != won:
        raise ValueError("Terminal verdict lies outside solved samples or disagrees with success flag")
    # The task continues through the public-step boundary even when the judge's
    # episode clock has stopped. Keep solved event times and check that official latch.
    elapsed = terminal["elapsed_s"]
    if (terminal["first_contact_seen"] != (touch is not None)
            or (touch is not None and not math.isclose(min(seconds(touch), elapsed),
                                                       terminal["first_contact_s"], abs_tol=1e-6))
            or not math.isclose(min(seconds(estimate), elapsed) if estimate is not None else -1.,
                                terminal["first_estimated_contact_s"], abs_tol=1e-6)):
        raise ValueError("First contact timing disagrees with original terminal row")
    if won and not (None not in (support, lock, unload, complete, hold, retained)
                    and support <= unload <= complete < hold <= retained == verdict and lock < unload):
        raise ValueError("Successful verdict lacks the settled support/unload/retention chain")

    stopped = samples[verdict]
    flags = [flag for flag in FATAL_FLAGS if stopped.get(flag, False)]
    phase = None
    if not won:
        if complete is not None and complete <= verdict:
            phase = "retention"
        elif stopped["applied_terminal"] or stopped["actual_unload_s"] > 0.:
            phase = "unload"
        elif any(s["true_support_s"] > 0. or s["qualified_support"] for s in samples[:verdict + 1]):
            phase = "support"
        elif (touch is not None and touch <= verdict) or set(flags) & {"missed_deck_footprint", "hard_deck_contact"}:
            phase = "contact"
        else:
            phase = "approach"

    # Match the historical peak definition through the final public call. A row with no
    # detected deck contact has no interpretable contact peak, even if a subthreshold force exists.
    peak_index = max(range(len(samples)), key=lambda i: samples[i]["force"])
    peak = samples[peak_index]["force"]
    if not math.isclose(peak, terminal["max_force_n"], abs_tol=1e-7):
        raise ValueError("Sampled force peak disagrees with original terminal row")
    flight = [s for s in samples if s["actual_authority"]]
    limited = sum(s["reference_limited"] for s in flight)
    if not math.isclose(limited / len(samples), terminal["saturation_fraction"], abs_tol=1e-7):
        raise ValueError("Reference saturation disagrees with original terminal row")
    tracking = [math.dist(s["body_linear_velocity_w_mps"], s["applied_reference"]) for s in flight]
    outside = first(lambda s: not s["footprint_inside"])
    missed = first(lambda s: s["missed_deck_footprint"])
    return dict(
        completed=won, first_touch=touch is not None, truth_support_established=support is not None,
        events_s=events, failure_stage=phase, failure_predicates=flags if not won else [],
        verdict_time_s=seconds(verdict), deadline_margin_s=terminal["terminal_observation"][-1],
        peak_true_support_s=max(s["true_support_s"] for s in samples),
        force=dict(peak_n=peak if touch is not None else None, sample_interval_s=PHYSICS_DT,
                   peak_time_s=seconds(peak_index) if touch is not None else None,
                   peak_after_verdict=peak_index > verdict if touch is not None else None),
        footprint=dict(first_outside_s=seconds(outside),
                       outside_samples=sum(not s["footprint_inside"] for s in samples),
                       first_missed_below_deck_s=seconds(missed),
                       missed_below_deck_samples=sum(s["missed_deck_footprint"] for s in samples)),
        tracking=dict(authorized_samples=len(flight), limited_samples=limited,
                      limited_fraction_authorized=limited / len(flight) if flight else None,
                      enu_reference_rms_mps=math.sqrt(fmean(x * x for x in tracking)) if tracking else None,
                      enu_reference_peak_mps=max(tracking, default=None),
                      deck_target_lateral_rms_m=math.sqrt(fmean(sum(x * x for x in s["error"][:2]) for s in samples)),
                      relative_foot_speed_rms_mps=math.sqrt(fmean(sum(x * x for x in s["velocity"]) for s in samples))),
    )


def run_evidence(run_dir):
    """Return the saved run events, marker and explicit evidence errors, with no simulator access."""
    errors, events = [], []
    path = run_dir / "events.jsonl"
    try:
        stream = path.open() if path.exists() else gzip.open(path.with_suffix(".jsonl.gz"), "rt")
        with stream:
            for number, line in enumerate(stream, 1):
                try:
                    row = json.loads(line)
                    if not isinstance(row, dict) or "event" not in row:
                        raise ValueError("Missing event name")
                    events.append(row)
                except ValueError:
                    errors.append(f"Malformed event at line {number}")
    except (EOFError, OSError, UnicodeError) as error:
        errors.append(f"Unreadable events ledger ({type(error).__name__})")
    try:
        marker = json.loads((run_dir / "completion.json").read_text())
        if not isinstance(marker.get("run_completed"), bool) or marker.get("stage") not in {"qualification", "formal"}:
            raise ValueError("Invalid completion marker")
    except (AttributeError, OSError, ValueError) as error:
        errors.append(f"Unreadable or invalid completion marker ({type(error).__name__})")
        marker = None
    return events, marker, errors


def rebuild(manifest, run_dirs, output):
    """Reconcile the frozen slots and budget, then write a strict paired summary and figure from saved ledgers."""
    plans = {kind: {row["slot"]: row for row in manifest[kind + "_slots"]}
             for kind in ("formal", "anchor", "technical")}
    attempts, runs, errors = [], [], []
    counts, phases = Counter(), Counter()
    valid = defaultdict(list)
    for run_dir in map(Path, run_dirs):
        events, completion, issues = run_evidence(run_dir)
        attempts_by_slot = {}
        anchors, technical, run_errors = [], [], []
        for event in events:
            name, slot = event["event"], event.get("slot")
            attempt = attempts_by_slot.get(slot)
            if name == "admit":
                kind = event["kind"]
                # Charge every observed admission even if validation later disqualifies it.
                counts["attempts"] += 1
                counts[kind] += 1
                if attempt is not None or kind not in plans or slot not in plans[kind]:
                    issues.append(f"Repeated or unregistered admission {slot}")
                    continue
                planned = plans[kind][slot]
                if any(event.get(k) != planned.get(k) for k in ("profile", "seed", "method")):
                    issues.append(f"Changed registration {slot}")
                    continue
                attempt = dict(admission=event, invoked=0, returned=0, physical_samples=0,
                               initial=None, terminal=None, status="incomplete")
                attempts_by_slot[slot] = attempt
                attempts.append(attempt)
            elif name == "physical":
                counts["physical"] += 1
                phases[event["phase"]] += 1
                if attempt is not None:
                    attempt["physical_samples"] += 1
                elif slot is not None:
                    issues.append(f"Physical sample before admission {slot}")
            elif name in {"invoke", "return", "initial", "terminal", "technical_end", "anchor_check"}:
                if name == "invoke":
                    counts["transitions"] += 1
                elif name == "return":
                    counts["returned_transitions"] += 1
                if attempt is None:
                    issues.append(f"{name} before admission {slot}")
                elif name == "invoke":
                    if attempt["invoked"] != attempt["returned"]:
                        issues.append(f"Repeated pending invoke {slot}")
                    attempt["invoked"] += 1
                elif name == "return":
                    if attempt["invoked"] != attempt["returned"] + 1:
                        issues.append(f"Unmatched return {slot}")
                    attempt["returned"] += 1
                elif name in {"initial", "terminal"}:
                    if attempt[name] is not None:
                        issues.append(f"Repeated {name} {slot}")
                    attempt[name] = event
                elif name == "anchor_check":
                    anchors.append(event)
                    attempt["anchor_check"] = event
                else:
                    technical.append(event)
                    attempt["technical_end"] = event
            elif name in {"error", "technical_error", "technical_stop", "worker_error", "checkpoint_error"}:
                run_errors.append(event)
        for slot, attempt in attempts_by_slot.items():
            kind, terminal, initial = attempt["admission"]["kind"], attempt["terminal"], attempt["initial"]
            if kind == "technical":
                probe = attempt.get("technical_end")
                if probe is not None:
                    if (probe.get("transitions") != attempt["invoked"] or attempt["returned"] != attempt["invoked"]
                            or probe.get("physical_samples") != attempt["physical_samples"]):
                        issues.append(f"Unreconciled technical probe {slot}")
                        attempt["status"] = "invalid"
                    else:
                        attempt["status"] = "recorded"
            elif terminal is not None:
                if (not initial or not initial.get("fingerprint") or not terminal.get("trace")
                        or not terminal.get("trace_sha256") or not terminal.get("metrics")
                        or not 1 <= attempt["invoked"] == terminal.get("transitions") == attempt["returned"] <= 250
                        or terminal.get("physical_samples") != DECIMATION * attempt["returned"]
                        or attempt["physical_samples"] != terminal["physical_samples"]):
                    issues.append(f"Unreconciled completed episode {slot}")
                    attempt["status"] = "invalid"
                else:
                    attempt["status"] = "valid"
                    valid[slot].append(attempt)
        errors.extend(f"{run_dir.name}: {issue}" for issue in issues)
        runs.append(dict(directory=run_dir.name, completion=completion, anchor_checks=anchors,
                         technical_results=technical, errors=run_errors, accounting_issues=issues))
    limits = manifest["budget"]
    budget = {key: counts[key] for key in (*plans, "attempts", "transitions", "returned_transitions", "physical")}
    budget["physics_by_phase"] = dict(phases)
    over = [key for key in limits if key in budget and counts[key] > limits[key]]
    errors.extend(f"Exceeded budget for {key}" for key in over)
    errors.extend(f"Multiple completed attempts for {slot}" for slot, found in valid.items() if len(found) > 1)
    settled = {slot: found[0] for slot, found in valid.items() if len(found) == 1}

    cells = summarize_cells(manifest, settled)
    missing = {kind: [row for slot, row in plans[kind].items() if slot not in settled]
               for kind in ("formal", "anchor")}
    passed_probes = {attempt["admission"]["slot"] for attempt in attempts
                     if attempt["status"] == "recorded" and attempt["technical_end"].get("checks") == "PASS"}
    qualification_completed = (not missing["anchor"] and set(plans["technical"]) <= passed_probes
        and any(run["completion"] and run["completion"]["stage"] == "qualification"
                and run["completion"]["run_completed"] for run in runs)
        and all(settled[slot].get("anchor_check") and not settled[slot]["anchor_check"]["errors"]
                for slot in plans["anchor"]))
    formal_completed = (qualification_completed and not errors and not missing["formal"]
        and all(not cell["excluded_pairs"] for cell in cells.values())
        and any(run["completion"] and run["completion"]["stage"] == "formal"
                and run["completion"]["run_completed"] for run in runs))
    result = dict(budget=budget, budget_limits=limits, qualification_completed=qualification_completed,
                  formal_completed=formal_completed, accounting_errors=errors,
                  missing_anchor_slots=missing["anchor"], missing_formal_slots=missing["formal"],
                  cells=cells, runs=runs, attempts=attempts)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    plot_cells(cells, output / "diagnostic.png")
    return result


def summarize_cells(manifest, settled):
    """Return per-cell method counts and matched per-base-seed results with explicit exclusions."""
    cells = {}
    plan = {(row["profile"], row["seed"], row["method"]): row["slot"] for row in manifest["formal_slots"]}
    for angle, profile in manifest["profiles"].items():
        seeds = sorted({seed for key, seed, _ in plan if key == profile})
        matched = {method: [] for method in METHODS}
        pairs, excluded = [], {}
        for seed in seeds:
            rows = [settled.get(plan.get((profile, seed, method))) for method in METHODS]
            if any(row is None for row in rows):
                excluded[str(seed)] = "incomplete"
                continue
            left, right = rows
            fingerprint = left["initial"]["fingerprint"]
            if fingerprint != right["initial"]["fingerprint"]:
                excluded[str(seed)] = "fingerprint_mismatch"
                continue
            terminal = {method: row["terminal"] for method, row in zip(METHODS, rows, strict=True)}
            for method, row in terminal.items():
                matched[method].append(row)
            pairs.append(dict(seed=seed, fingerprint=fingerprint,
                              outcome={method: row["row"]["reason"] for method, row in terminal.items()},
                              failure_stage={method: row["metrics"]["failure_stage"] for method, row in terminal.items()},
                              method_metrics={method: {key: row["metrics"].get(key) for key in (
                                  "events_s", "deadline_margin_s", "force", "footprint", "tracking")}
                                  for method, row in terminal.items()}))
        methods = {method: dict(
            strict_pair_rows=len(rows), successes=sum(row["row"]["success"] for row in rows),
            first_touches=sum(row["metrics"]["first_touch"] for row in rows),
            truth_supports=sum(row["metrics"]["truth_support_established"] for row in rows),
            reasons=dict(Counter(row["row"]["reason"] for row in rows)),
            failure_stages=dict(Counter(row["metrics"]["failure_stage"] for row in rows
                                        if row["metrics"]["failure_stage"] is not None)),
        ) for method, rows in matched.items()}
        cells[str(angle)] = dict(profile=profile, base_seeds=seeds, planned_pairs=len(seeds),
                                 matched_pairs=len(pairs), excluded_pairs=excluded, methods=methods, pairs=pairs)
    return cells


def plot_cells(cells, output):
    """Write a paired-outcome figure with the independently labeled denominator of each cell."""
    import matplotlib.pyplot as plt

    labels = ("Completed", "Approach", "Contact", "Support", "Unload", "Retention")
    colors = ("#267c61", "#334e7b", "#6689a9", "#ab793b", "#c75b44", "#8b466c")
    fig, axes = plt.subplots(1, len(cells), figsize=(3.2 * len(cells), 3.8), squeeze=False, sharey=True)
    for ax, (angle, cell) in zip(axes[0], cells.items(), strict=True):
        methods = [cell["methods"][method] for method in METHODS]
        bottom = [0] * len(methods)
        series = [[row["successes"] for row in methods]] + [
            [row["failure_stages"].get(stage, 0) for row in methods] for stage in STAGES
        ]
        for values, label, color in zip(series, labels, colors, strict=True):
            ax.bar(METHODS, values, bottom=bottom, label=label, color=color, width=.6)
            bottom = [a + b for a, b in zip(bottom, values, strict=True)]
        ax.set_title(f"{angle}°  ·  {cell['matched_pairs']}/{cell['planned_pairs']} pairs")
        ax.set_ylim(0, max(1, max(c["planned_pairs"] for c in cells.values())))
        ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
        ax.grid(axis="y", alpha=.18)
        ax.set_axisbelow(True)
    axes[0, 0].set_ylabel("Strictly paired attempts")
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncols=3, frameon=False)
    fig.tight_layout(rect=(0, .18, 1, 1))
    fig.savefig(output, dpi=160)
    plt.close(fig)
