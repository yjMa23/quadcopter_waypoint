"""Rebuild the registered descent-stage results from saved ledgers and native trajectories."""

import argparse
from collections import Counter
import math
from pathlib import Path

from _sea_deck_gap_analysis import FATAL_FLAGS, PHYSICS_DT, episode_metrics
from cold_start_recovery_v1 import lines, read_json, trace_rows
from sea_deck_gap_v1 import ROOT, save_json, sha256


METHODS = ("u020", "u020_descent_decoupled", "rules")
DEADLINE_S = 10.0
REQUIRED_HOLD_S = 1.0


def difference(after, before):
    """Return a signed SI difference when both observed events or measurements exist."""
    return None if after is None or before is None else after - before


def flight_metrics(steps, row):
    """Rebuild original terminal events and add contact and observed dwell metrics for one trace."""
    result = episode_metrics(steps, row)
    events = result["events_s"]
    samples = [sample for step in steps for sample in step["physics"]]
    hold_start = events["hold_start"]
    actual_hold = row["retention_s"]
    settled = samples[:round(result["verdict_time_s"] / PHYSICS_DT)]
    result.update(
        terminal_reason=row["reason"],
        completion_time_s=events["hold_complete"] if row["success"] else None,
        evaluator_elapsed_s=row["elapsed_s"],
        first_contact_latch_s=row["first_contact_s"] if row["first_contact_seen"] else None,
        hold_accumulated_s=actual_hold,
        hold_deficit_s=max(0., REQUIRED_HOLD_S - actual_hold),
        deadline_remaining_at_hold_start_s=difference(DEADLINE_S, hold_start),
        deadline_remaining_at_end_s=result["deadline_margin_s"],
        # The first retained sample already contributes a full solved interval to the timer.
        uninterrupted_hold_margin_at_start_s=(
            None if hold_start is None else DEADLINE_S - (hold_start - PHYSICS_DT + REQUIRED_HOLD_S)
        ),
        actual_unload_accumulated_s=row["unload_s"],
        terminal_support_accumulated_s=row["support_s"],
        estimated_support_dwell_at_end_s=row["estimated_dwell_s"],
        recoveries=row["recoveries"],
        control_abort_reason=row["abort_reason"] if row["control_abort"] else None,
        durations_s=dict(
            start_to_touch=events["touch"],
            touch_to_truth_support=difference(events["support_confirmed"], events["touch"]),
            touch_to_supervisor_lock=difference(events["supervisor_lock"], events["touch"]),
            supervisor_lock_to_applied_unload=difference(events["unload_start"], events["supervisor_lock"]),
            applied_unload_to_complete=difference(events["unload_complete"], events["unload_start"]),
            hold_start_to_evaluator_verdict=difference(result["verdict_time_s"], hold_start),
        ),
        contact=None,
        terminal_process=dict(
            contact_samples_to_verdict=sum(s["contact"][0] for s in settled),
            safe_contact_samples_to_verdict=sum(s["safe"][0] for s in settled),
            estimated_qualified_samples_to_verdict=sum(s["qualified_support"][0] for s in settled),
            terminal_authority_samples_to_verdict=sum(s["applied_terminal"][0] for s in settled),
            scale_at_verdict=settled[-1]["scale"][0],
        ),
        fatal_during_recorded_public_calls=any(s["fatal"][0] for s in samples),
        observed_fatal_predicates=sorted({flag for s in samples for flag in FATAL_FLAGS if s[flag][0]}),
    )
    if events["touch"] is not None:
        contact = samples[round(events["touch"] / PHYSICS_DT) - 1]
        velocity = contact["velocity"][0]
        if (velocity != row["first_contact_velocity_mps"]
                or contact["angle"][0] != row["first_contact_angle_rad"]):
            raise ValueError("First-touch kinematics disagree with the original terminal latch")
        result["contact"] = dict(
            relative_foot_velocity_deck_mps=velocity,
            signed_normal_mps=velocity[2],
            tangential_speed_mps=math.hypot(*velocity[:2]),
            body_deck_normal_angle_rad=contact["angle"][0],
            body_angular_speed_rps=contact["angular_speed"][0],
            relative_foot_error_deck_m=contact["error"][0],
            footprint_inside=contact["footprint_inside"][0],
        )
    if not math.isclose(actual_hold, samples[-1]["zero_output_retention_s"][0], abs_tol=1e-12):
        raise ValueError("Final hold accumulator disagrees with the original terminal row")
    return result


def collect_metrics(settled):
    """Join each completed slot's audited sample stream and hash-bound public trace."""
    from _descent_stage_analysis import analyze_approach, native_episodes

    workers = {}
    for slot, row in settled.items():
        workers.setdefault(ROOT / row["directory"], {})[slot] = row
    results, mechanism = {}, {}
    for directory, slots in workers.items():
        for slot, samples in native_episodes(directory / "samples.jsonl.gz", slots):
            if slot in results:
                raise ValueError(f"Disjoint native evidence for {slot}")
            attempt = slots[slot]
            terminal = attempt["terminal"]
            steps = trace_rows(directory, terminal)
            if (len(steps) != terminal["transitions"] or len(samples) != terminal["physical_samples"] + 1
                    or samples[0]["episode_sample_id"] != 0):
                raise ValueError(f"Public trace/native episode boundary differs for {slot}")
            for native, public in zip(samples[1:], (s for step in steps for s in step["physics"]), strict=True):
                if [native["raw_contact_force_n"]] != public["force"]:
                    raise ValueError(f"Original trace disagrees with native contact force for {slot}")
            metrics = flight_metrics(steps, terminal["row"])
            initial = attempt["initial"]
            method = slot.rsplit("/", 1)[-1]
            approach, ticks = analyze_approach(samples, steps, decoupled=method == METHODS[1])
            if approach["first_contact_s"] != metrics["events_s"]["touch"]:
                raise ValueError(f"Native and public first-contact times differ for {slot}")
            if initial["seed"] == 62003 and method != "rules":
                touch_s = approach["first_contact_s"]
                mechanism[slot] = [tick for tick in ticks if touch_s is None or tick["time_s"] <= touch_s + 1e-8]
            results[slot] = dict(slot=slot, method=method, initial_fingerprint=initial["fingerprint"],
                                 initial_relative_error_deck_m=samples[0]["truth"]["e_d"],
                                 transitions=terminal["transitions"], physical_samples=terminal["physical_samples"],
                                 residuals=terminal["residuals"], trace_sha256=terminal["trace_sha256"],
                                 approach=approach, **metrics)
    if results.keys() != settled.keys():
        raise ValueError("Missing native sample stream for one or more settled slots")
    return results, mechanism


def comparison(candidate, control):
    """Compute candidate-minus-control metrics without imputing a missing touch or finish."""
    delta = {key: difference(candidate["events_s"][key], control["events_s"][key])
             for key in candidate["events_s"]}
    for field in ("completion_time_s", "hold_accumulated_s", "hold_deficit_s",
                  "deadline_remaining_at_hold_start_s", "uninterrupted_hold_margin_at_start_s"):
        delta[field] = difference(candidate[field], control[field])
    delta["discrete_peak_force_n"] = difference(candidate["force"]["peak_n"], control["force"]["peak_n"])
    for field in ("signed_normal_mps", "tangential_speed_mps", "body_deck_normal_angle_rad"):
        delta[field] = difference((candidate["contact"] or {}).get(field), (control["contact"] or {}).get(field))
    delta["outside_samples"] = candidate["footprint"]["outside_samples"] - control["footprint"]["outside_samples"]
    delta["enu_reference_tracking_rms_mps"] = difference(candidate["tracking"]["enu_reference_rms_mps"],
                                                         control["tracking"]["enu_reference_rms_mps"])
    delta["new_fatal_outcome"] = candidate["terminal_reason"] == "fatal" and control["terminal_reason"] != "fatal"
    delta["new_fatal_predicates"] = sorted(set(candidate["observed_fatal_predicates"])
                                           - set(control["observed_fatal_predicates"]))
    delta["lost_success"] = control["completed"] and not candidate["completed"]
    delta["gained_success"] = candidate["completed"] and not control["completed"]
    fields = ("duration_s", "mean_relative_z_before_stage_mps", "mean_relative_z_after_stage_mps",
              "mean_actual_relative_foot_normal_speed_mps", "stage_suppressed_command_distance_m",
              "mean_filtered_stage")
    delta["approach_phases"] = {}
    control_phases = control["approach"]["phases"]
    for name, row in candidate["approach"]["phases"].items():
        base = control_phases.get(name, {})
        phase_delta = {field: difference(row.get(field), base.get(field)) for field in fields}
        for section in ("hard_projection_fraction", "tracking"):
            phase_delta[section] = {key: difference(value, base.get(section, {}).get(key))
                                    for key, value in row.get(section, {}).items()}
        delta["approach_phases"][name] = phase_delta
    return delta


def summarize_phase(phase, slots, results):
    """Group signed within-scene contrasts into dependent direction cells of each base seed."""
    families = {}
    for spec in slots:
        profile, seed, method = (spec[key] for key in ("profile", "seed", "method"))
        direction = int(profile.rsplit("dir", 1)[-1])
        scenes = families.setdefault(seed, {})
        scene = scenes.setdefault(direction, dict(profile=profile, methods={}))
        scene["methods"][method] = results.get(spec["slot"])
        if phase == "development":
            for control in (METHODS[0], METHODS[2]):
                scene["methods"][control] = results.get(f"formal/{profile}/{seed}/{control}")
    totals = {method: Counter() for method in METHODS}
    family_rows = []
    for seed, scenes in families.items():
        family_totals = {method: Counter() for method in METHODS}
        for scene in scenes.values():
            methods = scene["methods"]
            present = [row for row in methods.values() if row is not None]
            fingerprints = {row["initial_fingerprint"] for row in present}
            mismatch = len(fingerprints) > 1
            scene["initial_fingerprint"] = next(iter(fingerprints)) if len(fingerprints) == 1 else None
            scene["pairing"] = "MISMATCH" if mismatch else "PASS" if len(present) == len(METHODS) else "INCOMPLETE"
            candidate = methods[METHODS[1]]
            comps = {}
            for control in (METHODS[0], METHODS[2]):
                comps[control] = None if mismatch or candidate is None or methods[control] is None else comparison(
                    candidate, methods[control]
                )
            scene["candidate_minus_control"] = comps
            for method, metric in methods.items():
                counts = family_totals[method]
                counts["planned"] += 1
                if metric is None:
                    counts["missing"] += 1
                else:
                    counts["recorded"] += 1
                    counts[metric["terminal_reason"]] += 1
                    if metric["failure_stage"] is not None:
                        counts["failed_in_" + metric["failure_stage"]] += 1
        for method, counts in family_totals.items():
            totals[method].update(counts)
        family_rows.append(dict(seed=seed, methods=family_totals,
                                directions=[dict(direction_deg=angle, **scene) for angle, scene in scenes.items()]))
    pairing = Counter(scene["pairing"] for family in family_rows for scene in family["directions"])
    return dict(base_seed_count=len(family_rows), pairing=pairing, methods=totals, families=family_rows)


def attempt_ledger(runs, *, slot_kinds=("development", "independent", "technical")):
    """Derive per-attempt costs and terminal state from each worker's append-only event journal."""
    from descent_stage_ablation_v1 import ledger_prefix

    workers = {}
    for name, run in runs.items():
        directory = ROOT / run["directory"]
        path = directory / "events.jsonl"
        ledger = {}
        init = 0
        events, read_error = ledger_prefix(path, slot_kinds=slot_kinds)
        errors = [] if read_error is None else [dict(event="ledger_read_error", error=read_error)]
        for event in events:
            kind = event["event"]
            slot = event.get("slot")
            if kind == "admit":
                if slot in ledger:
                    errors.append(dict(event="duplicate_admission", slot=slot))
                ledger.setdefault(slot, dict(admission=event, invoked=0, returned=0, native_solves=0))
            elif kind in {"invoke", "return", "physical", "terminal"}:
                if slot in ledger:
                    if kind == "terminal":
                        ledger[slot]["recorded_terminal_reason"] = event.get("row", {}).get("reason")
                    else:
                        key = {"invoke": "invoked", "return": "returned", "physical": "native_solves"}[kind]
                        ledger[slot][key] += 1
                elif slot is None and kind == "physical":
                    init += 1
                else:
                    errors.append(dict(event="unassigned_event", record=event))
            elif kind in {"technical_error", "technical_stop", "worker_error", "checkpoint_error", "error"}:
                errors.append(event)
        charges = run["delta"]
        if run["status"] == "PASS" and (
                errors or sum(row["invoked"] for row in ledger.values()) != charges.get("transitions", 0)
                or sum(row["native_solves"] for row in ledger.values()) + init != charges.get("physical", 0)
        ):
            raise ValueError(f"Native journal counts disagree with reconciled {name} charges")
        worker_attempts = dict(startup_or_unassigned_solves=init, attempts=list(ledger.values()),
                               charged_before_first_admission=charges.get("attempts", 0)
                               - sum(event["event"] == "admit" for event in events),
                               journal_technical_events=errors)
        workers[name] = worker_attempts
    return workers


def plot_comparisons(phases, output):
    """Write a shared-seed comparison chart including policy failures and unobserved metrics."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    names = ("u020", "Decoupled", "Rules")
    colors = ("#325ca8", "#d46733", "#168476")
    markers = ("o", "s", "^")
    outcomes = {"success": "#257453", "deadline": "#ad691b", "fatal": "#ba3f37", None: "#c6c9ce"}
    figures = (("development", "Known development scenarios"), ("independent", "Independent wave seeds"))
    for phase, title in figures:
        families = phases[phase]["families"]
        indexed = [(family["seed"], scene) for family in families for scene in family["directions"]]
        if not indexed:
            continue
        height = max(4.2, 2 + len(indexed) * .42)
        fig, axes = plt.subplots(1, 4, sharey=True, figsize=(12.1, height), constrained_layout=True,
                                 gridspec_kw={"width_ratios": [1.6, 1.6, 1.6, 2.1]})
        for i, (seed, scene) in enumerate(indexed):
            if i and indexed[i - 1][0] != seed:
                for ax in axes:
                    ax.axhline(i - .5, color="#b4b8c1", linewidth=.8, zorder=0)
            for j, method in enumerate(METHODS):
                row = scene["methods"][method]
                offset = (-.22, 0., .22)[j]
                if row is not None:
                    values = (row["events_s"]["touch"], row["hold_accumulated_s"], row["force"]["peak_n"])
                    for ax, value in zip(axes[:3], values, strict=True):
                        if value is not None:
                            ax.scatter(value, i + offset, color=colors[j], marker=markers[j], s=25)
                reason = row["terminal_reason"] if row is not None else None
                label = "missing" if reason is None else reason.replace("_", " ")
                label = {"premature estimated handover": "premature handover",
                         "contact lost during unload": "contact lost unloading"}.get(label, label)
                axes[3].text(j, i, label, ha="center", va="center", fontsize=7,
                             color=outcomes.get(reason, "#854766"))
        for ax, xlabel in zip(axes[:3], ("First touch (s)", "Accumulated hold (s)", "100 Hz force peak (N)"), strict=True):
            ax.set_xlabel(xlabel)
            ax.grid(axis="x", alpha=.2)
            ax.set_axisbelow(True)
        axes[1].axvline(REQUIRED_HOLD_S, color="#494d58", linewidth=1, linestyle="--", alpha=.6)
        axes[0].set_yticks(range(len(indexed)), [f"{seed}  ·  {scene['direction_deg']}°" for seed, scene in indexed])
        axes[0].set_ylim(len(indexed) - .45, -.55)
        axes[3].set_xticks(range(3), names)
        axes[3].set_xlim(-.48, 2.48)
        axes[3].set_xlabel("Terminal outcome")
        legend = [Line2D([0], [0], marker=marker, color=color, label=label, linestyle="none")
                  for label, color, marker in zip(names, colors, markers, strict=True)]
        axes[0].legend(handles=legend, loc="lower left", bbox_to_anchor=(0, 1.02), ncols=3, frameon=False)
        fig.suptitle(title + f"  ·  {len(families)} base seeds", fontweight="bold")
        fig.savefig(output / f"{phase}_comparison.png", dpi=160)
        plt.close(fig)


def plot_mechanism(phases, mechanism, output):
    """Plot measured approach height and the commanded/actual normal speeds of seed 62003."""
    import matplotlib.pyplot as plt

    family = next(row for row in phases["development"]["families"] if row["seed"] == 62003)
    scenes = family["directions"]
    if any(scene["methods"][METHODS[1]] is None for scene in scenes):
        return
    fig, axes = plt.subplots(3, len(scenes), figsize=(11.6, 7.3), sharex=True, sharey="row", constrained_layout=True)
    for col, scene in enumerate(scenes):
        axes[0, col].set_title(f"{scene['direction_deg']}°")
        for method, color, label in zip(METHODS[:2], ("#325ca8", "#d46733"), ("u020", "Decoupled"), strict=True):
            ticks = mechanism[scene["methods"][method]["slot"]]
            t = [row["time_s"] for row in ticks]
            axes[0, col].plot(t, [row["height_m"] for row in ticks], color=color, label=label)
            axes[1, col].plot(t, [row["relative_z_after_stage_mps"] for row in ticks], color=color, label=label + " command")
            axes[1, col].plot(t, [row["actual_relative_foot_normal_mps"] for row in ticks], color=color,
                              linestyle="--", linewidth=1., label=label + " actual")
            axes[2, col].plot(t, [row["filtered_stage"] for row in ticks], color=color)
        for ax in axes[:, col]:
            ax.grid(alpha=.2)
        axes[2, col].set_xlabel("Episode time (s)")
    for ax, label in zip(axes[:, 0], ("Foot height (m)", "Deck-normal speed (m/s)", "Filtered stage"), strict=True):
        ax.set_ylabel(label)
    axes[0, 0].legend(frameon=False, fontsize=8)
    axes[1, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("Seed 62003 approach through first contact", fontweight="bold")
    fig.savefig(output / "development_mechanism.png", dpi=160)
    plt.close(fig)


def main():
    """Recompute the result JSON and paired charts without starting Isaac Sim or spending budget."""
    from descent_stage_ablation_v1 import BENCH, collect, historical_development

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", type=Path, default=BENCH)
    args = parser.parse_args()
    manifest = read_json(BENCH / "manifest.json")
    historical = read_json(BENCH.parent / "cold_start_recovery_v2" / "summary.json")["cross_round"]
    if {k: historical[k] for k in ("attempts", "transitions", "physical")} != dict(
            attempts=86, transitions=11890, physical=47594):
        raise ValueError("Sealed historical budget disagrees with the registered Goal")
    spent, settled, runs = collect(manifest, replay=True)
    archived = historical_development(manifest)
    flights, mechanism = collect_metrics({**archived, **settled})
    phases = {phase: summarize_phase(phase, slots, flights) for phase, slots in manifest["schedule"].items()}
    attempts = attempt_ledger(runs)
    current = {key: spent.get(key, 0) for key in manifest["budget"]}
    current["returned"] = sum(run["returned"] for run in runs.values())
    cumulative = {key: historical[key] + current[key] for key in ("attempts", "transitions", "returned", "physical")}
    result = dict(
        SCENARIO_EVIDENCE="ENGINEERING_SURROGATE_ONLY", REAL_SEA_SCENARIO_QUALIFICATION="BLOCKED_MODEL_DATA",
        REAL_REPLAY="BLOCKED_DATA", PX4_CLOSED_LOOP="NOT_RUN", ENGINEERING_VALUE="UNRESOLVED",
        FINAL_METHOD="NOT_COMPLETE", baseline_commit=manifest["baseline"], source_commit=manifest["source_commit"],
        manifest_sha256=sha256(BENCH / "manifest.json"),
        budget=dict(limits=manifest["budget"], current_round=current, historical=historical, cumulative=cumulative),
        method_order=METHODS, phases=phases, runs=runs, attempt_ledger=attempts,
    )
    args.report_dir.mkdir(parents=True, exist_ok=True)
    save_json(args.report_dir / "summary.json", result)
    plot_comparisons(phases, args.report_dir)
    plot_mechanism(phases, mechanism, args.report_dir)


if __name__ == "__main__":
    main()
