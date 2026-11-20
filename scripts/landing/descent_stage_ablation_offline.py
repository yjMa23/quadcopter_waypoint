"""Recompute the 24 archived landing pairs for the descent-stage ablation gate."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

from _descent_stage_analysis import (
    CHECK_TOL, DT_S, HEIGHT_PHASES, ROOT, analyze_approach, json_lines, native_episodes,
    verify_runtime_default,
)
from _sea_deck_gap_analysis import episode_metrics


ARCHIVE = ROOT / "benchmarks/landing_v2/cold_start_recovery_v2"
WAVE_REGISTRATION = ROOT / "benchmarks/landing_v2/sea_deck_gap_v1/manifest.json"
OUTPUT = ROOT / "benchmarks/landing_v2/descent_stage_ablation_v1"
SEEDS = tuple(range(62000, 62008))
ANGLES = (0, 45, 90)
METHODS = ("u020", "rules")
DEADLINE_S, RETENTION_REQUIRED_S = 10., 1.


def _read(path):
    """Read a registered JSON artifact."""
    return json.loads(path.read_text())


def _hash(path):
    """Compute SHA-256 of exact archive bytes."""
    return sha256(path.read_bytes()).hexdigest()


def _delta(end, start):
    """Subtract physical-time events in seconds, preserving unavailable endpoints."""
    return None if end is None or start is None else round(end - start, 8)


def _timing(native, terminal, metrics):
    """Return sampled terminal intervals and unmodified cumulative evaluator timers."""
    events = metrics["events_s"]
    touch, support, lock = (events[key] for key in ("touch", "support_confirmed", "supervisor_lock"))
    unload_begin, unload_end = (events[key] for key in ("unload_start", "unload_complete"))
    hold, complete = events["hold_start"], events["hold_complete"]
    verdict = metrics["verdict_time_s"]
    count = round(verdict / DT_S)
    evaluator = native[count]["evaluator"]
    for key in ("support_s", "unload_s", "retention_s"):
        if not math.isclose(evaluator[key], terminal[key], abs_tol=1e-9):
            raise ValueError(f"Native/terminal {key} counter mismatch")
    # Each positive counter first credits the solved interval ending at its report timestamp.
    # A hold-start sample at t already contributes one 10 ms interval to retention.
    hold_eligible = None if hold is None else round(hold - DT_S, 8)
    return dict(
        events_s=events, reason=terminal["reason"], failure_stage=metrics["failure_stage"],
        completion_s=complete, physical_verdict_s=verdict,
        first_touch_s=touch, touch_to_support_s=_delta(support, touch),
        touch_to_supervisor_lock_s=_delta(lock, touch),
        unload_elapsed_between_sample_ends_s=_delta(unload_end, unload_begin),
        unload_accumulated_s=evaluator["unload_s"], support_accumulated_s=evaluator["support_s"],
        applied_scale_by_unload_interval=[
            dict(time_s=round(r["episode_time_s"], 8), scale=r["applied_scale"])
            for r in native[1:count + 1] if r["applied_terminal"] and 0 < r["evaluator"]["state"] <= 2
            and r["evaluator"]["retention_s"] == 0.
        ],
        hold_first_interval_start_s=hold_eligible,
        hold_sample_end_to_verdict_s=_delta(verdict, hold),
        hold_accumulated_s=evaluator["retention_s"],
        hold_shortfall_s=round(max(0., RETENTION_REQUIRED_S - evaluator["retention_s"]), 8),
        deadline_remaining_at_hold_first_sample_end_s=_delta(DEADLINE_S, hold),
        deadline_budget_from_hold_first_interval_start_s=_delta(DEADLINE_S, hold_eligible),
        deadline_margin_at_verdict_s=_delta(DEADLINE_S, verdict),
        first_touch_sample=None if touch is None else dict(
            e_d_m=terminal["first_contact_error_m"], u_d_mps=terminal["first_contact_velocity_mps"],
            normal_speed_mps=terminal["first_contact_velocity_mps"][2],
            tangent_speed_mps=math.hypot(*terminal["first_contact_velocity_mps"][:2]),
            angle_rad=terminal["first_contact_angle_rad"], angular_speed_rps=terminal["first_contact_angular_rps"],
        ),
        force=metrics["force"], footprint=metrics["footprint"], failure_predicates=metrics["failure_predicates"],
    )


def _paired(learning, rules):
    """Compute u020-minus-rules time differences within one angle/seed pair."""
    keys = ("first_touch_s", "touch_to_support_s", "touch_to_supervisor_lock_s",
            "unload_accumulated_s", "hold_accumulated_s", "hold_shortfall_s", "completion_s",
            "physical_verdict_s", "deadline_margin_at_verdict_s")
    result = {key: _delta(learning[key], rules[key]) for key in keys}
    for key in ("hold_start", "support_confirmed", "supervisor_lock", "unload_start", "unload_complete"):
        result[key + "_s"] = _delta(learning["events_s"][key], rules["events_s"][key])
    return result


def _wave_summary(wave):
    """Retain exact shared wave identity, sea-state parameters, and links to all components."""
    return dict(
        sha256=sha256(json.dumps(wave, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        hs_m=wave["hs_m"], tp_s=wave["tp_s"], gamma=wave["gamma"],
        components=len(wave["omega_rad_s"]),
        frequency_limits_hz=[x / math.tau for x in (wave["omega_rad_s"][0], wave["omega_rad_s"][-1])],
        full_components_ref=str(WAVE_REGISTRATION.relative_to(ROOT)) + f"#waves/{wave['seed']}",
    )


def rebuild():
    """Validate all source pairs and regenerate machine-readable offline evidence."""
    old_summary = _read(ARCHIVE / "summary.json")
    resume = _read(ARCHIVE / "formal_export_resume.json")["first_slot"]
    wave_reg = _read(WAVE_REGISTRATION)
    expected = {
        f"formal/sea_deck_gap_dir{angle:03d}/{seed}/{method}"
        for angle in ANGLES for seed in SEEDS for method in METHODS
    }
    per_slot, focus = {}, {}
    for worker in ("formal", "formal-resume"):
        worker_path = ARCHIVE / "recorded" / worker
        native_path = worker_path / "samples.jsonl.gz"
        ledger = list(json_lines(worker_path / "events.jsonl"))
        initial = {r["slot"]: r for r in ledger if r["event"] == "initial"}
        terminal = {r["slot"]: r for r in ledger if r["event"] == "terminal"}
        if worker == "formal":
            slot = resume["slot"]
            if (resume["status"] != "RECOVERED_POST_EPISODE_SERIALIZATION" or slot not in initial
                    or initial[slot]["fingerprint"] != resume["initial_fingerprint"]
                    or any(_hash(worker_path / path) != digest for path, digest
                           in resume["artifact_sha256"].items())):
                raise ValueError("Original first-slot recovery receipt is incompatible")
            trace = f"{slot}/trace.jsonl.gz"
            terminal[slot] = dict(
                row=_read(worker_path / slot / "episodes.json")[0],
                trace=trace, trace_sha256=resume["artifact_sha256"][trace],
            )
        elif any(_hash(worker_path / path) != digest for path, digest
                 in old_summary["runs"][worker]["artifact_sha256"].items()):
            raise ValueError("Resumed formal archive differs from the published artifact hashes")
        if set(initial) != set(terminal) or set(initial) & set(per_slot):
            raise ValueError("Missing or duplicate archived formal slot")
        for slot, native in native_episodes(native_path, set(terminal)):
            receipt = terminal[slot]
            trace_path = worker_path / receipt["trace"]
            if _hash(trace_path) != receipt["trace_sha256"]:
                raise ValueError(f"Incorrect archived trace digest for {slot}")
            public = list(json_lines(trace_path))
            approach, ticks = analyze_approach(native, public)
            replay = verify_runtime_default(native)
            events = episode_metrics(public, receipt["row"])
            if "metrics" in receipt and receipt["metrics"] != events:
                raise ValueError(f"Archived and reconstructed terminal evidence diverged for {slot}")
            init = initial[slot]
            seed, method = init["seed"], init["method"]
            if init["trajectory"]["wave"] != wave_reg["waves"][str(seed)]:
                raise ValueError(f"Unregistered wave in {slot}")
            if init["observation"] != native[0]["observation"]:
                raise ValueError(f"Initial observation fingerprint changed for {slot}")
            angle = int(init["profile"][-3:])
            c = native[0]["truth"]["e_d"]
            per_slot[slot] = dict(
                input_fingerprint=init["fingerprint"],
                initial_relative_e_d_m=c, initial_height_m=c[2], initial_lateral_error_m=math.hypot(*c[:2]),
                initial_body_pose_enu_xyzw=native[0]["body_pose_xyzw"],
                initial_deck_pose_enu_xyzw=native[0]["deck_pose_xyzw"],
                frozen_sensor=init["sensor"], frozen_profile=init["trajectory"]["profile"],
                trace_sha256=receipt["trace_sha256"], trace=str(trace_path.relative_to(ROOT)),
                native_archive=str(native_path.relative_to(ROOT)), solved_samples=len(native) - 1,
                timing=_timing(native, receipt["row"], events), approach=approach, default_runtime_replay=replay,
            )
            if seed == 62003:
                focus[angle, method] = ticks
    if set(per_slot) != expected:
        raise ValueError(f"Incomplete formal archive: {sorted(set(per_slot) ^ expected)}")

    pairs = []
    for seed in SEEDS:
        for angle in ANGLES:
            old_pair = next(p for p in old_summary["cells"][str(angle)]["pairs"] if p["seed"] == seed)
            inputs = {m: per_slot[f"formal/sea_deck_gap_dir{angle:03d}/{seed}/{m}"] for m in METHODS}
            if any(d["input_fingerprint"] != old_pair["fingerprint"] for d in inputs.values()):
                raise ValueError(f"Historical paired initial fingerprint mismatch for {seed}/{angle}")
            if any(d["timing"]["events_s"] != old_pair["method_metrics"][m]["events_s"]
                   or d["timing"]["reason"] != old_pair["outcome"][m] for m, d in inputs.items()):
                raise ValueError(f"Historical paired event mismatch for {seed}/{angle}")
            if inputs["u020"]["initial_relative_e_d_m"] != inputs["rules"]["initial_relative_e_d_m"]:
                raise ValueError(f"Historical paired native initial state mismatch for {seed}/{angle}")
            pairs.append(dict(
                seed=seed, angle_deg=angle, initial_height_m=inputs["u020"]["initial_height_m"],
                initial_lateral_error_m=inputs["u020"]["initial_lateral_error_m"],
                methods=inputs, u020_minus_rules_timing_s=_paired(*(inputs[m]["timing"] for m in METHODS)),
            ))

    mechanism_by_seed = {}
    for seed in SEEDS:
        approaches = [p["methods"]["u020"]["approach"]["phases"] for p in pairs if p["seed"] == seed]
        mechanism_by_seed[str(seed)] = {
            phase: [a[phase].get("stage_suppressed_command_distance_m") for a in approaches]
            for phase in ("precontact", *HEIGHT_PHASES)
        }
    # The physical question remains open. This check establishes the exact proposed map is
    # materially reducing command-side descent in both observed slowdown windows at all 3 angles.
    focus_mechanism = mechanism_by_seed["62003"]
    for phase in ("slowdown_high_0p78_to_0p86m", "slowdown_low_0p23_to_0p30m"):
        if not all(x is not None and x > 0. for x in focus_mechanism[phase]):
            raise ValueError(f"Archived slowdown premise failed in {phase}")
    replay_errors = {
        key: max(d["default_runtime_replay"]["max_error"][key] for d in per_slot.values())
        for key in next(iter(per_slot.values()))["default_runtime_replay"]["max_error"]
    }
    return dict(
        qualification=dict(
            status="PASS", archived_slots=len(per_slot), archived_pairs=len(pairs),
            base_seed_count=len(SEEDS), new_physical_samples=0,
            default_runtime_replay_authorized_intervals=sum(
                d["default_runtime_replay"]["authorized_intervals"] for d in per_slot.values()),
            default_runtime_replay_max_error=replay_errors,
            numeric_replay_absolute_tolerance=CHECK_TOL,
            stage_suppression_positive_in_focus_both_bands_all_angles=True,
        ),
        definitions=dict(
            timestep_s=DT_S, action_hold_ticks=4, deadline_s=DEADLINE_S,
            retention_required_s=RETENTION_REQUIRED_S, angles_in_seed_arrays_deg=list(ANGLES),
            initial_state_and_wave_seed_confounded=True,
            history_baseline_only=True,
            projection_epsilon=1e-7,
            height_bands=dict(
                early_high_above_0p60m="(0.60, infinity)", middle_0p15_to_0p60m="(0.15, 0.60]",
                near_below_0p15m="(-infinity, 0.15]", slowdown_high_0p78_to_0p86m="(0.78, 0.86]",
                slowdown_low_0p23_to_0p30m="(0.23, 0.30]",
            ),
            phase_assignment="Prior native height at command boundary. Precontact includes the 10 ms interval ending at touchdown.",
            command_integral="Integrated positive difference of after-stage minus before-stage downward command. Units m at the command layer only.",
            smoothing="Raw/applied difference when no current velocity-reference projection is active. Earlier limiter state can persist.",
            reference_and_coordinator_constraints="Separate projection counters for reference speed/slew and final coordinated acceleration/tilt/jerk.",
            raw_world_reference="Body origin ENU from randomized wave/estimate point twist, deck rotation and body-to-foot twist.",
            applied_native_foot_normal="Applied ENU body reference shifted to foot and relative deck target on matching native state, then projected along native deck normal.",
            actual_native_foot_normal="Deck-frame physical relative foot-to-target point velocity. Rotating-frame height derivative and finite height change are separate.",
            phase_thresholds_role="Descriptive fixed bands, with no control role.",
        ),
        frozen_sea_response=wave_reg["sea_state"],
        archived_waves={str(seed): _wave_summary(wave_reg["waves"][str(seed)]) for seed in SEEDS},
        seed_group_u020_command_distance_m=mechanism_by_seed,
        pairs=pairs,
    ), focus


def write_plot(path, focus):
    """Render recorded 62003 velocity, stage and native geometry in the three paired conditions."""
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(3, 3, figsize=(14., 8.), sharex="col", sharey="row", layout="constrained")
    for column, angle in enumerate(ANGLES):
        u = focus[angle, "u020"]
        rule = focus[angle, "rules"]

        def series(rows, key):
            """Extract time-series values already aligned at 100 Hz."""
            return np.array([row[key] for row in rows])

        t, tr = series(u, "time_s"), series(rule, "time_s")
        ax = axs[0, column]
        ax.set_title(f"{angle}° propagation")
        for key, label, color in (
            ("relative_z_before_stage_mps", "Raw descent command", "#2355a2"),
            ("relative_z_after_stage_mps", "After stage scaling", "#a0510a"),
            ("applied_native_foot_normal_mps", "Applied at native foot", "#15765f"),
            ("actual_relative_foot_normal_mps", "Native foot velocity", "#141721"),
        ):
            ax.plot(t, series(u, key), color=color, label=label, lw=1.35)
        axs[1, column].plot(t, series(u, "stage_request"), color="#7257ac", label="Stage request")
        axs[1, column].plot(t, series(u, "filtered_stage"), color="#a0510a", label="Filtered stage")
        axs[2, column].plot(t, series(u, "height_m"), color="#2355a2", label="u020 height")
        axs[2, column].plot(tr, series(rule, "height_m"), color="#5c6370", label="rules height")
        axs[2, column].plot(t, series(u, "lateral_error_m"), color="#15765f", label="u020 lateral error")
        axs[2, column].set_xlabel("Episode time (s)")
        for row in range(3):
            ax = axs[row, column]
            for name in ("slowdown_high_0p78_to_0p86m", "slowdown_low_0p23_to_0p30m"):
                lo, hi = HEIGHT_PHASES[name]
                h = series(u, "height_before_m")
                ix = t[(h > lo) & (h <= hi)]
                if len(ix):
                    ax.axvspan(ix[0] - DT_S, ix[-1], color="#c39b4a", alpha=.14, lw=0, zorder=0)
            ax.grid(axis="y", color="#dddddd", linewidth=.5)
            if column == 0:
                ax.legend(loc="best", fontsize=8, framealpha=.95)
    for row, label in enumerate(("Deck-normal velocity (m/s)", "Stage (fraction)", "Native deck-frame distance (m)")):
        axs[row, 0].set_ylabel(label)
    fig.suptitle("Archived seed 62003 approach and command reconstruction")
    fig.savefig(path, dpi=145)
    plt.close(fig)


def main():
    """Write the reproducible offline gate artifacts without starting Kit or sampling physics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    report, focus = rebuild()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "offline_decomposition.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
    )
    write_plot(args.output_dir / "offline_62003.png", focus)
    print(json.dumps(report["qualification"], sort_keys=True))


if __name__ == "__main__":
    main()
