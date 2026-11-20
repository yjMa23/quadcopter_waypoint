"""Rebuild the three-method Otter diagnostic and plots from the immutable native journal."""

import argparse
from collections import Counter
import math
from pathlib import Path
from statistics import median

from cold_start_recovery_v1 import trace_rows
from descent_stage_ablation_report import (
    attempt_ledger, collect_metrics, comparison, difference,
)
from sea_deck_gap_v1 import ROOT, save_json, sha256
from vessel_motion_registration import BENCH, METHODS, REGISTRATION, read


CONTRASTS = ((METHODS[1], METHODS[0]), (METHODS[0], METHODS[2]), (METHODS[1], METHODS[2]))


def load_and_slip(attempt, metric):
    """Calculate discrete load and tangential foot travel using samples through the verdict."""
    steps = trace_rows(ROOT / attempt["directory"], attempt["terminal"])
    samples = [sample for step in steps for sample in step["physics"]]
    settled = samples[:round(metric["verdict_time_s"] * 100)]
    loaded = [sample for sample in settled if sample["contact"][0]]
    force = [sample["force"][0] for sample in loaded]
    slip = [math.hypot(*sample["velocity"][0][:2]) for sample in loaded]
    support = metric["events_s"]["support_confirmed"]
    metric["durations_s"]["after_truth_support_to_verdict"] = difference(metric["verdict_time_s"], support)
    metric["force"].update(
        contact_only_peak_through_verdict_n=max(force, default=None),
        contact_force_magnitude_sum_through_verdict_ns=.01 * sum(force),
        contact_only_largest_sample_load_ns=.01 * max(force) if force else None,
    )
    metric["contact_slip"] = dict(active_contact_samples=len(slip),
                                  contact_relative_tangent_path_m=.01 * sum(slip),
                                  contact_relative_tangent_peak_mps=max(slip, default=None))


def summarize(manifest, settled, metrics):
    """Return all planned cells, actual reset pairing, and the three signed within-scene contrasts."""
    scenes = {}
    for slot in manifest["schedule"]["formal"]:
        key = slot["scenario_id"]
        scene = scenes.setdefault(key, dict(manifest["scenarios"][key], scenario_id=key, methods={}))
        attempt = settled.get(slot["slot"])
        value = metrics.get(slot["slot"])
        if value is not None:
            load_and_slip(attempt, value)
        scene["methods"][slot["method"]] = value

    totals = {method: Counter(planned=len(scenes)) for method in METHODS}
    per_method = {}
    for scene in scenes.values():
        methods = scene["methods"]
        found = [result for result in methods.values() if result is not None]
        fingerprints = {result["initial_fingerprint"] for result in found}
        scene["initial_fingerprint"] = next(iter(fingerprints)) if len(fingerprints) == 1 else None
        scene["pairing"] = ("MISMATCH" if len(fingerprints) > 1 else
                            "PASS" if len(found) == len(METHODS) else "INCOMPLETE")
        scene["contrasts"] = {}
        for candidate, control in CONTRASTS:
            left, right = methods[candidate], methods[control]
            label = f"{candidate}_minus_{control}"
            scene["contrasts"][label] = None
            if left is not None and right is not None and len(fingerprints) == 1:
                delta = comparison(left, right)
                delta.update(
                    verdict_time_s=difference(left["verdict_time_s"], right["verdict_time_s"]),
                    deadline_margin_s=difference(left["deadline_margin_s"], right["deadline_margin_s"]),
                    contact_slip_path_m=difference(left["contact_slip"]["contact_relative_tangent_path_m"],
                                                   right["contact_slip"]["contact_relative_tangent_path_m"]),
                )
                scene["contrasts"][label] = delta
        for method, row in methods.items():
            if row is None:
                totals[method]["missing"] += 1
            else:
                totals[method].update(("valid", row["terminal_reason"]))
    for method, counts in totals.items():
        rows = [scene["methods"][method] for scene in scenes.values() if scene["methods"][method] is not None]
        medians = {}
        for key, values in (
            ("verdict_time_s", [row["verdict_time_s"] for row in rows]),
            ("deadline_margin_s", [row["deadline_margin_s"] for row in rows]),
            ("completed_time_s", [row["completion_time_s"] for row in rows]),
            ("hold_accumulated_s", [row["hold_accumulated_s"] for row in rows]),
            ("contact_peak_n", [row["force"]["peak_n"] for row in rows]),
        ):
            observed = [value for value in values if value is not None]
            medians[key] = dict(n=len(observed), median=median(observed) if observed else None)
        per_method[method] = dict(counts=dict(counts), medians=medians)
    return dict(wave_realizations=2, strict_pairing=dict(Counter(scene["pairing"] for scene in scenes.values())),
                methods=per_method, scenes=list(scenes.values()))


def plot_comparison(scenes, output):
    """Plot phase timing, deadline and 100 Hz force with explicit failure status for each slot."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    colors = ("#325ca8", "#d46733", "#168476")
    markers = ("o", "s", "^")
    names = ("u020", "Decoupled", "Rules")
    outcomes = {"success": "#257453", "deadline": "#935912", "fatal": "#ac3633", "missing": "#565c6a"}
    fig, axes = plt.subplots(1, 5, sharey=True, figsize=(15.2, 7.0), layout="constrained",
                             gridspec_kw={"width_ratios": [1, 1, 1, 1, 2.]})
    for index, scene in enumerate(scenes):
        if index and scene["wave_seed"] != scenes[index - 1]["wave_seed"]:
            for ax in axes:
                ax.axhline(index - .5, color="#a1a7b2", linewidth=.9, zorder=0)
        for method_index, method in enumerate(METHODS):
            result = scene["methods"][method]
            reason = "missing" if result is None else result["terminal_reason"]
            axes[4].text(method_index, index, reason.replace("_", " "), ha="center", va="center",
                         fontsize=7, color=outcomes.get(reason, "#604976"))
            if result is None:
                continue
            values = (result["events_s"]["touch"], result["verdict_time_s"],
                      result["deadline_margin_s"], result["force"]["contact_only_peak_through_verdict_n"])
            for ax, value in zip(axes[:4], values, strict=True):
                if value is not None:
                    ax.scatter(value, index + (-.23, 0., .23)[method_index],
                               c=colors[method_index], marker=markers[method_index], s=26)
    for ax, label in zip(axes[:4], ("First touch (s)", "Terminal verdict (s)", "Deadline margin (s)",
                                    "100 Hz contact peak (N)"), strict=True):
        ax.set_xlabel(label)
        ax.grid(axis="x", alpha=.22)
        ax.set_axisbelow(True)
    axes[2].axvline(0., color="#535963", linewidth=.8, linestyle="--")
    axes[0].set_yticks(range(len(scenes)), [
        f"{row['wave_seed']} / {row['initial_state_seed']} / {row['direction_deg']}°" for row in scenes
    ])
    axes[0].set_ylim(len(scenes) - .45, -.55)
    axes[0].set_ylabel("Wave seed / initial-state seed / ENU propagation")
    axes[4].set_xticks(range(3), names)
    axes[4].set_xlim(-.52, 2.52)
    axes[4].set_xlabel("Terminal outcome")
    handles = [Line2D([0], [0], marker=marker, color=color, label=label, linestyle="none")
               for marker, color, label in zip(markers, colors, names, strict=True)]
    fig.suptitle("Otter 80 kg | 2 wave realizations, 12 paired scenes", fontweight="bold")
    axes[0].legend(handles=handles, loc="lower left", bbox_to_anchor=(-.03, 1.02), frameon=False, ncols=3)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main():
    """Reconcile native evidence and regenerate the ledger, per-scene summary, and comparison plot."""
    from vessel_motion_source_v1 import collect

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=BENCH)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = read(REGISTRATION)
    counts, settled, runs = collect(manifest, replay=True)
    formal = {row["slot"] for row in manifest["schedule"]["formal"]}
    valid = {slot: value for slot, value in settled.items() if slot in formal}
    results, _ = collect_metrics(valid)
    summary = summarize(manifest, valid, results)
    summary.update(formal_planned=len(formal), formal_valid=len(results),
                   missing_formal_slots=sorted(formal - results.keys()), charges=dict(counts),
                   historical_charges=manifest["historical_charges"],
                   cumulative_charges={k: previous + counts[k]
                                       for k, previous in manifest["historical_charges"].items()},
                   registration_sha256=sha256(REGISTRATION))
    save_json(args.output_dir / "summary.json", summary)
    save_json(args.output_dir / "attempt_ledger.json", attempt_ledger(runs, slot_kinds=("formal", "technical")))
    plot_comparison(summary["scenes"], args.output_dir / "formal_comparison.png")
    print(f"{len(results)}/{len(formal)} valid formal slots, {summary['strict_pairing']}")


if __name__ == "__main__":
    main()
