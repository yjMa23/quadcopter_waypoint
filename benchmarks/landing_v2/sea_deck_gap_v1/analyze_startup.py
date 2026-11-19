"""Rebuild the cold-start comparison from two recorded public steps per trace."""

import argparse
import json
import math
from pathlib import Path


def rebuild(evidence, output):
    """Write first-solve numerical comparisons and an eight-solve figure from saved trace excerpts."""
    import matplotlib.pyplot as plt

    traces = evidence["traces"]
    selected = ("archive_cold_h090", "live_warm_h090", "sea_deck_gap_dir000",
                "sea_deck_gap_dir045", "sea_deck_gap_dir090")
    labels = ("Archived h090, cold", "Current h090, warm", "0°, cold", "45°, warm", "90°, warm")
    colors = ("#b13c55", "#455fb6", "#b35919", "#247c6c", "#57646f")
    axes_rows = {name: [sample for step in traces[name]["public_steps"] for sample in step["physics"]]
                 for name in selected}
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True, layout="constrained")
    summaries = {}
    for i, (name, label, color) in enumerate(zip(selected, labels, colors, strict=True)):
        rows = axes_rows[name]
        x = [row["error"][0][0] for row in rows]
        u = [row["velocity"][0][0] for row in rows]
        initial = traces[name]
        delta = x[0] - initial["reset_observation"][0]
        summaries[name] = dict(first_global_sample=rows[0]["sample_id"],
                               first_delta_from_reset_e_dx_m=delta,
                               first_four_e_dx_m=x[:4], first_four_u_dx_mps=u[:4],
                               fourth_raw_reference_x_mps=rows[3]["raw_reference"][0][0])
        col = int(i >= 2)
        for row, values in enumerate((x, u)):
            axes[row, col].plot(range(1, len(values) + 1), values, "-o", ms=3, label=label, color=color)
    for col, title in enumerate(("Old h090 anchor", "Stochastic qualification probes")):
        axes[0, col].set_title(title)
        axes[0, col].legend(fontsize=8, loc="best")
        axes[1, col].set_xlabel("Solved sample after reset (10 ms each)")
        for ax in axes[:, col]:
            ax.axvline(4, color="#777777", linestyle=":", linewidth=1)
            ax.grid(alpha=.2)
    axes[0, 0].set_ylabel("Foot-to-target error x (m)")
    axes[1, 0].set_ylabel("Physical relative velocity x (m/s)")
    old, warm = (traces[name]["public_steps"] for name in selected[:2])
    old_s, warm_s = (axes_rows[name] for name in selected[:2])
    pos, foot_z = old_s[0]["robot_xy_from_origin_m"][0], old_s[0]["robot_z_m"][0] - .035
    predicted_error = [pos[0] - .04, pos[1] + .03, foot_z - .32]
    old_times, new_times = evidence["anchor_event_expected"], evidence["anchor_event_actual"]
    result = dict(
        traces=summaries,
        anchor_initial_observation_equal=traces[selected[0]]["reset_observation"] == traces[selected[1]]["reset_observation"],
        anchor_first_action_equal=old[0]["action"] == warm[0]["action"],
        anchor_first_three_commands_equal=all(
            a[key] == b[key] for a, b in zip(old_s[:3], warm_s[:3], strict=True)
            for key in ("raw_reference", "applied_reference", "applied_force_b_n", "applied_torque_b_nm")),
        archive_first_solve_authored_pose_prediction_residual_m=math.dist(predicted_error, old_s[0]["error"][0]),
        anchor_second_action_delta_max=max(abs(a-b) for a, b in zip(old[1]["action"][0], warm[1]["action"][0], strict=True)),
        anchor_event_delta_s={key: round(new_times[key] - val, 6)
                              for key, val in old_times.items() if val is not None and new_times[key] is not None},
        analytic_dir000_seed62000_max_com_step_m=evidence["analytic_dir000_seed62000_max_com_step_m"],
    )
    output.mkdir(parents=True, exist_ok=True)
    (output / "startup_comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    fig.savefig(output / "startup.png", dpi=160)
    plt.close(fig)


def main():
    """Load the committed excerpt and write the requested offline comparison artifacts."""
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rebuild(json.loads((root / "recorded/startup_samples.json").read_text()), args.output)


if __name__ == "__main__":
    main()
