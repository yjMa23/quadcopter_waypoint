"""Render the first registered failure and its same-seed candidate trajectory."""

import argparse
import gzip
import itertools
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analyze import json_lines


def trajectory(row):
    """Return local solved time (s) and four SI series for the indexed episode."""
    with gzip.open(row["trace_path"], "rt") as stream:
        steps = itertools.islice(json_lines(stream), row["trace_step_start"], row["trace_step_stop"])
        samples = [s for step in steps for s in step["physics"]]
    return ([i / 100 for i in range(1, len(samples) + 1)],
            [[s["error"][0][2] for s in samples],
             [math.hypot(*s["error"][0][:2]) for s in samples],
             [s["force"][0] for s in samples],
             [s["zero_output_retention_s"][0] for s in samples]])


def main():
    """Read the closed ledger and save the first available matched failure in the frozen order."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ledger", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with gzip.open(args.ledger, "rt") as stream:
        rows = list(json_lines(stream))
    failed = next((r for r in rows if r["status"] == "valid" and not r["success"]), None)
    if failed is None:
        return
    candidate = next(r for r in rows if r["method"] == "candidate"
                     and r["profile"] == failed["profile"] and r["seed"] == failed["seed"])
    if candidate["status"] != "valid" or failed["fingerprint"] != candidate["fingerprint"]:
        raise ValueError("No qualified same-seed comparison for the selected failure")
    profile = failed["profile"].removeprefix("combined_centered_")
    phase = failed["metrics"]["failure"]["phase"]
    if failed is candidate:
        policies = [(candidate, "u020", "#00546a")]
    else:
        policies = [(candidate, "u020", "#00546a"), (failed, failed["method"], "#b34824")]
    panels = ["Foot normal error (m)", "Foot lateral error (m)",
              "Deck contact force (N)", "Zero-output hold (s)"]
    fig, axes = plt.subplots(2, 2, sharex=True, figsize=(9.5, 5.6), layout="constrained")
    for row, name, color in policies:
        time, values = trajectory(row)
        for ax, label, values_y in zip(axes.flat, panels, values, strict=True):
            ax.plot(time, values_y, label=name, color=color, linewidth=1.35)
            ax.grid(alpha=.22)
            ax.set_ylabel(label)
            ax.set_xlim(0, 10.05)
        touch = row["metrics"]["contact_s"]
        if touch is not None:
            axes[0, 0].axvline(touch, color=color, linewidth=1, linestyle=":")
    axes[0, 0].legend(frameon=False, loc="upper right")
    axes[1, 1].axhline(1., color="#696969", linestyle="--", linewidth=1)
    for ax in axes[1]:
        ax.set_xlabel("Time since reset (s)")
    fig.suptitle(f"{profile} / seed {failed['seed']}  |  {failed['method']}: {failed['reason']} ({phase})",
                 fontsize=13)
    fig.savefig(args.output, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
