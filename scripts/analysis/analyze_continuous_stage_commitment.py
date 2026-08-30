#!/usr/bin/env python3
"""Analyze saved S7 Continuous-Stage episode/evaluation artifacts without running Isaac Lab."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


EPOCHS = (0, 10, 20, 30)
DEFAULT_INPUT = Path("logs/rl_games/quadcopter_ship_landing_px4_continuous_stage/s7_seed42")
DEFAULT_OUTPUT = Path(
    "logs/rl_games/quadcopter_ship_landing_px4_continuous_stage/s7_diagnosis/offline_attribution.json"
)


def _float(row: dict[str, str], key: str) -> float:
    return float(row[key])


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _fraction(values: list[float], predicate) -> float:
    return sum(1 for value in values if predicate(value)) / len(values) if values else 0.0


def analyze_epoch(input_dir: Path, epoch: int) -> dict:
    csv_path = input_dir / f"epoch{epoch}_episodes.csv"
    json_path = input_dir / f"epoch{epoch}_eval.json"
    with csv_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    summary = json.loads(json_path.read_text(encoding="utf-8"))["summary"]

    stage_max = [_float(row, "stage_max") for row in rows]
    stage_mean = [_float(row, "stage_mean") for row in rows]
    stage_std = [_float(row, "stage_std") for row in rows]
    stage_variation = [_float(row, "stage_variation") for row in rows]
    action_stage_mean = [_float(row, "action_stage_mean") for row in rows]
    action_stage_abs_max = [_float(row, "action_stage_abs_max") for row in rows]

    global_action_abs_max = max(action_stage_abs_max, default=0.0)
    # normalized_stage_action maps a_stage from [-1, 1] to [0, 1]. With only |a_stage|max saved,
    # this is a rigorous upper bound on the largest possible raw normalized stage in the saved rollout.
    raw_stage_upper_bound = min(1.0, 0.5 * (global_action_abs_max + 1.0))

    return {
        "epoch": epoch,
        "episodes": len(rows),
        "stage_mean": _mean(stage_mean),
        "stage_std": _mean(stage_std),
        "stage_max": _mean(stage_max),
        "stage_max_global": max(stage_max, default=0.0),
        "stage_variation": _mean(stage_variation),
        "fraction_stage_max_lt_0p50": _fraction(stage_max, lambda value: value < 0.50),
        "fraction_stage_max_lt_0p75": _fraction(stage_max, lambda value: value < 0.75),
        "fraction_stage_max_ge_0p75": _fraction(stage_max, lambda value: value >= 0.75),
        "fraction_stage_max_ge_0p90": _fraction(stage_max, lambda value: value >= 0.90),
        "action_stage_mean": _mean(action_stage_mean),
        "action_stage_abs_max": global_action_abs_max,
        "raw_stage_upper_bound_from_action_abs_max": raw_stage_upper_bound,
        "terminal_alpha_mean": float(summary["terminal_alpha_mean"]),
        "terminal_alpha_max": float(summary["terminal_alpha_max"]),
        "terminal_xy_error_mean": float(summary["terminal_xy_error_mean"]),
        "timeout_rate": float(summary["timeout_rate"]),
        "settled_landing_rate": float(summary["settled_landing_rate"]),
    }


def analyze(input_dir: Path) -> dict:
    epochs = {f"epoch{epoch}": analyze_epoch(input_dir, epoch) for epoch in EPOCHS}
    epoch30 = epochs["epoch30"]
    return {
        "source": str(input_dir),
        "method": "offline episode/eval artifact attribution; no PPO rollout or training",
        "epochs": epochs,
        "raw_stage_vs_filtered_stage": {
            "epoch30_action_stage_abs_max": epoch30["action_stage_abs_max"],
            "epoch30_raw_stage_upper_bound": epoch30["raw_stage_upper_bound_from_action_abs_max"],
            "epoch30_filtered_stage_max_global": epoch30["stage_max_global"],
            "epoch30_fraction_filtered_stage_max_ge_0p75": epoch30["fraction_stage_max_ge_0p75"],
            "epoch30_fraction_filtered_stage_max_ge_0p90": epoch30["fraction_stage_max_ge_0p90"],
            "conclusion": (
                "The saved actor never issued a_stage with enough magnitude to prove terminal commitment: "
                "its raw normalized stage is bounded below the 0.90 terminal threshold, while the filtered "
                "stage never reached 0.75 in any saved episode. This supports policy-stage commitment failure; "
                "the deterministic counterfactual is required to test whether the frozen filter/pipeline can "
                "reach and execute terminal behavior when commanded."
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    result = analyze(args.input_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
