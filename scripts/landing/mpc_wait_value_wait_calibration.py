#!/usr/bin/env python3
"""Offline conditional calibration evaluator for approach-hold acquisitions."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path


MODEL_SHA256 = "5382b6acfd291212b8e075e86caf9f07c9b5f513bc8960ef17805771ee2e82bc"


def _rows(path: Path) -> list[dict]:
    """Load a JSONL evidence file and require object-valued rows."""
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError("evidence rows must be JSON objects")
    return rows


def _vector(value, size: int) -> list[float]:
    """Return one exact finite numeric vector or reject malformed evidence."""
    if (not isinstance(value, list) or len(value) != size or
            any(isinstance(item, bool) or not isinstance(item, (int, float)) or
                not math.isfinite(item) for item in value)):
        raise ValueError(f"expected a finite {size}-element vector")
    return [float(item) for item in value]


def _screen(path: Path) -> dict:
    """Validate the sealed eight-field numerical screen without synthesizing rows."""
    document = json.loads(path.read_text())
    records = document.get("records") if isinstance(document, dict) else None
    if not isinstance(records, list) or any(not isinstance(row, list) or len(row) != 8
                                            for row in records):
        raise ValueError("screen must contain eight-field numerical records")
    successes = [row for row in records if row[1] == "VALIDATED_CANDIDATE"]
    failures = [row for row in records if row[1] != "VALIDATED_CANDIDATE"]
    summary = {"records": len(records), "successes": len(successes),
               "failures": len(failures),
               "late_successes": sum(row[0] >= 800 for row in successes),
               "legality_null": sum(row[6] is None for row in records)}
    if summary != {"records": 199, "successes": 171, "failures": 28,
                   "late_successes": 33, "legality_null": 199}:
        raise ValueError("screen numerical counts differ from the sealed archive")
    return summary


def _model(path: Path) -> dict:
    """Require the exact logged mass, COM, and inertia profile used by evaluation."""
    value = json.loads(path.read_text())
    mass = value.get("mass_kg")
    com = _vector(value.get("root_link_to_com_m"), 3)
    matrix = value.get("inertia_kg_m2")
    if not isinstance(matrix, list) or len(matrix) != 3:
        raise ValueError("model inertia must be a three-by-three matrix")
    rows = [_vector(row, 3) for row in matrix]
    inertia = [rows[index][index] for index in range(3)]
    if (hashlib.sha256(path.read_bytes()).hexdigest() != MODEL_SHA256 or
            isinstance(mass, bool) or not isinstance(mass, (int, float)) or
            not math.isfinite(mass) or mass <= 0 or any(item <= 0 for item in inertia)):
        raise ValueError("model identity or physical values differ")
    return {"sha256": MODEL_SHA256, "mass_kg": float(mass),
            "com_m": com, "inertia_kgm2": inertia}


def evaluate_run(arrived_packets: Path, responses: Path, screen: Path, model: Path,
                 wave: int) -> dict:
    """Compute conditional empirical residuals solely from true logged fields.

    Policy responses are checked separately and may contain only arrived observations;
    post-step records are truth-only evaluator inputs.
    """
    if wave in (64200, 64201):
        raise ValueError("scored waves are excluded")
    packets, response_rows = _rows(arrived_packets), _rows(responses)
    screen_summary, model_identity = _screen(screen), _model(model)
    if not packets:
        raise ValueError("no arrived packets")
    for row in response_rows:
        response = row.get("response", {})
        if any(key in response for key in ("post_body", "post_deck", "force_flu_n", "torque_flu_nm")):
            raise ValueError("policy response contains future truth")
    position, rotation, motion, force = [], [], [], []
    controls = []
    previous_tick = None
    previous_source_time = None
    five_tick_groups = 0
    consecutive = 0
    for row in packets:
        record = row.get("record")
        if not isinstance(record, dict):
            raise ValueError("missing actual post-step record")
        tick = record.get("tick")
        if type(tick) is not int:
            raise ValueError("invalid actual tick")
        consecutive = consecutive + 1 if previous_tick is not None and tick == previous_tick + 1 else 1
        if consecutive == 5:
            five_tick_groups += 1
            consecutive = 0
        previous_tick = tick
        source_time = row.get("source_time_s")
        arrival_time = row.get("arrival_time_s")
        if (isinstance(source_time, bool) or not isinstance(source_time, (int, float)) or
                isinstance(arrival_time, bool) or not isinstance(arrival_time, (int, float)) or
                not math.isfinite(source_time) or not math.isfinite(arrival_time) or
                source_time > arrival_time or
                (previous_source_time is not None and source_time < previous_source_time)):
            raise ValueError("actual source timestamps must be finite, causal, and nondecreasing")
        previous_source_time = source_time
        error = _vector(record.get("proxy_error_deck_m"), 3)
        pre = _vector(record.get("pre_body", {}).get("p"), 3)
        post = _vector(record.get("post_body", {}).get("p"), 3)
        control = _vector(record.get("applied_control"), 4)
        actual_force = _vector(record.get("force_flu_n"), 3)
        actual_torque = _vector(record.get("torque_flu_nm"), 3)
        controls.append(control)
        position.append(math.sqrt(sum(value * value for value in error)))
        rotation.append(float(record["body_deck_angle_rad"]))
        motion.append(math.sqrt(sum((post[i] - pre[i]) ** 2 for i in range(3))))
        applied = [actual_force[2], *actual_torque]
        force.append(math.sqrt(sum((control[i] - applied[i]) ** 2 for i in range(4))))
    return {
        "status": "UNKNOWN", "wave": wave, "samples": len(packets),
        "conditional_empirical": {
            "position_error_max_m": max(position), "rotation_error_max_rad": max(rotation),
            "actual_motion_max_m_per_tick": max(motion),
            "command_to_actual_force_torque_residual_max": max(force)},
        "observed_command_domain": {"minimum": [min(row[i] for row in controls) for i in range(4)],
                                    "maximum": [max(row[i] for row in controls) for i in range(4)]},
        "five_consecutive_tick_groups": five_tick_groups,
        "numerical_screen": screen_summary, "model_identity": model_identity,
        "missing_bounds": ["continuous_time_motion", "swept_collision_geometry",
                           "unobserved_command_domain"],
        "native_admission": False,
        "scope": "conditional empirical observations only; not a guarantee or WAIT authorization",
    }


def freeze_calibration(result: dict) -> dict:
    """Freeze wave 64211 conditional estimates before independent validation."""
    if result.get("wave") != 64211 or result.get("native_admission") is not False:
        raise ValueError("only non-native wave 64211 may freeze calibration")
    payload = {"schema": "MPC_WAIT_APPROACH_HOLD_CALIBRATION_V1", "wave": 64211,
               "conditional_empirical_estimates": result["conditional_empirical"],
               "command_domain": result["observed_command_domain"],
               "model_bounds": "UNKNOWN", "guarantee": False, "native_admission": False}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return {**payload, "sha256": hashlib.sha256(encoded).hexdigest()}


def validate_heldout(result: dict, frozen: dict) -> dict:
    """Compare one held-out wave with immutable calibration estimates, not guarantees."""
    if result.get("wave") not in (64212, 64213) or frozen.get("wave") != 64211:
        raise ValueError("held-out validation requires frozen 64211 then wave 64212 or 64213")
    if frozen.get("model_bounds") != "UNKNOWN" or frozen.get("guarantee") is not False:
        raise ValueError("calibration artifact must not claim model bounds")
    estimates = frozen.get("conditional_empirical_estimates", {})
    observed = result["conditional_empirical"]
    return {**result, "calibration_sha256": frozen.get("sha256"),
            "within_calibration_estimates": {
                key: observed[key] <= value for key, value in estimates.items()},
            "model_bounds": "UNKNOWN", "native_admission": False,
            "scope": "independent empirical comparison in the observed domain; not a bound or guarantee"}


def main() -> int:
    """Print an offline evaluation or frozen wave-64211 calibration document."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arrived-packets", required=True, type=Path)
    parser.add_argument("--responses", required=True, type=Path)
    parser.add_argument("--screen", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--wave", required=True, type=int, choices=(64210, 64211, 64212, 64213))
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--frozen-calibration", type=Path)
    args = parser.parse_args()
    result = evaluate_run(args.arrived_packets, args.responses, args.screen, args.model, args.wave)
    if args.freeze and args.frozen_calibration:
        raise SystemExit("--freeze and --frozen-calibration are mutually exclusive")
    output = freeze_calibration(result) if args.freeze else result
    if args.frozen_calibration:
        output = validate_heldout(result, json.loads(args.frozen_calibration.read_text()))
    print(json.dumps(output, sort_keys=True,
                     allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
