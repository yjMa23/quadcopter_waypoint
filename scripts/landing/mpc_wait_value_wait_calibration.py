#!/usr/bin/env python3
"""Offline conditional calibration evaluator for approach-hold acquisitions."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path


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


def evaluate_run(arrived_packets: Path, responses: Path, wave: int) -> dict:
    """Compute conditional empirical residuals solely from true logged fields.

    Policy responses are checked separately and may contain only arrived observations;
    post-step records are truth-only evaluator inputs.
    """
    if wave in (64200, 64201):
        raise ValueError("scored waves are excluded")
    packets, response_rows = _rows(arrived_packets), _rows(responses)
    if not packets:
        raise ValueError("no arrived packets")
    for row in response_rows:
        response = row.get("response", {})
        if any(key in response for key in ("post_body", "post_deck", "force_flu_n", "torque_flu_nm")):
            raise ValueError("policy response contains future truth")
    position, rotation, motion, force = [], [], [], []
    controls = []
    previous_tick = None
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
               "bounds": result["conditional_empirical"],
               "command_domain": result["observed_command_domain"],
               "guarantee": False, "native_admission": False}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return {**payload, "sha256": hashlib.sha256(encoded).hexdigest()}


def main() -> int:
    """Print an offline evaluation or frozen wave-64211 calibration document."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arrived-packets", required=True, type=Path)
    parser.add_argument("--responses", required=True, type=Path)
    parser.add_argument("--wave", required=True, type=int, choices=(64210, 64211, 64212, 64213))
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    result = evaluate_run(args.arrived_packets, args.responses, args.wave)
    print(json.dumps(freeze_calibration(result) if args.freeze else result, sort_keys=True,
                     allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
