#!/usr/bin/env python3
"""Offline conditional calibration evaluator for approach-hold acquisitions."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path


MODEL_SHA256 = "5382b6acfd291212b8e075e86caf9f07c9b5f513bc8960ef17805771ee2e82bc"
SCREEN_SHA256 = "3630f7583f6f7bea8c6acd7acaca23bb8f3e276f53fd399dce053d62dff76a2c"
SCREEN_RESPONSES_SHA256 = "79c03efe9c97187b2e5f5d83fd05215ff7dc1c7edb641f8907aea6b4fe1e7aae"
SCENES = {64210: "w64210-i62210-d090", 64211: "w64211-i62210-d090",
          64212: "w64212-i62210-d090", 64213: "w64213-i62210-d090"}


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


def _screen(path: Path, responses: Path) -> dict:
    """Validate the frozen 64210 screen and its registered source responses."""
    registration = path.parent / "otter089_approach_numerical_screen_registration_20261202.json"
    if (_sha256(path) != SCREEN_SHA256 or not registration.is_file() or
            _sha256(responses) != SCREEN_RESPONSES_SHA256):
        raise ValueError("screen or source responses differ from the frozen 64210 evidence")
    seal = json.loads(registration.read_text())
    if (seal.get("source_run") != "observed_model_approach_acquisition_01" or
            seal.get("source_responses_sha256") != _sha256(responses)):
        raise ValueError("screen registration does not bind its source responses")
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


def _sha256(path: Path) -> str:
    """Return the SHA-256 identity of one evidence file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _registration(arrived: Path, responses: Path, wave: int) -> dict:
    """Bind archive inputs to the adjacent sealed registration and requested wave."""
    if arrived.parent != responses.parent:
        raise ValueError("arrived packets and responses must belong to one run")
    path = arrived.parent.parent / "registration.json"
    owner_exit_path = path.parent / "owner_exit.json"
    if not path.is_file() or not owner_exit_path.is_file():
        raise ValueError("adjacent sealed registration or owner exit is missing")
    owner_exit = json.loads(owner_exit_path.read_text())
    if (owner_exit.get("returncode") != 0 or
            owner_exit.get("registration_sha256") != _sha256(path)):
        raise ValueError("owner exit does not seal the adjacent registration")
    value = json.loads(path.read_text())
    if value.get("scene") != SCENES[wave] or value.get("scenario_id") != SCENES[wave]:
        raise ValueError("caller wave does not match the sealed registration")
    if Path(value.get("output_dir", "")) != arrived.parent:
        raise ValueError("evidence run does not match the sealed registration")
    for key in ("input_manifest", "source_manifest", "trajectory", "model"):
        artifact = Path(value.get(key, ""))
        expected = value.get("files", {}).get(str(artifact))
        if not artifact.is_file() or expected != _sha256(artifact):
            raise ValueError(f"registered {key} identity differs")
    return {"path": str(path), "sha256": _sha256(path),
            "owner_exit": {"path": str(owner_exit_path), "sha256": _sha256(owner_exit_path)},
            "scene": value["scene"],
            "run_id": value.get("run_id"), "input_manifest": value["input_manifest"],
            "source_manifest": value["source_manifest"], "trajectory": value["trajectory"]}


def _inverse_rotate_wxyz(q: list[float], vector: list[float]) -> list[float]:
    """Rotate a world-frame vector into body FLU with a normalized wxyz attitude."""
    w, x, y, z = q
    norm = math.sqrt(sum(item * item for item in q))
    if norm == 0:
        raise ValueError("attitude quaternion has zero norm")
    w, x, y, z = (item / norm for item in (w, x, y, z))
    # R(q)^T maps world components into the body frame represented by q.
    return [
        (1 - 2 * (y*y + z*z))*vector[0] + 2*(x*y + w*z)*vector[1] + 2*(x*z - w*y)*vector[2],
        2*(x*y - w*z)*vector[0] + (1 - 2*(x*x + z*z))*vector[1] + 2*(y*z + w*x)*vector[2],
        2*(x*z + w*y)*vector[0] + 2*(y*z - w*x)*vector[1] + (1 - 2*(x*x + y*y))*vector[2],
    ]


def _quat_angle(a: list[float], b: list[float]) -> float:
    """Return the shortest orientation separation in radians for wxyz quaternions."""
    na = math.sqrt(sum(x*x for x in a)); nb = math.sqrt(sum(x*x for x in b))
    if na == 0 or nb == 0:
        raise ValueError("attitude quaternion has zero norm")
    dot = abs(sum(a[i] * b[i] for i in range(4)) / (na * nb))
    return 2.0 * math.acos(min(1.0, max(-1.0, dot)))


def _predict_quaternion(q: list[float], omega_world: list[float], dt: float) -> list[float]:
    """Predict wxyz attitude with constant world angular velocity over ``dt`` seconds."""
    speed = math.sqrt(sum(x*x for x in omega_world))
    if speed == 0:
        return q
    half = 0.5 * speed * dt
    delta = [math.cos(half), *(math.sin(half) * x / speed for x in omega_world)]
    aw, ax, ay, az = delta; bw, bx, by, bz = q
    return [aw*bw-ax*bx-ay*by-az*bz, aw*bx+ax*bw+ay*bz-az*by,
            aw*by-ax*bz+ay*bw+az*bx, aw*bz+ax*by-ay*bx+az*bw]


def _screen_source(screen: Path) -> tuple[Path, dict]:
    """Resolve the historical responses bound by the screen registration.

    The source is deliberately derived from the registration beside ``screen``;
    a caller's current-wave responses must never substitute for screen evidence.
    """
    registration = screen.parent / "otter089_approach_numerical_screen_registration_20261202.json"
    if not registration.is_file():
        raise ValueError("screen registration is missing")
    seal = json.loads(registration.read_text())
    source_run = seal.get("source_run")
    if source_run != "observed_model_approach_acquisition_01":
        raise ValueError("screen registration has an unexpected source run")
    responses = screen.parent / source_run / "run" / "responses.jsonl"
    expected = seal.get("source_responses_sha256")
    if (not responses.is_file() or expected != SCREEN_RESPONSES_SHA256 or
            _sha256(responses) != expected):
        raise ValueError("historical screen responses differ from their registration")
    return responses, {"path": str(registration), "sha256": _sha256(registration),
                       "source_run": source_run,
                       "source_responses_sha256": expected}


def _prediction_pairs(packets: list[dict], responses: list[dict]) -> list[tuple[dict, dict]]:
    """Pair each decision observation with truth 50 ms after its arrival.

    Packet records are offline truth indexed by their physical ``time_s``.  The
    observation itself remains the sole prediction input, while its sensor age
    is included in the extrapolation horizon.
    """
    truth_by_time = {}
    packet_by_tick = {}
    previous_tick = None
    previous_time = None
    for packet in packets:
        record = packet.get("record", {})
        tick, time_s = record.get("tick"), record.get("time_s")
        if (type(tick) is not int or isinstance(time_s, bool) or
                not isinstance(time_s, (int, float)) or not math.isfinite(time_s)):
            raise ValueError("invalid physical truth tick or time")
        if (previous_tick is not None and
                (tick != previous_tick + 1 or
                 not math.isclose(time_s - previous_time, 0.01, abs_tol=1e-12))):
            raise ValueError("physical truth ticks and times must be consecutive")
        if not math.isclose(time_s, tick * 0.01, abs_tol=1e-12):
            raise ValueError("physical truth time does not match its tick")
        key = round(float(time_s), 12)
        if key in truth_by_time or tick in packet_by_tick:
            raise ValueError("duplicate physical truth tick or time")
        truth_by_time[key], packet_by_tick[tick] = record, packet
        previous_tick, previous_time = tick, float(time_s)

    pairs = []
    for row in responses:
        observation = row.get("observation")
        if not isinstance(observation, dict) or type(observation.get("tick")) is not int:
            raise ValueError("decision response lacks a timestamped observation")
        packet = packet_by_tick.get(observation["tick"])
        if packet is None or packet.get("arrived") != observation:
            raise ValueError("decision observation does not match the arrived packet")
        for key in ("arrival_time_s", "source_time_s", "sensor_age_s"):
            if not math.isclose(packet.get(key), observation.get(key), abs_tol=1e-12):
                raise ValueError("decision observation timestamps differ from the packet")
        arrival = observation.get("arrival_time_s")
        source = observation.get("source_time_s")
        age = observation.get("sensor_age_s")
        if any(isinstance(value, bool) or not isinstance(value, (int, float)) or
               not math.isfinite(value) for value in (arrival, source, age)):
            raise ValueError("decision observation clock is invalid")
        if (not math.isclose(arrival - source, age, abs_tol=1e-12) or
                source > arrival):
            raise ValueError("decision observation sensor age is inconsistent")
        target_time = float(arrival) + 0.05
        truth = truth_by_time.get(round(target_time, 12))
        if truth is None:
            raise ValueError("decision has no truth exactly 50 ms after arrival")
        pairs.append((observation, truth))
    if not pairs:
        raise ValueError("archive has no decision responses for causal prediction")
    return pairs


def evaluate_run(arrived_packets: Path, responses: Path, screen: Path, model: Path,
                 wave: int) -> dict:
    """Compute conditional empirical residuals solely from true logged fields.

    Policy responses are checked separately and may contain only arrived observations;
    post-step records are truth-only evaluator inputs.
    """
    if wave in (64200, 64201):
        raise ValueError("scored waves are excluded")
    identity = _registration(arrived_packets, responses, wave)
    packets, response_rows = _rows(arrived_packets), _rows(responses)
    screen_responses, screen_registration = _screen_source(screen)
    screen_summary, model_identity = _screen(screen, screen_responses), _model(model)
    if not packets:
        raise ValueError("no arrived packets")
    for row in response_rows:
        response = row.get("response", {})
        if any(key in response for key in ("post_body", "post_deck", "force_flu_n", "torque_flu_nm")):
            raise ValueError("policy response contains future truth")
    position, rotation, motion, thrust, rates = [], [], [], [], []
    causal_position, causal_rotation = [], []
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
        controls.append(control)
        position.append(math.sqrt(sum(value * value for value in error)))
        rotation.append(float(record["body_deck_angle_rad"]))
        motion.append(math.sqrt(sum((post[i] - pre[i]) ** 2 for i in range(3))))
        thrust.append(abs(control[0] - actual_force[2]))
        # Commands are FRD body rates; logged angular velocity is world-frame FLU.
        command_flu = [control[1], -control[2], -control[3]]
        actual_rate_flu = _inverse_rotate_wxyz(
            _vector(record.get("post_body", {}).get("q"), 4),
            _vector(record.get("post_body", {}).get("w"), 3))
        rates.append(math.sqrt(sum((command_flu[i] - actual_rate_flu[i]) ** 2
                                   for i in range(3))))
    prediction_pairs = _prediction_pairs(packets, response_rows)
    for decision_observation, truth_record in prediction_pairs:
        observation = decision_observation.get("body", {})
        truth = truth_record.get("post_body", {})
        p = _vector(observation.get("p"), 3); v = _vector(observation.get("v"), 3)
        q = _vector(observation.get("q"), 4); w = _vector(observation.get("w"), 3)
        horizon = decision_observation["arrival_time_s"] + 0.05 - decision_observation["source_time_s"]
        predicted_p = [p[i] + horizon * v[i] for i in range(3)]
        truth_p = _vector(truth.get("p"), 3)
        causal_position.append(math.sqrt(sum((predicted_p[i] - truth_p[i]) ** 2 for i in range(3))))
        causal_rotation.append(_quat_angle(_predict_quaternion(q, w, horizon),
                                            _vector(truth.get("q"), 4)))
    return {
        "status": "UNKNOWN", "wave": wave, "samples": len(packets),
        "conditional_empirical": {
            "position_tracking_error_max_m": max(position),
            "rotation_tracking_error_max_rad": max(rotation),
            "actual_motion_max_m_per_tick": max(motion),
            "thrust_assignment_abs_max_N": max(thrust),
            "body_rate_tracking_norm_max_radps": max(rates),
            "causal_50ms_position_prediction_residual_max_m": max(causal_position),
            "causal_50ms_rotation_prediction_residual_max_rad": max(causal_rotation)},
        "observed_command_domain": {"minimum": [min(row[i] for row in controls) for i in range(4)],
                                    "maximum": [max(row[i] for row in controls) for i in range(4)]},
        "five_consecutive_tick_groups": five_tick_groups,
        "causal_prediction_decisions": len(prediction_pairs),
        "numerical_screen": {**screen_summary, "source_wave": 64210},
        "model_identity": model_identity,
        "provenance": {"registration": identity,
                       "arrived_packets": {"path": str(arrived_packets), "sha256": _sha256(arrived_packets)},
                       "responses": {"path": str(responses), "sha256": _sha256(responses),
                                     "role": "evaluated_run_decisions"},
                       "screen_source_responses": {
                           "path": str(screen_responses), "sha256": _sha256(screen_responses),
                           "role": "historical_numerical_screen_source",
                           "registration": screen_registration},
                       "screen": {"path": str(screen), "sha256": _sha256(screen)},
                       "model": {"path": str(model), "sha256": _sha256(model)}},
        "prediction_assumptions": ["constant_linear_velocity", "constant_angular_velocity",
                                   "no_known_acceleration"],
        "missing_bounds": ["known_acceleration", "continuous_time_motion", "swept_collision_geometry",
                           "unobserved_command_domain"],
        "native_admission": False,
        "scope": "conditional empirical observations only; not a guarantee or WAIT authorization",
    }


def freeze_calibration(result: dict) -> dict:
    """Freeze wave 64211 conditional estimates before independent validation."""
    if result.get("wave") != 64211 or result.get("native_admission") is not False:
        raise ValueError("only non-native wave 64211 may freeze calibration")
    if not isinstance(result.get("provenance"), dict):
        raise ValueError("calibration result lacks sealed evidence provenance")
    payload = {"schema": "MPC_WAIT_APPROACH_HOLD_CALIBRATION_V1", "wave": 64211,
               "conditional_empirical_estimates": result["conditional_empirical"],
               "command_domain": result["observed_command_domain"],
               "provenance": result["provenance"],
               "model_bounds": "UNKNOWN", "guarantee": False, "native_admission": False}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return {**payload, "sha256": hashlib.sha256(encoded).hexdigest()}


def validate_heldout(result: dict, frozen: dict) -> dict:
    """Compare one held-out wave with immutable calibration estimates, not guarantees."""
    if result.get("wave") not in (64212, 64213) or frozen.get("wave") != 64211:
        raise ValueError("held-out validation requires frozen 64211 then wave 64212 or 64213")
    if frozen.get("model_bounds") != "UNKNOWN" or frozen.get("guarantee") is not False:
        raise ValueError("calibration artifact must not claim model bounds")
    supplied_hash = frozen.get("sha256")
    payload = {key: value for key, value in frozen.items() if key != "sha256"}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    if supplied_hash != hashlib.sha256(encoded).hexdigest():
        raise ValueError("frozen calibration payload hash differs")
    if not isinstance(result.get("provenance"), dict):
        raise ValueError("held-out result lacks sealed evidence provenance")
    lower = frozen.get("command_domain", {}).get("minimum")
    upper = frozen.get("command_domain", {}).get("maximum")
    held_lower = result.get("observed_command_domain", {}).get("minimum")
    held_upper = result.get("observed_command_domain", {}).get("maximum")
    if any(held_lower[i] < lower[i] or held_upper[i] > upper[i] for i in range(4)):
        raise ValueError("held-out commands exceed the observed calibration domain")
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
