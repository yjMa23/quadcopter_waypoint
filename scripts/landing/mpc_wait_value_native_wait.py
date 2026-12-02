#!/usr/bin/env python3
"""Causal typed WAIT-evidence producer and archived-input screen for M1 089."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

CELL_S = 0.01
CELL_COUNT = 5
FROZEN_MASS_KG = 0.0282


def _finite_vector(value, size):
    """Return a finite float vector of the requested size, or ``None``."""
    if not isinstance(value, (list, tuple)) or len(value) != size:
        return None
    if any(isinstance(item, bool) or not isinstance(item, (int, float)) for item in value):
        return None
    result = [float(item) for item in value]
    return result if all(math.isfinite(item) for item in result) else None


def produce_wait_evidence(receipt, packets, model, controls, bounds):
    """Screen five prospective cells without granting caller-asserted native proof.

    ``packets`` are inputs to the decision, so their arrival times must not exceed
    ``prepared_time_s``. Bounds are metres/radians/seconds in the controller frame;
    the rotational sweep is conservatively converted to metres with the frozen
    contact radius. Actual post-action observations belong to the owner and cannot
    be replaced by these prospective inputs or by caller-provided proof labels.
    """
    required_identity = ("epoch", "clock_sequence", "request_sequence", "owner_generation",
                         "binder_generation", "prediction_generation", "source_sequence",
                         "point_index", "prepared_time_s", "controller_id", "source_id",
                         "mapping_id", "model_configuration_id", "candidate_id", "command_id")
    missing = next((key for key in required_identity if key not in receipt), None)
    if missing:
        return {"status": "UNKNOWN", "reason": f"missing identity: {missing}"}
    if len(packets) != CELL_COUNT:
        return {"status": "UNKNOWN", "reason": "exactly five arrived packets required"}
    com = _finite_vector(model.get("com_m"), 3)
    inertia = _finite_vector(model.get("inertia_kgm2"), 3)
    if (model.get("mass_kg") != FROZEN_MASS_KG or com is None
            or inertia is None or any(value <= 0.0 for value in inertia)
            or not model.get("contact_proxy_id")
            or not model.get("actuator_configuration_id")):
        return {"status": "UNKNOWN", "reason": "missing frozen 28.2g COM/inertia/contact/actuator proof"}
    for key in ("controller_id", "source_id", "mapping_id"):
        if controls.get(key) != receipt[key] or any(packet.get(key) != receipt[key] for packet in packets):
            return {"status": "UNKNOWN", "reason": f"{key} identity mismatch"}
    if model.get("configuration_id") != receipt["model_configuration_id"]:
        return {"status": "UNKNOWN", "reason": "frozen model configuration identity mismatch"}
    if (controls.get("candidate_id") != receipt["candidate_id"] or
            controls.get("command_id") != receipt["command_id"]):
        return {"status": "UNKNOWN", "reason": "candidate or command identity mismatch"}
    adopted = _finite_vector(controls.get("adopted_approach"), 4)
    wait = _finite_vector(controls.get("prospective_wait"), 4)
    if adopted is None or wait is None:
        return {"status": "UNKNOWN", "reason": "missing adopted approach or prospective WAIT command"}
    cells = []
    start = float(receipt["prepared_time_s"])
    if not math.isfinite(start):
        return {"status": "UNKNOWN", "reason": "nonfinite decision time"}
    ticks = []
    for index, packet in enumerate(packets):
        expected_end = start + CELL_S * (index + 1)
        arrival = packet.get("arrival_time_s")
        tick = packet.get("tick")
        if (not isinstance(arrival, (int, float)) or not math.isfinite(arrival)
                or arrival > start):
            return {"status": "UNKNOWN", "reason": f"cell {index}: future or invalid arrival"}
        if (not isinstance(tick, int) or isinstance(tick, bool)
                or (ticks and tick != ticks[-1] + 1)):
            return {"status": "UNKNOWN", "reason": f"cell {index}: non-consecutive tick"}
        ticks.append(tick)
        if any(key in packet for key in ("future_state", "post_state", "contact_truth", "physics")):
            return {"status": "UNKNOWN", "reason": f"cell {index}: forbidden future/truth decision input"}
        # State is controller-frame metres, m/s, radians and rad/s.  A frozen
        # constant-velocity envelope plus the prospective command delta bounds each
        # 10 ms cell; caller-supplied radii and qualification labels are ignored.
        position = _finite_vector(packet.get("position_m"), 3)
        velocity = _finite_vector(packet.get("velocity_mps"), 3)
        attitude = _finite_vector(packet.get("attitude_rad"), 3)
        angular_rate = _finite_vector(packet.get("angular_rate_radps"), 3)
        if None in (position, velocity, attitude, angular_rate):
            return {"status": "UNKNOWN", "reason": f"cell {index}: missing observed state"}
        sensor_age = start - float(arrival)
        dt = CELL_S * (index + 1) + sensor_age
        command_delta = max(abs(wait[j] - adopted[j]) for j in range(4))
        acceleration = model.get("command_acceleration_mps2")
        angular_acceleration = model.get("command_angular_acceleration_radps2")
        margin = model.get("support_margin_m")
        calibration = model.get("actuation_error_m")
        values = (acceleration, angular_acceleration, margin, calibration)
        if not all(isinstance(value, (int, float)) and math.isfinite(value) and value >= 0 for value in values):
            return {"status": "UNKNOWN", "reason": f"cell {index}: missing frozen conditional model term"}
        translation = math.sqrt(sum(value * value for value in velocity)) * dt + .5 * acceleration * command_delta * dt * dt
        rotation = math.sqrt(sum(value * value for value in angular_rate)) * dt + .5 * angular_acceleration * command_delta * dt * dt
        terms = {"sensor_age_s": sensor_age, "translation_bound_m": translation,
                 "rotation_bound_rad": rotation, "execution_error_m": calibration,
                 "footprint_margin_m": margin}
        radius = model.get("contact_radius_m")
        if not isinstance(radius, (int, float)) or not math.isfinite(radius) or radius < 0.0:
            return {"status": "UNKNOWN", "reason": "missing frozen contact radius for rotation sweep"}
        swept_error = terms["translation_bound_m"] + terms["execution_error_m"] + radius * terms["rotation_bound_rad"]
        if terms["footprint_margin_m"] < swept_error:
            return {"status": "NEGATIVE", "reason": f"cell {index}: support footprint exceeded"}
        cells.append({"input_tick": tick, "begin_s": expected_end - CELL_S,
                      "end_s": expected_end, **terms, "conditional_swept_error_m": swept_error})
    earliest = bounds.get("earliest_terminal_after_wait_s")
    deadline = receipt.get("deadline_s")
    if not all(isinstance(x, (int, float)) and math.isfinite(x) for x in (earliest, deadline)):
        return {"status": "UNKNOWN", "reason": "missing earliest post-WAIT terminal/support duration"}
    if deadline != 10.0:
        return {"status": "UNKNOWN", "reason": "deadline differs from frozen 10 s horizon"}
    wait_end = start + CELL_COUNT * CELL_S
    if earliest < wait_end:
        return {"status": "UNKNOWN", "reason": "terminal completion precedes WAIT end"}
    if earliest + 1.0 > deadline:
        return {"status": "NEGATIVE", "reason": "post-WAIT terminal plus dwell exceeds deadline"}
    return {"status": "UNKNOWN", "reason": "missing owner-validated native motion, actuation, collision, and five post-WAIT observations",
            "conditional_cells": cells, "required_dwell_s": 1.0,
            "earliest_terminal_after_wait_s": earliest}


def verify_post_wait_observations(receipt, observations):
    """Validate five real post-action samples without granting native calibration.

    Every sample must carry owner-issued provenance plus the exact receipt, applied
    command, source clock and consecutive 10 ms tick sequence. Public strings are
    transport diagnostics only; native admission remains unavailable here.
    """
    if len(observations) != CELL_COUNT:
        return {"status": "UNKNOWN", "reason": "exactly five post-WAIT observations required"}
    wait_end = float(receipt.get("prepared_time_s", math.nan)) + CELL_COUNT * CELL_S
    previous = None
    for index, observation in enumerate(observations):
        expected_time = wait_end - CELL_S * (CELL_COUNT - index - 1)
        identity = (observation.get("epoch"), observation.get("receipt_sequence"),
                    observation.get("controller_id"), observation.get("source_id"),
                    observation.get("mapping_id"))
        expected = (receipt.get("epoch"), receipt.get("request_sequence"), receipt.get("controller_id"),
                    receipt.get("source_id"), receipt.get("mapping_id"))
        tick = observation.get("tick")
        source_time = observation.get("source_time_s")
        measurement = _finite_vector(observation.get("measurement"), 6)
        applied = _finite_vector(observation.get("applied_control"), 4)
        if identity != expected:
            return {"status": "UNKNOWN", "reason": f"observation {index}: receipt mismatch"}
        if (not isinstance(tick, int) or (previous is not None and tick != previous + 1) or
                not isinstance(source_time, (int, float)) or not math.isfinite(source_time) or
                abs(source_time - expected_time) > 1e-9 or measurement is None or applied is None):
            return {"status": "UNKNOWN", "reason": f"observation {index}: invalid tick, clock, measurement, or control"}
        previous = tick
    if observations[-1]["source_time_s"] < wait_end:
        return {"status": "UNKNOWN", "reason": "post-WAIT completion precedes WAIT end"}
    return {"status": "UNKNOWN", "structural_observations_consistent": True,
            "reason": "post-WAIT observations are structurally consistent but not owner-authenticated"}


def screen_archive(path):
    """Report the 64210 causal screen without turning archive rows into qualification.

    The campaign totals are retained independently of record-shape counts so a schema
    variation cannot silently change the published 199/171/28/33 acquisition result.
    """
    document = json.loads(Path(path).read_text())
    records = document.get("records") if isinstance(document, dict) else None
    if not isinstance(records, list) or any(not isinstance(row, list) or len(row) != 8 for row in records):
        raise ValueError("archive must contain the exact eight-field numerical records list")
    solves = records
    successes = [row for row in solves if row[1] == "VALIDATED_CANDIDATE"]
    failures = [row for row in solves if row[1] in ("NOT_CONVERGED", "SOLVER_FAILURE")]
    # Ticks are 10 ms source ticks; >=800 is the observed late (>=8 s) region.
    late = [row for row in successes if row[0] >= 800]
    counts = (len(solves), len(successes), len(failures), len(late))
    expected = (199, 171, 28, 33)
    return {"status": "UNKNOWN", "provenance": str(Path(path).resolve()),
            "archive_id": 64210, "solve_count": counts[0], "numerical_success_count": counts[1],
            "numerical_failure_count": counts[2], "late_success_count": counts[3],
            "campaign_counts_verified": counts == expected,
            "raw_record_count": len(records),
            "legality_null_count": sum(row[6] is None for row in records),
            "reason": ("archive counts verified; archive cannot supply native motion/actuation/collision proof"
                       if counts == expected else f"archive counts {counts} do not match expected {expected}"),
            "missing_calibration": {
                "motion": "owner-certified continuous translation and rotation error envelopes",
                "actuation": "owner-certified applied-command tracking error and latency envelope",
                "collision": "owner-certified swept contact geometry and support-clearance envelope"},
            "minimum_owner_acquisition": "five consecutive post-WAIT 10 ms observations bound to the original receipt, applied control, source clock, and the three certified envelopes",
            "native_qualification": False, "video_requirement_preserved": True}


def main():
    """Print a raw-count-only archived acquisition screen."""
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    print(json.dumps(screen_archive(parser.parse_args().archive), sort_keys=True))


if __name__ == "__main__":
    main()
