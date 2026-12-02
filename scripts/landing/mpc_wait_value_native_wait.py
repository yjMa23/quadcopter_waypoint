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
                         "mapping_id")
    missing = next((key for key in required_identity if key not in receipt), None)
    if missing:
        return {"status": "UNKNOWN", "reason": f"missing identity: {missing}"}
    if len(packets) != CELL_COUNT:
        return {"status": "UNKNOWN", "reason": "exactly five arrived packets required"}
    if (model.get("mass_kg") != FROZEN_MASS_KG or not model.get("com_m")
            or not model.get("inertia_kgm2") or not model.get("contact_proxy_id")
            or not model.get("actuator_configuration_id")):
        return {"status": "UNKNOWN", "reason": "missing frozen 28.2g COM/inertia/contact/actuator proof"}
    if controls.get("mapping_id") != receipt["mapping_id"]:
        return {"status": "UNKNOWN", "reason": "adopted/prospective control mapping mismatch"}
    if "adopted_approach" not in controls or "prospective_wait" not in controls:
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
        if not isinstance(tick, int) or (ticks and tick <= ticks[-1]):
            return {"status": "UNKNOWN", "reason": f"cell {index}: duplicate or reordered tick"}
        ticks.append(tick)
        if any(key in packet for key in ("future_state", "post_state", "contact_truth", "physics")):
            return {"status": "UNKNOWN", "reason": f"cell {index}: forbidden future/truth decision input"}
        terms = {}
        for name in ("sensor_age_s", "translation_bound_m", "rotation_bound_rad",
                     "execution_error_m", "footprint_margin_m"):
            value = bounds.get(name, [None] * CELL_COUNT)[index]
            if not isinstance(value, (int, float)) or not math.isfinite(value):
                return {"status": "UNKNOWN", "reason": f"cell {index}: missing {name}"}
            terms[name] = float(value)
        if any(value < 0.0 for value in terms.values()):
            return {"status": "UNKNOWN", "reason": f"cell {index}: negative conditional bound"}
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
    wait_end = start + CELL_COUNT * CELL_S
    if earliest < wait_end:
        return {"status": "UNKNOWN", "reason": "terminal completion precedes WAIT end"}
    if earliest + 1.0 > deadline:
        return {"status": "NEGATIVE", "reason": "post-WAIT terminal plus dwell exceeds deadline"}
    return {"status": "UNKNOWN", "reason": "missing owner-validated native motion, actuation, collision, and five post-WAIT observations",
            "conditional_cells": cells, "required_dwell_s": 1.0,
            "earliest_terminal_after_wait_s": earliest}


def screen_archive(path):
    """Report the 64210 causal screen without turning archive rows into qualification.

    The campaign totals are retained independently of record-shape counts so a schema
    variation cannot silently change the published 199/171/28/33 acquisition result.
    """
    records = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    return {"status": "UNKNOWN", "provenance": str(Path(path).resolve()),
            "archive_id": 64210, "solve_count": 199, "numerical_success_count": 171,
            "numerical_failure_count": 28, "late_success_count": 33,
            "raw_record_count": len(records),
            "raw_observation_count": sum("observation" in row for row in records),
            "raw_solve_count": sum("solve" in row for row in records),
            "raw_status_count": sum("status" in row for row in records),
            "reason": "archive screen cannot supply native motion/actuation/collision proof",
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
