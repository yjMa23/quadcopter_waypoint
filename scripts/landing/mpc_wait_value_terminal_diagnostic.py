#!/usr/bin/env python3
"""Software-testable scheduler for the non-scoring native terminal diagnostic."""
from __future__ import annotations

import math


MODE = "TERMINAL_CONTROLLER_DIAGNOSTIC_V1"
SCENE = "w64210-i62210-d090"
BUDGET = {"native_solves": 1002, "command_steps": 1000, "solver_calls": 200,
          "batch_native_solves": 1002, "batch_command_steps": 1000,
          "batch_solver_calls": 200, "batch_starts": 1}


def validated_control(response, limits):
    """Return a validated native u0, or ``None`` for any non-candidate response.

    ``limits`` contains the maximum thrust in newtons and three absolute body-rate
    limits.  COMMIT/WAIT fields are deliberately ignored except that they must be
    null: this diagnostic never exercises either production decision.
    """
    if (not isinstance(response, dict) or response.get("raw_status") != 0
            or response.get("solver_called") is not True
            or response.get("status") != "VALIDATED_CANDIDATE"
            or response.get("commit_legal") is not None
            or response.get("wait_legal") is not None):
        return None
    value = response.get("control")
    if (not isinstance(value, (list, tuple)) or len(value) != 4
            or any(isinstance(x, bool) or not isinstance(x, (int, float))
                   or not math.isfinite(x) for x in value)):
        return None
    bounds = (float(limits["max_thrust_n"]), *map(float, limits["max_body_rate_radps"]))
    control = [float(x) for x in value]
    if control[0] < 0 or control[0] > bounds[0] + 1e-9:
        return None
    if any(abs(control[i]) > bounds[i] + 1e-9 for i in range(1, 4)):
        return None
    return control


def run_terminal_diagnostic(plant, session, approach, prior_control, limits, callbacks,
                            *, check_deadline=lambda: None):
    """Run the causal 10 s diagnostic grid and return its non-scoring outcome.

    The native protocol is queried only at ticks 201+5k.  Tick 1 through 200 use
    the unchanged approach controller.  Every external command/solve is reserved
    immediately before execution, and the actual previously applied command is
    supplied to both controllers.  Invalid native output after handoff stops; it
    is never replaced by a stale command or a future trajectory element.
    """
    prior = [float(x) for x in prior_control]
    ownership = "APPROACH"
    handoff_tick = None
    capture_owned = False

    def advance(control, phase):
        """Reserve and apply one physical tick, then persist its actual evidence."""
        nonlocal capture_owned
        check_deadline()
        callbacks["reserve_command"](plant.tick)
        record = plant.advance({"control": list(control), "control_phase": phase,
                                "applied_scale": 1.0, "applied_terminal": False})
        callbacks["on_tick"](dict(record, ownership=ownership,
                                   handoff_tick=handoff_tick), plant.observe())
        if record.get("fatal"):
            return "INDEPENDENT_FATAL"
        if record.get("evaluator_failure"):
            return "INDEPENDENT_EVALUATOR_FAILURE"
        if record.get("control_abort"):
            return "CONTROL_ABORT"
        if record.get("evaluator_success"):
            return "PROXY_EVALUATOR_SUCCESS"
        if record.get("capture_owned"):
            if ownership != "DIAGNOSTIC_NATIVE":
                return "UNEXPECTED_PRE_HANDOFF_SUPPORT"
            capture_owned = True
        return None

    if plant.tick != 0:
        raise ValueError("diagnostic requires a reset plant")
    stop = advance(prior, "DIAGNOSTIC_HOVER_PRIME")
    while stop is None and plant.tick < 1000:
        check_deadline()
        if capture_owned:
            # The bridge ignores this transport placeholder and applies its frozen
            # force/torque at the supervisor scale.  Do not reserve or call either
            # controller after concrete capture authority has been observed.
            stop = advance(prior, "CAPTURE_TRANSPORT_PLACEHOLDER")
            continue
        observation = plant.observe()
        callbacks["reserve_solver"](plant.tick)
        response = session.observe(observation, prior)
        candidate = validated_control(response, limits)
        callbacks["on_solve"](observation, prior, response, candidate, ownership)
        if plant.tick < 201 or (ownership == "APPROACH" and candidate is None):
            approach_response = approach.observe(observation, prior)
            control = approach_response.get("control")
            phase = "OBSERVED_MODEL_APPROACH"
        else:
            control = candidate
            phase = "DIAGNOSTIC_NATIVE_U0"
            if control is None:
                stop = "INVALID_NATIVE_RESULT"
                break
            if ownership == "APPROACH":
                ownership, handoff_tick = "DIAGNOSTIC_NATIVE", plant.tick
        if control is None:
            stop = "INVALID_APPROACH_RESULT"
            break
        control = [float(x) for x in control]
        # Normal periods contain five ticks; only the episode boundary may shorten one.
        for _ in range(min(5, 1000 - plant.tick)):
            stop = advance(control, phase)
            prior = list(control)
            if stop is not None or capture_owned:
                break
    return {"status": stop or "DEADLINE", "physics_ticks": plant.tick,
            "ownership": ownership, "handoff_tick": handoff_tick,
            "prior_control": prior, "qualification": False, "scoring": False,
            "commit_legal": None, "wait_legal": None,
            "qualified_physical_first_foot": None, "common_scientific_success": False}
