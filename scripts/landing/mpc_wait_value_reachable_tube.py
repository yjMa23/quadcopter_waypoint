#!/usr/bin/env python3
"""Offline causal free-flight tube diagnostic; never grants native WAIT."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path


GRAVITY_MPS2 = 9.81
MASS_KG = 0.028200002387166023
INERTIA_KGM2 = (1.6571999367442913e-5, 1.665600029809866e-5,
                2.9262002499308437e-5)
MOMENT_BOUND_NM = (0.01, 0.01, 0.01)
COMMAND_RATE_LIMIT_RADPS = (6.0, 6.0, 4.0)
WAIT_S = 0.05
CELL_S = 0.01
DECK_HALF_EXTENTS_M = (0.25, 0.25)
PROXY_OFFSET_BODY_M = (0.0, 0.0, -0.035)
ARCHIVES = {
    64210: ("observed_model_approach_acquisition_01",
            "79c03efe9c97187b2e5f5d83fd05215ff7dc1c7edb641f8907aea6b4fe1e7aae"),
    64211: ("observed_approach_hold_64211_01",
            "f99c37f69f26e64a4dcf5bcea6c7dc31fb86401a275e32fb8f3d9882af99339a"),
    64212: ("observed_approach_hold_64212_01",
            "78e76b934a84fa9be38807748a122f0712bf1deb99c9420812ad5beb8572b319"),
    64213: ("observed_approach_hold_64213_01",
            "3779381589dfd2e70a340d71d65a5509f2e0daa8b7142efd8f82b54cfccd1fe9"),
}
DEFAULT_CAMPAIGN = Path("/home/wlsea1/.devspace/worktrees/quadcopter_waypoint-3cc8ef01/"
                        ".dual_ai_runtime/rl_campaign/rl_mpc_wait_value_20261201")
BLOCKERS = [
    "qualified physical body collider and contact-pair geometry",
    "initial-state uncertainty bound", "unmodeled external-force/residual bound",
    "qualified continuous simulator interpolation", "genuine dynamic terminal handover",
]
DECK_TOP_SPEED_MPS = 3.7460122954976525
DECK_TOP_ACCELERATION_MPS2 = 29.072984458154252
DECK_ANGULAR_SPEED_RADPS = 5.2935849268272435
DERIVATIVE_COMPONENT_BOUNDS = (
    (0.005031374087741437, 0.31403318472503455, 0.4350957392389095,
     0.8719786292654446, 0.12559594496156137, 0.01896622537090786),
    (0.03425032547160347, 1.2078404596342258, 1.7879148881811069,
     4.2855123842557195, 0.9085630794114152, 0.09950946316010921),
    (0.24927762566894626, 5.418020565569452, 8.597199351415005,
     23.164074824628667, 6.817318269576907, 0.612384014984411),
)


def _finite_vector(value, size: int, name: str) -> tuple[float, ...]:
    """Return a finite numeric vector of ``size`` or reject booleans and malformed data."""
    if (not isinstance(value, (list, tuple)) or len(value) != size or
            any(isinstance(x, bool) or not isinstance(x, (int, float)) or
                not math.isfinite(x) for x in value)):
        raise ValueError(f"{name} must be a finite {size}-vector")
    return tuple(float(x) for x in value)


def world_omega_to_body(q, omega_world) -> tuple[float, float, float]:
    """Transform world angular velocity into body inertia axes.

    Args:
        q: Finite nonzero wxyz quaternion rotating body coordinates to world.
        omega_world: Finite world-frame angular velocity in rad/s.
    Returns:
        Angular velocity expressed in body coordinates.
    """
    unit_q = _unit_quaternion(q, "q")
    return _rotate(_conjugate(unit_q), _finite_vector(omega_world, 3, "omega_world"))


def spectral_derivative_bounds(omega, abs_aH) -> list[list[float]]:
    """Return phase-independent component bounds for derivative orders 0, 1, and 2.

    Args:
        omega: Nonempty finite nonnegative angular frequencies.
        abs_aH: Strict N-by-6 finite nonnegative spectral amplitudes.
    Returns:
        Three rows containing ``sum(abs_aH[i][j] * omega[i]**k)``.
    """
    if not isinstance(omega, (list, tuple)) or not omega:
        raise ValueError("omega must be a nonempty vector")
    frequencies = _finite_vector(omega, len(omega), "omega")
    if any(x < 0 for x in frequencies):
        raise ValueError("omega must be nonnegative")
    if not isinstance(abs_aH, (list, tuple)) or len(abs_aH) != len(frequencies):
        raise ValueError("abs_aH must have one row per frequency")
    rows = [_finite_vector(row, 6, "abs_aH row") for row in abs_aH]
    if any(value < 0 for row in rows for value in row):
        raise ValueError("abs_aH must be nonnegative")
    return [[sum(rows[i][j] * frequencies[i] ** order
                 for i in range(len(frequencies))) for j in range(6)]
            for order in range(3)]


def body_freeflight_envelope(t_s, omega_radps) -> dict:
    """Bound body translation and attitude from a source observation.

    Args:
        t_s: Nonnegative elapsed seconds from observation source time.
        omega_radps: Initial body angular velocity in rad/s, in inertia axes.
    Returns:
        Position radius about ``p0 + v0*t`` and SO(3) attitude radius.
    Limits:
        Translation assumes no unmodeled external force. The angular result uses
        the frozen diagonal inertia and componentwise moment authority; command
        rate limits are deliberately not treated as physical rate limits.
    """
    if (isinstance(t_s, bool) or not isinstance(t_s, (int, float)) or
            not math.isfinite(t_s) or t_s < 0):
        raise ValueError("t_s must be finite and nonnegative")
    omega = _finite_vector(omega_radps, 3, "omega_radps")
    t_s = float(t_s)
    energy = 0.5 * sum(INERTIA_KGM2[i] * omega[i] ** 2 for i in range(3))
    initial_rate_bound = math.sqrt(2.0 * energy / min(INERTIA_KGM2))
    torque_norm = math.sqrt(sum(x * x for x in MOMENT_BOUND_NM))
    attitude = initial_rate_bound * t_s + 0.5 * torque_norm / min(INERTIA_KGM2) * t_s ** 2
    return {"position_radius_m": 0.5 * (2.9 * GRAVITY_MPS2) * t_s ** 2,
            "attitude_radius_rad": min(math.pi, attitude)}


def continuous_wait_cells(source_age_s, omega_radps) -> list[dict]:
    """Build five closed 10 ms cells using source age and each interval's far endpoint."""
    if (isinstance(source_age_s, bool) or not isinstance(source_age_s, (int, float)) or
            not math.isfinite(source_age_s) or source_age_s < 0):
        raise ValueError("source_age_s must be finite and nonnegative")
    cells = []
    for index in range(5):
        start = float(source_age_s) + index * CELL_S
        end = start + CELL_S
        envelope = body_freeflight_envelope(end, omega_radps)
        cells.append({"index": index, "source_horizon_start_s": start,
                      "source_horizon_end_s": end, **envelope,
                      "proxy_sweep_radius_m": envelope["position_radius_m"] +
                      2.0 * abs(PROXY_OFFSET_BODY_M[2]) *
                      math.sin(0.5 * envelope["attitude_radius_rad"])})
    return cells


def proxy_deck_position(body_p, body_q, deck_p, deck_q) -> tuple[float, float, float]:
    """Return the 0.035 m body proxy position in the observed rotating deck frame."""
    bp = _finite_vector(body_p, 3, "body_p")
    bq = _unit_quaternion(body_q, "body_q")
    dp = _finite_vector(deck_p, 3, "deck_p")
    dq = _unit_quaternion(deck_q, "deck_q")
    proxy_world = tuple(bp[i] + _rotate(bq, PROXY_OFFSET_BODY_M)[i] for i in range(3))
    return _rotate(_conjugate(dq), tuple(proxy_world[i] - dp[i] for i in range(3)))


def proxy_edge_margin(proxy_deck, radius_m: float) -> float:
    """Return conservative lateral deck-edge margin; zero is an included boundary."""
    p = _finite_vector(proxy_deck, 3, "proxy_deck")
    if (isinstance(radius_m, bool) or not isinstance(radius_m, (int, float)) or
            not math.isfinite(radius_m) or radius_m < 0):
        raise ValueError("radius_m must be finite and nonnegative")
    return min(DECK_HALF_EXTENTS_M[0] - abs(p[0]),
               DECK_HALF_EXTENTS_M[1] - abs(p[1])) - float(radius_m)


def continuous_proxy_edge_margin(start_proxy_deck, end_proxy_deck,
                                 radius_m: float) -> float:
    """Return the margin enclosing an entire affine nominal proxy segment.

    Args:
        start_proxy_deck: Proxy center at the closed cell's start, in deck metres.
        end_proxy_deck: Proxy center at the closed cell's end, in deck metres.
        radius_m: Far-end body uncertainty and attitude-sweep radius in metres.
    Returns:
        Minimum lateral edge margin over the continuous closed cell.
    Limits:
        The result applies while the conditional model holds deck pose fixed. Each
        coordinate is affine, so its maximum absolute value occurs at an endpoint.
    """
    start = _finite_vector(start_proxy_deck, 3, "start_proxy_deck")
    end = _finite_vector(end_proxy_deck, 3, "end_proxy_deck")
    if (isinstance(radius_m, bool) or not isinstance(radius_m, (int, float)) or
            not math.isfinite(radius_m) or radius_m < 0):
        raise ValueError("radius_m must be finite and nonnegative")
    return min(DECK_HALF_EXTENTS_M[0] - max(abs(start[0]), abs(end[0])),
               DECK_HALF_EXTENTS_M[1] - max(abs(start[1]), abs(end[1]))) - float(radius_m)


def _unit_quaternion(value, name: str) -> tuple[float, float, float, float]:
    """Normalize one finite wxyz quaternion, rejecting a zero norm."""
    q = _finite_vector(value, 4, name)
    norm = math.sqrt(sum(x * x for x in q))
    if norm == 0:
        raise ValueError(f"{name} has zero norm")
    return tuple(x / norm for x in q)


def _conjugate(q):
    """Return the conjugate of a normalized wxyz quaternion."""
    return (q[0], -q[1], -q[2], -q[3])


def _rotate(q, v):
    """Rotate a three-vector by a normalized wxyz quaternion."""
    w, x, y, z = q
    return ((1-2*(y*y+z*z))*v[0]+2*(x*y-z*w)*v[1]+2*(x*z+y*w)*v[2],
            2*(x*y+z*w)*v[0]+(1-2*(x*x+z*z))*v[1]+2*(y*z-x*w)*v[2],
            2*(x*z-y*w)*v[0]+2*(y*z+x*w)*v[1]+(1-2*(x*x+y*y))*v[2])


def _percentiles(values: list[float]) -> dict:
    """Return deterministic nearest-rank summary values for a nonempty sample."""
    ordered = sorted(values)
    pick = lambda fraction: ordered[round(fraction * (len(ordered) - 1))]
    return {"min": ordered[0], "p05": pick(.05), "median": pick(.5),
            "p95": pick(.95), "max": ordered[-1]}


def _screen_wave(path: Path, wave: int, expected_hash: str) -> dict:
    """Validate one sealed response archive and compute model-only conditional margins."""
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_hash:
        raise ValueError(f"wave {wave} response identity differs")
    rows = [json.loads(line) for line in data.decode().splitlines() if line.strip()]
    margins, normal_gaps, body_only_margins = [], [], []
    cell_margins, controls, all_cells_pass = [[] for _ in range(5)], 0, 0
    previous_tick = None
    ages = []
    for row in rows:
        observation, response = row.get("observation"), row.get("response")
        if not isinstance(observation, dict) or not isinstance(response, dict):
            raise ValueError("archive row lacks observation/response objects")
        if any(key in response for key in ("post_body", "post_deck", "future_trajectory", "phase", "seed")):
            raise ValueError("response exposes forbidden future decision input")
        tick = observation.get("tick")
        if type(tick) is not int or (previous_tick is not None and tick != previous_tick + 5):
            raise ValueError("response ticks must be consecutive 50 ms decisions")
        previous_tick = tick
        arrival, source, age = (observation.get(k) for k in
                                ("arrival_time_s", "source_time_s", "sensor_age_s"))
        if any(isinstance(x, bool) or not isinstance(x, (int, float)) or
               not math.isfinite(x) for x in (arrival, source, age)):
            raise ValueError("observation clock is invalid")
        if source > arrival or not math.isclose(arrival-source, age, abs_tol=1e-12):
            raise ValueError("observation source/arrival/age clock is inconsistent")
        if not math.isclose(arrival, tick * CELL_S, abs_tol=1e-9):
            raise ValueError("observation tick and arrival time differ")
        body, deck = observation.get("body", {}), observation.get("deck", {})
        body_p = _finite_vector(body.get("p"), 3, "body.p")
        body_v = _finite_vector(body.get("v"), 3, "body.v")
        omega_body = world_omega_to_body(body.get("q"), body.get("w"))
        cells = continuous_wait_cells(float(age), omega_body)
        decision_pass = True
        for index, cell in enumerate(cells):
            proxies = []
            for horizon_key in ("source_horizon_start_s", "source_horizon_end_s"):
                horizon = cell[horizon_key]
                nominal_body_p = [body_p[i] + body_v[i] * horizon for i in range(3)]
                proxies.append(proxy_deck_position(nominal_body_p, body.get("q"),
                                                   deck.get("p"), deck.get("q")))
            far_time = cell["source_horizon_end_s"]
            translation = DECK_TOP_SPEED_MPS * far_time
            angle = min(math.pi, DECK_ANGULAR_SPEED_RADPS * far_time)
            # The endpoint relative norms plus translation/body uncertainty enclose
            # every nominal affine point. Rotating that ball moves any point by at
            # most 2*sin(angle/2)*Rrel (the chord bound on SO(3)).
            relative_radius = max(math.sqrt(sum(x*x for x in p)) for p in proxies)
            relative_radius += translation + cell["proxy_sweep_radius_m"]
            rotation = 2.0 * math.sin(0.5 * angle) * relative_radius
            uncertainty = cell["proxy_sweep_radius_m"] + translation + rotation
            margin = continuous_proxy_edge_margin(proxies[0], proxies[1], uncertainty)
            body_only_margins.append(continuous_proxy_edge_margin(
                proxies[0], proxies[1], cell["proxy_sweep_radius_m"]))
            normal_gap = max(abs(proxies[0][2]), abs(proxies[1][2])) + uncertainty
            cell_margins[index].append(margin)
            margins.append(margin)
            normal_gaps.append(normal_gap)
            decision_pass = decision_pass and margin >= 0
        control = response.get("control")
        if isinstance(control, list) and len(control) == 4 and all(
                isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
                for x in control):
            thrust_limit = 1.9 * MASS_KG * GRAVITY_MPS2
            controls += int(0 <= control[0] <= thrust_limit and
                            all(abs(control[i+1]) <= COMMAND_RATE_LIMIT_RADPS[i]
                                for i in range(3)))
        ages.append(float(age))
        all_cells_pass += int(decision_pass)
    if len(rows) != 199:
        raise ValueError(f"wave {wave} must contain 199 responses")
    return {"wave": wave, "role": "diagnostic_only" if wave in (64212, 64213) else "archive_screen",
            "responses": len(rows), "candidates": len(rows) * 5,
            "source_age_s": _percentiles(ages),
            "control_domain": {"covered": controls, "total": len(rows),
                               "rate_limits_are_command_limits": True},
            "conditional_model_only": {
                "continuous_cells": 5, "full_relative_tube": True,
                "deck_motion_bound": "CONDITIONAL_ANALYTIC_MODEL_ONLY",
                "proxy_margin_m": _percentiles(margins),
                "normal_gap_m": _percentiles(normal_gaps),
                "body_only_comparison": {
                    "proxy_margin_m": _percentiles(body_only_margins),
                    "nonnegative_cell_count": sum(x >= 0 for x in body_only_margins)},
                "per_cell_proxy_margin_m": [_percentiles(x) for x in cell_margins],
                "nonnegative_cell_count": sum(x >= 0 for x in margins),
                "all_five_cells_nonnegative_decisions": all_cells_pass}}


def build_report(campaign: Path) -> dict:
    """Screen exactly the four pinned archives and return the non-admitting diagnostic."""
    waves = []
    for wave, (directory, digest) in ARCHIVES.items():
        waves.append(_screen_wave(campaign / directory / "run" / "responses.jsonl",
                                  wave, digest))
    return {
        "schema": "MPC_WAIT_REACHABLE_TUBE_DIAGNOSTIC_V1",
        "status": "UNOBSERVABLE", "native_wait_legal": None,
        "full_relative_tube_available": True,
        "method": {"intervals": 5, "interval_s": CELL_S,
                   "age_clock": "observation source_time_s, not arrival age",
                   "position_bound": "0.5*(2.9*g)*t^2 about p0+v0*t",
                   "attitude_bound": "min(pi,sqrt(2E0/Imin)*t+0.5*||tau_max||/Imin*t^2)",
                   "proxy_offset_body_m": list(PROXY_OFFSET_BODY_M),
                   "deck_half_extents_m": list(DECK_HALF_EXTENTS_M)},
        "frozen_plant": {"mass_kg": MASS_KG, "inertia_kg_m2": list(INERTIA_KGM2),
                         "thrust_n": [0.0, 1.9*MASS_KG*GRAVITY_MPS2],
                         "moment_component_bound_nm": list(MOMENT_BOUND_NM),
                         "rate_command_limits_radps": list(COMMAND_RATE_LIMIT_RADPS)},
        "assumptions": ["same-frame SI inputs", "no unmodeled external force for body bound",
                        "diagonal frozen inertia and bounded applied moment"],
        "missing_evidence": BLOCKERS,
        "deck_bound": {
            "status": "CONDITIONAL_ANALYTIC_MODEL_ONLY",
            "top_speed_mps": DECK_TOP_SPEED_MPS,
            "top_acceleration_mps2": DECK_TOP_ACCELERATION_MPS2,
            "angular_speed_radps": DECK_ANGULAR_SPEED_RADPS,
            "derivative_component_bounds": [list(x) for x in DERIVATIVE_COMPONENT_BOUNDS],
            "source_mat_sha256": "778e7e7a9965c8f6e832fd2aa34b34d862bcf6ccd7d3ab5ca9c748d0a4c7833a",
            "host_derivation": "SciPy 1.8.0 complex RAO interpolation and 100-midpoint exact quadrature",
            "scope": "prescribed analytic Otter family only; not native qualification"},
        "decision_semantics": {"no_legal_actions": False, "unobservable": True,
                               "reason": "required bounds are missing; a negative complete bound was not proved"},
        "waves": waves,
        "preservation": {"empirical_calibration": "rejected and not replaced",
                         "waves_64212_64213": "diagnostic only; no tuning",
                         "forbidden_waves_opened": [], "native_execution": False,
                         "new_video": False, "ranking_thresholds_deadline_dwell_wait": "unchanged"},
        "qualification_plan": ["seal deployment-visible phase-independent deck derivative bounds",
                               "measure collider/contact geometry and initial uncertainty",
                               "bound force residual and continuous interpolation",
                               "qualify genuine dynamic terminal handover under unchanged deadline/dwell"],
    }


def render_markdown(report: dict) -> str:
    """Render the human-readable diagnostic deterministically from one report object."""
    lines = ["# Conditional moving-deck reachable-tube diagnostic", "", "## Result", "",
             "Status is `UNOBSERVABLE`; native WAIT/COMMIT and full scientific qualification are not granted. "
             "The deck bound is `CONDITIONAL_ANALYTIC_MODEL_ONLY` for the prescribed analytic Otter family.", "",
             "The independent host MAT derivation used SciPy 1.8.0 complex RAO interpolation and the fixed "
             "100-midpoint quadrature. Its pinned witness gives Vtop="
             f"{report['deck_bound']['top_speed_mps']:.16g} m/s and Atop="
             f"{report['deck_bound']['top_acceleration_mps2']:.16g} m/s^2. These are not native-positive evidence.", "",
             "## Archive results", "",
             "| wave | role | decisions | cells | moving-deck passing cells | body-only passing cells | all-five-cell passes | min / median / max margin (m) |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |"]
    for wave in report["waves"]:
        model = wave["conditional_model_only"]
        margin = model["proxy_margin_m"]
        lines.append(f"| {wave['wave']} | {wave['role'].replace('_', ' ')} | {wave['responses']} | "
                     f"{wave['candidates']} | {model['nonnegative_cell_count']} | "
                     f"{model['body_only_comparison']['nonnegative_cell_count']} | "
                     f"{model['all_five_cells_nonnegative_decisions']} | "
                     f"{margin['min']:.6f} / {margin['median']:.6f} / {margin['max']:.6f} |")
    lines += ["", "The 796 decisions and 3980 closed cells use observation source age. For each cell, "
              "body nominal motion is p0+v0*t at both endpoints with fixed observed attitude. The radius adds "
              "body position/proxy sweep, Vtop*t deck translation, and the chord bound "
              "2*sin(min(pi,W*t)/2)*Rrel. Rrel is the largest endpoint nominal relative norm plus translation "
              "and body errors, so the triangle inequality covers x/y and normal gap throughout the conditional interval.", "",
              "The prior body-only component remains represented by the body envelope. A negative sufficient margin "
              "does not prove that no legal action exists.", "", "## Remaining blockers", ""]
    lines.extend(f"- {item}" for item in report["missing_evidence"])
    lines += ["", "The 0.035 m proxy is not a native collider/contact qualification. The practical next step is a "
              "dynamic terminal-handover qualification independent of WAIT: measure native collision/contact shapes "
              "and initial uncertainty, bound external-force residual and continuous simulator interpolation, then "
              "validate handover with the unchanged 50 ms WAIT, 10 ms cells, 10 s deadline, and 1 s dwell. "
              "No scoring, training, new physics, A/B, forward rollout, or new video was performed.", ""]
    return "\n".join(lines)


def main() -> None:
    """Run the deterministic four-wave offline diagnostic and print concise JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, default=DEFAULT_CAMPAIGN)
    args = parser.parse_args()
    print(json.dumps(build_report(args.campaign), sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    main()
