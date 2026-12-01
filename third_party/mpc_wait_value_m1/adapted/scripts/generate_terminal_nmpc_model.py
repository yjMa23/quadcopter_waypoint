#!/usr/bin/env python3
"""Generate the frozen Terminal NMPC nominal symbolic contract as standalone CasADi C."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Dict, Tuple

import casadi as ca

# Frozen Isaac receipt profile. A single proxy must never qualify as four feet.
ISAAC_MASS_KG = 0.028200002387166023
ISAAC_INERTIA_KG_M2 = (1.6571999367442913e-05, 1.665600029809866e-05,
                       2.9262002499308437e-05)
ISAAC_PROXY_CONTACT_FLU_M = (0.0, 0.0, -0.035)
ISAAC_DECK_SIZE_M = (0.5, 0.5)


def validate_model_config(config):
    """Reject mismatched mass, inertia, proxy or command authority before emitting C code."""
    model = config["model"]
    if (config["evidence"] != "SIM_MODEL_ONLY" or model["mass_kg"] != ISAAC_MASS_KG
            or model["gravity_mps2"] != 9.81 or model["r_bg_body_m"] != [0., 0., 0.]
            or model["inertia_com_body_kgm2"] != [[v if i == j else 0. for j in range(3)]
                                                  for i, v in enumerate(ISAAC_INERTIA_KG_M2)]
            or model["r_bc_body_m"] != [0., 0., .035] or model["support_points_body_m"] != [[0., 0., .035]]
            or (model["deck_half_length_x_m"], model["deck_half_width_y_m"]) != (.25, .25)
            or model["restitution"] != 0. or model["smooth_positive_epsilon_mps"] != .0001):
        raise ValueError("089 frozen single-proxy model mismatch")
    upper = [1.9 * ISAAC_MASS_KG * 9.81, 6., 6., 4.]
    slew = [.1 * v for v in upper]
    box = config["constraints"]
    if (box["control_lower"] != [0., -6., -6., -4.] or box["control_upper"] != upper
            or box["control_scale"] != upper or box["control_slew_scale"] != slew
            or config["residual"]["control_effort_scale"] != [ISAAC_MASS_KG * 9.81, 6., 6., 4.]
            or config["residual"]["control_slew_scale"] != slew):
        raise ValueError("089 frozen command box or planner scales mismatch")


NX = 13  # COM position, velocity, FRD-to-NED attitude, measured FRD angular velocity.
NZ = NX + 4
NU = 4
ND = 19
NP = 33  # Legacy fixed layout; unused support parameters [20:29] are zero padding.
NW = NZ + NU + ND + NP
BLOCKS = {}
_offset = 0
for _block, _size in (("continuous", NX), ("discrete", NZ), ("contact", 21), ("impact", 7),
                      ("stage_residual", 20), ("terminal_residual", 15),
                      ("path_margins", 39), ("terminal_margins", 42)):
    BLOCKS[_block] = (_offset, _offset + _size)
    _offset += _size
OUTPUT_DIM = _offset


def quat_mul(a: ca.SX, b: ca.SX) -> ca.SX:
    """Hamilton quaternion product for wxyz vectors."""
    return ca.vertcat(
        a[0] * b[0] - ca.dot(a[1:4], b[1:4]),
        a[0] * b[1:4] + b[0] * a[1:4] + ca.cross(a[1:4], b[1:4]),
    )


def quat_conj(q: ca.SX) -> ca.SX:
    return ca.vertcat(q[0], -q[1:4])


def quat_normalize(q: ca.SX) -> ca.SX:
    return q / ca.sqrt(ca.dot(q, q))


def quat_to_rotation(q_raw: ca.SX) -> ca.SX:
    """Active B->N rotation from a nonzero Hamilton quaternion."""
    q = quat_normalize(q_raw)
    w, x, y, z = q[0], q[1], q[2], q[3]
    return ca.vertcat(
        ca.horzcat(1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
        ca.horzcat(2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
        ca.horzcat(2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)),
    )


def attitude_error(q_nb_raw: ca.SX, q_nd_raw: ca.SX) -> ca.SX:
    """Frozen local SO(3) log error for FRD vs deck-up, finite at zero."""
    q_nb = quat_normalize(q_nb_raw)
    q_nd = quat_normalize(q_nd_raw)
    q_ideal_conj = ca.vertcat(0.0, -1.0, 0.0, 0.0)
    qe = quat_mul(quat_mul(quat_conj(q_nd), q_nb), q_ideal_conj)
    # q and -q are the same attitude; choose the local w>=0 branch used on <=120 deg domain.
    qe = ca.if_else(qe[0] >= 0.0, qe, -qe)
    v = qe[1:4]
    s2 = ca.dot(v, v)
    s = ca.sqrt(s2 + 1e-30)
    w_safe = ca.sqrt(qe[0] * qe[0] + 1e-24)
    series = (
        2.0 / w_safe
        - 2.0 * s2 / (3.0 * w_safe**3)
        + 2.0 * s2 * s2 / (5.0 * w_safe**5)
    )
    regular = 2.0 * ca.atan2(s, qe[0]) / s
    coefficient = ca.if_else(s2 < 1e-12, series, regular)
    return coefficient * v


def control_limits(p):
    """Return the 089 upper command box and inherited 10%-of-authority planner slew per tick."""
    upper = ca.vertcat(1.9 * p[0] * p[1], 6., 6., 4.)
    return upper, 0.1 * upper


def continuous_dynamics(x: ca.SX, u: ca.SX, p: ca.SX) -> ca.SX:
    """Return COM, quaternion and measured angular derivatives from the 089 bounded wrench."""
    omega = x[10:13]
    inertia = inertia_matrix(p)
    gyro = ca.cross(omega, inertia @ omega)
    moment = inertia @ (ca.vertcat(12., 12., 8.) * (u[1:4] - omega)) + gyro
    alpha = ca.solve(inertia, ca.fmin(.01, ca.fmax(-.01, moment)) - gyro)
    accel = ca.vertcat(0., 0., p[1]) + quat_to_rotation(x[6:10]) @ ca.vertcat(0., 0., -u[0] / p[0])
    return ca.vertcat(x[3:6], accel, 0.5 * quat_mul(x[6:10], ca.vertcat(0., omega)), alpha)


def rk4(x: ca.SX, u: ca.SX, p: ca.SX, dt: float) -> ca.SX:
    """Propagate nominal COM and FRD rates using 10 ms sampled wrenches over one planning node."""
    import math
    count = max(1, math.ceil(dt / .01 - 1.e-12))
    h = dt / count
    for _ in range(count):
        deriv = continuous_dynamics(x, u, p)
        # The plant holds its wrench through this substep. Use a normalized midpoint quaternion.
        omega_mid = x[10:13] + .5 * h * deriv[10:13]
        dq = quat_normalize(ca.vertcat(1., .5 * h * omega_mid))
        x = ca.vertcat(x[:3] + h * x[3:6] + .5 * h*h * deriv[3:6],
                       x[3:6] + h * deriv[3:6], quat_normalize(quat_mul(x[6:10], dq)),
                       x[10:13] + h * deriv[10:13])
    return x


def inertia_matrix(p: ca.SX) -> ca.SX:
    return ca.vertcat(
        ca.horzcat(p[2], p[5], p[6]),
        ca.horzcat(p[5], p[3], p[7]),
        ca.horzcat(p[6], p[7], p[4]),
    )


def contact_output(x: ca.SX, control: ca.SX, d: ca.SX, p: ca.SX) -> Tuple[ca.SX, Dict[str, object]]:
    """Return relative contact kinematics from measured angular velocity and the sole FRD proxy."""
    r_nb = quat_to_rotation(x[6:10])
    r_nd = quat_to_rotation(d[6:10])
    r_dn = r_nd.T
    r_bg = p[8:11]
    r_bc = p[11:14]
    r_dc = p[14:17]
    omega_b = x[10:13]
    omega_d_d = d[10:13]
    omega_d_n = r_nd @ omega_d_d

    p_b = x[0:3] - r_nb @ r_bg
    v_b = x[3:6] - r_nb @ ca.cross(omega_b, r_bg)
    p_cu = p_b + r_nb @ r_bc
    v_cu = v_b + r_nb @ ca.cross(omega_b, r_bc)
    p_cd = d[0:3] + r_nd @ r_dc
    v_cd = d[3:6] + ca.cross(omega_d_n, r_nd @ r_dc)

    ep = r_dn @ (p_cu - p_cd)
    ev = r_dn @ (v_cu - v_cd)
    phi = attitude_error(x[6:10], d[6:10])
    eomega = r_dn @ (r_nb @ omega_b - omega_d_n)
    epdot = ev - ca.cross(omega_d_d, ep)

    supports = []
    flat_support = []
    for i in range(1):
        r_bi = p[17 + 3 * i : 20 + 3 * i]
        p_ui = p_b + r_nb @ r_bi
        rho = r_dn @ (p_ui - d[0:3])
        projection = ca.vertcat(rho[0], rho[1], 0.0)
        v_ui = v_b + r_nb @ ca.cross(omega_b, r_bi)
        v_di = d[3:6] + ca.cross(omega_d_n, r_nd @ projection)
        vrel = r_dn @ (v_ui - v_di)
        supports.append((rho, vrel))
        flat_support.extend([rho, vrel])

    flat = ca.vertcat(ep, ev, phi, eomega, epdot, *flat_support)
    return flat, {
        "ep": ep,
        "ev": ev,
        "phi": phi,
        "eomega": eomega,
        "epdot": epdot,
        "supports": supports,
        "p_cu": p_cu,
        "v_cu": v_cu,
        "r_nb": r_nb,
        "r_nd": r_nd,
        "r_dn": r_dn,
        "omega_d_n": omega_d_n,
    }


def impact_output(x: ca.SX, control: ca.SX, d: ca.SX, p: ca.SX) -> ca.SX:
    """Return the proxy impact surrogate for the current COM, deck and inertia inputs."""
    r_nb = quat_to_rotation(x[6:10])
    r_nd = quat_to_rotation(d[6:10])
    r_dn = r_nd.T
    omega_b = x[10:13]
    omega_d_n = r_nd @ d[10:13]
    r_gc = p[11:14] - p[8:11]
    p_cu = x[0:3] + r_nb @ r_gc
    v_cu = x[3:6] + r_nb @ ca.cross(omega_b, r_gc)
    rho = r_dn @ (p_cu - d[0:3])
    projection = ca.vertcat(rho[0], rho[1], 0.0)
    v_deck_material = d[3:6] + ca.cross(omega_d_n, r_nd @ projection)
    vrel = r_dn @ (v_cu - v_deck_material)
    vn = vrel[2]
    vt2 = ca.dot(vrel[0:2], vrel[0:2])

    normal_n = r_nd[:, 2]
    normal_b = r_nb.T @ normal_n
    arm_cross = ca.cross(r_gc, normal_b)
    kappa = 1.0 / p[0] + ca.dot(arm_cross, ca.solve(inertia_matrix(p), arm_cross))
    meff = 1.0 / kappa
    eps = p[32]
    root = ca.sqrt(vn * vn + eps * eps)
    approach = 0.5 * (root - vn)
    separating_positive = 0.5 * (root + vn)
    impulse = (1.0 + p[31]) * meff * approach
    energy = 0.5 * meff * approach * approach
    vsep = separating_positive + p[31] * approach
    return ca.vertcat(vn, vt2, meff, approach, impulse, energy, vsep)


def residuals_and_margins(
    x: ca.SX, a: ca.SX, u: ca.SX, d: ca.SX, p: ca.SX
) -> Tuple[ca.SX, ca.SX, ca.SX, ca.SX]:
    """Return stage and terminal residuals and the padded single-proxy inequality vectors."""
    contact_stage, cstage = contact_output(x, u, d, p)
    _ = contact_stage
    impact_stage = impact_output(x, u, d, p)
    contact_terminal, cterminal = contact_output(x, a, d, p)
    _ = contact_terminal
    impact_terminal = impact_output(x, a, d, p)

    hover = ca.vertcat(p[0] * p[1], 0.0, 0.0, 0.0)
    upper, slew = control_limits(p)
    effort_scale = ca.vertcat(hover[0], upper[1:])
    stage = ca.vertcat(
        (cstage["ep"] - d[13:16]) / 0.2,
        (cstage["ev"] - d[16:19]) / 0.2,
        cstage["phi"] / 0.2,
        cstage["eomega"] / 0.3,
        (u - hover) / effort_scale,
        (u - a) / slew,
    )
    terminal = ca.vertcat(
        (cterminal["ep"] - d[13:16]) / 0.2,
        (cterminal["ev"] - d[16:19]) / 0.2,
        cterminal["phi"] / 0.2,
        cterminal["eomega"] / 0.3,
        impact_terminal[4] / 0.1,
        impact_terminal[5] / 0.005,
        impact_terminal[6] / 0.02,
    )

    hx, hy = p[29], p[30]
    path_terms = []
    for rho, _vrel in cstage["supports"]:
        path_terms.extend(
            [
                rho[2] / 0.2,
                (hx - rho[0]) / hx,
                (hx + rho[0]) / hx,
                (hy - rho[1]) / hy,
                (hy + rho[1]) / hy,
            ]
        )
    # Preserve diagnostic indices without representing three additional contacts.
    path_terms.extend([1.] * 15)
    lower = ca.vertcat(0., -upper[1:])
    control_scale = upper
    for i in range(4):
        path_terms.extend([(u[i] - lower[i]) / control_scale[i], (upper[i] - u[i]) / control_scale[i]])
    for i in range(4):
        path_terms.extend([1.0 - (u[i] - a[i]) / slew[i], 1.0 + (u[i] - a[i]) / slew[i]])
    attitude_limit = 2.0 * ca.pi / 3.0
    path_terms.append(1.0 - ca.dot(cstage["phi"], cstage["phi"]) / (attitude_limit * attitude_limit))
    qnorm2 = ca.dot(x[6:10], x[6:10])
    path_terms.extend([qnorm2 - 0.25, 2.25 - qnorm2])
    path = ca.vertcat(*path_terms)

    terminal_terms = []
    for rho, _vrel in cterminal["supports"]:
        terminal_terms.extend(
            [
                rho[2] / 0.2,
                (hx - rho[0]) / hx,
                (hx + rho[0]) / hx,
                (hy - rho[1]) / hy,
                (hy + rho[1]) / hy,
            ]
        )
    terminal_terms.extend([1.] * 15)
    for rho, _vrel in cterminal["supports"]:
        terminal_terms.append((0.01 - rho[2]) / 0.01)
    terminal_terms.extend([1.] * 3)
    for _rho, vrel in cterminal["supports"]:
        terminal_terms.extend([(vrel[2] + 0.05) / 0.05, (0.02 - vrel[2]) / 0.05])
    terminal_terms.extend([1.] * 6)
    for _rho, vrel in cterminal["supports"]:
        terminal_terms.append(1.0 - ca.dot(vrel[0:2], vrel[0:2]) / (0.15 * 0.15))
    terminal_terms.extend([1.] * 3)
    terminal_terms.extend(
        [
            1.0 - ca.dot(cterminal["ep"][0:2], cterminal["ep"][0:2]) / (0.15 * 0.15),
            1.0 - ca.dot(cterminal["phi"], cterminal["phi"]) / (0.10 * 0.10),
            1.0 - ca.dot(cterminal["eomega"], cterminal["eomega"]) / (0.20 * 0.20),
            1.0 - impact_terminal[4] / 0.1,
            1.0 - impact_terminal[5] / 0.005,
            1.0 - impact_terminal[6] / 0.02,
        ]
    )
    terminal_margins = ca.vertcat(*terminal_terms)
    return stage, terminal, path, terminal_margins


def build_functions(dt_s: float) -> Dict[str, ca.Function]:
    """Create differentiable 089 model functions and Jacobians for one planning period."""
    w = ca.SX.sym("w", NW)
    z = w[0:NZ]
    x = z[0:NX]
    a = z[NX:NZ]
    u = w[NZ : NZ + NU]
    d = w[NZ + NU : NZ + NU + ND]
    p = w[NZ + NU + ND : NW]

    continuous = continuous_dynamics(x, u, p)
    discrete = ca.vertcat(rk4(x, u, p, dt_s), u)
    contact, _ = contact_output(x, u, d, p)
    impact = impact_output(x, u, d, p)
    stage, terminal, path, terminal_margins = residuals_and_margins(x, a, u, d, p)
    aggregate = ca.vertcat(
        continuous, discrete, contact, impact, stage, terminal, path, terminal_margins
    )
    if aggregate.numel() != OUTPUT_DIM:
        raise RuntimeError(f"aggregate output has {aggregate.numel()} elements, expected {OUTPUT_DIM}")

    expressions = {
        "terminal_continuous": continuous,
        "terminal_discrete": discrete,
        "terminal_contact": contact,
        "terminal_impact": impact,
        "terminal_stage_residual": stage,
        "terminal_terminal_residual": terminal,
        "terminal_path_margins": path,
        "terminal_terminal_margins": terminal_margins,
        "terminal_all": aggregate,
    }
    functions: Dict[str, ca.Function] = {}
    for name, expression in expressions.items():
        functions[name] = ca.Function(name, [w], [expression], ["w"], ["y"])
        functions[f"{name}_jac"] = ca.Function(
            f"{name}_jac", [w], [ca.densify(ca.jacobian(expression, w))], ["w"], ["jac"]
        )
    return functions


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    """Generate 089 nominal C code and its identity manifest from the checked simulation config."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    validate_model_config(config)
    if config.get("evidence") != "SIM_MODEL_ONLY":
        raise ValueError("config evidence must be SIM_MODEL_ONLY")
    if config.get("prediction_contract") != "CAUSAL_CURRENT_SLICE":
        raise ValueError("prediction contract must be CAUSAL_CURRENT_SLICE")
    dt_s = float(config["model"]["dt_s"])
    if dt_s != 0.05 or int(config["model"]["horizon_steps"]) != 20:
        raise ValueError("frozen nominal grid must remain dt=0.05 s, N=20")

    functions = build_functions(dt_s)
    cwd = Path.cwd()
    try:
        os.chdir(output)
        generator = ca.CodeGenerator(
            "terminal_nmpc_model.c",
            {"with_header": True, "with_mem": False, "cpp": False},
        )
        for function in functions.values():
            generator.add(function)
        generator.generate()
    finally:
        os.chdir(cwd)

    c_file = output / "terminal_nmpc_model.c"
    h_file = output / "terminal_nmpc_model.h"
    manifest = {
        "schema": "terminal_nmpc_symbolic_codegen_v1",
        "casadi_version": ca.__version__,
        "config": str(config_path),
        "config_sha256": sha256(config_path),
        "generator": str(Path(__file__).resolve()),
        "generator_sha256": sha256(Path(__file__).resolve()),
        "input_layout": {
            "w": NW,
            "z": [0, NZ],
            "x": [0, NX],
            "a": [NX, NZ],
            "u": [NZ, NZ + NU],
            "d": [NZ + NU, NZ + NU + ND],
            "p": [NZ + NU + ND, NW],
        },
        "output_layout": BLOCKS,
        "aggregate_output_dim": OUTPUT_DIM,
        "aggregate_jacobian_shape": [OUTPUT_DIM, NW],
        "generated": {
            c_file.name: sha256(c_file),
            h_file.name: sha256(h_file),
        },
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
