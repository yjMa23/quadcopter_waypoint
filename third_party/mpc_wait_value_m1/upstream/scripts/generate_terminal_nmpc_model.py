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


NX = 10
NZ = 14
NU = 4
ND = 19
NP = 33
NW = 70

BLOCKS = {
    "continuous": (0, 10),
    "discrete": (10, 24),
    "contact": (24, 63),
    "impact": (63, 70),
    "stage_residual": (70, 90),
    "terminal_residual": (90, 105),
    "path_margins": (105, 144),
    "terminal_margins": (144, 186),
}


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


def continuous_dynamics(x: ca.SX, u: ca.SX, p: ca.SX) -> ca.SX:
    mass = p[0]
    gravity = p[1]
    r_nb = quat_to_rotation(x[6:10])
    velocity_dot = ca.vertcat(0.0, 0.0, gravity) + r_nb @ ca.vertcat(0.0, 0.0, -u[0]) / mass
    omega_q = ca.vertcat(0.0, u[1:4])
    q_dot = 0.5 * quat_mul(x[6:10], omega_q)
    return ca.vertcat(x[3:6], velocity_dot, q_dot)


def rk4(x: ca.SX, u: ca.SX, p: ca.SX, dt: float) -> ca.SX:
    k1 = continuous_dynamics(x, u, p)
    k2 = continuous_dynamics(x + 0.5 * dt * k1, u, p)
    k3 = continuous_dynamics(x + 0.5 * dt * k2, u, p)
    k4 = continuous_dynamics(x + dt * k3, u, p)
    raw = x + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
    return ca.vertcat(raw[0:6], quat_normalize(raw[6:10]))


def inertia_matrix(p: ca.SX) -> ca.SX:
    return ca.vertcat(
        ca.horzcat(p[2], p[5], p[6]),
        ca.horzcat(p[5], p[3], p[7]),
        ca.horzcat(p[6], p[7], p[4]),
    )


def contact_output(x: ca.SX, control: ca.SX, d: ca.SX, p: ca.SX) -> Tuple[ca.SX, Dict[str, object]]:
    r_nb = quat_to_rotation(x[6:10])
    r_nd = quat_to_rotation(d[6:10])
    r_dn = r_nd.T
    r_bg = p[8:11]
    r_bc = p[11:14]
    r_dc = p[14:17]
    omega_b = control[1:4]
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
    for i in range(4):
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
    r_nb = quat_to_rotation(x[6:10])
    r_nd = quat_to_rotation(d[6:10])
    r_dn = r_nd.T
    omega_b = control[1:4]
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
    contact_stage, cstage = contact_output(x, u, d, p)
    _ = contact_stage
    impact_stage = impact_output(x, u, d, p)
    contact_terminal, cterminal = contact_output(x, a, d, p)
    _ = contact_terminal
    impact_terminal = impact_output(x, a, d, p)

    hover = ca.vertcat(p[0] * p[1], 0.0, 0.0, 0.0)
    effort_scale = ca.vertcat(p[0] * p[1], 1.5, 1.5, 1.5)
    slew = ca.vertcat(3.0, 0.15, 0.15, 0.15)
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
    lower = ca.vertcat(0.0, -1.5, -1.5, -1.5)
    upper = ca.vertcat(30.0, 1.5, 1.5, 1.5)
    control_scale = ca.vertcat(30.0, 1.5, 1.5, 1.5)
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
    for rho, _vrel in cterminal["supports"]:
        terminal_terms.append((0.01 - rho[2]) / 0.01)
    for _rho, vrel in cterminal["supports"]:
        terminal_terms.extend([(vrel[2] + 0.05) / 0.05, (0.02 - vrel[2]) / 0.05])
    for _rho, vrel in cterminal["supports"]:
        terminal_terms.append(1.0 - ca.dot(vrel[0:2], vrel[0:2]) / (0.15 * 0.15))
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
    if aggregate.numel() != 186:
        raise RuntimeError(f"aggregate output has {aggregate.numel()} elements, expected 186")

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
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("evidence") != "SYNTHETIC_DEVELOPMENT":
        raise ValueError("config evidence must be SYNTHETIC_DEVELOPMENT")
    if config.get("prediction_contract") != "EXACT_SYNTHETIC_NODES":
        raise ValueError("prediction contract must be EXACT_SYNTHETIC_NODES")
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
            "w": 70,
            "z": [0, 14],
            "x": [0, 10],
            "a": [10, 14],
            "u": [14, 18],
            "d": [18, 37],
            "p": [37, 70],
        },
        "output_layout": BLOCKS,
        "aggregate_output_dim": 186,
        "aggregate_jacobian_shape": [186, 70],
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
