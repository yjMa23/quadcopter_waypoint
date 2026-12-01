#!/usr/bin/env python3
"""Generate the real 20-step contact-point Terminal NMPC acados solver."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import casadi as ca
import numpy as np
from acados_template import AcadosModel, AcadosOcp, AcadosOcpSolver

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import generate_terminal_nmpc_model as frozen  # noqa: E402


EXPECTED_CASADI = "3.6.7"
EXPECTED_ACADOS_COMMIT = "43354449192aa51557abda37d1bc17d907077354"
MODEL_NAME = "terminal_landing"
NP_OCP = frozen.ND + frozen.NP + 2


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git_head(path: Path) -> str:
    return subprocess.check_output(
        ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
    ).strip()


def center_relative(x: ca.SX, d: ca.SX) -> tuple[ca.SX, ca.SX]:
    r_nd = frozen.quat_to_rotation(d[6:10])
    r_dn = r_nd.T
    ep = r_dn @ (x[0:3] - d[0:3])
    ev = r_dn @ (x[3:6] - d[3:6])
    return ep, ev


def build_ocp(
    config: dict, output: Path, hessian_approx: str = "GAUSS_NEWTON", cond_ric_alg: int = 1,
    regularize_method: str = "NO_REGULARIZE", stationarity_tol: float = 1e-8
) -> AcadosOcp:
    """Build the frozen OCP; independent qualification selects one numerical factor."""
    if hessian_approx not in ("GAUSS_NEWTON", "EXACT"):
        raise ValueError("hessian_approx must be GAUSS_NEWTON or EXACT")
    if regularize_method not in ("NO_REGULARIZE", "PROJECT"):
        raise ValueError("regularize_method must be NO_REGULARIZE or PROJECT")
    if cond_ric_alg not in (0, 1):
        raise ValueError("cond_ric_alg must be 0 or 1")
    if stationarity_tol not in (1e-8, 1e-11):
        raise ValueError("stationarity_tol must be 1e-8 or 1e-11")
    frozen.validate_model_config(config)
    dt = float(config["model"]["dt_s"])
    horizon_steps = int(config["model"]["horizon_steps"])
    horizon_s = float(config["model"]["horizon_s"])
    if dt != 0.05 or horizon_steps != 20 or horizon_s != 1.0:
        raise ValueError("frozen grid must remain dt=0.05, N=20, H=1.0")

    z = ca.SX.sym("z", frozen.NZ)
    u = ca.SX.sym("u", frozen.NU)
    p_ocp = ca.SX.sym("p_ocp", NP_OCP)
    x = z[0:frozen.NX]
    a = z[frozen.NX:frozen.NZ]
    d = p_ocp[0:frozen.ND]
    physical = p_ocp[frozen.ND:frozen.ND + frozen.NP]
    center_flag = p_ocp[-2]
    no_terminal_attitude = p_ocp[-1]
    active_terminal_attitude = 1.0 - no_terminal_attitude

    model = AcadosModel()
    model.name = MODEL_NAME
    model.x = z
    model.u = u
    model.p = p_ocp
    model.disc_dyn_expr = ca.vertcat(frozen.rk4(x, u, physical, dt), u)

    _, cstage = frozen.contact_output(x, u, d, physical)
    _, cterminal = frozen.contact_output(x, a, d, physical)
    impact_terminal = frozen.impact_output(x, a, d, physical)
    center_ep, center_ev = center_relative(x, d)
    ep_stage = (1.0 - center_flag) * cstage["ep"] + center_flag * center_ep
    ev_stage = (1.0 - center_flag) * cstage["ev"] + center_flag * center_ev
    ep_terminal = (1.0 - center_flag) * cterminal["ep"] + center_flag * center_ep
    ev_terminal = (1.0 - center_flag) * cterminal["ev"] + center_flag * center_ev

    hover = ca.vertcat(physical[0] * physical[1], 0.0, 0.0, 0.0)
    upper, slew_scale = frozen.control_limits(physical)
    effort_scale = ca.vertcat(hover[0], upper[1:])
    stage_residual = ca.vertcat(
        (ep_stage - d[13:16]) / 0.2,
        (ev_stage - d[16:19]) / 0.2,
        cstage["phi"] / 0.2,
        cstage["eomega"] / 0.3,
        (u - hover) / effort_scale,
        (u - a) / slew_scale,
    )
    terminal_residual = ca.vertcat(
        (ep_terminal - d[13:16]) / 0.2,
        (ev_terminal - d[16:19]) / 0.2,
        active_terminal_attitude * cterminal["phi"] / 0.2,
        active_terminal_attitude * cterminal["eomega"] / 0.3,
        impact_terminal[4] / 0.1,
        impact_terminal[5] / 0.005,
        impact_terminal[6] / 0.02,
    )
    _, _, path_margins, terminal_base = frozen.residuals_and_margins(
        x, a, u, d, physical
    )
    terminal_terms = [terminal_base[i] for i in range(42)]
    terminal_terms[36] = 1.0 - ca.dot(ep_terminal[0:2], ep_terminal[0:2]) / (0.15 * 0.15)
    terminal_terms[37] = (
        active_terminal_attitude * terminal_base[37] + no_terminal_attitude
    )
    terminal_terms[38] = (
        active_terminal_attitude * terminal_base[38] + no_terminal_attitude
    )
    terminal_margins = ca.vertcat(*terminal_terms)

    model.cost_y_expr = stage_residual
    model.cost_y_expr_e = terminal_residual
    model.con_h_expr = path_margins
    # acados v0.4.0 does not inherit ordinary path constraints at stage zero.
    model.con_h_expr_0 = path_margins
    model.con_h_expr_e = terminal_margins

    ocp = AcadosOcp()
    ocp.model = model
    ocp.code_export_directory = str(output)
    ocp.solver_options.N_horizon = horizon_steps
    ocp.solver_options.tf = horizon_s
    ocp.solver_options.time_steps = np.full(horizon_steps, dt)

    residual = config["residual"]
    ocp.cost.cost_type = "NONLINEAR_LS"
    ocp.cost.yref = np.zeros(20)
    ocp.cost.W = np.diag(np.asarray(residual["stage_weight_diagonal"], dtype=float))
    ocp.cost.cost_type_e = "NONLINEAR_LS"
    ocp.cost.yref_e = np.zeros(15)
    ocp.cost.W_e = np.diag(np.asarray(residual["terminal_weight_diagonal"], dtype=float))

    ocp.constraints.x0 = np.zeros(frozen.NZ)
    ocp.constraints.lh = np.zeros(39)
    ocp.constraints.uh = np.full(39, 1.0e12)
    ocp.constraints.lh_0 = ocp.constraints.lh.copy()
    ocp.constraints.uh_0 = ocp.constraints.uh.copy()
    ocp.constraints.lh_e = np.zeros(42)
    ocp.constraints.uh_e = np.full(42, 1.0e12)

    parameters = np.zeros(NP_OCP)
    model_cfg = config["model"]
    parameters[frozen.ND + 0] = float(model_cfg["mass_kg"])
    parameters[frozen.ND + 1] = float(model_cfg["gravity_mps2"])
    inertia = np.asarray(model_cfg["inertia_com_body_kgm2"], dtype=float)
    parameters[frozen.ND + 2:frozen.ND + 8] = np.array(
        [inertia[0, 0], inertia[1, 1], inertia[2, 2],
         inertia[0, 1], inertia[0, 2], inertia[1, 2]]
    )
    parameters[frozen.ND + 8:frozen.ND + 11] = model_cfg["r_bg_body_m"]
    parameters[frozen.ND + 11:frozen.ND + 14] = model_cfg["r_bc_body_m"]
    parameters[frozen.ND + 14:frozen.ND + 17] = model_cfg["r_dc_deck_m"]
    parameters[frozen.ND + 17:frozen.ND + 20] = np.asarray(
        model_cfg["support_points_body_m"], dtype=float
    ).reshape(-1)
    parameters[frozen.ND + 29] = float(model_cfg["deck_half_length_x_m"])
    parameters[frozen.ND + 30] = float(model_cfg["deck_half_width_y_m"])
    parameters[frozen.ND + 31] = float(model_cfg["restitution"])
    parameters[frozen.ND + 32] = float(model_cfg["smooth_positive_epsilon_mps"])
    # FULL defaults: center_relative=0 and no_terminal_attitude=0.
    # Runtime still overwrites both switches at every stage, including stage N.
    parameters[-2:] = 0.0, 0.0
    ocp.parameter_values = parameters

    backend = config["offline_backend"]
    options = ocp.solver_options
    options.integrator_type = "DISCRETE"
    options.nlp_solver_type = "SQP"
    options.hessian_approx = hessian_approx
    options.regularize_method = regularize_method
    options.qp_solver = "PARTIAL_CONDENSING_HPIPM"
    options.globalization = "MERIT_BACKTRACKING"
    options.nlp_solver_max_iter = int(backend["nlp_solver_max_iter"])
    options.qp_solver_iter_max = int(backend["qp_solver_iter_max"])
    options.tol = float(backend["tol"])
    options.nlp_solver_tol_stat = stationarity_tol
    options.qp_solver_cond_N = int(backend["qp_solver_cond_N"])
    options.qp_solver_ric_alg = int(backend["qp_solver_ric_alg"])
    options.qp_solver_cond_ric_alg = cond_ric_alg
    options.levenberg_marquardt = float(backend["levenberg_marquardt"])
    options.print_level = 0
    return ocp


def main() -> int:
    """Build the version-gated 089 OCP and record its generated source and library hashes."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--acados-source", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--hessian-approx", choices=("GAUSS_NEWTON", "EXACT"),
                        default="GAUSS_NEWTON",
                        help="Independent offline qualification only; default remains GAUSS_NEWTON")
    parser.add_argument("--cond-ric-alg", type=int, choices=(0, 1), default=1,
                        help="Independent offline condensing qualification; default remains 1")
    parser.add_argument("--regularize-method", choices=("NO_REGULARIZE", "PROJECT"),
                        default="NO_REGULARIZE", help="Independent offline QP qualification only")
    parser.add_argument("--stationarity-tol", type=float, choices=(1e-8, 1e-11), default=1e-8,
                        help="Independent offline precision qualification; also sets QP stationarity tolerance")
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    acados_source = Path(args.acados_source).resolve()
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    config = json.loads(config_path.read_text(encoding="utf-8"))

    if config.get("evidence") != "SIM_MODEL_ONLY":
        raise ValueError("config evidence must be SIM_MODEL_ONLY")
    if config.get("prediction_contract") != "CAUSAL_CURRENT_SLICE":
        raise ValueError("prediction contract must be CAUSAL_CURRENT_SLICE")
    if ca.__version__ != EXPECTED_CASADI:
        raise RuntimeError(f"CasADi version mismatch: {ca.__version__}")
    actual_head = git_head(acados_source)
    if actual_head != EXPECTED_ACADOS_COMMIT:
        raise RuntimeError(f"acados commit mismatch: {actual_head}")
    if config["offline_backend"]["acados_commit"] != EXPECTED_ACADOS_COMMIT:
        raise RuntimeError("config acados commit mismatch")

    os.environ["ACADOS_SOURCE_DIR"] = str(acados_source)
    json_file = output / f"{MODEL_NAME}.json"
    ocp = build_ocp(config, output, args.hessian_approx, args.cond_ric_alg, args.regularize_method,
                    args.stationarity_tol)
    AcadosOcpSolver.generate(ocp, json_file=str(json_file))
    AcadosOcpSolver.build(str(output), verbose=True)

    header = output / f"acados_solver_{MODEL_NAME}.h"
    shared = output / f"libacados_ocp_solver_{MODEL_NAME}.so"
    if not header.is_file() or not shared.is_file():
        raise RuntimeError("real landing acados solver build did not create expected artifacts")

    manifest = {
        "schema": "terminal_nmpc_landing_acados_codegen_v1",
        "purpose": "SIM_MODEL_ONLY_SINGLE_PROXY",
        "casadi_version": ca.__version__,
        "acados_commit": actual_head,
        "model": MODEL_NAME,
        "state_dim": frozen.NZ,
        "control_dim": frozen.NU,
        "parameter_dim": NP_OCP,
        "deck_node_dim": frozen.ND,
        "physical_parameter_dim": frozen.NP,
        "variant_parameters": ["center_relative", "no_terminal_attitude_rate"],
        "horizon_steps": 20,
        "dt_s": 0.05,
        "stage_residual_dim": 20,
        "terminal_residual_dim": 15,
        "path_margin_dim": 39,
        "terminal_margin_dim": 42,
        "generated": {
            header.name: sha256(header),
            shared.name: sha256(shared),
            json_file.name: sha256(json_file),
        },
        "hessian_approx": args.hessian_approx,
        "cond_ric_alg": args.cond_ric_alg,
        "regularize_method": args.regularize_method,
        "stationarity_tol": args.stationarity_tol,
        "effective_solver_options": json.loads(json_file.read_text())["solver_options"],
        "generated_files": {
            str(path.relative_to(output)): sha256(path)
            for path in sorted(output.rglob("*"))
            if path.is_file() and path.suffix in (".c", ".h", ".json", ".so")
            and path.name != "manifest.json"
        },
        "dependency_libraries": {
            path.name: sha256(path) for path in sorted((acados_source / "lib").glob("*.so"))
        },
        "acados_submodules": subprocess.check_output(
            ["git", "-C", str(acados_source), "submodule", "status"], text=True),
        "generator_sha256": sha256(Path(__file__).resolve()),
        "math_generator_sha256": sha256(Path(frozen.__file__).resolve()),
        "config_sha256": sha256(config_path),
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
