#!/usr/bin/env python3
"""Diagnose terminal force/attitude authority with deterministic counterfactual references."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--output-dir",
    type=Path,
    default=Path(
        "logs/rl_games/quadcopter_ship_landing_px4_continuous_stage/"
        "s7_terminal_authority_diagnosis"
    ),
)
parser.add_argument("--initial-clearance", type=float, default=0.25)
parser.add_argument("--max-policy-steps", type=int, default=300)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym
import torch

import isaaclab_tasks  # noqa: F401
import quadcopter_waypoint.tasks  # noqa: F401
from quadcopter_waypoint.tasks.direct.quadrotor_ship_landing_px4_continuous_stage.quadrotor_ship_landing_px4_continuous_stage_env import (
    QuadcopterShipLandingPx4ContinuousStageEnvCfg,
)
from quadcopter_waypoint.utils.physical_deck_attitude_math import (
    axis_angle_from_quat,
    quat_apply,
    quat_conjugate,
    quat_multiply,
)


TASK_ID = "Isaac-Quadcopter-ShipLanding-Px4ContinuousStage-Direct-v0"
SEED = 145
DIAGNOSTIC_ORACLE_LABEL = "DIAGNOSTIC ORACLE ONLY"
CASES = (
    "production_full_blend",
    "velocity_attitude_only",
    "contact_triggered_alignment_oracle",
)


def _identity_quat(task) -> torch.Tensor:
    quat = torch.zeros(task.num_envs, 4, device=task.device)
    quat[:, 0] = 1.0
    return quat


def _place_robot_above_contact(task, clearance: float) -> None:
    env_ids = task._robot._ALL_INDICES
    deck_pose = task._deck_pose_command_w.clone()
    local_offset = task._target_contact_point_d.clone()
    local_offset[:, 2] += task.cfg.robot_landing_surface_offset + clearance
    robot_pos = deck_pose[:, :3] + quat_apply(deck_pose[:, 3:7], local_offset)
    pose = torch.cat((robot_pos, _identity_quat(task)), dim=-1)
    velocity = torch.zeros(task.num_envs, 6, device=task.device)
    velocity[:, :3] = task._deck_velocity_command_w[:, :3]
    task._robot.write_root_pose_to_sim(pose)
    task._robot.write_root_velocity_to_sim(velocity)
    task._thrust.zero_()
    task._moment.zero_()
    task.scene.write_data_to_sim()
    task.sim.step(render=False)
    task.scene.update(dt=task.physics_dt)
    task._reset_continuous_reference_state(env_ids)
    task.episode_length_buf[:] = 1


def _action(task, tangential_1: float, tangential_2: float, normal: float, stage_action: float) -> torch.Tensor:
    action = torch.zeros(task.num_envs, 4, device=task.device)
    action[:, 0] = tangential_1
    action[:, 1] = tangential_2
    action[:, 2] = normal
    action[:, 3] = stage_action
    return action


def _scripted_action(task, policy_step: int, clearance: float, contact_latched: bool) -> tuple[torch.Tensor, str]:
    if policy_step < 20:
        return _action(task, 0.0, 0.0, 0.0, -1.0), "initial_hover"
    if policy_step < 50:
        fraction = (policy_step - 20) / 29.0
        return _action(task, 0.0, 0.0, -0.55, -1.0 + 2.0 * fraction), "stage_commit"
    if contact_latched:
        return _action(task, 0.0, 0.0, -1.0, 1.0), "contact_settle"
    if clearance > 0.22:
        normal_action = -0.60
    elif clearance > 0.10:
        normal_action = -0.45
    elif clearance > 0.04:
        normal_action = -0.28
    else:
        normal_action = -0.12
    return _action(task, 0.0, 0.0, normal_action, 1.0), "descent"


def _vec_list(tensor: torch.Tensor) -> list[float]:
    return [float(value) for value in tensor.detach().cpu().tolist()]


def _body_z_world(quat_wxyz: torch.Tensor) -> torch.Tensor:
    body_z = torch.zeros(quat_wxyz.shape[0], 3, device=quat_wxyz.device, dtype=quat_wxyz.dtype)
    body_z[:, 2] = 1.0
    return quat_apply(quat_wxyz, body_z)


def _vector_angle(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    first_unit = first / torch.linalg.norm(first, dim=-1, keepdim=True).clamp_min(1.0e-9)
    second_unit = second / torch.linalg.norm(second, dim=-1, keepdim=True).clamp_min(1.0e-9)
    dot = torch.sum(first_unit * second_unit, dim=-1).clamp(-1.0, 1.0)
    return torch.acos(dot)


def _quat_rate(previous: torch.Tensor, current: torch.Tensor, dt: float) -> torch.Tensor:
    delta = quat_multiply(current, quat_conjugate(previous))
    return torch.linalg.norm(axis_angle_from_quat(delta), dim=-1) / dt


def _controller_reference_for_case(
    case_name: str,
    production_reference: torch.Tensor,
    velocity_reference: torch.Tensor,
    contact_latched: bool,
) -> torch.Tensor:
    if case_name == "production_full_blend":
        return production_reference
    if case_name == "velocity_attitude_only":
        return velocity_reference
    if case_name == "contact_triggered_alignment_oracle":
        return production_reference if contact_latched else velocity_reference
    raise ValueError(f"unknown diagnosis case: {case_name}")


def _finite(task, action: torch.Tensor, references: tuple[torch.Tensor, ...]) -> bool:
    tensors = [
        action,
        task._stage_raw,
        task._landing_stage,
        task._relative_velocity_ref_d,
        task._velocity_reference_w,
        task._terminal_alpha,
        task._robot.data.root_pos_w,
        task._robot.data.root_lin_vel_w,
        task._robot.data.root_ang_vel_w,
        task._thrust,
        task._moment,
        *references,
    ]
    diagnostics = getattr(task, "_last_controller_diagnostics", {})
    tensors.extend(value for value in diagnostics.values() if isinstance(value, torch.Tensor) and value.is_floating_point())
    return all(bool(torch.all(torch.isfinite(tensor))) for tensor in tensors)


def _contact_snapshot(task, terms: dict[str, torch.Tensor], policy_step: int, physics_substep: int) -> dict:
    return {
        "policy_step": policy_step,
        "physics_substep": physics_substep,
        "first_contact_xy_m": float(terms["horizontal_error"][0]),
        "normal_relative_speed_mps": float(terms["normal_rel_speed"][0]),
        "tangential_relative_speed_mps": float(terms["tangential_rel_speed"][0]),
        "relative_angular_speed_radps": float(terms["relative_ang_vel_norm"][0]),
        "body_deck_angle_rad": float(terms["body_deck_normal_angle"][0]),
        "contact_impulse_ns": float(terms["contact_impulse"][0]),
        "safe_contact": bool(terms["safe_contact"][0]),
        "hard_contact": bool(terms["hard_contact"][0]),
    }


def _advance_policy_step(
    task,
    action: torch.Tensor,
    case_name: str,
    contact_latched: bool,
    previous_controller_reference: torch.Tensor,
    policy_step: int,
) -> tuple[torch.Tensor, torch.Tensor, bool, dict | None, dict, float, torch.Tensor, torch.Tensor, torch.Tensor]:
    task._pre_physics_step(action)
    production_reference = task._attitude_reference_wxyz.clone()
    velocity_reference = task._velocity_attitude_reference_wxyz.clone()
    first_contact = None
    max_reference_rate = 0.0
    last_controller_reference = previous_controller_reference
    last_force_diagnostics: dict = {}

    for physics_substep in range(task.cfg.decimation):
        controller_reference = _controller_reference_for_case(
            case_name,
            production_reference,
            velocity_reference,
            contact_latched,
        )
        reference_rate = float(_quat_rate(last_controller_reference, controller_reference, task.physics_dt)[0])
        max_reference_rate = max(max_reference_rate, reference_rate)
        task._attitude_reference_wxyz.copy_(controller_reference)
        task._apply_action()
        last_force_diagnostics = getattr(task, "_last_controller_diagnostics", {})
        last_controller_reference = controller_reference.clone()
        task.scene.write_data_to_sim()
        task.sim.step(render=False)
        task.scene.update(dt=task.physics_dt)
        terms = task._compute_landing_terms()
        if bool(terms["deck_contact"][0]) and not contact_latched:
            contact_latched = True
            first_contact = _contact_snapshot(task, terms, policy_step, physics_substep)

    task.episode_length_buf += 1
    terminated, time_out = task._get_dones()
    return (
        terminated,
        time_out,
        contact_latched,
        first_contact,
        last_force_diagnostics,
        max_reference_rate,
        last_controller_reference,
        production_reference,
        velocity_reference,
    )


def _controller_snapshot(task) -> dict:
    diagnostics = getattr(task, "_last_controller_diagnostics", {})
    return {
        "acceleration_saturated": bool(diagnostics.get("acceleration_saturated", torch.tensor(False))[0]),
        "tilt_saturated": bool(diagnostics.get("tilt_saturated", torch.tensor(False))[0]),
        "thrust_saturated": bool(diagnostics.get("thrust_saturated", torch.tensor(False))[0]),
        "body_rate_saturated": bool(diagnostics.get("body_rate_saturated", torch.tensor(False))[0]),
        "moment_saturated": bool(diagnostics.get("moment_saturated", torch.tensor(False))[0]),
    }


def _snapshot(
    task,
    case_name: str,
    policy_step: int,
    action: torch.Tensor,
    phase: str,
    production_reference: torch.Tensor,
    velocity_reference: torch.Tensor,
    controller_reference: torch.Tensor,
    attitude_reference_rate: float,
) -> dict:
    terms = task._compute_landing_terms()
    diagnostics = getattr(task, "_last_controller_diagnostics", {})
    f_vel = diagnostics["desired_specific_force_w"]
    f_vel_norm = torch.linalg.norm(f_vel, dim=-1)
    b3_velocity = f_vel / f_vel_norm.unsqueeze(-1).clamp_min(1.0e-9)
    b3_controller_ref = _body_z_world(controller_reference)
    deck_attitude = task._deck_pose_command_w[:, 3:7]
    deck_normal = _body_z_world(deck_attitude)
    f_ref = f_vel_norm.unsqueeze(-1) * b3_controller_ref
    force_vector_mismatch = f_ref - f_vel
    force_direction_conflict = _vector_angle(b3_velocity, b3_controller_ref)
    velocity_deck_conflict = _vector_angle(b3_velocity, deck_normal)
    controller_ref_deck_angle = _vector_angle(b3_controller_ref, deck_normal)
    production_b3 = _body_z_world(production_reference)
    production_hypothetical_conflict = _vector_angle(b3_velocity, production_b3)
    velocity_error = task._velocity_reference_w - task._robot.data.root_lin_vel_w
    row = {
        "case": case_name,
        "policy_step": policy_step,
        "phase": phase,
        "stage_action": float(action[0, 3]),
        "raw_stage": float(task._stage_raw[0]),
        "filtered_stage": float(task._landing_stage[0]),
        "terminal_alpha": float(task._terminal_alpha[0]),
        "q_velocity": _vec_list(velocity_reference[0]),
        "q_production_blend": _vec_list(production_reference[0]),
        "q_controller_ref": _vec_list(controller_reference[0]),
        "deck_attitude": _vec_list(deck_attitude[0]),
        "b3_velocity": _vec_list(b3_velocity[0]),
        "b3_controller_ref": _vec_list(b3_controller_ref[0]),
        "deck_normal": _vec_list(deck_normal[0]),
        "velocity_deck_conflict_angle_rad": float(velocity_deck_conflict[0]),
        "velocity_controller_ref_conflict_angle_rad": float(force_direction_conflict[0]),
        "controller_ref_deck_angle_rad": float(controller_ref_deck_angle[0]),
        "production_hypothetical_conflict_angle_rad": float(production_hypothetical_conflict[0]),
        "attitude_reference_rate_radps": attitude_reference_rate,
        "f_vel": _vec_list(f_vel[0]),
        "f_vel_norm": float(f_vel_norm[0]),
        "f_ref": _vec_list(f_ref[0]),
        "force_direction_conflict_angle_rad": float(force_direction_conflict[0]),
        "force_vector_mismatch_norm": float(torch.linalg.norm(force_vector_mismatch[0])),
        "horizontal_force_mismatch_norm": float(torch.linalg.norm(force_vector_mismatch[0, :2])),
        "vertical_force_mismatch_abs": float(torch.abs(force_vector_mismatch[0, 2])),
        "velocity_reference": _vec_list(task._velocity_reference_w[0]),
        "current_velocity": _vec_list(task._robot.data.root_lin_vel_w[0]),
        "velocity_tracking_error_mps": float(torch.linalg.norm(velocity_error[0])),
        "horizontal_error_m": float(terms["horizontal_error"][0]),
        "surface_clearance_m": float(terms["landing_surface_clearance"][0]),
        "normal_relative_speed_mps": float(terms["normal_rel_speed"][0]),
        "tangential_relative_speed_mps": float(terms["tangential_rel_speed"][0]),
        "relative_angular_speed_radps": float(terms["relative_ang_vel_norm"][0]),
        "body_deck_angle_rad": float(terms["body_deck_normal_angle"][0]),
        "contact_impulse_ns": float(terms["contact_impulse"][0]),
        "deck_contact": bool(terms["deck_contact"][0]),
        "settled_landing": bool(task._landing_success[0]),
        "hard_contact": bool(terms["hard_contact"][0]),
        "deck_miss": bool(terms["deck_miss"][0]),
        "ground_crash": bool(terms["ground_crash"][0]),
        "workspace_crash": bool(terms["workspace_crash"][0]),
        "timeout": False,
    }
    row.update(_controller_snapshot(task))
    row["nan_or_inf"] = not _finite(
        task,
        action,
        (production_reference, velocity_reference, controller_reference, f_vel, f_ref),
    )
    return row


def _ratio(history: list[dict], key: str) -> float:
    return sum(bool(row[key]) for row in history) / len(history) if history else 0.0


def _max(history: list[dict], key: str) -> float:
    return max((float(row[key]) for row in history), default=0.0)


def _mean(history: list[dict], key: str) -> float:
    return sum(float(row[key]) for row in history) / len(history) if history else 0.0


def _mean_where(history: list[dict], key: str, predicate) -> float:
    values = [float(row[key]) for row in history if predicate(row)]
    return sum(values) / len(values) if values else 0.0


def _max_where(history: list[dict], key: str, predicate) -> float:
    values = [float(row[key]) for row in history if predicate(row)]
    return max(values, default=0.0)


def _run_case(env, task, case_name: str, max_policy_steps: int, initial_clearance: float) -> tuple[dict, list[dict]]:
    env.reset(seed=SEED)
    _place_robot_above_contact(task, initial_clearance)
    history: list[dict] = []
    first_contact: dict | None = None
    contact_latched = False
    timeout = False
    previous_controller_reference = task._robot.data.root_quat_w.clone()

    for policy_step in range(max_policy_steps):
        terms_before = task._compute_landing_terms()
        clearance = float(terms_before["landing_surface_clearance"][0])
        action, phase = _scripted_action(task, policy_step, clearance, contact_latched)
        (
            terminated,
            time_out,
            contact_latched,
            new_contact,
            _force_diagnostics,
            attitude_reference_rate,
            previous_controller_reference,
            production_reference,
            velocity_reference,
        ) = _advance_policy_step(
            task,
            action,
            case_name,
            contact_latched,
            previous_controller_reference,
            policy_step,
        )
        controller_reference = previous_controller_reference.clone()
        row = _snapshot(
            task,
            case_name,
            policy_step,
            action,
            phase,
            production_reference,
            velocity_reference,
            controller_reference,
            attitude_reference_rate,
        )
        if new_contact is not None and first_contact is None:
            first_contact = new_contact
        history.append(row)
        if row["settled_landing"] or row["hard_contact"] or row["ground_crash"] or row["workspace_crash"]:
            break
        if bool(terminated[0]) or bool(time_out[0]):
            timeout = bool(time_out[0])
            row["timeout"] = timeout
            break

    controller_steps = max(int(task._episode_controller_step_count[0]), 1)
    controller_saturation = {
        "acceleration": float(task._episode_acceleration_saturated_count[0]) / controller_steps,
        "tilt": float(task._episode_tilt_saturated_count[0]) / controller_steps,
        "thrust": float(task._episode_thrust_saturated_count[0]) / controller_steps,
        "body_rate": float(task._episode_body_rate_saturated_count[0]) / controller_steps,
        "moment": float(task._episode_moment_saturated_count[0]) / controller_steps,
    }
    final = history[-1]
    first_contact_step = first_contact["policy_step"] if first_contact is not None else math.inf
    summary = {
        "case": case_name,
        "task_id": TASK_ID,
        "seed": SEED,
        "diagnostic_oracle": DIAGNOSTIC_ORACLE_LABEL if case_name == "contact_triggered_alignment_oracle" else None,
        "policy_steps": len(history),
        "stage_max": _max(history, "filtered_stage"),
        "terminal_alpha_max": _max(history, "terminal_alpha"),
        "production_hypothetical_conflict_max_rad": _max(history, "production_hypothetical_conflict_angle_rad"),
        "force_conflict_max_rad": _max(history, "force_direction_conflict_angle_rad"),
        "force_mismatch_mean": _mean(history, "force_vector_mismatch_norm"),
        "force_mismatch_max": _max(history, "force_vector_mismatch_norm"),
        "horizontal_force_mismatch_mean": _mean(history, "horizontal_force_mismatch_norm"),
        "horizontal_force_mismatch_max": _max(history, "horizontal_force_mismatch_norm"),
        "vertical_force_mismatch_mean": _mean(history, "vertical_force_mismatch_abs"),
        "vertical_force_mismatch_max": _max(history, "vertical_force_mismatch_abs"),
        "tracking_preterminal_mean": _mean_where(
            history, "velocity_tracking_error_mps", lambda row: float(row["terminal_alpha"]) < 0.5
        ),
        "tracking_terminal_mean": _mean_where(
            history, "velocity_tracking_error_mps", lambda row: float(row["terminal_alpha"]) >= 0.95
        ),
        "tracking_max": _max(history, "velocity_tracking_error_mps"),
        "tracking_before_contact_mean": _mean_where(
            history, "velocity_tracking_error_mps", lambda row: row["policy_step"] < first_contact_step
        ),
        "force_mismatch_before_contact_mean": _mean_where(
            history, "force_vector_mismatch_norm", lambda row: row["policy_step"] < first_contact_step
        ),
        "post_contact_attitude_conflict_max_rad": _max_where(
            history,
            "velocity_controller_ref_conflict_angle_rad",
            lambda row: row["policy_step"] >= first_contact_step,
        ),
        "terminal_xy_m": float(final["horizontal_error_m"]),
        "minimum_surface_clearance_m": min(float(row["surface_clearance_m"]) for row in history),
        "contact": first_contact is not None,
        "first_contact": first_contact,
        "settled": bool(final["settled_landing"]),
        "hard_contact": bool(final["hard_contact"]),
        "deck_miss": bool(final["deck_miss"]),
        "ground_crash": bool(final["ground_crash"]),
        "workspace_crash": bool(final["workspace_crash"]),
        "timeout": timeout,
        "controller_saturation": controller_saturation,
        "nan_or_inf": any(bool(row["nan_or_inf"]) for row in history),
    }
    return summary, history


def _production_reproduces_d4(summary: dict) -> bool:
    return bool(
        summary["stage_max"] >= 0.95
        and summary["terminal_alpha_max"] >= 0.95
        and summary["tracking_terminal_mean"] >= 0.30
        and summary["tracking_max"] >= 0.80
        and summary["terminal_xy_m"] >= 1.0
        and not summary["contact"]
        and summary["workspace_crash"]
        and not summary["nan_or_inf"]
    )


def _classify(production: dict, velocity_only: dict, oracle: dict) -> dict:
    velocity_tracking_stable = velocity_only["tracking_max"] < 0.80 and velocity_only["tracking_terminal_mean"] < 0.30
    if not velocity_tracking_stable:
        outcome = "T3"
        mechanism = "terminal attitude override is not the sole primary cause"
    elif velocity_only["contact"] and oracle["contact"] and oracle["settled"]:
        outcome = "T1"
        mechanism = "pre-contact terminal attitude authority handoff is the primary D4 cause"
    elif velocity_only["contact"] and oracle["contact"] and not oracle["settled"]:
        velocity_safe = bool(velocity_only["first_contact"] and velocity_only["first_contact"]["safe_contact"])
        oracle_safe = bool(oracle["first_contact"] and oracle["first_contact"]["safe_contact"])
        if velocity_safe and oracle_safe and not velocity_only["settled"]:
            outcome = "T4"
            mechanism = "touchdown/contact settling dominates after stable first contact"
        else:
            outcome = "T2"
            mechanism = "pre-contact D4 cause confirmed with a second post-contact attitude/settle bottleneck"
    elif velocity_only["contact"] and not oracle["settled"]:
        outcome = "T2"
        mechanism = "pre-contact D4 cause confirmed but post-contact terminal/contact pipeline remains blocked"
    else:
        outcome = "T3"
        mechanism = "pre-contact velocity-attitude preservation alone does not establish the required contact chain"
    return {
        "causal_diagnosis": outcome,
        "most_likely_mechanism": mechanism,
        "terminal_interface_redesign_justified": outcome in ("T1", "T2", "T4"),
        "production_d4_reproduced": _production_reproduces_d4(production),
    }


def _write_csv(path: Path, rows: list[dict]) -> None:
    fields = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    cfg = QuadcopterShipLandingPx4ContinuousStageEnvCfg()
    cfg.scene.num_envs = 1
    cfg.seed = SEED
    cfg.debug_vis = False
    cfg.strict_deck_motion_consistency = False
    env = gym.make(TASK_ID, cfg=cfg)
    task = env.unwrapped

    production, production_history = _run_case(
        env,
        task,
        "production_full_blend",
        args.max_policy_steps,
        args.initial_clearance,
    )
    (output_dir / "production_full_blend.json").write_text(json.dumps(production, indent=2) + "\n", encoding="utf-8")
    _write_csv(output_dir / "production_timeseries.csv", production_history)

    if not _production_reproduces_d4(production):
        summary = {
            "task_id": TASK_ID,
            "seed": SEED,
            "production_full_blend": production,
            "diagnosis_status": "STOP_DIAGNOSIS_REPRODUCIBILITY",
            "production_d4_reproduced": False,
        }
        (output_dir / "terminal_force_attitude_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps(summary, indent=2))
        env.close()
        app.close()
        return

    velocity_only, velocity_history = _run_case(
        env,
        task,
        "velocity_attitude_only",
        args.max_policy_steps,
        args.initial_clearance,
    )
    oracle, oracle_history = _run_case(
        env,
        task,
        "contact_triggered_alignment_oracle",
        args.max_policy_steps,
        args.initial_clearance,
    )
    (output_dir / "velocity_attitude_only.json").write_text(json.dumps(velocity_only, indent=2) + "\n", encoding="utf-8")
    (output_dir / "contact_triggered_alignment_oracle.json").write_text(json.dumps(oracle, indent=2) + "\n", encoding="utf-8")
    _write_csv(output_dir / "velocity_attitude_only_timeseries.csv", velocity_history)
    _write_csv(output_dir / "contact_triggered_timeseries.csv", oracle_history)

    diagnosis = _classify(production, velocity_only, oracle)
    summary = {
        "task_id": TASK_ID,
        "seed": SEED,
        "production_full_blend": production,
        "velocity_attitude_only": velocity_only,
        "contact_triggered_alignment_oracle": oracle,
        **diagnosis,
    }
    (output_dir / "terminal_force_attitude_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    env.close()
    app.close()


if __name__ == "__main__":
    main()
