#!/usr/bin/env python3
"""Diagnose post-contact deck-relative angular-rate and settle failure with causal oracles."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--output-dir",
    type=Path,
    default=Path(
        "logs/rl_games/quadcopter_ship_landing_px4_continuous_stage/"
        "s7_post_contact_settle_diagnosis"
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
from quadcopter_waypoint.utils.continuous_landing_stage import relative_angular_velocity
from quadcopter_waypoint.utils.physical_deck_attitude_math import (
    axis_angle_from_quat,
    quat_apply,
    quat_apply_inverse,
    quat_conjugate,
    quat_multiply,
)


TASK_ID = "Isaac-Quadcopter-ShipLanding-Px4ContinuousStage-Direct-v0"
SEED = 145
DIAGNOSTIC_ORACLE_LABEL = "DIAGNOSTIC ORACLE ONLY"
NON_DEPLOYABLE_LABEL = "NON-DEPLOYABLE"
CASES = (
    "baseline_contact_triggered_alignment",
    "one_shot_angular_velocity_match_oracle",
    "held_angular_velocity_match_oracle",
)

SAFE_PREDICATE_NAMES = (
    "deck_contact",
    "not_ground_contact",
    "inside_effective_deck",
    "precision_ok",
    "not_hard_contact",
    "normal_speed_ok",
    "tangential_speed_ok",
    "body_deck_angle_ok",
    "relative_angular_speed_ok",
    "upright_ok",
    "penetration_ok",
)
NON_ANGULAR_PREDICATE_NAMES = tuple(name for name in SAFE_PREDICATE_NAMES if name != "relative_angular_speed_ok")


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


def _controller_reference(
    production_reference: torch.Tensor,
    velocity_reference: torch.Tensor,
    contact_latched: bool,
) -> torch.Tensor:
    return velocity_reference if not contact_latched else production_reference


def _safe_predicates(task, terms: dict[str, torch.Tensor]) -> dict[str, bool]:
    predicates = {
        "deck_contact": bool(terms["deck_contact"][0]),
        "not_ground_contact": not bool(terms["ground_contact"][0]),
        "inside_effective_deck": bool(terms["inside_effective_deck"][0]),
        "precision_ok": bool(terms["horizontal_error"][0] < task.cfg.landing_success_radius),
        "not_hard_contact": not bool(terms["hard_contact"][0]),
        "normal_speed_ok": bool(torch.abs(terms["normal_rel_speed"][0]) < task.cfg.safe_contact_normal_speed),
        "tangential_speed_ok": bool(terms["tangential_rel_speed"][0] < task.cfg.safe_contact_tangential_speed),
        "body_deck_angle_ok": bool(terms["body_deck_normal_angle"][0] < task.cfg.safe_contact_body_deck_angle),
        "relative_angular_speed_ok": bool(terms["relative_ang_vel_norm"][0] < task.cfg.safe_contact_ang_vel),
        "upright_ok": bool(terms["upright"][0] > task.cfg.safe_world_upright),
        "penetration_ok": bool(terms["penetration"][0] <= task.cfg.success_max_penetration),
    }
    predicates["safe_contact"] = bool(terms["safe_contact"][0])
    return predicates


def _failed_predicates(predicates: dict[str, bool]) -> list[str]:
    return [name for name in SAFE_PREDICATE_NAMES if not predicates[name]]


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


def _inject_angular_velocity_match(task) -> dict:
    """DIAGNOSTIC ORACLE ONLY; NON-DEPLOYABLE angular-velocity state match."""
    kinematics = task._contact_kinematics()
    omega_robot_w_before = task._robot.data.root_ang_vel_w.clone()
    omega_deck_w = kinematics["deck_ang_vel_w"].clone()
    root_velocity = torch.cat(
        (task._robot.data.root_lin_vel_w.clone(), task._robot.data.root_ang_vel_w.clone()), dim=-1
    )
    root_velocity[:, 3:] = omega_deck_w
    task._robot.write_root_velocity_to_sim(root_velocity)
    omega_robot_w_after = task._robot.data.root_ang_vel_w.clone()
    return {
        "omega_robot_w_before": _vec_list(omega_robot_w_before[0]),
        "omega_deck_w": _vec_list(omega_deck_w[0]),
        "omega_relative_w_before": _vec_list(relative_angular_velocity(omega_robot_w_before, omega_deck_w)[0]),
        "omega_robot_w_after": _vec_list(omega_robot_w_after[0]),
        "omega_relative_w_after": _vec_list(relative_angular_velocity(omega_robot_w_after, omega_deck_w)[0]),
    }


def _first_contact_snapshot(
    task,
    terms: dict[str, torch.Tensor],
    policy_step: int,
    physics_substep: int,
    physics_index: int,
) -> dict:
    predicates = _safe_predicates(task, terms)
    kinematics = task._contact_kinematics()
    omega_robot_w = task._robot.data.root_ang_vel_w
    omega_deck_w = kinematics["deck_ang_vel_w"]
    omega_relative_w = relative_angular_velocity(omega_robot_w, omega_deck_w)
    return {
        "policy_step": policy_step,
        "physics_substep": physics_substep,
        "physics_index": physics_index,
        "first_contact_xy_m": float(terms["horizontal_error"][0]),
        "normal_relative_speed_mps": float(terms["normal_rel_speed"][0]),
        "tangential_relative_speed_mps": float(terms["tangential_rel_speed"][0]),
        "robot_angular_velocity_w": _vec_list(omega_robot_w[0]),
        "deck_angular_velocity_w": _vec_list(omega_deck_w[0]),
        "relative_angular_velocity_w": _vec_list(omega_relative_w[0]),
        "relative_angular_speed_radps": float(torch.linalg.norm(omega_relative_w[0])),
        "body_deck_angle_rad": float(terms["body_deck_normal_angle"][0]),
        "contact_force_n": float(terms["deck_force"][0]),
        "contact_impulse_ns": float(terms["contact_impulse"][0]),
        "penetration_m": float(terms["penetration"][0]),
        "safe_contact": bool(terms["safe_contact"][0]),
        "first_contact_failed_predicates": _failed_predicates(predicates),
        "safe_contact_predicates": predicates,
    }


def _controller_metrics(task) -> dict:
    diagnostics = getattr(task, "_last_controller_diagnostics", {})
    zero_vec = torch.zeros(task.num_envs, 3, device=task.device)
    return {
        "controller_attitude_error": _vec_list(diagnostics.get("attitude_error_b", zero_vec)[0]),
        "body_rate_reference": _vec_list(diagnostics.get("body_rate_reference_b", zero_vec)[0]),
        "requested_moment": _vec_list(diagnostics.get("requested_moment_b", zero_vec)[0]),
        "moment_command": _vec_list(task._moment[0, 0, :]),
        "acceleration_saturated": bool(diagnostics.get("acceleration_saturated", torch.tensor(False, device=task.device))[0]),
        "tilt_saturated": bool(diagnostics.get("tilt_saturated", torch.tensor(False, device=task.device))[0]),
        "thrust_saturated": bool(diagnostics.get("thrust_saturated", torch.tensor(False, device=task.device))[0]),
        "body_rate_saturated": bool(diagnostics.get("body_rate_saturated", torch.tensor(False, device=task.device))[0]),
        "moment_saturated": bool(diagnostics.get("moment_saturated", torch.tensor(False, device=task.device))[0]),
    }


def _snapshot(
    task,
    case_name: str,
    policy_step: int,
    physics_substep: int,
    physics_index: int,
    action: torch.Tensor,
    phase: str,
    production_reference: torch.Tensor,
    velocity_reference: torch.Tensor,
    controller_reference: torch.Tensor,
    attitude_reference_rate: float,
    terms: dict[str, torch.Tensor],
    contact_latched: bool,
    contact_lost: bool,
    contact_regained: bool,
    oracle_intervention: bool,
    running_max_penetration: float,
) -> dict:
    kinematics = task._contact_kinematics()
    predicates = _safe_predicates(task, terms)
    diagnostics = getattr(task, "_last_controller_diagnostics", {})
    zero_vec = torch.zeros(task.num_envs, 3, device=task.device)
    f_vel = diagnostics.get("desired_specific_force_w", zero_vec)
    f_vel_norm = torch.linalg.norm(f_vel, dim=-1)
    b3_velocity = f_vel / f_vel_norm.unsqueeze(-1).clamp_min(1.0e-9)
    b3_production = _body_z_world(production_reference)
    production_attitude_conflict = _vector_angle(b3_velocity, b3_production)
    velocity_error = task._velocity_reference_w - task._robot.data.root_lin_vel_w

    q_robot = task._robot.data.root_quat_w
    q_deck = task._deck.data.root_quat_w
    omega_robot_w = task._robot.data.root_ang_vel_w
    omega_deck_w = kinematics["deck_ang_vel_w"]
    omega_relative_w = relative_angular_velocity(omega_robot_w, omega_deck_w)
    omega_relative_deck = quat_apply_inverse(q_deck, omega_relative_w)
    omega_relative_body = quat_apply_inverse(q_robot, omega_relative_w)

    row = {
        "case": case_name,
        "policy_step": policy_step,
        "physics_substep": physics_substep,
        "physics_index": physics_index,
        "is_policy_end": False,
        "phase": phase,
        "raw_stage": float(task._stage_raw[0]),
        "filtered_stage": float(task._landing_stage[0]),
        "terminal_alpha": float(task._terminal_alpha[0]),
        "relative_velocity_action": _vec_list(action[0, :3]),
        "relative_velocity_reference": _vec_list(task._relative_velocity_ref_d[0]),
        "world_velocity_reference": _vec_list(task._velocity_reference_w[0]),
        "horizontal_error_m": float(terms["horizontal_error"][0]),
        "surface_clearance_m": float(terms["landing_surface_clearance"][0]),
        "robot_linear_velocity_w": _vec_list(task._robot.data.root_lin_vel_w[0]),
        "deck_contact_point_velocity_w": _vec_list(kinematics["surface_velocity_w"][0]),
        "normal_relative_speed_mps": float(terms["normal_rel_speed"][0]),
        "tangential_relative_speed_mps": float(terms["tangential_rel_speed"][0]),
        "q_velocity": _vec_list(velocity_reference[0]),
        "q_production_blend": _vec_list(production_reference[0]),
        "q_controller_ref": _vec_list(controller_reference[0]),
        "q_robot": _vec_list(q_robot[0]),
        "q_deck": _vec_list(q_deck[0]),
        "body_deck_normal_angle_rad": float(terms["body_deck_normal_angle"][0]),
        "production_attitude_conflict_rad": float(production_attitude_conflict[0]),
        "attitude_reference_rate_radps": attitude_reference_rate,
        "robot_angular_velocity_w": _vec_list(omega_robot_w[0]),
        "deck_angular_velocity_w": _vec_list(omega_deck_w[0]),
        "relative_angular_velocity_w": _vec_list(omega_relative_w[0]),
        "relative_angular_velocity_deck": _vec_list(omega_relative_deck[0]),
        "relative_angular_velocity_body": _vec_list(omega_relative_body[0]),
        "relative_angular_speed_radps": float(torch.linalg.norm(omega_relative_w[0])),
        "relative_roll_rate_component": float(omega_relative_deck[0, 0]),
        "relative_pitch_rate_component": float(omega_relative_deck[0, 1]),
        "relative_yaw_rate_component": float(omega_relative_deck[0, 2]),
        **predicates,
        "first_contact_seen": contact_latched,
        "contact_age_steps": int(task._contact_age_steps[0]),
        "settle_hold_steps": int(task._settle_hold_steps[0]),
        "successful_settle": bool(task._successful_settle[0]),
        "contact_lost": contact_lost,
        "contact_regained": contact_regained,
        "oracle_intervention": oracle_intervention,
        "contact_force_n": float(terms["deck_force"][0]),
        "contact_impulse_ns": float(terms["contact_impulse"][0]),
        "penetration_m": float(terms["penetration"][0]),
        "maximum_penetration_m": running_max_penetration,
        "hard_contact": bool(terms["hard_contact"][0]),
        "deck_miss": bool(terms["deck_miss"][0]),
        "ground_crash": bool(terms["ground_crash"][0]),
        "workspace_crash": bool(terms["workspace_crash"][0]),
        "velocity_tracking_error_mps": float(torch.linalg.norm(velocity_error[0])),
    }
    row.update(_controller_metrics(task))
    row["nan_or_inf"] = not _finite(
        task,
        action,
        (production_reference, velocity_reference, controller_reference, omega_relative_w, f_vel),
    )
    return row


def _longest_true_sequence(rows: list[dict], key: str) -> int:
    longest = 0
    current = 0
    for row in rows:
        if bool(row[key]):
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return longest


def _ratio(rows: list[dict], key: str) -> float:
    return sum(bool(row[key]) for row in rows) / len(rows) if rows else 0.0


def _max(rows: list[dict], key: str) -> float:
    return max((float(row[key]) for row in rows), default=0.0)


def _mean(rows: list[dict], key: str) -> float:
    return sum(float(row[key]) for row in rows) / len(rows) if rows else 0.0


def _summarize_case(task, case_name: str, history: list[dict], first_contact: dict | None, intervention: dict | None) -> dict:
    policy_rows = [row for row in history if row["is_policy_end"]]
    post_contact_rows = [row for row in history if row["first_contact_seen"]]
    post_contact_policy_rows = [row for row in policy_rows if row["first_contact_seen"]]
    final = history[-1]
    controller_steps = max(int(task._episode_controller_step_count[0]), 1)
    controller_saturation = {
        "acceleration": float(task._episode_acceleration_saturated_count[0]) / controller_steps,
        "tilt": float(task._episode_tilt_saturated_count[0]) / controller_steps,
        "thrust": float(task._episode_thrust_saturated_count[0]) / controller_steps,
        "body_rate": float(task._episode_body_rate_saturated_count[0]) / controller_steps,
        "moment": float(task._episode_moment_saturated_count[0]) / controller_steps,
    }

    predicate_failure_counts = Counter()
    for row in post_contact_rows:
        for predicate in SAFE_PREDICATE_NAMES:
            if not bool(row[predicate]):
                predicate_failure_counts[predicate] += 1

    summary = {
        "case": case_name,
        "task_id": TASK_ID,
        "seed": SEED,
        "diagnostic_oracle": (
            f"{DIAGNOSTIC_ORACLE_LABEL}; {NON_DEPLOYABLE_LABEL}"
            if case_name != "baseline_contact_triggered_alignment"
            else None
        ),
        "policy_steps": len(policy_rows),
        "physics_substeps": len(history),
        "first_contact": first_contact,
        "contact": first_contact is not None,
        "first_contact_failed_predicates": first_contact["first_contact_failed_predicates"] if first_contact else [],
        "safe_contact_ever": any(bool(row["safe_contact"]) for row in post_contact_rows),
        "fraction_deck_contact": _ratio(post_contact_rows, "deck_contact"),
        "fraction_safe_contact": _ratio(post_contact_rows, "safe_contact"),
        "longest_consecutive_safe_contact_steps": _longest_true_sequence(post_contact_policy_rows, "safe_contact"),
        "maximum_settle_hold_steps": max((int(row["settle_hold_steps"]) for row in policy_rows), default=0),
        "settled": bool(final["successful_settle"]),
        "contact_lost": any(bool(row["contact_lost"]) for row in history),
        "contact_regained": any(bool(row["contact_regained"]) for row in history),
        "contact_retained": first_contact is not None and not any(bool(row["contact_lost"]) for row in history),
        "deck_miss": any(bool(row["deck_miss"]) for row in history),
        "hard_contact": any(bool(row["hard_contact"]) for row in history),
        "ground_crash": any(bool(row["ground_crash"]) for row in history),
        "workspace_crash": any(bool(row["workspace_crash"]) for row in history),
        "controller_saturation": controller_saturation,
        "nan_or_inf": any(bool(row["nan_or_inf"]) for row in history),
        "post_contact_predicate_failure_counts": dict(predicate_failure_counts),
        "relative_angular_speed_post_contact_mean": _mean(post_contact_rows, "relative_angular_speed_radps"),
        "relative_angular_speed_post_contact_max": _max(post_contact_rows, "relative_angular_speed_radps"),
        "intervention": intervention,
    }

    if intervention is not None:
        intervention_index = int(intervention["physics_index"])
        after = [row for row in history if row["physics_index"] >= intervention_index]
        after_regrowth = [row for row in history if row["physics_index"] > intervention_index]
        violation = next(
            (row for row in after_regrowth if float(row["relative_angular_speed_radps"]) >= task.cfg.safe_contact_ang_vel),
            None,
        )
        failed_after = Counter()
        failed_during_contact = Counter()
        for row in after:
            for predicate in NON_ANGULAR_PREDICATE_NAMES:
                if not bool(row[predicate]):
                    failed_after[predicate] += 1
                    if bool(row["deck_contact"]):
                        failed_during_contact[predicate] += 1
        summary.update(
            {
                "pre_intervention_relative_angular_speed_radps": intervention["pre_intervention_relative_angular_speed_radps"],
                "post_intervention_relative_angular_speed_radps": intervention["post_intervention_relative_angular_speed_radps"],
                "relative_angular_speed_regrowth_max_radps": _max(after_regrowth, "relative_angular_speed_radps"),
                "time_until_angular_threshold_violated_again_s": (
                    None
                    if violation is None
                    else (int(violation["physics_index"]) - intervention_index) * task.physics_dt
                ),
                "relative_angular_speed_after_intervention_mean_radps": _mean(after, "relative_angular_speed_radps"),
                "relative_angular_speed_after_intervention_max_radps": _max(after, "relative_angular_speed_radps"),
                "failed_predicates_after_angular_rate_removed": sorted(failed_after),
                "failed_predicate_counts_after_angular_rate_removed": dict(failed_after),
                "failed_nonangular_predicates_during_retained_contact": sorted(failed_during_contact),
                "failed_nonangular_predicate_counts_during_retained_contact": dict(failed_during_contact),
            }
        )
    return summary


def _baseline_reproduced(summary: dict) -> bool:
    first = summary.get("first_contact")
    if not first:
        return False
    return bool(
        first["first_contact_xy_m"] <= 0.08
        and abs(first["normal_relative_speed_mps"]) <= 0.15
        and first["tangential_relative_speed_mps"] <= 0.15
        and 1.6 <= first["relative_angular_speed_radps"] <= 2.5
        and not first["safe_contact"]
        and not summary["settled"]
        and not summary["nan_or_inf"]
    )


def _classify(baseline: dict, one_shot: dict, held: dict) -> dict:
    if one_shot["settled"]:
        return {
            "causal_diagnosis": "U1",
            "most_likely_second_bottleneck": "first-contact relative angular-rate initial condition",
            "first_contact_relative_angular_rate_dominant": "YES",
            "deployable_angular_rate_authority_redesign_justified": "YES",
            "next_minimum_step": "preregister deployable pre-contact angular-rate synchronization design; do not retry S7 yet",
        }

    held_failed_during_contact = held.get("failed_nonangular_predicates_during_retained_contact", [])
    one_shot_regrew = one_shot.get("relative_angular_speed_regrowth_max_radps", 0.0) >= 1.50
    if held["settled"] and one_shot_regrew:
        return {
            "causal_diagnosis": "U2",
            "most_likely_second_bottleneck": "post-contact angular-rate synchronization maintenance",
            "first_contact_relative_angular_rate_dominant": "PARTIAL",
            "deployable_angular_rate_authority_redesign_justified": "YES",
            "next_minimum_step": "preregister deployable angular-rate feedforward / terminal authority allocator design; do not retry S7 yet",
        }
    if held_failed_during_contact:
        return {
            "causal_diagnosis": "U3",
            "most_likely_second_bottleneck": "non-angular safe-contact predicate after angular-rate removal",
            "first_contact_relative_angular_rate_dominant": "NO",
            "deployable_angular_rate_authority_redesign_justified": "NO",
            "next_minimum_step": "diagnose the specific non-angular safe-contact predicate that fails during retained contact",
        }
    return {
        "causal_diagnosis": "U4",
        "most_likely_second_bottleneck": "contact retention / contact physics / settle semantics",
        "first_contact_relative_angular_rate_dominant": "PARTIAL" if baseline["first_contact"] else "NO",
        "deployable_angular_rate_authority_redesign_justified": "NO",
        "next_minimum_step": "diagnose contact retention and settle semantics without tuning physics or thresholds",
    }


def _run_case(env, task, case_name: str, max_policy_steps: int, initial_clearance: float) -> tuple[dict, list[dict]]:
    env.reset(seed=SEED)
    _place_robot_above_contact(task, initial_clearance)
    history: list[dict] = []
    first_contact: dict | None = None
    intervention: dict | None = None
    contact_latched = False
    previous_deck_contact = False
    previous_controller_reference = task._robot.data.root_quat_w.clone()
    physics_index = 0
    running_max_penetration = 0.0
    stop_on_contact_loss = False

    for policy_step in range(max_policy_steps):
        terms_before = task._compute_landing_terms()
        clearance = float(terms_before["landing_surface_clearance"][0])
        action, phase = _scripted_action(task, policy_step, clearance, contact_latched)
        task._pre_physics_step(action)
        production_reference = task._attitude_reference_wxyz.clone()
        velocity_reference = task._velocity_attitude_reference_wxyz.clone()

        for physics_substep in range(task.cfg.decimation):
            controller_reference = _controller_reference(
                production_reference,
                velocity_reference,
                contact_latched,
            )

            if (
                case_name == "held_angular_velocity_match_oracle"
                and contact_latched
                and previous_deck_contact
            ):
                _inject_angular_velocity_match(task)

            attitude_reference_rate = float(
                _quat_rate(previous_controller_reference, controller_reference, task.physics_dt)[0]
            )
            task._attitude_reference_wxyz.copy_(controller_reference)
            task._apply_action()
            previous_controller_reference = controller_reference.clone()
            task.scene.write_data_to_sim()
            task.sim.step(render=False)
            task.scene.update(dt=task.physics_dt)

            terms = task._compute_landing_terms()
            current_deck_contact = bool(terms["deck_contact"][0])
            new_contact = current_deck_contact and not contact_latched
            oracle_intervention = False

            if new_contact:
                first_contact = _first_contact_snapshot(
                    task,
                    terms,
                    policy_step,
                    physics_substep,
                    physics_index,
                )
                contact_latched = True
                if case_name in (
                    "one_shot_angular_velocity_match_oracle",
                    "held_angular_velocity_match_oracle",
                ):
                    intervention_state = _inject_angular_velocity_match(task)
                    terms = task._compute_landing_terms()
                    oracle_intervention = True
                    intervention = {
                        "physics_index": physics_index,
                        "policy_step": policy_step,
                        "physics_substep": physics_substep,
                        "label": DIAGNOSTIC_ORACLE_LABEL,
                        "deployability": NON_DEPLOYABLE_LABEL,
                        "pre_intervention_relative_angular_speed_radps": first_contact["relative_angular_speed_radps"],
                        "post_intervention_relative_angular_speed_radps": float(terms["relative_ang_vel_norm"][0]),
                        "pre_intervention_safe_contact_predicates": first_contact["safe_contact_predicates"],
                        "post_intervention_safe_contact_predicates": _safe_predicates(task, terms),
                        **intervention_state,
                    }
            elif (
                case_name == "held_angular_velocity_match_oracle"
                and contact_latched
                and current_deck_contact
            ):
                _inject_angular_velocity_match(task)
                terms = task._compute_landing_terms()
                oracle_intervention = True

            contact_lost = contact_latched and previous_deck_contact and not current_deck_contact
            contact_regained = contact_latched and (not previous_deck_contact) and current_deck_contact and not new_contact
            running_max_penetration = max(running_max_penetration, float(terms["penetration"][0]))
            row = _snapshot(
                task,
                case_name,
                policy_step,
                physics_substep,
                physics_index,
                action,
                phase,
                production_reference,
                velocity_reference,
                controller_reference,
                attitude_reference_rate,
                terms,
                contact_latched,
                contact_lost,
                contact_regained,
                oracle_intervention,
                running_max_penetration,
            )
            history.append(row)
            previous_deck_contact = current_deck_contact
            physics_index += 1
            if case_name == "held_angular_velocity_match_oracle" and contact_lost:
                stop_on_contact_loss = True
                break

        task.episode_length_buf += 1
        terminated, time_out = task._get_dones()
        if history:
            history[-1]["is_policy_end"] = True
            history[-1]["first_contact_seen"] = bool(task._first_contact_seen[0]) or contact_latched
            history[-1]["contact_age_steps"] = int(task._contact_age_steps[0])
            history[-1]["settle_hold_steps"] = int(task._settle_hold_steps[0])
            history[-1]["successful_settle"] = bool(task._successful_settle[0])

        final = history[-1]
        if stop_on_contact_loss:
            break
        if final["successful_settle"] or final["hard_contact"] or final["ground_crash"] or final["workspace_crash"]:
            break
        if bool(terminated[0]) or bool(time_out[0]):
            break

    summary = _summarize_case(task, case_name, history, first_contact, intervention)
    return summary, history


def _write_csv(path: Path, rows: list[dict]) -> None:
    fields = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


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

    baseline, baseline_history = _run_case(
        env,
        task,
        "baseline_contact_triggered_alignment",
        args.max_policy_steps,
        args.initial_clearance,
    )
    _write_json(output_dir / "baseline_contact_triggered_alignment.json", baseline)
    _write_csv(output_dir / "baseline_timeseries.csv", baseline_history)

    if not _baseline_reproduced(baseline):
        summary = {
            "task_id": TASK_ID,
            "seed": SEED,
            "diagnosis_status": "STOP_DIAGNOSIS_REPRODUCIBILITY",
            "baseline_reproduced": False,
            "baseline_contact_triggered_alignment": baseline,
            "S7": "FAIL",
            "S8": "BLOCKED",
            "S7_retry_allowed": "NO",
        }
        _write_json(output_dir / "safe_contact_predicate_summary.json", {"baseline": baseline})
        _write_json(output_dir / "post_contact_angular_rate_settle_summary.json", summary)
        print(json.dumps(summary, indent=2))
        env.close()
        app.close()
        return

    one_shot, one_shot_history = _run_case(
        env,
        task,
        "one_shot_angular_velocity_match_oracle",
        args.max_policy_steps,
        args.initial_clearance,
    )
    held, held_history = _run_case(
        env,
        task,
        "held_angular_velocity_match_oracle",
        args.max_policy_steps,
        args.initial_clearance,
    )

    _write_json(output_dir / "one_shot_angular_velocity_match_oracle.json", one_shot)
    _write_json(output_dir / "held_angular_velocity_match_oracle.json", held)
    _write_csv(output_dir / "one_shot_angular_velocity_match_timeseries.csv", one_shot_history)
    _write_csv(output_dir / "held_angular_velocity_match_timeseries.csv", held_history)

    predicate_summary = {
        case["case"]: {
            "first_contact_failed_predicates": case["first_contact_failed_predicates"],
            "post_contact_predicate_failure_counts": case["post_contact_predicate_failure_counts"],
            "failed_predicates_after_angular_rate_removed": case.get("failed_predicates_after_angular_rate_removed", []),
            "failed_predicate_counts_after_angular_rate_removed": case.get(
                "failed_predicate_counts_after_angular_rate_removed", {}
            ),
            "fraction_deck_contact": case["fraction_deck_contact"],
            "fraction_safe_contact": case["fraction_safe_contact"],
            "longest_consecutive_safe_contact_steps": case["longest_consecutive_safe_contact_steps"],
            "maximum_settle_hold_steps": case["maximum_settle_hold_steps"],
        }
        for case in (baseline, one_shot, held)
    }
    _write_json(output_dir / "safe_contact_predicate_summary.json", predicate_summary)

    diagnosis = _classify(baseline, one_shot, held)
    summary = {
        "task_id": TASK_ID,
        "seed": SEED,
        "baseline_reproduced": True,
        "baseline_contact_triggered_alignment": baseline,
        "one_shot_angular_velocity_match_oracle": one_shot,
        "held_angular_velocity_match_oracle": held,
        **diagnosis,
        "evidence_chain": [
            "pre-contact velocity authority preserved",
            "physical deck contact",
            "safe-contact predicate attribution",
            "relative angular-rate counterfactual",
            "contact retention",
            "settle outcome",
        ],
        "S7": "FAIL",
        "S8": "BLOCKED",
        "S7_retry_allowed": "NO",
    }
    _write_json(output_dir / "post_contact_angular_rate_settle_summary.json", summary)
    print(json.dumps(summary, indent=2))
    env.close()
    app.close()


if __name__ == "__main__":
    main()
