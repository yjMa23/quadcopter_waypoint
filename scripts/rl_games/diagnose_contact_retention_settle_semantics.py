#!/usr/bin/env python3
"""Diagnose post-touchdown contact retention, sensor geometry, and settle sampling semantics."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--output-dir",
    type=Path,
    default=Path(
        "logs/rl_games/quadcopter_ship_landing_px4_continuous_stage/"
        "s7_contact_retention_diagnosis"
    ),
)
parser.add_argument("--initial-clearance", type=float, default=0.25)
parser.add_argument("--max-policy-steps", type=int, default=300)
parser.add_argument("--post-loss-physics-substeps", type=int, default=8)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym
import torch
from pxr import Usd, UsdGeom, UsdPhysics

import isaaclab_tasks  # noqa: F401
import quadcopter_waypoint.tasks  # noqa: F401
from quadcopter_waypoint.tasks.direct.quadrotor_ship_landing_px4_continuous_stage.quadrotor_ship_landing_px4_continuous_stage_env import (
    QuadcopterShipLandingPx4ContinuousStageEnvCfg,
)
from quadcopter_waypoint.utils.continuous_landing_stage import relative_angular_velocity
from quadcopter_waypoint.utils.physical_deck_attitude_math import quat_apply


TASK_ID = "Isaac-Quadcopter-ShipLanding-Px4ContinuousStage-Direct-v0"
SEED = 145
STARTING_COMMIT = "763fdb0"
DIAGNOSTIC_ORACLE_LABEL = "DIAGNOSTIC ORACLE ONLY"
NON_DEPLOYABLE_LABEL = "NON-DEPLOYABLE"
SHADOW_LABEL = "DIAGNOSTIC ONLY; DOES NOT CHANGE PRODUCTION SUCCESS"
CASE_A = "held_angular_contact_retention"
OPTIONAL_CASE_B_ARTIFACTS = (
    "no_absolute_deck_rewrite_oracle.json",
    "no_absolute_deck_rewrite_timeseries.csv",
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

SENSOR_FIELDS = (
    "force_matrix_w",
    "force_matrix_w_history",
    "net_forces_w",
    "net_forces_w_history",
    "contact_pos_w",
    "friction_forces_w",
    "current_contact_time",
    "last_contact_time",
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


def _vec_list(value: torch.Tensor) -> list[float]:
    return [float(item) for item in value.detach().cpu().reshape(-1).tolist()]


def _scalar(value: torch.Tensor) -> float:
    return float(value.detach().reshape(-1)[0].cpu())


def _bool(value: torch.Tensor) -> bool:
    return bool(value.detach().reshape(-1)[0].cpu())


def _quat_distance(first: torch.Tensor, second: torch.Tensor) -> float:
    dot = torch.abs(torch.sum(first * second, dim=-1)).clamp(0.0, 1.0)
    return float((2.0 * torch.acos(dot))[0])


def _pose_velocity(task) -> tuple[torch.Tensor, torch.Tensor]:
    pose = task._deck.data.root_pose_w.clone()
    velocity = torch.cat(
        (task._deck.data.root_lin_vel_w.clone(), task._deck.data.root_ang_vel_w.clone()), dim=-1
    )
    return pose, velocity


def _state_error(
    pose: torch.Tensor,
    velocity: torch.Tensor,
    command_pose: torch.Tensor,
    command_velocity: torch.Tensor,
) -> dict[str, float]:
    return {
        "position_m": float(torch.linalg.norm(pose[0, :3] - command_pose[0, :3])),
        "orientation_rad": _quat_distance(pose[:, 3:7], command_pose[:, 3:7]),
        "linear_velocity_mps": float(torch.linalg.norm(velocity[0, :3] - command_velocity[0, :3])),
        "angular_velocity_radps": float(torch.linalg.norm(velocity[0, 3:] - command_velocity[0, 3:])),
    }


def _state_jump(
    before_pose: torch.Tensor,
    before_velocity: torch.Tensor,
    after_pose: torch.Tensor,
    after_velocity: torch.Tensor,
) -> dict[str, float]:
    return {
        "position_m": float(torch.linalg.norm(after_pose[0, :3] - before_pose[0, :3])),
        "orientation_rad": _quat_distance(after_pose[:, 3:7], before_pose[:, 3:7]),
        "linear_velocity_mps": float(torch.linalg.norm(after_velocity[0, :3] - before_velocity[0, :3])),
        "angular_velocity_radps": float(torch.linalg.norm(after_velocity[0, 3:] - before_velocity[0, 3:])),
    }


def _sensor_value(sensor, field: str) -> tuple[str, Any]:
    try:
        value = getattr(sensor.data, field)
    except Exception as exc:  # Isaac Lab exposes some properties only with matching sensor options.
        return f"unavailable:{type(exc).__name__}", None
    if value is None:
        return "unavailable", None
    if isinstance(value, torch.Tensor):
        return "available", value.detach().cpu().tolist()
    return "available", value


def _sensor_diagnostics(task) -> dict[str, Any]:
    sensor = task._deck_contact_sensor
    data: dict[str, Any] = {}
    availability: dict[str, str] = {}
    for field in SENSOR_FIELDS:
        status, value = _sensor_value(sensor, field)
        availability[field] = status
        data[field] = value

    force_matrix = getattr(sensor.data, "force_matrix_w", None)
    filtered_force = task._filtered_contact_force(sensor)
    raw_net_force = getattr(sensor.data, "net_forces_w", None)
    data["filtered_contact_force_n"] = _scalar(filtered_force)
    data["force_matrix_w_max_norm_n"] = (
        None
        if force_matrix is None
        else float(
            torch.linalg.norm(force_matrix.reshape(force_matrix.shape[0], -1, 3), dim=-1).amax(dim=1)[0]
        )
    )
    data["raw_net_force_max_norm_n"] = (
        None
        if raw_net_force is None
        else float(torch.linalg.norm(raw_net_force.reshape(raw_net_force.shape[0], -1, 3), dim=-1).amax(dim=1)[0])
    )
    data["contact_force_threshold_n"] = float(task.cfg.contact_force_threshold)
    data["sensor_data_availability"] = availability
    return data


def _inspect_collision_contract(task) -> dict[str, Any]:
    stage = task.sim.stage
    robot_root_path = "/World/envs/env_0/Robot"
    body_path = f"{robot_root_path}/body"
    collision_prims: list[str] = []
    rigid_body_prims: list[str] = []
    collision_bounds_body: dict[str, Any] = {}
    root = stage.GetPrimAtPath(robot_root_path)
    body_prim = stage.GetPrimAtPath(body_path)
    if root.IsValid():
        stack = [root]
        while stack:
            prim = stack.pop()
            path = str(prim.GetPath())
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                collision_prims.append(path)
                if body_prim.IsValid():
                    try:
                        cache = UsdGeom.BBoxCache(
                            Usd.TimeCode.Default(),
                            [UsdGeom.Tokens.default_],
                            useExtentsHint=True,
                        )
                        bounds = cache.ComputeRelativeBound(prim, body_prim).ComputeAlignedRange()
                        minimum = [float(value) for value in bounds.GetMin()]
                        maximum = [float(value) for value in bounds.GetMax()]
                        finite_range = all(
                            math.isfinite(value) and abs(value) < 1.0e6
                            for value in (*minimum, *maximum)
                        ) and all(minimum[index] <= maximum[index] for index in range(3))
                        if finite_range:
                            bottom_offset = max(0.0, -minimum[2])
                            collision_bounds_body[path] = {
                                "status": "available",
                                "prim_type": prim.GetTypeName(),
                                "min_xyz_m": minimum,
                                "max_xyz_m": maximum,
                                "bottom_offset_from_body_origin_m": bottom_offset,
                                "proxy_minus_collision_bottom_offset_m": (
                                    float(task.cfg.robot_landing_surface_offset) - bottom_offset
                                ),
                            }
                        else:
                            collision_bounds_body[path] = {
                                "status": "unavailable_invalid_bbox",
                                "prim_type": prim.GetTypeName(),
                                "note": "USD bounding range is invalid/empty for this loaded collision prim; no collider bottom offset is inferred.",
                            }
                    except Exception as exc:
                        collision_bounds_body[path] = {"status": f"unavailable:{type(exc).__name__}"}
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                rigid_body_prims.append(path)
            stack.extend(prim.GetChildren())
    return {
        "robot_root_prim": robot_root_path,
        "robot_body_prim": body_path,
        "configured_robot_prim_path": str(task.cfg.robot.prim_path),
        "deck_sensor_prim_path": str(task.cfg.deck_contact_sensor.prim_path),
        "filter_prim_paths_expr": list(task.cfg.deck_contact_sensor.filter_prim_paths_expr),
        "robot_landing_surface_offset_m": float(task.cfg.robot_landing_surface_offset),
        "collision_prims_under_robot": sorted(collision_prims),
        "rigid_body_prims_under_robot": sorted(rigid_body_prims),
        "collision_bounds_in_body_frame": collision_bounds_body,
        "proxy_semantics": "robot_landing_surface_offset is an analytic landing proxy, not PhysX collider penetration",
    }


def _safe_predicates(task, terms: dict[str, torch.Tensor]) -> dict[str, bool]:
    predicates = {
        "deck_contact": _bool(terms["deck_contact"]),
        "not_ground_contact": not _bool(terms["ground_contact"]),
        "inside_effective_deck": _bool(terms["inside_effective_deck"]),
        "precision_ok": _scalar(terms["horizontal_error"]) < float(task.cfg.landing_success_radius),
        "not_hard_contact": not _bool(terms["hard_contact"]),
        "normal_speed_ok": abs(_scalar(terms["normal_rel_speed"])) < float(task.cfg.safe_contact_normal_speed),
        "tangential_speed_ok": _scalar(terms["tangential_rel_speed"]) < float(task.cfg.safe_contact_tangential_speed),
        "body_deck_angle_ok": _scalar(terms["body_deck_normal_angle"]) < float(task.cfg.safe_contact_body_deck_angle),
        "relative_angular_speed_ok": _scalar(terms["relative_ang_vel_norm"]) < float(task.cfg.safe_contact_ang_vel),
        "upright_ok": _scalar(terms["upright"]) > float(task.cfg.safe_world_upright),
        "penetration_ok": _scalar(terms["penetration"]) <= float(task.cfg.success_max_penetration),
    }
    return predicates


def _shadow_safe_contact(predicates: dict[str, bool], proxy_contact: bool) -> bool:
    return proxy_contact and all(
        value for name, value in predicates.items() if name != "deck_contact"
    )


def _inject_angular_velocity_match(task) -> dict[str, Any]:
    """DIAGNOSTIC ORACLE ONLY; NON-DEPLOYABLE angular-velocity state match."""
    kinematics = task._contact_kinematics()
    omega_before = task._robot.data.root_ang_vel_w.clone()
    omega_deck = kinematics["deck_ang_vel_w"].clone()
    root_velocity = torch.cat(
        (task._robot.data.root_lin_vel_w.clone(), task._robot.data.root_ang_vel_w.clone()), dim=-1
    )
    root_velocity[:, 3:] = omega_deck
    task._robot.write_root_velocity_to_sim(root_velocity)
    omega_after = task._robot.data.root_ang_vel_w.clone()
    return {
        "label": DIAGNOSTIC_ORACLE_LABEL,
        "deployability": NON_DEPLOYABLE_LABEL,
        "omega_robot_w_before": _vec_list(omega_before[0]),
        "omega_deck_w": _vec_list(omega_deck[0]),
        "omega_relative_w_before": _vec_list(relative_angular_velocity(omega_before, omega_deck)[0]),
        "omega_robot_w_after": _vec_list(omega_after[0]),
        "omega_relative_w_after": _vec_list(relative_angular_velocity(omega_after, omega_deck)[0]),
    }


def _record_policy_boundary(task, policy_step: int, terms_before: dict[str, torch.Tensor]) -> dict[str, Any]:
    before_pose, before_velocity = _pose_velocity(task)
    previous_command_pose = task._deck_pose_command_w.clone()
    previous_command_velocity = task._deck_velocity_command_w.clone()
    error_before = _state_error(before_pose, before_velocity, previous_command_pose, previous_command_velocity)
    return {
        "policy_step": policy_step,
        "deck_contact_before_pre_physics_step": _bool(terms_before["deck_contact"]),
        "safe_contact_before_pre_physics_step": _bool(terms_before["safe_contact"]),
        "deck_pose_before_pre_physics_step": _vec_list(before_pose[0]),
        "deck_velocity_before_pre_physics_step": _vec_list(before_velocity[0]),
        "previous_deck_command_pose": _vec_list(previous_command_pose[0]),
        "previous_deck_command_velocity": _vec_list(previous_command_velocity[0]),
        "deck_position_error_before_write_m": error_before["position_m"],
        "deck_orientation_error_before_write_rad": error_before["orientation_rad"],
        "deck_linear_velocity_error_before_write_mps": error_before["linear_velocity_mps"],
        "deck_angular_velocity_error_before_write_radps": error_before["angular_velocity_radps"],
        "_before_pose_tensor": before_pose,
        "_before_velocity_tensor": before_velocity,
    }


def _finish_policy_boundary(task, boundary: dict[str, Any]) -> None:
    after_pose, after_velocity = _pose_velocity(task)
    new_command_pose = task._deck_pose_command_w.clone()
    new_command_velocity = task._deck_velocity_command_w.clone()
    error_after = _state_error(after_pose, after_velocity, new_command_pose, new_command_velocity)
    before_pose = boundary.pop("_before_pose_tensor")
    before_velocity = boundary.pop("_before_velocity_tensor")
    jump = _state_jump(
        before_pose,
        before_velocity,
        after_pose,
        after_velocity,
    )
    jump_vector = after_pose[0, :3] - before_pose[0, :3]
    deck_normal_after = quat_apply(
        after_pose[:, 3:7],
        torch.tensor([[0.0, 0.0, 1.0]], device=task.device),
    )[0]
    speed_before = float(torch.linalg.norm(before_velocity[0, :3]))
    angular_speed_before = float(torch.linalg.norm(before_velocity[0, 3:]))
    expected_one_substep_translation = speed_before * float(task.physics_dt)
    expected_one_substep_rotation = angular_speed_before * float(task.physics_dt)
    boundary.update(
        {
            "deck_pose_after_absolute_state_write": _vec_list(after_pose[0]),
            "deck_velocity_after_absolute_state_write": _vec_list(after_velocity[0]),
            "new_deck_command_pose": _vec_list(new_command_pose[0]),
            "new_deck_command_velocity": _vec_list(new_command_velocity[0]),
            "deck_position_error_after_write_m": error_after["position_m"],
            "deck_orientation_error_after_write_rad": error_after["orientation_rad"],
            "deck_linear_velocity_error_after_write_mps": error_after["linear_velocity_mps"],
            "deck_angular_velocity_error_after_write_radps": error_after["angular_velocity_radps"],
            "deck_position_jump_m": jump["position_m"],
            "deck_position_jump_vector_w": _vec_list(jump_vector),
            "deck_position_jump_normal_component_m": float(torch.dot(jump_vector, deck_normal_after)),
            "deck_orientation_jump_rad": jump["orientation_rad"],
            "deck_linear_velocity_jump_mps": jump["linear_velocity_mps"],
            "deck_angular_velocity_jump_radps": jump["angular_velocity_radps"],
            "expected_continuous_translation_per_physics_substep_m": expected_one_substep_translation,
            "expected_continuous_rotation_per_physics_substep_rad": expected_one_substep_rotation,
            "position_jump_to_expected_substep_ratio": (
                jump["position_m"] / max(expected_one_substep_translation, 1.0e-9)
            ),
            "orientation_jump_to_expected_substep_ratio": (
                jump["orientation_rad"] / max(expected_one_substep_rotation, 1.0e-9)
            ),
            "realized_pose_still_equals_previous_command_before_write": (
                boundary["deck_position_error_before_write_m"] < 1.0e-7
                and boundary["deck_orientation_error_before_write_rad"] < 1.0e-7
            ),
            "absolute_deck_state_write_executed": True,
        }
    )


def _snapshot(
    task,
    policy_step: int,
    physics_substep: int,
    physics_index: int,
    phase: str,
    action: torch.Tensor,
    terms: dict[str, torch.Tensor],
    boundary: dict[str, Any],
    contact_latched: bool,
    contact_lost: bool,
    oracle_active: bool,
    shadow_safe_contact_steps: int,
    previous_clearance: float | None,
    previous_policy_step: int | None,
) -> dict[str, Any]:
    kinematics = task._contact_kinematics()
    predicates = _safe_predicates(task, terms)
    clearance = _scalar(terms["landing_surface_clearance"])
    penetration_proxy = max(-clearance, 0.0)
    proxy_contact = penetration_proxy > 0.0
    shadow_safe = _shadow_safe_contact(predicates, proxy_contact)
    clearance_rate = None if previous_clearance is None else (clearance - previous_clearance) / float(task.physics_dt)
    consistency_error = (
        None
        if clearance_rate is None
        else abs(clearance_rate - _scalar(terms["normal_rel_speed"]))
    )
    crossed_policy_boundary = previous_policy_step is not None and previous_policy_step != policy_step
    sensor = _sensor_diagnostics(task)
    row = {
        "case": CASE_A,
        "policy_step": policy_step,
        "physics_substep": physics_substep,
        "physics_index": physics_index,
        "phase": phase,
        "is_policy_end": False,
        "is_first_physics_step_after_absolute_write": physics_substep == 0,
        "clearance_fd_crossed_policy_boundary": crossed_policy_boundary,
        "relative_velocity_action": _vec_list(action[0]),
        "robot_root_position_w": _vec_list(task._robot.data.root_pos_w[0]),
        "robot_attitude_wxyz": _vec_list(task._robot.data.root_quat_w[0]),
        "robot_linear_velocity_w": _vec_list(task._robot.data.root_lin_vel_w[0]),
        "robot_angular_velocity_w": _vec_list(task._robot.data.root_ang_vel_w[0]),
        "robot_bottom_point_w": _vec_list(kinematics["robot_bottom_point_w"][0]),
        "deck_pose_w": _vec_list(task._deck.data.root_pose_w[0]),
        "deck_velocity_w": _vec_list(
            torch.cat((task._deck.data.root_lin_vel_w[0], task._deck.data.root_ang_vel_w[0]), dim=-1)
        ),
        "deck_normal_w": _vec_list(kinematics["deck_normal_w"][0]),
        "surface_point_w": _vec_list(kinematics["surface_point_w"][0]),
        "bottom_point_deck": _vec_list(kinematics["bottom_point_deck"][0]),
        "surface_clearance_m": clearance,
        "penetration_proxy_m": penetration_proxy,
        "clearance_rate_fd_mps": clearance_rate,
        "normal_relative_speed_mps": _scalar(terms["normal_rel_speed"]),
        "tangential_relative_speed_mps": _scalar(terms["tangential_rel_speed"]),
        "clearance_rate_consistency_error_mps": consistency_error,
        "clearance_rate_kinematic_comparison_valid": not crossed_policy_boundary,
        "clearance_rate_comparison_note": (
            "cross-policy finite difference includes the absolute deck pose rewrite"
            if crossed_policy_boundary
            else "same-policy finite difference; direct kinematic comparison is meaningful"
        ),
        "relative_angular_speed_radps": _scalar(terms["relative_ang_vel_norm"]),
        "physical_deck_contact": _bool(terms["deck_contact"]),
        "proxy_contact": proxy_contact,
        "shadow_safe_contact": shadow_safe,
        "production_safe_contact": _bool(terms["safe_contact"]),
        "safe_contact_predicates": predicates,
        "contact_latched": contact_latched,
        "contact_lost": contact_lost,
        "oracle_active": oracle_active,
        "shadow_safe_contact_steps": shadow_safe_contact_steps,
        "shadow_settle_equivalent_reached": False,
        "production_settle_hold_steps": int(task._settle_hold_steps.detach().cpu().item()),
        "production_successful_settle": bool(task._successful_settle.detach().cpu().item()),
        "filtered_contact_force_n": sensor["filtered_contact_force_n"],
        "raw_net_force_max_norm_n": sensor["raw_net_force_max_norm_n"],
        "force_matrix_w_max_norm_n": sensor["force_matrix_w_max_norm_n"],
        "contact_force_threshold_n": sensor["contact_force_threshold_n"],
        "force_matrix_w": sensor["force_matrix_w"],
        "force_matrix_w_history": sensor["force_matrix_w_history"],
        "net_forces_w": sensor["net_forces_w"],
        "net_forces_w_history": sensor["net_forces_w_history"],
        "contact_pos_w": sensor["contact_pos_w"],
        "friction_forces_w": sensor["friction_forces_w"],
        "current_contact_time": sensor["current_contact_time"],
        "last_contact_time": sensor["last_contact_time"],
        "sensor_data_availability": sensor["sensor_data_availability"],
        "deck_position_error_before_write_m": boundary["deck_position_error_before_write_m"],
        "deck_orientation_error_before_write_rad": boundary["deck_orientation_error_before_write_rad"],
        "deck_linear_velocity_error_before_write_mps": boundary["deck_linear_velocity_error_before_write_mps"],
        "deck_angular_velocity_error_before_write_radps": boundary["deck_angular_velocity_error_before_write_radps"],
        "deck_position_jump_m": boundary["deck_position_jump_m"],
        "deck_position_jump_normal_component_m": boundary["deck_position_jump_normal_component_m"],
        "deck_orientation_jump_rad": boundary["deck_orientation_jump_rad"],
        "position_jump_to_expected_substep_ratio": boundary["position_jump_to_expected_substep_ratio"],
        "orientation_jump_to_expected_substep_ratio": boundary["orientation_jump_to_expected_substep_ratio"],
        "deck_linear_velocity_jump_mps": boundary["deck_linear_velocity_jump_mps"],
        "deck_angular_velocity_jump_radps": boundary["deck_angular_velocity_jump_radps"],
    }
    return row


def _longest_true_sequence(rows: list[dict[str, Any]], key: str) -> int:
    longest = 0
    current = 0
    for row in rows:
        if bool(row[key]):
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return longest


def _first_loss_after_contact(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    seen = False
    for row in rows:
        if row["physical_deck_contact"]:
            seen = True
        elif seen:
            return row
    return None


def _previous_row(rows: list[dict[str, Any]], row: dict[str, Any] | None) -> dict[str, Any] | None:
    if row is None:
        return None
    index = rows.index(row)
    return rows[index - 1] if index > 0 else None


def _next_row(rows: list[dict[str, Any]], row: dict[str, Any] | None) -> dict[str, Any] | None:
    if row is None:
        return None
    index = rows.index(row)
    return rows[index + 1] if index + 1 < len(rows) else None


def _contact_sequence_from_first(rows: list[dict[str, Any]], first_index: int) -> int:
    count = 0
    for row in rows[first_index:]:
        if not row["physical_deck_contact"]:
            break
        count += 1
    return count


def _compact_row(row: dict[str, Any] | None) -> dict[str, Any] | None:
    if row is None:
        return None
    keys = (
        "policy_step",
        "physics_substep",
        "physics_index",
        "physical_deck_contact",
        "proxy_contact",
        "production_safe_contact",
        "shadow_safe_contact",
        "filtered_contact_force_n",
        "raw_net_force_max_norm_n",
        "force_matrix_w_max_norm_n",
        "surface_clearance_m",
        "penetration_proxy_m",
        "clearance_rate_fd_mps",
        "normal_relative_speed_mps",
        "tangential_relative_speed_mps",
        "clearance_rate_consistency_error_mps",
        "clearance_rate_kinematic_comparison_valid",
        "clearance_rate_comparison_note",
        "relative_angular_speed_radps",
        "deck_position_error_before_write_m",
        "deck_orientation_error_before_write_rad",
        "deck_linear_velocity_error_before_write_mps",
        "deck_angular_velocity_error_before_write_radps",
        "deck_position_jump_m",
        "deck_position_jump_normal_component_m",
        "deck_orientation_jump_rad",
        "position_jump_to_expected_substep_ratio",
        "orientation_jump_to_expected_substep_ratio",
        "deck_linear_velocity_jump_mps",
        "deck_angular_velocity_jump_radps",
    )
    return {key: row.get(key) for key in keys}


def _classify(
    task,
    rows: list[dict[str, Any]],
    loss: dict[str, Any] | None,
    boundary_by_step: dict[int, dict[str, Any]],
    production_max_settle: int,
) -> dict[str, Any]:
    required_physics_steps = int(task.cfg.settle_hold_steps) * int(task.cfg.decimation)
    longest_physical = _longest_true_sequence(rows, "physical_deck_contact")
    longest_safe = _longest_true_sequence(rows, "production_safe_contact")
    longest_shadow = _longest_true_sequence(rows, "shadow_safe_contact")

    if longest_safe >= required_physics_steps and production_max_settle < int(task.cfg.settle_hold_steps):
        return {
            "causal_diagnosis": "V4",
            "most_likely_current_bottleneck": "settle temporal sampling / bookkeeping semantics",
            "production_contact_geometry_semantics_implicated": "NO",
            "moving_deck_absolute_state_update_implicated": "NO",
            "next_minimum_step": "preregister settle bookkeeping semantics correction without reducing settle_hold_steps",
        }

    if loss is not None:
        loss_boundary = boundary_by_step[int(loss["policy_step"])]
        first_after_write = int(loss["physics_substep"]) == 0
        discontinuity_large = (
            float(loss_boundary["position_jump_to_expected_substep_ratio"]) > 2.0
            or float(loss_boundary["orientation_jump_to_expected_substep_ratio"]) > 2.0
        )
        if first_after_write and discontinuity_large:
            return {
                "causal_diagnosis": "V2",
                "most_likely_current_bottleneck": "25 Hz absolute moving-deck pose rewrite / contact-manifold continuity",
                "production_contact_geometry_semantics_implicated": "INCONCLUSIVE",
                "moving_deck_absolute_state_update_implicated": "YES",
                "next_minimum_step": "preregister physically consistent moving-deck update semantics; do not tune friction or PhysX",
            }

        proxy_contact = bool(loss["proxy_contact"])
        nonseparating = float(loss["normal_relative_speed_mps"]) <= 0.0
        raw_force = loss.get("raw_net_force_max_norm_n")
        filtered_force = float(loss["filtered_contact_force_n"])
        raw_disappeared = raw_force is None or float(raw_force) <= float(task.cfg.contact_force_threshold)
        if proxy_contact and nonseparating and filtered_force <= float(task.cfg.contact_force_threshold) and raw_disappeared:
            return {
                "causal_diagnosis": "V1",
                "most_likely_current_bottleneck": "physical-contact sensor / collider / landing-geometry contract mismatch",
                "production_contact_geometry_semantics_implicated": "YES",
                "moving_deck_absolute_state_update_implicated": "INCONCLUSIVE" if first_after_write else "NO",
                "next_minimum_step": "validate physical collider/contact-pair geometry contract against the 0.035 m landing proxy; do not tune physics",
            }

        clearance_rate = loss.get("clearance_rate_fd_mps")
        consistency = loss.get("clearance_rate_consistency_error_mps")
        separating = float(loss["normal_relative_speed_mps"]) > 0.0
        proxy_separated = not proxy_contact
        kinematics_consistent = consistency is not None and float(consistency) < 0.10
        if proxy_separated and separating and clearance_rate is not None and float(clearance_rate) > 0.0 and kinematics_consistent:
            return {
                "causal_diagnosis": "V3",
                "most_likely_current_bottleneck": "real post-contact translational separation / seating state",
                "production_contact_geometry_semantics_implicated": "NO",
                "moving_deck_absolute_state_update_implicated": "NO" if not first_after_write else "INCONCLUSIVE",
                "next_minimum_step": "preregister post-contact translational/reference authority diagnosis without gain tuning",
            }

    return {
        "causal_diagnosis": "V1",
        "most_likely_current_bottleneck": "contact sensor / collider / landing geometry semantics remain the closest supported layer",
        "production_contact_geometry_semantics_implicated": "INCONCLUSIVE",
        "moving_deck_absolute_state_update_implicated": "INCONCLUSIVE",
        "next_minimum_step": "inspect the physical collider/contact-pair geometry contract before any controller or physics tuning",
        "classification_note": "evidence did not uniquely satisfy V2/V3/V4; V1 is retained as the conservative contact-semantics attribution",
        "longest_shadow_safe_steps": longest_shadow,
        "longest_physical_contact_steps": longest_physical,
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fields = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _run_case_a(env, task, max_policy_steps: int, initial_clearance: float, post_loss_substeps: int):
    env.reset(seed=SEED)
    _place_robot_above_contact(task, initial_clearance)

    rows: list[dict[str, Any]] = []
    boundaries: list[dict[str, Any]] = []
    boundary_by_step: dict[int, dict[str, Any]] = {}
    contact_latched = False
    previous_deck_contact = False
    oracle_stopped_after_loss = False
    first_contact_before_oracle: dict[str, Any] | None = None
    first_contact_oracle: dict[str, Any] | None = None
    first_contact_row_index: int | None = None
    loss_row_index: int | None = None
    post_loss_samples = 0
    physics_index = 0
    previous_clearance: float | None = None
    previous_policy_step: int | None = None
    shadow_safe_contact_steps = 0
    max_shadow_safe_contact_steps = 0
    production_max_settle = 0

    for policy_step in range(max_policy_steps):
        terms_before = task._compute_landing_terms()
        boundary = _record_policy_boundary(task, policy_step, terms_before)
        clearance = _scalar(terms_before["landing_surface_clearance"])
        action, phase = _scripted_action(task, policy_step, clearance, contact_latched)
        task._pre_physics_step(action)
        _finish_policy_boundary(task, boundary)
        boundaries.append(boundary)
        boundary_by_step[policy_step] = boundary
        production_reference = task._attitude_reference_wxyz.clone()
        velocity_reference = task._velocity_attitude_reference_wxyz.clone()

        for physics_substep in range(task.cfg.decimation):
            controller_reference = velocity_reference if not contact_latched else production_reference
            oracle_active = False
            if contact_latched and previous_deck_contact and not oracle_stopped_after_loss:
                _inject_angular_velocity_match(task)
                oracle_active = True

            task._attitude_reference_wxyz.copy_(controller_reference)
            task._apply_action()
            task.scene.write_data_to_sim()
            task.sim.step(render=False)
            task.scene.update(dt=task.physics_dt)

            terms = task._compute_landing_terms()
            current_deck_contact = _bool(terms["deck_contact"])
            new_contact = current_deck_contact and not contact_latched
            if new_contact:
                predicates_before = _safe_predicates(task, terms)
                first_contact_before_oracle = {
                    "policy_step": policy_step,
                    "physics_substep": physics_substep,
                    "physics_index": physics_index,
                    "first_contact_xy_m": _scalar(terms["horizontal_error"]),
                    "normal_relative_speed_mps": _scalar(terms["normal_rel_speed"]),
                    "tangential_relative_speed_mps": _scalar(terms["tangential_rel_speed"]),
                    "relative_angular_speed_radps": _scalar(terms["relative_ang_vel_norm"]),
                    "body_deck_angle_rad": _scalar(terms["body_deck_normal_angle"]),
                    "surface_clearance_m": _scalar(terms["landing_surface_clearance"]),
                    "filtered_contact_force_n": _scalar(terms["deck_force"]),
                    "safe_contact_before_oracle": _bool(terms["safe_contact"]),
                    "failed_predicates_before_oracle": [
                        name for name, value in predicates_before.items() if not value
                    ],
                }
                first_contact_oracle = _inject_angular_velocity_match(task)
                oracle_active = True
                terms = task._compute_landing_terms()
                first_contact_oracle["relative_angular_speed_after_oracle_radps"] = _scalar(
                    terms["relative_ang_vel_norm"]
                )
                first_contact_oracle["safe_contact_after_oracle"] = _bool(terms["safe_contact"])
                first_contact_oracle["predicates_after_oracle"] = _safe_predicates(task, terms)
                contact_latched = True
                first_contact_row_index = len(rows)
                shadow_safe_contact_steps = 0
                max_shadow_safe_contact_steps = 0
                current_deck_contact = _bool(terms["deck_contact"])

            contact_lost = contact_latched and previous_deck_contact and not current_deck_contact
            if contact_lost and loss_row_index is None:
                loss_row_index = len(rows)
                oracle_stopped_after_loss = True

            predicates = _safe_predicates(task, terms)
            clearance_now = _scalar(terms["landing_surface_clearance"])
            proxy_contact_now = max(-clearance_now, 0.0) > 0.0
            shadow_safe_now = _shadow_safe_contact(predicates, proxy_contact_now)
            if shadow_safe_now:
                shadow_safe_contact_steps += 1
                max_shadow_safe_contact_steps = max(max_shadow_safe_contact_steps, shadow_safe_contact_steps)
            else:
                shadow_safe_contact_steps = 0

            row = _snapshot(
                task,
                policy_step,
                physics_substep,
                physics_index,
                phase,
                action,
                terms,
                boundary,
                contact_latched,
                contact_lost,
                oracle_active,
                shadow_safe_contact_steps,
                previous_clearance,
                previous_policy_step,
            )
            required_shadow_steps = int(task.cfg.settle_hold_steps) * int(task.cfg.decimation)
            row["shadow_settle_equivalent_reached"] = max_shadow_safe_contact_steps >= required_shadow_steps
            rows.append(row)
            previous_deck_contact = current_deck_contact
            previous_clearance = clearance_now
            previous_policy_step = policy_step
            physics_index += 1

            if loss_row_index is not None:
                post_loss_samples += 1

        task.episode_length_buf += 1
        terminated, time_out = task._get_dones()
        production_max_settle = max(
            production_max_settle,
            int(task._settle_hold_steps.detach().cpu().item()),
        )
        if rows:
            rows[-1]["is_policy_end"] = True
            rows[-1]["production_settle_hold_steps"] = int(task._settle_hold_steps.detach().cpu().item())
            rows[-1]["production_successful_settle"] = bool(task._successful_settle.detach().cpu().item())

        if loss_row_index is not None and post_loss_samples >= post_loss_substeps:
            break
        if bool(task._successful_settle.detach().cpu().item()):
            break
        if _bool(terminated) or _bool(time_out):
            break

    first_loss = _first_loss_after_contact(rows)
    first_contact = rows[first_contact_row_index] if first_contact_row_index is not None else None
    before_loss = _previous_row(rows, first_loss)
    after_loss = _next_row(rows, first_loss)
    return {
        "rows": rows,
        "boundaries": boundaries,
        "boundary_by_step": boundary_by_step,
        "first_contact_row": first_contact,
        "first_contact_before_oracle": first_contact_before_oracle,
        "first_contact_oracle": first_contact_oracle,
        "first_loss_row": first_loss,
        "before_loss_row": before_loss,
        "after_loss_row": after_loss,
        "production_max_settle": production_max_settle,
        "max_shadow_safe_contact_steps": max_shadow_safe_contact_steps,
    }


def _reproduced(task, result: dict[str, Any]) -> bool:
    first = result["first_contact_before_oracle"]
    oracle = result["first_contact_oracle"]
    loss = result["first_loss_row"]
    if first is None or oracle is None or loss is None:
        return False
    return bool(
        abs(int(first["policy_step"]) - 144) <= 1
        and int(first["physics_substep"]) == 3
        and abs(float(first["first_contact_xy_m"]) - 0.034619) <= 0.01
        and 1.6 <= float(first["relative_angular_speed_radps"]) <= 2.5
        and float(oracle["relative_angular_speed_after_oracle_radps"]) <= 0.05
        and bool(oracle["safe_contact_after_oracle"])
        and int(result["production_max_settle"]) == 1
        and not bool(task._successful_settle.detach().cpu().item())
    )


def main() -> None:
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    cfg = QuadcopterShipLandingPx4ContinuousStageEnvCfg()
    cfg.scene.num_envs = 1
    cfg.seed = SEED
    cfg.debug_vis = False
    env = gym.make(TASK_ID, cfg=cfg)
    task = env.unwrapped

    collision_contract = _inspect_collision_contract(task)
    result = _run_case_a(
        env,
        task,
        args.max_policy_steps,
        args.initial_clearance,
        args.post_loss_physics_substeps,
    )
    rows = result["rows"]
    boundaries = result["boundaries"]
    first = result["first_contact_before_oracle"]
    first_row = result["first_contact_row"]
    loss = result["first_loss_row"]
    before_loss = result["before_loss_row"]
    after_loss = result["after_loss_row"]
    reproduced = _reproduced(task, result)

    _write_csv(output_dir / "held_angular_contact_retention_timeseries.csv", rows)

    if first_row is not None:
        first_index = rows.index(first_row)
        post_contact_rows = rows[first_index:]
        contact_lifetime_steps = _contact_sequence_from_first(rows, first_index)
    else:
        post_contact_rows = []
        contact_lifetime_steps = 0
    contact_lifetime_s = contact_lifetime_steps * float(task.physics_dt)
    policy_boundaries_crossed = (
        0
        if first is None or loss is None
        else max(0, int(loss["policy_step"]) - int(first["policy_step"]))
    )

    angular_rows = [
        row
        for row in rows
        if row["contact_latched"] and row["physics_index"] >= (first["physics_index"] if first else 0)
        and row["physics_index"] <= (loss["physics_index"] if loss else row["physics_index"])
    ]
    held_angular_mean = (
        sum(float(row["relative_angular_speed_radps"]) for row in angular_rows) / len(angular_rows)
        if angular_rows
        else None
    )
    held_angular_max = (
        max(float(row["relative_angular_speed_radps"]) for row in angular_rows)
        if angular_rows
        else None
    )

    loss_at_first_after_boundary = loss is not None and int(loss["physics_substep"]) == 0
    loss_boundary = result["boundary_by_step"].get(int(loss["policy_step"])) if loss is not None else None
    chronology = {
        "deck_kinematic_enabled": bool(task.cfg.deck.spawn.rigid_props.kinematic_enabled),
        "deck_update_observation": (
            "realized deck pose remains equal to the previous absolute command across the 4 physics substeps, "
            "then advances at the next 25 Hz absolute-state write despite a nonzero reported root velocity"
        ),
        "first_contact_policy_substep": None if first is None else [first["policy_step"], first["physics_substep"]],
        "contact_loss_policy_substep": None if loss is None else [loss["policy_step"], loss["physics_substep"]],
        "lost_at_first_physics_step_after_policy_boundary": bool(loss_at_first_after_boundary),
        "aligned_with_update_pad_motion": "YES" if loss_at_first_after_boundary else ("NO" if loss is not None else "INCONCLUSIVE"),
        "aligned_with_write_absolute_deck_state": "YES" if loss_at_first_after_boundary else ("NO" if loss is not None else "INCONCLUSIVE"),
        "loss_boundary": loss_boundary,
        "policy_boundaries": boundaries,
    }
    _write_json(output_dir / "policy_boundary_deck_update.json", chronology)

    longest_physical = _longest_true_sequence(post_contact_rows, "physical_deck_contact")
    longest_safe = _longest_true_sequence(post_contact_rows, "production_safe_contact")
    longest_proxy = _longest_true_sequence(post_contact_rows, "proxy_contact")
    longest_shadow = _longest_true_sequence(post_contact_rows, "shadow_safe_contact")
    required_shadow_steps = int(task.cfg.settle_hold_steps) * int(task.cfg.decimation)
    physical_rows_after_contact = [row for row in rows if row["contact_latched"]]
    physical_fraction = (
        sum(bool(row["physical_deck_contact"]) for row in physical_rows_after_contact) / len(physical_rows_after_contact)
        if physical_rows_after_contact
        else 0.0
    )
    proxy_fraction = (
        sum(bool(row["proxy_contact"]) for row in physical_rows_after_contact) / len(physical_rows_after_contact)
        if physical_rows_after_contact
        else 0.0
    )

    sensor_geometry_summary = {
        "contact_sensor_contract": {
            "deck_sensor_prim_path": str(task.cfg.deck_contact_sensor.prim_path),
            "filter_prim_paths_expr": list(task.cfg.deck_contact_sensor.filter_prim_paths_expr),
            "contact_force_threshold_n": float(task.cfg.contact_force_threshold),
            "filter_semantics": "filtered_contact_force=max(norm(force_matrix_w)); production deck_contact compares this to threshold",
        },
        "collision_geometry_contract": collision_contract,
        "at_first_contact_after_oracle": _compact_row(first_row),
        "immediately_before_contact_loss": _compact_row(before_loss),
        "at_contact_loss": _compact_row(loss),
        "immediately_after_contact_loss": _compact_row(after_loss),
        "physical_contact_fraction_after_first_contact": physical_fraction,
        "proxy_contact_fraction_after_first_contact": proxy_fraction,
        "longest_physical_contact_sequence_steps": longest_physical,
        "longest_proxy_contact_sequence_steps": longest_proxy,
        "proxy_contact_after_physical_contact_loss": None if loss is None else bool(loss["proxy_contact"]),
        "sensor_data_availability": None if loss is None else loss["sensor_data_availability"],
        "proxy_warning": "proxy_contact != physical contact; negative surface clearance is not asserted to be actual collider penetration",
    }
    _write_json(output_dir / "contact_sensor_geometry_summary.json", sensor_geometry_summary)

    settle_summary = {
        "label": SHADOW_LABEL,
        "policy_dt_s": float(task.step_dt),
        "physics_dt_s": float(task.physics_dt),
        "settle_hold_steps": int(task.cfg.settle_hold_steps),
        "required_interval_s": float(task.cfg.settle_hold_steps) * float(task.step_dt),
        "required_equivalent_physics_steps": required_shadow_steps,
        "longest_100hz_physical_contact_steps": longest_physical,
        "longest_100hz_physical_contact_s": longest_physical * float(task.physics_dt),
        "longest_100hz_safe_contact_steps": longest_safe,
        "longest_100hz_safe_contact_s": longest_safe * float(task.physics_dt),
        "production_max_settle_hold_steps": int(result["production_max_settle"]),
        "shadow_geometry_safe_steps": longest_shadow,
        "shadow_geometry_safe_duration_s": longest_shadow * float(task.physics_dt),
        "shadow_settle_equivalent_reached": longest_shadow >= required_shadow_steps,
        "physics_safe_settle_equivalent_reached": longest_safe >= required_shadow_steps,
        "policy_boundaries_crossed_while_initial_contact_retained": policy_boundaries_crossed,
    }
    _write_json(output_dir / "settle_temporal_attribution.json", settle_summary)

    held_summary = {
        "case": CASE_A,
        "task_id": TASK_ID,
        "seed": SEED,
        "starting_commit": STARTING_COMMIT,
        "diagnostic_oracle": f"{DIAGNOSTIC_ORACLE_LABEL}; {NON_DEPLOYABLE_LABEL}",
        "reproduced_u4": reproduced,
        "first_contact_before_oracle": first,
        "first_contact_oracle": result["first_contact_oracle"],
        "contact_loss": _compact_row(loss),
        "held_relative_angular_speed_mean_radps": held_angular_mean,
        "held_relative_angular_speed_max_radps": held_angular_max,
        "maximum_settle_hold_steps": int(result["production_max_settle"]),
        "settled": bool(task._successful_settle.detach().cpu().item()),
        "contact_lifetime_physics_steps": contact_lifetime_steps,
        "contact_lifetime_s": contact_lifetime_s,
        "policy_boundaries_crossed": policy_boundaries_crossed,
    }
    _write_json(output_dir / "held_angular_contact_retention.json", held_summary)

    if not reproduced:
        summary = {
            "task_id": TASK_ID,
            "seed": SEED,
            "starting_commit": STARTING_COMMIT,
            "diagnosis_status": "STOP_DIAGNOSIS_REPRODUCIBILITY",
            "u4_reproduction": held_summary,
            "S7": "FAIL",
            "S8": "BLOCKED",
            "S7_retry_allowed": "NO",
        }
        _write_json(output_dir / "contact_retention_diagnosis_summary.json", summary)
        print(json.dumps(summary, indent=2))
        env.close()
        app.close()
        return

    diagnosis = _classify(
        task,
        post_contact_rows,
        loss,
        result["boundary_by_step"],
        int(result["production_max_settle"]),
    )
    case_b = {
        "status": "SKIPPED_INCONCLUSIVE",
        "reason": (
            "The deck is configured as a kinematic rigid body and the measured pose remains at the previous absolute command "
            "through the 4 physics substeps despite a nonzero reported root velocity. Skipping the next pose write would therefore "
            "freeze the deck rather than produce the intended continuously moving counterfactual; keeping an analytical command "
            "separately would also alter the 25 Hz reference-adapter semantics. Production source is intentionally not restructured "
            "for Case B."
        ),
        "optional_artifacts_if_future_clean_isolation_exists": list(OPTIONAL_CASE_B_ARTIFACTS),
    }
    summary = {
        "task_id": TASK_ID,
        "seed": SEED,
        "starting_commit": STARTING_COMMIT,
        "u4_reproduction": held_summary,
        "contact_loss_chronology": chronology,
        "sensor_geometry_attribution": sensor_geometry_summary,
        "settle_temporal_attribution": settle_summary,
        "case_b_no_absolute_deck_rewrite": case_b,
        **diagnosis,
        "is_angular_rate_redesign_the_next_step": "NO",
        "does_evidence_justify_s7_retry": "NO",
        "evidence_chain": [
            "pre-contact velocity authority preserved",
            "physical contact",
            "held angular synchronization",
            "safe-contact predicates satisfied",
            "contact retention attribution",
            "settle semantics attribution",
        ],
        "S7": "FAIL",
        "S8": "BLOCKED",
        "S7_retry_allowed": "NO",
    }
    _write_json(output_dir / "contact_retention_diagnosis_summary.json", summary)
    print(
        json.dumps(
            {
                "task_id": summary["task_id"],
                "seed": summary["seed"],
                "u4_reproduction": summary["u4_reproduction"],
                "contact_loss_policy_substep": chronology["contact_loss_policy_substep"],
                "lost_at_first_physics_step_after_policy_boundary": chronology[
                    "lost_at_first_physics_step_after_policy_boundary"
                ],
                "causal_diagnosis": summary["causal_diagnosis"],
                "most_likely_current_bottleneck": summary["most_likely_current_bottleneck"],
                "production_contact_geometry_semantics_implicated": summary[
                    "production_contact_geometry_semantics_implicated"
                ],
                "moving_deck_absolute_state_update_implicated": summary[
                    "moving_deck_absolute_state_update_implicated"
                ],
                "settle_temporal_attribution": settle_summary,
                "next_minimum_step": summary["next_minimum_step"],
                "S7": "FAIL",
                "S8": "BLOCKED",
                "S7_retry_allowed": "NO",
            },
            indent=2,
        )
    )
    env.close()
    app.close()


if __name__ == "__main__":
    main()
