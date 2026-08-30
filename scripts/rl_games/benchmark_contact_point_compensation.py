#!/usr/bin/env python3
"""Run the deterministic S6 off-center contact-point compensation benchmark."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from types import MethodType

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--output",
    type=Path,
    default=Path(
        "logs/rl_games/quadcopter_ship_landing_px4_continuous_stage/"
        "s6_contact_point_compensation_seed42.json"
    ),
)
parser.add_argument("--closed_loop_steps", type=int, default=80)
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
    local_to_world_position,
    quat_apply,
    quat_from_euler_xyz,
    world_angular_velocity_from_xyz_rates,
)
from quadcopter_waypoint.utils.px4_reference_adapter import deck_contact_point_velocity


TASK_ID = "Isaac-Quadcopter-ShipLanding-Px4ContinuousStage-Direct-v0"
SEED = 42
DEVICE = "cuda:0"
ORACLE_TOL = 1.0e-6
NONZERO_OMISSION_TOL = 1.0e-5
QUAT_NORM_TOL = 2.0e-4
ATTITUDE_RATE_TOL = 2.0e-3


def _vector(tensor: torch.Tensor) -> list[float]:
    return [float(value) for value in tensor.reshape(-1, tensor.shape[-1])[0].detach().cpu().tolist()]


def _scalar(tensor: torch.Tensor) -> float:
    return float(tensor.reshape(-1)[0].detach().cpu())


def _identity_quat(task) -> torch.Tensor:
    quat = torch.zeros(task.num_envs, 4, device=task.device, dtype=torch.float32)
    quat[:, 0] = 1.0
    return quat


def _heading_angle(heading_w: torch.Tensor) -> float:
    vector = heading_w.reshape(-1, 3)[0]
    return math.atan2(float(vector[1]), float(vector[0]))


def _wrapped_angle_delta(current: float, previous: float) -> float:
    return math.atan2(math.sin(current - previous), math.cos(current - previous))


def _kinematic_case_specs(contact_z: float) -> list[dict]:
    return [
        {
            "name": "C0_zero_omega_offset",
            "r_d": [0.20, -0.10, contact_z],
            "euler_deg": [5.0, -3.0, 12.0],
            "deck_linear_velocity_w": [0.20, -0.10, 0.04],
            "deck_angular_velocity_w": [0.0, 0.0, 0.0],
            "negative_control": True,
        },
        {
            "name": "C1_zero_offset_omega",
            "r_d": [0.0, 0.0, 0.0],
            "euler_deg": [7.0, -4.0, 15.0],
            "deck_linear_velocity_w": [0.20, -0.10, 0.04],
            "deck_angular_velocity_w": [0.20, -0.15, 0.35],
            "negative_control": True,
        },
        {
            "name": "Y0_yaw_rx_10degps",
            "r_d": [0.20, 0.0, contact_z],
            "euler_deg": [0.0, 0.0, 0.0],
            "deck_linear_velocity_w": [0.0, 0.0, 0.0],
            "deck_angular_velocity_w": [0.0, 0.0, math.radians(10.0)],
        },
        {
            "name": "Y1_yaw_rx_20degps",
            "r_d": [0.20, 0.0, contact_z],
            "euler_deg": [0.0, 0.0, 0.0],
            "deck_linear_velocity_w": [0.0, 0.0, 0.0],
            "deck_angular_velocity_w": [0.0, 0.0, math.radians(20.0)],
        },
        {
            "name": "Y2_yaw_ry_minus20degps",
            "r_d": [0.0, 0.15, contact_z],
            "euler_deg": [0.0, 0.0, 0.0],
            "deck_linear_velocity_w": [0.0, 0.0, 0.0],
            "deck_angular_velocity_w": [0.0, 0.0, -math.radians(20.0)],
        },
        {
            "name": "Y3_canonical_yaw",
            "r_d": [0.20, 0.0, contact_z],
            "euler_deg": [0.0, 0.0, 0.0],
            "deck_linear_velocity_w": [0.0, 0.0, 0.0],
            "deck_angular_velocity_w": [0.0, 0.0, 0.35],
        },
        {
            "name": "R0_roll_yz_offset",
            "r_d": [0.0, 0.15, contact_z],
            "euler_deg": [0.0, 0.0, 0.0],
            "deck_linear_velocity_w": [0.0, 0.0, 0.0],
            "deck_angular_velocity_w": [0.40, 0.0, 0.0],
        },
        {
            "name": "P0_pitch_xz_offset",
            "r_d": [0.20, 0.0, contact_z],
            "euler_deg": [0.0, 0.0, 0.0],
            "deck_linear_velocity_w": [0.0, 0.0, 0.0],
            "deck_angular_velocity_w": [0.0, 0.30, 0.0],
        },
        {
            "name": "M0_combined",
            "r_d": [0.20, -0.12, contact_z],
            "euler_deg": [7.0, -5.0, 18.0],
            "deck_linear_velocity_w": [0.25, -0.14, 0.09],
            "deck_angular_velocity_w": [0.18, -0.22, 0.31],
        },
    ]


def _run_kinematic_case(spec: dict, device: torch.device) -> dict:
    dtype = torch.float32
    deck_position = torch.tensor([[1.2, -0.7, 0.3]], device=device, dtype=dtype)
    roll, pitch, yaw = [math.radians(value) for value in spec["euler_deg"]]
    deck_quat = quat_from_euler_xyz(
        torch.tensor([roll], device=device, dtype=dtype),
        torch.tensor([pitch], device=device, dtype=dtype),
        torch.tensor([yaw], device=device, dtype=dtype),
    )
    r_d = torch.tensor([spec["r_d"]], device=device, dtype=dtype)
    r_world = quat_apply(deck_quat, r_d)
    contact_point = deck_position + r_world
    center_velocity = torch.tensor([spec["deck_linear_velocity_w"]], device=device, dtype=dtype)
    omega_w = torch.tensor([spec["deck_angular_velocity_w"]], device=device, dtype=dtype)

    expected_correction = torch.cross(omega_w, r_world, dim=-1)
    oracle_contact_velocity = center_velocity + expected_correction
    proposed_contact_velocity = deck_contact_point_velocity(
        deck_position_w=deck_position,
        deck_linear_velocity_w=center_velocity,
        deck_angular_velocity_w=omega_w,
        contact_point_w=contact_point,
    )
    production_correction = proposed_contact_velocity - center_velocity

    center_error = torch.linalg.norm(center_velocity - oracle_contact_velocity, dim=-1)
    proposed_error = torch.linalg.norm(proposed_contact_velocity - oracle_contact_velocity, dim=-1)
    max_abs_error = torch.max(torch.abs(proposed_contact_velocity - oracle_contact_velocity))
    center_value = _scalar(center_error)
    proposed_value = _scalar(proposed_error)
    relative_reduction = (center_value - proposed_value) / center_value if center_value > ORACLE_TOL else 0.0
    finite = all(
        bool(torch.all(torch.isfinite(tensor)))
        for tensor in (
            deck_position,
            deck_quat,
            r_world,
            center_velocity,
            omega_w,
            oracle_contact_velocity,
            proposed_contact_velocity,
        )
    )
    return {
        "name": spec["name"],
        "r_d": spec["r_d"],
        "r_world": _vector(r_world),
        "deck_euler_deg": spec["euler_deg"],
        "deck_linear_velocity_w": spec["deck_linear_velocity_w"],
        "deck_angular_velocity_w": spec["deck_angular_velocity_w"],
        "contact_point_w": _vector(contact_point),
        "oracle_contact_velocity_w": _vector(oracle_contact_velocity),
        "center_velocity_w": _vector(center_velocity),
        "proposed_contact_velocity_w": _vector(proposed_contact_velocity),
        "expected_omega_cross_r": _vector(expected_correction),
        "production_omega_cross_r_equivalent": _vector(production_correction),
        "absolute_component_error_mps": float(max_abs_error.detach().cpu()),
        "center_reconstruction_error_mps": center_value,
        "proposed_reconstruction_error_mps": proposed_value,
        "absolute_improvement_mps": center_value - proposed_value,
        "relative_reduction": relative_reduction,
        "finite": finite,
        "negative_control": bool(spec.get("negative_control", False)),
    }


def _kinematic_gates(cases: list[dict]) -> dict:
    by_name = {case["name"]: case for case in cases}
    y0 = by_name["Y0_yaw_rx_10degps"]["expected_omega_cross_r"]
    y1 = by_name["Y1_yaw_rx_20degps"]["expected_omega_cross_r"]
    y2 = by_name["Y2_yaw_ry_minus20degps"]["expected_omega_cross_r"]
    roll = by_name["R0_roll_yz_offset"]["expected_omega_cross_r"]
    pitch = by_name["P0_pitch_xz_offset"]["expected_omega_cross_r"]

    active_cases = [
        case
        for case in cases
        if not case["negative_control"]
    ]
    return {
        "analytic_oracle": all(case["absolute_component_error_mps"] <= ORACLE_TOL for case in cases),
        "zero_omega_negative_control": (
            by_name["C0_zero_omega_offset"]["center_reconstruction_error_mps"] <= ORACLE_TOL
            and by_name["C0_zero_omega_offset"]["proposed_reconstruction_error_mps"] <= ORACLE_TOL
        ),
        "zero_offset_negative_control": (
            by_name["C1_zero_offset_omega"]["center_reconstruction_error_mps"] <= ORACLE_TOL
            and by_name["C1_zero_offset_omega"]["proposed_reconstruction_error_mps"] <= ORACLE_TOL
        ),
        "pure_yaw_sign_frame": (
            y0[1] > 0.0
            and abs(y0[0]) <= ORACLE_TOL
            and y1[1] > y0[1]
            and y2[0] > 0.0
            and abs(y2[1]) <= ORACLE_TOL
        ),
        "roll_sign_frame": roll[1] < 0.0 and roll[2] > 0.0,
        "pitch_sign_frame": pitch[0] > 0.0 and pitch[2] < 0.0,
        "combined_motion_finite": by_name["M0_combined"]["finite"],
        "production_matches_oracle": all(
            case["proposed_reconstruction_error_mps"] <= ORACLE_TOL for case in cases
        ),
        "center_omission_visible": all(
            case["center_reconstruction_error_mps"] > NONZERO_OMISSION_TOL for case in active_cases
        ),
    }


def _kinematic_summary(cases: list[dict]) -> dict:
    center = [case["center_reconstruction_error_mps"] for case in cases]
    proposed = [case["proposed_reconstruction_error_mps"] for case in cases]
    mean_center = sum(center) / len(center)
    mean_proposed = sum(proposed) / len(proposed)
    return {
        "mean_center_error_mps": mean_center,
        "mean_proposed_error_mps": mean_proposed,
        "max_center_error_mps": max(center),
        "max_proposed_error_mps": max(proposed),
        "relative_reduction": (
            (mean_center - mean_proposed) / mean_center if mean_center > ORACLE_TOL else 0.0
        ),
    }


def _dynamic_deck_state(task, time_s: float) -> tuple[torch.Tensor, torch.Tensor]:
    t = torch.full((task.num_envs,), time_s, device=task.device, dtype=torch.float32)
    roll_amp = math.radians(3.0)
    pitch_amp = math.radians(2.0)
    roll_omega = 2.0 * math.pi * 0.10
    pitch_omega = 2.0 * math.pi * 0.12
    yaw_rate_value = math.radians(20.0)
    heave_amp = 0.03
    heave_omega = 2.0 * math.pi * 0.10

    roll = roll_amp * torch.sin(roll_omega * t)
    pitch = pitch_amp * torch.sin(pitch_omega * t)
    yaw = yaw_rate_value * t
    roll_rate = roll_amp * roll_omega * torch.cos(roll_omega * t)
    pitch_rate = pitch_amp * pitch_omega * torch.cos(pitch_omega * t)
    yaw_rate = torch.full_like(t, yaw_rate_value)

    pose = torch.zeros(task.num_envs, 7, device=task.device, dtype=torch.float32)
    pose[:, :2] = task._terrain.env_origins[:, :2]
    pose[:, 0] += 0.15 * t
    pose[:, 1] -= 0.08 * t
    pose[:, 2] = task.cfg.pad_base_height + heave_amp * torch.sin(heave_omega * t)
    pose[:, 3:7] = quat_from_euler_xyz(roll, pitch, yaw)

    velocity = torch.zeros(task.num_envs, 6, device=task.device, dtype=torch.float32)
    velocity[:, 0] = 0.15
    velocity[:, 1] = -0.08
    velocity[:, 2] = heave_amp * heave_omega * torch.cos(heave_omega * t)
    velocity[:, 3:] = world_angular_velocity_from_xyz_rates(
        roll,
        pitch,
        yaw,
        roll_rate,
        pitch_rate,
        yaw_rate,
    )
    return pose, velocity


def _write_dynamic_deck_state(task, time_s: float, method: str) -> None:
    env_ids = task._robot._ALL_INDICES
    pose, true_velocity = _dynamic_deck_state(task, time_s)
    task._deck.write_root_pose_to_sim(pose, env_ids)
    task._deck.write_root_velocity_to_sim(true_velocity, env_ids)
    task._deck_pose_command_w.copy_(pose)
    task._deck_velocity_command_w.copy_(true_velocity)
    if method == "center":
        task._deck_velocity_command_w[:, 3:].zero_()
    elif method != "contact_point":
        raise ValueError(f"unknown closed-loop method: {method}")
    task._deck_command_valid[:] = True
    task._deck_roll[:] = 3.0 * math.pi / 180.0 * torch.sin(
        torch.full((task.num_envs,), 2.0 * math.pi * 0.10 * time_s, device=task.device)
    )
    task._deck_pitch[:] = 2.0 * math.pi / 180.0 * torch.sin(
        torch.full((task.num_envs,), 2.0 * math.pi * 0.12 * time_s, device=task.device)
    )
    task._sync_pad_state_from_deck()


def _make_dynamic_update(task, method: str):
    state = {"time_s": 0.0}

    def _update(self) -> None:
        state["time_s"] += self.step_dt
        _write_dynamic_deck_state(self, state["time_s"], method)

    return MethodType(_update, task)


def _place_robot_at_same_initial_state(task, clearance: float) -> None:
    env_ids = task._robot._ALL_INDICES
    pose_deck, true_velocity = _dynamic_deck_state(task, 0.0)
    _write_dynamic_deck_state(task, 0.0, "contact_point")
    local_offset = task._target_contact_point_d.clone()
    local_offset[:, 2] += task.cfg.robot_landing_surface_offset + clearance
    robot_position = local_to_world_position(pose_deck[:, :3], pose_deck[:, 3:7], local_offset)
    robot_pose = torch.cat((robot_position, pose_deck[:, 3:7]), dim=-1)
    target_contact_point = local_to_world_position(
        pose_deck[:, :3], pose_deck[:, 3:7], task._target_contact_point_d
    )
    initial_contact_velocity = deck_contact_point_velocity(
        pose_deck[:, :3],
        true_velocity[:, :3],
        true_velocity[:, 3:],
        target_contact_point,
    )
    robot_velocity = torch.zeros(task.num_envs, 6, device=task.device, dtype=torch.float32)
    robot_velocity[:, :3] = initial_contact_velocity
    robot_velocity[:, 3:] = true_velocity[:, 3:]
    task._robot.write_root_pose_to_sim(robot_pose, env_ids)
    task._robot.write_root_velocity_to_sim(robot_velocity, env_ids)
    task._thrust.zero_()
    task._moment.zero_()
    task.scene.write_data_to_sim()
    task.sim.step(render=False)
    task.scene.update(dt=task.physics_dt)
    task._reset_continuous_reference_state(env_ids)
    task.episode_length_buf[:] = 1


def _zero_relative_terminal_action(task) -> torch.Tensor:
    action = torch.zeros(task.num_envs, 4, device=task.device, dtype=torch.float32)
    action[:, 3] = 1.0
    return action


def _closed_loop_sample(task) -> dict:
    terms = task._compute_landing_terms()
    kinematics = task._contact_kinematics()
    diagnostics = task._last_controller_diagnostics
    controller_saturated = (
        diagnostics["acceleration_saturated"]
        | diagnostics["tilt_saturated"]
        | diagnostics["thrust_saturated"]
        | diagnostics["body_rate_saturated"]
        | diagnostics["moment_saturated"]
    )

    deck_pose = task._deck.data.root_pose_w
    deck_center_velocity = task._deck.data.root_lin_vel_w
    deck_angular_velocity = task._deck.data.root_ang_vel_w
    target_contact_point = local_to_world_position(
        deck_pose[:, :3], deck_pose[:, 3:7], task._target_contact_point_d
    )
    r_world = target_contact_point - deck_pose[:, :3]
    true_target_contact_velocity = deck_center_velocity + torch.cross(
        deck_angular_velocity, r_world, dim=-1
    )
    target_contact_velocity_error = torch.linalg.norm(
        task._robot.data.root_lin_vel_w - true_target_contact_velocity, dim=-1
    )
    velocity_tracking_error = torch.linalg.norm(
        task._velocity_reference_w - task._robot.data.root_lin_vel_w, dim=-1
    )
    contact_relative_speed = torch.linalg.norm(kinematics["relative_velocity_w"], dim=-1)
    q_ref_norm_error = torch.abs(torch.linalg.norm(task._attitude_reference_wxyz, dim=-1) - 1.0)
    finite_tensors = (
        task._robot.data.root_pos_w,
        task._robot.data.root_lin_vel_w,
        task._robot.data.root_quat_w,
        task._deck.data.root_pose_w,
        task._deck.data.root_lin_vel_w,
        task._deck.data.root_ang_vel_w,
        task._velocity_reference_w,
        task._attitude_reference_wxyz,
        task._attitude_reference_rate,
        task._terminal_alpha,
    )
    finite = all(bool(torch.all(torch.isfinite(tensor))) for tensor in finite_tensors)
    return {
        "velocity_tracking_error_mps": _scalar(velocity_tracking_error),
        "target_contact_velocity_error_mps": _scalar(target_contact_velocity_error),
        "contact_point_relative_velocity_mps": _scalar(contact_relative_speed),
        "normal_relative_speed_mps": _scalar(terms["normal_rel_speed"]),
        "tangential_relative_speed_mps": _scalar(terms["tangential_rel_speed"]),
        "terminal_alpha": _scalar(task._terminal_alpha),
        "terminal_attitude_conflict_rad": _scalar(task._terminal_attitude_conflict_angle),
        "attitude_reference_rate": _vector(task._attitude_reference_rate),
        "relative_angular_speed_radps": _scalar(task._relative_angular_speed),
        "q_ref_norm_error": _scalar(q_ref_norm_error),
        "deck_heading_rad": _heading_angle(task._deck_heading_w),
        "controller_saturated": bool(controller_saturated[0]),
        "hard_contact": bool(terms["hard_contact"][0]),
        "ground_crash": bool(terms["ground_crash"][0]),
        "finite": finite,
    }


def _rms(values: list[float]) -> float:
    return math.sqrt(sum(value * value for value in values) / len(values))


def _run_closed_loop_method(env, task, method: str, steps: int) -> dict:
    env.reset(seed=SEED)
    task._target_contact_point_d[:, 0] = 0.20
    task._target_contact_point_d[:, 1] = 0.00
    task._target_contact_point_d[:, 2] = 0.5 * task.cfg.pad_thickness
    _place_robot_at_same_initial_state(task, clearance=0.35)
    original_update = task._update_pad_motion
    task._update_pad_motion = _make_dynamic_update(task, method)
    samples: list[dict] = []
    try:
        action = _zero_relative_terminal_action(task)
        for _ in range(steps):
            task._pre_physics_step(action)
            for _ in range(task.cfg.decimation):
                task._apply_action()
                task.scene.write_data_to_sim()
                task.sim.step(render=False)
                task.scene.update(dt=task.physics_dt)
            samples.append(_closed_loop_sample(task))
    finally:
        task._update_pad_motion = original_update

    tracking = [sample["velocity_tracking_error_mps"] for sample in samples]
    target_contact_tracking = [sample["target_contact_velocity_error_mps"] for sample in samples]
    relative_speed = [sample["contact_point_relative_velocity_mps"] for sample in samples]
    headings = [sample["deck_heading_rad"] for sample in samples]
    heading_steps = [
        abs(_wrapped_angle_delta(current, previous))
        for previous, current in zip(headings, headings[1:])
    ]
    max_rate_components = [
        max(abs(sample["attitude_reference_rate"][axis]) for sample in samples)
        for axis in range(3)
    ]
    return {
        "method": method,
        "steps": steps,
        "rms_velocity_tracking_error_mps": _rms(tracking),
        "max_velocity_tracking_error_mps": max(tracking),
        "rms_target_contact_velocity_error_mps": _rms(target_contact_tracking),
        "max_target_contact_velocity_error_mps": max(target_contact_tracking),
        "rms_contact_point_relative_velocity_mps": _rms(relative_speed),
        "max_contact_point_relative_velocity_mps": max(relative_speed),
        "terminal_relative_velocity": {
            "normal_mps": samples[-1]["normal_relative_speed_mps"],
            "tangential_mps": samples[-1]["tangential_relative_speed_mps"],
            "magnitude_mps": samples[-1]["contact_point_relative_velocity_mps"],
        },
        "terminal_alpha": samples[-1]["terminal_alpha"],
        "max_terminal_attitude_conflict_rad": max(
            sample["terminal_attitude_conflict_rad"] for sample in samples
        ),
        "max_attitude_reference_rate_radps": max_rate_components,
        "max_relative_angular_speed_radps": max(
            sample["relative_angular_speed_radps"] for sample in samples
        ),
        "max_q_ref_norm_error": max(sample["q_ref_norm_error"] for sample in samples),
        "max_deck_heading_step_rad": max(heading_steps) if heading_steps else 0.0,
        "controller_saturation_ratio": sum(sample["controller_saturated"] for sample in samples) / len(samples),
        "hard_contact": any(sample["hard_contact"] for sample in samples),
        "ground_crash": any(sample["ground_crash"] for sample in samples),
        "nonfinite": any(not sample["finite"] for sample in samples),
        "first": samples[0],
        "last": samples[-1],
    }


def _closed_loop_gates(task, center: dict, contact_point: dict) -> dict:
    rate_limits = task.cfg.terminal_reference_max_rate
    return {
        "paired_methods_present": center["method"] == "center" and contact_point["method"] == "contact_point",
        "no_nan_inf": not center["nonfinite"] and not contact_point["nonfinite"],
        "no_ground_crash": not center["ground_crash"] and not contact_point["ground_crash"],
        "controller_stable": (
            center["controller_saturation_ratio"] < 0.95
            and contact_point["controller_saturation_ratio"] < 0.95
        ),
        "attitude_reference_normalized": (
            center["max_q_ref_norm_error"] <= QUAT_NORM_TOL
            and contact_point["max_q_ref_norm_error"] <= QUAT_NORM_TOL
        ),
        "attitude_reference_rate_bounded": all(
            center_value <= limit + ATTITUDE_RATE_TOL
            and contact_value <= limit + ATTITUDE_RATE_TOL
            for center_value, contact_value, limit in zip(
                center["max_attitude_reference_rate_radps"],
                contact_point["max_attitude_reference_rate_radps"],
                rate_limits,
                strict=True,
            )
        ),
        "deck_heading_continuous": (
            center["max_deck_heading_step_rad"] < 0.10
            and contact_point["max_deck_heading_step_rad"] < 0.10
        ),
        "contact_reference_improves_target_velocity_tracking": (
            contact_point["rms_target_contact_velocity_error_mps"]
            < center["rms_target_contact_velocity_error_mps"]
        ),
        "contact_reference_improves_relative_velocity": (
            contact_point["rms_contact_point_relative_velocity_mps"]
            < center["rms_contact_point_relative_velocity_mps"]
        ),
    }


def main() -> None:
    if args.closed_loop_steps <= 0:
        raise ValueError("closed_loop_steps must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("S6 benchmark requires CUDA")

    cfg = QuadcopterShipLandingPx4ContinuousStageEnvCfg()
    cfg.scene.num_envs = 1
    cfg.seed = SEED
    cfg.debug_vis = False
    cfg.strict_deck_motion_consistency = False
    env = gym.make(TASK_ID, cfg=cfg)
    task = env.unwrapped
    env.reset(seed=SEED)
    if str(task.device) != DEVICE:
        raise RuntimeError(f"S6 benchmark requires {DEVICE}, got {task.device}")

    contact_z = 0.5 * task.cfg.pad_thickness
    kinematic_cases = [
        _run_kinematic_case(spec, torch.device(DEVICE)) for spec in _kinematic_case_specs(contact_z)
    ]
    kinematic_gates = _kinematic_gates(kinematic_cases)
    kinematic_global = _kinematic_summary(kinematic_cases)
    canonical = next(case for case in kinematic_cases if case["name"] == "Y3_canonical_yaw")

    center_closed_loop = _run_closed_loop_method(env, task, "center", args.closed_loop_steps)
    contact_closed_loop = _run_closed_loop_method(env, task, "contact_point", args.closed_loop_steps)
    closed_loop_gates = _closed_loop_gates(task, center_closed_loop, contact_closed_loop)

    report = {
        "task_id": TASK_ID,
        "seed": SEED,
        "device": str(task.device),
        "oracle_tolerance_mps": ORACLE_TOL,
        "benchmark_cases": kinematic_cases,
        "canonical_yaw_case": canonical,
        "global": kinematic_global,
        "closed_loop": {
            "center": center_closed_loop,
            "contact_point": contact_closed_loop,
            "relative_reduction": {
                "rms_target_contact_velocity_error": 1.0
                - contact_closed_loop["rms_target_contact_velocity_error_mps"]
                / center_closed_loop["rms_target_contact_velocity_error_mps"],
                "rms_contact_point_relative_velocity": 1.0
                - contact_closed_loop["rms_contact_point_relative_velocity_mps"]
                / center_closed_loop["rms_contact_point_relative_velocity_mps"],
            },
        },
        "gates": {
            **kinematic_gates,
            **{f"closed_loop_{name}": value for name, value in closed_loop_gates.items()},
        },
    }
    report["gates"]["canonical_yaw_expected_omega_cross_r"] = (
        abs(canonical["expected_omega_cross_r"][0]) <= ORACLE_TOL
        and abs(canonical["expected_omega_cross_r"][1] - 0.07) <= ORACLE_TOL
        and abs(canonical["expected_omega_cross_r"][2]) <= ORACLE_TOL
    )
    report["status"] = "PASS" if all(report["gates"].values()) else "FAIL"

    text = json.dumps(report, indent=2)
    print(text, flush=True)
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text + "\n")
    print(f"[INFO] Saved report to: {output}")

    env.close()
    app.close()
    if report["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
