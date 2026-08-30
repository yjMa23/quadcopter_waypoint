#!/usr/bin/env python3
"""Run deterministic Continuous-Stage terminal-commitment counterfactuals through the production task."""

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
    default=Path("logs/rl_games/quadcopter_ship_landing_px4_continuous_stage/s7_diagnosis"),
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
from quadcopter_waypoint.utils.physical_deck_attitude_math import quat_apply


TASK_ID = "Isaac-Quadcopter-ShipLanding-Px4ContinuousStage-Direct-v0"
SEED = 145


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


def _advance_policy_step(task, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    task._pre_physics_step(action)
    for _ in range(task.cfg.decimation):
        task._apply_action()
        task.scene.write_data_to_sim()
        task.sim.step(render=False)
        task.scene.update(dt=task.physics_dt)
    task.episode_length_buf += 1
    return task._get_dones()


def _finite(task, action: torch.Tensor) -> bool:
    tensors = [
        action,
        task._stage_raw,
        task._landing_stage,
        task._relative_velocity_ref_d,
        task._velocity_reference_w,
        task._terminal_alpha,
        task._attitude_reference_wxyz,
        task._attitude_reference_rate,
        task._robot.data.root_pos_w,
        task._robot.data.root_lin_vel_w,
        task._robot.data.root_ang_vel_w,
        task._thrust,
        task._moment,
    ]
    diagnostics = getattr(task, "_last_controller_diagnostics", {})
    tensors.extend(value for value in diagnostics.values() if isinstance(value, torch.Tensor) and value.is_floating_point())
    return all(bool(torch.all(torch.isfinite(tensor))) for tensor in tensors)


def _controller_snapshot(task) -> dict:
    diagnostics = getattr(task, "_last_controller_diagnostics", {})
    velocity_error = diagnostics.get("velocity_error_w")
    return {
        "reference_saturated": bool(task._reference_saturated[0]),
        "acceleration_saturated": bool(diagnostics.get("acceleration_saturated", torch.tensor(False))[0]),
        "tilt_saturated": bool(diagnostics.get("tilt_saturated", torch.tensor(False))[0]),
        "thrust_saturated": bool(diagnostics.get("thrust_saturated", torch.tensor(False))[0]),
        "body_rate_saturated": bool(diagnostics.get("body_rate_saturated", torch.tensor(False))[0]),
        "moment_saturated": bool(diagnostics.get("moment_saturated", torch.tensor(False))[0]),
        "velocity_tracking_error_mps": (
            float(torch.linalg.norm(velocity_error[0])) if isinstance(velocity_error, torch.Tensor) else 0.0
        ),
    }


def _snapshot(task, case_name: str, policy_step: int, action: torch.Tensor, phase: str) -> dict:
    terms = task._compute_landing_terms()
    controller = _controller_snapshot(task)
    attitude_rate = float(torch.linalg.norm(task._attitude_reference_rate[0]))
    row = {
        "case": case_name,
        "policy_step": policy_step,
        "phase": phase,
        "stage_action": float(action[0, 3]),
        "raw_stage": float(task._stage_raw[0]),
        "filtered_stage": float(task._landing_stage[0]),
        "terminal_alpha": float(task._terminal_alpha[0]),
        "terminal_attitude_conflict_rad": float(task._terminal_attitude_conflict_angle[0]),
        "terminal_tilt_saturated": bool(task._terminal_attitude_tilt_saturated[0]),
        "attitude_reference_rate_radps": attitude_rate,
        "horizontal_error_m": float(terms["horizontal_error"][0]),
        "surface_clearance_m": float(terms["landing_surface_clearance"][0]),
        "relative_velocity_ref_t1_mps": float(task._relative_velocity_ref_d[0, 0]),
        "relative_velocity_ref_t2_mps": float(task._relative_velocity_ref_d[0, 1]),
        "relative_velocity_ref_normal_mps": float(task._relative_velocity_ref_d[0, 2]),
        "normal_relative_speed_mps": float(terms["normal_rel_speed"][0]),
        "tangential_relative_speed_mps": float(terms["tangential_rel_speed"][0]),
        "relative_angular_speed_radps": float(terms["relative_ang_vel_norm"][0]),
        "body_deck_attitude_metric_rad": float(terms["body_deck_normal_angle"][0]),
        "contact_impulse_ns": float(terms["contact_impulse"][0]),
        "deck_contact": bool(terms["deck_contact"][0]),
        "safe_contact": bool(terms["safe_contact"][0]),
        "settled_landing": bool(task._landing_success[0]),
        "hard_contact": bool(terms["hard_contact"][0]),
        "ground_crash": bool(terms["ground_crash"][0]),
        "deck_miss": bool(terms["deck_miss"][0]),
        "workspace_crash": bool(terms["workspace_crash"][0]),
        "nan_or_inf": not _finite(task, action),
    }
    row.update(controller)
    return row


def _scripted_action(task, case_name: str, policy_step: int, clearance: float, contact_latched: bool) -> tuple[torch.Tensor, str]:
    if case_name == "low_stage_control":
        stage_action = -1.0
        return _action(task, 0.0, 0.0, 0.0, stage_action), "low_stage_hold"

    if policy_step < 20:
        stage_action = -1.0
        normal_action = 0.0
        phase = "initial_hover"
    elif policy_step < 50:
        fraction = (policy_step - 20) / 29.0
        stage_action = -1.0 + 2.0 * fraction
        normal_action = -0.55
        phase = "stage_commit"
    elif contact_latched:
        stage_action = 1.0
        normal_action = -1.0
        phase = "contact_settle"
    else:
        stage_action = 1.0
        phase = "descent"
        if clearance > 0.22:
            normal_action = -0.60
        elif clearance > 0.10:
            normal_action = -0.45
        elif clearance > 0.04:
            normal_action = -0.28
        else:
            normal_action = -0.12
    return _action(task, 0.0, 0.0, normal_action, stage_action), phase


def _ratio(history: list[dict], key: str) -> float:
    return sum(bool(row[key]) for row in history) / len(history) if history else 0.0


def _max(history: list[dict], key: str) -> float:
    return max((float(row[key]) for row in history), default=0.0)


def _mean(history: list[dict], key: str) -> float:
    return sum(float(row[key]) for row in history) / len(history) if history else 0.0


def _mean_where(history: list[dict], key: str, predicate) -> float:
    values = [float(row[key]) for row in history if predicate(row)]
    return sum(values) / len(values) if values else 0.0


def _run_case(env, task, case_name: str, max_policy_steps: int, initial_clearance: float) -> tuple[dict, list[dict]]:
    env.reset(seed=SEED)
    _place_robot_above_contact(task, initial_clearance)
    history: list[dict] = []
    first_contact: dict | None = None
    contact_latched = False
    timeout = False

    for policy_step in range(max_policy_steps):
        terms_before = task._compute_landing_terms()
        clearance = float(terms_before["landing_surface_clearance"][0])
        action, phase = _scripted_action(task, case_name, policy_step, clearance, contact_latched)
        terminated, time_out = _advance_policy_step(task, action)
        row = _snapshot(task, case_name, policy_step, action, phase)
        history.append(row)
        if row["deck_contact"]:
            contact_latched = True
            if first_contact is None:
                first_contact = dict(row)
        if row["settled_landing"] or row["hard_contact"] or row["ground_crash"] or row["workspace_crash"]:
            break
        if bool(terminated[0]) or bool(time_out[0]):
            timeout = bool(time_out[0])
            break

    controller_steps = max(int(task._episode_controller_step_count[0]), 1)
    reference_steps = max(int(task._episode_reference_step_count[0]), 1)
    controller_saturation = {
        "acceleration": float(task._episode_acceleration_saturated_count[0]) / controller_steps,
        "tilt": float(task._episode_tilt_saturated_count[0]) / controller_steps,
        "thrust": float(task._episode_thrust_saturated_count[0]) / controller_steps,
        "body_rate": float(task._episode_body_rate_saturated_count[0]) / controller_steps,
        "moment": float(task._episode_moment_saturated_count[0]) / controller_steps,
    }
    final = history[-1]
    summary = {
        "case": case_name,
        "task_id": TASK_ID,
        "seed": SEED,
        "default_moving_rotating_deck": True,
        "policy_steps": len(history),
        "stage_mean": _mean(history, "filtered_stage"),
        "stage_max": _max(history, "filtered_stage"),
        "stage_variation": sum(
            abs(float(history[index]["filtered_stage"]) - float(history[index - 1]["filtered_stage"]))
            for index in range(1, len(history))
        ),
        "time_stage_ge_0p75": sum(float(row["filtered_stage"]) >= 0.75 for row in history) / len(history),
        "time_stage_ge_0p90": sum(float(row["filtered_stage"]) >= 0.90 for row in history) / len(history),
        "raw_stage_mean": _mean(history, "raw_stage"),
        "raw_stage_max": _max(history, "raw_stage"),
        "time_raw_stage_ge_0p75": sum(float(row["raw_stage"]) >= 0.75 for row in history) / len(history),
        "time_raw_stage_ge_0p90": sum(float(row["raw_stage"]) >= 0.90 for row in history) / len(history),
        "raw_to_filtered_stage_gap_mean": _mean_where(
            history, "raw_stage", lambda row: True
        ) - _mean(history, "filtered_stage"),
        "raw_to_filtered_stage_gap_max_abs": max(
            (abs(float(row["raw_stage"]) - float(row["filtered_stage"])) for row in history), default=0.0
        ),
        "terminal_alpha_mean": _mean(history, "terminal_alpha"),
        "terminal_alpha_max": _max(history, "terminal_alpha"),
        "terminal_attitude_conflict_max_rad": _max(history, "terminal_attitude_conflict_rad"),
        "terminal_tilt_saturation_ratio": _ratio(history, "terminal_tilt_saturated"),
        "attitude_reference_rate_max_radps": _max(history, "attitude_reference_rate_radps"),
        "terminal_xy_error_m": float(final["horizontal_error_m"]),
        "minimum_surface_clearance_m": min(float(row["surface_clearance_m"]) for row in history),
        "velocity_tracking_error_mean_mps": _mean(history, "velocity_tracking_error_mps"),
        "velocity_tracking_error_max_mps": _max(history, "velocity_tracking_error_mps"),
        "velocity_tracking_error_preterminal_mean_mps": _mean_where(
            history, "velocity_tracking_error_mps", lambda row: float(row["terminal_alpha"]) < 0.5
        ),
        "velocity_tracking_error_terminal_mean_mps": _mean_where(
            history, "velocity_tracking_error_mps", lambda row: float(row["terminal_alpha"]) >= 0.95
        ),
        "first_contact": first_contact,
        "contact": first_contact is not None,
        "settled_landing": bool(final["settled_landing"]),
        "timeout": timeout,
        "deck_miss": bool(final["deck_miss"]),
        "hard_contact": bool(final["hard_contact"]),
        "ground_crash": bool(final["ground_crash"]),
        "workspace_crash": bool(final["workspace_crash"]),
        "reference_saturation_ratio": float(task._episode_reference_saturated_count[0]) / reference_steps,
        "controller_saturation": controller_saturation,
        "nan_or_inf": any(bool(row["nan_or_inf"]) for row in history),
    }
    return summary, history


def _classify(low: dict, monotonic: dict) -> dict:
    internal_saturation = max(monotonic["controller_saturation"].values(), default=0.0)
    baseline_tracking_max = max(low["velocity_tracking_error_max_mps"], 1.0e-6)
    tracking_growth_ratio = monotonic["velocity_tracking_error_max_mps"] / baseline_tracking_max
    tracking_explosion = tracking_growth_ratio >= 5.0
    if monotonic["settled_landing"] and not monotonic["nan_or_inf"]:
        classification = "D1"
        root_cause = "policy stage exploration / credit assignment / terminal commitment learning failure"
        retry_allowed = True
    elif monotonic["contact"]:
        classification = "D3"
        root_cause = "touchdown/contact settling pipeline failure after terminal commitment"
        retry_allowed = False
    elif monotonic["nan_or_inf"] or internal_saturation > 0.0 or tracking_explosion:
        classification = "D4"
        root_cause = (
            "terminal attitude guidance/reference interface conflicts with velocity-attitude tracking under commitment"
        )
        retry_allowed = False
    else:
        classification = "D2"
        root_cause = "terminal reference / descent envelope / geometry pipeline does not reach contact"
        retry_allowed = False
    return {
        "classification": classification,
        "most_likely_root_cause": root_cause,
        "retry_allowed": retry_allowed,
        "evidence": {
            "low_stage_max": low["stage_max"],
            "low_terminal_alpha_max": low["terminal_alpha_max"],
            "monotonic_stage_max": monotonic["stage_max"],
            "monotonic_time_stage_ge_0p90": monotonic["time_stage_ge_0p90"],
            "monotonic_terminal_alpha_max": monotonic["terminal_alpha_max"],
            "monotonic_contact": monotonic["contact"],
            "monotonic_settled_landing": monotonic["settled_landing"],
            "monotonic_controller_saturation_max": internal_saturation,
            "monotonic_tracking_error_growth_vs_low_stage": tracking_growth_ratio,
            "monotonic_terminal_attitude_conflict_max_rad": monotonic["terminal_attitude_conflict_max_rad"],
            "monotonic_nan_or_inf": monotonic["nan_or_inf"],
        },
    }


def _write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row[field] for field in fields})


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

    low, low_history = _run_case(
        env,
        task,
        case_name="low_stage_control",
        max_policy_steps=args.max_policy_steps,
        initial_clearance=args.initial_clearance,
    )
    monotonic, monotonic_history = _run_case(
        env,
        task,
        case_name="monotonic_stage_commitment",
        max_policy_steps=args.max_policy_steps,
        initial_clearance=args.initial_clearance,
    )
    history = low_history + monotonic_history

    (output_dir / "low_stage_control.json").write_text(json.dumps(low, indent=2) + "\n", encoding="utf-8")
    (output_dir / "monotonic_stage_commitment.json").write_text(
        json.dumps(monotonic, indent=2) + "\n", encoding="utf-8"
    )

    stage_fields = [
        "case", "policy_step", "phase", "stage_action", "raw_stage", "filtered_stage",
        "horizontal_error_m", "surface_clearance_m", "relative_velocity_ref_t1_mps",
        "relative_velocity_ref_t2_mps", "relative_velocity_ref_normal_mps", "velocity_tracking_error_mps",
        "deck_contact", "safe_contact", "settled_landing", "nan_or_inf",
    ]
    terminal_fields = [
        "case", "policy_step", "phase", "raw_stage", "filtered_stage", "terminal_alpha",
        "terminal_attitude_conflict_rad", "terminal_tilt_saturated", "attitude_reference_rate_radps",
        "normal_relative_speed_mps", "tangential_relative_speed_mps", "relative_angular_speed_radps",
        "body_deck_attitude_metric_rad", "contact_impulse_ns", "deck_contact", "safe_contact",
        "reference_saturated", "acceleration_saturated", "tilt_saturated", "thrust_saturated",
        "body_rate_saturated", "moment_saturated", "nan_or_inf",
    ]
    _write_csv(output_dir / "stage_timeseries.csv", history, stage_fields)
    _write_csv(output_dir / "terminal_guidance_timeseries.csv", history, terminal_fields)

    classification = _classify(low, monotonic)
    diagnosis = {
        "task_id": TASK_ID,
        "seed": SEED,
        "low_stage_control": low,
        "monotonic_stage_commitment": monotonic,
        "root_cause_classification": classification,
    }
    (output_dir / "diagnosis_summary.json").write_text(json.dumps(diagnosis, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(diagnosis, indent=2))
    env.close()
    app.close()


if __name__ == "__main__":
    main()
