#!/usr/bin/env python3
"""Compare frozen CPU drone references under legacy/corrected deck motion, without training."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--mode", choices=("policy_rate_absolute_v0", "physics_rate_kinematic_v1"), required=True)
parser.add_argument("--oracle", choices=("on", "off"), required=True)
parser.add_argument("--output-dir", type=Path, required=True)
parser.add_argument("--max-policy-steps", type=int, default=300)
parser.add_argument("--post-loss-physics-substeps", type=int, default=8,
                    help="Historical default is 8; use 0 for the full frozen-controller horizon.")
parser.add_argument("--seed", type=int, default=145)
parser.add_argument("--post-settle-policy-steps", type=int, default=0,
                    help="Diagnostic observation after success; does not alter the production success rule.")
parser.add_argument("--video", action="store_true")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.video:
    args.enable_cameras = True
app = AppLauncher(args).app

import carb
import gymnasium as gym
import imageio.v2 as imageio
import numpy as np
import torch
import omni.physx
from PIL import Image, ImageDraw
from isaacsim.core.simulation_manager import SimulationManager

import isaaclab_tasks  # noqa: F401
import quadcopter_waypoint.tasks  # noqa: F401
from quadcopter_waypoint.tasks.direct.quadrotor_ship_landing_px4_continuous_stage.quadrotor_ship_landing_px4_continuous_stage_env import (
    QuadcopterShipLandingPx4ContinuousStageEnvCfg,
)
from quadcopter_waypoint.utils.physical_deck_attitude_math import (
    axis_angle_from_quat, quat_apply, quat_conjugate, quat_multiply,
)


def scripted_action(task, policy_step: int, clearance: float, latched: bool) -> tuple[torch.Tensor, str]:
    """Return the unchanged seed145 diagnosis action/phase at 25 Hz; clearance is meters."""
    normal, stage = 0.0, -1.0
    if policy_step < 20:
        phase = "initial_hover"
    elif policy_step < 50:
        normal, stage = -0.55, -1.0 + 2.0 * (policy_step - 20) / 29.0
        phase = "stage_commit"
    elif latched:
        normal, stage, phase = -1.0, 1.0, "contact_settle"
    else:
        normal = -0.60 if clearance > 0.22 else -0.45 if clearance > 0.10 else -0.28 if clearance > 0.04 else -0.12
        stage, phase = 1.0, "descent"
    return torch.tensor([[0.0, 0.0, normal, stage]], device=task.device), phase


def raw_deck(task) -> tuple[torch.Tensor, torch.Tensor]:
    """Return cloned raw PhysX world xyz/wxyz pose (m) and world twist (m/s, rad/s)."""
    xyzw = task._deck.root_physx_view.get_transforms().clone()
    return torch.cat((xyzw[:, :3], xyzw[:, 6:7], xyzw[:, 3:6]), -1), task._deck.root_physx_view.get_velocities().clone()


def angular_oracle(task) -> None:
    """DIAGNOSTIC ONLY / NON-DEPLOYABLE: match robot world angular velocity to the current deck."""
    velocity = torch.cat((task._robot.data.root_lin_vel_w, task._robot.data.root_ang_vel_w), -1).clone()
    velocity[:, 3:] = task._contact_kinematics()["deck_ang_vel_w"]
    task._robot.write_root_velocity_to_sim(velocity)


def initialize_robot(task) -> None:
    """Place the real drone 0.25 m above the deck with the same analytic initial velocity in both modes.

    Poses are world meters/wxyz. One zero-wrench preparation solve matches the
    historical diagnosis; v1 advances its physics clock for that solve as well.
    """
    ids = task._robot._ALL_INDICES
    pose, analytic_velocity, _, _ = task._compute_absolute_deck_state(ids)
    offset = task._target_contact_point_d.clone()
    offset[:, 2] += task.cfg.robot_landing_surface_offset + 0.25
    robot_pose = torch.zeros_like(pose)
    robot_pose[:, :3] = pose[:, :3] + quat_apply(pose[:, 3:], offset)
    robot_pose[:, 3] = 1.0
    robot_velocity = torch.zeros(1, 6, device=task.device)
    robot_velocity[:, :3] = analytic_velocity[:, :3]
    task._robot.write_root_pose_to_sim(robot_pose)
    task._robot.write_root_velocity_to_sim(robot_velocity)
    task._thrust.zero_()
    task._moment.zero_()
    task._advance_deck_physics_step(task.physics_dt)
    task.scene.write_data_to_sim()
    task.sim.step(render=False)
    task.scene.update(task.physics_dt)
    task._reset_continuous_reference_state(ids)
    task.episode_length_buf[:] = 1


def run(env, task, video) -> tuple[list[dict], dict]:
    """Run the original held-reference/oracle protocol; return SI physics traces and frozen settle metrics.

    Oracle stops at the first contact loss. By default both modes stop eight
    physics samples later; an explicit zero post-loss limit instead runs until
    the unchanged physical termination or horizon. The protocol is saved in JSON.
    Only _get_dones at policy ends changes production settle counts.
    """
    env.reset(seed=args.seed)
    trajectory_parameters = {name: getattr(task, name)[0].cpu().tolist() for name in (
        "_deck_origin_xy_w", "_deck_xy_velocity_w", "_pad_heave_amp", "_pad_heave_omega",
        "_deck_heave_phase0", "_deck_roll_amp", "_deck_roll_omega", "_deck_roll_phase0",
        "_deck_pitch_amp", "_deck_pitch_omega", "_deck_pitch_phase0")}
    initialize_robot(task)
    rows = []
    previous_contact = latched = oracle_stopped = False
    loss_index = None
    longest = continuous = max_settle = longest_safe = safe_count = 0
    previous_pose, _ = raw_deck(task)
    boundary_jumps = []
    stop_reason = "horizon"
    first_success_policy_step = None
    for policy_step in range(args.max_policy_steps):
        before = task._compute_landing_terms()
        action, phase = scripted_action(task, policy_step, float(before["landing_surface_clearance"][0]), latched)
        before_pose, _ = raw_deck(task)
        task._pre_physics_step(action)
        after_pose, _ = raw_deck(task)
        boundary_jump = float(torch.linalg.vector_norm(after_pose[:, :3] - before_pose[:, :3]))
        boundary_angle = float(torch.linalg.vector_norm(axis_angle_from_quat(quat_multiply(after_pose[:, 3:], quat_conjugate(before_pose[:, 3:])))))
        boundary_jumps.append(boundary_jump)
        production_ref = task._attitude_reference_wxyz.clone()
        velocity_ref = task._velocity_attitude_reference_wxyz.clone()
        for substep in range(task.cfg.decimation):
            oracle_active = args.oracle == "on" and latched and previous_contact and not oracle_stopped
            if oracle_active:
                angular_oracle(task)
            # Historical diagnosis uses its velocity attitude before touchdown,
            # then the production terminal reference. This is held at policy rate.
            task._attitude_reference_wxyz.copy_(production_ref if latched else velocity_ref)
            task._apply_action()
            task.scene.write_data_to_sim()
            task.sim.step(render=False)
            task.scene.update(task.physics_dt)
            terms = task._compute_landing_terms()
            contact = bool(terms["deck_contact"][0])
            first_contact = contact and not latched
            pre_oracle_angular_speed = float(terms["relative_ang_vel_norm"][0])
            if first_contact:
                latched = True
                if args.oracle == "on":
                    angular_oracle(task)
                    oracle_active = True
                    terms = task._compute_landing_terms()
            loss = previous_contact and not contact
            if loss and loss_index is None:
                loss_index = len(rows)
                oracle_stopped = True
            pose, twist = raw_deck(task)
            expected = task._compute_absolute_deck_state(task._robot._ALL_INDICES)[0]
            fd_linear = (pose[:, :3] - previous_pose[:, :3]) / task.physics_dt
            fd_angular = axis_angle_from_quat(quat_multiply(pose[:, 3:], quat_conjugate(previous_pose[:, 3:]))) / task.physics_dt
            continuous = continuous + 1 if contact else 0
            safe_count = safe_count + 1 if bool(terms["safe_contact"][0]) else 0
            longest, longest_safe = max(longest, continuous), max(longest_safe, safe_count)
            row = {
                "mode": args.mode, "oracle": args.oracle, "policy_step": policy_step,
                "physics_substep": substep, "physics_index": len(rows),
                "elapsed_s": (len(rows) + 1) * task.physics_dt,
                "deck_time_s": float(task._deck_motion_time[0]), "phase": phase,
                "contact": contact, "first_contact": first_contact, "contact_loss": loss,
                "loss_at_policy_boundary": loss and substep == 0,
                "policy_boundary_position_jump_m": boundary_jump if substep == 0 else 0.0,
                "policy_boundary_orientation_jump_rad": boundary_angle if substep == 0 else 0.0,
                "oracle_active": oracle_active, "force_n": float(terms["deck_force"][0]),
                "clearance_m": float(terms["landing_surface_clearance"][0]),
                "relative_normal_velocity_mps": float(terms["normal_rel_speed"][0]),
                "relative_tangential_speed_mps": float(terms["tangential_rel_speed"][0]),
                "relative_angular_speed_radps": float(terms["relative_ang_vel_norm"][0]),
                "pre_oracle_relative_angular_speed_radps": pre_oracle_angular_speed,
                "xy_error_m": float(terms["horizontal_error"][0]),
                "safe_contact": bool(terms["safe_contact"][0]),
                "position_error_m": float(torch.linalg.vector_norm(pose[:, :3] - expected[:, :3])),
                "orientation_error_rad": float(torch.linalg.vector_norm(axis_angle_from_quat(quat_multiply(pose[:, 3:], quat_conjugate(expected[:, 3:]))))),
                "fd_velocity_error_mps": float(torch.linalg.vector_norm(fd_linear - twist[:, :3])),
                "fd_angular_velocity_error_radps": float(torch.linalg.vector_norm(fd_angular - twist[:, 3:])),
                "production_settle_count": int(task._settle_hold_steps[0]),
                "production_settle_sample": False,
            }
            for name, value in (("actual_pose_wxyz", pose), ("actual_twist_w", twist),
                                ("target_pose_wxyz", task._deck_pose_command_w),
                                ("interval_target_twist_w", task._deck_velocity_command_w),
                                ("relative_velocity_w", task._contact_kinematics()["relative_velocity_w"]),
                                ("relative_angular_velocity_w", task._robot.data.root_ang_vel_w - task._contact_kinematics()["deck_ang_vel_w"]),
                                ("robot_pose_wxyz", task._robot.data.root_pose_w),
                                ("robot_twist_w", torch.cat((task._robot.data.root_lin_vel_w, task._robot.data.root_ang_vel_w), -1))):
                row[name] = value[0].cpu().tolist()
            rows.append(row)
            assert all(torch.isfinite(t).all() for t in (pose, twist, task._robot.data.root_state_w)), "Non-finite physical state"
            previous_pose, previous_contact = pose, contact
        task.episode_length_buf += 1
        terminated, timeout = task._get_dones()
        max_settle = max(max_settle, int(task._settle_hold_steps[0]))
        rows[-1]["production_settle_count"] = int(task._settle_hold_steps[0])
        rows[-1]["production_settle_sample"] = True
        if video is not None:
            center = task._deck.data.root_pos_w[0].cpu().numpy()
            task.sim.set_camera_view(eye=center + np.array([1.1, 1.1, 0.8]), target=center + np.array([0., 0., 0.15]))
            frame = Image.fromarray(env.render()[:, :, :3]).resize((720, 404))
            draw = ImageDraw.Draw(frame)
            draw.rectangle((0, 0, 720, 64), fill="black")
            label = "DIAGNOSTIC ONLY / NON-DEPLOYABLE" if args.oracle == "on" else "Oracle OFF | existing diagnostic reference"
            draw.text((10, 8), f"{args.mode} | CPU | {label}", fill="white")
            draw.text((10, 30), f"t={rows[-1]['elapsed_s']:.2f}s contact={previous_contact} settle={int(task._settle_hold_steps[0])}", fill="white")
            video.append_data(np.asarray(frame))
        successful = bool(task._successful_settle[0])
        if successful and first_success_policy_step is None:
            first_success_policy_step = policy_step
        if (first_success_policy_step is not None and args.post_settle_policy_steps > 0
                and policy_step - first_success_policy_step >= args.post_settle_policy_steps):
            stop_reason = "settle" if successful else "post_settle_contact_not_retained"
            break
            # success event. A physical crash/timeout still stops immediately.
            observing_success = (successful and args.post_settle_policy_steps > 0
                                 and policy_step - first_success_policy_step < args.post_settle_policy_steps
                                 and not bool(terms["crash"][0]) and not bool(timeout[0]))
            if not observing_success:
                stop_reason = ("physical_termination" if bool(terms["crash"][0])
                               else "settle" if successful else "physical_termination" if bool(terminated[0]) else "timeout")
                break
        if (args.post_loss_physics_substeps > 0 and loss_index is not None
                and len(rows) - loss_index >= args.post_loss_physics_substeps):
            stop_reason = ("original_eight_post_loss_sample_limit" if args.post_loss_physics_substeps == 8
                           else "configured_post_loss_sample_limit")
            break
    contact_rows = [r for r in rows if r["contact"]]
    after_first = rows[next((i for i, r in enumerate(rows) if r["contact"]), len(rows)):]
    metrics = {
        "trajectory_parameters": trajectory_parameters,
        "first_contact": next((r for r in rows if r["first_contact"]), None),
        "longest_continuous_contact_s": longest * task.physics_dt,
        "longest_physics_safe_contact_s_diagnostic_only": longest_safe * task.physics_dt,
        "policy_boundary_contact_losses": sum(r["loss_at_policy_boundary"] for r in rows),
        "all_contact_losses": sum(r["contact_loss"] for r in rows),
        "separation_samples_after_contact": sum(not r["contact"] and r["clearance_m"] > 0.01 for r in after_first),
        "upward_rebound_samples_after_contact": sum(not r["contact"] and r["relative_normal_velocity_mps"] > 0 for r in after_first),
        "max_policy_boundary_position_jump_m": max(boundary_jumps),
        "max_position_error_m": max(r["position_error_m"] for r in rows),
        "max_orientation_error_rad": max(r["orientation_error_rad"] for r in rows),
        "max_fd_velocity_error_mps": max(r["fd_velocity_error_mps"] for r in rows),
        "max_fd_angular_velocity_error_radps": max(r["fd_angular_velocity_error_radps"] for r in rows),
        "max_contact_relative_angular_speed_radps": max((r["pre_oracle_relative_angular_speed_radps"] for r in contact_rows), default=None),
        "max_production_settle_count": max_settle,
        "first_production_settle_time_s": (first_success_policy_step + 1) * task.step_dt if first_success_policy_step is not None else None,
        "post_settle_policy_steps_observed": policy_step - first_success_policy_step if first_success_policy_step is not None else 0,
        "continuous_physics_settle_qualified_diagnostic_only": longest_safe * task.physics_dt >= task.cfg.settle_hold_steps * task.step_dt,
        "production_successful_settle": bool(task._successful_settle[0]),
        "production_settle_reached_at_least_once": first_success_policy_step is not None,
        "stop_reason": stop_reason, "physics_samples": len(rows),
    }
    return rows, metrics


def main() -> None:
    """Persist same-backend CSV/JSON and optional rendered video; raise if corrected raw motion fails."""
    if args.device != "cpu":
        raise ValueError("This comparison is qualified only for --device cpu")
    if args.post_loss_physics_substeps < 0 or args.post_settle_policy_steps < 0:
        raise ValueError("Post-loss and post-settle steps must be nonnegative")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cfg = QuadcopterShipLandingPx4ContinuousStageEnvCfg()
    cfg.sim.device, cfg.scene.num_envs, cfg.seed, cfg.debug_vis = "cpu", 1, args.seed, False
    cfg.deck_motion_mode = args.mode
    env = gym.make("Isaac-Quadcopter-ShipLanding-Px4ContinuousStage-Direct-v0", cfg=cfg,
                   render_mode="rgb_array" if args.video else None)
    task = env.unwrapped
    # Equalize startup initialization for the comparison. Legacy runtime writes
    # remain unchanged; queued USD startup changes must precede both reset paths.
    omni.physx.get_physx_simulation_interface().flush_changes()
    video = imageio.get_writer(args.output_dir / "corrected.mp4", fps=25, codec="libx264", macro_block_size=1) if args.video else None
    try:
        rows, metrics = run(env, task, video)
        with gzip.open(args.output_dir / "timeseries.csv.gz", "wt", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        motion_pass = (metrics["max_position_error_m"] <= 1e-5 and metrics["max_orientation_error_rad"] <= 1e-4
                       and metrics["max_fd_velocity_error_mps"] <= 1e-4 and metrics["max_fd_angular_velocity_error_radps"] <= 2e-4
                       and metrics["max_policy_boundary_position_jump_m"] == 0)
        summary = {
            "mode": args.mode, "oracle": args.oracle, "seed": args.seed, "num_envs": 1,
            "post_settle_policy_steps": args.post_settle_policy_steps,
            "post_loss_physics_substeps": args.post_loss_physics_substeps,
            "protocol": "full_horizon" if args.post_loss_physics_substeps == 0 else "post_loss_limited",
            "label": "DIAGNOSTIC ONLY / NON-DEPLOYABLE" if args.oracle == "on" else "Oracle OFF; frozen diagnostic reference/controller",
            "backend": {"gpu_dynamics": SimulationManager.is_gpu_dynamics_enabled(),
                        "broadphase": SimulationManager.get_broadphase_type(),
                        "suppress_readback": carb.settings.get_settings().get_as_bool("/physics/suppressReadback"),
                        "tensor_frontend": type(task._deck.root_physx_view._frontend).__module__,
                        "tensor_backend": type(task._deck.root_physx_view._backend).__module__,
                        "tensor_device": str(task._deck.root_physx_view.get_transforms().device)},
            "physics_dt_s": task.physics_dt, "policy_dt_s": task.step_dt,
            "cpu_legacy_velocity_limitation": "CPU kinematic velocity writes are rejected; legacy cached twist is not GPU-equivalent",
            "corrected_motion_gate": motion_pass if args.mode.endswith("v1") else "not applicable: legacy",
            "production_settle_definition": "unchanged policy-end samples; physics counters diagnostic only",
            "metrics": metrics,
        }
        (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary), flush=True)
        if args.mode.endswith("v1") and not motion_pass:
            raise RuntimeError("Corrected drone raw motion failed the frozen measurement limits")
    finally:
        if video is not None:
            video.close()
        env.close()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "runtime_error.json").write_text(json.dumps({"traceback": traceback.format_exc()}, indent=2) + "\n")
        raise
    finally:
        app.close()
