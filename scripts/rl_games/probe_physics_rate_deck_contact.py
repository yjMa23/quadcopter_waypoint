#!/usr/bin/env python3
"""Compare legacy teleports and solver kinematic targets with an uncontrolled box."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher

SCENARIOS = ("static", "translation", "heave", "rotation", "mixed", "separation")

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--num_envs", type=int, choices=(1, 16), default=1)
parser.add_argument("--output-dir", type=Path, required=True)
parser.add_argument("--target-api", choices=("tensor", "usd"), default="usd")
parser.add_argument("--scenarios", nargs="+", choices=SCENARIOS, default=None)
parser.add_argument("--disable-fabric", action="store_true")
parser.add_argument("--flush-usd", action="store_true")
parser.add_argument("--gpu-cpu-readback", action="store_true", help="Single GPU-dynamics scene with CPU tensor readback/targets.")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import torch
import omni.physx
import carb
from isaacsim.core.simulation_manager import SimulationManager
from pxr import Gf

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim import SimulationContext
from quadcopter_waypoint.tasks.direct.quadrotor_ship_landing_physical_deck_attitude.quadrotor_ship_landing_physical_deck_attitude_env import (
    QuadcopterShipLandingPhysicalDeckAttitudeEnvCfg,
)
from quadcopter_waypoint.utils.physical_deck_attitude_math import (
    axis_angle_from_quat,
    quat_apply_inverse,
    quat_conjugate,
    quat_from_euler_xyz,
    quat_multiply,
    world_angular_velocity_from_xyz_rates,
)
from quadcopter_waypoint.utils.deck_contact_qualification import qualify_probe

DT = 0.01
DECIMATION = 4
WARMUP = 100
STEPS = 400


def trajectory(origins: torch.Tensor, scenario: str, time_s: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Return world xyz/wxyz pose and analytic world twist at time_s for identical A/B paths."""
    count = len(origins)
    pose = torch.zeros(count, 7, device=origins.device)
    pose[:, :3] = origins
    pose[:, 2] += 0.30
    velocity = torch.zeros(count, 6, device=origins.device)
    roll = torch.zeros(count, device=origins.device)
    pitch = torch.zeros_like(roll)
    zero = torch.zeros_like(roll)
    roll_rate, pitch_rate = zero.clone(), zero.clone()
    if scenario in ("translation", "mixed"):
        pose[:, 0] += 0.15 * time_s
        velocity[:, 0] = 0.15
    if scenario in ("heave", "mixed"):
        omega = 2.0 * math.pi * 0.5
        pose[:, 2] += 0.08 * math.sin(omega * time_s)
        velocity[:, 2] = 0.08 * omega * math.cos(omega * time_s)
    if scenario in ("rotation", "mixed"):
        roll[:] = 0.03 * math.sin(0.8 * time_s)
        pitch[:] = 0.02 * math.sin(0.9 * time_s)
        roll_rate[:] = 0.024 * math.cos(0.8 * time_s)
        pitch_rate[:] = 0.018 * math.cos(0.9 * time_s)
    pose[:, 3:] = quat_from_euler_xyz(roll, pitch, zero)
    velocity[:, 3:] = world_angular_velocity_from_xyz_rates(roll, pitch, zero, roll_rate, pitch_rate, zero)
    return pose, velocity


def raw_state(asset) -> tuple[torch.Tensor, torch.Tensor]:
    """Read PhysX directly, returning cloned world xyz/wxyz pose and world twist without Lab cache writes."""
    xyzw = asset.root_physx_view.get_transforms().clone()
    pose = torch.cat((xyzw[:, :3], xyzw[:, 6:7], xyzw[:, 3:6]), dim=-1)
    return pose, asset.root_physx_view.get_velocities().clone()


def longest_true(values: list[bool]) -> int:
    """Return the longest uninterrupted true run in physics samples."""
    longest = current = 0
    for value in values:
        current = current + 1 if value else 0
        longest = max(longest, current)
    return longest


def run_case(sim, scene, scenario: str, mode: str, cfg) -> tuple[list[dict], dict]:
    """Run one fixed A/B case, returning every post-solver sample and per-environment metrics."""
    deck, body, sensor = scene["deck"], scene["body"], scene["contact"]
    ids = deck._ALL_INDICES
    pose, _ = trajectory(scene.env_origins, scenario, 0.0)
    zero_velocity = torch.zeros(args.num_envs, 6, device=sim.device)
    deck.write_root_pose_to_sim(pose)
    deck.write_root_velocity_to_sim(zero_velocity)
    targets = pose[:, [0, 1, 2, 4, 5, 6, 3]].contiguous()
    if args.target_api == "tensor":
        deck.root_physx_view.set_kinematic_targets(targets, ids)
    body_pose = pose.clone()
    body_pose[:, 2] += 0.045
    body.write_root_pose_to_sim(body_pose)
    body.write_root_velocity_to_sim(zero_velocity)
    scene.reset()
    rows = []
    previous_pose = pose.clone()
    for step in range(STEPS):
        moving_step = step - WARMUP
        time_s = max(0, moving_step + 1) * DT
        command_time = time_s if mode == "physics_rate_kinematic_v1" else max(0, moving_step // 4 + 1) * 4 * DT
        target_pose, target_velocity = trajectory(scene.env_origins, scenario, command_time)
        expected_pose, _ = trajectory(scene.env_origins, scenario, time_s)
        if mode == "physics_rate_kinematic_v1":
            if args.target_api == "tensor":
                targets[:] = target_pose[:, [0, 1, 2, 4, 5, 6, 3]]
                deck.root_physx_view.set_kinematic_targets(targets, ids)
            else:
                # USD kinematic transform edits are a separate candidate target route, verified below
                # against raw solver motion/velocity rather than assumed equivalent to tensor targets.
                local_pose = target_pose.clone()
                local_pose[:, :3] -= scene.env_origins
                for env_id, values in enumerate(local_pose.cpu().tolist()):
                    prim = sim.stage.GetPrimAtPath(f"/World/envs/env_{env_id}/Deck")
                    prim.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*values[:3]))
                    prim.GetAttribute("xformOp:orient").Set(Gf.Quatd(values[3], Gf.Vec3d(*values[4:])))
                if args.flush_usd:
                    omni.physx.get_physx_simulation_interface().flush_changes()
                    sim.render()
        elif step % DECIMATION == 0:
            deck.write_root_pose_to_sim(target_pose)
            deck.write_root_velocity_to_sim(target_velocity if moving_step >= 0 else zero_velocity)
        # A single physical upward velocity impulse tests true separation with unchanged contact thresholds.
        if scenario == "separation" and step == WARMUP + 150:
            kick = zero_velocity.clone()
            kick[:, 2] = 1.0
            body.write_root_velocity_to_sim(kick)
        scene.write_data_to_sim()
        sim.step(render=False)
        scene.update(DT)
        realized, realized_velocity = raw_state(deck)
        body_state, body_velocity = raw_state(body)
        force = torch.linalg.vector_norm(sensor.data.force_matrix_w, dim=-1).flatten(1).max(-1).values
        fd_linear = (realized[:, :3] - previous_pose[:, :3]) / DT
        fd_angular = axis_angle_from_quat(quat_multiply(realized[:, 3:], quat_conjugate(previous_pose[:, 3:]))) / DT
        clearance = quat_apply_inverse(realized[:, 3:], body_state[:, :3] - realized[:, :3])[:, 2] - 0.04
        for env_id in range(args.num_envs):
            row = {
                "mode": mode, "scenario": scenario, "env_id": env_id, "physics_step": step,
                "time_s": time_s, "target_time_s": command_time, "policy_boundary": step % 4 == 0,
                "policy_substep": step % 4, "force_n": float(force[env_id]),
                "contact": bool(force[env_id] > cfg.contact_force_threshold),
                "center_clearance_m": float(clearance[env_id]),
                "analytic_position_error_m": float(torch.linalg.vector_norm(realized[env_id, :3] - expected_pose[env_id, :3])),
                "analytic_orientation_error_rad": float(torch.linalg.vector_norm(axis_angle_from_quat(
                    quat_multiply(realized[env_id, 3:], quat_conjugate(expected_pose[env_id, 3:]))))),
                "target_position_error_m": float(torch.linalg.vector_norm(realized[env_id, :3] - target_pose[env_id, :3])),
                "fd_velocity_error_mps": float(torch.linalg.vector_norm(fd_linear[env_id] - realized_velocity[env_id, :3])),
                "fd_angular_velocity_error_radps": float(torch.linalg.vector_norm(fd_angular[env_id] - realized_velocity[env_id, 3:])),
            }
            for name, value in (("target_pose_wxyz", target_pose), ("target_analytic_twist_w", target_velocity),
                                ("actual_pose_wxyz", realized), ("actual_twist_w", realized_velocity),
                                ("body_pose_wxyz", body_state), ("body_twist_w", body_velocity),
                                ("fd_linear_velocity_w", fd_linear), ("fd_angular_velocity_w", fd_angular)):
                row[name] = value[env_id].detach().cpu().tolist()
            rows.append(row)
        previous_pose = realized
    metrics = []
    for env_id in range(args.num_envs):
        selected = [r for r in rows if r["env_id"] == env_id and r["physics_step"] >= WARMUP + 20]
        contact = [r["contact"] for r in selected]
        metrics.append({
            "env_id": env_id, "contact_fraction": sum(contact) / len(contact),
            "longest_contact_s": longest_true(contact) * DT,
            "contact_losses": sum(a and not b for a, b in zip(contact, contact[1:])),
            "losses_at_policy_boundary": sum(a["contact"] and not b["contact"] and b["policy_boundary"] for a, b in zip(selected, selected[1:])),
            "max_analytic_position_error_m": max(r["analytic_position_error_m"] for r in selected),
            "max_analytic_orientation_error_rad": max(r["analytic_orientation_error_rad"] for r in selected),
            "max_target_position_error_m": max(r["target_position_error_m"] for r in selected),
            "max_fd_velocity_error_mps": max(r["fd_velocity_error_mps"] for r in selected),
            "max_fd_angular_velocity_error_radps": max(r["fd_angular_velocity_error_radps"] for r in selected),
            "separation_detected": scenario == "separation" and all(
                not r["contact"] and r["center_clearance_m"] > 0.01
                for r in selected if WARMUP + 153 <= r["physics_step"] <= WARMUP + 160
            ),
        })
    return rows, {"mode": mode, "scenario": scenario, "env_metrics": metrics}


def main() -> None:
    """Build a production-parameter deck and simple box, then persist A/B traces and metrics."""
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cfg = QuadcopterShipLandingPhysicalDeckAttitudeEnvCfg()
    sim_cfg = cfg.sim.replace(device=args.device, use_fabric=not args.disable_fabric)
    sim = SimulationContext(sim_cfg)
    if args.gpu_cpu_readback:
        if args.device != "cpu" or args.target_api != "tensor":
            raise ValueError("GPU CPU-readback candidate requires --device cpu --target-api tensor")
        # Context construction calls set_physics_sim_device; configure after that call,
        # before scene creation/play, so no later cuda-device call suppresses readback.
        SimulationManager.enable_gpu_dynamics(True)
        SimulationManager.set_broadphase_type("GPU")
        carb.settings.get_settings().set_int("/physics/cudaDevice", 0)
        carb.settings.get_settings().set_bool("/physics/suppressReadback", False)
    scene_cfg = InteractiveSceneCfg(num_envs=args.num_envs, env_spacing=2.5, replicate_physics=True)
    scene_cfg.deck = cfg.deck.replace(prim_path="{ENV_REGEX_NS}/Deck")
    scene_cfg.body = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Body",
        spawn=sim_utils.CuboidCfg(
            size=(0.06, 0.06, 0.04),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.032),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.005, rest_offset=0.0),
            physics_material=cfg.deck.spawn.physics_material.copy(),
            activate_contact_sensors=True,
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.345)),
    )
    scene_cfg.contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Deck", filter_prim_paths_expr=["{ENV_REGEX_NS}/Body"],
        history_length=3, update_period=0.0,
    )
    scene = InteractiveScene(scene_cfg)
    sim.reset()
    backend = {
        "gpu_dynamics": SimulationManager.is_gpu_dynamics_enabled(),
        "broadphase": SimulationManager.get_broadphase_type(),
        "suppress_readback": carb.settings.get_settings().get_as_bool("/physics/suppressReadback"),
        "simulation_device": sim.device,
        "tensor_backend": type(scene["deck"].root_physx_view._backend).__module__,
        "transform_device": str(scene["deck"].root_physx_view.get_transforms().device),
        "velocity_device": str(scene["deck"].root_physx_view.get_velocities().device),
        "contact_device": str(scene["contact"].data.force_matrix_w.device),
    }
    (args.output_dir / "backend.json").write_text(json.dumps(backend, indent=2) + "\n")
    if args.gpu_cpu_readback and not (
        backend["gpu_dynamics"] and backend["broadphase"] == "GPU"
        and not backend["suppress_readback"] and backend["transform_device"] == "cpu"
    ):
        raise RuntimeError(f"GPU CPU-readback candidate configuration overridden: {backend}")
    print("USD deck transform ops:", scene.stage.GetPrimAtPath("/World/envs/env_0/Deck").GetAttribute("xformOpOrder").Get(), flush=True)
    summaries = []
    with gzip.open(args.output_dir / "timeseries.csv.gz", "wt", newline="") as stream:
        writer = None
        for scenario in args.scenarios or SCENARIOS:
            for mode in ("policy_rate_absolute_v0", "physics_rate_kinematic_v1"):
                rows, summary = run_case(sim, scene, scenario, mode, cfg)
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                    writer.writeheader()
                writer.writerows(rows)
                summaries.append(summary)
                print(json.dumps(summary), flush=True)
    result = {
        "num_envs": args.num_envs, "device": args.device, "target_api": args.target_api,
        "backend": backend,
        "gpu_cpu_readback_candidate": args.gpu_cpu_readback,
        "use_fabric": sim_cfg.use_fabric,
        "flush_usd": args.flush_usd,
        "qualification_scope": "GPU candidate" if args.gpu_cpu_readback or args.device != "cpu" else "CPU reference only",
        "production_mode_implemented": False,
        "physics_dt_s": DT, "decimation": DECIMATION,
        "warmup_steps": WARMUP, "total_steps_per_case": STEPS,
        "contact_force_threshold_n": cfg.contact_force_threshold,
        "body_mass_kg": 0.032, "body_size_m": [0.06, 0.06, 0.04],
        "deck_size_m": list(cfg.deck.spawn.size),
        "deck_material": cfg.deck.spawn.physics_material.to_dict(),
        "deck_collision": cfg.deck.spawn.collision_props.to_dict(),
        "deck_rigid": cfg.deck.spawn.rigid_props.to_dict(),
        "cases": summaries,
    }
    result["qualification"] = qualify_probe(result)
    (args.output_dir / "summary.json").write_text(json.dumps(result, indent=2, default=str) + "\n")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "runtime_error.json").write_text(json.dumps({
            "device": args.device, "target_api": args.target_api,
            "error": str(error), "traceback": traceback.format_exc(),
            "qualified": False,
        }, indent=2) + "\n")
        traceback.print_exc()
        raise
    finally:
        context = SimulationContext.instance()
        if context is not None:
            context.clear_all_callbacks()
            context.clear_instance()
        app.close()
