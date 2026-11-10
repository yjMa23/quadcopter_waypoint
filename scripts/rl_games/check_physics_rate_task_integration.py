#!/usr/bin/env python3
"""Check corrected motion, real environment stepping and reset isolation on CPU."""

import argparse
import json
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--num_envs", type=int, choices=(1, 16), default=1)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--disable-fabric", action="store_true")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym
import torch
import carb
from isaacsim.core.simulation_manager import SimulationManager
import isaaclab_tasks  # noqa: F401
import quadcopter_waypoint.tasks  # noqa: F401
from quadcopter_waypoint.tasks.direct.quadrotor_ship_landing_px4_continuous_stage.quadrotor_ship_landing_px4_continuous_stage_env import (
    QuadcopterShipLandingPx4ContinuousStageEnvCfg,
)


def raw_pose(task) -> torch.Tensor:
    """Return raw PhysX world pose in meters/xyzw, bypassing Lab's write cache."""
    return task._deck.root_physx_view.get_transforms().clone()


def main() -> dict:
    """Run full/reset/subset checks on the real task and return measured checks; raise on failure."""
    cfg = QuadcopterShipLandingPx4ContinuousStageEnvCfg()
    cfg.sim.device = args.device
    cfg.sim.use_fabric = not args.disable_fabric
    cfg.scene.num_envs = args.num_envs
    cfg.debug_vis = False
    cfg.deck_motion_mode = "physics_rate_kinematic_v1"
    env = gym.make("Isaac-Quadcopter-ShipLanding-Px4ContinuousStage-Direct-v0", cfg=cfg)
    task = env.unwrapped
    try:
        env.reset(seed=145)
        assert torch.all(task._deck_motion_time == 0), "Full reset did not initialize the deck clock"
        assert torch.any(task._deck_xy_velocity_w != 0), "Reset lost the sampled translating trajectory"
        before_clock, before_pose = task._deck_motion_time.clone(), raw_pose(task)
        task._pre_physics_step(torch.zeros(task.num_envs, 4, device=task.device))
        torch.testing.assert_close(task._deck_motion_time, before_clock, atol=0, rtol=0)
        torch.testing.assert_close(raw_pose(task), before_pose, atol=0, rtol=0)
        sampled_pose, sampled_twist = task._deck_reference_state()
        torch.testing.assert_close(sampled_pose[:, [0, 1, 2, 4, 5, 6, 3]], before_pose, atol=0, rtol=0)
        torch.testing.assert_close(sampled_twist, task._deck.root_physx_view.get_velocities(), atol=0, rtol=0)
        # The actual task's physics path applies the action before each solve. Check
        # one substep, not just a policy interval that could hide a four-step jump.
        task._apply_action()
        torch.testing.assert_close(raw_pose(task), before_pose, atol=0, rtol=0)
        task.scene.write_data_to_sim()
        task.sim.step(render=False)
        task.scene.update(task.physics_dt)
        torch.testing.assert_close(task._deck_motion_time, torch.full_like(task._deck_motion_time, task.physics_dt))
        expected = task._compute_absolute_deck_state(task._robot._ALL_INDICES)[0]
        torch.testing.assert_close(raw_pose(task), expected[:, [0, 1, 2, 4, 5, 6, 3]], atol=1e-5, rtol=0)
        observations = None
        for _ in range(8):
            before = task._deck_motion_time.clone()
            observations, reward, terminated, truncated, _ = env.step(torch.zeros(task.num_envs, 4, device=task.device))
            assert not torch.any(terminated | truncated), "Unexpected termination during reset smoke"
            torch.testing.assert_close(task._deck_motion_time, before + task.step_dt, atol=1e-6, rtol=0)
            assert torch.isfinite(observations["policy"]).all() and torch.isfinite(reward).all()
        subset_result = "not applicable: single environment"
        reset_twist_evidence = {}
        if task.num_envs == 16:
            ids = torch.tensor([15, 1], device=task.device)
            untouched = torch.tensor([i for i in range(16) if i not in (15, 1)], device=task.device)
            before_pose = raw_pose(task)
            before_robot = task._robot.root_physx_view.get_root_transforms().clone()
            before_clock = task._deck_motion_time.clone()
            before_targets = task._deck_targets_xyzw.clone()
            before_twist = task._deck.root_physx_view.get_velocities().clone()
            args.output.with_suffix(".reset_native_state.json").write_text(json.dumps({
                "scope": "partial reset", "selected_env_ids": ids.tolist(),
                "native_twist_w_before_reset": before_twist[ids].tolist(),
                "first_episode_motion_checks": "PASS", "reset_acceptance": "NOT PASSED",
            }, indent=2) + "\n")
            task._reset_idx(ids)
            torch.testing.assert_close(raw_pose(task)[untouched], before_pose[untouched], atol=0, rtol=0)
            torch.testing.assert_close(task._robot.root_physx_view.get_root_transforms()[untouched], before_robot[untouched], atol=0, rtol=0)
            torch.testing.assert_close(task._deck_motion_time[untouched], before_clock[untouched], atol=0, rtol=0)
            torch.testing.assert_close(task._deck_targets_xyzw[untouched], before_targets[untouched], atol=0, rtol=0)
            reset_twist = task._deck.root_physx_view.get_velocities().clone()
            torch.testing.assert_close(reset_twist[untouched], before_twist[untouched], atol=0, rtol=0)
            reset_twist_evidence = {"before_reset_selected_twist_w": before_twist[ids].tolist(),
                                    "after_reset_selected_twist_w": reset_twist[ids].tolist()}
            assert torch.all(task._deck_motion_time[ids] == 0)
            task._apply_action()
            task.scene.write_data_to_sim()
            task.sim.step(render=False)
            task.scene.update(task.physics_dt)
            expected = task._compute_absolute_deck_state(task._robot._ALL_INDICES)[0]
            torch.testing.assert_close(raw_pose(task), expected[:, [0, 1, 2, 4, 5, 6, 3]], atol=1e-5, rtol=0)
            solved_twist = task._deck.root_physx_view.get_velocities().clone()
            torch.testing.assert_close(solved_twist, task._deck_velocity_command_w, atol=2e-4, rtol=0)
            reset_twist_evidence["first_solved_selected_twist_w"] = solved_twist[ids].tolist()
            reset_twist_evidence["first_solved_interval_twist_matches_target"] = True
            reset_twist_evidence["limitation"] = "Native CPU twist retains the previous interval at reset t=0 until the next solve; raw readback is not masked"
            subset_result = "PASS: reordered [15, 1], 14 untouched environments"
        args.output.with_suffix(".reset_native_state.json").write_text(json.dumps({
            "scope": "full reset", "native_twist_w_before_reset": task._deck.root_physx_view.get_velocities().tolist(),
            "first_episode_motion_checks": "PASS", "reset_acceptance": "NOT PASSED",
        }, indent=2) + "\n")
        env.reset(seed=145)
        assert torch.all(task._deck_motion_time == 0)
        return {"status": "PASS", "num_envs": task.num_envs, "physics_dt_s": task.physics_dt,
                "policy_dt_s": task.step_dt, "full_reset": "PASS", "partial_reset": subset_result,
                "physics_substep_clock": "PASS", "real_env_step": "PASS", "raw_motion": "PASS",
                "policy_does_not_advance_clock": "PASS", "target_does_not_rewrite_actual_pose": "PASS",
                "current_solved_reference_sampling": "PASS", "sampled_translation_retained": "PASS",
                "reset_twist_evidence": reset_twist_evidence,
                "backend": {"gpu_dynamics": SimulationManager.is_gpu_dynamics_enabled(),
                            "broadphase": SimulationManager.get_broadphase_type(),
                            "suppress_readback": carb.settings.get_settings().get_as_bool("/physics/suppressReadback"),
                            "tensor_frontend": type(task._deck.root_physx_view._frontend).__module__,
                            "tensor_backend": type(task._deck.root_physx_view._backend).__module__,
                            "tensor_device": str(task._deck.root_physx_view.get_transforms().device)}}
    finally:
        env.close()


if __name__ == "__main__":
    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        result = main()
    except Exception as error:
        result = {"status": "BLOCKED" if "reset twist isolation" in str(error) else "FAIL",
                  "error": str(error), "traceback": traceback.format_exc()}
        raise
    finally:
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        app.close()
