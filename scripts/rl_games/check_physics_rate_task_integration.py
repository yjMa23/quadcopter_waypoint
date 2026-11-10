#!/usr/bin/env python3
"""Check native reset isolation, corrected motion and repeated real CPU task episodes."""

import argparse
import json
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--num_envs", type=int, choices=(1, 16), default=1)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--disable-fabric", action="store_true")
parser.add_argument("--reset-cycles", type=int, default=10)
parser.add_argument("--rollout-steps", type=int, default=256)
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
    """Read world meters/xyzw directly from PhysX, bypassing all Lab write caches."""
    return task._deck.root_physx_view.get_transforms().clone()


def snapshot(task) -> dict[str, torch.Tensor]:
    """Copy per-environment state used to detect partial-reset leakage without stepping physics."""
    return {
        "deck_pose": raw_pose(task),
        "deck_twist": task._deck.root_physx_view.get_velocities().clone(),
        "robot_pose": task._robot.root_physx_view.get_root_transforms().clone(),
        "robot_twist": task._robot.root_physx_view.get_root_velocities().clone(),
        "clock": task._deck_motion_time.clone(),
        "targets": task._deck_targets_xyzw.clone(),
        "reference": task._velocity_reference_w.clone(),
        "attitude_reference": task._attitude_reference_wxyz.clone(),
    }


def check_native_reset(task, ids: torch.Tensor) -> None:
    """Require zero native SI twist and enabled simulation after reset, without cache substitution."""
    assert torch.count_nonzero(task._deck.root_physx_view.get_velocities()[ids]) == 0
    assert torch.count_nonzero(task._deck.root_physx_view.get_disable_simulations()[ids]) == 0
    assert torch.count_nonzero(task._deck_motion_time[ids]) == 0
    pose, twist = task._deck_reference_state()
    torch.testing.assert_close(twist[ids], torch.zeros_like(twist[ids]), atol=0, rtol=0)
    torch.testing.assert_close(pose[ids][:, [0, 1, 2, 4, 5, 6, 3]], raw_pose(task)[ids], atol=0, rtol=0)


def solve_one_substep(task) -> None:
    """Advance exactly one ordinary physics substep and check raw endpoint and interval velocity."""
    task._apply_action()
    task.scene.write_data_to_sim()
    task.sim.step(render=False)
    task.scene.update(task.physics_dt)
    expected = task._compute_absolute_deck_state(task._robot._ALL_INDICES)[0]
    torch.testing.assert_close(raw_pose(task), expected[:, [0, 1, 2, 4, 5, 6, 3]], atol=1e-5, rtol=0)
    torch.testing.assert_close(task._deck.root_physx_view.get_velocities(),
                               task._deck_velocity_command_w, atol=2e-4, rtol=0)


def main() -> dict:
    """Test first motion, repeated full/subset resets, seeded history independence and automatic resets."""
    if args.reset_cycles < 2 or args.rollout_steps < 8:
        raise ValueError("Qualification requires at least two reset cycles and eight rollout steps")
    cfg = QuadcopterShipLandingPx4ContinuousStageEnvCfg()
    cfg.seed = 145
    cfg.sim.device = args.device
    cfg.sim.use_fabric = not args.disable_fabric
    cfg.scene.num_envs = args.num_envs
    cfg.debug_vis = False
    cfg.deck_motion_mode = "physics_rate_kinematic_v1"
    env = gym.make("Isaac-Quadcopter-ShipLanding-Px4ContinuousStage-Direct-v0", cfg=cfg)
    task = env.unwrapped
    try:
        action = torch.zeros(task.num_envs, 4, device=task.device)
        initial_observation = env.reset(seed=145)[0]["policy"].clone()
        check_native_reset(task, task._robot._ALL_INDICES)
        assert torch.any(task._deck_xy_velocity_w != 0), "Reset erased the sampled trajectory"
        before_clock, before_pose = task._deck_motion_time.clone(), raw_pose(task)
        task._pre_physics_step(action)
        initial_reference = task._velocity_reference_w.clone()
        torch.testing.assert_close(task._deck_motion_time, before_clock, atol=0, rtol=0)
        torch.testing.assert_close(raw_pose(task), before_pose, atol=0, rtol=0)
        task._apply_action()
        torch.testing.assert_close(raw_pose(task), before_pose, atol=0, rtol=0)
        task.scene.write_data_to_sim()
        task.sim.step(render=False)
        task.scene.update(task.physics_dt)
        expected = task._compute_absolute_deck_state(task._robot._ALL_INDICES)[0]
        torch.testing.assert_close(raw_pose(task), expected[:, [0, 1, 2, 4, 5, 6, 3]], atol=1e-5, rtol=0)
        ids = torch.tensor([15, 1] if task.num_envs == 16 else [0], device=task.device)
        untouched = torch.tensor([i for i in range(task.num_envs) if i not in ids.tolist()],
                                 dtype=torch.long, device=task.device)
        evidence = []
        for cycle in range(args.reset_cycles):
            for _ in range(2 + cycle):
                observations, reward, _, _, _ = env.step(action)
                assert torch.isfinite(observations["policy"]).all() and torch.isfinite(reward).all()
            before = snapshot(task)
            assert torch.count_nonzero(before["deck_twist"][ids]) > 0, "Test needs a moving prior episode"
            time_before = task.sim.current_time
            task._reset_idx(ids)
            assert task.sim.current_time == time_before, "Partial reset advanced global physics"
            check_native_reset(task, ids)
            after = snapshot(task)
            for key in before:
                torch.testing.assert_close(after[key][untouched], before[key][untouched], atol=0, rtol=0)
            evidence.append({"cycle": cycle, "selected": ids.tolist(),
                             "before_twist_w": before["deck_twist"][ids].tolist(),
                             "after_twist_w": after["deck_twist"][ids].tolist(),
                             "global_time_unchanged": True, "untouched_exactly_equal": True})
            task._pre_physics_step(action)
            solve_one_substep(task)
            time_before = task.sim.current_time
            observation = env.reset(seed=145)[0]["policy"]
            assert task.sim.current_time == time_before, "Full reset advanced global physics"
            check_native_reset(task, task._robot._ALL_INDICES)
            torch.testing.assert_close(observation, initial_observation, atol=0, rtol=0)
            task._pre_physics_step(action)
            torch.testing.assert_close(task._velocity_reference_w, initial_reference, atol=0, rtol=0)
            solve_one_substep(task)
        # Exercise the production auto-reset path, not only private/manual calls.
        # The first timeout is deliberate; subsequent terminations use normal task logic.
        task.episode_length_buf[ids] = task.max_episode_length - 1
        automatic_resets = 0
        for step in range(args.rollout_steps):
            before_counter = task._sim_step_counter
            before_clock = task._deck_motion_time.clone()
            observations, reward, terminated, truncated, _ = env.step(action)
            assert task._sim_step_counter - before_counter == task.cfg.decimation
            assert torch.isfinite(observations["policy"]).all() and torch.isfinite(reward).all()
            reset_ids = torch.nonzero(terminated | truncated, as_tuple=False).flatten()
            automatic_resets += reset_ids.numel()
            if step == 0:
                assert torch.all(truncated[ids]), "Deliberate timeout did not run production auto-reset"
            if reset_ids.numel():
                check_native_reset(task, reset_ids)
            continuing = ~(terminated | truncated)
            torch.testing.assert_close(task._deck_motion_time[continuing],
                                       before_clock[continuing] + task.step_dt, atol=3e-6, rtol=0)
            expected = task._compute_absolute_deck_state(task._robot._ALL_INDICES)[0]
            torch.testing.assert_close(raw_pose(task), expected[:, [0, 1, 2, 4, 5, 6, 3]], atol=1e-5, rtol=0)
        return {
            "status": "PASS", "num_envs": task.num_envs,
            "physics_dt_s": task.physics_dt, "policy_dt_s": task.step_dt,
            "full_reset": "PASS", "partial_reset": "PASS", "reset_cycles": args.reset_cycles,
            "native_twist_cleared": True, "global_reset_steps_added": 0,
            "reset_history_independent_observation_and_first_reference": True,
            "untouched_state_exactly_equal": True, "next_substep_pose_and_twist": "PASS",
            "rollout_policy_steps": args.rollout_steps, "automatic_resets": automatic_resets,
            "policy_does_not_advance_clock": True, "target_does_not_rewrite_actual_pose": True,
            "reset_twist_evidence": evidence,
            "landing_success_claim": False,
            "backend": {"gpu_dynamics": SimulationManager.is_gpu_dynamics_enabled(),
                        "broadphase": SimulationManager.get_broadphase_type(),
                        "suppress_readback": carb.settings.get_settings().get_as_bool("/physics/suppressReadback"),
                        "tensor_device": str(task._deck.root_physx_view.get_transforms().device)},
        }
    finally:
        env.close()


if __name__ == "__main__":
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = {"status": "FAIL", "error": "Run did not finish"}
    try:
        result = main()
    except Exception as error:
        result = {"status": "FAIL", "error": str(error), "traceback": traceback.format_exc()}
        traceback.print_exc()
    finally:
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps({key: value for key, value in result.items() if key != "reset_twist_evidence"}))
        app.close()
    raise SystemExit(0 if result["status"] == "PASS" else 1)
