#!/usr/bin/env python3
"""Run the versioned CPU reference task exclusively through public reset/step and observations."""
import argparse
import csv
import json
import sys
import traceback
from pathlib import Path

# Kit may exit Python with zero during close; the parent checks the saved experiment result.
if (
    __name__ == "__main__"
    and __import__("os").environ.get("REFERENCE_LOOP_WORKER") != "1"
):
    from _isaaclab_launcher import run_checked_worker

    raise SystemExit(run_checked_worker(sys.argv[1:]))

from _isaaclab_launcher import install_namespace_guard
from isaaclab.app import AppLauncher

install_namespace_guard()

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--profile",
    choices=("static_easy", "translation_easy", "heave_easy", "mixed_nominal"),
    default="static_easy",
)
parser.add_argument("--policy", choices=("baseline", "checkpoint"), default="baseline")
parser.add_argument("--checkpoint", type=Path)
parser.add_argument("--num_envs", type=int, choices=(1, 16), default=1)
parser.add_argument("--episodes", type=int, default=1)
parser.add_argument("--seed", type=int, default=145)
parser.add_argument("--output-dir", type=Path, required=True)
parser.add_argument("--video", action="store_true")
parser.add_argument("--check-integration", action="store_true")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.policy == "checkpoint" and args.checkpoint is None:
    parser.error("--policy checkpoint requires --checkpoint")
if args.video:
    args.enable_cameras = True
app = AppLauncher(args).app

import gymnasium as gym
import numpy as np
import torch
import isaaclab_tasks  # noqa: F401
import quadcopter_waypoint.tasks  # noqa: F401
from quadcopter_waypoint.tasks.direct.quadrotor_ship_landing_px4_reference_loop.quadrotor_ship_landing_px4_reference_loop_env import (
    QuadcopterShipLandingPx4ReferenceLoopEnvCfg,
)
from quadcopter_waypoint.utils.reference_landing_baseline import reference_action
from quadcopter_waypoint.utils.reference_loop_contract import TASK_ID, CONTRACT


def main():
    """Save all episode outcomes and trajectories, propagating runtime/acceptance errors to summary."""
    cfg = QuadcopterShipLandingPx4ReferenceLoopEnvCfg()
    cfg.sim.device = args.device
    cfg.scene.num_envs = args.num_envs
    cfg.seed = args.seed
    cfg.profile = args.profile
    cfg.debug_vis = False
    cfg.viewer.eye = (2.5, 2.5, 1.8)
    cfg.viewer.lookat = (0.0, 0.0, 0.4)
    env = gym.make(TASK_ID, cfg=cfg, render_mode="rgb_array" if args.video else None)
    output = args.output_dir
    manifest = dict(
        command=sys.argv,
        contract=CONTRACT,
        config=cfg.to_dict(),
        oracle=False,
        physics_device=args.device,
        policy=args.policy,
        seed=args.seed,
    )
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str) + "\n"
    )
    episodes = []
    trajectory = []
    frames = []
    try:
        obs, _ = env.reset(seed=args.seed)
        if args.check_integration:
            integration = check_integration(env)
            (output / "integration.json").write_text(
                json.dumps(integration, indent=2) + "\n"
            )
            obs, _ = env.reset(seed=args.seed)
        if args.policy == "checkpoint":
            from quadcopter_waypoint.utils.reference_loop_checkpoint import (
                FrozenReferencePolicy,
                checkpoint_metadata,
            )

            policy = FrozenReferencePolicy(
                args.checkpoint, checkpoint_metadata(cfg.to_dict())
            )
            (output / "checkpoint_load.json").write_text(
                json.dumps(policy.validation, indent=2) + "\n"
            )
        if args.video:
            # The lazy RGB annotator initially returns a blank frame. Warm rendering only,
            # without a physics step, so the recording includes the true initial condition.
            for _ in range(5):
                if np.any(env.render()):
                    break
            else:
                raise RuntimeError(
                    "RGB annotator remained blank before the first action"
                )
        with torch.inference_mode():
            for step in range(10000):
                action = (
                    reference_action(obs["policy"])
                    if args.policy == "baseline"
                    else policy.action(obs["policy"])
                )
                trajectory.append(
                    dict(
                        step=step,
                        observation=obs["policy"].tolist(),
                        action=action.tolist(),
                    )
                )
                if args.video:
                    frames.append(env.render())
                obs, reward, terminated, truncated, info = env.step(action)
                if (
                    not torch.isfinite(obs["policy"]).all()
                    or not torch.isfinite(reward).all()
                ):
                    raise RuntimeError("nonfinite rollout")
                trajectory[-1]["physics"] = info["reference_loop_physics"]
                rows = info.get("reference_loop_episodes", [])
                if len(rows) != int((terminated | truncated).sum()):
                    raise AssertionError(
                        "terminal snapshot count differs from done rows"
                    )
                episodes.extend(rows)
                if rows:
                    print(
                        json.dumps(
                            dict(
                                step=step,
                                episodes=len(episodes),
                                reasons=[r["reason"] for r in rows],
                            )
                        ),
                        flush=True,
                    )
                if len(episodes) >= args.episodes:
                    if args.video:
                        frames.append(info["reference_loop_terminal_frame"])
                    break
            else:
                raise RuntimeError(
                    "episode budget exhausted before requested completions"
                )
        if frames:
            import imageio.v2 as imageio

            imageio.mimwrite(
                output / f"{args.policy}_cpu_oracle-false_reference-loop-v1.mp4",
                frames,
                fps=25,
            )
        status = "PASS" if all(row["success"] for row in episodes) else "FAIL"
        return dict(
            status=status,
            episodes=len(episodes),
            successes=sum(row["success"] for row in episodes),
            success_rate=sum(row["success"] for row in episodes) / len(episodes),
            reasons={
                reason: sum(r["reason"] == reason for r in episodes)
                for reason in {r["reason"] for r in episodes}
            },
            contract=CONTRACT,
            oracle=False,
            policy=args.policy,
            profile=args.profile,
            seed=args.seed,
        )
    finally:
        (output / "episodes.json").write_text(json.dumps(episodes, indent=2) + "\n")
        (output / "trajectory.json").write_text(json.dumps(trajectory) + "\n")
        if episodes:
            with (output / "episodes.csv").open("w") as stream:
                writer = csv.DictWriter(
                    stream, fieldnames=list(episodes[0]), lineterminator="\n"
                )
                writer.writeheader()
                writer.writerows(episodes)
        env.close()


def check_integration(env):
    """Check selected public reset isolation and exact physics sample accounting using normal steps."""
    task = env.unwrapped
    ids = torch.tensor([15, 1] if args.num_envs == 16 else [0], device=args.device)
    untouched = torch.tensor(
        [i for i in range(args.num_envs) if i not in ids.tolist()],
        dtype=torch.long,
        device=args.device,
    )
    initial_observation = None
    first_reference = None
    for cycle in range(10):
        time_before = task.sim.current_time
        obs, _ = env.reset(seed=args.seed)
        assert task.sim.current_time == time_before
        if initial_observation is None:
            initial_observation = obs["policy"].clone()
        else:
            torch.testing.assert_close(
                obs["policy"], initial_observation, atol=0, rtol=0
            )
        assert (
            obs["policy"].shape == (args.num_envs, 42)
            and torch.isfinite(obs["policy"]).all()
        )
        for index in range(2 + cycle):
            obs, *_ = env.step(reference_action(obs["policy"]))
            if index == 0:
                if first_reference is None:
                    first_reference = obs["policy"][:, 28:35].clone()
                else:
                    torch.testing.assert_close(
                        obs["policy"][:, 28:35], first_reference, atol=0, rtol=0
                    )
        before = task.integration_state()
        env.reset(options={"env_ids": ids})
        after = task.integration_state()
        for key in before:
            torch.testing.assert_close(
                after[key][untouched],
                before[key][untouched],
                rtol=0,
                atol=0,
                equal_nan=True,
            )
        torch.testing.assert_close(
            after["sim_time"], before["sim_time"], atol=0, rtol=0
        )
        assert torch.count_nonzero(after["deck_twist"][ids]) == 0
        assert torch.count_nonzero(after["samples"][ids]) == 0
    obs, _ = env.reset(seed=args.seed)
    automatic = 0
    for _ in range(256):
        before = task.integration_state()
        obs, reward, term, trunc, info = env.step(reference_action(obs["policy"]))
        after = task.integration_state()
        continuing = ~(term | trunc)
        assert torch.isfinite(obs["policy"]).all() and torch.isfinite(reward).all()
        assert torch.all(
            after["samples"][continuing] - before["samples"][continuing] == 4
        )
        automatic += int((term | trunc).sum())
        for row in info["reference_loop_episodes"]:
            assert (
                row["samples"] > 0
                and row["terminal_observation"] != obs["policy"][row["env_id"]].tolist()
            )
    events = set()
    # Deliberate legal actions exercise normal done branches; no robot state or private lifecycle injection.
    for case in ("timeout", "failure"):
        obs, _ = env.reset(seed=args.seed)
        for _ in range(300):
            action = torch.zeros(args.num_envs, 4, device=args.device)
            if case == "failure":
                action[:, 0] = 1.0
                action[:, 2] = -1.0
                action[:, 3] = 1.0
            obs, _, term, trunc, info = env.step(action)
            if torch.any(term | trunc):
                assert torch.any(trunc) if case == "timeout" else torch.any(term)
                events.add(case)
                for row in info["reference_loop_episodes"]:
                    assert row["truncated"] == (row["reason"] == "timeout")
                    if case == "timeout":
                        assert abs(row["elapsed_s"] - task.max_episode_length_s) < 1e-7
                    assert (
                        row["terminal_observation"]
                        != obs["policy"][row["env_id"]].tolist()
                    )
                break
        else:
            raise AssertionError(f"{case} did not terminate")
    from isaaclab_rl.rl_games import RlGamesVecEnvWrapper

    wrapped = RlGamesVecEnvWrapper(env, "cpu", float("inf"), 1.0)
    for case in ("timeout", "failure"):
        wrapped.reset()
        for _ in range(300):
            action = torch.zeros(args.num_envs, 4, device=args.device)
            if case == "failure":
                action[:, 0] = 1.0
                action[:, 2] = -1.0
                action[:, 3] = 1.0
            _, _, done, info = wrapped.step(action)
            if done.any():
                assert "time_outs" in info
                assert torch.all(info["time_outs"][done] == (case == "timeout"))
                break
        else:
            raise AssertionError(f"official wrapper {case} did not terminate")
    assert automatic > 0
    return dict(
        status="PASS",
        reset_cycles=10,
        normal_steps=256,
        automatic_resets=automatic,
        branches=["success", *sorted(events)],
        exact_samples_per_step=4,
        partial_order=ids.tolist(),
        untouched_exact=True,
        history_independent_observation_and_first_reference=True,
        official_rl_games_timeouts="PASS",
    )


if __name__ == "__main__":
    args.output_dir.mkdir(parents=True, exist_ok=True)
    result = dict(status="FAIL", runtime_error="run did not complete")
    try:
        result = main()
    except Exception as error:
        traceback.print_exc()
        result = dict(
            status="FAIL", runtime_error=str(error), traceback=traceback.format_exc()
        )
    finally:
        (args.output_dir / "summary.json").write_text(
            json.dumps(result, indent=2) + "\n"
        )
        print(json.dumps(result), flush=True)
        app.close()
    raise SystemExit(0 if result["status"] == "PASS" else 1)
