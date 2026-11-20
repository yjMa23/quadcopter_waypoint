"""Quota-balanced public-step evaluation shared by CLI and learning validation."""

import csv
import gzip
import json
import subprocess
from pathlib import Path


def _evaluation_config(config):
    """Serialize an SDK config copy, with string wave seed keys only for the output artifact."""
    waves = getattr(config, "sea_waves", None)
    if waves is not None:
        config = config.replace(sea_waves={str(seed): wave for seed, wave in waves.items()})
    return config.to_dict()


def evaluate(
    env, profile, policy, episodes, seed, output, video=False, log_mode="eval", *, ledger=None, panel=None,
    profile_options=None,
):
    """Collect quotas from public steps; optionally pass frozen inputs to profile selection."""
    import numpy as np
    import torch
    from quadcopter_waypoint.landing_v2.baselines import baseline_action

    task = env.unwrapped
    if ledger and task.num_envs != 1:
        raise ValueError("Budgeted recovery evaluation requires num_envs=1")
    output.mkdir(parents=True, exist_ok=True)
    seeds = list(range(seed, seed + episodes))
    task.set_profile(profile, seeds, **(profile_options or {}))
    task.cfg.log_mode = log_mode
    obs, _ = env.reset(seed=seed)
    quota = [
        episodes // task.num_envs + (i < episodes % task.num_envs)
        for i in range(task.num_envs)
    ]
    counts = [0] * task.num_envs
    rows = []
    frames = []
    admitted_seed = None
    if video:
        for _ in range(5):
            frame = env.render()
            if np.any(frame):
                break
        if not np.any(frame):
            raise RuntimeError("Empty RGB stream")
    with gzip.open(output / "trace.jsonl.gz", "wt") as trace, torch.no_grad():
        for step in range(250 * max(quota) + 10):
            if ledger and admitted_seed is None:
                admitted_seed = seeds[counts[0]]
                ledger.admit_episode(panel, profile, admitted_seed)
            action = (
                policy.action(obs["policy"])
                if hasattr(policy, "action")
                else baseline_action(obs["policy"], policy)
            )
            if video:
                frames.append(env.render())
            before = obs["policy"].clone()
            if not torch.isfinite(action).all() or action.shape != (task.num_envs, 4) or (action.abs() > 1).any():
                raise ValueError("Invalid evaluation action protocol")
            if ledger:
                ledger.evaluation_step(panel, profile, admitted_seed, returned=False)
            obs, reward, term, trunc, info = env.step(action)
            if ledger:
                ledger.evaluation_step(panel, profile, admitted_seed, returned=True)
                done = bool((term | trunc)[0])
                if done != bool(info["episodes"]):
                    raise ValueError("Evaluation done/terminal evidence mismatch")
            if log_mode != "train":
                trace.write(
                    json.dumps(
                        dict(
                            step=step,
                            observation=before.tolist(),
                            action=action.tolist(),
                            reward=reward.tolist(),
                            physics=info["physics"],
                        )
                    )
                    + "\n"
                )
            for row in info["episodes"]:
                i = row["env_id"]
                if counts[i] < quota[i]:
                    rows.append(row)
                    counts[i] += 1
                    if ledger:
                        if row["scenario_seed"] != admitted_seed:
                            raise ValueError("Evaluation scene seed mismatch")
                        ledger.finish_episode(panel, profile, admitted_seed, row["success"])
                        admitted_seed = None
            if counts == quota:
                if video and "terminal_frame" in info:
                    frames.append(info["terminal_frame"])
                break
        else:
            raise RuntimeError("Quota completion deadline exceeded")
    if frames:
        import imageio.v2 as imageio

        imageio.mimwrite(output / "rollout.mp4", frames, fps=25)
    (output / "episodes.json").write_text(json.dumps(rows, indent=2))
    with (output / "episodes.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = dict(
        run_completed=True,
        num_envs=task.num_envs,
        simulator_transitions=(step + 1) * task.num_envs,
        profile=profile,
        episodes=len(rows),
        agent_success=sum(r["success"] for r in rows),
        reasons={
            x: sum(r["reason"] == x for r in rows) for x in {r["reason"] for r in rows}
        },
        mean_return=float(np.mean([r["return_"] for r in rows])),
        scenario_seeds=seeds,
        quota=quota,
        qualification="SIM_MODEL_ONLY",
        state_source=task.cfg.state_source,
    )
    (output / "manifest.json").write_text(
        json.dumps(
            dict(
                source_commit=subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], text=True
                ).strip(),
                command=__import__("sys").argv,
                config=_evaluation_config(task.cfg),
                contract=task.contract,
                torch_threads=torch.get_num_threads(),
                oracle_state=task.cfg.state_source == "ideal_state",
                physics="cpu",
                log_mode=log_mode,
                profile_config=task.trajectory.cfg,
            ),
            indent=2,
            default=str,
        )
    )
    (output / "summary.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)
    return result
