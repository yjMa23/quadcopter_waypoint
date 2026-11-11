"""Shared local Isaac bootstrap and checked worker protocol for v2 command-line entrypoints."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "source/quadcopter_waypoint"))
sys.path.insert(0, str(ROOT / "scripts/rl_games"))


def launch_worker(role):
    """Run one Kit worker and require its saved completion evidence, since Kit can mask exit codes."""
    if os.environ.get("LANDING_V2_WORKER") == "1":
        return False
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--output-dir", type=Path, required=True)
    args, _ = parser.parse_known_args()
    summary = args.output_dir / "summary.json"
    if summary.exists():
        raise FileExistsError(f"Refusing overwrite: {summary}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment["LANDING_V2_WORKER"] = "1"
    result = subprocess.run(
        [sys.executable, sys.argv[0], *sys.argv[1:]], env=environment
    )
    if not summary.exists():
        summary.write_text(
            json.dumps(
                dict(
                    run_completed=False,
                    runtime_error="Worker exited before evidence",
                    exit_code=result.returncode,
                ),
                indent=2,
            )
        )
    saved = json.loads(summary.read_text())
    raise SystemExit(0 if result.returncode == 0 and saved.get("run_completed") else 1)


def bootstrap(extra=None):
    """Start AppLauncher before importing the explicit v2 task; return arguments, app and gym env."""
    from isaaclab.app import AppLauncher
    from _isaaclab_launcher import install_namespace_guard

    install_namespace_guard()
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--profile", default="combined_warm")
    parser.add_argument(
        "--state-source",
        choices=("sensor_emulated", "ideal_state"),
        default="sensor_emulated",
    )
    parser.add_argument("--seed", type=int, default=2000)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--video", action="store_true")
    if extra:
        extra(parser)
    AppLauncher.add_app_launcher_args(parser)
    parser.set_defaults(device="cpu")
    args = parser.parse_args()
    if hasattr(args, "sim_device"):
        args.device = args.sim_device
    if args.video:
        args.enable_cameras = True
    app = AppLauncher(args).app
    os.environ["QUADCOPTER_TASK_SET"] = "landing_v2"
    import torch

    torch.set_num_threads(
        1
    )  # Small CPU batches otherwise spend time in thread-pool dispatch.
    import gymnasium as gym
    import quadcopter_waypoint.tasks
    from quadcopter_waypoint.tasks.direct.ship_landing_v2.env_cfg import (
        ShipLandingV2Cfg,
    )
    from quadcopter_waypoint.landing_v2.contracts import TASK_ID

    cfg = ShipLandingV2Cfg()
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = args.device
    cfg.seed = args.seed
    cfg.profile = args.profile
    cfg.state_source = args.state_source
    cfg.log_mode = "eval"
    cfg.scenario_seeds = list(range(args.seed, args.seed + args.num_envs))
    cfg.viewer.eye = (2.5, 2.5, 1.8)
    cfg.viewer.lookat = (0.0, 0.0, 0.4)
    env = gym.make(TASK_ID, cfg=cfg, render_mode="rgb_array" if args.video else None)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    return args, app, env
