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


def launch_worker(role, extra=None):
    """Admit recovery before spawning one Kit worker; require evidence because Kit may mask errors."""
    if os.environ.get("LANDING_V2_WORKER") == "1":
        return False
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--output-dir", type=Path, required=True)
    args, _ = parser.parse_known_args()
    ledger = None
    if extra:
        parser = common_parser(extra)
        parser.add_argument("--headless", action="store_true")
        parser.add_argument("--device", default="cpu")
        checked, _ = parser.parse_known_args()
        from quadcopter_waypoint.landing_v2.learning_guard import (
            load_protocol, is_bounded, validate_recovery_args, BudgetLedger,
            prepare_recovery, source_fingerprint,
        )

        protocol = load_protocol(checked.experiment) if checked.experiment else {}
        if is_bounded(protocol):
            validate_recovery_args(checked, protocol, role)
            ledger = BudgetLedger(protocol)
            if (checked.output_dir / "summary.json").exists():
                raise FileExistsError("Recovery worker output already exists")
            try:
                prepare_recovery(protocol)
            except Exception as error:
                ledger.technical_stop(error)
                raise
            if role == "ppo":
                ledger.start_training(checked.arm, source_fingerprint())
            else:
                ledger.begin_panel(checked.panel, source_fingerprint())
        elif (getattr(checked, "arm", None) or getattr(checked, "panel", None)
              or getattr(checked, "ppo_warm_start", None)):
            raise ValueError("--arm/--panel are valid only for the frozen recovery protocol")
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
    if ledger and (result.returncode != 0 or not saved.get("run_completed")):
        ledger.technical_stop(saved.get("runtime_error", "Worker failed or interrupted"))
    raise SystemExit(0 if result.returncode == 0 and saved.get("run_completed") else 1)


def common_parser(extra=None):
    """Build physics-independent shared options so recovery admission runs before importing Kit."""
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
    return parser


def bootstrap(extra=None, *, after_launch=None):
    """Start Kit and optionally call an instrumentation hook before constructing the task."""
    from isaaclab.app import AppLauncher
    from _isaaclab_launcher import install_namespace_guard

    install_namespace_guard()
    parser = common_parser(extra)
    AppLauncher.add_app_launcher_args(parser)
    parser.set_defaults(device="cpu")
    args = parser.parse_args()
    if hasattr(args, "sim_device"):
        args.device = args.sim_device
    if args.video:
        args.enable_cameras = True
    app = AppLauncher(args).app
    if after_launch is not None:
        after_launch()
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
    protocol = None
    if getattr(args, "experiment", None):
        from quadcopter_waypoint.landing_v2.learning_guard import load_protocol, is_bounded

        candidate = load_protocol(args.experiment)
        if is_bounded(candidate):
            protocol = candidate
            if cfg.episode_length_s != 10.0 or cfg.sim.dt * cfg.decimation != .04:
                raise ValueError("Recovery task deadline/policy_dt mismatch")
    env = gym.make(TASK_ID, cfg=cfg, render_mode="rgb_array" if args.video else None)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if protocol:
        resolved = dict(episode_length_s=env.unwrapped.cfg.episode_length_s,
                        policy_dt=env.unwrapped.step_dt, max_episode_steps=env.unwrapped.max_episode_length)
        if resolved != dict(episode_length_s=10.0, policy_dt=.04, max_episode_steps=250):
            raise ValueError("Resolved environment time limits mismatch")
        (args.output_dir / "runtime_contract.json").write_text(json.dumps(resolved, indent=2))
    return args, app, env
