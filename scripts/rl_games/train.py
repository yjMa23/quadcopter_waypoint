"""Train rl_games agents for the quadcopter_waypoint external project.

The official Isaac Lab training script must launch Isaac Sim before importing task modules that depend on USD/pxr.
This wrapper injects the external task registration at Isaac Lab's extension placeholder, preserving the official launch order.
"""

from pathlib import Path

ISAACLAB_ROOT = Path.home() / "IsaacLab"
OFFICIAL_SCRIPT = ISAACLAB_ROOT / "scripts/reinforcement_learning/rl_games/train.py"

source = OFFICIAL_SCRIPT.read_text()
source = source.replace(
    "# PLACEHOLDER: Extension template (do not remove this comment)",
    "import quadcopter_waypoint.tasks  # noqa: F401",
)
source = source.replace(
    'parser.add_argument("--max_iterations", type=int, default=None, help="RL Policy training iterations.")',
    'parser.add_argument("--max_iterations", type=int, default=None, help="RL Policy training iterations.")\n'
    'parser.add_argument("--save_initial_checkpoint", type=str, default=None, '
    'help="Optional path to save the exact scratch agent before any PPO update.")',
)
source = source.replace(
    "runner.load(agent_cfg)",
    "from quadcopter_waypoint.imitation.actor_preserving_agent import register_actor_preserving_runner\n"
    "    register_actor_preserving_runner(runner)\n"
    "    runner.load(agent_cfg)\n"
    "    if args_cli.save_initial_checkpoint is not None:\n"
    "        if args_cli.checkpoint is not None:\n"
    "            raise ValueError('--save_initial_checkpoint is only valid for scratch training')\n"
    "        original_create = runner.algo_factory.create\n"
    "        def create_with_initial_checkpoint(*factory_args, **factory_kwargs):\n"
    "            agent = original_create(*factory_args, **factory_kwargs)\n"
    "            from pathlib import Path\n"
    "            initial_path = Path(args_cli.save_initial_checkpoint).expanduser().resolve()\n"
    "            initial_path.parent.mkdir(parents=True, exist_ok=True)\n"
    "            agent.save(str(initial_path))\n"
    "            print(f'[INFO]: Saved exact pre-update scratch checkpoint to: {initial_path}')\n"
    "            return agent\n"
    "        runner.algo_factory.create = create_with_initial_checkpoint",
)

code = compile(source, str(OFFICIAL_SCRIPT), "exec")
exec_globals = {"__name__": "__main__", "__file__": str(OFFICIAL_SCRIPT)}
exec(code, exec_globals)
