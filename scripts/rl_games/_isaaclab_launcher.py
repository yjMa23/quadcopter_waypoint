"""Resolve and strictly patch official entrypoints without launching Kit."""
import importlib.util
import os
from pathlib import Path


def resolve_isaaclab_root() -> Path:
    """Return a validated Lab repository, preferring explicit ISAACLAB_ROOT."""
    explicit = os.environ.get("ISAACLAB_ROOT")
    candidates = []
    if explicit:
        candidates.append(Path(explicit).expanduser().resolve())
    else:
        spec = importlib.util.find_spec("isaaclab")
        if spec is not None and spec.origin:
            candidates.extend(Path(spec.origin).resolve().parents)
        candidates.append(Path.home() / "IsaacLab")
    for root in candidates:
        if all((root / f"scripts/reinforcement_learning/rl_games/{role}.py").is_file()
               for role in ("train", "play")):
            return root
    raise FileNotFoundError(f"ISAACLAB_ROOT must contain official rl_games train.py and play.py; checked {candidates}")


def replace_once(source: str, anchor: str, replacement: str) -> str:
    """Replace one required anchor; reject missing or ambiguous script versions."""
    count = source.count(anchor)
    if count != 1:
        raise ValueError(f"official script anchor {anchor!r}: expected exactly one, found {count}")
    return source.replace(anchor, replacement, 1)


def prepare_official_script(source: str, role: str) -> str:
    """Inject registration after AppLauncher and preserve official train/play order."""
    if role not in ("train", "play"):
        raise ValueError(f"Unknown launcher role: {role}")
    patches = [
        (
            '# PLACEHOLDER: Extension template (do not remove this comment)',
            (
                'import quadcopter_waypoint.tasks  # noqa: F401'
            ),
        ),
        (
            'parser.add_argument("--max_iterations", type=int, default=None, help="RL Policy training iterations.")',
            (
                'parser.add_argument("--max_iterations", type=int, default=None, help="RL Policy training iterations.")\n'
                'parser.add_argument("--save_initial_checkpoint", type=str, default=None, help="Optional path to save the exact scratch agent before any PPO update.")'
            ),
        ),
        (
            'runner.load(agent_cfg)',
            (
                'from quadcopter_waypoint.imitation.actor_preserving_agent import register_actor_preserving_runner\n'
                '    register_actor_preserving_runner(runner)\n'
                '    runner.load(agent_cfg)\n'
                '    if args_cli.save_initial_checkpoint is not None:\n'
                '        if args_cli.checkpoint is not None:\n'
                "            raise ValueError('--save_initial_checkpoint is only valid for scratch training')\n"
                '        original_create = runner.algo_factory.create\n'
                '        def create_with_initial_checkpoint(*factory_args, **factory_kwargs):\n'
                '            agent = original_create(*factory_args, **factory_kwargs)\n'
                '            from pathlib import Path\n'
                '            initial_path = Path(args_cli.save_initial_checkpoint).expanduser().resolve()\n'
                '            initial_path.parent.mkdir(parents=True, exist_ok=True)\n'
                '            agent.save(str(initial_path))\n'
                "            print(f'[INFO]: Saved exact pre-update scratch checkpoint to: {initial_path}')\n"
                '            return agent\n'
                '        runner.algo_factory.create = create_with_initial_checkpoint'
            ),
        ),
    ]
    source = replace_once(source, *patches[0])
    if role == "train":
        source = replace_once(source, *patches[1])
        source = replace_once(source, *patches[2])
    else:
        source = replace_once(source, "runner.load(agent_cfg)",
            "from quadcopter_waypoint.imitation.actor_preserving_agent import register_actor_preserving_runner\n"
            "    register_actor_preserving_runner(runner)\n    runner.load(agent_cfg)")
    return source


def launch(role: str) -> None:
    """Execute the validated official script as main; USD imports stay after startup."""
    script = resolve_isaaclab_root() / f"scripts/reinforcement_learning/rl_games/{role}.py"
    source = prepare_official_script(script.read_text(), role)
    exec(compile(source, str(script), "exec"), {"__name__": "__main__", "__file__": str(script)})
