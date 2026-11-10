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
        if all(
            (root / f"scripts/reinforcement_learning/rl_games/{role}.py").is_file()
            for role in ("train", "play")
        ):
            return root
    raise FileNotFoundError(
        f"ISAACLAB_ROOT must contain official rl_games train.py and play.py; checked {candidates}"
    )


def replace_once(source: str, anchor: str, replacement: str) -> str:
    """Replace one required anchor; reject missing or ambiguous script versions."""
    count = source.count(anchor)
    if count != 1:
        raise ValueError(
            f"official script anchor {anchor!r}: expected exactly one, found {count}"
        )
    return source.replace(anchor, replacement, 1)


def prepare_official_script(source: str, role: str) -> str:
    """Inject registration after AppLauncher and preserve official train/play order."""
    if role not in ("train", "play"):
        raise ValueError(f"Unknown launcher role: {role}")
    patches = [
        (
            "# PLACEHOLDER: Extension template (do not remove this comment)",
            ("import quadcopter_waypoint.tasks  # noqa: F401"),
        ),
        (
            'parser.add_argument("--max_iterations", type=int, default=None, help="RL Policy training iterations.")',
            (
                'parser.add_argument("--max_iterations", type=int, default=None, help="RL Policy training iterations.")\n'
                'parser.add_argument("--save_initial_checkpoint", type=str, default=None, help="Optional path to save the exact scratch agent before any PPO update.")'
            ),
        ),
        (
            "runner.load(agent_cfg)",
            (
                "from quadcopter_waypoint.imitation.actor_preserving_agent import register_actor_preserving_runner\n"
                "    register_actor_preserving_runner(runner)\n"
                "    runner.load(agent_cfg)\n"
                "    if args_cli.save_initial_checkpoint is not None:\n"
                "        if args_cli.checkpoint is not None:\n"
                "            raise ValueError('--save_initial_checkpoint is only valid for scratch training')\n"
                "        original_create = runner.algo_factory.create\n"
                "        def create_with_initial_checkpoint(*factory_args, **factory_kwargs):\n"
                '            """Save the exact scratch agent before updates; preserve factory arguments and result."""\n'
                "            agent = original_create(*factory_args, **factory_kwargs)\n"
                "            from pathlib import Path\n"
                "            initial_path = Path(args_cli.save_initial_checkpoint).expanduser().resolve()\n"
                "            initial_path.parent.mkdir(parents=True, exist_ok=True)\n"
                "            agent.save(str(initial_path))\n"
                "            print(f'[INFO]: Saved exact pre-update scratch checkpoint to: {initial_path}')\n"
                "            return agent\n"
                "        runner.algo_factory.create = create_with_initial_checkpoint"
            ),
        ),
    ]
    source = replace_once(source, *patches[0])
    if role == "train":
        source = replace_once(source, *patches[1])
        source = replace_once(source, *patches[2])
    else:
        source = replace_once(
            source,
            "runner.load(agent_cfg)",
            "from quadcopter_waypoint.imitation.actor_preserving_agent import register_actor_preserving_runner\n"
            "    register_actor_preserving_runner(runner)\n    runner.load(agent_cfg)",
        )
    source = replace_once(
        source,
        "    runner.load(agent_cfg)",
        "    from quadcopter_waypoint.imitation.reference_loop_agent import register_reference_loop_runner\n"
        "    register_reference_loop_runner(runner, env, env_cfg, agent_cfg)\n"
        "    runner.load(agent_cfg)",
    )
    return source


def launch(role: str) -> None:
    """Execute the validated official script as main; USD imports stay after startup."""
    from isaaclab.app import (
        AppLauncher,
    )  # Bootstrap official Kit paths without starting the application.

    install_namespace_guard()
    script = (
        resolve_isaaclab_root() / f"scripts/reinforcement_learning/rl_games/{role}.py"
    )
    source = prepare_official_script(script.read_text(), role)
    exec(
        compile(source, str(script), "exec"),
        {"__name__": "__main__", "__file__": str(script)},
    )


def clean_generated_modules(modules, roots):
    """Remove exact generated namespace markers from a process-local Kit module cache.

    Active extension roots supply real initializers if a marker was scanned first.
    Genuine SDK modules are never changed; source files are only read.
    """
    for name, filename in list(modules.items()):
        if name not in ("omni", "pxr") and not name.startswith(("omni.", "pxr.")):
            continue
        path = Path(filename)
        if (
            path.name != "__init__.py"
            or path.stat().st_size >= 100
            or path.read_text().strip() != "# Generated by 'isaacsim' package"
        ):
            continue
        del modules[name]
        for root in roots:
            candidate = Path(root).joinpath(*name.split("."), "__init__.py")
            if (
                candidate.is_file()
                and candidate.read_text().strip() != "# Generated by 'isaacsim' package"
            ):
                modules[name] = str(candidate)
                break


def install_namespace_guard():
    """Filter pre-existing VS Code markers in Kit's in-memory import cache, without SDK writes."""
    from omni.ext._impl import fast_importer

    if getattr(fast_importer, "_reference_loop_guard", False):
        return
    original = fast_importer._refresh_cache

    def refresh():
        """Refresh official extension paths, then preserve their intended namespace semantics."""
        original()
        clean_generated_modules(
            fast_importer._cache.modules, list(fast_importer.get_all_sys_paths())
        )

    fast_importer._refresh_cache = refresh
    fast_importer._reference_loop_guard = True


def run_checked_worker(argv):
    """Run this entrypoint in one Kit child and return failure on missing/failed saved experiment results."""
    import argparse
    import json
    import subprocess
    import sys

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--output-dir", type=Path)
    options, _ = parser.parse_known_args(argv)
    help_requested = "--help" in argv or "-h" in argv
    if not help_requested and options.output_dir is None:
        parser.error("--output-dir is required")
    summary = None if help_requested else options.output_dir / "summary.json"
    if summary is not None and summary.exists():
        raise FileExistsError(f"refusing to overwrite existing experiment {summary}")
    environment = os.environ.copy()
    environment["REFERENCE_LOOP_WORKER"] = "1"
    result = subprocess.run([sys.executable, sys.argv[0], *argv], env=environment)
    if help_requested:
        return result.returncode
    if not summary.exists():
        summary.parent.mkdir(parents=True, exist_ok=True)
        summary.write_text(
            json.dumps(
                dict(
                    status="FAIL",
                    runtime_error="worker exited before saving a summary",
                    returncode=result.returncode,
                ),
                indent=2,
            )
            + "\n"
        )
    saved = json.loads(summary.read_text())
    return (
        0
        if result.returncode == 0
        and saved.get("status") == "PASS"
        and not saved.get("runtime_error")
        else 1
    )
