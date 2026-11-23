#!/usr/bin/env python3
"""Plan and explicitly run an isolated, pinned px4_msgs native build."""

import argparse
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

SOURCE_URL = "https://github.com/PX4/px4_msgs.git"
SOURCE_REF = "release/1.16"
SOURCE_COMMIT = "392e831c1f659429ca83902e66820d7094591410"
OWNER_ROOT = Path("/home/wlsea1/.devspace/worktrees/quadcopter_waypoint-3cc8ef01/.dual_ai_runtime/rl_campaign/native_builds/px4_msgs_v1")
HUMBLE_SETUP = Path("/opt/ros/humble/setup.bash")
KNOWN_ROOT_ENTRIES = {"src", "build", "install", "log", "native_build_report.json"}


def build_plan(work_root: Path) -> dict:
    """Return the deterministic build plan for the absolute work_root path."""
    root = Path(work_root).absolute()
    return {
        "schema_version": 1,
        "goal": "PX4_MSGS_PINNED_NATIVE_BUILD_V1",
        "source_url": SOURCE_URL,
        "source_ref": SOURCE_REF,
        "source_commit": SOURCE_COMMIT,
        "work_root": str(root),
        "build_action": "REQUIRES_EXPLICIT_EXECUTE",
        "system_install": "FORBIDDEN",
        "max_clone_seconds": 180,
        "max_build_seconds": 360,
        "max_workers": 2,
        "native_checkout": "NOT_RUN",
        "native_messages_build": "NOT_RUN",
        "native_px4_sih": "NOT_RUN",
        "native_transport": "NOT_RUN",
        "sitl_flight": "NOT_RUN",
        "final_method": "NOT_COMPLETE",
        "experiments": {"policy_inference": 0, "rl_attempts": 0, "physics_samples": 0, "training": 0},
    }


def _stable_json(value: dict) -> str:
    """Serialize a report or plan with stable, finite JSON formatting."""
    return json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"


def _validate_root(work_root: Path, allowed_root: Path = OWNER_ROOT) -> Path:
    """Validate the dedicated leaf and reject symlinks or unexpected contents."""
    root = Path(work_root).absolute()
    allowed = Path(allowed_root).absolute()
    if root != allowed or ".." in Path(work_root).parts:
        raise ValueError("work root must be the dedicated px4_msgs_v1 owner path")
    current = root
    while not current.exists():
        current = current.parent
    for path in (current, *current.parents):
        if path.is_symlink():
            raise ValueError("work root ancestry must not contain symlinks")
    if root.exists():
        if root.is_symlink() or not root.is_dir():
            raise ValueError("work root must be a real directory")
        unknown = {entry.name for entry in root.iterdir()} - KNOWN_ROOT_ENTRIES
        if unknown:
            raise ValueError("work root contains unexpected entries: " + ", ".join(sorted(unknown)))
        # A symlink anywhere below the controlled leaf could redirect later writes.
        if any(path.is_symlink() for path in root.rglob("*")):
            raise ValueError("work root must not contain symlinks")
    return root


def _run_phase(command, cwd, timeout, env, run):
    """Run one bounded command and return auditable result fields."""
    started = time.monotonic()
    try:
        result = run(command, cwd=cwd, text=True, capture_output=True, timeout=timeout,
                     check=False, env=env)
        return {"command": command, "returncode": result.returncode,
                "elapsed_seconds": round(time.monotonic() - started, 3),
                "stdout": result.stdout, "stderr": result.stderr}
    except subprocess.TimeoutExpired as error:
        return {"command": command, "returncode": None,
                "elapsed_seconds": round(time.monotonic() - started, 3),
                "stdout": error.stdout or "", "stderr": error.stderr or "", "timeout": True}


def execute_build(work_root: Path, *, run=subprocess.run, which=shutil.which,
                  disk_usage=shutil.disk_usage, setup_path: Path = HUMBLE_SETUP,
                  allowed_root: Path = OWNER_ROOT) -> dict:
    """Execute the pinned owner build; return BLOCKED/FAIL unless evidence is complete."""
    root = _validate_root(work_root, allowed_root)
    report = {**build_plan(root), "status": "BLOCKED", "reason": "prerequisite check failed",
              "observed_commit": None, "artifact": None, "phases": []}
    missing = [name for name in ("git", "colcon") if which(name) is None]
    if not Path(setup_path).is_file():
        missing.append(str(setup_path))
    existing_anchor = root if root.exists() else root.parent
    while not existing_anchor.exists():
        existing_anchor = existing_anchor.parent
    if disk_usage(existing_anchor).free < 3 * 1024 ** 3:
        missing.append("3 GiB free disk")
    if missing:
        report["reason"] = "missing prerequisites: " + ", ".join(missing)
        return report

    root.mkdir(parents=True, exist_ok=True)
    source = root / "src" / "px4_msgs"
    env = os.environ.copy()
    env.update({"CMAKE_BUILD_PARALLEL_LEVEL": "2", "MAKEFLAGS": "-j2", "COLCON_DEFAULTS_FILE": ""})
    if not source.exists():
        (root / "src").mkdir(exist_ok=True)
        clone = ["git", "clone", "--depth=1", "--single-branch", "--branch", SOURCE_REF,
                 "--", SOURCE_URL, str(source)]
        phase = _run_phase(clone, root, 180, env, run)
        report["phases"].append(phase)
        if phase["returncode"] != 0:
            report["reason"] = "clone timed out" if phase.get("timeout") else "clone failed"
            _write_report(root, report)
            return report
    elif not (source / ".git").exists():
        report["reason"] = "existing source is not a git checkout"
        _write_report(root, report)
        return report

    head = _run_phase(["git", "rev-parse", "HEAD"], source, 30, env, run)
    report["phases"].append(head)
    observed = head["stdout"].strip() if head["returncode"] == 0 else None
    report["observed_commit"] = observed
    if observed != SOURCE_COMMIT:
        report["reason"] = "source commit mismatch"
        _write_report(root, report)
        return report

    build_text = ("source /opt/ros/humble/setup.bash && colcon build --packages-select px4_msgs "
                  "--base-paths src --build-base build --install-base install --log-base log "
                  "--executor sequential")
    build = _run_phase(["bash", "-lc", build_text], root, 360, env, run)
    report["phases"].append(build)
    artifact = root / "install" / "px4_msgs" / "share" / "px4_msgs" / "package.sh"
    report["artifact"] = {"path": str(artifact), "exists": artifact.is_file()}
    if build["returncode"] == 0 and artifact.is_file():
        report.update({"status": "PASS", "reason": "pinned message definitions built",
                       "native_checkout": "PASS", "native_messages_build": "PASS"})
    else:
        report["status"] = "FAIL"
        report["reason"] = ("build timed out" if build.get("timeout") else
                            "build failed" if build["returncode"] != 0 else "build artifact missing")
    _write_report(root, report)
    return report


def _write_report(root: Path, report: dict) -> None:
    """Write the execution report only inside the validated build root."""
    (root / "native_build_report.json").write_text(_stable_json(report), encoding="utf-8")


def main(argv=None) -> int:
    """Provide no-op plan output or a separately selected explicit execution mode."""
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--plan", action="store_true", help="print the plan (default)")
    modes.add_argument("--execute", action="store_true", help="run the owner-side native build")
    parser.add_argument("--work-root", type=Path, default=OWNER_ROOT)
    parser.add_argument("--output-plan", type=Path)
    args = parser.parse_args(argv)
    if args.execute and args.output_plan:
        parser.error("--output-plan is only valid in plan mode")
    if args.execute:
        result = execute_build(args.work_root)
        print(_stable_json(result), end="")
        return 0 if result["status"] == "PASS" else 1
    plan = build_plan(args.work_root)
    text = _stable_json(plan)
    if args.output_plan:
        args.output_plan.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
