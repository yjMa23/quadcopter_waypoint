#!/usr/bin/env python3
"""Plan or perform an owner-side, pinned PX4 firmware-only build."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import tempfile
from typing import Any, Callable

SOURCE_URL = "https://github.com/PX4/PX4-Autopilot.git"
SOURCE_REF = "v1.16.0"
SOURCE_COMMIT = "6ea3539157ca358c70a515878b77077af7d4611d"
OWNER_ROOT = Path("/home/wlsea1/.devspace/worktrees/quadcopter_waypoint-3cc8ef01/.dual_ai_runtime/rl_campaign/native_builds/px4_sih_v1")
SOURCE_DIR = "PX4-Autopilot"
NINJA = Path("/home/wlsea1/miniconda3/pkgs/ninja-1.13.2-h171cf75_1/bin/ninja")
MAX_WORKERS = 2
BUILD_TIMEOUT = 1200
CLONE_TIMEOUT = 300
SUBMODULE_TIMEOUT = 900
AUDIT_TIMEOUT = 120
MIN_FREE_BYTES = 10 * 1024**3
MIN_MEMORY_BYTES = 2 * 1024**3
ALLOWED_ROOT_ENTRIES = {SOURCE_DIR, "audit.json", "build.log"}


def build_plan(work_root: Path = OWNER_ROOT) -> dict[str, Any]:
    """Return the deterministic, side-effect-free build plan for work_root."""
    return {
        "schema_version": 1,
        "goal": "PX4_SIH_PINNED_NATIVE_BUILD_V1",
        "source_url": SOURCE_URL,
        "source_ref": SOURCE_REF,
        "source_commit": SOURCE_COMMIT,
        "work_root": str(Path(work_root).absolute()),
        "build_action": "REQUIRES_EXPLICIT_EXECUTE",
        "system_install": "FORBIDDEN",
        "submodules": "PINNED_BY_SUPERPROJECT_GITLINKS",
        "max_workers": MAX_WORKERS,
        "max_build_seconds": BUILD_TIMEOUT,
        "native_px4_binary": "NOT_RUN",
        "native_sih_runtime": "NOT_RUN",
        "native_dds_transport": "NOT_RUN",
        "flight_response": "NOT_RUN",
        "research_model": "28.2g Isaac model NOT qualified",
        "final_method": "NOT_COMPLETE",
        "experiments": {"policy_inference": 0, "rl_attempts": 0, "physics_samples": 0, "training": 0},
    }


def stable_json(value: Any) -> str:
    """Serialize JSON deterministically for CLI and audit output."""
    return json.dumps(value, indent=2, sort_keys=True) + "\n"


def persist_audit(root: Path, report: dict[str, Any]) -> None:
    """Atomically persist report unless audit.json is a symlink or non-regular file."""
    destination = root / "audit.json"
    try:
        mode = destination.lstat().st_mode
    except FileNotFoundError:
        mode = None
    if mode is not None and not stat.S_ISREG(mode):
        raise ValueError("audit path is a symlink or non-regular file")

    descriptor, temporary_name = tempfile.mkstemp(prefix=".audit-", suffix=".tmp", dir=root)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(stable_json(report))
        try:
            mode = destination.lstat().st_mode
        except FileNotFoundError:
            mode = None
        if mode is not None and not stat.S_ISREG(mode):
            raise ValueError("audit path changed to a symlink or non-regular file")
        os.replace(temporary, destination)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def validate_work_root(root: Path, expected: Path = OWNER_ROOT) -> None:
    """Reject any root other than the fixed non-symlink owner leaf."""
    if ".." in root.parts or root.absolute() != expected.absolute():
        raise ValueError("work root is not the fixed owner leaf")
    current = Path(root.anchor)
    for part in root.parts[1:]:
        current /= part
        if current.exists() and current.is_symlink():
            raise ValueError(f"symlink in work-root boundary: {current}")
    if root.exists() and not root.is_dir():
        raise ValueError("work root is not a directory")


def validate_root_contents(root: Path) -> None:
    """Reject unsafe root state while allowing source-internal symlinks."""
    unknown = {entry.name for entry in root.iterdir()} - ALLOWED_ROOT_ENTRIES
    if unknown:
        raise ValueError(f"unknown work-root entries: {sorted(unknown)}")
    source = root / SOURCE_DIR
    if source.exists() and (source.is_symlink() or not source.is_dir()):
        raise ValueError("source path is a symlink or non-directory")
    for entry in root.rglob("*"):
        if entry.is_symlink():
            if entry == root / "build.log":
                boundary = root.resolve()
            elif source in entry.parents:
                boundary = source.resolve()
            else:
                raise ValueError(f"unexpected symlink: {entry}")
            try:
                target = entry.resolve(strict=True)
                target.relative_to(boundary)
                if boundary == source.resolve() and target == boundary:
                    raise ValueError("source symlink targets source root")
            except (OSError, RuntimeError, ValueError) as exc:
                raise ValueError(f"symlink escapes authorized boundary: {entry}") from exc
            continue
        mode = entry.lstat().st_mode
        if not (stat.S_ISREG(mode) or stat.S_ISDIR(mode)):
            raise ValueError(f"unsafe non-regular entry: {entry}")


def _memory_bytes() -> int:
    """Return available Linux memory in bytes, or zero when unavailable."""
    try:
        fields = Path("/proc/meminfo").read_text(encoding="utf-8").splitlines()
        return int(next(line.split()[1] for line in fields if line.startswith("MemAvailable:"))) * 1024
    except (OSError, StopIteration, ValueError):
        return 0


def check_prerequisites(root: Path) -> list[str]:
    """Return explicit missing resource and executable prerequisites."""
    missing = []
    for name in ("git", "make", "cmake", "cc", "c++"):
        found = shutil.which(name)
        if not found or not Path(found).is_file() or not os.access(found, os.X_OK):
            missing.append(name)
    if not NINJA.is_file() or not os.access(NINJA, os.X_OK):
        missing.append(str(NINJA))
    probe = root if root.exists() else root.parent
    if shutil.disk_usage(probe).free < MIN_FREE_BYTES:
        missing.append("disk_free_10GiB")
    if _memory_bytes() < MIN_MEMORY_BYTES:
        missing.append("memory_2GiB")
    return missing


def parse_submodules(output: str) -> list[str]:
    """Return audit errors for uninitialized, mismatched, or malformed gitlinks."""
    errors = []
    for line in output.splitlines():
        if not line or line[0] not in " -+U":
            errors.append(f"malformed: {line}")
        elif line[0] != " ":
            errors.append(f"unaligned: {line}")
    return errors


def execute_build(run: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run) -> dict[str, Any]:
    """Execute the guarded owner build and persist complete command evidence."""
    root = OWNER_ROOT
    report: dict[str, Any] = build_plan(root) | {"status": "BLOCKED", "commands": [], "prerequisites": []}
    validate_work_root(root, root)
    root.mkdir(parents=True, exist_ok=True)
    try:
        validate_root_contents(root)
        missing = check_prerequisites(root)
        report["prerequisites"] = missing
        if missing:
            report["reason"] = "missing prerequisites"
            return report
        source = root / SOURCE_DIR
        env = os.environ.copy()
        env["PATH"] = f"{NINJA.parent}{os.pathsep}{env.get('PATH', '')}"
        env["PYTHONNOUSERSITE"] = "1"
        # Git isolation prevents user/system URL rewrites and interactive prompts.
        env["GIT_CONFIG_GLOBAL"] = "/dev/null"
        env["GIT_CONFIG_NOSYSTEM"] = "1"
        env["GIT_TERMINAL_PROMPT"] = "0"

        def command(argv: list[str], timeout: int) -> subprocess.CompletedProcess[str]:
            """Run one bounded command and append its full result to the audit."""
            try:
                result = run(argv, cwd=source if source.exists() else root, env=env, text=True,
                             capture_output=True, timeout=timeout, check=False)
                report["commands"].append({"argv": argv, "cwd": str(source if source.exists() else root),
                                           "timeout": timeout, "returncode": result.returncode,
                                           "stdout": result.stdout, "stderr": result.stderr})
                return result
            except subprocess.TimeoutExpired as exc:
                report["commands"].append({"argv": argv, "cwd": str(source if source.exists() else root),
                                           "timeout": timeout, "returncode": None,
                                           "stdout": exc.stdout or "", "stderr": exc.stderr or "", "timed_out": True})
                raise

        if not source.exists():
            clone = command(["git", "clone", "--depth=1", "--single-branch", "--branch", SOURCE_REF,
                             "--", SOURCE_URL, str(source)], CLONE_TIMEOUT)
            if clone.returncode:
                report.update(status="BLOCKED", reason="source clone failed")
                return report
        elif not (source / ".git").is_dir():
            report["reason"] = "existing source is not a Git checkout"
            return report
        remote = command(["git", "config", "--local", "--get", "remote.origin.url"], AUDIT_TIMEOUT)
        report["source_remote"] = remote.stdout.strip()
        if remote.returncode or report["source_remote"] != SOURCE_URL:
            report["reason"] = "source remote does not match frozen repository"
            return report
        head = command(["git", "rev-parse", "--verify", "HEAD"], 30)
        report["head"] = head.stdout.strip()
        if head.returncode:
            foreign = [entry.name for entry in source.iterdir() if entry.name != ".git"]
            if foreign:
                report["reason"] = "incomplete checkout contains foreign worktree content"
                return report
            refs = command(["git", "show-ref", "--head"], 30)
            report["source_refs"] = refs.stdout
            if refs.returncode not in (0, 1):
                report["reason"] = "incomplete checkout refs could not be inspected"
                return report
            ref_lines = refs.stdout.splitlines()
            if ref_lines:
                fields = ref_lines[0].split()
                if len(ref_lines) != 1 or len(fields) != 2 or fields[1] != f"refs/tags/{SOURCE_REF}":
                    report["reason"] = "incomplete checkout contains unexpected refs"
                    return report
                peeled = command(
                    ["git", "rev-parse", "--verify", f"refs/tags/{SOURCE_REF}^{{commit}}"], 30)
                report["source_tag_object"] = fields[0]
                report["source_tag_commit"] = peeled.stdout.strip()
            else:
                fetched = command(
                    ["git", "fetch", "--depth=1", "origin", SOURCE_REF], CLONE_TIMEOUT)
                if fetched.returncode:
                    report["reason"] = "source resume fetch failed"
                    return report
                fetched_head = command(["git", "rev-parse", "--verify", "FETCH_HEAD"], 30)
                report["fetched_head"] = fetched_head.stdout.strip()
                if fetched_head.returncode:
                    report["reason"] = "fetched source object could not be inspected"
                    return report
                peeled = command(["git", "rev-parse", "--verify", "FETCH_HEAD^{commit}"], 30)
                report["fetched_head_commit"] = peeled.stdout.strip()
            if peeled.returncode or peeled.stdout.strip() != SOURCE_COMMIT:
                report["reason"] = "peeled source does not match frozen commit"
                return report
            checkout = command(["git", "checkout", "--detach", SOURCE_COMMIT], AUDIT_TIMEOUT)
            if checkout.returncode:
                report["reason"] = "source resume checkout failed"
                return report
            head = command(["git", "rev-parse", "--verify", "HEAD"], 30)
            report["head"] = head.stdout.strip()
        if head.returncode or report["head"] != SOURCE_COMMIT:
            report["reason"] = "source HEAD does not match frozen commit"
            return report
        superproject_clean = command(
            ["git", "status", "--porcelain=v1", "--untracked-files=all"], AUDIT_TIMEOUT)
        report["superproject_status"] = superproject_clean.stdout
        if superproject_clean.returncode or superproject_clean.stdout.strip():
            report["reason"] = "superproject worktree is not clean"
            return report
        update = command(["git", "submodule", "update", "--init", "--recursive", "--jobs", str(MAX_WORKERS)],
                         SUBMODULE_TIMEOUT)
        if update.returncode:
            report["reason"] = "submodule acquisition failed"
            return report
        status = command(["git", "submodule", "status", "--recursive"], 120)
        report["submodule_status"] = status.stdout
        errors = parse_submodules(status.stdout)
        if status.returncode or errors:
            report.update(status="FAIL", reason="submodule gitlinks are not aligned", submodule_errors=errors)
            return report
        submodules_clean = command(
            ["git", "submodule", "foreach", "--quiet", "--recursive",
             'test -z "$(git status --porcelain=v1 --untracked-files=all)"'],
            AUDIT_TIMEOUT,
        )
        if submodules_clean.returncode:
            report.update(status="FAIL", reason="submodule worktree is not clean")
            return report
        # This is build-only `make px4_sitl_default`; no SIH launch target is permitted.
        built = command(["make", "-j", str(MAX_WORKERS), "px4_sitl_default"], BUILD_TIMEOUT)
        if built.returncode:
            report.update(status="FAIL", reason="firmware build failed")
            return report
        artifact = source / "build/px4_sitl_default/bin/px4"
        report["artifact"] = str(artifact)
        if artifact.is_file() and not artifact.is_symlink() and os.access(artifact, os.X_OK):
            report.update(status="PASS", native_px4_binary="PASS")
        else:
            report.update(status="FAIL", reason="executable PX4 artifact missing")
        return report
    except subprocess.TimeoutExpired:
        report.update(status="BLOCKED", reason="command timed out")
        return report
    except (OSError, ValueError) as exc:
        report.update(status="BLOCKED", reason=str(exc))
        return report
    finally:
        try:
            persist_audit(root, report)
        except (OSError, ValueError) as exc:
            report["status"] = "BLOCKED"
            report.setdefault("reason", str(exc))
            report["audit_persistence_error"] = str(exc)


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments; execution occurs only with explicit --execute."""
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--execute", action="store_true")
    parser.add_argument("--output-plan", type=Path)
    args = parser.parse_args(argv)
    if args.execute and args.output_plan:
        parser.error("--output-plan is plan-mode only")
    if args.execute:
        result = execute_build()
        print(stable_json(result), end="")
        return 0 if result["status"] == "PASS" else 1
    plan = build_plan()
    if args.output_plan:
        args.output_plan.write_text(stable_json(plan), encoding="utf-8")
    print(stable_json(plan), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
