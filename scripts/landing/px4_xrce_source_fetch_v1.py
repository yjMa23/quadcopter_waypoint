#!/usr/bin/env python3
"""Safely stage and verify the pinned XRCE Agent source for an owner."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import selectors
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
from typing import Callable, Mapping, Sequence

URL = "https://github.com/eProsima/Micro-XRCE-DDS-Agent.git"
TAG = "v2.4.3"
COMMIT = "73622810d984349b80bbac0ef55fc0b694d62222"
RELATIVE_ROOT = Path(".dual_ai_runtime/rl_campaign/native_builds/xrce_agent_v1")
MAX_OUTPUT = 256 * 1024
FETCH_TIMEOUT = 300.0
MIN_FREE = 5 * 1024**3


def pinned_source_plan() -> dict:
    """Return the immutable expected source identity and qualification state."""
    return {"url": URL, "tag": TAG, "commit": COMMIT,
            "qualification": "NOT_QUALIFIED", "final_method": "NOT_COMPLETE"}


def git_environment(input_env: dict) -> dict:
    """Copy an environment and disable system/global Git config and prompting."""
    result = dict(input_env)
    result.update({"GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": "/dev/null",
                   "GIT_TERMINAL_PROMPT": "0", "GIT_OPTIONAL_LOCKS": "0"})
    return result


class Blocked(RuntimeError):
    """Represent a fail-closed acquisition outcome."""


def _validate_chain(path: Path, allow_missing: bool = False) -> None:
    """Reject symlinks in an absolute path and require existing ancestors to be directories."""
    if not path.is_absolute():
        raise Blocked("path is not absolute")
    current = Path(path.anchor)
    for part in path.parts[1:]:
        current /= part
        try:
            mode = current.lstat().st_mode
        except FileNotFoundError:
            if allow_missing:
                continue
            raise Blocked(f"missing path: {current}") from None
        if stat.S_ISLNK(mode):
            raise Blocked(f"symlink rejected: {current}")
        if current != path and not stat.S_ISDIR(mode):
            raise Blocked(f"non-directory ancestor: {current}")


def dedicated_root(repo: Path) -> Path:
    """Resolve and validate the one permitted acquisition root under a repository."""
    repo = repo.absolute()
    _validate_chain(repo)
    if repo.is_symlink() or not repo.is_dir():
        raise Blocked("repository root is not a real directory")
    root = repo / RELATIVE_ROOT
    _validate_chain(root, allow_missing=True)
    return root


def _kill_group(process: subprocess.Popen) -> None:
    """Terminate a child process group, escalating when it does not exit promptly."""
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=2)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()


def run_bounded(argv: Sequence[str], cwd: Path, timeout: float = FETCH_TIMEOUT,
                max_output: int = MAX_OUTPUT,
                popen: Callable = subprocess.Popen) -> tuple[int, bytes]:
    """Run an argv-only child with a wall-time and combined streaming output bound."""
    try:
        process = popen(list(argv), cwd=str(cwd), env=git_environment(dict(os.environ)),
                        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT, start_new_session=True, bufsize=0)
    except (OSError, subprocess.SubprocessError) as exc:
        raise Blocked(f"child launch failed: {exc}") from exc
    output = bytearray()
    deadline = time.monotonic() + timeout
    selector = selectors.DefaultSelector()
    try:
        if process.stdout is None:
            raise Blocked("child output pipe unavailable")
        os.set_blocking(process.stdout.fileno(), False)
        selector.register(process.stdout, selectors.EVENT_READ)
        while selector.get_map():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise Blocked("timeout")
            for key, _ in selector.select(min(remaining, 0.1)):
                chunk = os.read(key.fd, min(65536, max_output + 1 - len(output)))
                if not chunk:
                    selector.unregister(key.fileobj)
                else:
                    output.extend(chunk)
                    if len(output) > max_output:
                        raise Blocked("max_output exceeded")
            if process.poll() is not None and not selector.get_map():
                break
        return process.wait(timeout=max(0.0, deadline - time.monotonic())), bytes(output)
    except (OSError, subprocess.SubprocessError) as exc:
        raise Blocked(f"child supervision failed: {exc}") from exc
    finally:
        selector.close()
        _kill_group(process)


def _git(source: Path, args: Sequence[str], timeout: float = 30.0) -> str:
    """Run a bounded Git command and return strict UTF-8 output on success."""
    code, raw = run_bounded(["git", *args], source, timeout=timeout)
    if code:
        raise Blocked(f"git failed ({code})")
    try:
        return raw.decode("utf-8", "strict").strip()
    except UnicodeDecodeError as exc:
        raise Blocked("malformed Git output") from exc


def _validate_existing_root(root: Path) -> None:
    """Accept only empty roots or recognizable partial staging without symlinks."""
    _validate_chain(root)
    if not root.is_dir():
        raise Blocked("dedicated root is not a directory")
    allowed = {"source", "provenance.json"}
    for item in root.iterdir():
        if item.name not in allowed or item.is_symlink():
            raise Blocked(f"unexpected staging entry: {item.name}")
    report = root / "provenance.json"
    if report.exists() and (report.is_symlink() or not report.is_file()):
        raise Blocked("report is not a regular file")
    source = root / "source"
    if source.exists():
        _validate_chain(source)
        if not source.is_dir() or not (source / ".git").is_dir():
            raise Blocked("partial source is not a Git staging directory")
        for child in source.rglob("*"):
            if child.is_symlink():
                raise Blocked("symlink in partial source")


def _base_report(status: str, reason: str = "") -> dict:
    """Create provenance containing expected facts but no unverified observations."""
    return {"status": status, "reason": reason, "expected": pinned_source_plan(),
            "identity_verified": False, "qualification": "NOT_QUALIFIED",
            "final_method": "NOT_COMPLETE", "R2": "BLOCKED_DATA",
            "R8": "BLOCKED_REQUIREMENTS", "R3_agent_dds": "NOT_RUN",
            "frozen_model": "28.2g", "dimensions": "39D", "decision": "DecisionB",
            "u020_sha": "retained", "negative_results": "retained",
            "policy_inference": 0, "rl_episodes": 0, "physics_samples": 0, "training": 0}


def _write_report(root: Path, report: Mapping) -> None:
    """Atomically write a regular provenance file after no-follow validation."""
    target = root / "provenance.json"
    if target.exists() and (target.is_symlink() or not target.is_file()):
        raise Blocked("unsafe report target")
    fd, temporary = tempfile.mkstemp(prefix=".provenance-", dir=root)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(dict(report), stream, sort_keys=True, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass


def execute(repo: Path) -> dict:
    """Acquire exactly one pinned tag, verify its peeled identity, and check it out detached."""
    root = dedicated_root(repo)
    root.mkdir(parents=True, exist_ok=True)
    _validate_existing_root(root)
    if shutil.disk_usage(root).free < MIN_FREE:
        raise Blocked("less than 5 GiB free")
    source = root / "source"
    source.mkdir(exist_ok=True)
    try:
        if not (source / ".git").exists():
            if any(source.iterdir()):
                raise Blocked("foreign source content")
            _git(source, ["init"])
            _git(source, ["remote", "add", "origin", URL])
        if _git(source, ["remote", "get-url", "origin"]) != URL:
            raise Blocked("wrong remote")
        # The only network-capable command is a single, explicitly pinned tag fetch.
        _git(source, ["fetch", "--no-tags", "--depth=1", "origin",
                      f"refs/tags/{TAG}:refs/tags/{TAG}"], timeout=FETCH_TIMEOUT)
        peeled = _git(source, ["rev-parse", "--verify", f"refs/tags/{TAG}^{{commit}}"])
        if peeled != COMMIT:
            raise Blocked("peeled commit mismatch")
        _git(source, ["checkout", "--detach", COMMIT])
        head = _git(source, ["rev-parse", "--verify", "HEAD"])
        if head != COMMIT:
            raise Blocked("checked-out HEAD mismatch")
        report = _base_report("BLOCKED", "source identity verified; qualification remains blocked")
        report.update({"identity_verified": True, "observed_commit": head,
                       "observed_url": URL, "observed_tag": TAG})
        _write_report(root, report)
        return report
    except Blocked as exc:
        report = _base_report("BLOCKED", str(exc))
        _write_report(root, report)
        return report


def main(argv: Sequence[str] | None = None) -> int:
    """Run read-only preflight by default, or the explicit owner execution path."""
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preflight", action="store_true", help="validate without writes (default)")
    mode.add_argument("--execute", action="store_true", help="perform owner-side pinned acquisition")
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    args = parser.parse_args(argv)
    try:
        root = dedicated_root(args.repo)
        if not args.execute:
            result = _base_report("BLOCKED", f"preflight only; execute root would be {root}")
        else:
            result = execute(args.repo)
    except Blocked as exc:
        result = _base_report("BLOCKED", str(exc))
    print(json.dumps(result, sort_keys=True))
    return 0 if not args.execute else (0 if result.get("identity_verified") else 2)


if __name__ == "__main__":
    raise SystemExit(main())
