#!/usr/bin/env python3
"""Safely stage and build the pinned Fast-CDR 2 dependency for an owner."""
from __future__ import annotations

import argparse
import configparser
import json
import os
from pathlib import Path
import selectors
import shutil
import signal
import stat
import subprocess
import tempfile
import time
from typing import Callable, Mapping, Sequence

URL = "https://github.com/eProsima/Fast-CDR.git"
TAG = "v2.2.0"
COMMIT = "8ceade3fa45c2bf4bd536a8dab5f1e27aeab7c69"
RELATIVE_ROOT = Path(".dual_ai_runtime/rl_campaign/native_builds/xrce_agent_v1/fastcdr2")
SOURCE_NAME, BUILD_NAME, INSTALL_NAME = "source", "build", "install"
REPORT_NAME = "native_build_report.json"
MAX_OUTPUT = 256 * 1024
FETCH_TIMEOUT, BUILD_TIMEOUT = 300.0, 900.0
MAX_JOBS = 2
MIN_FREE = 5 * 1024**3
ALLOWED_ROOT = {SOURCE_NAME, BUILD_NAME, INSTALL_NAME, REPORT_NAME}


class Blocked(RuntimeError):
    """Represent a fail-closed preflight, acquisition, or build outcome."""


def plan(repo: Path) -> dict:
    """Return immutable identity, resource limits, and unqualified research state."""
    return {
        "schema_version": 1, "goal": "PX4_XRCE_FASTCDR2_PINNED_NATIVE_BUILD_V1",
        "url": URL, "tag": TAG, "commit": COMMIT,
        "root": str(repo.absolute() / RELATIVE_ROOT), "max_jobs": MAX_JOBS,
        "fetch_timeout": FETCH_TIMEOUT, "build_timeout": BUILD_TIMEOUT,
        "max_output": MAX_OUTPUT, "identity_verified": False,
        "source_verified": False, "build_verified": False,
        "R2": "BLOCKED_DATA", "R8": "BLOCKED_REQUIREMENTS", "R3": "NOT_QUALIFIED",
        "FINAL_METHOD": "NOT_COMPLETE",
        "experiments": {"policy_inference": 0, "episodes": 0, "physics": 0, "training": 0},
    }


def _stable_json(value: object) -> str:
    """Serialize an audit value deterministically without non-finite numbers."""
    return json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"


def isolated_environment(source: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return a child environment stripped of Git, proxy, and dependency injection."""
    unsafe = ("GIT_", "CMAKE_", "CPATH", "LIBRARY_PATH", "LD_LIBRARY_PATH", "PKG_CONFIG_PATH",
              "CPLUS_INCLUDE_PATH", "C_INCLUDE_PATH", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY",
              "NO_PROXY", "http_proxy", "https_proxy", "all_proxy", "no_proxy")
    env = {key: value for key, value in (source or os.environ).items()
           if not any(key == item or key.startswith(item) for item in unsafe)}
    env.update({"GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": "/dev/null",
                "GIT_CONFIG_SYSTEM": "/dev/null", "GIT_TERMINAL_PROMPT": "0",
                "GIT_ASKPASS": "/bin/false", "GIT_CONFIG_COUNT": "0",
                "GIT_PROTOCOL_FROM_USER": "0", "GIT_OPTIONAL_LOCKS": "0",
                "CMAKE_BUILD_PARALLEL_LEVEL": str(MAX_JOBS)})
    return env


def _validate_chain(path: Path, allow_missing: bool = False) -> None:
    """Reject symlinks and non-directory ancestors without resolving through them."""
    path = path.absolute()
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


def staging_root(repo: Path) -> Path:
    """Return the only permitted root after checking its repository ancestry."""
    repo = repo.absolute()
    _validate_chain(repo)
    if not repo.is_dir():
        raise Blocked("repository is not a directory")
    root = repo / RELATIVE_ROOT
    _validate_chain(root, allow_missing=True)
    return root


def _validate_directory(path: Path, *, required: bool = False) -> None:
    """Require an existing staging entry to be an owned, real directory."""
    try:
        metadata = path.lstat()
    except FileNotFoundError:
        if required:
            raise Blocked(f"missing directory: {path.name}") from None
        return
    if not stat.S_ISDIR(metadata.st_mode) or metadata.st_uid != os.geteuid():
        raise Blocked(f"unsafe or foreign directory: {path.name}")


def _validate_root(root: Path) -> None:
    """Validate known staging entries and reject redirects or unknown state."""
    _validate_chain(root, allow_missing=True)
    if not root.exists():
        return
    _validate_directory(root, required=True)
    unknown = {entry.name for entry in root.iterdir()} - ALLOWED_ROOT
    if unknown:
        raise Blocked("unexpected staging entries: " + ", ".join(sorted(unknown)))
    for name in (SOURCE_NAME, BUILD_NAME, INSTALL_NAME):
        _validate_directory(root / name)
    report = root / REPORT_NAME
    if report.exists() and (report.is_symlink() or not report.is_file() or
                            report.stat().st_uid != os.geteuid()):
        raise Blocked("unsafe report path")


def _git(source: Path, args: Sequence[str], runner: Callable, timeout: float = 30.0) -> str:
    """Run Git with argv-level hook, protocol, helper, and rewrite isolation."""
    argv = ["git", "--no-optional-locks", "-c", "core.hooksPath=/dev/null", "-c", "credential.helper=",
            "-c", "protocol.allow=never", "-c", "protocol.https.allow=always", *args]
    code, output = runner(argv, source, timeout, isolated_environment())
    if code:
        raise Blocked(f"git command failed ({code})")
    try:
        return output.decode("utf-8", "strict").strip()
    except UnicodeDecodeError as exc:
        raise Blocked("invalid Git output") from exc


def _tag_exists(source: Path, runner: Callable) -> bool:
    """Return whether the pinned tag exists, accepting only Git's missing-ref status."""
    argv = ["git", "--no-optional-locks", "-c", "core.hooksPath=/dev/null", "-c", "credential.helper=",
            "-c", "protocol.allow=never", "-c", "protocol.https.allow=always",
            "show-ref", "--tags", TAG]
    code, output = runner(argv, source, 30.0, isolated_environment())
    if code == 1 and not output:
        return False
    if code:
        raise Blocked(f"git command failed ({code})")
    try:
        lines = output.decode("utf-8", "strict").splitlines()
    except UnicodeDecodeError as exc:
        raise Blocked("invalid Git tag output") from exc
    if len(lines) != 1 or lines[0].split(" ", 1)[-1] != f"refs/tags/{TAG}":
        raise Blocked("Git reported an ambiguous tag state")
    return True


def _kill_group(process: subprocess.Popen) -> None:
    """Terminate and reap a whole child process group, escalating if necessary."""
    if process.poll() is not None:
        process.wait()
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


def run_bounded(argv: Sequence[str], cwd: Path, timeout: float,
                env: Mapping[str, str] | None = None, max_output: int = MAX_OUTPUT,
                popen: Callable = subprocess.Popen) -> tuple[int, bytes]:
    """Run argv-only in a new process group with time and combined-output limits."""
    process = None
    selector = selectors.DefaultSelector()
    output = bytearray()
    try:
        process = popen(list(argv), cwd=str(cwd), env=dict(env or isolated_environment()),
                        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT, start_new_session=True, bufsize=0)
        if process.stdout is None:
            raise Blocked("child output unavailable")
        os.set_blocking(process.stdout.fileno(), False)
        selector.register(process.stdout, selectors.EVENT_READ)
        deadline = time.monotonic() + timeout
        while selector.get_map():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise Blocked("command timeout")
            for key, _ in selector.select(min(remaining, 0.1)):
                chunk = os.read(key.fd, min(65536, max_output + 1 - len(output)))
                if chunk:
                    output.extend(chunk)
                    if len(output) > max_output:
                        raise Blocked("command output limit exceeded")
                else:
                    selector.unregister(key.fileobj)
        return process.wait(timeout=max(0.0, deadline - time.monotonic())), bytes(output)
    except Blocked:
        raise
    except (OSError, subprocess.SubprocessError) as exc:
        raise Blocked(f"child supervision failed: {exc}") from exc
    finally:
        selector.close()
        if process is not None:
            _kill_group(process)
            if process.stdout is not None:
                process.stdout.close()


def _audit_regular_tree(source: Path) -> None:
    """Audit the complete source and Git trees without following filesystem links."""
    for directory, names, files in os.walk(source, topdown=True, followlinks=False):
        parent = Path(directory)
        for name in [*names, *files]:
            entry = parent / name
            metadata = entry.lstat()
            relative = entry.relative_to(source)
            if stat.S_ISLNK(metadata.st_mode):
                raise Blocked(f"source symlink rejected: {relative}")
            if not (stat.S_ISDIR(metadata.st_mode) or stat.S_ISREG(metadata.st_mode)):
                raise Blocked(f"special source entry rejected: {relative}")
            if stat.S_ISREG(metadata.st_mode) and metadata.st_nlink != 1:
                raise Blocked(f"hard-linked source entry rejected: {relative}")
            if name == ".git" and entry != source / ".git":
                raise Blocked(f"nested .git rejected: {relative}")


def _audit_git_administration(source: Path) -> None:
    """Reject dangerous preserved Git metadata before invoking Git itself."""
    git_dir = source / ".git"
    _validate_directory(git_dir, required=True)
    for required in (git_dir / "HEAD", git_dir / "config"):
        if not required.is_file() or required.is_symlink():
            raise Blocked(f"partial .git administration rejected: {required.name}")
    for required in (git_dir / "objects", git_dir / "refs"):
        if not required.is_dir() or required.is_symlink():
            raise Blocked(f"partial .git administration rejected: {required.name}")
    for forbidden in (git_dir / "objects" / "info" / "alternates",
                      git_dir / "objects" / "info" / "http-alternates"):
        if forbidden.exists():
            raise Blocked("external alternates rejected")
    replacements = git_dir / "refs" / "replace"
    if replacements.exists() and any(replacements.iterdir()):
        raise Blocked("loose refs/replace rejected")
    hooks = git_dir / "hooks"
    if hooks.exists() and any(item.name.endswith(".sample") is False for item in hooks.iterdir()):
        raise Blocked("unexpected hooks rejected")
    packed = git_dir / "packed-refs"
    if packed.exists():
        try:
            packed_text = packed.read_text(encoding="utf-8", errors="strict")
        except (OSError, UnicodeError) as exc:
            raise Blocked("invalid packed-refs") from exc
        if any(" refs/replace/" in line for line in packed_text.splitlines()):
            raise Blocked("packed-refs refs/replace rejected")
    config = configparser.ConfigParser(interpolation=None, strict=True)
    config.optionxform = str
    try:
        with (git_dir / "config").open(encoding="utf-8") as stream:
            config.read_file(stream)
    except (OSError, configparser.Error, UnicodeError) as exc:
        raise Blocked("invalid local Git configuration") from exc
    observed = {(section, key.lower(), value) for section in config.sections()
                for key, value in config.items(section)}
    allowed = {("core", "repositoryformatversion", "0"), ("core", "filemode", "true"),
               ("core", "bare", "false"), ("core", "logallrefupdates", "true"),
               ('remote "origin"', "url", URL),
               ('remote "origin"', "fetch", f"+refs/tags/{TAG}:refs/tags/{TAG}")}
    if observed != allowed:
        raise Blocked("unexpected local Git configuration")


def _validate_git_state(source: Path, runner: Callable) -> None:
    """Audit preserved files first, then verify configuration and clean content."""
    _audit_regular_tree(source)
    _audit_git_administration(source)
    config = _git(source, ["config", "--local", "--list", "--show-origin"], runner)
    allowed = {f"file:.git/config\tcore.repositoryformatversion=0",
               "file:.git/config\tcore.filemode=true", "file:.git/config\tcore.bare=false",
               "file:.git/config\tcore.logallrefupdates=true",
               f"file:.git/config\tremote.origin.url={URL}",
               "file:.git/config\tremote.origin.fetch=+refs/tags/v2.2.0:refs/tags/v2.2.0"}
    if any(line not in allowed for line in config.splitlines()):
        raise Blocked("unexpected local Git configuration")
    if _git(source, ["status", "--porcelain=v1", "--untracked-files=all"], runner):
        raise Blocked("source working tree is not clean")


def preflight(repo: Path, *, which: Callable = shutil.which,
              disk_usage: Callable = shutil.disk_usage,
              runner: Callable = run_bounded) -> dict:
    """Inspect prerequisites and preserved state without creating or changing files."""
    report = plan(repo) | {"mode": "preflight", "status": "BLOCKED", "reason": "unknown"}
    try:
        root = staging_root(repo)
        _validate_root(root)
        anchor = root
        while not anchor.exists():
            anchor = anchor.parent
        missing = [tool for tool in ("git", "cmake", "bwrap") if not which(tool)]
        if disk_usage(anchor).free < MIN_FREE:
            missing.append("5 GiB free space")
        if missing:
            raise Blocked("missing prerequisites: " + ", ".join(missing))
        source = root / SOURCE_NAME
        if source.exists():
            _validate_git_state(source, runner)
        report.update(status="READY", reason="read-only checks passed")
    except Blocked as exc:
        report["reason"] = str(exc)
    return report


def _record(report: dict, argv: Sequence[str], cwd: Path, timeout: float,
            runner: Callable, env: Mapping[str, str]) -> bytes:
    """Run a bounded phase and append only capped command evidence to the report."""
    code, output = runner(list(argv), cwd, timeout, env)
    report["commands"].append({"argv": list(argv), "cwd": str(cwd), "timeout": timeout,
                               "returncode": code, "output": output.decode("utf-8", "replace")})
    if code:
        raise Blocked(f"command failed ({code}): {argv[0]}")
    return output


def _sandbox_argv(command: Sequence[str], source: Path, build: Path, install: Path) -> list[str]:
    """Wrap one native command in the fixed network-denied bubblewrap boundary."""
    return ["bwrap", "--unshare-net", "--ro-bind", "/", "/", "--proc", "/proc",
            "--dev-bind", "/dev", "/dev", "--tmpfs", "/tmp", "--ro-bind",
            str(source), str(source), "--bind", str(build), str(build), "--bind",
            str(install), str(install), "--die-with-parent", "--", *command]


def _atomic_report(root: Path, report: dict) -> None:
    """Atomically save provenance through a checked owner-controlled regular path."""
    destination = root / REPORT_NAME
    if destination.exists() and (destination.is_symlink() or not destination.is_file()):
        raise Blocked("unsafe report destination")
    descriptor, name = tempfile.mkstemp(prefix=".report-", dir=root)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(_stable_json(report))
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def execute(repo: Path, *, runner: Callable = run_bounded,
            which: Callable = shutil.which, disk_usage: Callable = shutil.disk_usage) -> dict:
    """Acquire, verify, build, and install only the exact pinned dependency."""
    report = plan(repo) | {"mode": "execute", "status": "BLOCKED", "reason": "unknown",
                           "commands": []}
    root = staging_root(repo)
    try:
        check = preflight(repo, which=which, disk_usage=disk_usage, runner=runner)
        if check["status"] != "READY":
            raise Blocked(check["reason"])
        root.mkdir(parents=True, exist_ok=True, mode=0o700)
        source, build, install = (root / SOURCE_NAME, root / BUILD_NAME, root / INSTALL_NAME)
        env = isolated_environment()
        if not source.exists():
            source.mkdir(mode=0o700)
            _record(report, ["git", "--no-optional-locks", "-c", "core.hooksPath=/dev/null", "-c", "credential.helper=",
                             "-c", "protocol.allow=never", "-c", "protocol.https.allow=always",
                             "init", "--initial-branch=staging", "."], source, 30, runner, env)
            _record(report, ["git", "--no-optional-locks", "-c", "core.hooksPath=/dev/null", "remote", "add", "origin", URL],
                    source, 30, runner, env)
            _record(report, ["git", "--no-optional-locks", "-c", "core.hooksPath=/dev/null", "config", "--local",
                             "remote.origin.fetch", f"+refs/tags/{TAG}:refs/tags/{TAG}"],
                    source, 30, runner, env)
        _validate_git_state(source, runner)
        if not _tag_exists(source, runner):
            _record(report, ["git", "--no-optional-locks", "-c", "core.hooksPath=/dev/null", "-c", "credential.helper=",
                             "-c", "protocol.allow=never", "-c", "protocol.https.allow=always",
                             "fetch", "--no-tags", "--depth=1", URL,
                             f"refs/tags/{TAG}:refs/tags/{TAG}"], source, FETCH_TIMEOUT, runner, env)
        remote = _git(source, ["remote", "get-url", "origin"], runner)
        peeled = _git(source, ["rev-parse", "--verify", f"refs/tags/{TAG}^{{commit}}"], runner)
        if remote != URL or peeled != COMMIT:
            raise Blocked("source URL or peeled commit mismatch")
        report["identity_verified"] = True
        _record(report, ["git", "--no-optional-locks", "-c", "core.hooksPath=/dev/null", "checkout", "--detach", COMMIT],
                source, 60, runner, env)
        if _git(source, ["rev-parse", "--verify", "HEAD"], runner) != COMMIT:
            raise Blocked("checked-out HEAD mismatch")
        _validate_git_state(source, runner)
        report["source_verified"] = True
        for directory in (build, install):
            directory.mkdir(mode=0o700, exist_ok=True)
            if any(directory.iterdir()):
                raise Blocked(f"preserved {directory.name} directory is not empty")
        probe = _sandbox_argv(["/usr/bin/true"], source, build, install)
        _record(report, probe, root, 30.0, runner, env)
        prefix = str(install.absolute())
        configure = ["cmake", "-S", str(source), "-B", str(build),
                     f"-DCMAKE_INSTALL_PREFIX={prefix}", "-DBUILD_TESTING=OFF",
                     "-DCMAKE_FIND_USE_PACKAGE_REGISTRY=OFF", "-DCMAKE_FIND_USE_SYSTEM_PACKAGE_REGISTRY=OFF",
                     "-DCMAKE_FIND_PACKAGE_NO_PACKAGE_REGISTRY=ON", "-DCMAKE_FIND_PACKAGE_PREFER_CONFIG=ON",
                     "-DFETCHCONTENT_FULLY_DISCONNECTED=ON", "-DFETCHCONTENT_UPDATES_DISCONNECTED=ON",
                     "-DCMAKE_DISABLE_FIND_PACKAGE_Git=ON"]
        _record(report, _sandbox_argv(configure, source, build, install), root,
                BUILD_TIMEOUT, runner, env)
        _record(report, _sandbox_argv(["cmake", "--build", str(build), "--parallel", str(MAX_JOBS)],
                                     source, build, install),
                root, BUILD_TIMEOUT, runner, env)
        _record(report, _sandbox_argv(["cmake", "--install", str(build)], source, build, install),
                root, BUILD_TIMEOUT, runner, env)
        cmake_dir = install / "lib" / "cmake" / "fastcdr"
        libraries = list((install / "lib").glob("libfastcdr.*")) if (install / "lib").is_dir() else []
        headers = install / "include" / "fastcdr"
        if not cmake_dir.is_dir() or not headers.is_dir() or not libraries:
            raise Blocked("expected isolated install artifacts are missing")
        report.update(status="PASS", reason="pinned Fast-CDR dependency built in isolated prefix",
                      build_verified=True, install_prefix=prefix)
    except Blocked as exc:
        report["reason"] = str(exc)
    if root.exists() and root.is_dir() and not root.is_symlink():
        _atomic_report(root, report)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    """Run read-only preflight by default, or explicit owner-side execution."""
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--preflight", action="store_true", help="read-only checks (default)")
    modes.add_argument("--execute", action="store_true", help="stage and build the pinned dependency")
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    args = parser.parse_args(argv)
    result = execute(args.repo) if args.execute else preflight(args.repo)
    print(_stable_json(result), end="")
    return 0 if result["status"] in ("READY", "PASS") else 1


if __name__ == "__main__":
    raise SystemExit(main())
