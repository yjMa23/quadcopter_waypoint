#!/usr/bin/env python3
"""Build the pinned XRCE Agent against audited Fast-DDS artifacts offline."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import selectors
import shutil
import signal
import stat
import subprocess
import time
from typing import Callable, Mapping, Sequence

BASE = Path(".dual_ai_runtime/rl_campaign/native_builds/xrce_agent_v1")
COMMIT = "73622810d984349b80bbac0ef55fc0b694d62222"
URL = "https://github.com/eProsima/Micro-XRCE-DDS-Agent.git"
TAG = "v2.4.3"
MAX_OUTPUT = 262144
TOTAL_TIMEOUT = 1800.0
REPORT = "native_build_report.json"
PINS = {
    "fastdds": "ab1bb3b64683482bc7c333699a7165fa90355c1cdbe0993789af29fd7662e19b",
    "fastcdr": "8b5233f181add5da2dd18641abee4f061377d01e78ca05d93706e67c54e6576b",
    "config": "e330b64a239d9b34a8179d7262d064de30817b1bb792ddede2277870f7a4e682",
    "shared": "ea83a6652bcadad501ca66b2903caa616dbb36a0bce4b7640cca018ee75b1810",
    "release": "9410012e5490c09a9cedb9cfaa406f9bc23b223d4cf29c28605bad26f57156c5",
    "foonathan": "a9e5c28025f00c22a1295f128f5e31629f9d1587033c5707686cc13f43d491c5",
}

GUARD_PATH = Path(__file__).with_name("px4_xrce_source_fetch_v1.py")
_spec = importlib.util.spec_from_file_location("xrce_fetch_guard_native_v1", GUARD_PATH)
if _spec is None or _spec.loader is None:
    raise ImportError(f"cannot load source guard: {GUARD_PATH}")
source_guard = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(source_guard)


class Blocked(RuntimeError):
    """Represent a fail-closed preflight, build, or evidence result."""


def build_plan(repo: Path) -> dict:
    """Return the pure frozen build contract for ``repo`` without filesystem access."""
    base = repo.absolute() / BASE
    source, output = base / "source", base / "agent_fastdds214_native"
    build, install = output / "build", output / "install"
    prefix = ["bwrap", "--unshare-net", "--die-with-parent", "--ro-bind", "/", "/",
              "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
              "--bind", str(build), str(build), "--bind", str(install), str(install), "--"]
    flags = {
        "UAGENT_SUPERBUILD": "OFF", "UAGENT_FAST_PROFILE": "ON",
        "UAGENT_USE_SYSTEM_FASTDDS": "ON", "UAGENT_USE_SYSTEM_FASTCDR": "ON",
        "UAGENT_P2P_PROFILE": "OFF", "UAGENT_LOGGER_PROFILE": "OFF",
        "UAGENT_CED_PROFILE": "OFF", "UAGENT_DISCOVERY_PROFILE": "OFF",
        "UAGENT_SOCKETCAN_PROFILE": "OFF", "UAGENT_SECURITY_PROFILE": "OFF",
        "UAGENT_BUILD_EXECUTABLE": "ON", "UAGENT_BUILD_TESTS": "OFF",
        "UAGENT_BUILD_CI_TESTS": "OFF", "UAGENT_BUILD_USAGE_EXAMPLES": "OFF",
        "BUILD_SHARED_LIBS": "ON", "CMAKE_FIND_USE_PACKAGE_REGISTRY": "OFF",
        "CMAKE_FIND_USE_SYSTEM_PACKAGE_REGISTRY": "OFF",
        "FETCHCONTENT_FULLY_DISCONNECTED": "ON", "CMAKE_INSTALL_PREFIX": str(install),
        "fastcdr_DIR": str(base / "fastcdr2/install/lib/cmake/fastcdr"),
        "fastrtps_DIR": str(base / "fastdds214_native/install/share/fastrtps/cmake"),
        "foonathan_memory_DIR": "/opt/ros/humble/lib/foonathan_memory/cmake",
    }
    configure = ["cmake", "-S", str(source), "-B", str(build)] + [
        f"-D{key}={value}" for key, value in flags.items()]
    return {"source": str(source), "output_root": str(output), "build": str(build),
            "install": str(install), "source_commit": COMMIT, "max_jobs": 2,
            "total_timeout_seconds": TOTAL_TIMEOUT, "max_output_bytes": MAX_OUTPUT,
            "qualification": "NOT_QUALIFIED", "final_method": "NOT_COMPLETE",
            "commands": [prefix + configure,
                         prefix + ["cmake", "--build", str(build), "--parallel", "2"],
                         prefix + ["cmake", "--install", str(build)]]}


def isolated_environment(source: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return an environment stripped of build, loader, network, and Git injection."""
    banned = ("GIT_", "CMAKE_")
    exact = {"CPATH", "LIBRARY_PATH", "LD_LIBRARY_PATH", "PKG_CONFIG_PATH",
             "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY",
             "http_proxy", "https_proxy", "all_proxy", "no_proxy"}
    env = {k: v for k, v in (source or os.environ).items()
           if k not in exact and not k.startswith(banned)}
    env.update({"GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": "/dev/null",
                "GIT_CONFIG_SYSTEM": "/dev/null", "GIT_CONFIG_COUNT": "0",
                "GIT_TERMINAL_PROMPT": "0", "GIT_NO_REPLACE_OBJECTS": "1",
                "CMAKE_BUILD_PARALLEL_LEVEL": "2", "LC_ALL": "C"})
    return env


def _validate_chain(path: Path, allow_missing: bool = False) -> None:
    """Reject symbolic links, special ancestors, and foreign-owned components."""
    current = Path(path.absolute().anchor)
    for part in path.absolute().parts[1:]:
        current /= part
        try:
            info = current.lstat()
        except FileNotFoundError:
            if allow_missing:
                continue
            raise Blocked(f"missing path: {current}") from None
        if stat.S_ISLNK(info.st_mode) or not (stat.S_ISDIR(info.st_mode) or current == path):
            raise Blocked(f"unsafe path component: {current}")
        if current == path.absolute() and info.st_uid != os.geteuid():
            raise Blocked(f"foreign-owned path component: {current}")


def _sha256(path: Path) -> str:
    """Hash one regular, single-link file without following a final symlink."""
    fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise Blocked(f"unsafe evidence file: {path}")
        digest = hashlib.sha256()
        while chunk := os.read(fd, 1024 * 1024):
            digest.update(chunk)
        return digest.hexdigest()
    finally:
        os.close(fd)


def _require_hash(path: Path, expected: str) -> None:
    """Require an exact regular-file SHA-256 identity."""
    if _sha256(path) != expected:
        raise Blocked(f"hash mismatch: {path}")


def validate_dependencies(base: Path) -> dict:
    """Validate the exact audited libraries, configs, archives, and link targets."""
    fastdds = base / "fastdds214_native/install"
    cfg = fastdds / "share/fastrtps/cmake"
    fastcdr = base / "fastcdr2/install/lib"
    items = {
        fastdds / "lib/libfastrtps.so.2.14.5": PINS["fastdds"],
        cfg / "fastrtps-config.cmake": PINS["config"],
        cfg / "fastrtps-shared-targets.cmake": PINS["shared"],
        cfg / "fastrtps-shared-targets-release.cmake": PINS["release"],
        fastcdr / "libfastcdr.so.2.2.0": PINS["fastcdr"],
        Path("/opt/ros/humble/lib/libfoonathan_memory-0.7.1.a"): PINS["foonathan"],
    }
    for path, digest in items.items():
        _require_hash(path, digest)
    links = {fastdds / "lib/libfastrtps.so": "libfastrtps.so.2.14",
             fastdds / "lib/libfastrtps.so.2.14": "libfastrtps.so.2.14.5",
             fastcdr / "libfastcdr.so": "libfastcdr.so.2",
             fastcdr / "libfastcdr.so.2": "libfastcdr.so.2.2.0"}
    for path, target in links.items():
        if not path.is_symlink() or os.readlink(path) != target:
            raise Blocked(f"unexpected dependency symlink: {path}")
    if list((base / "fastcdr2/install").glob("lib*/libfastcdr.so.1*")):
        raise Blocked("legacy libfastcdr.so.1 rejected")
    return {str(path): digest for path, digest in items.items()}


def run_bounded(argv: Sequence[str], cwd: Path, timeout: float,
                env: Mapping[str, str], max_output: int = MAX_OUTPUT,
                popen: Callable = subprocess.Popen) -> tuple[int, bytes]:
    """Run an argv-only process group with strict time and combined-output limits."""
    process = None
    selector = selectors.DefaultSelector()
    output = bytearray()
    try:
        process = popen(list(argv), cwd=str(cwd), env=dict(env), stdin=subprocess.DEVNULL,
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                        start_new_session=True, bufsize=0)
        if process.stdout is None:
            raise Blocked("child output unavailable")
        os.set_blocking(process.stdout.fileno(), False)
        selector.register(process.stdout, selectors.EVENT_READ)
        deadline = time.monotonic() + timeout
        while selector.get_map():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise Blocked("cumulative command timeout")
            for key, _ in selector.select(min(remaining, .1)):
                chunk = os.read(key.fd, min(65536, max_output + 1 - len(output)))
                if chunk:
                    output.extend(chunk)
                    if len(output) > max_output:
                        raise Blocked("stage output limit exceeded")
                else:
                    selector.unregister(key.fileobj)
        return process.wait(timeout=max(0.0, deadline - time.monotonic())), bytes(output)
    except (OSError, subprocess.SubprocessError) as exc:
        raise Blocked(f"child supervision failed: {exc}") from exc
    finally:
        selector.close()
        if process is not None:
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                    process.wait(timeout=2)
                except (ProcessLookupError, subprocess.TimeoutExpired):
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait()
            if process.stdout is not None:
                process.stdout.close()


def _git(source: Path, args: Sequence[str], runner: Callable) -> str:
    """Run a read-only isolated Git identity query and return strict text."""
    command = ["git", "--no-optional-locks", "-c", "core.hooksPath=/dev/null",
               "-c", "credential.helper=", "-c", "protocol.allow=never", *args]
    code, raw = runner(command, source, 30.0, isolated_environment())
    if code:
        raise Blocked(f"Git identity query failed ({code})")
    return raw.decode("utf-8", "strict").strip()


def validate_source(source: Path, runner: Callable) -> dict:
    """Reuse the pinned fetch guard and verify exact URL, tag, commit, and cleanliness."""
    try:
        source_guard._validate_git_admin(source)
        source_guard._validate_source_tree(source)
        source_guard._validate_local_config(source)
    except source_guard.Blocked as exc:
        raise Blocked(str(exc)) from exc
    identity = {"url": _git(source, ["remote", "get-url", "origin"], runner),
                "head": _git(source, ["rev-parse", "--verify", "HEAD"], runner),
                "tag": _git(source, ["rev-parse", "--verify", f"refs/tags/{TAG}^{{commit}}"], runner),
                "branch": _git(source, ["rev-parse", "--abbrev-ref", "HEAD"], runner),
                "status": _git(source, ["status", "--porcelain=v1", "--untracked-files=all"], runner)}
    if identity != {"url": URL, "head": COMMIT, "tag": COMMIT,
                    "branch": "HEAD", "status": ""}:
        raise Blocked("Agent source identity mismatch")
    return identity


def preflight(repo: Path, *, runner: Callable = run_bounded,
              which: Callable = shutil.which) -> dict:
    """Perform the complete owner preflight without creating or changing files."""
    report = build_plan(repo) | {"mode": "preflight", "status": "BLOCKED",
                                 "reason": "unknown", "runtime_claim": False}
    try:
        repo, base = repo.absolute(), repo.absolute() / BASE
        _validate_chain(repo)
        missing = [name for name in ("git", "cmake", "bwrap", "readelf") if not which(name)]
        if missing:
            raise Blocked("missing tools: " + ", ".join(missing))
        source = Path(report["source"])
        _validate_chain(source)
        report["source_identity"] = validate_source(source, runner)
        report["dependency_hashes"] = validate_dependencies(base)
        output = Path(report["output_root"])
        _validate_chain(output, allow_missing=True)
        if output.exists() and (not output.is_dir() or any(output.iterdir())):
            raise Blocked("output exists and is not an empty real directory")
        if (output / REPORT).exists() or (output / REPORT).is_symlink():
            raise Blocked("existing report cannot be overwritten")
        report.update(status="READY", reason="read-only owner preflight passed")
    except Exception as exc:
        # Preflight must convert tool/guard failures into evidence, never escape
        # into an owner workflow that might incorrectly continue to execution.
        report["reason"] = str(exc)
    return report


def _cache_evidence(build: Path, base: Path) -> dict:
    """Require CMake's three package directories to resolve to audited locations."""
    cache = build / "CMakeCache.txt"
    if cache.is_symlink() or not cache.is_file() or cache.stat().st_size > 4 * 1024 * 1024:
        raise Blocked("missing or unsafe CMake cache")
    entries = {}
    for line in cache.read_text(encoding="utf-8").splitlines():
        match = re.fullmatch(r"([^:=]+):[^=]+=(.*)", line)
        if match:
            if match.group(1) in entries:
                raise Blocked("duplicate CMake cache key")
            entries[match.group(1)] = match.group(2)
    expected = {"fastcdr_DIR": str(base / "fastcdr2/install/lib/cmake/fastcdr"),
                "fastrtps_DIR": str(base / "fastdds214_native/install/share/fastrtps/cmake"),
                "foonathan_memory_DIR": "/opt/ros/humble/lib/foonathan_memory/cmake"}
    if any(entries.get(key) != value for key, value in expected.items()):
        raise Blocked("CMake cache dependency resolution mismatch")
    return expected


def validate_install(install: Path, runner: Callable) -> dict:
    """Validate the official executable and Agent shared library with actual readelf output."""
    executable = install / "bin/MicroXRCEAgent"
    libraries = [path for pattern in ("lib/libmicroxrcedds_agent.so*",
                                       "lib64/libmicroxrcedds_agent.so*")
                 for path in install.glob(pattern) if path.is_file() and not path.is_symlink()]
    if executable.is_symlink() or not executable.is_file() or len(libraries) != 1:
        raise Blocked("official MicroXRCEAgent executable or Agent shared library missing")
    evidence = {}
    for label, path in (("executable", executable), ("library", libraries[0])):
        code, raw = runner(["readelf", "-d", str(path)], install, 30.0,
                           isolated_environment(), MAX_OUTPUT)
        text = raw.decode("utf-8", "strict")
        if code:
            raise Blocked(f"readelf failed for {label}")
        needed = re.findall(r"\(NEEDED\)\s+Shared library: \[([^]]+)\]", text)
        if "libfastcdr.so.1" in needed:
            raise Blocked("legacy libfastcdr.so.1 linkage rejected")
        if label == "library" and ("libfastrtps.so.2.14" not in needed or
                                   "libfastcdr.so.2" not in needed):
            raise Blocked("Agent library lacks Fast-DDS 2.14 or Fast-CDR2 linkage")
        evidence[label] = {"path": str(path), "sha256": _sha256(path), "needed": needed}
    return evidence


def _write_report(root: Path, report: Mapping) -> None:
    """Create the sole report atomically and refuse every existing destination."""
    destination = root / REPORT
    if destination.exists() or destination.is_symlink():
        raise Blocked("existing report cannot be overwritten")
    raw = (json.dumps(dict(report), sort_keys=True, indent=2) + "\n").encode()
    temporary = root / f".report-{os.getpid()}-{time.monotonic_ns()}"
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    try:
        os.write(fd, raw)
        os.fsync(fd)
    finally:
        os.close(fd)
    os.link(temporary, destination, follow_symlinks=False)
    temporary.unlink()


def execute(repo: Path, *, runner: Callable = run_bounded,
            clock: Callable = time.monotonic, which: Callable = shutil.which) -> dict:
    """Execute one owner-authorized isolated build using one cumulative time budget."""
    report = preflight(repo, runner=runner, which=which) | {"mode": "execute", "stages": []}
    root = Path(report["output_root"])
    if report["status"] != "READY":
        return report
    try:
        root.mkdir(mode=0o700, exist_ok=True)
        build, install = Path(report["build"]), Path(report["install"])
        build.mkdir(mode=0o700)
        install.mkdir(mode=0o700)
        separator = report["commands"][0].index("--")
        code, _ = runner(report["commands"][0][:separator + 1] + ["/usr/bin/true"],
                         root, 30.0, isolated_environment(), MAX_OUTPUT)
        if code:
            raise Blocked("bubblewrap isolation probe failed")
        started = clock()
        for name, command in zip(("configure", "build", "install"), report["commands"]):
            remaining = TOTAL_TIMEOUT - (clock() - started)
            if remaining <= 0:
                raise Blocked("cumulative build timeout")
            code, raw = runner(command, root, remaining, isolated_environment(), MAX_OUTPUT)
            report["stages"].append({"name": name, "returncode": code,
                                     "output_bytes": len(raw),
                                     "output_sha256": hashlib.sha256(raw).hexdigest(),
                                     "output_excerpt": raw[:4096].decode("utf-8", "replace")})
            if code:
                raise Blocked(f"{name} failed ({code})")
        base = repo.absolute() / BASE
        report["cmake_cache"] = _cache_evidence(build, base)
        report["artifacts"] = validate_install(install, runner)
        report.update(status="PASS", reason="offline software install verified; no runtime claim")
    except Exception as exc:
        # A runner or evidence-reader exception is a terminal build result and
        # consumes the same aggregate budget; there is deliberately no retry.
        report.update(status="BLOCKED", reason=str(exc))
    try:
        _write_report(root, report)
    except (Blocked, OSError) as exc:
        report.update(status="BLOCKED", reason=f"report failure: {exc}")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    """Run read-only preflight by default; build only with explicit ``--execute``."""
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--preflight", action="store_true")
    modes.add_argument("--execute", action="store_true")
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    args = parser.parse_args(argv)
    result = execute(args.repo) if args.execute else preflight(args.repo)
    print(json.dumps(result, sort_keys=True, indent=2))
    return 0 if result["status"] in {"READY", "PASS"} else 2


if __name__ == "__main__":
    raise SystemExit(main())
