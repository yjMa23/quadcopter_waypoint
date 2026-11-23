#!/usr/bin/env python3
"""Preflight and bound one owner-side, noninteractive pinned PX4 SIH smoke."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import selectors
import signal
import socket
import stat
import subprocess
import sys
import time
from typing import Any

SOURCE_COMMIT = "6ea3539157ca358c70a515878b77077af7d4611d"
BINARY_SHA256 = "0e98b66c5727f0a75fbf61ca8bcb9db0e60705660950c0b716cb888d7c734ca5"
PX4_SYS_AUTOSTART = "10040"
NONINTERACTIVE_FLAG = "-d"
MAX_SECONDS = 30
MAX_OUTPUT_BYTES = 262144
INSTANCE = 0
OWNER_ROOT = Path("/home/wlsea1/.devspace/worktrees/quadcopter_waypoint-3cc8ef01/.dual_ai_runtime/rl_campaign/native_builds/px4_sih_v1")
SOURCE_ROOT = OWNER_ROOT / "PX4-Autopilot"
BUILD_ROOT = SOURCE_ROOT / "build/px4_sitl_default"
BINARY = BUILD_ROOT / "bin/px4"
ROOTFS = BUILD_ROOT / "etc"
TARGET = OWNER_ROOT / "bounded_smoke_v1"
REQUIRED_ENDPOINTS = (("127.0.0.1", 14540), ("127.0.0.1", 14580))
PROMPT_LIMIT = 8
GRACE_SECONDS = 0.5


def stable_json(value: Any) -> str:
    """Return deterministic canonical JSON followed by one newline."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n"


def _safe_boundary(path: Path) -> str | None:
    """Return an error if an existing path boundary is symlinked."""
    current = Path(path.anchor)
    for part in path.parts[1:]:
        current /= part
        try:
            if stat.S_ISLNK(current.lstat().st_mode):
                return f"symlink boundary: {current}"
        except FileNotFoundError:
            break
        except OSError as exc:
            return f"unreadable boundary: {current}: {exc}"
    return None


def _git_head(source: Path) -> str:
    """Resolve a loose or packed Git HEAD without invoking Git."""
    head = (source / ".git/HEAD").read_text(encoding="ascii").strip()
    if not head.startswith("ref: "):
        return head
    ref = head[5:]
    loose = source / ".git" / ref
    if loose.is_file() and not loose.is_symlink():
        return loose.read_text(encoding="ascii").strip()
    packed = source / ".git/packed-refs"
    for line in packed.read_text(encoding="ascii").splitlines():
        fields = line.split()
        if len(fields) == 2 and fields[1] == ref:
            return fields[0]
    raise ValueError("HEAD reference cannot be resolved")


def _sha256(path: Path) -> str:
    """Return the SHA-256 digest of a regular file using bounded chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _process_collisions(proc_root: Path = Path("/proc")) -> list[dict[str, Any]]:
    """Return relevant live PX4 or Micro XRCE Agent process observations."""
    collisions = []
    try:
        entries = list(proc_root.iterdir())
    except OSError as exc:
        raise ValueError(f"cannot inspect process table: {exc}") from exc
    for entry in entries:
        if not entry.name.isdigit() or int(entry.name) == os.getpid():
            continue
        try:
            raw = (entry / "cmdline").read_bytes()
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
        command = raw.replace(b"\0", b" ").decode("utf-8", "replace").strip()
        leaf = command.lower()
        if re.search(r"(^|[/ ])px4(?: |$)", leaf) or "microxrceagent" in leaf or "micrortps_agent" in leaf:
            collisions.append({"pid": int(entry.name), "command": command[:512]})
    return sorted(collisions, key=lambda item: item["pid"])


def _endpoint_collisions(endpoints: tuple[tuple[str, int], ...] = REQUIRED_ENDPOINTS) -> list[str]:
    """Probe required UDP endpoints read-only and return occupied addresses."""
    occupied = []
    for host, port in endpoints:
        probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            probe.bind((host, port))
        except OSError:
            occupied.append(f"udp://{host}:{port}")
        finally:
            probe.close()
    return occupied


def command_contract(binary: Path = BINARY, rootfs: Path = ROOTFS, target: Path = TARGET) -> dict[str, Any]:
    """Return the exact direct-PX4 argv, cwd, and fixed environment overlay."""
    return {
        # The direct px4 '-d' mode suppresses the interactive pxh loop.
        "argv": [str(binary), NONINTERACTIVE_FLAG, str(rootfs), "-i", str(INSTANCE)],
        "cwd": str(target),
        "environment": {"PX4_SYS_AUTOSTART": PX4_SYS_AUTOSTART},
        "stdin": "DEVNULL",
        "stdout": "PIPE",
        "stderr": "PIPE",
        "start_new_session": True,
    }


def prepare_target(owner_root: Path = OWNER_ROOT, target: Path = TARGET) -> dict[str, Any]:
    """Create only the fixed empty target and return a fail-closed report.

    The opened owner-root descriptor confines all leaf operations and defines
    the required uid and gid. This function never creates parents, repairs
    existing state, cleans, or removes anything.
    """
    errors: list[str] = []
    outcome = "BLOCKED"
    observed: dict[str, Any] = {}
    if owner_root != OWNER_ROOT or target != owner_root / TARGET.name:
        errors.append("foreign owner root or target path")
    boundary_problem = _safe_boundary(owner_root)
    if boundary_problem:
        errors.append(boundary_problem)
    try:
        owner_stat = owner_root.lstat()
        if stat.S_ISLNK(owner_stat.st_mode) or not stat.S_ISDIR(owner_stat.st_mode):
            errors.append("owner root is not a non-symlink directory")
        else:
            observed["expected_owner"] = {"uid": owner_stat.st_uid, "gid": owner_stat.st_gid}
    except OSError as exc:
        errors.append(f"owner root unavailable: {exc}")
        owner_stat = None
    owner_fd: int | None = None
    if not errors and owner_stat is not None:
        try:
            flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
            owner_fd = os.open(owner_root, flags)
            opened_owner_stat = os.fstat(owner_fd)
            if (opened_owner_stat.st_dev, opened_owner_stat.st_ino) != \
                    (owner_stat.st_dev, owner_stat.st_ino):
                errors.append("owner root changed while opening")
        except OSError as exc:
            errors.append(f"owner root cannot be opened safely: {exc}")
    if not errors and owner_fd is not None:
        target_fd: int | None = None
        try:
            try:
                target_stat = os.stat(TARGET.name, dir_fd=owner_fd, follow_symlinks=False)
            except FileNotFoundError:
                try:
                    # dir_fd confines creation to the already verified owner root.
                    os.mkdir(TARGET.name, mode=0o700, dir_fd=owner_fd)
                    outcome = "CREATED"
                except OSError as exc:
                    errors.append(f"target creation failed or raced: {exc}")
                target_stat = None
            except OSError as exc:
                errors.append(f"target cannot be inspected: {exc}")
                target_stat = None
            else:
                outcome = "ALREADY_PREPARED"
            if not errors:
                try:
                    target_fd = os.open(TARGET.name, flags, dir_fd=owner_fd)
                    target_stat = os.fstat(target_fd)
                    named_target_stat = os.stat(
                        TARGET.name, dir_fd=owner_fd, follow_symlinks=False)
                    if (named_target_stat.st_dev, named_target_stat.st_ino) != \
                            (target_stat.st_dev, target_stat.st_ino):
                        errors.append("target changed while opening")
                except OSError as exc:
                    errors.append(f"target cannot be opened safely: {exc}")
            if target_stat is not None and not errors:
                permissions = stat.S_IMODE(target_stat.st_mode)
                observed["target"] = {"uid": target_stat.st_uid, "gid": target_stat.st_gid,
                                      "permissions": oct(permissions)}
                if not stat.S_ISDIR(target_stat.st_mode):
                    errors.append("target is not a non-symlink directory")
                elif permissions != 0o700:
                    errors.append("target permissions are not 0o700")
                elif (target_stat.st_uid, target_stat.st_gid) != (owner_stat.st_uid, owner_stat.st_gid):
                    errors.append("target owner does not match owner root")
                else:
                    try:
                        if os.listdir(target_fd):
                            errors.append("target directory is not empty")
                    except OSError as exc:
                        errors.append(f"target emptiness cannot be inspected: {exc}")
            if target_fd is not None:
                try:
                    final_target_stat = os.stat(
                        TARGET.name, dir_fd=owner_fd, follow_symlinks=False)
                    opened_target_stat = os.fstat(target_fd)
                    if (final_target_stat.st_dev, final_target_stat.st_ino) != \
                            (opened_target_stat.st_dev, opened_target_stat.st_ino):
                        errors.append("target changed during preparation")
                except OSError as exc:
                    errors.append(f"target cannot be re-inspected: {exc}")
            try:
                final_owner_stat = owner_root.lstat()
                if (final_owner_stat.st_dev, final_owner_stat.st_ino) != \
                        (owner_stat.st_dev, owner_stat.st_ino):
                    errors.append("owner root changed during preparation")
            except OSError as exc:
                errors.append(f"owner root cannot be re-inspected: {exc}")
        finally:
            if target_fd is not None:
                os.close(target_fd)
            os.close(owner_fd)
            owner_fd = None
    if owner_fd is not None:
        os.close(owner_fd)
    if errors:
        outcome = "BLOCKED"
    return {
        "schema_version": 1, "goal": "PX4_NONINTERACTIVE_SIH_LOG_BOUNDED_SMOKE_V1",
        "mode": "PREPARE_TARGET", "status": outcome, "verdict": "NOT_QUALIFIED",
        "errors": errors, "observed": observed, "final_method": "NOT_COMPLETE",
    }


def preflight(source: Path = SOURCE_ROOT, build: Path = BUILD_ROOT, binary: Path = BINARY,
              rootfs: Path = ROOTFS, target: Path = TARGET, check_runtime: bool = True,
              expected_commit: str = SOURCE_COMMIT, expected_sha256: str = BINARY_SHA256) -> dict[str, Any]:
    """Perform the read-only identity, filesystem, generator, and collision gates."""
    errors: list[str] = []
    observed: dict[str, Any] = {}
    for name, path in (("source", source), ("build", build), ("binary", binary),
                       ("rootfs", rootfs), ("target", target)):
        problem = _safe_boundary(path)
        if problem:
            errors.append(f"{name}: {problem}")
    try:
        observed["source_commit"] = _git_head(source)
        if observed["source_commit"] != expected_commit:
            errors.append("source commit mismatch")
    except (OSError, UnicodeError, ValueError) as exc:
        errors.append(f"source identity unavailable: {exc}")
    try:
        mode = binary.lstat().st_mode
        if not stat.S_ISREG(mode) or stat.S_ISLNK(mode):
            raise ValueError("binary is not a non-symlink regular file")
        if not os.access(binary, os.X_OK):
            errors.append("binary is not executable")
        with binary.open("rb") as stream:
            observed["binary_elf_magic"] = stream.read(4).hex()
        if observed["binary_elf_magic"] != "7f454c46":
            errors.append("binary is not ELF")
        observed["binary_sha256"] = _sha256(binary)
        if observed["binary_sha256"] != expected_sha256:
            errors.append("binary SHA-256 mismatch")
    except (OSError, ValueError) as exc:
        errors.append(f"binary invalid: {exc}")
    if not rootfs.is_dir() or rootfs.is_symlink() or not (rootfs / "init.d-posix/rcS").is_file():
        errors.append("rootfs is missing, symlinked, or lacks init.d-posix/rcS")
    cache = build / "CMakeCache.txt"
    try:
        generator = next(line.split("=", 1)[1] for line in cache.read_text(encoding="utf-8").splitlines()
                         if line.startswith("CMAKE_GENERATOR:INTERNAL="))
        observed["cmake_generator"] = generator
        if generator != "Ninja":
            errors.append("saved CMake generator is not Ninja")
    except (OSError, StopIteration, UnicodeError):
        errors.append("saved CMake generator unavailable")
    if not target.is_dir() or target.is_symlink():
        errors.append("isolated target directory is absent or invalid")
    elif any(target.iterdir()):
        errors.append("isolated target directory is not empty")
    if check_runtime:
        try:
            observed["process_collisions"] = _process_collisions()
            if observed["process_collisions"]:
                errors.append("relevant process collision")
        except ValueError as exc:
            errors.append(str(exc))
        observed["endpoint_collisions"] = _endpoint_collisions()
        if observed["endpoint_collisions"]:
            errors.append("required endpoint collision")
    report = {
        "schema_version": 1, "goal": "PX4_NONINTERACTIVE_SIH_LOG_BOUNDED_SMOKE_V1",
        "mode": "PREFLIGHT", "status": "QUALIFIED" if not errors else "BLOCKED",
        "verdict": "NOT_QUALIFIED", "errors": errors, "observed": observed,
        "contract": command_contract(binary, rootfs, target), "limits": {
            "max_seconds": MAX_SECONDS, "max_output_bytes": MAX_OUTPUT_BYTES},
        "final_method": "NOT_COMPLETE",
    }
    return report


def _session_members(session_id: int, proc_root: Path = Path("/proc")) -> list[int]:
    """Return Linux process IDs that still belong to the launched session."""
    members = []
    try:
        entries = list(proc_root.iterdir())
    except OSError:
        return [-1]
    for entry in entries:
        if not entry.name.isdigit():
            continue
        try:
            fields = (entry / "stat").read_text(encoding="ascii").split()
            if len(fields) > 5 and int(fields[5]) == session_id:
                members.append(int(entry.name))
        except (OSError, ValueError):
            continue
    return sorted(members)


def _stop_group(process: subprocess.Popen[bytes], trace: list[str]) -> None:
    """Stop the complete process group with bounded TERM then KILL grace."""
    for sig, label in ((signal.SIGTERM, "SIGTERM"), (signal.SIGKILL, "SIGKILL")):
        if not _session_members(process.pid):
            return
        try:
            os.killpg(process.pid, sig)
            trace.append(label)
        except ProcessLookupError:
            return
        deadline = time.monotonic() + GRACE_SECONDS
        while time.monotonic() < deadline and _session_members(process.pid):
            time.sleep(0.01)


def _read_pipe(file_descriptor: int) -> bytes:
    """Read one bounded chunk from a ready nonblocking output pipe."""
    return os.read(file_descriptor, 65536)


def evaluate_evidence(output: bytes, returncode: int | None, stop_reason: str | None,
                      cleanup_complete: bool) -> dict[str, Any]:
    """Classify untrusted console clues without treating printed claims as proof."""
    text = output.decode("utf-8", "replace")
    checks = {
        "sih_module": bool(re.search(r"simulator_sih", text, re.I)),
        "simulator_connected": bool(re.search(r"simulator.*connect", text, re.I)),
        "state_progression": bool(re.search(r"(?:time|timestamp|step|update)[=: ]+[1-9][0-9]*", text, re.I)),
    }
    contradictory = bool(re.search(r"fake|fabricated|not actually sih|pxh>", text, re.I))
    clues_complete = (all(checks.values()) and not contradictory and returncode == 0
                      and stop_reason is None and cleanup_complete)
    # PX4 controls both captured streams, so even a complete-looking transcript
    # cannot authenticate internal SIH state or dynamics. V1 therefore records
    # the clues for review but deliberately cannot promote them to qualification.
    return {
        "checks": checks,
        "contradictory": contradictory,
        "console_clues_complete": clues_complete,
        "authenticated_internal_progression": False,
        "qualification_blocker": "console output is not authenticated internal SIH state",
        "passed": False,
    }


def supervise(argv: list[str], cwd: Path, environment: dict[str, str], max_seconds: float = MAX_SECONDS,
              max_output_bytes: int = MAX_OUTPUT_BYTES) -> dict[str, Any]:
    """Launch and fail-closed supervise one process session within fixed caps."""
    started = time.monotonic()
    process: subprocess.Popen[bytes] | None = None
    selector: selectors.BaseSelector | None = None
    captured = {"stdout": bytearray(), "stderr": bytearray()}
    observed = {"stdout": 0, "stderr": 0}
    stop_reason: str | None = None
    trace: list[str] = []
    exception: dict[str, str] | None = None
    cleanup_errors: list[dict[str, str]] = []
    returncode: int | None = None

    try:
        process = subprocess.Popen(argv, cwd=cwd, env=environment, stdin=subprocess.DEVNULL,
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   start_new_session=True)
        selector = selectors.DefaultSelector()
        for name, stream in (("stdout", process.stdout), ("stderr", process.stderr)):
            if stream is None:
                raise RuntimeError(f"missing {name} pipe")
            os.set_blocking(stream.fileno(), False)
            selector.register(stream, selectors.EVENT_READ, name)
        while selector.get_map():
            remaining = max_seconds - (time.monotonic() - started)
            if remaining <= 0:
                stop_reason = "timeout"
                break
            events = selector.select(min(0.05, remaining))
            for key, _ in events:
                chunk = _read_pipe(key.fileobj.fileno())
                if not chunk:
                    selector.unregister(key.fileobj)
                    continue
                name = key.data
                observed[name] += len(chunk)
                room = max_output_bytes - sum(len(value) for value in captured.values())
                if room > 0:
                    captured[name].extend(chunk[:room])
                combined = bytes(captured["stdout"] + captured["stderr"])
                if observed["stdout"] + observed["stderr"] > max_output_bytes:
                    stop_reason = "output_budget"
                    break
                if combined.lower().count(b"pxh>") > PROMPT_LIMIT:
                    stop_reason = "prompt_flood"
                    break
            if stop_reason:
                break
            if process.poll() is not None and not events:
                continue
        if stop_reason or _session_members(process.pid):
            _stop_group(process, trace)
    except Exception as exc:
        stop_reason = "supervision_error"
        exception = {"type": type(exc).__name__, "message": str(exc)}
        # Once Popen succeeds, every exceptional path must stop only that new
        # session before descriptor cleanup can obscure the original failure.
        if process is not None:
            try:
                _stop_group(process, trace)
            except Exception as cleanup_exc:
                cleanup_errors.append({"operation": "stop_group", "type": type(cleanup_exc).__name__,
                                       "message": str(cleanup_exc)})
    finally:
        if selector is not None:
            try:
                selector.close()
            except Exception as cleanup_exc:
                if exception is None:
                    stop_reason = "supervision_error"
                    exception = {"type": type(cleanup_exc).__name__, "message": str(cleanup_exc)}
                cleanup_errors.append({"operation": "selector_close",
                                       "type": type(cleanup_exc).__name__, "message": str(cleanup_exc)})
        if process is not None:
            for name, stream in (("stdout", process.stdout), ("stderr", process.stderr)):
                if stream is not None:
                    try:
                        stream.close()
                    except Exception as cleanup_exc:
                        if exception is None:
                            stop_reason = "supervision_error"
                            exception = {"type": type(cleanup_exc).__name__, "message": str(cleanup_exc)}
                        cleanup_errors.append({"operation": f"{name}_close",
                                               "type": type(cleanup_exc).__name__,
                                               "message": str(cleanup_exc)})

    if process is not None:
        try:
            returncode = process.wait(timeout=GRACE_SECONDS)
        except subprocess.TimeoutExpired:
            try:
                _stop_group(process, trace)
            except Exception as cleanup_exc:
                cleanup_errors.append({"operation": "wait_stop_group",
                                       "type": type(cleanup_exc).__name__, "message": str(cleanup_exc)})
            try:
                returncode = process.wait(timeout=GRACE_SECONDS)
            except Exception as cleanup_exc:
                if exception is None:
                    stop_reason = "supervision_error"
                    exception = {"type": type(cleanup_exc).__name__, "message": str(cleanup_exc)}
                cleanup_errors.append({"operation": "wait", "type": type(cleanup_exc).__name__,
                                       "message": str(cleanup_exc)})
        except Exception as cleanup_exc:
            if exception is None:
                stop_reason = "supervision_error"
                exception = {"type": type(cleanup_exc).__name__, "message": str(cleanup_exc)}
            cleanup_errors.append({"operation": "wait", "type": type(cleanup_exc).__name__,
                                   "message": str(cleanup_exc)})
    members = _session_members(process.pid) if process is not None else []
    retained = bytes(captured["stdout"] + captured["stderr"])
    cleanup_complete = process is None or (not members and returncode is not None)
    evidence = evaluate_evidence(retained, returncode, stop_reason, cleanup_complete)
    return {
        "duration_seconds": round(time.monotonic() - started, 6), "returncode": returncode,
        "exit_signal": -returncode if returncode is not None and returncode < 0 else None,
        "process_started": process is not None, "stop_reason": stop_reason,
        "exception": exception, "termination_trace": trace,
        "bytes_observed": observed | {"total": observed["stdout"] + observed["stderr"]},
        "bytes_retained": {"stdout": len(captured["stdout"]), "stderr": len(captured["stderr"]),
                           "total": len(retained)},
        "truncated": observed["stdout"] + observed["stderr"] > len(retained),
        "output": {name: bytes(value).decode("utf-8", "replace") for name, value in captured.items()},
        "cleanup": {"remaining_session_members": members, "complete": cleanup_complete,
                    "errors": cleanup_errors},
        "evidence": evidence, "verdict": "NOT_QUALIFIED",
    }


def execute() -> dict[str, Any]:
    """Re-run all gates and perform at most one fixed owner-side attempt."""
    gate = preflight()
    gate["mode"] = "EXECUTE"
    if gate["status"] != "QUALIFIED":
        return gate
    contract = gate["contract"]
    environment = os.environ.copy()
    environment.update(contract["environment"])
    gate["attempt"] = supervise(contract["argv"], Path(contract["cwd"]), environment)
    gate["status"] = ("BLOCKED" if not gate["attempt"]["process_started"]
                      or gate["attempt"]["stop_reason"] == "supervision_error" else "COMPLETED")
    gate["verdict"] = gate["attempt"]["verdict"]
    return gate


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse mutually exclusive preflight, target preparation, and execute modes."""
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--preflight", action="store_true", help="run the default read-only checks")
    modes.add_argument("--prepare-target", action="store_true",
                       help="owner-only: create the fixed isolated target")
    modes.add_argument("--execute", action="store_true", help="owner-only: make one bounded attempt")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Print one canonical report and fail closed unless the selected mode qualifies."""
    args = parse_args(argv)
    try:
        report = (execute() if args.execute else prepare_target()
                  if args.prepare_target else preflight())
    except Exception as exc:
        report = {
            "schema_version": 1, "goal": "PX4_NONINTERACTIVE_SIH_LOG_BOUNDED_SMOKE_V1",
            "mode": ("EXECUTE" if args.execute else "PREPARE_TARGET"
                     if args.prepare_target else "PREFLIGHT"), "status": "BLOCKED",
            "verdict": "NOT_QUALIFIED", "stop_reason": "supervision_error",
            "exception": {"type": type(exc).__name__, "message": str(exc)},
            "final_method": "NOT_COMPLETE",
        }
    sys.stdout.write(stable_json(report))
    return 0 if report["status"] == "QUALIFIED" or report["verdict"] == "SIH_SMOKE_PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
