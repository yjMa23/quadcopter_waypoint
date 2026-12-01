"""Persist controller evidence and supervise only owned Linux subprocesses."""

from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import json
import os
from pathlib import Path
import secrets
import signal
import subprocess
import sys
import tempfile
import time


class Busy(RuntimeError):
    """Indicate a lock currently owned by another controller."""


class Interrupted(RuntimeError):
    """Leave an interrupted job available for a safe explicit resume."""


class Blocked(RuntimeError):
    """Stop a job whose contract, evidence or budgets prohibit progress."""


class IsolationBlocked(Blocked):
    """Indicate that the native permission boundary could not be established."""


class Cancelled(RuntimeError):
    """Represent a requested job cancellation."""


@contextmanager
def file_lock(path, *, wait=False):
    """Serialize owners of a runtime resource through a Linux advisory lock."""
    with path.open("a+b") as handle:
        try:
            mode = fcntl.LOCK_EX if wait else fcntl.LOCK_EX | fcntl.LOCK_NB
            fcntl.flock(handle.fileno(), mode)
        except BlockingIOError as exc:
            raise Busy(f"Another process holds {path.name}") from exc
        yield


def read_json(path):
    """Read a UTF-8 JSON document."""
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path, data):
    """Atomically replace one JSON document and fsync the file and directory."""
    fd, temporary = tempfile.mkstemp(prefix=".write-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=True, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        Path(temporary).unlink(missing_ok=True)


def append_event(path, event, **data):
    """Append a timestamped durable event without rewriting past evidence."""
    entry = {"time": time.time(), "event": event, **data}
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, ensure_ascii=True, allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def process_identity(pid):
    """Read Linux boot, process-group, session and start-time identity."""
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        if fields[0] in {"Z", "X"}:
            return None
        boot_id = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        return {
            "pid": int(pid), "pgid": int(fields[2]), "session": int(fields[3]),
            "start_time": int(fields[19]), "boot_id": boot_id,
        }
    except (OSError, IndexError, ValueError):
        return None


def matches_process(record):
    """Check whether the recorded process identity still names the same live process."""
    if not record:
        return False
    current = process_identity(record["pid"])
    return current is not None and all(record.get(key) == value for key, value in current.items())


def group_is_live(record):
    """Detect a matching leader or surviving members of its recorded Linux session."""
    if matches_process(record):
        return True
    if not record or not record.get("token"):
        return False
    pid = record["pid"]
    if process_identity(pid) is not None:
        # A different leader with the same PID cannot be part of the old session.
        return False
    for entry in Path("/proc").iterdir():
        if not entry.name.isdecimal():
            continue
        identity = process_identity(int(entry.name))
        if identity and (
            identity["pgid"], identity["session"], identity["boot_id"]
        ) == (record.get("pgid"), record.get("session"), record.get("boot_id")):
            return True
    return False


def signal_supervisor(record):
    """Request cancellation through a pidfd after validating the owned supervisor."""
    if not record or not record.get("token") or not hasattr(os, "pidfd_open"):
        return False
    pid = record["pid"]
    if pid != record.get("pgid") or pid != record.get("session"):
        return False
    try:
        pidfd = os.pidfd_open(pid)
    except OSError:
        return False
    try:
        if not matches_process(record):
            return False
        command = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
        if command[2:4] != [os.fsencode(Path(__file__).resolve()), b"--supervisor"]:
            return False
        if len(command) < 7 or command[6] != record["token"].encode("ascii"):
            return False
        signal.pidfd_send_signal(pidfd, signal.SIGUSR1)
        return True
    except (OSError, AttributeError):
        return False
    finally:
        os.close(pidfd)


@dataclass(frozen=True)
class ProcessResult:
    """Record an argv invocation's exit status and durable stdout/stderr."""

    returncode: int
    stdout: Path
    stderr: Path


def run_process(argv, cwd, directory, register, tick, deadline, *, stdin=None):
    """Launch argv with a recorded identity before its command may start."""
    if not hasattr(os, "pidfd_open") or not hasattr(signal, "pidfd_send_signal"):
        raise IsolationBlocked("Linux pidfd supervision is unavailable")
    directory.mkdir(parents=True, exist_ok=True)
    out, err = directory / "stdout.log", directory / "stderr.log"
    token = secrets.token_hex(16)
    start_reader, start_writer = os.pipe()
    result_reader, result_writer = os.pipe()
    process = None
    identity = None
    registered = False
    stopping = None
    try:
        with out.open("xb") as stdout, err.open("xb") as stderr:
            input_handle = stdin.open("rb") if stdin is not None else None
            try:
                process = subprocess.Popen(
                    (sys.executable, "-B", str(Path(__file__).resolve()), "--supervisor",
                     str(start_reader), str(result_writer), token, str(deadline), *argv),
                    cwd=cwd, stdin=input_handle or subprocess.DEVNULL, stdout=stdout, stderr=stderr,
                    pass_fds=(start_reader, result_writer), start_new_session=True,
                )
            finally:
                if input_handle is not None:
                    input_handle.close()
        os.close(start_reader)
        start_reader = None
        os.close(result_writer)
        result_writer = None
        identity = process_identity(process.pid)
        if identity is None or identity["pgid"] != process.pid or identity["session"] != process.pid:
            raise Interrupted("Could not establish child process identity")
        identity["token"] = token
        register(identity)
        registered = True
        tick()
        os.write(start_writer, b"1")
        os.close(start_writer)
        start_writer = None

        while process.poll() is None:
            try:
                tick()
            except (Cancelled, Interrupted, Blocked) as exc:
                stopping = exc
                # A concurrent exit may win this race; check the owned child again below.
                if signal_supervisor(identity):
                    break
                if process.poll() is None:
                    time.sleep(0.05)
                    if process.poll() is None and not signal_supervisor(identity):
                        raise Interrupted("Could not safely signal the active child") from exc
                break
            time.sleep(0.05)
        try:
            process.wait(timeout=4 if stopping else None)
        except subprocess.TimeoutExpired as exc:
            raise Interrupted("Owned child did not confirm cancellation") from exc
        if stopping is not None:
            raise stopping
        reported = os.read(result_reader, 32)
        if not reported:
            raise Interrupted("The subprocess supervisor exited without an execution result")
        if reported == b"deadline":
            raise Blocked("Job wall deadline expired")
        return ProcessResult(int(reported), out, err)
    finally:
        gated = start_writer is not None
        for fd in (start_reader, start_writer, result_reader, result_writer):
            if fd is not None:
                os.close(fd)
        if process is not None and process.poll() is None:
            if not gated:
                signal_supervisor(identity)
            try:
                process.wait(timeout=4)
            except subprocess.TimeoutExpired:
                pass
        if registered and process.poll() is not None and not group_is_live(identity):
            register(None)


def supervise(start_fd, result_fd, deadline, argv):
    """Run one command in an owned group and terminate its descendants on exit."""
    stopped = False

    def stop(_signum, _frame):
        """Observe a cancellation sent to this supervisor's pidfd."""
        nonlocal stopped
        stopped = True

    signal.signal(signal.SIGUSR1, stop)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    try:
        permitted = os.read(start_fd, 1) == b"1"
    finally:
        os.close(start_fd)
    if not permitted or stopped:
        return 1
    try:
        if time.time() >= deadline:
            os.write(result_fd, b"deadline")
            return 1
        # Reset inherited SIGTERM handling in the actual command. No shell reads argv.
        try:
            child = subprocess.Popen(argv, preexec_fn=restore_term)
        except OSError as exc:
            print(f"Could not launch command: {exc}", file=sys.stderr)
            os.write(result_fd, b"127")
            return 1
        while child.poll() is None and not stopped and time.time() < deadline:
            time.sleep(min(0.05, max(0, deadline - time.time())))
        if time.time() >= deadline:
            os.write(result_fd, b"deadline")
        elif stopped:
            os.killpg(os.getpgrp(), signal.SIGTERM)
            try:
                child.wait(timeout=min(1, max(0, deadline - time.time())))
            except subprocess.TimeoutExpired:
                pass
        else:
            os.write(result_fd, str(child.returncode).encode("ascii"))
    except BrokenPipeError:
        # The controlling process may have died after releasing the launch gate.
        pass
    finally:
        # Group leadership is still ours here. Killing the group also closes result_fd.
        os.killpg(os.getpgrp(), signal.SIGKILL)
    return 1


def restore_term():
    """Give the executed program normal SIGTERM behavior."""
    signal.signal(signal.SIGTERM, signal.SIG_DFL)


if __name__ == "__main__" and len(sys.argv) >= 7 and sys.argv[1] == "--supervisor":
    raise SystemExit(supervise(int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[5]), tuple(sys.argv[6:])))
