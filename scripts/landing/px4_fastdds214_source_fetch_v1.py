#!/usr/bin/env python3
"""Safely stage and verify the pinned Fast-DDS source for an owner."""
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

URL = "https://github.com/eProsima/Fast-DDS.git"
TAG = "v2.14.5"
COMMIT = "ebcb5c05e9da9e262041e8616bbaff61ab40a296"
RELATIVE_ROOT = Path(".dual_ai_runtime/rl_campaign/native_builds/xrce_agent_v1/fastdds214_source")
MAX_OUTPUT = 256 * 1024
FETCH_TIMEOUT = 300.0
MIN_FREE = 5 * 1024**3
MAX_PACKED_REFS_BYTES = 256 * 1024
MAX_PACKED_REFS_LINES = 4096


def pinned_source_plan() -> dict:
    """Return the immutable expected source identity and qualification state."""
    return {"url": URL, "tag": TAG, "commit": COMMIT,
            "qualification": "NOT_QUALIFIED", "final_method": "NOT_COMPLETE"}


def git_environment(input_env: dict) -> dict:
    """Copy an environment and disable system/global Git config and prompting."""
    # Git accepts configuration injection through several numbered and legacy
    # environment variables, so retaining arbitrary GIT_* values is unsafe.
    result = {key: value for key, value in input_env.items()
              if not key.startswith("GIT_")}
    result.update({"GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": "/dev/null",
                   "GIT_CONFIG_SYSTEM": "/dev/null", "GIT_TERMINAL_PROMPT": "0",
                   "GIT_OPTIONAL_LOCKS": "0", "GIT_CONFIG_COUNT": "0"})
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


def _open_owned_directory(path: Path, create: bool = False) -> int:
    """Open an absolute directory through no-follow dirfds and require current ownership."""
    if not path.is_absolute():
        raise Blocked("path is not absolute")
    fd = os.open(path.anchor, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    try:
        for part in path.parts[1:]:
            try:
                child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW |
                                os.O_CLOEXEC, dir_fd=fd)
            except FileNotFoundError:
                if not create:
                    raise Blocked(f"missing path component: {part}") from None
                os.mkdir(part, mode=0o700, dir_fd=fd)
                child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW |
                                os.O_CLOEXEC, dir_fd=fd)
            os.close(fd)
            fd = child
        if os.fstat(fd).st_uid != os.geteuid():
            raise Blocked("execution root is not owned by the current owner")
        return fd
    except (OSError, Blocked) as exc:
        os.close(fd)
        if isinstance(exc, Blocked):
            raise
        raise Blocked(f"unsafe directory path: {exc}") from exc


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
        if process.stdout is not None:
            process.stdout.close()


def _git(source: Path, args: Sequence[str], timeout: float = 30.0) -> str:
    """Run Git with argv-level hook isolation and return strict UTF-8 output."""
    code, raw = run_bounded(["git", "-c", "core.hooksPath=/dev/null", *args],
                            source, timeout=timeout)
    if code:
        raise Blocked(f"git failed ({code})")
    try:
        return raw.decode("utf-8", "strict").strip()
    except UnicodeDecodeError as exc:
        raise Blocked("malformed Git output") from exc


def _validate_git_admin(source: Path) -> None:
    """Accept only bounded native Git metadata and reject injection mechanisms."""
    git_dir = source / ".git"
    try:
        if not stat.S_ISDIR(git_dir.lstat().st_mode):
            raise Blocked("Git admin path is not a real directory")
    except FileNotFoundError:
        raise Blocked("missing Git admin directory") from None

    allowed_top = {"FETCH_HEAD", "HEAD", "ORIG_HEAD", "branches", "config", "description", "hooks",
                   "index", "info", "logs", "objects", "packed-refs", "refs", "shallow"}
    top_directories = {"branches", "hooks", "info", "logs", "objects", "refs"}
    for entry in git_dir.iterdir():
        if entry.name not in allowed_top:
            raise Blocked(f"unexpected Git admin artifact: {entry.name}")
    for entry in git_dir.rglob("*"):
        mode = entry.lstat().st_mode
        if (stat.S_ISLNK(mode) or not (stat.S_ISDIR(mode) or stat.S_ISREG(mode)) or
                (stat.S_ISREG(mode) and entry.lstat().st_nlink != 1)):
            raise Blocked(f"unsafe Git admin entry: {entry.relative_to(git_dir)}")

        relative = entry.relative_to(git_dir)
        parts = relative.parts
        if len(parts) == 1:
            expected_directory = entry.name in top_directories
            if expected_directory != stat.S_ISDIR(mode):
                raise Blocked(f"unexpected Git admin type: {relative}")
            continue
        if parts[:2] == ("objects", "info") and len(parts) == 3 and \
                parts[2] in {"alternates", "http-alternates"}:
            raise Blocked(f"external object store rejected: {parts[2]}")
        accepted = False
        if parts[0] == "hooks":
            accepted = (len(parts) == 2 and stat.S_ISREG(mode) and
                        parts[1].endswith(".sample") and not mode & 0o111)
        elif parts[0] == "info":
            accepted = len(parts) == 2 and parts[1] == "exclude"
        elif parts[0] == "refs":
            # Replacement refs alter object identity and are never a native fetch result.
            accepted = (len(parts) >= 2 and parts[1] in {"heads", "tags", "remotes"} and
                        all(part not in {"", ".", ".."} for part in parts[2:]))
        elif parts[0] == "logs":
            accepted = (parts == ("logs", "HEAD") or
                        (len(parts) >= 3 and parts[1] == "refs" and
                         parts[2] in {"heads", "remotes"}))
        elif parts[0] == "objects":
            if len(parts) == 2:
                accepted = parts[1] in {"info", "pack"} or _is_hex(parts[1], 2)
            elif parts[1] == "pack" and len(parts) == 3:
                name = parts[2]
                accepted = (name.startswith("pack-") and
                            name.rsplit(".", 1)[-1] in {"pack", "idx", "rev"} and
                            _is_hex(name[5:].split(".", 1)[0], 40))
            elif parts[1] == "info" and len(parts) == 3:
                accepted = parts[2] in {"packs", "commit-graph"}
            elif _is_hex(parts[1], 2) and len(parts) == 3:
                accepted = _is_hex(parts[2], 38)
            else:
                accepted = False
        if not accepted:
            raise Blocked(f"unexpected Git admin artifact: {relative}")
    _validate_packed_refs(git_dir / "packed-refs")


def _validate_packed_refs(path: Path) -> None:
    """Validate a bounded regular packed-refs file and its permitted ref namespaces."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
    except FileNotFoundError:
        return
    except OSError as exc:
        raise Blocked(f"unsafe packed-refs file: {exc}") from exc
    try:
        metadata = os.fstat(fd)
        if (not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1 or
                metadata.st_size > MAX_PACKED_REFS_BYTES):
            raise Blocked("unsafe or oversized packed-refs file")
        raw = os.read(fd, MAX_PACKED_REFS_BYTES + 1)
        if len(raw) > MAX_PACKED_REFS_BYTES or os.read(fd, 1):
            raise Blocked("oversized packed-refs file")
    finally:
        os.close(fd)
    try:
        contents = raw.decode("ascii", "strict")
    except UnicodeDecodeError as exc:
        raise Blocked("malformed packed-refs encoding") from exc
    if "\r" in contents or "\0" in contents:
        raise Blocked("malformed packed-refs line encoding")
    lines = contents.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    if len(lines) > MAX_PACKED_REFS_LINES:
        raise Blocked("too many packed-refs lines")

    seen = set()
    previous_ref = None
    header_seen = False
    header_features = set()
    for number, line in enumerate(lines):
        if line.startswith("#"):
            if (number != 0 or header_seen or
                    not line.startswith("# pack-refs with: ")):
                raise Blocked("malformed packed-refs header")
            features = line.removeprefix("# pack-refs with: ").split()
            if (not features or len(features) != len(set(features)) or
                    any(feature not in {"peeled", "fully-peeled", "sorted"}
                        for feature in features)):
                raise Blocked("malformed packed-refs header")
            header_features = set(features)
            header_seen = True
            previous_ref = None
            continue
        if line.startswith("^"):
            if (previous_ref != f"refs/tags/{TAG}" or
                    not header_features.intersection({"peeled", "fully-peeled"}) or
                    not _is_hex(line[1:], 40)):
                raise Blocked("malformed packed-refs peeled line")
            previous_ref = None
            continue
        object_id, separator, ref_name = line.partition(" ")
        if not separator or " " in ref_name or not _is_hex(object_id, 40):
            raise Blocked("malformed packed-refs entry")
        if ref_name.startswith("refs/replace/"):
            raise Blocked("packed replacement ref rejected")
        parts = ref_name.split("/")
        allowed_tag = ref_name == f"refs/tags/{TAG}"
        allowed_branch = (len(parts) >= 3 and parts[:2] == ["refs", "heads"])
        allowed_remote = (len(parts) >= 4 and parts[:2] == ["refs", "remotes"])
        if (not (allowed_tag or allowed_branch or allowed_remote) or
                not _valid_ref_name(ref_name) or ref_name in seen):
            raise Blocked(f"unexpected packed ref: {ref_name}")
        seen.add(ref_name)
        previous_ref = ref_name


def _is_hex(value: str, length: int) -> bool:
    """Return whether value is an exact-length lowercase hexadecimal component."""
    return len(value) == length and all(character in "0123456789abcdef" for character in value)


def _valid_ref_name(value: str) -> bool:
    """Return whether a fully qualified ref obeys the relevant Git name restrictions."""
    forbidden = set(" ~^:?*[\\")
    parts = value.split("/")
    return (value.startswith("refs/") and ".." not in value and "@{" not in value and
            not value.endswith(".") and all(
                part not in {"", ".", ".."} and not part.startswith(".") and
                not part.endswith(".lock") and
                all(ord(character) >= 32 and ord(character) != 127 and
                    character not in forbidden for character in part)
                for part in parts))


def _validate_source_tree(source: Path) -> None:
    """Reject nested Git admins, links, special files, and hardlinks after checkout."""
    for entry in source.rglob("*"):
        relative = entry.relative_to(source)
        # The root administration tree is validated separately before this walk.
        if relative.parts[0] == ".git":
            continue
        if ".git" in relative.parts:
            raise Blocked(f"nested .git rejected: {relative}")
        mode = entry.lstat().st_mode
        if (stat.S_ISLNK(mode) or not (stat.S_ISDIR(mode) or stat.S_ISREG(mode)) or
                (stat.S_ISREG(mode) and entry.lstat().st_nlink != 1)):
            raise Blocked(f"unsafe checked-out entry: {relative}")


def _validate_local_config(source: Path) -> None:
    """Require exact inert repository values and the fixed origin configuration."""
    output = _git(source, ["config", "--local", "--null", "--list"])
    allowed = {"core.repositoryformatversion": {"0"}, "core.filemode": {"true", "false"},
               "core.bare": {"false"}, "core.logallrefupdates": {"true"},
               "remote.origin.url": {URL},
               "remote.origin.fetch": {"+refs/heads/*:refs/remotes/origin/*"}}
    for record in filter(None, output.split("\0")):
        key, separator, value = record.partition("\n")
        key = key.lower()
        if not separator or key not in allowed or value not in allowed[key]:
            raise Blocked(f"unsafe local Git configuration: {key}")


def _validate_existing_root(root: Path) -> None:
    """Accept only empty roots or recognizable partial staging without symlinks."""
    if not str(root).startswith("/proc/self/fd/"):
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
        if not str(root).startswith("/proc/self/fd/"):
            _validate_chain(source)
        git_dir = source / ".git"
        if not source.is_dir() or git_dir.is_symlink() or not git_dir.is_dir():
            raise Blocked("partial source is not a Git staging directory")
        # This complete audit occurs before any Git command reads preserved state.
        _validate_git_admin(source)
        _validate_source_tree(source)


def _base_report(status: str, reason: str = "") -> dict:
    """Create provenance containing expected facts but no unverified observations."""
    return {"status": status, "reason": reason, "expected": pinned_source_plan(),
            "identity_verified": False, "qualification": "NOT_QUALIFIED",
            "final_method": "NOT_COMPLETE", "R2": "BLOCKED_DATA",
            "R8": "BLOCKED_REQUIREMENTS", "R3_agent_dds": "NOT_RUN",
            "frozen_model": "28.2g", "dimensions": "39D", "decision": "DecisionB",
            "u020_sha": "retained", "negative_results": "retained",
            "policy_inference": 0, "rl_episodes": 0, "physics_samples": 0, "training": 0}


def _write_report(root: Path, report: Mapping, root_fd: int | None = None) -> None:
    """Atomically write a regular provenance file after no-follow validation."""
    owned_fd = root_fd is None
    root_fd = _open_owned_directory(root) if root_fd is None else root_fd
    temporary = f".provenance-{os.getpid()}-{time.monotonic_ns()}"
    try:
        try:
            existing = os.stat("provenance.json", dir_fd=root_fd, follow_symlinks=False)
            if not stat.S_ISREG(existing.st_mode):
                raise Blocked("unsafe report target")
        except FileNotFoundError:
            pass
        fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                     0o600, dir_fd=root_fd)
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(dict(report), stream, sort_keys=True, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, "provenance.json", src_dir_fd=root_fd, dst_dir_fd=root_fd)
    finally:
        try:
            os.unlink(temporary, dir_fd=root_fd)
        except FileNotFoundError:
            pass
        if owned_fd:
            os.close(root_fd)


def execute(repo: Path) -> dict:
    """Acquire exactly one pinned tag, verify its peeled identity, and check it out detached."""
    root = dedicated_root(repo)
    root_fd = _open_owned_directory(root, create=True)
    source_fd = None
    try:
        _validate_existing_root(Path(f"/proc/self/fd/{root_fd}"))
        if shutil.disk_usage(root_fd).free < MIN_FREE:
            raise Blocked("less than 5 GiB free")
        try:
            os.mkdir("source", mode=0o700, dir_fd=root_fd)
        except FileExistsError:
            pass
        source_fd = os.open("source", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                            dir_fd=root_fd)
        if os.fstat(source_fd).st_uid != os.geteuid():
            raise Blocked("source is not owner-owned")
        source = Path(f"/proc/self/fd/{source_fd}")
        if not (source / ".git").exists():
            if any(source.iterdir()):
                raise Blocked("foreign source content")
            _git(source, ["init", "--template="])
            _validate_git_admin(source)
            _git(source, ["remote", "add", "origin", URL])
        else:
            # Preserved repositories are audited before Git can read their objects/config.
            _validate_git_admin(source)
        _validate_local_config(source)
        if _git(source, ["remote", "get-url", "origin"]) != URL:
            raise Blocked("wrong remote")
        # The only network-capable command is a single, explicitly pinned tag fetch.
        _git(source, ["-c", "protocol.allow=never", "-c", "protocol.https.allow=always",
                      "fetch", "--no-tags", "--depth=1", URL,
                      f"refs/tags/{TAG}:refs/tags/{TAG}"], timeout=FETCH_TIMEOUT)
        peeled = _git(source, ["rev-parse", "--verify", f"refs/tags/{TAG}^{{commit}}"])
        if peeled != COMMIT:
            raise Blocked("peeled commit mismatch")
        _git(source, ["checkout", "--detach", COMMIT])
        head = _git(source, ["rev-parse", "--verify", "HEAD"])
        if head != COMMIT:
            raise Blocked("checked-out HEAD mismatch")
        _validate_git_admin(source)
        _validate_source_tree(source)
        report = _base_report("BLOCKED", "source identity verified; qualification remains blocked")
        report.update({"identity_verified": True, "observed_commit": head,
                       "observed_url": URL, "observed_tag": TAG})
        _write_report(root, report, root_fd)
        return report
    except Blocked as exc:
        report = _base_report("BLOCKED", str(exc))
        _write_report(root, report, root_fd)
        return report
    finally:
        if source_fd is not None:
            os.close(source_fd)
        os.close(root_fd)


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
