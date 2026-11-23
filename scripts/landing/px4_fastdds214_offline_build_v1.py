#!/usr/bin/env python3
"""Plan and execute an owner-only, offline Fast-DDS 2.14.5 build."""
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
import tempfile
import time
from typing import Callable, Mapping, Sequence

SOURCE_FETCH_PATH = Path(__file__).with_name("px4_fastdds214_source_fetch_v1.py")
SOURCE_FETCH_SPEC = importlib.util.spec_from_file_location(
    "px4_fastdds214_source_fetch_v1", SOURCE_FETCH_PATH)
if SOURCE_FETCH_SPEC is None or SOURCE_FETCH_SPEC.loader is None:
    raise ImportError(f"cannot load accepted source guard: {SOURCE_FETCH_PATH}")
source_fetch = importlib.util.module_from_spec(SOURCE_FETCH_SPEC)
SOURCE_FETCH_SPEC.loader.exec_module(source_fetch)

COMMIT = "ebcb5c05e9da9e262041e8616bbaff61ab40a296"
URL = "https://github.com/eProsima/Fast-DDS.git"
TAG = "v2.14.5"
FASTCDR_SHA256 = "8b5233f181add5da2dd18641abee4f061377d01e78ca05d93706e67c54e6576b"
FOONATHAN_SHA256 = "a9e5c28025f00c22a1295f128f5e31629f9d1587033c5707686cc13f43d491c5"
BASE = Path(".dual_ai_runtime/rl_campaign/native_builds/xrce_agent_v1")
MAX_OUTPUT = 262144
TOTAL_TIMEOUT = 1800.0
MAX_JOBS = 2
REPORT = "native_build_report.json"
REPORT_EXCERPT = 4096


class Blocked(RuntimeError):
    """Represent a fail-closed validation or build result."""


def build_plan(repo: Path) -> dict:
    """Return the pure, fixed source, dependency, command, and limit contract."""
    base = repo.absolute() / BASE
    source = base / "fastdds214_source/source"
    output = base / "fastdds214_native"
    build, install = output / "build", output / "install"
    prefix = ["bwrap", "--unshare-net", "--die-with-parent", "--ro-bind", "/", "/",
              "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
              "--bind", str(build), str(build), "--bind", str(install), str(install), "--"]
    configure = ["cmake", "-S", str(source), "-B", str(build),
                 "-DTHIRDPARTY=OFF", "-DTHIRDPARTY_UPDATE=OFF",
                 "-DTHIRDPARTY_Asio=OFF", "-DTHIRDPARTY_TinyXML2=OFF",
                 "-DEPROSIMA_BUILD=OFF", "-DBUILD_TESTING=OFF", "-DCOMPILE_TOOLS=OFF",
                 "-DCOMPILE_EXAMPLES=OFF", "-DBUILD_SHARED_LIBS=ON",
                 "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_FIND_USE_PACKAGE_REGISTRY=OFF",
                 "-DCMAKE_FIND_USE_SYSTEM_PACKAGE_REGISTRY=OFF",
                 "-DFETCHCONTENT_FULLY_DISCONNECTED=ON",
                 f"-DCMAKE_INSTALL_PREFIX={install}",
                 f"-Dfastcdr_DIR={base / 'fastcdr2/install/lib/cmake/fastcdr'}",
                 "-Dfoonathan_memory_DIR=/opt/ros/humble/lib/foonathan_memory/cmake"]
    return {"source": str(source), "output_root": str(output), "build": str(build),
            "install": str(install), "source_commit": COMMIT,
            "fastcdr_sha256": FASTCDR_SHA256, "foonathan_sha256": FOONATHAN_SHA256,
            "max_jobs": MAX_JOBS, "total_timeout_seconds": TOTAL_TIMEOUT,
            "max_output_bytes": MAX_OUTPUT, "qualification": "NOT_QUALIFIED",
            "final_method": "NOT_COMPLETE",
            "commands": [prefix + configure,
                         prefix + ["cmake", "--build", str(build), "--parallel", "2"],
                         prefix + ["cmake", "--install", str(build)]]}


def isolated_environment(source: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return an environment without Git, CMake, loader, package, or proxy injection."""
    exact = {"CPATH", "LIBRARY_PATH", "LD_LIBRARY_PATH", "PKG_CONFIG_PATH",
             "CPLUS_INCLUDE_PATH", "C_INCLUDE_PATH", "HTTP_PROXY", "HTTPS_PROXY",
             "ALL_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "all_proxy", "no_proxy"}
    env = {key: value for key, value in (source or os.environ).items()
           if key not in exact and not key.startswith(("GIT_", "CMAKE_"))}
    env.update({"GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": "/dev/null",
                "GIT_CONFIG_SYSTEM": "/dev/null", "GIT_TERMINAL_PROMPT": "0",
                "GIT_ASKPASS": "/bin/false", "GIT_CONFIG_COUNT": "0",
                "GIT_PROTOCOL_FROM_USER": "0", "GIT_OPTIONAL_LOCKS": "0",
                "GIT_NO_REPLACE_OBJECTS": "1",
                "CMAKE_BUILD_PARALLEL_LEVEL": "2"})
    return env


def _validate_chain(path: Path, allow_missing: bool = False) -> None:
    """Reject links, non-directory ancestors, and foreign-owned existing components."""
    path = path.absolute()
    current = Path(path.anchor)
    for part in path.parts[1:]:
        current /= part
        try:
            info = current.lstat()
        except FileNotFoundError:
            if allow_missing:
                continue
            raise Blocked(f"missing path: {current}") from None
        if stat.S_ISLNK(info.st_mode):
            raise Blocked(f"symlink rejected: {current}")
        if current != path and not stat.S_ISDIR(info.st_mode):
            raise Blocked(f"non-directory ancestor: {current}")


def _owned_directory(path: Path, *, required: bool = True, empty: bool = False) -> None:
    """Require a real owner-controlled directory and optionally require it empty."""
    try:
        info = path.lstat()
    except FileNotFoundError:
        if required:
            raise Blocked(f"missing directory: {path}") from None
        return
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid():
        raise Blocked(f"unsafe or foreign directory: {path}")
    if empty and any(path.iterdir()):
        raise Blocked(f"directory is not empty: {path}")


def _git(source: Path, args: Sequence[str], runner: Callable) -> str:
    """Run one read-only Git query with configuration and protocol isolation."""
    argv = ["git", "--no-optional-locks", "-c", "core.hooksPath=/dev/null", "-c",
            "credential.helper=", "-c", "protocol.allow=never", *args]
    code, raw = runner(argv, source, 30.0, isolated_environment())
    if code:
        raise Blocked(f"Git query failed ({code})")
    try:
        return raw.decode("utf-8", "strict").strip()
    except UnicodeDecodeError as exc:
        raise Blocked("invalid Git output") from exc


def validate_source(source: Path, runner: Callable) -> dict:
    """Validate a regular, clean, detached checkout at the exact official identity."""
    _validate_chain(source)
    _owned_directory(source)
    try:
        # Reuse the acquired-source audit so packed refs and local config have
        # exactly the same fail-closed policy before identity queries run.
        source_fetch._validate_git_admin(source)
        source_fetch._validate_source_tree(source)
        original_environment = source_fetch.git_environment

        def no_replacements(input_env: dict) -> dict:
            """Return the accepted Git environment with replacements disabled."""
            environment = original_environment(input_env)
            environment["GIT_NO_REPLACE_OBJECTS"] = "1"
            return environment

        source_fetch.git_environment = no_replacements
        try:
            source_fetch._validate_local_config(source)
        finally:
            source_fetch.git_environment = original_environment
    except source_fetch.Blocked as exc:
        raise Blocked(str(exc)) from exc
    remote = _git(source, ["remote", "get-url", "origin"], runner)
    head = _git(source, ["rev-parse", "--verify", "HEAD"], runner)
    tag = _git(source, ["rev-parse", "--verify", f"refs/tags/{TAG}^{{commit}}"], runner)
    branch = _git(source, ["rev-parse", "--abbrev-ref", "HEAD"], runner)
    clean = _git(source, ["status", "--porcelain=v1", "--untracked-files=all"], runner)
    if remote != URL or head != COMMIT or tag != COMMIT or branch != "HEAD" or clean:
        raise Blocked("source URL, tag, detached HEAD, or clean-tree identity mismatch")
    return {"url": remote, "tag": TAG, "head": head, "clean": True, "detached": True}


def _sha256(path: Path) -> str:
    """Hash one no-follow, owner-independent regular dependency file."""
    fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise Blocked(f"dependency is not regular: {path}")
        digest = hashlib.sha256()
        while chunk := os.read(fd, 1024 * 1024):
            digest.update(chunk)
        return digest.hexdigest()
    finally:
        os.close(fd)


def _one_regular(candidates: Sequence[Path], label: str) -> Path:
    """Select exactly one existing regular, non-link dependency candidate."""
    found = [path for path in candidates if path.exists()]
    if len(found) != 1 or found[0].is_symlink() or not found[0].is_file():
        raise Blocked(f"missing or ambiguous {label}")
    return found[0]


def tinyxml2_version_matches(text: str) -> bool:
    """Return whether text has one exact active TinyXML2 9.0.0 macro triplet.

    The input is header text. Missing, duplicate, malformed, commented-out, or
    non-numeric authoritative definitions are rejected.
    """
    expected = {"MAJOR": "9", "MINOR": "0", "PATCH": "0"}
    definitions = {key: [] for key in expected}
    uncommented = []
    in_block_comment = False
    for line in text.splitlines():
        output = []
        index = 0
        while index < len(line):
            if in_block_comment:
                end = line.find("*/", index)
                if end < 0:
                    index = len(line)
                    continue
                in_block_comment = False
                index = end + 2
            elif line.startswith("/*", index):
                in_block_comment = True
                index += 2
            elif line.startswith("//", index):
                break
            else:
                output.append(line[index])
                index += 1
        uncommented.append("".join(output))
    pattern = re.compile(
        r"^[\t ]*#[\t ]*define[\t ]+TINYXML2_(MAJOR|MINOR|PATCH)_VERSION"
        r"(?=[^A-Za-z0-9_]|$)(.*)$"
    )
    for line in uncommented:
        match = pattern.fullmatch(line)
        if match:
            definitions[match.group(1)].append(match.group(2).strip())
    return all(definitions[key] == [value] for key, value in expected.items())


def validate_dependencies(base: Path) -> dict:
    """Verify pinned archives and required system dependency versions without commands."""
    fastcdr_candidates = [path for directory in (base / "fastcdr2/install/lib",
                                                   base / "fastcdr2/install/lib64")
                          for path in directory.glob("libfastcdr.so.2.*")
                          if path.is_file() and not path.is_symlink()]
    fastcdr = _one_regular(fastcdr_candidates, "Fast-CDR2")
    foonathan = _one_regular([Path("/opt/ros/humble/lib/libfoonathan_memory-0.7.1.a"),
                              Path("/opt/ros/humble/lib/x86_64-linux-gnu/libfoonathan_memory-0.7.1.a")],
                             "foonathan 0.7.1")
    if _sha256(fastcdr) != FASTCDR_SHA256 or _sha256(foonathan) != FOONATHAN_SHA256:
        raise Blocked("dependency hash mismatch")
    asio = Path("/usr/include/asio/version.hpp")
    tiny = Path("/usr/include/tinyxml2.h")
    try:
        asio_text = asio.read_text(encoding="ascii")
        tiny_text = tiny.read_text(encoding="ascii")
    except (OSError, UnicodeError) as exc:
        raise Blocked("missing system dependency headers") from exc
    if "#define ASIO_VERSION 101801" not in asio_text:
        raise Blocked("system Asio is not 1.18.1")
    if not tinyxml2_version_matches(tiny_text):
        raise Blocked("system TinyXML2 is not 9.0.0")
    openssl = list(Path("/usr/lib").glob("**/libssl.so"))
    sqlite = list(Path("/usr/lib").glob("**/libsqlite3.so"))
    if not Path("/usr/include/openssl/ssl.h").is_file() or not openssl:
        raise Blocked("OpenSSL development files unavailable")
    if not Path("/usr/include/sqlite3.h").is_file() or not sqlite:
        raise Blocked("sqlite3 development files unavailable")
    return {"fastcdr": str(fastcdr), "fastcdr_sha256": FASTCDR_SHA256,
            "foonathan": str(foonathan), "foonathan_sha256": FOONATHAN_SHA256,
            "asio": "1.18.1", "tinyxml2": "9.0.0", "openssl": str(openssl[0]),
            "sqlite3": str(sqlite[0])}


def _kill_group(process: subprocess.Popen) -> None:
    """Terminate and reap the entire isolated child process group."""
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
                env: Mapping[str, str], max_output: int = MAX_OUTPUT,
                popen: Callable = subprocess.Popen) -> tuple[int, bytes]:
    """Run a process group with strict wall-clock and combined-output bounds."""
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
            for key, _ in selector.select(min(remaining, 0.1)):
                chunk = os.read(key.fd, min(65536, max_output + 1 - len(output)))
                if chunk:
                    output.extend(chunk)
                    if len(output) > max_output:
                        raise Blocked("stage output limit exceeded")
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


def validate_elf(install: Path, reader: Callable) -> dict:
    """Verify the installed shared object and its exact Fast-CDR major dependency."""
    libraries = [path for pattern in ("lib/libfastrtps.so*", "lib64/libfastrtps.so*")
                 for path in install.glob(pattern)
                 if path.is_file() and not path.is_symlink()]
    if not libraries:
        raise Blocked("installed libfastrtps shared object missing")
    library = sorted(libraries, key=lambda item: len(item.name))[-1]
    code, raw = reader(["readelf", "-d", str(library)], install, 30.0, isolated_environment())
    text = raw.decode("utf-8", "strict")
    if code or "libfastcdr.so.2" not in text or "libfastcdr.so.1" in text:
        raise Blocked("bad ELF Fast-CDR dependency identity")
    return {"path": str(library), "sha256": _sha256(library),
            "needed_fastcdr": "libfastcdr.so.2"}


def _cache_evidence(build: Path, base: Path | None = None) -> dict:
    """Validate and record CMake's resolutions of every audited dependency."""
    cache = build / "CMakeCache.txt"
    if cache.is_symlink() or not cache.is_file() or cache.stat().st_size > 4 * 1024 * 1024:
        raise Blocked("missing or unsafe CMake cache")
    entries = {}
    for line in cache.read_text(encoding="utf-8", errors="strict").splitlines():
        if line.startswith(("#", "//")) or "=" not in line or ":" not in line.split("=", 1)[0]:
            continue
        key = line.split(":", 1)[0]
        entries[key] = line.split("=", 1)[1]

    # CMake module key spelling varies, so validate semantic groups while requiring
    # each selected value to remain in the already-audited native/system prefixes.
    base = base or build.parent.parent
    exact = {
        "fastcdr": ("fastcdr_dir", str(base / "fastcdr2/install/lib/cmake/fastcdr")),
        "foonathan": ("foonathan_memory_dir", "/opt/ros/humble/lib/foonathan_memory/cmake"),
    }
    evidence = {}
    lowered = {key.lower(): (key, value) for key, value in entries.items()}
    for label, (key, expected) in exact.items():
        actual = lowered.get(key)
        if actual is None or Path(actual[1]) != Path(expected):
            raise Blocked(f"CMake cache {label} resolution mismatch")
        evidence[actual[0]] = actual[1]

    groups = {
        "asio": ("asio",),
        "tinyxml2": ("tinyxml2",),
        "openssl": ("openssl",),
        "sqlite3": ("sqlite3", "sqlite_"),
    }
    for label, needles in groups.items():
        matches = {key: value for key, value in entries.items()
                   if any(needle in key.lower() for needle in needles) and
                   value and "NOTFOUND" not in value}
        paths = [item for value in matches.values() for item in value.split(";")
                 if item.startswith("/")]
        if not matches or not paths or any(not item.startswith("/usr/") for item in paths):
            raise Blocked(f"CMake cache {label} resolution missing or unsafe")
        evidence.update(matches)
    return evidence


def preflight(repo: Path, *, runner: Callable = run_bounded,
              which: Callable = shutil.which) -> dict:
    """Perform all source and dependency checks without changing the filesystem."""
    plan = build_plan(repo)
    report = plan | {"mode": "preflight", "status": "BLOCKED", "reason": "unknown"}
    try:
        repo = repo.absolute()
        _validate_chain(repo)
        _owned_directory(repo)
        missing = [tool for tool in ("git", "cmake", "bwrap", "readelf") if not which(tool)]
        if missing:
            raise Blocked("missing tools: " + ", ".join(missing))
        source = Path(plan["source"])
        report["source_identity"] = validate_source(source, runner)
        report["dependencies"] = validate_dependencies(repo / BASE)
        output = Path(plan["output_root"])
        _validate_chain(output, allow_missing=True)
        if output.exists():
            _owned_directory(output, empty=True)
        report.update(status="READY", reason="read-only checks passed; owner execution not run")
    except (Blocked, OSError, UnicodeError) as exc:
        report["reason"] = str(exc)
    return report


def _write_report(root: Path, report: Mapping) -> None:
    """Atomically write a bounded report through an owner dirfd without following links."""
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
    temporary = f".report-{os.getpid()}-{time.monotonic_ns()}"
    try:
        if os.fstat(fd).st_uid != os.geteuid():
            raise Blocked("foreign report directory")
        try:
            existing = os.stat(REPORT, dir_fd=fd, follow_symlinks=False)
            if not stat.S_ISREG(existing.st_mode) or existing.st_uid != os.geteuid():
                raise Blocked("unsafe report destination")
        except FileNotFoundError:
            pass
        raw = (json.dumps(dict(report), sort_keys=True, indent=2) + "\n").encode()
        if len(raw) > MAX_OUTPUT:
            raise Blocked("report size limit exceeded")
        out = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                      0o600, dir_fd=fd)
        try:
            os.write(out, raw)
            os.fsync(out)
        finally:
            os.close(out)
        os.replace(temporary, REPORT, src_dir_fd=fd, dst_dir_fd=fd)
    finally:
        try:
            os.unlink(temporary, dir_fd=fd)
        except FileNotFoundError:
            pass
        os.close(fd)


def execute(repo: Path, *, runner: Callable = run_bounded,
            clock: Callable = time.monotonic, which: Callable = shutil.which) -> dict:
    """Run the three isolated stages once in a fresh owner-only output root."""
    report = preflight(repo, runner=runner, which=which) | {"mode": "execute", "stages": []}
    root = Path(report["output_root"])
    if report["status"] != "READY":
        return report
    try:
        if root.exists():
            _owned_directory(root, empty=True)
        else:
            root.mkdir(mode=0o700)
        build, install = Path(report["build"]), Path(report["install"])
        build.mkdir(mode=0o700)
        install.mkdir(mode=0o700)
        # Probe exactly the same network namespace mechanism before native work.
        separator = report["commands"][0].index("--")
        prefix = report["commands"][0][:separator + 1]
        code, _ = runner(prefix + ["/usr/bin/true"], root, 30.0, isolated_environment())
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
                                     "output_excerpt": raw[:REPORT_EXCERPT].decode(
                                         "utf-8", "replace"),
                                     "output_truncated": len(raw) > REPORT_EXCERPT})
            if code:
                raise Blocked(f"{name} failed ({code})")
        report["elf"] = validate_elf(install, runner)
        report["cmake_cache"] = _cache_evidence(build, repo.absolute() / BASE)
        report.update(status="PASS", reason="offline native install verified; runtime remains unqualified")
    except (Blocked, OSError, UnicodeError) as exc:
        report.update(status="BLOCKED", reason=str(exc))
    if root.is_dir() and not root.is_symlink():
        _write_report(root, report)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    """Print read-only preflight by default and execute only with explicit consent."""
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--preflight", action="store_true", help="read-only validation (default)")
    modes.add_argument("--execute", action="store_true", help="owner-only isolated native build")
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    args = parser.parse_args(argv)
    result = execute(args.repo) if args.execute else preflight(args.repo)
    print(json.dumps(result, sort_keys=True, indent=2))
    return 0 if result["status"] in {"READY", "PASS"} else 2


if __name__ == "__main__":
    raise SystemExit(main())
