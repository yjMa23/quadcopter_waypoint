#!/usr/bin/env python3
"""Bounded, read-only static audit of a Micro XRCE-DDS Agent CMake graph."""

from __future__ import annotations

import os
from pathlib import Path
import re
import stat


OFFICIAL_URL = "https://github.com/eProsima/Micro-XRCE-DDS-Agent.git"
OFFICIAL_TAG = "v2.4.3"
OFFICIAL_COMMIT = "73622810d984349b80bbac0ef55fc0b694d62222"
MAX_FILES = 2048
MAX_FILE_BYTES = 1_000_000
MAX_TOTAL_BYTES = 8_000_000


def _commands(text: str) -> tuple[list[tuple[str, str]], bool]:
    """Return literal CMake command bodies and whether lexical structure is ambiguous."""
    commands: list[tuple[str, str]] = []
    index = 0
    ambiguous = False
    # CMake permits variable expansion in command positions, which prevents a
    # static audit from knowing what operation will run.
    if re.search(r"\$\{[^}\r\n]+\}\s*\(", text):
        ambiguous = True
    while index < len(text):
        if text[index] == "#":
            end = text.find("\n", index)
            index = len(text) if end < 0 else end + 1
            continue
        match = re.match(r"[A-Za-z_][A-Za-z0-9_]*", text[index:])
        if not match:
            if text[index] in "()\"":
                ambiguous = True
            index += 1
            continue
        name = match.group(0)
        cursor = index + len(name)
        while cursor < len(text) and text[cursor].isspace():
            cursor += 1
        if cursor >= len(text) or text[cursor] != "(":
            index = cursor
            continue
        start = cursor + 1
        cursor = start
        depth = 1
        quoted = False
        escaped = False
        while cursor < len(text) and depth:
            char = text[cursor]
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quoted = not quoted
            elif not quoted and char == "#":
                end = text.find("\n", cursor)
                cursor = len(text) if end < 0 else end
                continue
            elif not quoted and char == "(":
                depth += 1
            elif not quoted and char == ")":
                depth -= 1
            cursor += 1
        if depth or quoted:
            return commands, True
        commands.append((name.lower(), text[start:cursor - 1]))
        index = cursor
    return commands, ambiguous


def audit_cmake_text(text: str) -> list[str]:
    """Audit CMake source text and return deterministic fail-closed findings."""
    commands, ambiguous = _commands(text)
    findings: list[str] = []
    declarations: set[str] = set()
    uses: list[str] = []
    for name, body in commands:
        tokens = re.findall(r'"(?:\\.|[^"\\])*"|[^\s]+', body)
        plain = [token.strip('"') for token in tokens]
        lowered = [token.lower() for token in plain]
        if name == "file" and lowered and lowered[0] == "download":
            findings.append("DOWNLOAD: file(DOWNLOAD) is forbidden")
        elif name == "execute_process":
            findings.append("EXECUTE_PROCESS: command execution is forbidden")
        elif name == "fetchcontent_populate":
            findings.append("FETCHCONTENT_POPULATE: population is forbidden")
        elif name == "externalproject_add":
            findings.append("EXTERNALPROJECT: external projects are forbidden")
        elif name == "fetchcontent_declare":
            if not plain or not re.fullmatch(r"[A-Za-z0-9_.+-]+", plain[0]):
                findings.append("AMBIGUOUS: invalid FetchContent declaration name")
                continue
            declarations.add(plain[0].lower())
            if "url" in lowered:
                fetch_keywords = {
                    "url", "url_hash", "url_md5", "download_name", "download_no_extract",
                    "download_no_progress", "timeout", "http_username", "http_password",
                    "http_header", "tls_verify", "tls_cainfo", "netrc", "netrc_file",
                    "git_repository", "git_tag", "git_remote_name", "git_submodules",
                    "git_submodules_recurse", "git_shallow", "git_progress", "git_config",
                    "svn_repository", "svn_revision", "svn_username", "svn_password",
                    "svn_trust_cert", "hg_repository", "hg_tag", "cvs_repository",
                    "cvs_module", "cvs_tag", "source_dir", "binary_dir", "subbuild_dir",
                    "source_subdir", "exclude_from_all", "system", "override_find_package",
                    "find_package_args",
                }
                if lowered.count("url") != 1 or lowered.count("url_hash") != 1:
                    findings.append("AMBIGUOUS: URL dependency pin is not uniquely declared")
                try:
                    url_index = lowered.index("url") + 1
                    url = plain[url_index]
                except IndexError:
                    url = ""
                if not url or url.lower() in fetch_keywords:
                    findings.append("AMBIGUOUS: FetchContent URL has no literal value")
                elif "$" in url:
                    findings.append("DYNAMIC: FetchContent URL is not a static literal")
                try:
                    hash_index = lowered.index("url_hash") + 1
                    url_hash = plain[hash_index]
                except (ValueError, IndexError):
                    url_hash = ""
                if (not url_hash or url_hash.lower() in fetch_keywords or
                        not re.fullmatch(r"SHA256=[0-9a-fA-F]{64}", url_hash)):
                    findings.append("UNPINNED: URL dependency lacks an exact SHA256 digest")
                if any("$" in token for token in plain[1:]):
                    findings.append("DYNAMIC: URL dependency contains dynamic input")
            if "url_md5" in lowered:
                findings.append("UNPINNED: URL_MD5 is not an accepted immutable digest")
            if "git_repository" in lowered:
                try:
                    tag = plain[lowered.index("git_tag") + 1]
                except (ValueError, IndexError):
                    tag = ""
                if not re.fullmatch(r"[0-9a-fA-F]{40}", tag):
                    findings.append("UNPINNED: Git dependency lacks an immutable commit")
        elif name == "fetchcontent_makeavailable":
            if not plain:
                findings.append("AMBIGUOUS: MakeAvailable has no dependency")
            for dependency in plain:
                if not re.fullmatch(r"[A-Za-z0-9_.+-]+", dependency):
                    findings.append("DYNAMIC: MakeAvailable dependency is not literal")
                else:
                    uses.append(dependency.lower())
    for dependency in uses:
        if dependency not in declarations:
            findings.append(f"UNDECLARED: MakeAvailable dependency {dependency!r}")
    if ambiguous:
        findings.append("AMBIGUOUS: malformed or unsupported CMake syntax")
    return list(dict.fromkeys(findings))


def _report(status: str, findings: list[str]) -> dict:
    """Build a result containing permanent qualification and provenance fences."""
    return {
        "status": status,
        "qualification": "NOT_QUALIFIED",
        "final_method": "NOT_COMPLETE",
        "expected_source": {
            "url": OFFICIAL_URL,
            "tag": OFFICIAL_TAG,
            "commit": OFFICIAL_COMMIT,
            "identity_verified": False,
        },
        "findings": findings,
    }


def inspect_source(root: Path) -> dict:
    """Inspect a bounded local tree without executing it and return a static verdict."""
    root = Path(root)
    try:
        if root.is_symlink() or not root.is_dir():
            return _report("BLOCKED", ["SOURCE: missing, linked, or non-directory root"])
    except OSError as exc:
        return _report("BLOCKED", [f"SOURCE: root inspection failed: {type(exc).__name__}"])

    count = 0
    total = 0
    cmake_files: list[Path] = []
    try:
        for directory, dirnames, filenames in os.walk(root, followlinks=False):
            entries = [Path(directory) / name for name in dirnames + filenames]
            for path in entries:
                mode = path.lstat().st_mode
                if stat.S_ISLNK(mode) or not (stat.S_ISDIR(mode) or stat.S_ISREG(mode)):
                    return _report("BLOCKED", [f"GRAPH: unsafe entry {path.relative_to(root)}"])
            for filename in filenames:
                path = Path(directory) / filename
                size = path.stat().st_size
                count += 1
                total += size
                if count > MAX_FILES:
                    return _report("BLOCKED", ["LIMIT: file count exceeded"])
                if size > MAX_FILE_BYTES:
                    return _report("BLOCKED", [f"LIMIT: file too large: {path.relative_to(root)}"])
                if total > MAX_TOTAL_BYTES:
                    return _report("BLOCKED", ["LIMIT: aggregate bytes exceeded"])
                if filename == "CMakeLists.txt" or path.suffix.lower() == ".cmake":
                    cmake_files.append(path)
    except OSError as exc:
        return _report("BLOCKED", [f"GRAPH: traversal failed: {type(exc).__name__}"])

    findings: list[str] = []
    if not cmake_files:
        return _report("BLOCKED", ["SOURCE: no CMake source graph found"])
    for path in sorted(cmake_files, key=lambda item: str(item.relative_to(root))):
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            findings.append(f"GRAPH: unreadable CMake file {path.relative_to(root)}: {type(exc).__name__}")
            continue
        findings.extend(f"{path.relative_to(root)}: {item}" for item in audit_cmake_text(text))
    return _report("PASS" if not findings else "BLOCKED", findings)
