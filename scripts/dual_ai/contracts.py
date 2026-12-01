"""Validate and freeze submitter-owned job inputs."""

from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import sys
import tempfile

from .state import read_json, write_json


def identifier(value):
    """Validate a request or job identifier before using it as a filename."""
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", value):
        raise ValueError("Invalid request or job identifier")
    return value


def digest(value):
    """Hash a JSON value using a stable canonical encoding."""
    encoded = json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("ascii")).hexdigest()


@dataclass(frozen=True)
class Contract:
    """Hold normalized repository authority and job-wide verification limits."""

    objective: str
    repository: Path
    base_sha: str
    allowed_paths: tuple
    checks: tuple
    verification_inputs: tuple
    max_attempts: int
    max_model_calls: int
    timeout_seconds: int

    @classmethod
    def from_dict(cls, value):
        """Reject ambiguous or unbounded inputs and normalize the accepted contract."""
        if not isinstance(value, dict):
            raise ValueError("Contract must be a JSON object")
        required = {
            "objective", "repository", "base_sha", "allowed_paths", "checks", "verification_inputs"
        }
        defaults = {"max_attempts": 2, "max_model_calls": 5, "timeout_seconds": 900}
        if not required <= value.keys() or value.keys() - required - defaults.keys():
            raise ValueError("Contract has missing or unknown fields")
        objective, repository, base = (value[key] for key in ("objective", "repository", "base_sha"))
        if not isinstance(objective, str) or not objective.strip():
            raise ValueError("Objective must be nonempty text")
        if not isinstance(repository, str) or "\0" in repository or not Path(repository).is_absolute():
            raise ValueError("Repository must be an absolute local path")
        if not isinstance(base, str) or not re.fullmatch(r"(?:[a-fA-F0-9]{40}|[a-fA-F0-9]{64})", base):
            raise ValueError("Base must be a full commit SHA")

        allowed = value["allowed_paths"]
        if not isinstance(allowed, list) or not allowed:
            raise ValueError("Allowed paths must be a nonempty list")
        for path in allowed:
            if not isinstance(path, str) or "\0" in path or "\\" in path or path.startswith("/"):
                raise ValueError("Allowed paths must be portable repository-relative paths")
            parts = path.removesuffix("/").split("/")
            if any(part.lower() in {"", ".", "..", ".git"} for part in parts):
                raise ValueError(f"Invalid allowed path {path!r}")

        checks = value["checks"]
        if not isinstance(checks, list) or not checks:
            raise ValueError("Checks must be a nonempty list of argv arrays")
        for argv in checks:
            if (
                not isinstance(argv, list) or not argv or not argv[0]
                or any(not isinstance(arg, str) or "\0" in arg for arg in argv)
            ):
                raise ValueError("Each check must be a nonempty array of argv strings")

        inputs = value["verification_inputs"]
        if not isinstance(inputs, list) or not inputs:
            raise ValueError("Verification inputs must explicitly list each trusted driver and fixture")
        for entry in inputs:
            if not isinstance(entry, str) or not entry or "\0" in entry or "\\" in entry:
                raise ValueError("Verification input paths must be nonempty file paths")
            path = Path(entry)
            if entry != str(path) or not path.name or any(
                part.lower() in {".", "..", ".git"} for part in path.parts
            ):
                raise ValueError(f"Invalid verification input path {entry!r}")
        if len(set(inputs)) != len(inputs):
            raise ValueError("Verification input paths must be unique")

        limits = {key: value.get(key, default) for key, default in defaults.items()}
        if any(type(limit) is not int or limit <= 0 for limit in limits.values()):
            raise ValueError("Budget limits must be positive integers")
        return cls(objective, Path(repository).resolve(), base.lower(), tuple(allowed),
                   tuple(tuple(argv) for argv in checks), tuple(inputs), **limits)

    def to_dict(self):
        """Serialize immutable fields as a normalized JSON contract."""
        value = asdict(self)
        value["repository"] = str(self.repository)
        value["allowed_paths"] = list(self.allowed_paths)
        value["checks"] = [list(argv) for argv in self.checks]
        value["verification_inputs"] = list(self.verification_inputs)
        return value

    def allows(self, path):
        """Check exact files and explicitly slash-terminated directory prefixes."""
        return any(
            path.startswith(allowed) if allowed.endswith("/") else path == allowed
            for allowed in self.allowed_paths
        )


def verifier_source(contract, name, git):
    """Read a trusted input from the frozen base or an explicit external file."""
    path = Path(name)
    repository = contract.repository
    if not path.is_absolute():
        relative = path
    elif path.is_relative_to(repository):
        relative = path.relative_to(repository)
    else:
        resolved = path.resolve(strict=True)
        relative = resolved.relative_to(repository) if resolved.is_relative_to(repository) else None
    if relative is not None:
        path_name = relative.as_posix()
        if contract.allows(path_name) or any(
            allowed.rstrip("/").startswith(path_name + "/")
            or path_name.startswith(allowed.rstrip("/") + "/")
            for allowed in contract.allowed_paths
        ):
            raise ValueError(f"Verification input {name!r} overlaps the worker change allowlist")
        entry = git(repository, "--literal-pathspecs", "ls-tree", "-z", contract.base_sha,
                    "--", path_name, binary=True)
        if not entry or not entry.endswith(os.fsencode("\t" + path_name) + b"\0"):
            raise ValueError(f"Verification input {name!r} is absent from the frozen base")
        mode, kind, obj = entry.split(b"\t", 1)[0].split()
        if kind != b"blob" or mode not in {b"100644", b"100755"}:
            raise ValueError(f"Verification input {name!r} is not a regular base file")
        payload = git(repository, "cat-file", "blob", obj.decode("ascii"), binary=True)
        return Path("repository") / relative, payload, mode == b"100755"
    if not resolved.is_file():
        raise ValueError(f"External verification input {name!r} is not a regular file")
    with resolved.open("rb") as handle:
        mode = os.fstat(handle.fileno()).st_mode
        if not stat.S_ISREG(mode):
            raise ValueError(f"External verification input {name!r} is not a regular file")
        return Path("external").joinpath(*path.parts[1:]), handle.read(), bool(mode & 0o111)


def effective_checks(contract, pins):
    """Point frozen argv at pinned drivers and declared fixtures in protected storage."""
    checks = []
    interpreter = str(Path(sys.executable).resolve(strict=True))
    python_options = {"-B", "-E", "-s", "-S", "-u"}
    for argv in contract.checks:
        program = argv[0]
        if not (
            program == "python3" or (
                Path(program).is_absolute() and str(Path(program).resolve()) == interpreter
            )
        ):
            raise ValueError("Verification must use the trusted Python interpreter")
        driver = 1
        while driver < len(argv) and argv[driver] in python_options:
            driver += 1
        prefix = [interpreter, "-E", "-s", *argv[1:driver]]
        if driver >= len(argv) or argv[driver] not in pins:
            raise ValueError("Every verification check must name a Python script in verification_inputs")
        arguments = []
        for arg in argv[driver:]:
            if arg in pins:
                arguments.append(pins[arg]["path"])
            elif Path(arg).is_absolute() or (arg.startswith("-") and Path(arg.partition("=")[2]).is_absolute()):
                raise ValueError(f"External verification argument {arg!r} is not in verification_inputs")
            else:
                arguments.append(arg)
        checks.append(prefix + arguments)
    return checks


def freeze_verification(directory, contract, git):
    """Commit the complete pinned verifier set for one prepared submit request."""
    root = directory / "verification_inputs"
    contract_digest = digest(contract.to_dict())
    if root.exists():
        record = read_json(root / "manifest.json")
        if record["contract_digest"] != contract_digest:
            raise ValueError("Existing verification inputs belong to a different frozen contract")
        verify_verification(directory, digest(record), contract)
        return digest(record)
    with tempfile.TemporaryDirectory(prefix="verification-stage-", dir=directory) as stage:
        staging = Path(stage) / "verification_inputs"
        staging.mkdir()
        pins = {}
        for name in contract.verification_inputs:
            relative, payload, executable = verifier_source(contract, name, git)
            target = staging / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("wb") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            target.chmod(0o500 if executable else 0o400)
            pins[name] = {
                "path": str(root / relative), "sha256": hashlib.sha256(payload).hexdigest(),
                "executable": executable,
            }
        record = {
            "contract_digest": contract_digest, "inputs": pins,
            "checks": effective_checks(contract, pins),
        }
        write_json(staging / "manifest.json", record)
        staging.rename(root)
        parent = os.open(directory, os.O_DIRECTORY)
        try:
            os.fsync(parent)
        finally:
            os.close(parent)
    return digest(record)


def verify_verification(directory, expected_digest, contract):
    """Check integrity and reapply the current verification grammar to the pinned plan."""
    root = directory / "verification_inputs"
    record = read_json(root / "manifest.json")
    if digest(record) != expected_digest:
        raise ValueError("Frozen verification manifest digest differs from the original submission")
    if effective_checks(contract, record["inputs"]) != record["checks"]:
        raise ValueError("Frozen verification argv differs from the current trusted Python recipe")
    for name, evidence in record["inputs"].items():
        path = Path(evidence["path"])
        mode = path.stat().st_mode
        if (
            not path.is_relative_to(root) or path.resolve() != path or not stat.S_ISREG(mode)
            or bool(mode & 0o111) != evidence["executable"]
            or hashlib.sha256(path.read_bytes()).hexdigest() != evidence["sha256"]
        ):
            raise ValueError(f"Pinned verification input {name!r} changed")
    return record
