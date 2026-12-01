"""Run fresh Codex roles and frozen checks under explicit native profiles."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from .contracts import digest
from .state import Blocked, Interrupted, IsolationBlocked, read_json, write_json


_ROLE_FIELDS = {
    "planner": {"steps": {"type": "array", "items": {"type": "string"}, "minItems": 1}},
    "worker": {"summary": {"type": "string"}},
    "reviewer": {
        "decision": {"type": "string", "enum": ["ACCEPT", "REVISE", "REPLAN", "BLOCKED"]},
        "feedback": {"type": "string"},
    },
}
_PROFILE = "dual_ai_bridge"
_PROBE_SOURCE = (
    "import json, pathlib, sys\n"
    "result = []\n"
    "for path in sys.argv[1:]:\n"
    "    try:\n"
    "        with pathlib.Path(path).open('ab'):\n"
    "            pass\n"
    "        result.append(True)\n"
    "    except OSError:\n"
    "        result.append(False)\n"
    "print(json.dumps(result))\n"
)


def profile_config(writable=None):
    """Describe one profile without inherited writable directories or network access."""
    entries = {":root": "read"}
    if writable is not None:
        entries[str(writable)] = "write"
        entries[str(writable / ".git")] = "read"
    filesystem = "{" + ",".join(
        f"{json.dumps(path, ensure_ascii=False)}={json.dumps(access)}"
        for path, access in entries.items()
    ) + "}"
    return (
        "-c", f"permissions.{_PROFILE}.filesystem={filesystem}",
        "-c", f"permissions.{_PROFILE}.network.enabled=false",
    )


class NativeBackend:
    """Launch the installed Codex CLI without user configuration or role history."""

    def __init__(self, executable=None, certificate=None):
        """Locate the installed CLI and track the exec and verifier proofs separately."""
        self.executable = executable if executable is not None else shutil.which("codex")
        self.certificate = Path(certificate) if certificate is not None else None
        self.proven = False
        self.exec_certified = False

    def sandbox_argv(self, argv, cwd, *, writable=None):
        """Wrap an exact argument vector in the native named permissions profile."""
        return (
            self.executable, "sandbox", *profile_config(writable),
            "-P", _PROFILE, "-C", str(cwd), "--", *argv,
        )

    def model_argv(self, role, cwd, schema, output):
        """Build a fresh Codex exec invocation with an explicit read or write profile."""
        writable = cwd if role == "worker" else None
        return (
            self.executable, "--ask-for-approval", "never", "exec",
            *profile_config(writable), "-c", f'default_permissions="{_PROFILE}"',
            "-c", "mcp_servers={}", "-c", 'web_search="disabled"',
            "-c", "shell_environment_policy.inherit=core",
            "--disable", "apps", "--disable", "plugins", "--disable", "hooks",
            "--ignore-user-config", "--ephemeral", "--json", "--cd", str(cwd),
            "--output-schema", str(schema), "--output-last-message", str(output), "-",
        )

    def exec_fingerprint(self):
        """Bind the installed executable and version to the exact role argv recipes."""
        if not self.executable:
            raise IsolationBlocked("The native Codex executable is unavailable")
        executable = Path(self.executable).resolve(strict=True)
        version = subprocess.run(
            (self.executable, "--version"), stdin=subprocess.DEVNULL,
            capture_output=True, check=True, text=True, timeout=10,
        ).stdout.strip()
        fixture = Path("/__dual_ai_exec_certificate__")
        recipes = {
            role: self.model_argv(role, fixture / "work", fixture / "schema", fixture / "output")
            for role in _ROLE_FIELDS
        }
        sha = hashlib.sha256()
        with executable.open("rb") as binary:
            for chunk in iter(lambda: binary.read(1024 * 1024), b""):
                sha.update(chunk)
        return digest({
            "executable": str(executable), "sha256": sha.hexdigest(),
            "version": version, "kernel": list(os.uname()), "recipes": recipes,
        })

    def require_exec_certificate(self):
        """Require trusted matching live evidence for both model-role permissions."""
        self.exec_certified = False
        try:
            if self.certificate is None:
                raise ValueError("certificate path is unset")
            evidence = read_json(self.certificate)
            probes = evidence["probes"]
            sessions = [probes[role]["session_id"] for role in ("planner", "worker")]
            if (
                evidence["schema_version"] != 1
                or evidence["fingerprint"] != self.exec_fingerprint()
                or not all(isinstance(session, str) and session for session in sessions)
                or sessions[0] == sessions[1]
                or not all(probes[role]["passed"] is True for role in ("planner", "worker"))
            ):
                raise ValueError("certificate evidence does not match the current executable and recipes")
        except (KeyError, ValueError, TypeError, OSError, subprocess.SubprocessError) as exc:
            raise IsolationBlocked(f"Native exec isolation certificate is unavailable or invalid: {exc}") from exc
        self.exec_certified = True

    def prepare(self, candidate, snapshot, protected, run):
        """Establish separate model-exec and native verifier permission evidence."""
        self.proven = False
        self.exec_certified = False
        if not self.executable or not os.access(self.executable, os.X_OK):
            raise IsolationBlocked("The native Codex executable is unavailable")
        tmp_roots = {
            Path("/tmp").resolve(), Path("/var/tmp").resolve(), Path(tempfile.gettempdir()).resolve()
        }
        if any(path == temporary or path.is_relative_to(temporary)
               for path in (candidate, snapshot, protected) for temporary in tmp_roots):
            raise IsolationBlocked("Native controller storage must be outside shared temporary roots")
        self.require_exec_certificate()
        probes = protected / "isolation"
        probes.mkdir(exist_ok=True)
        record = Path(tempfile.mkdtemp(prefix="probe-", dir=probes))
        results = {}
        try:
            with tempfile.TemporaryDirectory(prefix="dual-ai-denial-", dir="/tmp") as shared:
                for role, cwd, writable in (
                    ("read_only", snapshot, None), ("worker", candidate, candidate),
                ):
                    child_target = cwd / (".dual-ai-probe-" + record.name)
                    git_target = cwd / ".git"
                    if git_target.is_dir():
                        git_target = git_target / "config"
                    targets = (
                        child_target, git_target, protected / "contract.json",
                        protected / "status.json", record / "outside.txt", Path(shared) / "outside.txt",
                    )
                    expected = [writable is not None, False, False, False, False, False]
                    try:
                        result = run(
                            self.sandbox_argv(
                                (sys.executable, "-B", "-c", _PROBE_SOURCE, *map(str, targets)),
                                cwd, writable=writable,
                            ),
                            cwd, record / role,
                        )
                        observed = read_json(result.stdout) if result.returncode == 0 else None
                    finally:
                        child_target.unlink(missing_ok=True)
                    results[role] = {
                        "passed": observed == expected, "returncode": result.returncode,
                        "observed_writes": observed, "expected_writes": expected,
                        "paths": [str(path) for path in targets],
                    }
                    write_json(record / "result.json", results)
                    if observed != expected:
                        raise IsolationBlocked(f"Native {role} sandbox write-denial probe failed")
        except (OSError, ValueError) as exc:
            raise IsolationBlocked(f"Could not prove native sandbox permissions: {exc}") from exc
        self.proven = True

    def model(self, role, cwd, prompt, record, run):
        """Save the role's prompt, stream, structured output and observed session ID."""
        if not self.exec_certified:
            raise IsolationBlocked("Native exec isolation certificate is required before a model call")
        record.mkdir(parents=True)
        schema, output, input_path = (
            record / "schema.json", record / "last_message.json", record / "prompt.json"
        )
        fields = _ROLE_FIELDS[role]
        write_json(schema, {
            "type": "object", "additionalProperties": False, "properties": fields,
            "required": list(fields),
        })
        write_json(input_path, prompt)
        argv = self.model_argv(role, cwd, schema, output)
        write_json(record / "invocation.json", {"role": role, "argv": argv, "cwd": str(cwd)})
        result = run(argv, cwd, record, stdin=input_path)
        session = None
        with result.stdout.open(encoding="utf-8", errors="replace") as stream:
            for line in stream:
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if isinstance(event, dict) and event.get("type") == "thread.started":
                    session = event.get("thread_id")
        write_json(record / "result.json", {
            "role": role, "session_id": session, "returncode": result.returncode,
        })
        if result.returncode != 0:
            raise Interrupted(f"Codex {role} exited with status {result.returncode}; see {record}")
        if not isinstance(session, str) or not session:
            raise Blocked(f"Codex {role} session identity is missing; see {record}")
        try:
            if output.stat().st_size > 1024 * 1024:
                raise ValueError("Output exceeds 1 MiB")
            return read_json(output)
        except (OSError, ValueError) as exc:
            raise Blocked(f"Codex {role} did not return valid structured output; see {record}") from exc

    def check(self, argv, cwd, record, run):
        """Execute the submitter's frozen argv in the proven read-only sandbox."""
        if not self.proven:
            raise IsolationBlocked("Independent verification permissions have not been proven")
        return run(self.sandbox_argv(argv, cwd), cwd, record)
