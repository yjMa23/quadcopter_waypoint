"""Serialize phase, foreground and controller dispatch ownership in one runtime."""

from contextlib import contextmanager
from datetime import datetime
import hashlib
import math
import os
from pathlib import Path
import re
import time

from .contracts import digest, identifier
from .phase_policy import _submission_binding, validate_phase
from .state import Blocked, Busy, file_lock, group_is_live, matches_process, read_json, write_json


_ACTIVE_JOBS = {"QUEUED", "PLANNING", "EXECUTING", "VERIFYING", "REVIEWING", "REVISE"}
_FINAL_PHASES = {"PHASE_COMPLETE", "BLOCKED", "NEEDS_RESEARCH_DECISION", "STOPPED", "EXPIRED"}
_INTENT_IDENTITY = {"request_id", "job_id", "contract_digest", "phase_digest", "relay_manifest_digest",
                    "deadline_unix"}
_INTENT_FIELDS = _INTENT_IDENTITY | {"action_id", "transition_key", "anchor"}


def _optional(path):
    try:
        return read_json(path)
    except FileNotFoundError:
        return None


def _runtime(path):
    return Path(path).resolve()


def _phase_dir(runtime, phase_id):
    return runtime / "phases" / identifier(phase_id)


def _active(runtime):
    return _optional(runtime / "active_phase.json")


def _check_manifest(runtime, active):
    path = _phase_dir(runtime, active["phase_id"]) / "manifest.json"
    try:
        manifest = read_json(path)
    except (OSError, ValueError) as exc:
        raise Blocked("Active phase manifest is missing or unreadable") from exc
    if digest(manifest) != active["phase_digest"]:
        raise Blocked("Active phase manifest differs from its registered digest")
    return manifest


def _owned_phase(runtime, phase_id):
    active = _active(runtime)
    if not active or active["phase_id"] != phase_id:
        raise Busy(f"Phase {phase_id} does not own dispatch")
    return active


def _check_open_phase(runtime, active):
    state = _optional(_phase_dir(runtime, active["phase_id"]) / "state.json")
    if state and state["state"] in _FINAL_PHASES:
        raise Blocked("Terminal phase cannot admit new work")


def _foreground(runtime, now):
    record = _optional(runtime / "foreground_lease.json")
    if record and record["expires_at"] > now:
        return record
    return None


def _check_foreground(runtime, owner):
    if owner is not None:
        identifier(owner)
    lease = _foreground(runtime, time.time())
    current_owner = lease["owner"] if lease else None
    if current_owner != owner:
        raise Busy("Dispatch requires the current foreground lease owner")


def _legacy_foreground(control, now):
    lease = control.get("foreground_coordinator")
    if lease is None:
        return False
    if not isinstance(lease, dict):
        raise ValueError("Invalid legacy foreground lease")
    if lease.get("active") is not True:
        return False
    raw = lease.get("lease_expires_at")
    if isinstance(raw, str):
        try:
            parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
            if parsed.tzinfo is None:
                raise ValueError("Legacy foreground expiration must include its timezone")
            raw = parsed.timestamp()
        except ValueError as exc:
            raise Blocked("Invalid legacy foreground lease expiration") from exc
    if type(raw) not in (int, float) or not -math.inf < raw < math.inf:
        raise Blocked("Invalid legacy foreground lease expiration")
    return raw > now


def _job_path(runtime, job_id):
    return runtime / "jobs" / identifier(job_id) / "status.json"


def job_id_for_request(request_id):
    """Return the controller's deterministic job identity."""
    return "job-" + hashlib.sha256(identifier(request_id).encode("ascii")).hexdigest()


def live_phase_child(runtime):
    """Find a phase with a matching live supervisor or surviving group."""
    runtime = _runtime(runtime)
    for path in sorted((runtime / "phases").glob("*/active_child.json")):
        record = _optional(path)
        if record and group_is_live(record["child"]):
            return "phase-" + path.parent.name
    return None


def _check_idle_slot(runtime):
    if live_phase_child(runtime):
        raise Busy("An owned phase subprocess still occupies the slot")
    for path in sorted((runtime / "jobs").glob("*/status.json")):
        status = read_json(path)
        if status["state"] in _ACTIVE_JOBS or group_is_live(status.get("active_child")):
            raise Busy(f"Controller job occupies the slot: {status['job_id']}")


def claim_phase(runtime, manifest):
    """Claim the slot only if the frozen campaign, anchor and runtime permit it."""
    runtime = _runtime(runtime)
    phase = validate_phase(manifest)
    if runtime != _runtime(phase["runtime"]):
        raise ValueError("Phase runtime differs from the dispatch runtime")
    phase_id = phase["phase_id"]
    phase_digest = digest(phase)
    directory = _phase_dir(runtime, phase_id)
    manifest_path = directory / "manifest.json"
    state_path = directory / "state.json"
    runtime.mkdir(mode=0o700, parents=True, exist_ok=True)
    with file_lock(runtime / "dispatch.lock", wait=True):
        active = _active(runtime)
        if active:
            if (active["phase_id"], active["phase_digest"]) != (phase_id, phase_digest):
                raise Busy("Another phase owns dispatch")
            _check_manifest(runtime, active)
            return active
        saved = _optional(manifest_path)
        if saved is not None and digest(saved) != phase_digest:
            raise ValueError("Phase ID was already used for another manifest")
        state = _optional(state_path)
        if state and state["state"] in _FINAL_PHASES:
            raise Blocked("A terminal phase cannot reclaim dispatch")
        now = time.time()
        deadline = phase["deadline_unix"]
        if not 0 < deadline - now <= phase["budget"]["phase_wall_seconds"]:
            raise Blocked("Phase deadline expired or exceeds the wall cap")
        control = read_json(Path(phase["control_path"]))
        if not isinstance(control, dict):
            raise ValueError("Expected a campaign control object")
        if control.get("mode") != "active":
            raise Busy("Campaign is not active")
        if _foreground(runtime, now) or _legacy_foreground(control, now):
            raise Busy("A foreground lease owns dispatch")
        _check_idle_slot(runtime)
        anchor = phase["anchor"]
        accepted = read_json(_job_path(runtime, anchor["job_id"]))
        if (accepted["state"] != "ACCEPTED"
                or any(accepted.get(key) != value for key, value in anchor.items())
                or "requested_at" in (_optional(_job_path(runtime, anchor["job_id"]).with_name("cancel.json")) or {})):
            raise Blocked("Phase anchor differs from accepted controller evidence")
        mission = phase["mission"]
        if hashlib.sha256(Path(mission["path"]).read_bytes()).hexdigest() != mission["sha256"]:
            raise ValueError("Frozen phase mission SHA-256 differs")
        (directory / "intents").mkdir(mode=0o700, parents=True, exist_ok=True)
        if saved is None:
            write_json(manifest_path, phase)
        active = {
            "phase_id": phase_id, "phase_digest": phase_digest, "deadline_unix": deadline,
            "manifest_path": str(manifest_path), "state_path": str(state_path), "activated_at": now,
        }
        write_json(runtime / "active_phase.json", active)
        return active


def _intent(runtime, active, request_id):
    return _optional(_phase_dir(runtime, active["phase_id"]) / "intents" / f"{identifier(request_id)}.json")


def _validate_intent(active, intent, *, cleanup=False):
    allowed = (_INTENT_FIELDS, _INTENT_IDENTITY) if cleanup else (_INTENT_FIELDS,)
    if not isinstance(intent, dict) or intent.keys() not in allowed:
        raise ValueError("Invalid phase intent fields")
    for key in ("phase_digest", "relay_manifest_digest", "contract_digest"):
        value = intent[key]
        if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
            raise ValueError("Invalid phase intent digest")
    request_id = f"relay-{intent['relay_manifest_digest']}-0"
    if (intent["request_id"] != request_id or intent["job_id"] != job_id_for_request(request_id)
            or intent["phase_digest"] != active["phase_digest"]
            or intent["deadline_unix"] != active["deadline_unix"]):
        raise ValueError("Intent differs from active phase identity or Relay request")


def _bound_pins(manifest, intent):
    binding = _submission_binding(manifest, intent["action_id"], intent["transition_key"], intent["anchor"])
    if binding["intent"] != intent:
        raise Blocked("Dispatch intent differs from the frozen phase recipe")
    return binding["relay_manifest"]["steps"][0]["verification_sha256"]


def register_intent(runtime, phase_id, intent):
    """Save the exact request identity before Relay obtains mailbox admission."""
    runtime = _runtime(runtime)
    with file_lock(runtime / "dispatch.lock", wait=True):
        active = _owned_phase(runtime, phase_id)
        manifest = _check_manifest(runtime, active)
        _validate_intent(active, intent)
        _bound_pins(manifest, intent)
        request_id = intent["request_id"]
        prior = _intent(runtime, active, request_id)
        if prior is not None:
            if prior != intent:
                raise ValueError("Phase request already has a different intent")
            return prior
        _check_open_phase(runtime, active)
        if time.time() >= intent["deadline_unix"]:
            raise Blocked("Phase dispatch deadline expired")
        write_json(_phase_dir(runtime, phase_id) / "intents" / f"{request_id}.json", intent)
        return intent


def ensure_dispatch_window(runtime, intent, timeout_seconds, now):
    """Check phase state and the full job deadline before QUEUED becomes durable."""
    if intent is None:
        return
    from .relay import MARGIN

    active = _active(runtime)
    _check_manifest(runtime, active)
    _check_open_phase(runtime, active)
    if now + timeout_seconds + MARGIN > intent["deadline_unix"]:
        raise Blocked("Insufficient phase deadline for the frozen job timeout")


@contextmanager
def authorize_dispatch(runtime, request_id, contract, existing=None, *, foreground_owner=None):
    """Hold dispatch ownership from frozen contract validation through QUEUED."""
    runtime = _runtime(runtime)
    job_path = _job_path(runtime, job_id_for_request(request_id))
    contract_digest = digest(contract)
    with file_lock(runtime / "dispatch.lock", wait=True):
        # Re-read under the lock even when the caller previously saw an existing job.
        existing = _optional(job_path)
        if existing is not None:
            if existing["contract_digest"] != contract_digest:
                raise ValueError("Request ID already has a different frozen contract")
            yield existing, None
            return
        _check_foreground(runtime, foreground_owner)
        active = _active(runtime)
        intent = None
        if active:
            manifest = _check_manifest(runtime, active)
            intent = _intent(runtime, active, request_id)
            if not intent or intent["contract_digest"] != contract_digest:
                raise Busy("Active phase has no matching dispatch intent")
            _validate_intent(active, intent)
            pins = _bound_pins(manifest, intent)
            ensure_dispatch_window(runtime, intent, contract["timeout_seconds"], time.time())
            intent = {**intent, "verification_sha256": pins}
        elif any((runtime / "phases").glob(f"*/intents/{request_id}.json")):
            raise Blocked("Phase request no longer has active dispatch ownership")
        yield None, intent


def _find_job_intent(paths, job_id):
    for path in sorted(paths):
        intent = read_json(path)
        if intent["job_id"] == job_id:
            return intent
    return None


@contextmanager
def authorize_resume(runtime, job_id, *, foreground_owner=None):
    """Retain dispatch ownership until the original job has been requeued."""
    runtime = _runtime(runtime)
    path = _job_path(runtime, job_id)
    with file_lock(runtime / "dispatch.lock", wait=True):
        _check_foreground(runtime, foreground_owner)
        active = _active(runtime)
        if active:
            manifest = _check_manifest(runtime, active)
            paths = (_phase_dir(runtime, active["phase_id"]) / "intents").glob("*.json")
            intent = _find_job_intent(paths, job_id)
            if not intent:
                raise Busy("Active phase does not own this resumable job")
            _validate_intent(active, intent)
            _bound_pins(manifest, intent)
            _check_open_phase(runtime, active)
            job = read_json(path)
            if (job["contract_digest"] != intent["contract_digest"]
                    or digest(read_json(path.with_name("contract.json"))) != intent["contract_digest"]
                    or not time.time() < job["deadline"] <= intent["deadline_unix"]):
                raise Blocked("Resumable job differs from its phase dispatch intent or deadline")
        elif _find_job_intent((runtime / "phases").glob("*/intents/*.json"), job_id):
            raise Blocked("Phase job no longer has active dispatch ownership")
        yield


def register_phase_child(runtime, phase_id, child):
    """Record a gated child identity so a parent crash cannot release the slot."""
    runtime = _runtime(runtime)
    path = _phase_dir(runtime, phase_id) / "active_child.json"
    with file_lock(runtime / "dispatch.lock", wait=True):
        active = _owned_phase(runtime, phase_id)
        prior = _optional(path)
        if prior and group_is_live(prior["child"]) and prior["child"] != child:
            raise Busy("A different phase child still occupies the slot")
        if child is not None:
            _check_manifest(runtime, active)
            _check_open_phase(runtime, active)
            if (not isinstance(child, dict) or not isinstance(child.get("token"), str)
                    or not child["token"] or type(child.get("pid")) is not int
                    or not child["pid"] == child.get("pgid") == child.get("session")
                    or not matches_process(child)):
                raise ValueError("Invalid or departed phase supervisor identity")
        write_json(path, {"phase_digest": active["phase_digest"], "child": child})


def release_phase(runtime, phase_id):
    """Publish the terminal pointer before releasing an idle owned slot."""
    runtime = _runtime(runtime)
    directory = _phase_dir(runtime, phase_id)
    with file_lock(runtime / "dispatch.lock", wait=True):
        active = _active(runtime)
        last = _optional(runtime / "last_phase.json")
        if (not active or active["phase_id"] != phase_id) and last and last["phase_id"] == phase_id:
            return last
        active = _owned_phase(runtime, phase_id)
        state = _optional(directory / "state.json")
        if not state or state["state"] not in _FINAL_PHASES:
            raise Busy("Phase has no terminal state to publish")
        if state.get("phase_id") != phase_id or state.get("phase_digest") != active["phase_digest"]:
            raise Blocked("Terminal state differs from registered phase identity")
        record = _optional(directory / "active_child.json")
        if record and record["phase_digest"] != active["phase_digest"]:
            raise Blocked("Child record differs from registered phase identity")
        if record and group_is_live(record["child"]):
            raise Busy("An owned phase subprocess is still live")
        for path in sorted((directory / "intents").glob("*.json")):
            intent = read_json(path)
            _validate_intent(active, intent, cleanup=True)
            if path.stem != intent["request_id"]:
                raise Blocked("Intent filename differs from its registered request identity")
            job = _optional(_job_path(runtime, intent["job_id"]))
            if job is not None and job["contract_digest"] != intent["contract_digest"]:
                raise Blocked("Owned job differs from its recorded dispatch intent")
            if job and (job["state"] in _ACTIVE_JOBS | {"INTERRUPTED"}
                        or group_is_live(job.get("active_child"))):
                raise Busy(f"Owned job still occupies the slot: {job['job_id']}")
        last = {"phase_id": phase_id, "phase_digest": active["phase_digest"],
                "state": state["state"], "state_path": active["state_path"]}
        write_json(runtime / "last_phase.json", last)
        (runtime / "active_phase.json").unlink()
        fd = os.open(runtime, os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        return last


def claim_foreground(runtime, owner, expires_at):
    """Acquire or renew a foreground lease under the shared authority lock."""
    runtime = _runtime(runtime)
    identifier(owner)
    if type(expires_at) not in (int, float) or not time.time() < expires_at < math.inf:
        raise ValueError("Expected a future foreground lease expiration")
    runtime.mkdir(mode=0o700, parents=True, exist_ok=True)
    with file_lock(runtime / "dispatch.lock", wait=True):
        now = time.time()
        if _active(runtime):
            raise Busy("An active phase owns dispatch")
        existing = _foreground(runtime, now)
        if existing and existing["owner"] != owner:
            raise Busy("A different foreground owner holds the lease")
        if existing is None:
            _check_idle_slot(runtime)
        if expires_at <= time.time():
            raise ValueError("Foreground lease expired while awaiting dispatch")
        record = {"owner": owner, "expires_at": expires_at}
        write_json(runtime / "foreground_lease.json", record)
        return record


def release_foreground(runtime, owner):
    """Release a foreground lease only when addressed to its current owner."""
    runtime = _runtime(runtime)
    identifier(owner)
    path = runtime / "foreground_lease.json"
    with file_lock(runtime / "dispatch.lock", wait=True):
        current = _foreground(runtime, time.time())
        if current and current["owner"] != owner:
            raise Busy("A different foreground owner holds the lease")
        if current:
            write_json(path, {**current, "expires_at": time.time()})
