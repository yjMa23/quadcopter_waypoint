"""Validate frozen phase recipes, evidence bindings and cumulative reservations."""

from copy import deepcopy
import json
import math
from pathlib import Path
import re
import sys

from .contracts import Contract, digest, identifier
from .state import Blocked


PILOT_LIMITS = {
    "max_jobs": 3,
    "max_phase_model_calls": 8,
    "max_model_calls_total": 24,
    "max_job_attempts_total": 6,
    "phase_wall_seconds": 1800,
}
_COSTS = {
    "jobs": "max_jobs",
    "phase_model_calls": "max_phase_model_calls",
    "model_calls_total": "max_model_calls_total",
    "job_attempts_total": "max_job_attempts_total",
}
_TEMPLATE_FIELDS = {
    "objective", "allowed_paths", "checks", "verification_inputs",
    "max_attempts", "max_model_calls", "timeout_seconds",
}
_PYTHON_FLAGS = {"-I", "-S", "-B", "-E", "-s", "-u"}


def _fields(value, expected, label):
    if not isinstance(value, dict) or value.keys() != expected:
        raise ValueError(f"Invalid {label} fields")


def _sha(value, *, git_object=False):
    pattern = r"(?:[0-9a-f]{40}|[0-9a-f]{64})" if git_object else r"[0-9a-f]{64}"
    if not isinstance(value, str) or not re.fullmatch(pattern, value):
        raise ValueError("Invalid lowercase SHA")


def _absolute(value):
    if not isinstance(value, str) or "\0" in value or "\\" in value:
        raise ValueError("Expected an absolute local path")
    path = Path(value)
    if not path.is_absolute() or str(path) != value or ".." in path.parts:
        raise ValueError("Expected a canonical absolute local path")
    return path


def _strings(value, label):
    if (not isinstance(value, list)
            or any(not isinstance(item, str) or not item or "\0" in item for item in value)
            or len(value) != len(set(value))):
        raise ValueError(f"Invalid {label} list")
    return value


def _output_map(value):
    if not isinstance(value, dict) or not value:
        raise ValueError("Expected a nonempty output map")
    for key in value:
        identifier(key)
    try:
        json.dumps(value, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("Outputs must be finite JSON values") from exc


def _anchor(anchor):
    _fields(anchor, {"job_id", "candidate_commit", "candidate_tree"}, "phase anchor")
    identifier(anchor["job_id"])
    _sha(anchor["candidate_commit"], git_object=True)
    _sha(anchor["candidate_tree"], git_object=True)


def _budget(ceilings):
    _fields(ceilings, PILOT_LIMITS.keys(), "phase budget")
    for field, maximum in PILOT_LIMITS.items():
        minimum = int(field == "phase_wall_seconds")
        if type(ceilings[field]) is not int or not minimum <= ceilings[field] <= maximum:
            raise ValueError(f"Invalid phase cap: {field}")
    if ceilings["max_phase_model_calls"] > ceilings["max_model_calls_total"]:
        raise ValueError("Phase calls exceed the aggregate call cap")


def _analyze_recipe(recipe, pins, wall_seconds):
    _fields(recipe, {"action", "argv", "inputs", "expected_outputs", "requires", "timeout_seconds"},
            "ANALYZE recipe")
    argv = recipe["argv"]
    if (not isinstance(argv, list) or len(argv) < 2
            or any(not isinstance(item, str) or not item or "\0" in item for item in argv)):
        raise ValueError("Expected fixed ANALYZE argv strings")
    system_python = {Path(sys.executable).resolve(), Path("/usr/bin/python3").resolve()}
    if _absolute(argv[0]).resolve() not in system_python:
        raise ValueError("ANALYZE requires the system Python interpreter")
    script_index = next((index for index, arg in enumerate(argv[1:], 1) if arg not in _PYTHON_FLAGS), len(argv))
    if "-B" not in argv[1:script_index]:
        raise ValueError("ANALYZE requires Python -B before its pinned script")
    inputs = set(_strings(recipe["inputs"], "analysis input"))
    if (script_index == len(argv) or argv[script_index] not in inputs or not inputs <= pins.keys()
            or any(Path(arg).is_absolute() and arg not in inputs for arg in argv[script_index:])):
        raise ValueError("ANALYZE script and absolute input arguments must be pinned")
    _output_map(recipe["expected_outputs"])
    timeout = recipe["timeout_seconds"]
    if type(timeout) is not int or not 0 < timeout <= wall_seconds:
        raise ValueError("Invalid ANALYZE timeout")


def _submit_recipe(recipe, allowed, anchor):
    _fields(recipe, {"action", "contract", "verification_sha256", "requires"}, "SUBMIT recipe")
    template = recipe["contract"]
    _fields(template, _TEMPLATE_FIELDS, "software contract template")
    contract = Contract.from_dict({**template, "repository": "/", "base_sha": anchor["candidate_commit"]})
    if contract.max_attempts > 2 or contract.max_model_calls > 5 or contract.timeout_seconds > 900:
        raise ValueError("Software contract exceeds pilot limits")
    if any(not any(path == allowed_path or (
            allowed_path.endswith("/") and path.startswith(allowed_path)
    ) for allowed_path in allowed) for path in contract.allowed_paths):
        raise ValueError("Software contract exceeds the phase allowlist")
    pins = recipe["verification_sha256"]
    _fields(pins, set(contract.verification_inputs), "software verification pins")
    for pin in pins.values():
        _sha(pin)


def validate_phase(raw):
    """Return an independent copy of one exact, bounded manifest."""
    _fields(raw, {"schema_version", "runtime", "phase_id", "goal", "mission", "control_path", "deadline_unix",
                  "anchor", "budget", "allowed_paths", "inputs", "transitions", "completion"},
            "phase manifest")
    if type(raw["schema_version"]) is not int or raw["schema_version"] != 1:
        raise ValueError("Unsupported phase schema")
    identifier(raw["phase_id"])
    if not isinstance(raw["goal"], str) or not raw["goal"].strip() or len(raw["goal"]) > 8192:
        raise ValueError("Expected a bounded phase goal")
    _absolute(raw["runtime"])
    _absolute(raw["control_path"])
    mission = raw["mission"]
    _fields(mission, {"path", "sha256"}, "phase mission")
    _absolute(mission["path"])
    _sha(mission["sha256"])
    deadline = raw["deadline_unix"]
    if type(deadline) not in (int, float) or not 0 < deadline < math.inf:
        raise ValueError("Invalid phase deadline")
    anchor = raw["anchor"]
    _anchor(anchor)
    _budget(raw["budget"])
    allowed = _strings(raw["allowed_paths"], "phase allowlist")
    for path in allowed:
        if "\\" in path or any(part.lower() in {"", ".", "..", ".git"}
                                  for part in path.removesuffix("/").split("/")):
            raise ValueError("Invalid phase allowlist path")
    pins = raw["inputs"]
    if not isinstance(pins, dict):
        raise ValueError("Invalid phase input map")
    for path, pin in pins.items():
        _absolute(path)
        _sha(pin)
    transitions = raw["transitions"]
    if not isinstance(transitions, dict) or not transitions:
        raise ValueError("Expected registered phase transitions")
    for key, recipe in transitions.items():
        identifier(key)
        action = recipe.get("action") if isinstance(recipe, dict) else None
        if action == "ANALYZE":
            _analyze_recipe(recipe, pins, raw["budget"]["phase_wall_seconds"])
        elif action == "SUBMIT":
            _submit_recipe(recipe, allowed, anchor)
        else:
            raise ValueError("Unrecognized phase transition action")
        for key in _strings(recipe["requires"], "required output"):
            identifier(key)
    _output_map(raw["completion"])
    return deepcopy(raw)


def _proposal(raw, phase):
    _fields(raw, {"action", "transition_key", "evidence_ids", "reason"}, "phase proposal")
    action, key = raw["action"], raw["transition_key"]
    if action in ("ANALYZE", "SUBMIT"):
        recipe = phase["transitions"].get(identifier(key))
        if not recipe or recipe["action"] != action:
            raise ValueError("Unregistered phase transition")
    elif action in ("COMPLETE", "ESCALATE") and key is None:
        recipe = None
    else:
        raise ValueError("Invalid phase action or transition")
    for evidence_id in _strings(raw["evidence_ids"], "proposal evidence"):
        identifier(evidence_id)
    reason = raw["reason"]
    if not isinstance(reason, str) or not reason.strip() or len(reason) > 4096:
        raise ValueError("Expected a bounded proposal reason")
    return recipe


def validate_proposal(raw, phase, evidence, *, anchor=None):
    """Admit only registered actions with current, independently recorded evidence."""
    recipe = _proposal(raw, phase)
    current = phase["anchor"] if anchor is None else anchor
    _anchor(current)
    outputs = {}
    for evidence_id in raw["evidence_ids"]:
        item = evidence.get(evidence_id)
        if (not isinstance(item, dict)
                or item.get("candidate_commit") != current["candidate_commit"]
                or item.get("candidate_tree") != current["candidate_tree"]
                or item.get("job_id", current["job_id"]) != current["job_id"]
                or item.get("inputs") != phase["inputs"]):
            raise ValueError(f"Evidence is absent or differs from frozen bindings: {evidence_id}")
        observed = item.get("outputs")
        _output_map(observed)
        for key, value in observed.items():
            if key in outputs and digest(outputs[key]) != digest(value):
                raise ValueError(f"Selected evidence disagrees: {key}")
            outputs[key] = value
    if recipe and not set(recipe["requires"]) <= outputs.keys():
        raise ValueError("Missing required transition evidence")
    if raw["action"] == "COMPLETE" and any(
            key not in outputs or digest(outputs[key]) != digest(expected)
            for key, expected in phase["completion"].items()):
        raise ValueError("Fixed completion predicate not satisfied")
    return deepcopy(raw)


def _costs(cost):
    _fields(cost, _COSTS.keys(), "phase reservation")
    if any(type(amount) is not int or amount < 0 for amount in cost.values()):
        raise ValueError("Phase reservation must contain nonnegative integer costs")
    if cost["phase_model_calls"] > cost["model_calls_total"]:
        raise ValueError("Aggregate reservation must cover phase model calls")


def reserve_action(state, action_id, ceilings, *, jobs=0, phase_model_calls=0,
                   model_calls_total=0, job_attempts_total=0):
    """Precharge a durable action ID. The same charge can be replayed without a reset."""
    identifier(action_id)
    _budget(ceilings)
    cost = {"jobs": jobs, "phase_model_calls": phase_model_calls,
            "model_calls_total": model_calls_total, "job_attempts_total": job_attempts_total}
    _costs(cost)
    reservations = state.get("reservations", {})
    if not isinstance(reservations, dict):
        raise ValueError("Invalid phase reservation ledger")
    totals = dict.fromkeys(_COSTS, 0)
    for recorded in reservations.values():
        _costs(recorded)
        for key, amount in recorded.items():
            totals[key] += amount
    if state.get("reserved", totals) != totals:
        raise ValueError("Phase reservation totals differ from ledger")
    prior = reservations.get(action_id)
    if prior is not None:
        if prior != cost:
            raise ValueError("Action ID was already reserved with different costs")
        return state
    for key, cap in _COSTS.items():
        totals[key] += cost[key]
        if totals[key] > ceilings[cap]:
            raise Blocked(f"Phase budget exhausted: {cap}")
    return {**state, "reservations": {**reservations, action_id: cost}, "reserved": totals}


def _submission_binding(phase, action_id, transition_key, anchor):
    # Relay composes Controller and Mailbox, which both consume dispatch policy.
    from .relay import job_id_for, validate

    identifier(action_id)
    _anchor(anchor)
    recipe = phase["transitions"].get(identifier(transition_key))
    if not recipe or recipe["action"] != "SUBMIT":
        raise ValueError("Unregistered software transition")
    phase_digest = digest(phase)
    relay = {
        "schema_version": 1, "runtime": phase["runtime"],
        "stage_id": "phase-step-" + digest({"phase_digest": phase_digest, "action_id": action_id}),
        "deadline_unix": phase["deadline_unix"], "anchor": dict(anchor),
        "steps": [{"key": transition_key, "contract": deepcopy(recipe["contract"]),
                   "verification_sha256": dict(recipe["verification_sha256"])}],
    }
    validate(relay)
    relay_digest = digest(relay)
    request = {
        "request_id": f"relay-{relay_digest}-0", "action": "submit",
        "contract": {**deepcopy(recipe["contract"]),
                     "repository": str(Path(phase["runtime"]).resolve() / "jobs" / anchor["job_id"] / "candidate"),
                     "base_sha": anchor["candidate_commit"]},
    }
    return {
        "relay_manifest": relay, "request": request,
        "intent": {"request_id": request["request_id"], "job_id": job_id_for(request),
                   "contract_digest": digest(Contract.from_dict(request["contract"]).to_dict()),
                   "phase_digest": phase_digest, "relay_manifest_digest": relay_digest,
                   "deadline_unix": phase["deadline_unix"], "action_id": action_id,
                   "transition_key": transition_key, "anchor": dict(anchor)},
    }


def bind_intent(phase, state, proposal, predecessor):
    """Produce the exact one-step Relay document and dispatch identity for a validated proposal."""
    _proposal(proposal, phase)
    if proposal["action"] != "SUBMIT":
        raise ValueError("Only a software proposal can bind a dispatch intent")
    anchor = state.get("anchor", phase["anchor"])
    _anchor(anchor)
    if (predecessor.get("state") != "ACCEPTED" or predecessor.get("cancel_requested")
            or any(predecessor.get(key) != value for key, value in anchor.items())):
        raise ValueError("Software predecessor differs from the current accepted anchor")
    return _submission_binding(phase, state["action_id"], proposal["transition_key"], anchor)
