"""Admit one independently authorized software successor on its predecessor's terminal event."""
import hashlib
import json
import math
from pathlib import Path
import re
import time

from .goal_continuation import configured_request
from .contracts import Contract, digest
from .phase_admission import _legacy_foreground, claim_foreground, job_id_for_request, release_foreground
from .state import Blocked, Busy, read_json


ACTIVE = {"QUEUED", "PLANNING", "EXECUTING", "REVIEWING", "VERIFYING", "REVISE"}
ELIGIBLE = {"ACCEPTED", "BLOCKED", "REPLAN"}


def request_id_for(predecessor, contract_digest):
    return "hdo-" + digest({"predecessor": predecessor, "contract_digest": contract_digest})


def decision(condition, reason):
    if not condition:
        raise Blocked("NEEDS_RESEARCH_DECISION: " + reason)


def approval_for(controller, request):
    rid, raw_sha = request["request_id"], request["approval_sha256"]
    if not isinstance(raw_sha, str) or not re.fullmatch(r"[0-9a-f]{64}", raw_sha):
        raise ValueError("Invalid handoff approval SHA-256")
    campaign = controller.runtime.parent / "rl_campaign"
    path = campaign / "handoffs" / (rid + ".json")
    decision(path.resolve() == path and path.is_file(), "missing or redirected independent approval")
    raw = path.read_bytes()
    decision(hashlib.sha256(raw).hexdigest() == raw_sha, "independent approval changed")
    doc = json.loads(raw)
    required = {"schema_version","decision","rationale","deadline_unix","predecessor","anchor",
                "contract","verification_sha256"}
    if not isinstance(doc,dict) or set(doc) != required:
        raise ValueError("Invalid handoff approval fields")
    if (type(doc["schema_version"]) is not int or doc["schema_version"] != 1
            or doc["decision"] != "APPROVE_DISTINCT_SOFTWARE_SUCCESSOR"
            or not isinstance(doc["rationale"],str) or not doc["rationale"].strip()):
        raise ValueError("Missing independent decision for a distinct software objective")
    pred = doc["predecessor"]
    if (not isinstance(pred,dict) or set(pred) != {"job_id","contract_digest","state","candidate_commit","candidate_tree","reason_sha256"}
            or not isinstance(pred["state"],str) or pred["state"] not in ELIGIBLE | {"SETTLED_INDEPENDENT"}
            or not re.fullmatch(r"job-[0-9a-f]{64}",str(pred["job_id"]))
            or not re.fullmatch(r"[0-9a-f]{64}",str(pred["contract_digest"]))):
        raise ValueError("Invalid predecessor binding")
    independent = pred["state"] == "SETTLED_INDEPENDENT"
    if independent and any(pred[k] is not None for k in ("candidate_commit","candidate_tree","reason_sha256")):
        raise ValueError("A prospective independent branch cannot depend on the unsettled outcome")
    for key in ("candidate_commit","candidate_tree"):
        # An ACCEPTED branch can be approved prospectively using the already fixed controller contract.
        if pred[key] is None and pred["state"] in {"ACCEPTED","SETTLED_INDEPENDENT"}:
            continue
        if not re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})",str(pred[key])):
            raise ValueError("Rejected predecessor requires precise final candidate identity")
    if pred["reason_sha256"] is not None or pred["state"] not in {"ACCEPTED","SETTLED_INDEPENDENT"}:
        if not re.fullmatch(r"[0-9a-f]{64}",str(pred["reason_sha256"])):
            raise ValueError("Rejected predecessor requires precise recorded failure")
    anchor = doc["anchor"]
    if (not isinstance(anchor,dict) or set(anchor) != {"job_id","candidate_tree","candidate_commit"}
            or not re.fullmatch(r"job-[0-9a-f]{64}",str(anchor["job_id"]))
            or any(not re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})",str(anchor[k])) for k in ("candidate_tree","candidate_commit"))):
        raise ValueError("Invalid accepted base")
    deadline = doc["deadline_unix"]
    if type(deadline) not in (float,int) or not math.isfinite(deadline):
        raise ValueError("Expected finite absolute deadline")
    contract = Contract.from_dict(doc["contract"])
    if (contract.max_attempts > 2 or contract.max_model_calls > 5 or contract.timeout_seconds > 2400
            or contract.repository != controller.job_path(anchor["job_id"]) / "candidate"
            or contract.base_sha != anchor["candidate_commit"]):
        raise ValueError("Successor exceeds campaign software budget or differs from accepted base")
    if independent:
        rejected = controller.job_path(pred["job_id"])
        independent_inputs = [Path(name) if Path(name).is_absolute() else contract.repository / name
                              for name in contract.verification_inputs]
        if (anchor["job_id"] == pred["job_id"] or str(rejected) in contract.objective
                or any(p.is_relative_to(rejected) or p.resolve().is_relative_to(rejected) for p in independent_inputs)
                or any(str(rejected) in arg for argv in contract.checks for arg in argv)):
            raise ValueError("Independent successor may not consume predecessor files or its candidate")
    pins = doc["verification_sha256"]
    if (not isinstance(pins,dict) or set(pins) != set(contract.verification_inputs)
            or any(not re.fullmatch(r"[0-9a-f]{64}",str(v)) for v in pins.values())):
        raise ValueError("Expected exact verifier SHA-256 pins")
    cd = digest(contract.to_dict())
    if cd == pred["contract_digest"] or rid != request_id_for(pred["job_id"], cd):
        raise ValueError("Handoff must have a distinct contract and its deterministic request ID")
    return doc, contract, cd


def submit_after(controller, request, registered_at):
    """Submit the approved distinct successor after checking its terminal lineage and goal."""
    if "goal_id" in request:
        decision(configured_request(controller.runtime) == request, "scoped successor authority changed")
    doc, contract, cd = approval_for(controller,request)
    rid = request["request_id"]
    owner = "owner-" + rid
    jid = job_id_for_request(rid)
    job_status = controller.job_path(jid) / "status.json"
    record = {"request_id":rid, "approval_sha256":request["approval_sha256"],
              "predecessor":doc["predecessor"]["job_id"]}
    if "goal_id" in request:
        record["goal_id"] = request["goal_id"]
    if job_status.exists():
        status = read_json(job_status)
        decision(status["contract_digest"] == cd and status.get("handoff") == record,
                 "existing job differs from the approved lineage")
        lease = controller.runtime / "foreground_lease.json"
        if lease.exists() and read_json(lease).get("owner") == owner:
            release_foreground(controller.runtime, owner)
        return {"job_id": jid, "handoff": record, "predecessor_settlement": status["predecessor_settlement"]}
    pred = doc["predecessor"]
    predecessor = controller.job_path(pred["job_id"])
    def check():
        now = time.time()
        decision(now + contract.timeout_seconds + 2 < doc["deadline_unix"], "handoff window expired")
        ctl = read_json(controller.runtime.parent/"rl_campaign"/"control.json")
        decision(ctl.get("mode") == "active", "campaign stopped or paused")
        if _legacy_foreground(ctl, now):
            raise Busy("Existing campaign foreground coordinator")
        if not (predecessor/"status.json").is_file():
            if pred["state"] == "SETTLED_INDEPENDENT":
                raise Busy("Waiting for approved predecessor to enter the queue")
            raise Blocked("NEEDS_RESEARCH_DECISION: unknown predecessor")
        status = controller.status(pred["job_id"])
        decision(status["contract_digest"] == pred["contract_digest"], "predecessor contract changed")
        if status["state"] in ACTIVE:
            raise Busy("Waiting for " + pred["job_id"] + " terminal result")
        if pred["state"] == "SETTLED_INDEPENDENT":
            decision(type(registered_at) in (int,float) and math.isfinite(registered_at)
                     and registered_at < status["updated_at"], "independent branch was not registered before settlement")
            eligible = status["state"] in ELIGIBLE
        else:
            eligible = status["state"] == pred["state"]
        decision(eligible and not status["cancel_requested"], "unexpected predecessor outcome " + str(status["state"]))
        for key in ("candidate_commit","candidate_tree"):
            decision(pred[key] is None or pred[key] == status.get(key), "different predecessor " + key)
        if pred["reason_sha256"] is not None:
            reason = status.get("reason")
            decision(isinstance(reason,str) and hashlib.sha256(reason.encode()).hexdigest() == pred["reason_sha256"],
                     "predecessor failure differs from approved decision")
        decision(read_json(predecessor/"contract.json")["objective"].strip() != contract.objective.strip(),
                 "cannot renew the same objective under a new ID")
        last = controller.runtime/"last_phase.json"
        if last.is_file():
            data = read_json(last)
            phase_state = read_json(Path(data["state_path"]))
            if phase_state.get("cleanup_pending"):
                raise Busy("Phase cleanup still pending")
        return status
    check()
    claim_foreground(controller.runtime, owner, min(time.time()+180,doc["deadline_unix"]))
    try:
        status = check()
        for path in controller.jobs.glob("*/status.json"):
            other = read_json(path)
            decision(other["contract_digest"] != cd, "this successor contract already has a job")
        created = controller.submit(rid, contract.to_dict(), foreground_owner=owner, handoff={
            "anchor": doc["anchor"], "verification_sha256": doc["verification_sha256"],
            "deadline_unix": doc["deadline_unix"], "record": record, "settlement": {
                "registered_at": registered_at, "terminal_at": status["updated_at"], "state": status["state"],
                "candidate_commit": status.get("candidate_commit"), "candidate_tree": status.get("candidate_tree")}})
        return {"job_id": created, "handoff": record, "predecessor_settlement": read_json(job_status)["predecessor_settlement"]}
    finally:
        release_foreground(controller.runtime, owner)
