"""Run a pinned, independently approved stage delivery from the active campaign."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from .git_delivery import deliver
from .goal_continuation import active_policy
from .state import file_lock, read_json, write_json


def project_delivery(directory, pending, goal):
    """Bind a returned ChatGPT project decision to the exact owner's request and candidate."""
    if set(pending) != {"request", "request_sha256", "response", "milestone", "milestone_sha256", "receipt"}:
        raise ValueError("Invalid pending project review")
    paths = {}
    for key in ("request", "response"):
        path = directory / pending[key]
        if path.parent != directory or path.resolve() != path:
            raise ValueError("Expected direct owner project review file")
        paths[key] = path
    raw = paths["request"].read_bytes()
    if hashlib.sha256(raw).hexdigest() != pending["request_sha256"]:
        raise ValueError("Project request changed")
    request = json.loads(raw)
    if request.get("recipient") != "ChatGPT" or request.get("goal_id") != goal:
        raise ValueError("Project request differs from the active goal or reviewer")
    if not paths["response"].is_file():
        return "awaiting_chatgpt"
    raw = paths["response"].read_bytes()
    reply = json.loads(raw)
    identity = {"automation_id", "goal_id", "candidate_tree"}
    if "kind" in request:
        if request["kind"] != "owner_stage":
            raise ValueError("Unknown project stage kind")
        identity.update(("kind", "stage_id", "base_commit", "subject"))
    else:
        identity.update(("job_id", "candidate_commit"))
    allowed = identity | {"reviewer", "review_reference", "request_sha256", "software_decision", "findings"}
    if (not isinstance(reply, dict) or set(reply) != allowed or reply.get("reviewer") != "ChatGPT"
            or reply.get("request_sha256") != pending["request_sha256"]
            or any(not request.get(k) or request[k] != reply.get(k) for k in identity)
            or any(not isinstance(reply.get(k), str) or not reply[k].strip()
                   for k in ("review_reference", "findings"))):
        raise ValueError("Project decision does not bind the ChatGPT request and candidate")
    decision = reply.get("software_decision")
    if decision in ("REVISE", "REJECT"):
        return "project_" + decision.lower()
    if decision != "ACCEPT":
        raise ValueError("Invalid project decision")
    return {"review": pending["response"], "review_sha256": hashlib.sha256(raw).hexdigest(),
            "milestone": pending["milestone"], "milestone_sha256": pending["milestone_sha256"],
            "receipt": pending["receipt"]}


def run(runtime):
    """Deliver the current owner selection once, retaining receipts and up to three attempts."""
    runtime = Path(runtime).resolve()
    with file_lock(runtime / "goal_delivery.lock"):
        active = active_policy(runtime)
        if active is None:
            return "idle"
        policy_path, policy = active
        first = policy.get("pending_project_review")
        following = policy.get("next_project_reviews", [])
        if not isinstance(following, list) or (following and not first):
            raise ValueError("Further project reviews require an ordered predecessor")
        if first:
            # A later review becomes eligible only after rechecking every prior exact receipt.
            for pending in (first, *following):
                task = project_delivery(policy_path.parent, pending, policy["goal_id"])
                if isinstance(task, str):
                    return task
                result = deliver_selection(runtime, policy_path, policy, task)
                if result != "already_delivered":
                    return result
            return "already_delivered"
        task = policy.get("git_delivery")
        return deliver_selection(runtime, policy_path, policy, task) if task else "idle"


def deliver_selection(runtime, policy_path, policy, task):
    """Verify the selected stage and replay its matching receipt under the caller's owner lock."""
    if set(task) != {"review", "review_sha256", "milestone", "milestone_sha256", "receipt"}:
        raise ValueError("Invalid goal delivery configuration")
    files = {}
    for key in ("review", "milestone", "receipt"):
        path = policy_path.parent / task[key]
        if path.parent != policy_path.parent or path.resolve() != path:
            raise ValueError("Expected direct owner file in the active goal directory")
        files[key] = path
    if len(set(files.values())) != 3:
        raise ValueError("Expected distinct review, milestone, and receipt paths")
    docs = {}
    for key in ("review", "milestone"):
        raw = files[key].read_bytes()
        if hashlib.sha256(raw).hexdigest() != task[key + "_sha256"]:
            raise ValueError("Owner Git input differs from the selected approval")
        docs[key] = json.loads(raw)
        if docs[key]["goal_id"] != policy["goal_id"]:
            raise ValueError("Git input belongs to another research goal")
    review, milestone = docs["review"], docs["milestone"]
    if files["receipt"].exists():
        receipt = read_json(files["receipt"])
        remote = milestone["git_delivery"]["remote"]
        if remote.startswith("git@github.com:"):
            remote = "https://github.com/" + remote[len("git@github.com:"):]
        stage = review.get("stage_id") if review.get("kind") == "owner_stage" else review["job_id"]
        expected = {"goal_id": policy["goal_id"], "stage": stage, "candidate_tree": review["candidate_tree"],
                    "branch": milestone["git_delivery"]["branch"], "remote": remote, "status": "DELIVERED",
                    "remote_readback_verified": True, "software_decision": review["software_decision"]}
        commit = receipt.get("candidate_commit")
        if (any(receipt.get(k) != v for k, v in expected.items()) or not commit
                or commit != receipt.get("remote_sha") or commit != review.get("candidate_commit", commit)):
            raise ValueError("Existing Git receipt differs from the selected approval")
        return "already_delivered"
    # The attempt write precedes network I/O so a reboot cannot refill the retry budget.
    log = runtime / ("goal_delivery_" + task["review_sha256"] + "_" + task["milestone_sha256"] + ".json")
    progress = read_json(log) if log.exists() else {"attempts": 0}
    if progress["attempts"] >= 3:
        return "attempts_exhausted"
    progress = {"attempts": progress["attempts"] + 1, "receipt": str(files["receipt"])}
    write_json(log, progress)
    try:
        deliver(runtime, review, milestone, files["receipt"], https=True)
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        write_json(log, {**progress, "error": str(exc)})
        raise
    return "delivered"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    print(run(parser.parse_args().runtime))
