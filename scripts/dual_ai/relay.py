"""Run a finite, digest-pinned sequence of local software handoffs."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from .contracts import (Contract, digest, freeze_verification, identifier, verifier_source,
                        verify_verification)
from .controller import Controller, _Job, git
from .mailbox import Mailbox
from .preflight import inspect_raw_contract
from .state import Blocked, Busy, file_lock, matches_process, process_identity, read_json, write_json


ACTIVE = {"QUEUED", "PLANNING", "EXECUTING", "REVISE", "REVIEWING", "VERIFYING"}
DONE = {"DEVELOPMENT_COMPLETE", "BLOCKED", "STOPPED", "EXPIRED"}
MARGIN = 2


def stage_directory(runtime, stage):
    return Path(runtime).resolve() / "relays" / identifier(stage)


def job_id_for(request):
    return "job-" + hashlib.sha256(request["request_id"].encode("ascii")).hexdigest()


def validate(plan):
    if plan.keys() != {"schema_version", "runtime", "stage_id", "deadline_unix", "anchor", "steps"}:
        raise ValueError("Invalid manifest fields")
    if type(plan["schema_version"]) is not int or plan["schema_version"] != 1:
        raise ValueError("Unsupported schema")
    if not Path(plan["runtime"]).is_absolute():
        raise ValueError("Runtime must be absolute")
    identifier(plan["stage_id"])
    if type(plan["deadline_unix"]) not in (float, int) or not math.isfinite(plan["deadline_unix"]):
        raise ValueError("Invalid absolute deadline")
    anchor = plan["anchor"]
    if anchor.keys() != {"job_id", "candidate_commit", "candidate_tree"}:
        raise ValueError("Invalid anchor fields")
    identifier(anchor["job_id"])
    for field in ("candidate_commit", "candidate_tree"):
        if not re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", anchor[field]):
            raise ValueError("Invalid anchor object ID")
    steps = plan["steps"]
    if not isinstance(steps, list) or not 1 <= len(steps) <= 8:
        raise ValueError("Expected one to eight steps")
    keys = set()
    for step in steps:
        if step.keys() != {"key", "contract", "verification_sha256"}:
            raise ValueError("Invalid step fields")
        key = identifier(step["key"])
        if key in keys:
            raise ValueError("Repeated step key")
        keys.add(key)
        template = step["contract"]
        if template.keys() != {"objective", "allowed_paths", "checks", "verification_inputs",
                               "max_attempts", "max_model_calls", "timeout_seconds"}:
            raise ValueError("Contract requires explicit fields and budgets")
        contract = Contract.from_dict({**template, "repository": "/", "base_sha": anchor["candidate_commit"]})
        pins = step["verification_sha256"]
        if set(contract.verification_inputs) != pins.keys() or any(
                not re.fullmatch(r"[0-9a-f]{64}", value) for value in pins.values()):
            raise ValueError("Each verification input requires its SHA-256")


def _record_legacy_timing(item, events, *, accepted):
    """Observe legacy event timestamps without using the log for admission."""
    if not accepted and "job_started_at" in item:
        return
    start = None
    try:
        with events.open(encoding="utf-8") as stream:
            for line in stream:
                event = json.loads(line)
                name = event.get("event") if isinstance(event, dict) else None
                if not isinstance(name, str):
                    raise ValueError("Invalid job event")
                if name in ("candidate_created", "model_reserved"):
                    observed = event.get("time")
                    if type(observed) not in (int, float) or not 0 < observed < math.inf:
                        raise ValueError("Invalid job event timestamp")
                    if start is None:
                        start = observed
    except OSError:
        warning = "Job event log is unavailable"
    except (ValueError, RecursionError):
        warning = "Job event log is malformed or incomplete"
    else:
        if start is not None:
            # This legacy field records candidate creation or precharge, never model start.
            item.setdefault("job_started_at", start)
            return
        warning = "Job event log does not contain legacy start evidence"
    if accepted:
        item["timing_warning"] = warning


class Relay:
    def __init__(self, manifest, sha256, *, frozen_plan=None):
        self.path = Path(manifest).resolve()
        self.plan = read_json(self.path) if frozen_plan is None else frozen_plan
        if digest(self.plan) != sha256:
            raise ValueError("Manifest SHA-256 mismatch")
        validate(self.plan)
        self.sha = sha256
        self.controller = Controller(self.plan["runtime"])
        self.mailbox = Mailbox(self.controller)
        self.directory = stage_directory(self.controller.runtime, self.plan["stage_id"])
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.state_path = self.directory / "state.json"

    def initial(self):
        write_json(self.directory / "manifest.json", self.plan)
        return dict(state="WAIT", stage_id=self.plan["stage_id"], manifest=str(self.path),
                    sha256=self.sha, deadline_unix=self.plan["deadline_unix"], activated_at=time.time(),
                    index=0, steps=[dict(key=s["key"]) for s in self.plan["steps"]])

    def save(self, data):
        write_json(self.state_path, data)
        return data

    def request_stop(self):
        write_json(self.directory / "stop.json", {"requested_at": time.time()})

    def guard(self):
        if (self.directory / "stop.json").exists():
            raise Blocked("Stop requested")
        if time.time() >= self.plan["deadline_unix"]:
            raise Blocked("Phase deadline expired")
        if digest(read_json(self.path)) != self.sha:
            raise Blocked("Manifest changed after activation")

    def cancel_owned(self, data):
        for item in data["steps"]:
            request = item.get("request")
            if not request:
                continue
            job_id = job_id_for(request)
            if not (self.controller.job_path(job_id) / "status.json").exists():
                continue
            job = self.controller.status(job_id)
            if job["contract_digest"] != digest(Contract.from_dict(request["contract"]).to_dict()):
                raise Blocked("Cancellation ownership mismatch")
            if job["state"] in ACTIVE | {"INTERRUPTED"}:
                reply = self.mailbox.handle(dict(action="cancel", job_id=job_id,
                                                 request_id=request["request_id"] + "-cancel"))
                if not reply["ok"]:
                    raise Blocked(reply["error"])

    def accepted(self, job_id, status, anchor=False):
        if status["job_id"] != job_id or status.get("cancel_requested"):
            raise Blocked("Invalid or cancelled predecessor " + job_id)
        if status["state"] in ACTIVE:
            return None
        if status["state"] != "ACCEPTED":
            raise Blocked(f"{job_id} ended in {status['state']}")
        if anchor and any(status[k] != v for k, v in self.plan["anchor"].items()):
            raise Blocked("Anchor differs from registered candidate")
        job = _Job(self.controller.job_path(job_id))
        job.assert_git_location()
        query = lambda ref: git(job.candidate, "rev-parse", ref, deadline=self.plan["deadline_unix"])
        if (query("--show-toplevel") != str(job.candidate) or query("HEAD") != status["candidate_commit"]
                or query("HEAD^{tree}") != status["candidate_tree"]):
            raise Blocked("Candidate repository, HEAD or tree differs from acceptance")
        return job.candidate

    def prepare(self, data, i, prev, status, candidate):
        item, step = data["steps"][i], self.plan["steps"][i]
        request = dict(action="submit", request_id=f"relay-{self.sha}-{i}", contract={
            **step["contract"], "repository": str(candidate), "base_sha": status["candidate_commit"]})
        if "request" in item and item["request"] != request:
            raise Blocked("Saved request binding differs from accepted candidate")
        if "request" not in item:
            now = time.time()
            item.update(request=request, predecessor=prev, predecessor_accepted_at=status["updated_at"],
                        observed_eligible_at=now, active_at_acceptance=data["activated_at"] <= status["updated_at"])
            self.save(data)
        request = item["request"]
        contract = Contract.from_dict(request["contract"])
        jid = job_id_for(request)
        directory = self.controller.job_path(jid)
        if not (directory / "status.json").exists() and (
                time.time() + contract.timeout_seconds + MARGIN > self.plan["deadline_unix"]):
            raise Blocked("Insufficient remaining phase time for contract")
        pins = step["verification_sha256"]
        if not (directory / "status.json").exists():
            report = inspect_raw_contract(request["contract"])
            if not report["ok"]:
                detail = report.get("error") or report["findings"]
                raise Blocked(f"Native checker preflight: {report['status']}: {detail}")
            if any(pins[name] != observed for name, observed in report["checker_sha256"].items()):
                raise Blocked("Preflight checker bytes differ from manifest pins")
        for name in contract.verification_inputs:
            _, payload, _ = verifier_source(contract, name, git)
            if hashlib.sha256(payload).hexdigest() != pins[name]:
                raise Blocked(f"Verification input changed: {name}")
        # Seal and compare the snapshot before publication. A relay crash cannot
        # leave the service a runnable job with an unchecked frozen verifier.
        directory.mkdir(mode=0o700, exist_ok=True)
        snapshot = freeze_verification(directory, contract, git)
        frozen = verify_verification(directory, snapshot, contract)
        if {name: entry["sha256"] for name, entry in frozen["inputs"].items()} != pins:
            raise Blocked("Frozen verification pins differ from manifest")
        self.guard()
        if not (directory / "status.json").exists() and (
                time.time() + contract.timeout_seconds + MARGIN > self.plan["deadline_unix"]):
            raise Blocked("Insufficient remaining phase time for contract")
        item.setdefault("request_submitted_at", time.time())
        self.save(data)
        response = self.mailbox.handle(request)
        if not response["ok"] or response["job_id"] != jid:
            raise Blocked(response.get("error", "Unexpected job ID"))
        job = self.controller.status(jid)
        if (job["deadline"] > self.plan["deadline_unix"] or job["verification_manifest_digest"] != snapshot
                or job["contract_digest"] != digest(contract.to_dict())):
            raise Blocked("Created job exceeds deadline or differs from frozen contract")
        item.update(job_id=jid, job_created_at=job["created_at"],
                    acceptance_to_creation_seconds=job["created_at"] - status["updated_at"],
                    observed_to_creation_seconds=job["created_at"] - item["observed_eligible_at"])
        self.guard()
        return self.save(data)

    def advance(self, data):
        while True:
            self.guard()
            i = data["index"]
            item = data["steps"][i]
            if "job_id" in item:
                job_id = item["job_id"]
                job = self.controller.status(job_id)
                accepted = self.accepted(job_id, job) is not None
                events = self.controller.job_path(job_id) / "events.jsonl"
                _record_legacy_timing(item, events, accepted=accepted)
                if not accepted:
                    return self.save(data)
                item["completed_at"] = job["updated_at"]
                if i + 1 == len(data["steps"]):
                    data.update(state="DEVELOPMENT_COMPLETE", completed_at=time.time())
                    return self.save(data)
                data["index"] += 1
                self.save(data)
                continue
            prev = self.plan["anchor"]["job_id"] if i == 0 else data["steps"][i-1]["job_id"]
            status = self.controller.status(prev)
            candidate = self.accepted(prev, status, anchor=i == 0)
            if candidate is None:
                return data
            return self.prepare(data, i, prev, status, candidate)

    def finish_failure(self, data, exc):
        self.cancel_owned(data)
        state = ("STOPPED" if (self.directory/"stop.json").exists() else
                 "EXPIRED" if time.time() >= self.plan["deadline_unix"] else "BLOCKED")
        data.update(state=state, reason=str(exc), completed_at=time.time())
        return self.save(data)

    def tick(self):
        with file_lock(self.directory / "tick.lock", wait=True):
            data = read_json(self.state_path) if self.state_path.exists() else self.save(self.initial())
            if (data["sha256"], data["manifest"]) != (self.sha, str(self.path)):
                raise ValueError("Stage already belongs to another manifest")
            if data["state"] in DONE:
                return data
            try:
                self.guard()
                with file_lock(self.controller.lock):
                    try:
                        owner = self.controller.live_orphan()
                        if owner:
                            raise Blocked("Live controller-owned subprocess: " + owner)
                        return self.advance(data)
                    except (OSError, ValueError, TypeError, KeyError, Blocked) as exc:
                        return self.finish_failure(data, exc)
            except Busy:
                return data
            except (OSError, ValueError, TypeError, KeyError, Blocked) as exc:
                return self.finish_failure(data, exc)

    def run(self, poll):
        with file_lock(self.directory / "runner.lock"):
            write_json(self.directory / "process.json", process_identity(os.getpid()))
            while True:
                data = self.tick()
                if data["state"] in DONE:
                    return data
                time.sleep(min(poll, max(0, self.plan["deadline_unix"] - time.time())))


def status(directory):
    state_file = directory / "state.json"
    result = read_json(state_file) if state_file.exists() else {"state": "UNSTARTED"}
    pid_file = directory / "process.json"
    return {**result, "running": pid_file.exists() and matches_process(read_json(pid_file))}


def start(relay, poll):
    directory = relay.directory
    with file_lock(directory / "control.lock"):
        current = status(directory)
        if "sha256" in current and (current["sha256"], current["manifest"]) != (relay.sha, str(relay.path)):
            raise ValueError("Stage already belongs to another manifest")
        if current["running"] or current["state"] in DONE:
            return current
        argv = [sys.executable, "-B", "-m", __spec__.name, "run", "--manifest", str(relay.path),
                "--sha256", relay.sha, "--poll", str(poll)]
        with (directory / "relay.log").open("ab") as log:
            child = subprocess.Popen(argv, cwd=Path(__file__).resolve().parents[2], stdin=subprocess.DEVNULL,
                                     stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        until = time.monotonic() + 10
        while time.monotonic() < until:
            current = status(directory)
            if current["state"] in DONE or current["running"] and current["state"] != "UNSTARTED":
                return current
            if child.poll() is not None:
                raise ValueError(f"Relay exited before readiness: {directory}/relay.log")
            time.sleep(.05)
        relay.request_stop()
        raise ValueError("Relay start timed out; requested stop")


def stop_stage(directory):
    data = status(directory)
    if data["state"] in DONE | {"UNSTARTED"}:
        return data
    write_json(directory / "stop.json", {"requested_at": time.time()})
    until = time.monotonic() + 10
    while data["running"] and data["state"] not in DONE and time.monotonic() < until:
        time.sleep(.1)
        data = status(directory)
    if data["state"] not in DONE and not data["running"]:
        relay = Relay(data["manifest"], data["sha256"], frozen_plan=read_json(directory / "manifest.json"))
        relay.tick()
        data = status(directory)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("start", "run", "status", "stop"):
        command = commands.add_parser(name)
        if name in ("run", "start"):
            command.add_argument("--manifest", required=True)
            command.add_argument("--sha256", required=True)
            command.add_argument("--poll", type=float, default=1)
        else:
            command.add_argument("--runtime", required=True)
            command.add_argument("--stage", required=True)
    args = parser.parse_args()
    if args.command in ("run", "start"):
        if not .05 <= args.poll <= 5:
            parser.error("--poll must be between 0.05 and 5 seconds")
        relay = Relay(args.manifest, args.sha256)
        data = relay.run(args.poll) if args.command == "run" else start(relay, args.poll)
    else:
        directory = stage_directory(args.runtime, args.stage)
        data = stop_stage(directory) if args.command == "stop" else status(directory)
    print(json.dumps(data, sort_keys=True))


if __name__ == "__main__":
    main()
