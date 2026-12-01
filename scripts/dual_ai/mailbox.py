"""Exchange idempotent job requests through a local file mailbox."""

import hashlib
import json
import logging
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from uuid import uuid4

from .contracts import digest, identifier
from .goal_continuation import configured_request
from .handoff import submit_after
from .state import Blocked, Busy, file_lock, matches_process, process_identity, read_json, write_json


_SERVICE_SOURCE_SHA256 = {
    name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
    for name in ("controller.py", "mailbox.py", "phase_admission.py", "phase_policy.py",
                 "preflight.py", "relay.py", "handoff.py", "goal_continuation.py")
}


class Mailbox:
    """Publish durable request receipts, responses, and one optional service instance."""

    def __init__(self, controller):
        """Create the directory layout shared by local and DevSpace clients."""
        self.controller = controller
        self.root = controller.runtime / "mailbox"
        self.inbox = self.root / "inbox"
        self.outbox = self.root / "outbox"
        self.receipts = self.root / "receipts"
        for directory in (self.inbox, self.outbox, self.receipts):
            directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.request_lock = self.root / "requests.lock"
        self.service_lock = self.root / "service.lock"
        self.control_lock = self.root / "service-control.lock"
        self.service_file = self.root / "service.json"
        self.stop_file = self.root / "stop.json"
        self.processed = {}
        self.next_goal_poll = 0
        self.goal_error = None

    def handle(self, request):
        """Apply a request once and replay its durable response for identical contents."""
        try:
            if not isinstance(request, dict):
                raise ValueError("Mailbox request must be a JSON object")
            request_id = identifier(request.get("request_id"))
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}
        receipt = self.receipts / f"{request_id}.json"
        fingerprint = digest(request)
        with file_lock(self.request_lock, wait=True):
            if receipt.exists():
                previous = read_json(receipt)
                if previous["fingerprint"] != fingerprint:
                    return {"request_id": request_id, "ok": False,
                            "error": "Request ID was already used for different content"}
                if previous.get("response") is not None:
                    return previous["response"]
            else:
                # Reserve identity across a process death before or after dispatch.
                previous = {"fingerprint": fingerprint}
                if request.get("action") == "submit_after":
                    previous["registered_at"] = time.time()
                write_json(receipt, previous)
            try:
                handoff_keys = {"request_id", "action", "approval_sha256"}
                if request.get("action") == "submit_after" and set(request) in (handoff_keys, handoff_keys | {"goal_id"}):
                    content = submit_after(self.controller, request, previous.get("registered_at"))
                else:
                    content = self.dispatch(request, (request_id, fingerprint))
                response = {"request_id": request_id, "ok": True, **content}
            except Busy as exc:
                return {"request_id": request_id, "ok": False, "retryable": True, "error": str(exc)}
            except (ValueError, OSError, Blocked) as exc:
                response = {"request_id": request_id, "ok": False, "error": str(exc)}
            write_json(receipt, {**previous, "response": response})
            return response

    def dispatch(self, request, request_operation):
        """Invoke the selected controller operation after validating its exact fields."""
        action = request.get("action")
        common = {"request_id", "action"}
        admission = {}
        if action in ("submit", "resume") and "foreground_owner" in request:
            common.add("foreground_owner")
            admission["foreground_owner"] = identifier(request["foreground_owner"])
        if action == "submit" and request.keys() == common | {"contract"}:
            job_id = self.controller.submit(request["request_id"], request["contract"], **admission)
            return {"job_id": job_id}
        if action in ("status", "cancel", "resume") and request.keys() == common | {"job_id"}:
            job_id = identifier(request["job_id"])
            if action == "status":
                return {"job_id": job_id, "status": self.controller.status(job_id)}
            operation = self.controller.cancel if action == "cancel" else self.controller.resume
            return {"job_id": job_id, "status": operation(job_id, request_operation, **admission)}
        raise ValueError("Unknown action or unexpected request fields")

    def poll_goal(self):
        """Deliver the configured owner approval and reconcile only its interrupted job."""
        if time.monotonic() < self.next_goal_poll:
            return
        self.next_goal_poll = time.monotonic() + 3
        request = configured_request(self.controller.runtime)
        if request is None:
            return
        outgoing = self.outbox / (request["request_id"] + ".json")
        # The request receipt covers a crash between job creation and outbox publication.
        receipt = self.receipts / outgoing.name
        if not outgoing.exists() or not receipt.exists() or read_json(outgoing).get("retryable"):
            response = self.handle(request)
            if not outgoing.exists() or read_json(outgoing) != response:
                write_json(outgoing, response)
        else:
            response = read_json(outgoing)
        if response.get("ok"):
            self.controller.recover_successor(request)
            self.publish_settlement(response["job_id"])

    def poll(self):
        """Consume only requests paired with a .ready SHA-256 matching their exact bytes."""
        try:
            self.poll_goal()
        except Busy:
            pass
        except (OSError, ValueError, KeyError, Blocked) as exc:
            # An invalid owner policy must never interrupt a running unrelated job.
            if str(exc) != self.goal_error:
                logging.getLogger(__name__).error("Goal continuation: %s", exc)
                self.goal_error = str(exc)
        for marker in sorted(self.inbox.glob("*.ready")):
            request_id = marker.stem
            payload = self.inbox / f"{request_id}.json"
            outgoing = self.outbox / f"{request_id}.json"
            try:
                identifier(request_id)
                if marker.is_symlink() or payload.is_symlink() or marker.stat().st_size > 128:
                    continue
                fingerprint = marker.read_text(encoding="ascii").strip()
                if not re.fullmatch(r"[a-f0-9]{64}", fingerprint):
                    continue
                if self.processed.get(request_id) == fingerprint and outgoing.exists():
                    continue
                with payload.open("rb") as handle:
                    raw = handle.read(1024 * 1024 + 1)
                if len(raw) > 1024 * 1024 or hashlib.sha256(raw).hexdigest() != fingerprint:
                    continue
            except (ValueError, OSError):
                # Partial or republished files remain eligible for a later poll.
                continue
            try:
                request = json.loads(raw)
                if not isinstance(request, dict) or request.get("request_id") != request_id:
                    raise ValueError("Request ID must match its mailbox filename")
                response = self.handle(request)
            except (ValueError, OSError) as exc:
                response = {"request_id": request_id, "ok": False, "error": str(exc)}
            if response.get("retryable"):
                try:
                    if read_json(outgoing) == response:
                        continue
                except (OSError, ValueError):
                    pass
            write_json(outgoing, response)
            if not response.get("retryable"):
                self.processed[request_id] = fingerprint

    def publish_settlement(self, job_id):
        """Keep one restart-recoverable final receipt for jobs issued through submit_after."""
        status = self.controller.status(job_id)
        if "handoff" not in status or status["state"] not in {
                "ACCEPTED", "BLOCKED", "REPLAN", "FAILED", "CANCELLED", "CANCELED"}:
            return
        directory = self.root / "terminal_events"
        directory.mkdir(exist_ok=True, mode=0o700)
        notice = directory / (job_id + ".json")
        if not notice.exists():
            fields = ("job_id", "state", "reason", "created_at", "updated_at", "candidate_commit",
                      "candidate_tree", "attempts", "model_calls", "handoff", "predecessor_settlement")
            write_json(notice, {**{key: status.get(key) for key in fields},
                                "needs_project_review": True, "observed_at": time.time()})

    def service_status(self):
        """Report readiness only while the daemon's recorded process identity matches."""
        try:
            data = read_json(self.service_file)
        except FileNotFoundError:
            return {"running": False}
        running = data.get("ready", False) and matches_process(data.get("identity"))
        return {**data, "running": running}

    def serve(self, instance=None, requested_stop=None):
        """Poll without model calls while idle and reconcile interrupted jobs on restart."""
        instance = instance or uuid4().hex

        def should_stop():
            """Observe only a service stop addressed to this particular instance."""
            if requested_stop is not None and requested_stop():
                return True
            try:
                return read_json(self.stop_file)["instance"] == instance
            except FileNotFoundError:
                return False

        with file_lock(self.service_lock):
            data = {
                "instance": instance, "identity": process_identity(os.getpid()),
                "ready": True, "started_at": time.time(), "source_sha256": _SERVICE_SOURCE_SHA256,
            }
            write_json(self.service_file, data)
            try:
                for saved in self.controller.jobs.glob("job-*/status.json"):
                    if "handoff" in read_json(saved):
                        self.publish_settlement(saved.parent.name)
                while not should_stop():
                    self.poll()
                    for job_id in self.controller.schedulable():
                        if should_stop():
                            break
                        try:
                            self.controller.run(job_id, self.poll, should_stop)
                            self.publish_settlement(job_id)
                        except Busy:
                            break
                    time.sleep(0.2)
            finally:
                write_json(self.service_file, {**data, "ready": False, "stopped_at": time.time()})

    def start(self, wait_seconds=10):
        """Detach a service and return only after its own readiness marker is durable."""
        with file_lock(self.control_lock):
            existing = self.service_status()
            if existing["running"]:
                return existing
            instance = uuid4().hex
            repo = Path(__file__).resolve().parents[2]
            argv = (
                sys.executable, "-B", "-m", "scripts.dual_ai", "--runtime",
                str(self.controller.runtime), "serve", "--instance", instance,
            )
            with (self.root / "service.log").open("ab") as log:
                process = subprocess.Popen(
                    argv, cwd=repo, stdin=subprocess.DEVNULL, stdout=log,
                    stderr=subprocess.STDOUT, start_new_session=True,
                )
            deadline = time.monotonic() + wait_seconds
            while time.monotonic() < deadline:
                current = self.service_status()
                if current["running"]:
                    if current["instance"] == instance:
                        return current
                    write_json(self.stop_file, {"instance": instance})
                    return current
                if process.poll() is not None:
                    raise ValueError(f"Service exited before readiness; see {self.root / 'service.log'}")
                time.sleep(0.05)
            write_json(self.stop_file, {"instance": instance})
            raise ValueError(f"Timed out waiting for service readiness; see {self.root / 'service.log'}")

    def stop(self, wait_seconds=20):
        """Request cooperative shutdown and wait without signaling other processes."""
        with file_lock(self.control_lock):
            current = self.service_status()
            if not current["running"]:
                return current
            write_json(self.stop_file, {"instance": current["instance"], "requested_at": time.time()})
            deadline = time.monotonic() + wait_seconds
            while time.monotonic() < deadline:
                current = self.service_status()
                if not current["running"]:
                    return current
                time.sleep(0.05)
            raise ValueError("Service stop was requested but shutdown has not completed")
