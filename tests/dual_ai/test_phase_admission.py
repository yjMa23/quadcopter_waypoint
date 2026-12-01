"""Exercise the phase's dispatch ownership at controller and mailbox boundaries."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from scripts.dual_ai.contracts import digest
from scripts.dual_ai.controller import Controller, freeze_verification
from scripts.dual_ai.mailbox import Mailbox
from scripts.dual_ai.phase_admission import (
    claim_foreground, claim_phase, live_phase_child, register_intent, register_phase_child,
    release_foreground, release_phase,
)
from scripts.dual_ai.phase_policy import bind_intent
from scripts.dual_ai.relay import MARGIN
from scripts.dual_ai.state import Blocked, Busy, file_lock, matches_process, process_identity, read_json, write_json
from test_bridge import git
from test_phase_policy import phase_manifest


class AdmissionTest(unittest.TestCase):
    def setUp(self):
        fixture = tempfile.TemporaryDirectory()
        self.addCleanup(fixture.cleanup)
        self.root = Path(fixture.name)
        self.runtime = self.root / "runtime"
        self.controller = Controller(self.runtime)
        self.mailbox = Mailbox(self.controller)
        self.source = self.root / "source"
        self.source.mkdir()
        git(self.source, "init", "-q")
        (self.source / "answer.txt").write_text("old\n", encoding="utf-8")
        checker = self.source / "check.py"
        checker.write_text("assert True\n", encoding="utf-8")
        git(self.source, "add", ".")
        git(self.source, "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
            "commit", "-qm", "base")
        self.phase = phase_manifest(self.root)
        self.phase["deadline_unix"] = time.time() + 1200
        step = self.phase["transitions"]["repair"]
        step["verification_sha256"]["check.py"] = hashlib.sha256(checker.read_bytes()).hexdigest()
        self.contract = {**step["contract"], "repository": str(self.source),
                         "base_sha": git(self.source, "rev-parse", "HEAD")}
        self.anchor_job = self.controller.submit("accepted-fixture", self.contract)
        self.anchor = {
            "job_id": self.anchor_job, "candidate_commit": self.contract["base_sha"],
            "candidate_tree": git(self.source, "rev-parse", "HEAD^{tree}"),
        }
        self.set_status(self.anchor_job, state="ACCEPTED", **self.anchor)
        self.phase["anchor"] = self.anchor
        self.phase_dir = self.runtime / "phases" / self.phase["phase_id"]

    def stop_phase(self):
        write_json(self.phase_dir / "state.json", {
            "phase_id": self.phase["phase_id"], "phase_digest": digest(self.phase), "state": "STOPPED",
        })

    def set_status(self, target, **changes):
        status = self.controller.job_path(target) / "status.json"
        write_json(status, {**read_json(status), **changes})

    def race(self, first, second):
        barrier = threading.Barrier(2)

        def acquire(action):
            barrier.wait(timeout=3)
            try:
                action()
            except Busy:
                return False
            return True

        with ThreadPoolExecutor(max_workers=2) as pool:
            a = pool.submit(acquire, first)
            b = pool.submit(acquire, second)
            return a.result(timeout=10), b.result(timeout=10)

    def test_active_phase_rejects_unregistered_submit_and_resume(self):
        job_id = self.controller.submit("old", self.contract)
        self.set_status(job_id, state="BLOCKED_ISOLATION")
        claim_phase(self.runtime, self.phase)
        with self.assertRaises(Busy):
            self.controller.submit("foreign", self.contract)
        with self.assertRaises(Busy):
            self.controller.resume(job_id)
        self.assertEqual(self.controller.submit("old", self.contract), job_id)
        self.assertEqual(self.controller.status(job_id)["state"], "BLOCKED_ISOLATION")
        self.assertEqual(len(list(self.controller.jobs.glob("*/status.json"))), 2)

    def clone_anchor(self):
        anchor = self.controller.job_path(self.anchor_job)
        git(self.source, "clone", "--quiet", "--separate-git-dir",
            str(anchor / "git"), str(self.source), str(anchor / "candidate"))
        return anchor / "candidate"

    def test_exact_intent_queues_once_and_is_required_for_resume(self):
        claim_phase(self.runtime, self.phase)
        proposal = {
            "action": "SUBMIT", "transition_key": "repair", "evidence_ids": ["checked"],
            "reason": "Use the registered repair.",
        }
        self.clone_anchor()
        bound = bind_intent(self.phase, {"action_id": "repair-0"}, proposal,
                            self.controller.status(self.anchor_job))
        request, intent = bound["request"], bound["intent"]
        register_intent(self.runtime, self.phase["phase_id"], intent)
        with self.assertRaises(Busy):
            self.controller.submit(request["request_id"], {**request["contract"], "objective": "Different"})
        job_id = self.controller.submit(request["request_id"], request["contract"])
        self.assertEqual(job_id, intent["job_id"])
        self.assertEqual(self.controller.submit(request["request_id"], request["contract"]), job_id)
        self.set_status(job_id, state="INTERRUPTED", model_calls=2, attempts=1)
        resumed = self.controller.resume(job_id)
        self.assertEqual((resumed["state"], resumed["model_calls"], resumed["attempts"]), ("QUEUED", 2, 1))
        self.assertEqual(resumed["deadline"], self.controller.status(job_id)["deadline"])
        self.stop_phase()
        with self.assertRaises(Busy):
            release_phase(self.runtime, self.phase["phase_id"])
        self.set_status(job_id, state="CANCELLED")
        release_phase(self.runtime, self.phase["phase_id"])
        self.assertFalse((self.runtime / "active_phase.json").exists())
        self.assertEqual(read_json(self.runtime / "last_phase.json")["phase_id"], self.phase["phase_id"])
        self.assertTrue(list((self.phase_dir / "intents").glob("*.json")))

    def register_external_verifier(self, source):
        checker = self.root / "external_check.py"
        checker.write_text(source, encoding="utf-8")
        recipe = self.phase["transitions"]["repair"]
        recipe["contract"]["checks"] = [[sys.executable, "-B", str(checker)]]
        recipe["contract"]["verification_inputs"] = [str(checker)]
        recipe["verification_sha256"] = {str(checker): hashlib.sha256(checker.read_bytes()).hexdigest()}
        claim_phase(self.runtime, self.phase)
        self.clone_anchor()
        proposal = {"action": "SUBMIT", "transition_key": "repair", "evidence_ids": ["checked"],
                    "reason": "Use the registered repair."}
        bound = bind_intent(self.phase, {"action_id": "external-check"}, proposal,
                            self.controller.status(self.anchor_job))
        register_intent(self.runtime, self.phase["phase_id"], bound["intent"])
        return checker, bound

    def assert_unqueued(self, bound):
        job_path = self.controller.job_path(bound["intent"]["job_id"])
        self.assertFalse((job_path / "status.json").exists())
        self.assertEqual(self.controller.schedulable(), [])

    def test_registered_direct_submit_rejects_dirty_accepted_predecessor(self):
        _, bound = self.register_external_verifier("assert True\n")
        request = bound["request"]
        candidate = Path(request["contract"]["repository"])
        (candidate / "untracked.txt").write_text("unreviewed\n", encoding="utf-8")
        with self.assertRaisesRegex(Blocked, "worktree"):
            self.controller.submit(request["request_id"], request["contract"])
        self.assert_unqueued(bound)

    def test_registered_direct_submit_respects_exact_relay_margin(self):
        _, bound = self.register_external_verifier("assert True\n")
        request = bound["request"]
        boundary = self.phase["deadline_unix"] - request["contract"]["timeout_seconds"] - MARGIN
        with patch("scripts.dual_ai.phase_admission.time.time", return_value=boundary + 0.25):
            with self.assertRaisesRegex(Blocked, "Insufficient phase deadline"):
                self.controller.submit(request["request_id"], request["contract"])
        self.assert_unqueued(bound)
        with patch("scripts.dual_ai.phase_admission.time.time", return_value=boundary):
            job_id = self.controller.submit(request["request_id"], request["contract"])
        self.assertEqual(self.controller.status(job_id)["state"], "QUEUED")

    def test_registered_direct_submit_rejects_changed_verifier_pin(self):
        checker, bound = self.register_external_verifier("assert True\n")
        checker.write_text("assert 1\n", encoding="utf-8")
        request = bound["request"]
        with self.assertRaisesRegex(Blocked, "pins"):
            self.controller.submit(request["request_id"], request["contract"])
        self.assert_unqueued(bound)

    def test_registered_mailbox_submit_preflights_pinned_snapshot(self):
        _, bound = self.register_external_verifier(
            "import tempfile\nwith tempfile.TemporaryDirectory(): pass\n")
        response = self.mailbox.handle(bound["request"])
        self.assertFalse(response["ok"], response)
        self.assertIn("OWNER_FILESYSTEM_REQUIRED", response["error"])
        self.assert_unqueued(bound)

    def test_registered_mailbox_submit_rejects_drift_while_freezing(self):
        checker, bound = self.register_external_verifier("assert True\n")

        def drift_while_freezing(directory, contract, runner):
            checker.write_text("assert 1\n", encoding="utf-8")
            return freeze_verification(directory, contract, runner)

        with patch("scripts.dual_ai.controller.freeze_verification", side_effect=drift_while_freezing):
            response = self.mailbox.handle(bound["request"])
        self.assertFalse(response["ok"], response)
        self.assertIn("pins", response["error"])
        self.assert_unqueued(bound)

    def test_registered_submit_preflights_frozen_bytes_even_after_source_changes(self):
        checker, bound = self.register_external_verifier("assert True\n")

        def change_original_after_freeze(directory, contract, runner):
            frozen_digest = freeze_verification(directory, contract, runner)
            checker.write_text("import tempfile\ntempfile.TemporaryDirectory()\n", encoding="utf-8")
            return frozen_digest

        with patch("scripts.dual_ai.controller.freeze_verification", side_effect=change_original_after_freeze):
            response = self.mailbox.handle(bound["request"])
        self.assertTrue(response["ok"], response)
        self.assertEqual(self.controller.status(response["job_id"])["state"], "QUEUED")

    def test_terminal_release_recovers_from_missing_or_changed_manifest(self):
        for phase_id, corrupt in (
                ("removed", lambda path: path.unlink()),
                ("changed", lambda path: write_json(path, {"goal": "replacement"}))):
            with self.subTest(phase_id=phase_id):
                phase = {**self.phase, "phase_id": phase_id}
                active = claim_phase(self.runtime, phase)
                canonical = Path(active["manifest_path"])
                corrupt(canonical)
                terminal = {"phase_id": phase_id, "phase_digest": digest(phase), "state": "BLOCKED"}
                write_json(Path(active["state_path"]), terminal)
                with self.assertRaises(Busy):
                    release_phase(self.runtime, "sibling")
                self.assertEqual(read_json(self.runtime / "active_phase.json"), active)
                result = release_phase(self.runtime, phase_id)
                self.assertEqual(result["phase_digest"], terminal["phase_digest"])
                self.assertEqual(result["state"], "BLOCKED")
                self.assertFalse((self.runtime / "active_phase.json").exists())

    def test_terminal_phase_refuses_delayed_registered_submit(self):
        claim_phase(self.runtime, self.phase)
        self.clone_anchor()
        proposal = {"action": "SUBMIT", "transition_key": "repair", "evidence_ids": ["checked"],
                    "reason": "Use the registered repair."}
        bound = bind_intent(self.phase, {"action_id": "pending"}, proposal,
                            self.controller.status(self.anchor_job))
        register_intent(self.runtime, self.phase["phase_id"], bound["intent"])
        request = bound["request"]
        self.stop_phase()
        with self.assertRaises(Blocked):
            self.controller.submit(request["request_id"], request["contract"])
        release_phase(self.runtime, self.phase["phase_id"])
        with self.assertRaises(Blocked):
            self.controller.submit(request["request_id"], request["contract"])
        self.assertFalse((self.controller.job_path(bound["intent"]["job_id"]) / "status.json").exists())

    def test_claim_race_with_queued_job(self):
        a, b = self.race(lambda: claim_phase(self.runtime, self.phase),
                         lambda: self.controller.submit("competing", self.contract))
        self.assertNotEqual(a, b)
        self.assertEqual((self.runtime / "active_phase.json").exists(), a)
        self.assertEqual(len(self.controller.schedulable()), int(b))

    def test_foreground_lease_race(self):
        owner = "interactive"
        a, b = self.race(lambda: claim_phase(self.runtime, self.phase),
                         lambda: claim_foreground(self.runtime, owner, time.time() + 60))
        self.assertNotEqual(a, b)
        if b:
            with self.assertRaises(Busy):
                claim_phase(self.runtime, self.phase)
            release_foreground(self.runtime, owner)
            claim_phase(self.runtime, self.phase)

    def test_foreground_lease_serializes_with_queued_submit(self):
        a, b = self.race(lambda: claim_foreground(self.runtime, "interactive", time.time() + 60),
                         lambda: self.controller.submit("competing", self.contract))
        self.assertNotEqual(a, b)
        self.assertEqual(len(self.controller.schedulable()), int(b))

    def test_foreground_requires_matching_owner_until_expiry(self):
        old = self.controller.submit("old", self.contract)
        self.set_status(old, state="BLOCKED_ISOLATION")
        owner = "interactive"
        expiry = time.time() + 60
        claim_foreground(self.runtime, owner, expiry)
        submit = {"request_id": "mail-submit", "action": "submit", "contract": self.contract,
                  "foreground_owner": owner}
        resume = {"request_id": "mail-resume", "action": "resume", "job_id": old}
        self.assertTrue(self.mailbox.handle(resume)["retryable"])
        for supplied in (None, "other-owner"):
            with self.subTest(supplied=supplied), self.assertRaises(Busy):
                self.controller.submit("foreign", self.contract, foreground_owner=supplied)
        self.assertEqual(self.controller.schedulable(), [])
        submitted = self.mailbox.handle(submit)
        self.assertTrue(submitted["ok"], submitted)
        self.assertEqual(self.mailbox.handle(submit), submitted)
        resumed = self.mailbox.handle({**resume, "request_id": "owned-resume", "foreground_owner": owner})
        self.assertTrue(resumed["ok"], resumed)
        with patch("scripts.dual_ai.phase_admission.time.time", return_value=expiry + 1):
            self.assertTrue(self.mailbox.handle(resume)["ok"])
            self.controller.submit("ordinary-after-expiry", self.contract)

    def test_legacy_control_mode_lease_and_mission_bound_activation(self):
        control = Path(self.phase["control_path"])
        write_json(control, {"mode": "paused"})
        with self.assertRaises(Busy):
            claim_phase(self.runtime, self.phase)
        expires = datetime.fromtimestamp(time.time() + 60, timezone.utc).isoformat()
        write_json(control, {"mode": "active", "foreground_coordinator": {
            "active": True, "lease_expires_at": expires,
        }})
        with self.assertRaises(Busy):
            claim_phase(self.runtime, self.phase)
        write_json(control, {"mode": "active"})
        Path(self.phase["mission"]["path"]).write_text("changed", encoding="utf-8")
        with self.assertRaises(ValueError):
            claim_phase(self.runtime, self.phase)

    def test_transient_busy_keeps_fingerprint_and_same_request_retries(self):
        job_id = self.controller.submit("resumable", self.contract)
        self.set_status(job_id, state="INTERRUPTED")
        request = {"request_id": "retry-resume", "action": "resume", "job_id": job_id}
        with file_lock(self.controller.lock):
            self.publish(request)
            self.mailbox.poll()
            outgoing = self.mailbox.outbox / "retry-resume.json"
            self.assertTrue(read_json(outgoing)["retryable"])
            receipt = self.mailbox.receipts / "retry-resume.json"
            self.assertNotIn("response", read_json(receipt))
            altered = self.mailbox.handle({**request, "job_id": self.anchor_job})
            self.assertFalse(altered["ok"])
            self.assertFalse(altered.get("retryable", False))
        self.mailbox.poll()
        self.assertTrue(read_json(outgoing)["ok"])
        self.assertEqual(self.controller.status(job_id)["state"], "QUEUED")

    def test_service_ready_attests_source_from_import_time(self):
        """Verify import-time hashes include all modules that admit scoped successors."""
        source = Path(__file__).resolve().parents[2] / "scripts" / "dual_ai"
        package = self.root / "copied-source" / "scripts" / "dual_ai"
        shutil.copytree(source, package)
        names = ("controller.py", "mailbox.py", "phase_admission.py", "phase_policy.py",
                 "preflight.py", "relay.py", "handoff.py", "goal_continuation.py")
        expected = {name: hashlib.sha256((package / name).read_bytes()).hexdigest() for name in names}
        script = (
            "import json, sys; from pathlib import Path; "
            "from scripts.dual_ai.controller import Controller; "
            "from scripts.dual_ai.mailbox import Mailbox; "
            "edited = Path('scripts/dual_ai/phase_policy.py'); "
            "edited.write_bytes(edited.read_bytes() + b'\\n# later source edit\\n'); "
            "mailbox = Mailbox(Controller(sys.argv[1])); "
            "mailbox.serve('fixture', lambda: print(json.dumps(mailbox.service_status())) or True)"
        )
        response = subprocess.check_output(
            (sys.executable, "-B", "-c", script, str(self.runtime)), cwd=package.parents[1], text=True,
        )
        ready = json.loads(response)
        self.assertTrue(ready["running"])
        self.assertEqual(ready["source_sha256"], expected)
        saved = read_json(self.mailbox.service_file)
        self.assertFalse(saved["ready"])
        self.assertEqual(saved["source_sha256"], expected)

    def publish(self, request):
        write_json(self.mailbox.inbox / f"{request['request_id']}.json", request)
        payload = self.mailbox.inbox / f"{request['request_id']}.json"
        marker = payload.with_suffix(".ready")
        marker.write_text(hashlib.sha256(payload.read_bytes()).hexdigest(), encoding="ascii")

    def test_parent_exit_keeps_live_phase_child_blocking(self):
        claim_phase(self.runtime, self.phase)
        launch = (
            "import subprocess, sys; "
            "child = subprocess.Popen([sys.executable, '-B', '-c', 'import time; time.sleep(30)'], "
            "start_new_session=True, stdout=subprocess.DEVNULL); "
            "print(child.pid, flush=True); sys.stdin.buffer.read(1)"
        )
        with subprocess.Popen([sys.executable, "-B", "-c", launch], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE) as parent:
            pid = int(parent.stdout.readline())
            identity = process_identity(pid)
            self.addCleanup(self.stop_fixture_process, identity)
            with file_lock(self.controller.lock):
                register_phase_child(self.runtime, self.phase["phase_id"], {**identity, "token": "fixture"})
            parent.communicate(b"x", timeout=3)
        self.assertEqual(live_phase_child(self.runtime), "phase-pilot")
        self.assertEqual(self.controller.live_orphan(), "phase-pilot")
        self.stop_phase()
        with self.assertRaises(Busy):
            release_phase(self.runtime, self.phase["phase_id"])
        # Simulate PID reuse by preserving the PID while replacing start-time ownership.
        child_record = self.phase_dir / "active_child.json"
        write_json(child_record, {**read_json(child_record),
                                 "child": {**identity, "token": "fixture", "start_time": -1}})
        self.assertIsNone(self.controller.live_orphan())

    def stop_fixture_process(self, identity):
        if matches_process(identity):
            os.kill(identity["pid"], 15)
