"""Exercise the controller with real repositories and deterministic fake roles."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from scripts.dual_ai.backend import NativeBackend
from scripts.dual_ai.controller import Controller
from scripts.dual_ai.mailbox import Mailbox
from scripts.dual_ai.state import process_identity


def git(cwd, *args):
    """Run Git against a disposable fixture."""
    return subprocess.check_output(("git", "-C", str(cwd), *args), text=True).strip()


class FixtureBackend:
    """Provide deterministic model output and execute real fixture checks."""

    def __init__(self, edits=(), decisions=("ACCEPT",), worker_wait=False):
        """Configure cumulative worker edits, review decisions and an optional slow run."""
        self.edits = iter(edits)
        self.decisions = iter(decisions)
        self.worker_wait = worker_wait
        self.roles = []
        self.review_inputs = []
        self.workers = []

    def prepare(self, candidate, snapshot, protected, run):
        """Allow fake-backend tests without asserting native isolation."""

    def model(self, role, cwd, prompt, record, run):
        """Emit a fixture response and perform the model's file edits."""
        self.roles.append(role)
        if role == "planner":
            return {"steps": ["Make the fixture's frozen check pass."]}
        if role == "worker":
            self.workers.append(cwd)
            for path, value in next(self.edits, {}).items():
                target = cwd / path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(value, encoding="utf-8")
            if self.worker_wait:
                run(
                    (sys.executable, "-c",
                     "from pathlib import Path; Path('.process-started').touch(); "
                     "import time; time.sleep(30)"),
                    cwd, record / "slow",
                )
            return {"summary": "Fixture worker completed."}
        self.review_inputs.append(prompt)
        return {"decision": next(self.decisions), "feedback": "Fixture review."}

    def check(self, argv, cwd, record, run):
        """Run the frozen verification command against the provided snapshot."""
        return run(argv, cwd, record)


class BridgeTest(unittest.TestCase):
    """Check the observable job, repository, mailbox and process behavior."""

    def setUp(self):
        """Create a clean source checkout and an isolated controller runtime."""
        fixture = tempfile.TemporaryDirectory()
        self.addCleanup(fixture.cleanup)
        self.root = Path(fixture.name)
        self.src = self.root / "source"
        self.src.mkdir()
        git(self.src, "init", "-q")
        (self.src / "answer.txt").write_text("wrong\n", encoding="utf-8")
        (self.src / "notes.txt").write_text("keep\n", encoding="utf-8")
        (self.src / "check.py").write_text(
            "from pathlib import Path\n"
            "assert Path('answer.txt').read_text() == 'right\\n'\n",
            encoding="utf-8",
        )
        git(self.src, "add", ".")
        git(self.src, "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
            "commit", "-qm", "base")
        self.base = git(self.src, "rev-parse", "HEAD")
        self.runtime = self.root / "runtime"
        self.contract = {
            "objective": "Repair the fixture answer.",
            "repository": str(self.src),
            "base_sha": self.base,
            "allowed_paths": ["answer.txt", "extra/"],
            "checks": [[sys.executable, "-B", "check.py"]],
            "verification_inputs": ["check.py"],
        }

    def setup_job(self, backend, **changes):
        """Submit one fixture contract and return its controller, mailbox and job ID."""
        controller = Controller(self.runtime, backend)
        mailbox = Mailbox(controller)
        request = {
            "request_id": "request-1",
            "action": "submit",
            "contract": {**self.contract, **changes},
        }
        response = mailbox.handle(request)
        self.assertTrue(response["ok"], response)
        return controller, mailbox, response["job_id"]

    def publish(self, request):
        """Write complete fixture mailbox payload bytes followed by their publication hash."""
        incoming = self.runtime / "mailbox" / "inbox" / (request["request_id"] + ".json")
        payload = json.dumps(request).encode("utf-8")
        incoming.write_bytes(payload)
        incoming.with_suffix(".ready").write_text(hashlib.sha256(payload).hexdigest(), encoding="ascii")

    def test_mailbox_waits_for_matching_publication_marker(self):
        """Catch a silently consumed partially written or changed mailbox request."""
        controller = Controller(self.runtime, FixtureBackend())
        mailbox = Mailbox(controller)
        request = {"request_id": "first", "action": "submit", "contract": self.contract}
        incoming = self.runtime / "mailbox" / "inbox" / "first.json"
        outgoing = self.runtime / "mailbox" / "outbox" / "first.json"
        incoming.write_text(json.dumps(request), encoding="utf-8")
        mailbox.poll()
        self.assertFalse(outgoing.exists())
        incoming.with_suffix(".ready").write_text("0" * 64, encoding="ascii")
        mailbox.poll()
        self.assertFalse(outgoing.exists())
        self.publish(request)
        mailbox.poll()
        self.assertTrue(json.loads(outgoing.read_text(encoding="utf-8"))["ok"])

    def test_mailbox_replays_lost_response_and_rejects_conflicting_request(self):
        """Catch duplicate launches or changed contracts after an outbox reply is lost."""
        backend = FixtureBackend([{"answer.txt": "right\n"}])
        controller = Controller(self.runtime, backend)
        mailbox = Mailbox(controller)
        request = {"request_id": "same", "action": "submit", "contract": self.contract}
        outgoing = self.runtime / "mailbox" / "outbox" / "same.json"
        self.publish(request)
        mailbox.poll()
        first = json.loads(outgoing.read_text(encoding="utf-8"))
        controller.run(first["job_id"])
        outgoing.unlink()
        Mailbox(Controller(self.runtime, backend)).poll()
        self.assertEqual(json.loads(outgoing.read_text(encoding="utf-8")), first)
        controller.run(first["job_id"])
        conflict = mailbox.handle({**request, "contract": {**self.contract, "max_attempts": 8}})
        self.assertFalse(conflict["ok"])
        self.assertEqual(backend.roles, ["planner", "worker", "reviewer"])

    def test_acceptance_is_bound_to_controller_commit_and_source_is_unchanged(self):
        """Catch result provenance that points at tested content in the original checkout."""
        backend = FixtureBackend([{"answer.txt": "right\n"}])
        controller, _, job_id = self.setup_job(backend)
        status = controller.run(job_id)
        self.assertEqual(status["state"], "ACCEPTED")
        self.assertEqual(git(self.src, "rev-parse", "HEAD"), self.base)
        self.assertEqual(git(self.src, "status", "--porcelain"), "")
        self.assertEqual((self.src / "answer.txt").read_text(), "wrong\n")
        candidate = backend.workers[0]
        self.assertNotEqual(candidate, self.src)
        self.assertEqual(git(candidate, "rev-parse", "HEAD"), status["candidate_commit"])
        self.assertEqual(git(candidate, "rev-parse", "HEAD^{tree}"), status["candidate_tree"])
        self.assertEqual(git(candidate, "log", "-1", "--format=%an"), "Dual AI Controller")
        result = status["verification"][0]
        self.assertEqual(result["candidate_commit"], status["candidate_commit"])
        self.assertEqual(result["candidate_tree"], status["candidate_tree"])
        self.assertEqual(result["returncode"], 0)

    def test_submit_receipt_survives_postcommit_audit_failure(self):
        controller = Controller(self.runtime, FixtureBackend())
        mailbox = Mailbox(controller)
        request = {"action": "submit", "request_id": "lost-submit-event", "contract": self.contract}
        with self.assertLogs("scripts.dual_ai.controller", level="WARNING"), patch(
                "scripts.dual_ai.controller.append_event", side_effect=OSError("audit disk full")):
            response = mailbox.handle(request)
        self.assertTrue(response["ok"], response)
        self.assertEqual(controller.status(response["job_id"])["state"], "QUEUED")
        self.assertEqual(mailbox.handle(request), response)

    def test_resume_receipt_survives_postcommit_audit_failure(self):
        controller, mailbox, job_id = self.setup_job(FixtureBackend())
        status_path = controller.job_path(job_id) / "status.json"
        status_path.write_text(json.dumps({**controller.status(job_id), "state": "INTERRUPTED"}),
                               encoding="utf-8")
        request = {"action": "resume", "request_id": "lost-resume-event", "job_id": job_id}
        with self.assertLogs("scripts.dual_ai.controller", level="WARNING"), patch(
                "scripts.dual_ai.controller.append_event", side_effect=OSError("audit disk full")):
            response = mailbox.handle(request)
        self.assertTrue(response["ok"], response)
        self.assertEqual(response["status"]["state"], "QUEUED")
        self.assertEqual(controller.status(job_id)["state"], "QUEUED")
        self.assertEqual(mailbox.handle(request), response)

    def test_accepted_status_survives_postcommit_audit_failure(self):
        controller, _, job_id = self.setup_job(FixtureBackend([{"answer.txt": "right\n"}]))
        from scripts.dual_ai.state import append_event

        def fail_on_acceptance(path, event, **changes):
            if event == "accepted":
                raise OSError("audit disk full")
            append_event(path, event, **changes)

        with self.assertLogs("scripts.dual_ai.controller", level="WARNING"), patch(
                "scripts.dual_ai.controller.append_event", side_effect=fail_on_acceptance):
            result = controller.run(job_id)
        self.assertEqual(result["state"], "ACCEPTED")
        self.assertEqual(controller.status(job_id), result)

    def test_accept_cannot_override_failed_independent_check(self):
        """Catch any reviewer ACCEPT that ignores failed frozen verification."""
        backend = FixtureBackend([{"answer.txt": "still wrong\n"}])
        controller, _, job_id = self.setup_job(backend)
        status = controller.run(job_id)
        self.assertEqual(status["state"], "BLOCKED")
        self.assertEqual(backend.roles, ["planner", "worker", "reviewer"])
        self.assertEqual(status["review"]["decision"], "ACCEPT")
        self.assertNotEqual(status["verification"][0]["returncode"], 0)

    def test_candidate_change_outside_allowlist_blocks_before_acceptance(self):
        """Catch unfrozen path changes hidden among allowed edits."""
        backend = FixtureBackend([{"answer.txt": "right\n", "notes.txt": "changed"}])
        controller, _, job_id = self.setup_job(backend)
        status = controller.run(job_id)
        self.assertEqual(status["state"], "BLOCKED")
        self.assertIn("notes.txt", status["reason"])
        self.assertEqual(backend.roles, ["planner", "worker"])
        self.assertEqual(git(backend.workers[0], "rev-parse", "HEAD"), self.base)

    def test_scoped_worker_can_correct_generated_bytecode_within_its_budget(self):
        """Exercise the exact disallowed pycache failure while preserving source and review."""
        cache = "__pycache__/answer.cpython-310.pyc"

        class FixBytecode(FixtureBackend):
            """Remove the fixture cache only when the controller returns precise feedback."""

            def model(self, role, cwd, prompt, record, run):
                """Apply a first edit and clear the named cache during the second worker call."""
                if role == "worker" and self.workers:
                    if cache not in prompt["revision_feedback"]["feedback"]:
                        raise AssertionError("Missing bytecode correction evidence")
                    (cwd / cache).unlink()
                return super().model(role, cwd, prompt, record, run)

        backend = FixBytecode([{"answer.txt": "right\n", cache: "generated"}])
        controller, _, job_id = self.setup_job(backend)
        path = controller.job_path(job_id) / "status.json"
        status = json.loads(path.read_text())
        status["handoff"] = {"goal_id": "fixture-goal"}
        path.write_text(json.dumps(status))
        result = controller.run(job_id)
        self.assertEqual(result["state"], "ACCEPTED")
        self.assertEqual((result["attempts"], result["model_calls"]), (2, 4))
        self.assertEqual(result["deadline"], status["deadline"])
        self.assertEqual(result["changed_paths"], ["answer.txt"])

    def test_candidate_rejects_worker_commits(self):
        """Catch worker advancement of the controller's expected parent."""
        class CommitBackend(FixtureBackend):
            """Act as a worker that attempts to create its own commit."""

            def model(self, role, cwd, prompt, record, run):
                """Create an unapproved Git commit after a regular worker edit."""
                response = super().model(role, cwd, prompt, record, run)
                if role == "worker":
                    git(cwd, "add", "answer.txt")
                    git(cwd, "-c", "user.name=Worker", "-c", "user.email=worker@example.invalid",
                        "commit", "-qm", "worker commit")
                return response

        backend = CommitBackend([{"answer.txt": "right\n"}])
        controller, _, job_id = self.setup_job(backend)
        self.assertEqual(controller.run(job_id)["state"], "BLOCKED")
        self.assertEqual(backend.roles, ["planner", "worker"])

    def test_contract_tampering_stops_the_job(self):
        """Catch changes to the persisted normalized contract after submission."""
        backend = FixtureBackend()
        controller, _, job_id = self.setup_job(backend)
        path = self.runtime / "jobs" / job_id / "contract.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        data["max_attempts"] = 100
        path.write_text(json.dumps(data), encoding="utf-8")
        status = controller.run(job_id)
        self.assertEqual(status["state"], "BLOCKED")
        self.assertIn("contract", status["reason"].lower())
        self.assertEqual(backend.roles, [])

    def test_revisions_reuse_candidate_and_obey_job_wide_budgets(self):
        """Catch reset of cumulative edits, deadline, attempts or model calls on revise."""
        backend = FixtureBackend(
            [{"answer.txt": "right\n"}, {"extra/evidence.txt": "also changed"}],
            ["REVISE", "REVISE"],
        )
        controller, _, job_id = self.setup_job(backend, max_attempts=3, max_model_calls=5)
        deadline = controller.status(job_id)["deadline"]
        status = controller.run(job_id)
        self.assertEqual(status["state"], "BLOCKED")
        self.assertEqual(status["attempts"], 2)
        self.assertEqual(status["model_calls"], 5)
        self.assertEqual(status["deadline"], deadline)
        self.assertEqual(backend.roles, ["planner", "worker", "reviewer", "worker", "reviewer"])
        self.assertEqual(git(backend.workers[1], "show", "HEAD:answer.txt"), "right")
        self.assertEqual(git(backend.workers[1], "show", "HEAD:extra/evidence.txt"), "also changed")

    def test_attempt_cap_stops_revision_before_another_worker(self):
        """Catch a worker launch after all execution attempts have been used."""
        backend = FixtureBackend([{"answer.txt": "right\n"}], ["REVISE"])
        controller, _, job_id = self.setup_job(backend, max_attempts=1)
        status = controller.run(job_id)
        self.assertEqual(status["state"], "BLOCKED")
        self.assertEqual(status["attempts"], 1)
        self.assertEqual(status["model_calls"], 3)
        self.assertEqual(backend.roles, ["planner", "worker", "reviewer"])

    def test_deadline_terminates_owned_process(self):
        """Catch a model process surviving the job's wall-time deadline."""
        backend = FixtureBackend([{}], worker_wait=True)
        controller, _, job_id = self.setup_job(backend, timeout_seconds=2)
        start = time.monotonic()
        status = controller.run(job_id)
        self.assertLess(time.monotonic() - start, 8)
        self.assertEqual(status["state"], "BLOCKED")
        self.assertIn("deadline", status["reason"].lower())
        self.assertIsNone(status["active_child"])
        self.assertEqual(status["model_calls"], 2)

    def test_mailbox_cancel_stops_active_process(self):
        """Catch a mailbox cancellation that leaves a worker running."""
        backend = FixtureBackend([{}], worker_wait=True)
        controller, mailbox, job_id = self.setup_job(backend, timeout_seconds=30)
        result = []
        thread = threading.Thread(target=lambda: result.append(controller.run(job_id, mailbox.poll)))
        thread.start()
        try:
            end = time.monotonic() + 5
            while controller.status(job_id)["active_child"] is None and time.monotonic() < end:
                time.sleep(0.02)
            self.assertIsNotNone(controller.status(job_id)["active_child"])
            request = {"request_id": "please-stop", "action": "cancel", "job_id": job_id}
            self.publish(request)
            thread.join(5)
            self.assertFalse(thread.is_alive())
            self.assertEqual(result[0]["state"], "CANCELLED")
            self.assertIsNone(result[0]["active_child"])
        finally:
            if thread.is_alive():
                controller.cancel(job_id)
                thread.join(5)

    def test_restart_preserves_limits_and_refuses_matching_live_identity(self):
        """Catch a restarted controller relaunching or signaling a live identity."""
        backend = FixtureBackend([{"answer.txt": "right\n"}])
        controller, _, job_id = self.setup_job(backend)
        status_file = self.runtime / "jobs" / job_id / "status.json"
        status = controller.status(job_id)
        deadline = status["deadline"]
        current = process_identity(os.getpid())
        self.assertIsNotNone(current)
        status.update(state="EXECUTING", attempts=1, model_calls=2, active_child=current)
        status_file.write_text(json.dumps(status), encoding="utf-8")
        restarted = Controller(self.runtime, backend)
        recovered = restarted.run(job_id)
        self.assertEqual(recovered["state"], "INTERRUPTED")
        self.assertEqual(recovered["active_child"], current)
        with self.assertRaises(ValueError):
            restarted.resume(job_id)
        self.assertEqual(backend.roles, [])
        stale = {**current, "start_time": current["start_time"] - 1}
        recovered["active_child"] = stale
        status_file.write_text(json.dumps(recovered), encoding="utf-8")
        queued = restarted.resume(job_id)
        self.assertEqual(queued["attempts"], 1)
        self.assertEqual(queued["model_calls"], 2)
        self.assertEqual(queued["deadline"], deadline)
        outcome = restarted.run(job_id)
        self.assertEqual(outcome["state"], "ACCEPTED")
        self.assertEqual(outcome["attempts"], 2)
        self.assertEqual(outcome["model_calls"], 5)

    def test_missing_native_executable_blocks_before_model_calls(self):
        """Catch accidental role launch when Codex is unavailable."""
        controller, _, job_id = self.setup_job(NativeBackend(executable="/no-codex"))
        status = controller.run(job_id)
        self.assertEqual(status["state"], "BLOCKED_ISOLATION")
        self.assertIn("executable is unavailable", status["reason"])
        self.assertEqual(status["model_calls"], 0)

    def test_shared_tmp_storage_blocks_before_model_calls(self):
        """Catch a native authority path rooted in a shared temporary directory."""
        controller, _, job_id = self.setup_job(NativeBackend(executable=sys.executable))
        status = controller.run(job_id)
        self.assertEqual(status["state"], "BLOCKED_ISOLATION")
        self.assertIn("outside shared temporary roots", status["reason"])
        self.assertEqual(status["model_calls"], 0)

    def test_manifest_rejects_overlap_but_allows_neighboring_implementation_file(self):
        """Catch trusted verifier inputs that the worker may edit in a shared directory."""
        (self.src / "feature").mkdir()
        (self.src / "feature" / "app.txt").write_text("wrong")
        (self.src / "feature" / "expected.txt").write_text("right")
        (self.src / "feature" / "validate.py").write_text(
            "from pathlib import Path\n"
            "assert Path('feature/app.txt').read_text() == "
            "Path(__file__).with_name('expected.txt').read_text()\n"
        )
        git(self.src, "add", ".")
        git(self.src, "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
            "commit", "-qm", "shared directory")
        contract = {
            **self.contract, "base_sha": git(self.src, "rev-parse", "HEAD"),
            "checks": [[sys.executable, "-B", "feature/validate.py"]],
            "verification_inputs": ["feature/validate.py", "feature/expected.txt"],
        }
        backend = FixtureBackend([{"feature/app.txt": "right"}])
        controller = Controller(self.runtime, backend)
        mailbox = Mailbox(controller)
        rejected = mailbox.handle({
            "request_id": "overlap", "action": "submit",
            "contract": {**contract, "allowed_paths": ["feature/"]},
        })
        self.assertFalse(rejected["ok"])
        self.assertIn("overlaps", rejected["error"])
        self.assertEqual(backend.roles, [])
        accepted = mailbox.handle({
            "request_id": "neighbors", "action": "submit",
            "contract": {**contract, "allowed_paths": ["feature/app.txt"]},
        })
        self.assertTrue(accepted["ok"], accepted)
        status = controller.run(accepted["job_id"])
        self.assertEqual(status["state"], "ACCEPTED")
        self.assertEqual(status["verification"][0]["argv"], contract["checks"][0])
        self.assertTrue(any("verification_inputs" in arg for arg in status["verification"][0]["effective_argv"]))

    def test_external_verifier_and_fixture_bytes_remain_pinned_after_submit(self):
        """Catch runtime reads of an external verifier or fixture that changed after submit."""
        folder = self.root / "checks"
        folder.mkdir()
        checker, expected = folder / "validate.py", folder / "expected.txt"
        checker.write_text(
            "from pathlib import Path\n"
            "assert Path('answer.txt').read_text() == "
            "Path(__file__).with_name('expected.txt').read_text()\n"
        )
        expected.write_text("right\n")
        controller, _, job_id = self.setup_job(
            FixtureBackend([{"answer.txt": "right\n"}]),
            checks=[[sys.executable, "-B", str(checker)]],
            verification_inputs=[str(checker), str(expected)],
        )
        checker.write_text("raise RuntimeError('modified external checker')\n")
        expected.write_text("changed criterion\n")
        result = controller.run(job_id)
        self.assertEqual(result["state"], "ACCEPTED")
        self.assertEqual(result["verification"][0]["returncode"], 0)

    def test_manifest_path_rejects_nul_and_backslash_before_git(self):
        """Catch manifest paths dispatched to filesystem operations with ambiguous bytes."""
        controller = Controller(self.runtime, FixtureBackend())
        mailbox = Mailbox(controller)
        for index, name in enumerate(("bad\0name", "bad\\name")):
            with self.subTest(name=name):
                response = mailbox.handle({
                    "request_id": f"invalid-input-{index}", "action": "submit",
                    "contract": {**self.contract, "verification_inputs": ["check.py", name]},
                })
                self.assertFalse(response["ok"])
                self.assertIn("Verification input paths must be nonempty", response["error"])

    def test_submit_rejects_absent_unlisted_or_untracked_driver(self):
        """Catch a check without an identifiable committed or external trusted driver."""
        controller = Controller(self.runtime, FixtureBackend())
        mailbox = Mailbox(controller)
        (self.src / "untracked.py").write_text("pass\n")
        cases = [
            {"verification_inputs": []},
            {"checks": [[sys.executable, "-B", "notes.txt"]]},
            {"checks": [[sys.executable, "-B", "untracked.py"]], "verification_inputs": ["untracked.py"]},
            {"checks": [[sys.executable, "-c", "print(42)"]]},
        ]
        for index, changes in enumerate(cases):
            with self.subTest(changes=changes):
                response = mailbox.handle({
                    "request_id": f"unverifiable-{index}", "action": "submit",
                    "contract": {**self.contract, **changes},
                })
                self.assertFalse(response["ok"], response)

    def test_declared_python_executable_does_not_authorize_unpinned_script(self):
        """Catch an interpreter manifest entry satisfying the script trust check."""
        backend = FixtureBackend()
        mailbox = Mailbox(Controller(self.runtime, backend))
        result = mailbox.handle({
            "request_id": "pinned-interpreter", "action": "submit",
            "contract": {
                **self.contract,
                "verification_inputs": [sys.executable],
                "checks": [[sys.executable, "-B", "answer.txt"]],
            },
        })
        self.assertFalse(result["ok"], result)
        self.assertIn("Python script in verification_inputs", result["error"])
        self.assertEqual(backend.roles, [])

    def test_declared_generic_launcher_cannot_select_worker_script(self):
        """Catch a generic executable forwarding to an unchecked candidate path."""
        launcher = self.root / "check-launcher"
        launcher.write_text('#!/bin/sh\nexec python3 "$@"\n', encoding="utf-8")
        launcher.chmod(0o700)
        backend = FixtureBackend()
        mailbox = Mailbox(Controller(self.runtime, backend))
        result = mailbox.handle({
            "request_id": "generic-launcher", "action": "submit",
            "contract": {
                **self.contract,
                "verification_inputs": [str(launcher)],
                "checks": [[str(launcher), "answer.txt"]],
            },
        })
        self.assertFalse(result["ok"], result)
        self.assertIn("trusted Python interpreter", result["error"])
        self.assertEqual(backend.roles, [])

    def test_resumed_legacy_manifest_rechecks_current_verifier_grammar(self):
        """Catch a stored launcher passing digest checks despite an unpinned script."""
        from scripts.dual_ai.contracts import digest

        launcher = self.root / "legacy-launcher"
        launcher.write_text(
            '#!/usr/bin/python3\nimport runpy, sys\nrunpy.run_path(sys.argv[1])\n',
            encoding="utf-8",
        )
        launcher.chmod(0o700)
        backend = FixtureBackend([{"answer.txt": "pass\n"}])
        controller, _, job_id = self.setup_job(
            backend, verification_inputs=["check.py", str(launcher)]
        )
        directory = controller.job_path(job_id)
        contract_path = directory / "contract.json"
        manifest_path = directory / "verification_inputs" / "manifest.json"
        status_path = directory / "status.json"
        contract = json.loads(contract_path.read_text(encoding="utf-8"))
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        status = json.loads(status_path.read_text(encoding="utf-8"))
        contract["checks"] = [[str(launcher), "answer.txt"]]
        manifest["checks"] = [[manifest["inputs"][str(launcher)]["path"], "answer.txt"]]
        manifest["contract_digest"] = digest(contract)
        status.update(
            state="INTERRUPTED", contract_digest=digest(contract),
            verification_manifest_digest=digest(manifest),
        )
        for path, record in ((contract_path, contract), (manifest_path, manifest), (status_path, status)):
            path.write_text(json.dumps(record), encoding="utf-8")
        self.assertEqual(controller.resume(job_id)["state"], "QUEUED")
        result = controller.run(job_id)
        self.assertEqual(result["state"], "BLOCKED")
        self.assertIn("trusted Python interpreter", result["reason"])
        self.assertEqual(result["model_calls"], 0)
        self.assertEqual(backend.roles, [])

    def test_sandbox_probe_does_not_authorize_native_exec(self):
        """Catch using verification-only sandbox evidence as an exec certificate."""
        backend = NativeBackend(executable=sys.executable)
        backend.proven = True
        def unexpected_launch(*_args, **_kwargs):
            """Fail if the uncertified model runner is reached."""
            raise RuntimeError("Unexpected role invocation")

        with self.assertRaisesRegex(RuntimeError, "exec.*certif"):
            backend.model("worker", self.src, {}, self.root / "role", unexpected_launch)

    def test_live_orphan_reserves_slot_across_runtime(self):
        """Catch a direct launch for a different job while an owner remains live."""
        backend = FixtureBackend([{"answer.txt": "right\n"}])
        controller, mailbox, first = self.setup_job(backend)
        second = mailbox.handle({
            "request_id": "other", "action": "submit", "contract": self.contract,
        })["job_id"]
        first_path = self.runtime / "jobs" / first / "status.json"
        identity = process_identity(os.getpid())
        persisted = controller.status(first)
        persisted.update(state="EXECUTING", active_child=identity)
        first_path.write_text(json.dumps(persisted))
        restarted = Controller(self.runtime, backend)
        self.assertEqual(restarted.run(first)["state"], "INTERRUPTED")
        queued = restarted.run(second)
        self.assertEqual(queued["state"], "QUEUED")
        self.assertEqual(queued["waiting_for_job"], first)
        self.assertEqual(backend.roles, [])
        persisted = restarted.status(first)
        persisted["active_child"]["start_time"] -= 1
        first_path.write_text(json.dumps(persisted))
        self.assertEqual(restarted.run(second)["state"], "ACCEPTED")

    def test_supervisor_obeys_deadline_after_owning_controller_dies(self):
        """Catch a launched worker command surviving loss of its polling controller."""
        controller, _, job_id = self.setup_job(FixtureBackend(), timeout_seconds=4)
        code = (
            "from pathlib import Path; import sys; sys.path.insert(0, sys.argv[1]); "
            "from test_bridge import FixtureBackend; "
            "from scripts.dual_ai.controller import Controller; "
            "Controller(Path(sys.argv[2]), FixtureBackend(worker_wait=True)).run(sys.argv[3])"
        )
        process = subprocess.Popen((
            sys.executable, "-B", "-c", code, str(Path(__file__).resolve().parent),
            str(self.runtime), job_id,
        ))
        active = None
        try:
            started = self.runtime / "jobs" / job_id / "candidate" / ".process-started"
            stop_wait = time.monotonic() + 3
            while not started.exists() and time.monotonic() < stop_wait:
                time.sleep(0.02)
            self.assertTrue(started.exists())
            active = controller.status(job_id)["active_child"]
            self.assertIsNotNone(active)
            process.kill()
            process.wait(timeout=3)
            while process_identity(active["pid"]) and time.time() < controller.status(job_id)["deadline"] + 2:
                time.sleep(0.05)
            self.assertIsNone(process_identity(active["pid"]))
        finally:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=3)
            if active and process_identity(active["pid"]):
                from scripts.dual_ai.state import signal_supervisor
                signal_supervisor(active)

    def test_persisted_review_stop_is_not_reconsidered_after_crash(self):
        """Catch a fresh reviewer call after a terminal decision was already persisted."""
        from scripts.dual_ai import controller as module

        class ControllerCrash(BaseException):
            """Simulate death after a particular durable status write."""

        original = module.write_json

        def crash_after_review(path, data):
            """Stop immediately after the first status persisted with a review decision."""
            original(path, data)
            observed = data.get("review") or data.get("role_result") or {}
            if path.name == "status.json" and observed.get("decision") == "REPLAN":
                raise ControllerCrash()

        backend = FixtureBackend([{"answer.txt": "right\n"}], ["REPLAN", "ACCEPT"])
        controller, _, job_id = self.setup_job(backend)
        with patch.object(module, "write_json", crash_after_review), self.assertRaises(ControllerCrash):
            controller.run(job_id)
        restarted = Controller(self.runtime, backend)
        self.assertEqual(restarted.run(job_id)["state"], "REPLAN")
        with self.assertRaises(ValueError):
            restarted.resume(job_id)
        self.assertEqual(backend.roles, ["planner", "worker", "reviewer"])

    def test_resume_replay_recovers_action_before_receipt_without_requeueing_twice(self):
        """Catch duplicate resume after death between its state write and receipt completion."""
        from scripts.dual_ai import mailbox as module

        class MailboxCrash(BaseException):
            """Simulate loss of the mailbox process after the controller mutation."""

        backend = FixtureBackend()
        controller, mailbox, job_id = self.setup_job(backend)
        status_file = self.runtime / "jobs" / job_id / "status.json"
        persisted = controller.status(job_id)
        persisted["state"] = "INTERRUPTED"
        status_file.write_text(json.dumps(persisted))
        request = {"request_id": "resume-unique", "action": "resume", "job_id": job_id}
        original = module.write_json

        def crash_before_receipt(path, data):
            """Lose the final receipt while keeping any pending request identity."""
            if path.name == "resume-unique.json" and data.get("response"):
                raise MailboxCrash()
            original(path, data)

        with patch.object(module, "write_json", crash_before_receipt), self.assertRaises(MailboxCrash):
            mailbox.handle(request)
        queued = controller.status(job_id)
        self.assertEqual(queued["state"], "QUEUED")
        persisted = json.loads(status_file.read_text())
        persisted.update(state="INTERRUPTED", attempts=1, model_calls=2)
        status_file.write_text(json.dumps(persisted))
        restarted = Mailbox(Controller(self.runtime, backend))
        conflicting = restarted.handle({**request, "action": "cancel"})
        self.assertFalse(conflicting["ok"])
        replay = restarted.handle(request)
        self.assertTrue(replay["ok"], replay)
        self.assertEqual(replay["status"], queued)
        self.assertEqual(controller.status(job_id)["state"], "INTERRUPTED")

    def test_cancel_replay_retains_original_action_result_before_receipt(self):
        """Catch loss of the original cancellation response after its durable marker."""
        from scripts.dual_ai import mailbox as module

        class MailboxCrash(BaseException):
            """Simulate death between a cancel marker and its mailbox receipt."""

        backend = FixtureBackend()
        controller, mailbox, job_id = self.setup_job(backend)
        request = {"request_id": "cancel-unique", "action": "cancel", "job_id": job_id}
        original = module.write_json
        captured = []

        def crash_before_receipt(path, data):
            """Capture the attempted response and stop before writing it."""
            if path.name == "cancel-unique.json" and data.get("response"):
                captured.append(data["response"])
                raise MailboxCrash()
            original(path, data)

        from scripts.dual_ai import controller as control_module
        from scripts.dual_ai.state import file_lock

        status_path = self.runtime / "jobs" / job_id / "status.json"
        status = controller.status(job_id)
        status.update(state="EXECUTING", active_child=process_identity(os.getpid()))
        status_path.write_text(json.dumps(status))
        with file_lock(controller.lock):
            with patch.object(module, "write_json", crash_before_receipt), self.assertRaises(MailboxCrash):
                mailbox.handle(request)
        self.assertTrue(controller.status(job_id)["cancel_requested"])
        restarted = Mailbox(Controller(self.runtime, backend))
        # This PID is just the liveness witness. Never send it an actual signal.
        with patch.object(control_module, "signal_supervisor", return_value=True):
            replay = restarted.handle(request)
        self.assertEqual(replay, captured[0])
        recovered = controller.status(job_id)
        self.assertEqual(recovered["state"], "INTERRUPTED")
        self.assertEqual(recovered["reason"], "Owned orphan cancellation requested")
        recovered["active_child"] = None
        status_path.write_text(json.dumps(recovered))
        self.assertEqual(controller.run(job_id)["state"], "CANCELLED")

    def test_isolation_blocked_cancel_noop_replays_after_resume(self):
        """Catch a terminal no-op cancel becoming a new action after receipt loss."""
        from scripts.dual_ai import mailbox as module

        class MailboxCrash(BaseException):
            """Simulate process loss before the no-op response receipt commits."""

        backend = FixtureBackend([{"answer.txt": "right\n"}])
        controller, mailbox, job_id = self.setup_job(backend)
        status_path = self.runtime / "jobs" / job_id / "status.json"
        isolated = controller.status(job_id)
        isolated.update(state="BLOCKED_ISOLATION", reason="Fixture isolation is unproven")
        status_path.write_text(json.dumps(isolated), encoding="utf-8")
        request = {"request_id": "cancel-noop", "action": "cancel", "job_id": job_id}
        original = module.write_json
        captured = []

        def crash_before_receipt(path, data):
            """Keep the controller outcome and lose its final mailbox receipt."""
            if path.name == "cancel-noop.json" and data.get("response"):
                captured.append(data["response"])
                raise MailboxCrash()
            original(path, data)

        with patch.object(module, "write_json", crash_before_receipt), self.assertRaises(MailboxCrash):
            mailbox.handle(request)
        self.assertFalse(controller.status(job_id)["cancel_requested"])
        restarted = Mailbox(Controller(self.runtime, backend))
        resumed = restarted.handle({"request_id": "fix-isolation", "action": "resume", "job_id": job_id})
        self.assertEqual(resumed["status"]["state"], "QUEUED")
        self.assertEqual(restarted.handle(request), captured[0])
        self.assertFalse(controller.status(job_id)["cancel_requested"])
        self.assertEqual(controller.run(job_id)["state"], "ACCEPTED")

    def test_submit_rejects_shell_strings_and_unbounded_paths(self):
        """Catch verification shell expansion or path authority beyond the checkout."""
        controller = Controller(self.runtime, FixtureBackend())
        mailbox = Mailbox(controller)
        cases = [{"checks": ["echo unsafe"]}, {"allowed_paths": ["../escape"]},
                 {"max_attempts": True}, {"base_sha": "HEAD"}]
        for index, changes in enumerate(cases):
            with self.subTest(changes=changes):
                response = mailbox.handle(
                    {"request_id": f"invalid-{index}", "action": "submit",
                     "contract": {**self.contract, **changes}}
                )
                self.assertFalse(response["ok"], response)


if __name__ == "__main__":
    unittest.main()
