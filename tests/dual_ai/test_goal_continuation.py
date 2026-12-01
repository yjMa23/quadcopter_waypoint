"""Exercise automatic dispatch and retry boundaries without model or physics calls."""
import tempfile
import os
import time
import unittest
from pathlib import Path

from scripts.dual_ai.controller import Controller
from scripts.dual_ai.goal_continuation import configured_request
from scripts.dual_ai.mailbox import Mailbox
from scripts.dual_ai.phase_admission import job_id_for_request
from scripts.dual_ai.state import process_identity, read_json, write_json


class GoalContinuationTest(unittest.TestCase):
    """Use a disposable owner policy, mailbox and interrupted job."""

    def setUp(self):
        """Create an active campaign and an independently identified request."""
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.controller = Controller(root / ".dual_ai_runtime/service")
        self.box = Mailbox(self.controller)
        self.campaign = root / ".dual_ai_runtime/rl_campaign"
        self.campaign.mkdir()
        self.goal = "current-goal"
        self.request = {"request_id": "hdo-" + "1" * 64, "action": "submit_after",
                        "goal_id": self.goal, "approval_sha256": "2" * 64}
        self.policy = self.campaign / "successor.json"
        write_json(self.policy, {"goal_id": self.goal, "automatic_request": self.request})
        write_json(self.campaign / "control.json", {
            "current_goal": self.goal, "mode": "active",
            "successor_config_path": str(self.policy.relative_to(root))})
        self.jid = job_id_for_request(self.request["request_id"])
        self.directory = self.controller.job_path(self.jid)
        self.directory.mkdir()
        self.status = self.directory / "status.json"
        write_json(self.status, {
            "job_id": self.jid, "state": "INTERRUPTED", "next_stage": "worker",
            "deadline": time.time() + 1000, "attempts": 1, "model_calls": 2,
            "active_child": None, "reason": "Codex worker exited with status 1",
            "handoff": {key: self.request[key] for key in ("request_id", "approval_sha256", "goal_id")}})
        write_json(self.directory / "contract.json", {"max_attempts": 2, "max_model_calls": 5})

    def test_goal_change_prevents_stale_dispatch(self):
        """Reject stale policy contents even when an old approval remains on disk."""
        self.assertEqual(configured_request(self.controller.runtime), self.request)
        write_json(self.policy, {"goal_id": "old", "automatic_request": self.request})
        self.assertIsNone(configured_request(self.controller.runtime))

    def test_interruption_requeues_only_same_stage_and_budget(self):
        """Retain deadline and all spent counters while requeuing exactly once."""
        before = read_json(self.status)
        self.controller.recover_successor(self.request)
        self.controller.recover_successor(self.request)
        after = read_json(self.status)
        self.assertEqual(after["state"], "QUEUED")
        self.assertEqual(after["automatic_resumes"], 1)
        for key in ("deadline", "attempts", "model_calls", "next_stage"):
            self.assertEqual(after[key], before[key])

    def test_prior_boot_worker_reconciles_then_resumes_without_extra_budget(self):
        """Simulate a power loss with a reused PID from another boot and inspect both transitions."""
        original = read_json(self.status)
        reused = dict(process_identity(os.getpid()), boot_id="previous-test-boot", token="lost-child")
        write_json(self.status, {**original, "state": "EXECUTING", "active_child": reused,
                                 "created_at": time.time() - 10})
        self.assertEqual(self.controller.schedulable(), [self.jid])
        self.assertEqual(self.controller.run(self.jid)["state"], "INTERRUPTED")
        self.controller.recover_successor(self.request)
        resumed = read_json(self.status)
        self.assertEqual(resumed["state"], "QUEUED")
        self.assertIsNone(resumed["active_child"])
        for key in ("deadline", "attempts", "model_calls", "next_stage"):
            self.assertEqual(resumed[key], original[key])

    def test_terminal_budget_stays_sealed(self):
        """Preserve terminal failures byte for byte across owner reconciliation."""
        write_json(self.status, {**read_json(self.status), "state": "BLOCKED", "attempts": 2})
        original = self.status.read_bytes()
        self.controller.recover_successor(self.request)
        self.assertEqual(original, self.status.read_bytes())

    def test_exhausted_interruption_is_settled_without_model_call(self):
        """Make a failed final worker attempt visible to the coordinator."""
        write_json(self.status, {**read_json(self.status), "attempts": 2})
        self.controller.recover_successor(self.request)
        self.assertEqual(read_json(self.status)["state"], "BLOCKED")
        self.assertEqual(read_json(self.status)["model_calls"], 2)

    def test_legacy_and_other_goals_are_never_resumed(self):
        """Leave interruptions belonging to a different goal under their own authority."""
        write_json(self.status, {**read_json(self.status), "handoff": {}})
        original = self.status.read_bytes()
        self.controller.recover_successor(self.request)
        self.assertEqual(original, self.status.read_bytes())
