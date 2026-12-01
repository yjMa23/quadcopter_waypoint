"""Exercise review-gated delivery against an actual local Git receive-pack."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from scripts.dual_ai.git_delivery import deliver


class DeliveryTest(unittest.TestCase):
    """Verify exact object publication, replay and rejection with private fixtures."""

    def setUp(self):
        """Build a shallow controller candidate and trusted owner-side inputs."""
        fixture = tempfile.TemporaryDirectory()
        self.addCleanup(fixture.cleanup)
        self.root = Path(fixture.name)
        self.runtime = self.root / "service"
        self.job_id = "job-" + "1" * 64
        self.job = self.runtime / "jobs" / self.job_id
        self.job.mkdir(parents=True)
        self.candidate = self.job / "candidate"
        self.remote = self.root / "remote.git"
        self.source = self.root / "base"
        self.git("init", "--bare", str(self.remote))
        self.git("init", str(self.source))
        self.git("-C", str(self.source), "commit", "--allow-empty", "-m", "root")
        self.git("-C", str(self.source), "commit", "--allow-empty", "-m", "base")
        self.git("clone", "--depth=1", self.source.as_uri(), str(self.candidate))
        self.git("-C", str(self.candidate), "commit", "--allow-empty", "-m", "reviewed")
        self.commit = self.git("-C", str(self.candidate), "rev-parse", "HEAD")
        tree = self.git("-C", str(self.candidate), "rev-parse", "HEAD^{tree}")
        self.review = {"job_id": self.job_id, "candidate_commit": self.commit,
                       "candidate_tree": tree, "software_decision": "ACCEPT", "goal_id": "M1"}
        self.status = {**self.review, "state": "ACCEPTED"}
        (self.job / "status.json").write_text(json.dumps(self.status))
        (self.job / "contract.json").write_text(json.dumps({"repository": str(self.source)}))
        self.policy = {"goal_id": "M1", "git_delivery": {"remote": str(self.remote),
                       "branch": "rl/m1", "push": True, "verify_remote_sha": True,
                       "merge": False, "force_push": False}}
        self.receipt = self.root / "receipt.json"

    def git(self, *args):
        """Return stripped Git stdout for the supplied arguments in this test."""
        return subprocess.check_output(["git", "-c", "user.name=Test", "-c",
            "user.email=test@local", *args], stderr=subprocess.DEVNULL, text=True).strip()

    def test_shallow_push_and_idempotent_delivery(self):
        """Publish the exact reviewed tip twice and independently read the ref."""
        for _ in range(2):
            result = deliver(self.runtime, self.review, self.policy, self.receipt)
            self.assertEqual(result["remote_sha"], self.commit)
        self.assertEqual(self.git("ls-remote", str(self.remote), "refs/heads/rl/m1").split()[0], self.commit)
        self.assertEqual(self.git("-C", str(self.candidate), "rev-parse", "--is-shallow-repository"), "true")

    def test_review_and_branch_guards(self):
        """Reject nonaccepted jobs, mismatched trees and destinations outside rl/."""
        for key, value in (("software_decision", "REJECT"), ("candidate_tree", "0" * 40)):
            with self.assertRaises(ValueError):
                deliver(self.runtime, {**self.review, key: value}, self.policy, self.receipt)
        self.policy["git_delivery"]["branch"] = "main"
        with self.assertRaises(ValueError):
            deliver(self.runtime, self.review, self.policy, self.receipt)
        self.policy["git_delivery"]["branch"] = "rl/m1"
        (self.job / "status.json").write_text(json.dumps({**self.status, "state": "BLOCKED"}))
        with self.assertRaises(ValueError):
            deliver(self.runtime, self.review, self.policy, self.receipt)
        self.assertEqual(self.git("ls-remote", str(self.remote)), "")

    def test_diverged_branch_preserved(self):
        """Leave an existing divergent remote branch untouched on push failure."""
        self.git("-C", str(self.source), "commit", "--allow-empty", "-m", "divergent")
        self.git("-C", str(self.source), "push", str(self.remote), "HEAD:refs/heads/rl/m1")
        before = self.git("ls-remote", str(self.remote))
        with self.assertRaises(subprocess.CalledProcessError):
            deliver(self.runtime, self.review, self.policy, self.receipt)
        self.assertEqual(self.git("ls-remote", str(self.remote)), before)

    def test_commit_after_owner_acceptance(self):
        """Publish the reviewed index on its frozen parent and replay the same commit."""
        stage = self.runtime / "owner-stages" / "mapped" / "candidate"
        stage.parent.mkdir(parents=True)
        self.git("clone", str(self.source), str(stage))
        self.git("-C", str(stage), "config", "user.name", "Test")
        self.git("-C", str(stage), "config", "user.email", "owner@local")
        parent = self.git("-C", str(stage), "rev-parse", "HEAD")
        (stage / "report.txt").write_text("accepted evidence")
        self.git("-C", str(stage), "add", "report.txt")
        tree = self.git("-C", str(stage), "write-tree")
        review = {"goal_id":"M1", "software_decision":"ACCEPT", "kind":"owner_stage",
                  "stage_id":"mapped", "base_commit":parent, "candidate_tree":tree, "subject":"Mapped"}
        with self.assertRaises(ValueError):
            deliver(self.runtime, {**review,"candidate_tree":"0"*40}, self.policy, self.receipt)
        first = deliver(self.runtime, review, self.policy, self.receipt)
        second = deliver(self.runtime, review, self.policy, self.receipt)
        self.assertTrue(first["push_performed"])
        self.assertFalse(second["push_performed"])
        self.assertEqual(first["remote_sha"], second["remote_sha"])
        self.assertEqual(parent, self.git("-C", str(stage), "rev-parse", "HEAD^"))

