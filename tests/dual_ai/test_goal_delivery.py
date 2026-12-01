"""Check stage receipt replay and bounded Git retries independently of network access."""
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from scripts.dual_ai.goal_delivery import run
from scripts.dual_ai.state import write_json


class GoalDeliveryTest(unittest.TestCase):
    """Exercise the actual one-shot owner entry with isolated owner files."""

    def setUp(self):
        """Write an owner-approved service policy and pinned review in a temporary runtime."""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.runtime = root / ".dual_ai_runtime/service"
        self.runtime.mkdir(parents=True)
        self.campaign = self.runtime.parent / "rl_campaign"
        self.campaign.mkdir()
        self.goal = "g"
        self.review = {"goal_id": self.goal, "job_id": "job-" + "a"*64,
                       "candidate_commit": "c"*40, "candidate_tree": "b"*40, "software_decision": "ACCEPT"}
        policy = {"git_delivery": {"remote": "git@github.com:a/b.git", "branch": "rl/b"}, "goal_id": self.goal}
        write_json(self.campaign / "review.json", self.review)
        write_json(self.campaign / "milestone.json", policy)
        delivery = {"review": "review.json", "milestone": "milestone.json", "receipt": "delivered.json"}
        for name in ("review", "milestone"):
            delivery[name + "_sha256"] = hashlib.sha256((self.campaign / delivery[name]).read_bytes()).hexdigest()
        write_json(self.campaign / "successor.json", {"goal_id": self.goal, "git_delivery": delivery})
        write_json(self.campaign / "control.json", {"mode":"active", "current_goal": self.goal,
                   "successor_config_path": ".dual_ai_runtime/rl_campaign/successor.json"})

    def test_successful_receipt_prevents_old_stage_repush(self):
        """Skip the reviewed stage forever once the matching remote readback was recorded."""
        review = self.review
        write_json(self.campaign / "delivered.json", {
            "goal_id": self.goal, "stage": review["job_id"], "candidate_tree": review["candidate_tree"],
            "candidate_commit": review["candidate_commit"], "remote_sha": review["candidate_commit"],
            "remote_readback_verified": True, "remote": "https://github.com/a/b.git", "branch": "rl/b",
            "software_decision": "ACCEPT", "status":"DELIVERED"})
        with patch("scripts.dual_ai.goal_delivery.deliver") as push:
            self.assertEqual(run(self.runtime), "already_delivered")
            push.assert_not_called()

    def test_local_review_cannot_answer_the_project_request(self):
        """Keep a worker or Codex confirmation from reaching the Git publisher."""
        policy = self.campaign / "successor.json"
        selection = json.loads(policy.read_text())
        request = dict(self.review, recipient="ChatGPT", automation_id="automation-id")
        write_json(self.campaign / "request.json", request)
        pin = hashlib.sha256((self.campaign / "request.json").read_bytes()).hexdigest()
        selection["pending_project_review"] = {
            "request": "request.json", "request_sha256": pin, "response": "reply.json",
            "milestone": "milestone.json", "milestone_sha256": selection["git_delivery"]["milestone_sha256"],
            "receipt": "new_delivery.json"}
        write_json(policy, selection)
        response = dict(self.review, reviewer="Codex", request_sha256=pin, automation_id="automation-id",
                        review_reference="test-fixture", findings="Fixture only.")
        write_json(self.campaign / "reply.json", response)
        with patch("scripts.dual_ai.goal_delivery.deliver") as push:
            with self.assertRaises(ValueError):
                run(self.runtime)
            push.assert_not_called()
            write_json(self.campaign / "reply.json", dict(response, reviewer="ChatGPT", software_decision="REVISE"))
            self.assertEqual(run(self.runtime), "project_revise")
            push.assert_not_called()
            write_json(self.campaign / "reply.json", dict(response, reviewer="ChatGPT"))
            self.assertEqual(run(self.runtime), "delivered")
            push.assert_called_once()

    def test_failed_delivery_terminates_after_three_reserved_attempts(self):
        """Reserve retries durably so a persistent remote failure has a finite limit."""
        with patch("scripts.dual_ai.goal_delivery.deliver", side_effect=OSError("offline")) as push:
            for _ in range(3):
                with self.assertRaises(OSError):
                    run(self.runtime)
            self.assertEqual(run(self.runtime), "attempts_exhausted")
            self.assertEqual(push.call_count, 3)


class OrderedDeliveryTest(unittest.TestCase):
    """Exercise the timer entry using a real local remote and two independent reviews."""

    def test_controller_then_staged_owner_candidate(self):
        """Gate the second actual commit on the first receipt and both exact responses."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runtime = root / ".dual_ai_runtime/service"
            work = runtime / "jobs" / ("job-" + "1" * 64) / "candidate"
            owner = runtime / "owner-stages/bridge/candidate"
            campaign = runtime.parent / "rl_campaign"
            remote = root / "origin.git"
            work.mkdir(parents=True)
            owner.parent.mkdir(parents=True)
            campaign.mkdir()

            def git(directory, *args):
                """Return Git stdout in a disposable repository with a fixture author."""
                return subprocess.check_output(
                    ["git", "-C", str(directory), "-c", "user.name=Fixture",
                     "-c", "user.email=fixture@local", *args], text=True,
                    stderr=subprocess.DEVNULL).strip()

            def pin(name):
                """Return the SHA-256 of an exact owner selection or review request."""
                return hashlib.sha256((campaign / name).read_bytes()).hexdigest()

            git(root, "init", "--bare", str(remote))
            git(work, "init")
            git(work, "commit", "--allow-empty", "-m", "map")
            base = git(work, "rev-parse", "HEAD")
            git(root, "clone", str(work), str(owner))
            git(owner, "config", "user.name", "Fixture")
            git(owner, "config", "user.email", "fixture@local")
            (owner / "service.py").write_text("# supervised fixture\n")
            git(owner, "add", "service.py")
            tree = git(owner, "write-tree")
            shared = {"goal_id": "g", "automation_id": "fixture"}
            first = {**shared, "job_id": work.parent.name, "candidate_commit": base,
                     "candidate_tree": git(work, "rev-parse", "HEAD^{tree}")}
            second = {**shared, "kind": "owner_stage", "stage_id": "bridge", "base_commit": base,
                      "candidate_tree": tree, "subject": "Owner-reviewed fixture stage"}
            write_json(work.parent / "status.json", dict(first, state="ACCEPTED"))
            milestone = {"goal_id": "g", "git_delivery": {"remote": str(remote), "branch": "rl/work",
                         "push": True, "force_push": False, "merge": False, "verify_remote_sha": True}}
            write_json(campaign / "m.json", milestone)
            entries = []
            replies = []
            for name, binding in (("map", first), ("bridge", second)):
                write_json(campaign / (name + ".req"), dict(binding, recipient="ChatGPT"))
                sha = pin(name + ".req")
                entries.append(dict(request=name+".req", request_sha256=sha, response=name+".res",
                                    receipt=name+".sent", milestone="m.json", milestone_sha256=pin("m.json")))
                replies.append(dict(binding, reviewer="ChatGPT", review_reference="fixture-"+name,
                                    findings="Local test fixture", request_sha256=sha, software_decision="ACCEPT"))
            write_json(campaign / "policy.json", {"goal_id": "g", "pending_project_review": entries[0],
                                                  "next_project_reviews": [entries[1]]})
            write_json(campaign / "control.json", {"current_goal":"g", "mode":"active",
                "successor_config_path":str((campaign / "policy.json").relative_to(root))})
            write_json(campaign / "bridge.res", replies[1])
            self.assertEqual(run(runtime), "awaiting_chatgpt")
            self.assertEqual(git(owner, "rev-parse", "HEAD"), base)
            self.assertEqual(git(root, "ls-remote", str(remote)), "")
            write_json(campaign / "map.res", replies[0])
            self.assertEqual(run(runtime), "delivered")
            self.assertEqual(git(remote, "rev-parse", "refs/heads/rl/work"), base)
            write_json(campaign / "bridge.res", dict(replies[1], subject="wrong subject"))
            with self.assertRaises(ValueError):
                run(runtime)
            self.assertEqual(git(owner, "rev-parse", "HEAD"), base)
            write_json(campaign / "bridge.res", replies[1])
            self.assertEqual(run(runtime), "delivered")
            tip = git(remote, "rev-parse", "refs/heads/rl/work")
            self.assertEqual(git(owner, "rev-parse", "HEAD"), tip)
            self.assertEqual(git(remote, "rev-parse", tip+"^"), base)
            self.assertEqual(git(remote, "rev-parse", tip+"^{tree}"), tree)
            self.assertEqual(run(runtime), "already_delivered")
            self.assertEqual(git(remote, "rev-parse", "refs/heads/rl/work"), tip)
