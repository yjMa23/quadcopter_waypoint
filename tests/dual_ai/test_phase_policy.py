"""Test the phase contract, trusted evidence gates and persisted budgets."""

from copy import deepcopy
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest

from scripts.dual_ai.contracts import Contract, digest
from scripts.dual_ai.phase_policy import bind_intent, reserve_action, validate_phase, validate_proposal
from scripts.dual_ai.state import Blocked, read_json, write_json


def phase_manifest(root, runtime=None):
    """Build a tiny pinned phase with one analysis and one software handoff."""
    mission = root / "mission.md"
    mission.write_text("Use archived evidence.\n", encoding="utf-8")
    analyzer = root / "analyze.py"
    analyzer.write_text('print(\'{"archive_ok": true}\')\n', encoding="utf-8")
    control = root / "control.json"
    write_json(control, {"mode": "active"})
    source_digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    return {
        "schema_version": 1, "runtime": str(runtime or root / "runtime"), "phase_id": "pilot",
        "goal": "Check archived evidence and repair a known defect if needed.",
        "mission": {"path": str(mission), "sha256": source_digest(mission)},
        "control_path": str(control), "deadline_unix": 1000,
        "anchor": {"job_id": "job-anchor", "candidate_commit": "a" * 40, "candidate_tree": "b" * 40},
        "budget": {
            "max_jobs": 3, "max_phase_model_calls": 8, "max_model_calls_total": 24,
            "max_job_attempts_total": 6, "phase_wall_seconds": 1800,
        },
        "allowed_paths": ["answer.txt", "notes/"],
        "inputs": {str(analyzer): source_digest(analyzer)},
        "transitions": {
            "archive": {
                "action": "ANALYZE", "argv": [sys.executable, "-B", str(analyzer)],
                "inputs": [str(analyzer)], "expected_outputs": {"archive_ok": True}, "requires": [],
                "timeout_seconds": 30,
            },
            "repair": {
                "action": "SUBMIT",
                "contract": {
                    "objective": "Repair the fixture answer.", "allowed_paths": ["answer.txt"],
                    "checks": [[sys.executable, "-B", "check.py"]], "verification_inputs": ["check.py"],
                    "max_attempts": 2, "max_model_calls": 5, "timeout_seconds": 900,
                },
                "verification_sha256": {"check.py": "c" * 64}, "requires": ["archive_ok"],
            },
        },
        "completion": {"archive_ok": True},
    }


class PolicyTest(unittest.TestCase):
    def setUp(self):
        fixture = tempfile.TemporaryDirectory()
        self.addCleanup(fixture.cleanup)
        self.root = Path(fixture.name)
        self.manifest = phase_manifest(self.root)
        self.phase = validate_phase(self.manifest)

    def proposal(self, action, key, ids=()):
        return {"action": action, "transition_key": key, "evidence_ids": list(ids), "reason": "A known step."}

    def evidence(self, **changes):
        anchor = self.phase["anchor"]
        return {"archive-result": {
            "candidate_commit": anchor["candidate_commit"], "candidate_tree": anchor["candidate_tree"],
            "inputs": self.phase["inputs"], "outputs": {"archive_ok": True}, **changes,
        }}

    def test_rejects_model_argv_paths_budgets_and_unregistered_transition(self):
        original = self.proposal("ANALYZE", "archive")
        for field, value in {"argv": ["bash"], "path": "/tmp", "budget": 10, "permissions": "root"}.items():
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_proposal({**original, field: value}, self.phase, {})
        for action, key in (("ANALYZE", "omitted"), ("ANALYZE", "repair"), ("COMPLETE", "archive")):
            with self.subTest(action=action, key=key), self.assertRaises(ValueError):
                validate_proposal(self.proposal(action, key), self.phase, {})
        self.assertFalse((self.root / "runtime").exists())

    def test_rejects_out_of_scope_paths_unpinned_inputs_and_excess_budgets(self):
        changes = (
            ("allowed_paths", ["elsewhere.py"]),
            ("max_attempts", 3),
            ("max_model_calls", 6),
            ("timeout_seconds", 901),
        )
        for field, value in changes:
            phase = deepcopy(self.manifest)
            phase["transitions"]["repair"]["contract"][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_phase(phase)
        phase = deepcopy(self.manifest)
        phase["transitions"]["archive"]["argv"][-1] = str(self.root / "new.py")
        with self.assertRaises(ValueError):
            validate_phase(phase)
        self.manifest["budget"]["max_phase_model_calls"] = 9
        with self.assertRaises(ValueError):
            validate_phase(self.manifest)

    def test_analysis_requires_bytecode_suppression_before_script(self):
        argv = self.manifest["transitions"]["archive"]["argv"]
        argv.remove("-B")
        argv.append("-B")
        with self.assertRaises(ValueError):
            validate_phase(self.manifest)

    def test_reservation_survives_restart_and_replay(self):
        caps = self.phase["budget"]
        state = reserve_action({}, "planner-0", caps, phase_model_calls=1, model_calls_total=1)
        saved = self.root / "state.json"
        write_json(saved, state)
        state = read_json(saved)
        self.assertEqual(state, reserve_action(state, "planner-0", caps,
                                               phase_model_calls=1, model_calls_total=1))
        with self.assertRaises(ValueError):
            reserve_action(state, "planner-0", caps, phase_model_calls=2, model_calls_total=2)
        for field, amount, costs in (
                ("max_phase_model_calls", 8, {"phase_model_calls": 8, "model_calls_total": 8}),
                ("max_model_calls_total", 24, {"model_calls_total": 24}),
                ("max_jobs", 4, {"jobs": 4}),
                ("max_job_attempts_total", 7, {"job_attempts_total": 7})):
            with self.subTest(field=field, amount=amount), self.assertRaises(Blocked):
                reserve_action(state, field, caps, **costs)
        self.assertEqual(read_json(saved), state)

    def test_requires_fixed_evidence_and_current_candidate_binding(self):
        proposal = self.proposal("COMPLETE", None, ["archive-result"])
        validate_proposal(proposal, self.phase, self.evidence())
        for changes in ({"candidate_commit": "e" * 40}, {"candidate_tree": "e" * 40},
                        {"inputs": {}}, {"outputs": {"archive_ok": 1}}, {"outputs": {}}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                validate_proposal(proposal, self.phase, self.evidence(**changes))
        with self.assertRaises(ValueError):
            validate_proposal(proposal, self.phase, {})
        with self.assertRaises(ValueError):
            validate_proposal(self.proposal("COMPLETE", None), self.phase, {})

    def test_intent_uses_exact_relay_request_and_accepted_anchor(self):
        proposal = self.proposal("SUBMIT", "repair", ["archive-result"])
        proposal = validate_proposal(proposal, self.phase, self.evidence())
        predecessor = {**self.phase["anchor"], "state": "ACCEPTED", "cancel_requested": False}
        state = {"action_id": "handoff-1"}
        bound = bind_intent(self.phase, state, proposal, predecessor)
        relay = bound["relay_manifest"]
        request = bound["request"]
        intent = bound["intent"]
        self.assertEqual(request["request_id"], f"relay-{digest(relay)}-0")
        self.assertEqual(request["contract"]["repository"], str(self.root / "runtime" / "jobs" /
                                                                  "job-anchor" / "candidate"))
        self.assertEqual(request["contract"]["base_sha"], "a" * 40)
        self.assertEqual(intent["contract_digest"], digest(Contract.from_dict(request["contract"]).to_dict()))
        self.assertEqual(intent["phase_digest"], digest(self.phase))
        self.assertEqual(bound, bind_intent(self.phase, state, proposal, predecessor))
        for changes in ({"state": "BLOCKED"}, {"candidate_tree": "e" * 40}, {"cancel_requested": True}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                bind_intent(self.phase, state, proposal, {**predecessor, **changes})
