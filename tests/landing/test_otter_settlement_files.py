"""Synthetic software-fixture regressions for durable Otter settlement files."""

import copy
import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
RUNTIME_SPEC = importlib.util.spec_from_file_location(
    "otter_settlement_file_runtime", REPOSITORY_ROOT / "scripts/landing/_runtime.py"
)
RUNTIME = importlib.util.module_from_spec(RUNTIME_SPEC)
RUNTIME_SPEC.loader.exec_module(RUNTIME)


def _physics_row(event, native, public, delta, sdk_delta, sdk_index):
    """Return one synthetic physics receipt with production field types."""
    return {
        "event": event,
        "native_solves": native,
        "environment_samples": 16 * native,
        "public_step_calls": public,
        "native_delta": delta,
        "sdk_delta": sdk_delta,
        "sdk_step_index": sdk_index,
        "sdk_time_s": None if sdk_index is None else sdk_index * 0.01,
        "returned": True,
        "error": None,
    }


def _fixture_data():
    """Build the complete inert 074/075 production-schema fixture in memory."""
    physics = [
        _physics_row("callback", 1, 0, 1, None, None),
        _physics_row("callback", 2, 0, 1, None, None),
        _physics_row("startup", 2, 0, 0, 0, 2),
    ]
    for step in range(1, 321):
        for native in range(3 + 4 * (step - 1), 3 + 4 * step):
            physics.append(_physics_row("callback", native, step, 1, None, None))
        physics.append(_physics_row("step", 2 + 4 * step, step, 4, 4, 2 + 4 * step))
    physics.append(_physics_row("final", 1282, 320, 0, 0, 1282))

    solves = []
    for native in range(1, 1283):
        solves.extend([
            {"event": "reserve", "reserved": native, "completed": native - 1,
             "limit": 1282, "dt": 0.01},
            {"event": "complete", "reserved": native, "completed": native,
             "limit": 1282, "dt": 0.01},
        ])

    forwards = []
    for role, count, call_cap, row_cap in (
            ("parent", 1, 64, 131072), ("worker", 320, 960, 1966080)):
        for call in range(1, count + 1):
            for event in ("reserved", "returned"):
                forwards.append({"event": event, "role": role, "calls": call,
                                 "rows": call * 16, "batch_rows": 16,
                                 "call_cap": call_cap, "row_cap": row_cap})

    arm = {"training_starts": 1, "update_attempts": 5,
           "reserved_transitions": 5120, "step_calls": 320,
           "actual_transitions": 5120, "completed_updates": 5,
           "optimized_transitions": 5120, "optimizer_steps": 25,
           "optimizer_step_attempts": 25, "last_guard_passed_update": 5,
           "status": "BUDGET_COMPLETE", "synthetic_business_field": "preserve-me"}
    ledger = {"status": "ACTIVE", "synthetic_history": ["inert"],
              "arms": {"fixed": arm},
              "evaluation": {"episode_attempts": 0, "reserved_transitions": 0,
                             "step_calls": 0, "actual_transitions": 0, "panels": {}}}
    optimizer = [{"epoch": epoch, "step_in_update": step, "lr": [3e-5]}
                 for epoch in range(1, 6) for step in range(1, 6)]
    updates = [
        {"epoch": epoch, "transitions": epoch * 1024, "completed_updates": epoch,
         "profile": "otter_source_batched_v1", "guard": "OK",
         "model_device": "cuda:0", "optimizer_device": "cuda:0",
         "budget": {**arm, "completed_updates": epoch,
                    "actual_transitions": epoch * 1024,
                    "optimizer_steps": epoch * 5}}
        for epoch in range(1, 6)
    ]
    checkpoints = []
    for update in range(6):
        row = {"update": update, "checkpoint": f"u{update:03d}.pth",
               "model": f"{update + 101:064x}"}
        if update:
            row.update(technical_pass=True, kl_pass=True)
        checkpoints.append(row)
    return {"summary": {"run_completed": True, "actual_transitions": 5120,
                        "completed_updates": 5, "optimizer_steps": 25},
            "ledger": ledger, "physics": physics, "solves": solves,
            "forwards": forwards, "optimizer": optimizer, "updates": updates,
            "checkpoints": checkpoints}


def _write_fixture(root, data, corrupt_optimizer=False):
    """Write actual JSON, JSONL, and harmless checkpoint files below root."""
    output = root / "fixed"
    output.mkdir()
    (output / "summary.json").write_text(json.dumps(data["summary"]))
    (root / "budget.json").write_text(json.dumps(data["ledger"]))
    mapping = (("native_physics", "physics"), ("solve_receipts", "solves"),
               ("forward_receipts", "forwards"), ("optimizer_steps", "optimizer"),
               ("updates", "updates"), ("checkpoints", "checkpoints"))
    for filename, key in mapping:
        content = "".join(json.dumps(row) + "\n" for row in data[key])
        if filename == "optimizer_steps" and corrupt_optimizer:
            content += "{truncated\n"
        (output / f"{filename}.jsonl").write_text(content)
    for update in range(6):
        name = f"u{update:03d}.pth"
        payload = f"inert synthetic checkpoint {name}".encode()
        (output / name).write_bytes(payload)
        data["checkpoints"][update]["sha256"] = hashlib.sha256(payload).hexdigest()
    (output / "final.pth").write_bytes(b"independent inert synthetic final checkpoint")
    (output / "checkpoints.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in data["checkpoints"])
    )
    return output


def _settle_and_read(output, exit_code=0):
    """Run actual file settlement and return its result plus persisted evidence."""
    result = RUNTIME.settle_otter_worker_exit(str(output), exit_code)
    saved = json.loads((output / "summary.json").read_text())
    ledger = json.loads((output.parent / "budget.json").read_text())
    return result, saved, ledger


class OtterSettlementFileTests(unittest.TestCase):
    """Exercise settlement against isolated actual stdlib temporary files."""

    def test_valid_file_settlement(self):
        """Accept complete evidence with distinct model-state and file hashes."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = _fixture_data()
            output = _write_fixture(root, data)
            result, saved, ledger = _settle_and_read(output)
            self.assertEqual(result, saved)
            self.assertTrue(result["run_completed"])
            self.assertEqual(result["final_method"], "FULL_PASS")
            self.assertEqual(result["settlement_errors"], [])
            arm = ledger["arms"]["fixed"]
            self.assertEqual((arm["native_solves_observed"],
                              arm["environment_physics_samples_observed"],
                              arm["public_step_calls"]), (1282, 20512, 320))
            self.assertNotEqual(data["checkpoints"][0]["model"],
                                data["checkpoints"][0]["sha256"])
        self.assertFalse(root.exists())

    def test_corrupt_tail_rejected(self):
        """Reject a truncated optimizer tail without losing confirmed usage."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = _fixture_data()
            prior = copy.deepcopy(data["ledger"])
            output = _write_fixture(root, data, corrupt_optimizer=True)
            result, saved, ledger = _settle_and_read(output)
            self.assertEqual(result, saved)
            self.assertFalse(result["run_completed"])
            self.assertEqual(result["final_method"], "NOT_FULL_PASS")
            self.assertTrue(any("optimizer_steps.jsonl" in error
                                for error in result["settlement_errors"]))
            self.assertEqual(result["native_solves_observed"], 1282)
            for key, value in prior["arms"]["fixed"].items():
                self.assertEqual(ledger["arms"]["fixed"][key], value)
            self.assertEqual(ledger["synthetic_history"], prior["synthetic_history"])
        self.assertFalse(root.exists())

    def test_wrong_checkpoint_hash_rejected(self):
        """Reject a checkpoint changed after its receipt digest was recorded."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = _write_fixture(root, _fixture_data())
            (output / "u003.pth").write_bytes(b"mutated inert checkpoint")
            result, saved, _ = _settle_and_read(output)
            self.assertEqual(result, saved)
            self.assertFalse(result["run_completed"])
            self.assertEqual(result["final_method"], "NOT_FULL_PASS")
            self.assertTrue(any("checkpoint" in error.lower()
                                for error in result["settlement_errors"]))
        self.assertFalse(root.exists())

    def test_partial_consumption_conservative(self):
        """Charge a third reservation but report only two completed solves."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = _fixture_data()
            data["physics"] = data["physics"][:1]
            data["solves"] = data["solves"][:5]
            output = _write_fixture(root, data)
            result, saved, ledger = _settle_and_read(output, 75)
            self.assertEqual(result, saved)
            self.assertFalse(result["run_completed"])
            self.assertEqual(result["final_method"], "NOT_FULL_PASS")
            self.assertEqual((result["native_solves_observed"],
                              result["environment_physics_samples_observed"],
                              result["native_solves_reserved"]), (2, 32, 3))
            self.assertEqual(ledger["arms"]["fixed"]["native_solves_observed"], 2)
        self.assertFalse(root.exists())

    def test_first_error_preserved(self):
        """Preserve the worker's original error when file validation also fails."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = _fixture_data()
            data["summary"].update(run_completed=False,
                                   runtime_error="original worker failure")
            output = _write_fixture(root, data, corrupt_optimizer=True)
            result, saved, ledger = _settle_and_read(output)
            self.assertEqual(result, saved)
            self.assertFalse(result["run_completed"])
            self.assertEqual(result["runtime_error"], "original worker failure")
            self.assertTrue(result["settlement_errors"])
            self.assertEqual(ledger["arms"]["fixed"]["native_solves_observed"], 1282)
        self.assertFalse(root.exists())

    def test_prior_ledger_not_lowered(self):
        """Retain higher prior maxima and unrelated ledger fields on failure."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = _fixture_data()
            data["physics"] = data["physics"][:1]
            data["solves"] = data["solves"][:5]
            prior = {"native_solves_observed": 1400, "native_solves_reserved": 1401,
                     "environment_physics_samples_observed": 22400,
                     "public_step_calls": 400}
            data["ledger"]["arms"]["fixed"].update(prior)
            unrelated = copy.deepcopy(data["ledger"]["synthetic_history"])
            output = _write_fixture(root, data)
            result, saved, ledger = _settle_and_read(output, 75)
            self.assertEqual(result, saved)
            self.assertFalse(result["run_completed"])
            self.assertEqual(result["final_method"], "NOT_FULL_PASS")
            for key, value in prior.items():
                self.assertEqual(ledger["arms"]["fixed"][key], value)
            self.assertEqual(ledger["synthetic_history"], unrelated)
            self.assertEqual(ledger["arms"]["fixed"]["synthetic_business_field"],
                             "preserve-me")
        self.assertFalse(root.exists())


if __name__ == "__main__":
    print("Running synthetic software evidence fixtures only")
    unittest.main()
