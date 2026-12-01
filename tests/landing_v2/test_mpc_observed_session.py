"""Replay the admitted engineering packets against the pinned real solver in one session."""
import json
import os
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"scripts/landing"))
import mpc_wait_value_adapter as adapter


@unittest.skipUnless(os.getenv("MPC089_COUPLING_RUN") and os.getenv("MPC089_OBSERVED_SOLVER"),
                     "requires original native engineering receipts and pinned numerical solver")
class SessionTest(unittest.TestCase):
    """Require genuine numeric replies on consecutive planning boundaries and reject stale input."""

    def test_real_guard_rejects_runtime_and_unqualified_bounded_constructor(self):
        """The compiled frozen task must return the actual rejection for both archived durations."""
        import run_mpc_wait_value_pairs as runner
        first_run = Path(os.environ["MPC089_COUPLING_RUN"])
        second_run = first_run.parent.parent/"native_feedback_02/run"
        for run, expected in ((first_run, 1), (second_run, 2)):
            evidence = runner.assess_pairs(run)
            self.assertEqual(len(evidence["window_probes"]), expected)
            for probe in evidence["window_probes"]:
                self.assertIn("explicit offline", probe["runtime_window"]["reason"])
                self.assertIn("dynamic receipt validator", probe["observed_bounded_window"]["reason"])
                self.assertFalse(probe["ownership"]["terminal_output_eligible"])
            self.assertFalse(evidence["admitted"])
            self.assertEqual(evidence["performance_denominator"], 0)

    def test_primed_tick_one_then_tick_six(self):
        """Use recorded feedback and adopted SI demand for both distinct planning boundaries."""
        run = Path(os.environ["MPC089_COUPLING_RUN"])
        solve = json.loads((run/"solve.json").read_bytes())
        rows = [json.loads(line) for line in (run/"ticks.jsonl").read_bytes().splitlines()]
        with open(os.devnull, "w") as log, adapter.NumericalSession(os.environ["MPC089_OBSERVED_SOLVER"], log) as session:
            first = session.observe(solve["observation"], solve["previous_control"])
            self.assertEqual(first["control"], solve["result"]["control"])
            second = session.observe(rows[-1]["observed"], first["control"])
            self.assertEqual(second["tick"], 6)
            self.assertTrue(second["solver_called"])
            before_duplicate = session.state_receipt()
            self.assertEqual(second, session.observe(rows[-1]["observed"], first["control"]))
            self.assertEqual(before_duplicate, session.state_receipt())
            self.assertIsNone(second["commit_legal"])
            with self.assertRaisesRegex(RuntimeError, "clock out of order"):
                session.observe(solve["observation"], solve["previous_control"])


if __name__ == "__main__":
    unittest.main()
