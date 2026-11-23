"""Behavioral tests for the archived Otter terminal-entry witness."""

import importlib.util
import json
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "otter_witness", ROOT / "scripts/landing/otter_terminal_entry_witness_v1.py")
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def sample(sample_id, **values):
    """Create a minimal scalar-shaped archived sample for helper tests."""
    row = {"sample_id": sample_id}
    row.update({key: [value] for key, value in values.items()})
    return row


class WitnessBehaviorTest(unittest.TestCase):
    """Exercise time, interval, reset, and frozen archive invariants."""

    def test_episode_time_does_not_use_global_sample_id(self):
        """Episode time must depend on position even when source IDs are large."""
        rows = [(0, sample(9001, contact=True)), (1, sample(9002, contact=True))]
        runs = MODULE._runs(rows, "contact")
        self.assertEqual((runs[0]["start_s"], runs[0]["end_s"]), (0.01, 0.02))
        self.assertEqual((runs[0]["first_sample_id"], runs[0]["last_sample_id"]), (9001, 9002))

    def test_closed_runs_preserve_inclusive_sample_counts(self):
        """A half-open window must contain closed, maximal true run endpoints."""
        rows = [(i, sample(50 + i, safe=value))
                for i, value in enumerate((True, True, False, True))]
        self.assertEqual(MODULE._runs(rows, "safe"), [
            {"start_s": .01, "end_s": .02, "sample_count": 2,
             "first_sample_id": 50, "last_sample_id": 51},
            {"start_s": .04, "end_s": .04, "sample_count": 1,
             "first_sample_id": 53, "last_sample_id": 53},
        ])

    def test_truth_and_estimate_resets_are_independent(self):
        """A truth interruption must not be reported as an estimator interruption."""
        rows = [
            (4, sample(104, safe=True, qualified_support=True, contact=True,
                       estimated_contact=True, load_valid=True)),
            (5, sample(105, safe=False, qualified_support=True, contact=False,
                       estimated_contact=True, load_valid=True)),
            (6, sample(106, safe=False, qualified_support=False, contact=False,
                       estimated_contact=False, load_valid=True)),
        ]
        truth = MODULE._reset_evidence(rows, "safe", ("contact", "safe"))
        estimate = MODULE._reset_evidence(
            rows, "qualified_support", ("estimated_contact", "qualified_support", "load_valid"))
        self.assertEqual([item["sample_id"] for item in truth], [105])
        self.assertEqual([item["sample_id"] for item in estimate], [106])

    def test_recovery_needs_support_seen_and_debounced_loss(self):
        """Raw losses count only after four support and six flying loss samples."""
        flags = [True] * 4 + [False] * 5 + [True] * 4 + [False] * 6
        rows = [sample(200 + i, qualified_support=value, load_valid=True,
                       actual_authority=True, aborted=False)
                for i, value in enumerate(flags)]
        events = MODULE._reconstruct_recoveries(rows)
        self.assertEqual(events, [{"time_s": .19, "sample_id": 218}])

    def test_archived_api_matches_artifact_and_inclusive_hold(self):
        """Pinned traces must rebuild the artifact and credit the first hold interval."""
        result = MODULE.build_witness(ROOT)
        artifact = json.loads((ROOT / "benchmarks/landing_v2/otter_terminal_entry_witness_v1/summary.json")
                              .read_text(encoding="utf-8"))
        self.assertEqual(result, artifact)
        failed = result["cases"][0]
        self.assertAlmostEqual(failed["hold_accumulated_s"], .91)
        self.assertAlmostEqual(failed["hold_deficit_s"], .09)
        self.assertEqual([case["scenario_id"] for case in result["cases"]],
                         [case[0] for case in MODULE.CASES])


if __name__ == "__main__":
    unittest.main()
