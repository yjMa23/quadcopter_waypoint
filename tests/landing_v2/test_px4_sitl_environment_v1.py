"""Tests for the bounded PX4 source and dependency preflight."""

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock


ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = ROOT / "scripts/landing/px4_sitl_environment_v1.py"
SPEC = importlib.util.spec_from_file_location("px4_preflight_test", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class SourceEvaluationTests(unittest.TestCase):
    """Verify strict source identity classification."""

    def test_exact_pins_are_verified(self):
        """Accept only the complete set of exact pinned revisions."""
        result = MODULE.evaluate_sources(dict(MODULE.PINNED_REVISIONS))
        self.assertEqual(result["source_identity_status"], "VERIFIED")
        self.assertEqual(set(result["source_components"].values()), {"VERIFIED"})

    def test_unknown_labels_and_short_sha_mismatch(self):
        """Reject tag, branch, short SHA, and unknown nonempty identities."""
        for identity in ("v1.16.0", "release/1.16", "6ea3539", "unknown"):
            with self.subTest(identity=identity):
                result = MODULE.evaluate_sources({"px4": identity})
                self.assertEqual(result["source_components"]["px4"], "MISMATCH")
                self.assertEqual(result["source_identity_status"], "MISMATCH")

    def test_mismatch_dominates_missing(self):
        """Report aggregate mismatch when another component is absent."""
        result = MODULE.evaluate_sources({"px4": "f" * 40, "agent": None})
        self.assertEqual(result["source_identity_status"], "MISMATCH")
        self.assertEqual(result["source_components"]["agent"], "MISSING")

    def test_partial_and_empty_sources_are_missing(self):
        """Keep partial matches and empty values in the missing state."""
        result = MODULE.evaluate_sources({"px4": MODULE.PINNED_REVISIONS["px4"], "agent": ""})
        self.assertEqual(result["source_identity_status"], "MISSING")
        self.assertEqual(result["source_components"]["px4_msgs"], "MISSING")


class EnvironmentInspectionTests(unittest.TestCase):
    """Verify deterministic, read-only preflight boundaries."""

    def test_default_does_not_discover_sources_or_run_native_gates(self):
        """Leave all source and deployment gates unqualified by default."""
        report = MODULE.inspect_environment()
        self.assertEqual(report["source_identity_status"], "MISSING")
        self.assertEqual(report["observations"]["source_dirs_explicit"], [])
        for gate in ("native_build", "native_transport", "sitl_flight", "terminal_handover"):
            self.assertEqual(report[gate], "NOT_RUN")
        self.assertEqual(report["experiments"], {
            "policy_inference": 0, "rl_attempts": 0, "physics_samples": 0, "training": 0})

    def test_explicit_directory_uses_real_git_head(self):
        """Read HEAD from an explicit local repository without accepting filenames."""
        with tempfile.TemporaryDirectory() as temp_dir:
            subprocess.run(["git", "init", "-q", temp_dir], check=True)
            subprocess.run(["git", "-C", temp_dir, "config", "user.email", "test@example.invalid"], check=True)
            subprocess.run(["git", "-C", temp_dir, "config", "user.name", "Preflight Test"], check=True)
            subprocess.run(["git", "-C", temp_dir, "commit", "--allow-empty", "-q", "-m", "fixture"], check=True)
            head = subprocess.check_output(["git", "-C", temp_dir, "rev-parse", "HEAD"], text=True).strip()
            report = MODULE.inspect_environment({"px4": temp_dir})
        self.assertEqual(report["observations"]["source_heads"]["px4"], head)
        expected = "VERIFIED" if head == MODULE.PINNED_REVISIONS["px4"] else "MISMATCH"
        self.assertEqual(report["source_components"]["px4"], expected)

    @mock.patch.object(MODULE, "_git_head", return_value=None)
    def test_bad_explicit_directory_is_missing(self, _git_head):
        """Treat absent and non-Git explicit directories as missing."""
        with tempfile.TemporaryDirectory() as temp_dir:
            report = MODULE.inspect_environment({"px4": temp_dir, "agent": Path(temp_dir) / "absent"})
        self.assertEqual(report["source_components"]["px4"], "MISSING")
        self.assertEqual(report["source_components"]["agent"], "MISSING")

    @mock.patch.object(MODULE, "_git_head")
    def test_synthetic_pins_never_upgrade_native_gates(self, git_head):
        """Keep execution gates NOT_RUN even if all source HEADs match."""
        git_head.side_effect = lambda path: MODULE.PINNED_REVISIONS[str(path)]
        report = MODULE.inspect_environment({name: name for name in MODULE.PINNED_REVISIONS})
        self.assertEqual(report["source_identity_status"], "VERIFIED")
        self.assertEqual(report["native_build"], "NOT_RUN")
        self.assertEqual(report["sitl_flight"], "NOT_RUN")

    @mock.patch.object(MODULE.shutil, "which", return_value=None)
    def test_missing_executables_are_reported_not_promoted(self, _which):
        """Record absent PATH tools as unmet without asserting execution success."""
        report = MODULE.inspect_environment()
        self.assertTrue(any("px4 is absent" in item for item in report["unmet_prerequisites"]))
        self.assertEqual(report["native_transport"], "NOT_RUN")

    def test_cli_stdout_matches_api_gate_fields(self):
        """Emit parseable finite JSON without requiring an output file."""
        completed = subprocess.run(
            [sys.executable, "-B", str(MODULE_PATH)], check=True, capture_output=True, text=True)
        cli = json.loads(completed.stdout)
        api = MODULE.inspect_environment()
        for key in ("schema_version", "goal", "source_identity_status", "native_build", "sitl_flight"):
            self.assertEqual(cli[key], api[key])


if __name__ == "__main__":
    unittest.main()
