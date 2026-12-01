"""Verify the smoke worker's receipt survives a real process-level Kit shutdown."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT_DIR = Path(__file__).resolve().parents[2] / "scripts/landing"
CHILD = """
import os, sys
from pathlib import Path
from types import SimpleNamespace
from mpc_wait_value_smoke import finish_run
out, status = Path(sys.argv[1]), sys.argv[2]
guard = SimpleNamespace(reserved=8, completed=8)
app = SimpleNamespace(close=lambda: os._exit(0))
if status == 'ERROR':
    try:
        raise RuntimeError('original solver exception')
    finally:
        finish_run(out, guard, dict(status=status), None, app)
else:
    finish_run(out, guard, dict(status=status), None, app)
"""


class SettlementTest(unittest.TestCase):
    """Run the production finalizer in children that can terminate Python immediately."""

    def test_two_periods_have_a_separate_predeclared_budget(self):
        """The second smoke has one fresh launch and two bounded decisions on one fixture."""
        cmd = [sys.executable, "-B", str(SCRIPT_DIR/"mpc_wait_value_smoke.py")]
        first = json.loads(subprocess.check_output(cmd+["--describe"]))
        second = json.loads(subprocess.check_output(cmd+["--describe", "--two-periods"]))
        self.assertNotEqual(first["scope"], second["scope"])
        self.assertEqual(first["budget"]["native_solves"], 8)
        self.assertEqual(second["budget"], dict(first["budget"], native_solves=13,
                                                solver_calls=2, command_ticks=10))

    def test_receipt_survives_immediate_kit_exit(self):
        """An actual os._exit inside Kit close must leave a fully written native result."""
        with tempfile.TemporaryDirectory() as tmp:
            child = subprocess.run([sys.executable, "-B", "-c", CHILD, tmp, "FIVE_COMMAND_TICKS"],
                                   cwd=SCRIPT_DIR, capture_output=True)
            self.assertEqual(child.returncode, 0, child.stderr)
            result = json.loads((Path(tmp)/"completion.json").read_bytes())
            self.assertEqual((result["status"], result["native_completed"]), ("FIVE_COMMAND_TICKS", 8))

    def test_failure_is_preserved_when_kit_would_exit_zero(self):
        """The inherited exception remains visible to the owner as nonzero process status."""
        with tempfile.TemporaryDirectory() as tmp:
            child = subprocess.run([sys.executable, "-B", "-c", CHILD, tmp, "ERROR"],
                                   cwd=SCRIPT_DIR, capture_output=True)
            self.assertNotEqual(child.returncode, 0)
            self.assertIn(b"original solver exception", child.stderr)
            self.assertEqual(json.loads((Path(tmp)/"completion.json").read_bytes())["status"], "ERROR")


if __name__ == "__main__":
    unittest.main()
