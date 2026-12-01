"""Recording-only unit checks for the software-stage MPC adapter."""

import importlib.util
from pathlib import Path
import sys
import unittest


MODULE_PATH = Path(__file__).parents[2] / "scripts/landing/mpc_wait_value_adapter.py"
SPEC = importlib.util.spec_from_file_location("mpc_wait_value_adapter", MODULE_PATH)
ADAPTER = importlib.util.module_from_spec(SPEC)
assert SPEC.loader
sys.modules[SPEC.name] = ADAPTER
SPEC.loader.exec_module(ADAPTER)


class AdapterTest(unittest.TestCase):
    """Verify SI frame transforms, the planning period, and exact one-shot tokens."""

    def test_frames_and_ticks(self):
        """Wrong handedness or rounded scheduling must fail this test."""
        self.assertEqual(ADAPTER.enu_to_ned([1, 2, 3]), (2, 1, -3))
        self.assertEqual(ADAPTER.flu_to_frd([1, 2, 3]), (1, -2, -3))
        calls = []
        ADAPTER.advance_wait_ticks(lambda: calls.append(1), .01, .05)
        self.assertEqual(len(calls), 5)
        with self.assertRaises(ValueError):
            ADAPTER.advance_wait_ticks(lambda: None, .013, .05)

    def test_exact_one_shot_tokens(self):
        """A changed time in the same generation or a second consume is rejected."""
        gate = ADAPTER.TokenGate()
        token = gate.query(1, .05)
        with self.assertRaises(RuntimeError):
            gate.query(1, .10)
        gate.consume(token)
        with self.assertRaises(RuntimeError):
            gate.consume(token)


if __name__ == "__main__":
    unittest.main()
