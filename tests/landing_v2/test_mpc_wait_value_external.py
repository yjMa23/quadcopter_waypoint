"""Regression cases for a clocked pair and one unmodified actuator authority."""
import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/landing"))
import run_mpc_wait_value_pairs as runner

bridge_file = next((ROOT / "source").rglob("mpc_wait_value/isaac_bridge.py"))
spec = importlib.util.spec_from_file_location("single_owner", bridge_file)
bridge = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = bridge
spec.loader.exec_module(bridge)


class ExternalTest(unittest.TestCase):
    """Exercise the real pairing gate and the simulator's bounded rate law."""

    def test_mismatched_prefix_prevents_both_actions(self):
        """A mismatch in hidden state must prevent either branch's first decision."""
        with self.assertRaisesRegex(ValueError, "prefix"):
            runner.check_prefix({"tick": 5, "sha256": "a"*64}, {"tick": 5, "sha256": "b"*64})

    def test_missing_replayed_prefix_is_reported_without_starting_a_branch(self):
        """A requested scientific pair requires two measured prefix receipts before any choice."""
        self.assertEqual(runner.prefix_blocker(None, None), "MISSING_BOTH_LIVE_RESET_PREFIXES")
        good = {"tick": 5, "sha256": "a"*64}
        self.assertIsNone(runner.prefix_blocker(good, good))
        self.assertEqual(runner.prefix_blocker(good, dict(good, tick=10)),
                         "DIVERGENT_LIVE_RESET_PREFIXES")

    def test_repeated_prefix_is_idempotent_and_requires_all_ticks(self):
        """Hidden-state mutation, skipped ticks and backwards time cannot be accepted."""
        first, second = bridge.PrefixHistory(), bridge.PrefixHistory()
        a = first.append(0, {"pending_sensor": [1]})
        self.assertEqual(a, first.append(0, {"pending_sensor": [1]}))
        self.assertEqual(a, second.append(0, {"pending_sensor": [1]}))
        with self.assertRaises(ValueError):
            first.append(0, {"pending_sensor": [2]})
        with self.assertRaises(ValueError):
            first.append(2, {})
        self.assertNotEqual(first.append(1, {"solver": "a"}), second.append(1, {"solver": "b"}))
        with self.assertRaises(ValueError):
            first.append(0, {"pending_sensor": [1]})

    def test_rng_snapshot_contains_state_and_does_not_draw(self):
        """A real CPU Torch draw changes its stream without advancing Python or NumPy."""
        import torch
        initial = torch.get_rng_state()
        try:
            before = bridge.rng_state()
            self.assertEqual(before, bridge.rng_state())
            torch.rand(1)
            after = bridge.rng_state()
            self.assertNotEqual(after["torch_cpu"], before["torch_cpu"])
            self.assertEqual(after["python"], before["python"])
            self.assertEqual(after["numpy"], before["numpy"])
        finally:
            torch.set_rng_state(initial)

    def test_both_clocks_must_advance(self):
        """An extra deck step and a skipped native solve independently invalidate a tick."""
        for driver_after, native_after in ((.02, 1), (.01, 0)):
            with self.assertRaises(RuntimeError):
                bridge.check_tick(0., driver_after, 0, native_after)

    def test_material_point_velocity(self):
        """Rotating both bodies changes contact velocity relative to the moving deck."""
        a = {"p": [0, 0, 1], "v": [0, 0, -1], "w": [0, 1, 0]}
        b = {"p": [0, 0, 0], "v": [1, 0, 0], "w": [0, 0, 1]}
        vn, vt = bridge.point_speed([1, 0, 0], a, b, [0, 0, 1])
        self.assertAlmostEqual(vn, -2)
        self.assertAlmostEqual(vt, 5**.5)


if __name__ == "__main__":
    unittest.main()
