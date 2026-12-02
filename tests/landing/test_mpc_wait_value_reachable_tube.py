"""Boundary tests for the causal free-flight reachable-tube diagnostic."""
import importlib.util
import math
from pathlib import Path
import unittest


PATH = Path(__file__).parents[2] / "scripts/landing/mpc_wait_value_reachable_tube.py"
SPEC = importlib.util.spec_from_file_location("reachable_tube", PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class ReachableTubeTest(unittest.TestCase):
    """Verify source-age, continuous-cell, geometry, and fail-closed semantics."""

    def test_envelope_arithmetic_and_monotonicity(self):
        """The documented acceleration and energy inequalities define the radii."""
        zero = MODULE.body_freeflight_envelope(0, [0, 0, 0])
        self.assertEqual(zero, {"position_radius_m": 0.0, "attitude_radius_rad": 0.0})
        low = MODULE.body_freeflight_envelope(.01, [1, 2, 3])
        high = MODULE.body_freeflight_envelope(.02, [1, 2, 3])
        self.assertLess(low["position_radius_m"], high["position_radius_m"])
        self.assertLessEqual(low["attitude_radius_rad"], high["attitude_radius_rad"])
        self.assertLessEqual(high["attitude_radius_rad"], math.pi)

    def test_invalid_inputs(self):
        """Booleans, malformed vectors, negative time, and nonfinite data are rejected."""
        for args in ((True, [0, 0, 0]), (-1, [0, 0, 0]),
                     (.1, [0, 0]), (.1, [0, math.nan, 0])):
            with self.assertRaises((TypeError, ValueError)):
                MODULE.body_freeflight_envelope(*args)

    def test_world_omega_uses_body_inertia_axes(self):
        """A 90 degree body-to-world rotation maps world X onto body Z."""
        q = [math.sqrt(.5), 0, math.sqrt(.5), 0]
        actual = MODULE.world_omega_to_body(q, [1, 0, 0])
        for value, expected in zip(actual, [0, 0, 1]):
            self.assertAlmostEqual(value, expected)
        for bad_q, bad_w in (([0, 0, 0, 0], [1, 0, 0]),
                             ([1, 0, 0, math.nan], [1, 0, 0]),
                             ([1, 0, 0, 0], [1, 0])):
            with self.assertRaises(ValueError):
                MODULE.world_omega_to_body(bad_q, bad_w)

    def test_spectral_derivative_bounds_and_validation(self):
        """Spectral sums use omega powers and reject invalid shapes and values."""
        self.assertEqual(MODULE.spectral_derivative_bounds(
            [2, 3], [[1, 0, 0, 0, 0, 0], [2, 0, 0, 0, 0, 0]]),
            [[3, 0, 0, 0, 0, 0], [8, 0, 0, 0, 0, 0], [22, 0, 0, 0, 0, 0]])
        for omega, amplitudes in (([], []), ([-1], [[1]*6]),
                                  ([1], [[1]*5]), ([1], [[math.inf]*6]),
                                  ([1], [[-1]*6])):
            with self.assertRaises(ValueError):
                MODULE.spectral_derivative_bounds(omega, amplitudes)

    def test_cells_use_source_age_and_cover_closed_intervals(self):
        """Five adjoining intervals use the far endpoint from source time."""
        cells = MODULE.continuous_wait_cells(.02, [0, 0, 0])
        self.assertEqual(len(cells), 5)
        self.assertEqual(cells[0]["source_horizon_start_s"], .02)
        for left, right in zip(cells, cells[1:]):
            self.assertAlmostEqual(left["source_horizon_end_s"], right["source_horizon_start_s"])
        self.assertAlmostEqual(cells[-1]["source_horizon_end_s"], .07)
        interior = MODULE.body_freeflight_envelope(.065, [0, 0, 0])
        self.assertLessEqual(interior["position_radius_m"], cells[-1]["position_radius_m"])

    def test_rotating_frame_proxy_and_edge_boundary(self):
        """Identity geometry preserves the actual negative 0.035 m proxy offset."""
        p = MODULE.proxy_deck_position([.25, 0, 0], [1, 0, 0, 0],
                                       [0, 0, 0], [1, 0, 0, 0])
        self.assertEqual(p, (.25, 0.0, -.035))
        self.assertEqual(MODULE.proxy_edge_margin(p, 0), 0)
        self.assertLess(MODULE.proxy_edge_margin(p, .001), 0)

    def test_continuous_margin_includes_start_when_motion_moves_inward(self):
        """An inward-moving segment retains its more dangerous start geometry."""
        start = (.249, 0, -.035)
        end = (.20, 0, -.035)
        self.assertAlmostEqual(MODULE.continuous_proxy_edge_margin(start, end, 0), .001)
        self.assertLess(MODULE.continuous_proxy_edge_margin(start, end, .002), 0)
        self.assertAlmostEqual(MODULE.continuous_proxy_edge_margin(end, start, .001), 0)

    def test_report_cannot_admit_without_deck_and_geometry(self):
        """Missing qualified evidence is unobservable, never a native positive or no-action proof."""
        report = MODULE.build_report(MODULE.DEFAULT_CAMPAIGN)
        self.assertEqual(report["status"], "UNOBSERVABLE")
        self.assertIsNone(report["native_wait_legal"])
        self.assertTrue(report["full_relative_tube_available"])
        self.assertEqual(report["deck_bound"]["status"],
                         "CONDITIONAL_ANALYTIC_MODEL_ONLY")
        self.assertFalse(report["decision_semantics"]["no_legal_actions"])
        self.assertEqual([wave["responses"] for wave in report["waves"]], [199] * 4)


if __name__ == "__main__":
    unittest.main()
