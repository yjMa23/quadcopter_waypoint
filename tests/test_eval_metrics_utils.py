# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import importlib.util
import math
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts" / "rl_games" / "eval_metrics_utils.py"
SPEC = importlib.util.spec_from_file_location("eval_metrics_utils", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
metrics_utils = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(metrics_utils)


class EvalMetricsUtilsTest(unittest.TestCase):
    def test_live_tensor_reference_changes_after_reset(self):
        state = torch.tensor([[1.0, 2.0, 3.0]])
        live_reference = state
        terminal_snapshot = state.clone()

        state.zero_()

        self.assertEqual(live_reference.tolist(), [[0.0, 0.0, 0.0]])
        self.assertEqual(terminal_snapshot.tolist(), [[1.0, 2.0, 3.0]])

    def test_terminal_latch_has_priority(self):
        self.assertEqual(metrics_utils.select_terminal_value(-0.21, 0.0, True), -0.21)
        self.assertEqual(metrics_utils.select_terminal_value(-0.21, 0.0, False), 0.0)

    def test_px4_hierarchical_diagnostics_are_optional(self):
        legacy_task = SimpleNamespace()
        self.assertFalse(metrics_utils.has_px4_hierarchical_diagnostics(legacy_task))

        m2_task = SimpleNamespace(
            **{
                attr_name: object()
                for attr_name in (
                    *metrics_utils.PX4_HIERARCHICAL_SCALAR_LATCHES.values(),
                    *metrics_utils.PX4_HIERARCHICAL_VECTOR_LATCHES.values(),
                )
            }
        )
        self.assertTrue(metrics_utils.has_px4_hierarchical_diagnostics(m2_task))
        delattr(m2_task, "_last_controller_runtime_ms_p95")
        self.assertFalse(metrics_utils.has_px4_hierarchical_diagnostics(m2_task))

    def test_continuous_stage_diagnostics_are_optional_and_complete(self):
        legacy_task = SimpleNamespace()
        self.assertFalse(metrics_utils.has_continuous_stage_diagnostics(legacy_task))

        continuous_task = SimpleNamespace(
            **{attr_name: object() for attr_name in metrics_utils.CONTINUOUS_STAGE_SCALAR_LATCHES.values()}
        )
        self.assertTrue(metrics_utils.has_continuous_stage_diagnostics(continuous_task))
        delattr(continuous_task, "_last_stage_mean")
        self.assertFalse(metrics_utils.has_continuous_stage_diagnostics(continuous_task))

    def test_continuous_stage_sanity_summary_preserves_physical_and_stage_metrics(self):
        common_controller = {
            "controller_acceleration_saturation_ratio": 0.0,
            "controller_tilt_saturation_ratio": 0.0,
            "controller_thrust_saturation_ratio": 0.0,
            "controller_body_rate_saturation_ratio": 0.0,
            "controller_moment_saturation_ratio": 0.0,
        }
        episodes = [
            {
                **common_controller,
                "normalized_return": -0.4,
                "settled_landing": False,
                "success": False,
                "time_out": True,
                "deck_miss": False,
                "hard_contact": False,
                "ground_crash": False,
                "terminal_xy_error": 0.6,
                "terminal_normal_relative_speed": -0.10,
                "terminal_tangential_relative_speed": 0.20,
                "terminal_relative_angular_speed": 0.03,
                "terminal_body_deck_normal_angle": 0.04,
                "max_contact_impulse": 0.0,
                "stage_mean": 0.4,
                "stage_std": 0.05,
                "stage_min": 0.1,
                "stage_max": 0.5,
                "stage_variation": 0.8,
                "stage_saturation_ratio": 0.0,
                "reference_saturation_ratio": 0.01,
                "controller_velocity_tracking_error_mean": 0.06,
                "controller_velocity_tracking_error_max": 0.2,
                "terminal_alpha_mean": 0.01,
                "terminal_alpha_max": 0.03,
                "terminal_attitude_conflict_mean": 0.04,
                "terminal_tilt_saturation_ratio": 0.0,
                "attitude_reference_rate_max": 0.8,
                "action_stage_mean": -0.1,
                "action_stage_std": 0.1,
                "action_stage_abs_max": 0.4,
            },
            {
                **common_controller,
                "normalized_return": -0.2,
                "settled_landing": False,
                "success": False,
                "time_out": False,
                "deck_miss": False,
                "hard_contact": False,
                "ground_crash": False,
                "terminal_xy_error": 0.4,
                "terminal_normal_relative_speed": 0.06,
                "terminal_tangential_relative_speed": 0.10,
                "terminal_relative_angular_speed": 0.05,
                "terminal_body_deck_normal_angle": 0.02,
                "max_contact_impulse": 0.0,
                "stage_mean": 0.5,
                "stage_std": 0.07,
                "stage_min": 0.1,
                "stage_max": 0.6,
                "stage_variation": 1.0,
                "stage_saturation_ratio": 0.0,
                "reference_saturation_ratio": 0.03,
                "controller_velocity_tracking_error_mean": 0.08,
                "controller_velocity_tracking_error_max": 0.3,
                "terminal_alpha_mean": 0.02,
                "terminal_alpha_max": 0.05,
                "terminal_attitude_conflict_mean": 0.06,
                "terminal_tilt_saturation_ratio": 0.0,
                "attitude_reference_rate_max": 1.0,
                "action_stage_mean": -0.2,
                "action_stage_std": 0.2,
                "action_stage_abs_max": 0.6,
            },
        ]

        summary = metrics_utils.summarize_continuous_stage_sanity(episodes)
        self.assertAlmostEqual(summary["normalized_return_mean"], -0.3)
        self.assertAlmostEqual(summary["timeout_rate"], 0.5)
        self.assertAlmostEqual(summary["terminal_xy_error_mean"], 0.5)
        self.assertAlmostEqual(summary["terminal_normal_relative_speed_abs_mean"], 0.08)
        self.assertAlmostEqual(summary["stage_mean"], 0.45)
        self.assertAlmostEqual(summary["stage_variation"], 0.9)
        self.assertAlmostEqual(summary["reference_saturation_ratio"], 0.02)
        self.assertAlmostEqual(summary["velocity_tracking_error_mean"], 0.07)
        self.assertAlmostEqual(summary["controller_saturation_ratio_mean"], 0.0)
        self.assertAlmostEqual(summary["action_stage_mean"], -0.15)

    def test_pad_speed_bucket_boundaries(self):
        cases = {
            0.0: "0.00-0.05",
            0.049999: "0.00-0.05",
            0.05: "0.05-0.10",
            0.099999: "0.05-0.10",
            0.10: "0.10-0.15",
            0.149999: "0.10-0.15",
            0.15: ">=0.15",
        }
        for speed, expected in cases.items():
            with self.subTest(speed=speed):
                self.assertEqual(metrics_utils.pad_speed_bucket(speed), expected)

    def test_deck_tilt_bucket_boundaries(self):
        cases = {
            math.radians(0.0): "0-2deg",
            math.radians(1.999): "0-2deg",
            math.radians(2.0): "2-4deg",
            math.radians(3.999): "2-4deg",
            math.radians(4.0): "4-6deg",
            math.radians(5.999): "4-6deg",
            math.radians(6.0): ">=6deg",
        }
        for tilt, expected in cases.items():
            with self.subTest(tilt=tilt):
                self.assertEqual(metrics_utils.deck_tilt_bucket(tilt), expected)

    def test_deck_angular_speed_bucket_boundaries(self):
        cases = {
            0.0: "0.00-0.04",
            0.03999: "0.00-0.04",
            0.04: "0.04-0.08",
            0.07999: "0.04-0.08",
            0.08: "0.08-0.12",
            0.11999: "0.08-0.12",
            0.12: ">=0.12",
        }
        for speed, expected in cases.items():
            with self.subTest(speed=speed):
                self.assertEqual(metrics_utils.deck_angular_speed_bucket(speed), expected)

    def test_touchdown_summary_uses_successful_episodes_only(self):
        episodes = [
            {
                "success": True,
                "align_success": True,
                "crash": False,
                "time_out": False,
                "touchdown_distance": 0.05,
            },
            {
                "success": False,
                "align_success": True,
                "crash": True,
                "time_out": False,
                "touchdown_distance": 99.0,
            },
        ]
        summary = metrics_utils.summarize_ship_landing(episodes)
        self.assertAlmostEqual(summary["touchdown_distance_mean"], 0.05)
        self.assertAlmostEqual(summary["touchdown_distance_p95"], 0.05)

    def test_empty_success_set_returns_nan(self):
        episodes = [
            {
                "success": False,
                "align_success": False,
                "crash": False,
                "time_out": True,
                "touchdown_distance": 0.0,
            }
        ]
        summary = metrics_utils.summarize_ship_landing(episodes)
        self.assertTrue(math.isnan(summary["touchdown_distance_mean"]))
        self.assertTrue(math.isnan(summary["touchdown_distance_p95"]))


if __name__ == "__main__":
    unittest.main()
