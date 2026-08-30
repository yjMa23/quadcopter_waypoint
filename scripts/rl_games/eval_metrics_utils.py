# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Pure-Python helpers shared by quadcopter evaluation and regression tests."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

PAD_SPEED_BUCKETS = ("0.00-0.05", "0.05-0.10", "0.10-0.15", ">=0.15")
DECK_TILT_BUCKETS = ("0-2deg", "2-4deg", "4-6deg", ">=6deg")
DECK_ANGULAR_SPEED_BUCKETS = ("0.00-0.04", "0.04-0.08", "0.08-0.12", ">=0.12")

PX4_HIERARCHICAL_SCALAR_LATCHES = {
    "relative_velocity_reference_norm_mean": "_last_relative_velocity_reference_norm_mean",
    "relative_velocity_reference_norm_p95": "_last_relative_velocity_reference_norm_p95",
    "relative_velocity_reference_norm_max": "_last_relative_velocity_reference_norm_max",
    "reference_saturation_ratio": "_last_reference_saturation_ratio",
    "controller_velocity_tracking_error_mean": "_last_controller_velocity_tracking_error_mean",
    "controller_velocity_tracking_error_max": "_last_controller_velocity_tracking_error_max",
    "controller_acceleration_saturation_ratio": "_last_controller_acceleration_saturation_ratio",
    "controller_tilt_saturation_ratio": "_last_controller_tilt_saturation_ratio",
    "controller_thrust_saturation_ratio": "_last_controller_thrust_saturation_ratio",
    "controller_body_rate_saturation_ratio": "_last_controller_body_rate_saturation_ratio",
    "controller_moment_saturation_ratio": "_last_controller_moment_saturation_ratio",
    "max_desired_tilt": "_last_max_desired_tilt",
    "max_body_rate": "_last_max_body_rate",
    "max_moment": "_last_max_moment",
    "controller_runtime_ms_mean": "_last_controller_runtime_ms_mean",
    "controller_runtime_ms_p95": "_last_controller_runtime_ms_p95",
    "controller_runtime_ms_max": "_last_controller_runtime_ms_max",
    "reward_descent_phase_active_ratio": "_last_reward_descent_phase_active_ratio",
    "can_land_but_reward_gate_inactive_ratio": "_last_can_land_but_reward_gate_inactive_ratio",
    "reward_gate_transition_count": "_last_reward_gate_transition_count",
    "reward_gate_horizontal_error_violation_ratio": "_last_reward_gate_horizontal_error_violation_ratio",
    "reward_gate_horizontal_speed_violation_ratio": "_last_reward_gate_horizontal_speed_violation_ratio",
    "reward_gate_attitude_violation_ratio": "_last_reward_gate_attitude_violation_ratio",
    "reward_gate_too_high_violation_ratio": "_last_reward_gate_too_high_violation_ratio",
}
PX4_HIERARCHICAL_VECTOR_LATCHES = {
    "action_mean": "_last_action_mean",
    "action_std": "_last_action_std",
    "action_abs_max": "_last_action_abs_max",
}
CONTINUOUS_STAGE_SCALAR_LATCHES = {
    "stage_mean": "_last_stage_mean",
    "stage_std": "_last_stage_std",
    "stage_min": "_last_stage_min",
    "stage_max": "_last_stage_max",
    "stage_variation": "_last_stage_variation",
    "stage_saturation_ratio": "_last_stage_saturation_ratio",
    "reference_variation": "_last_reference_variation",
    "terminal_alpha_mean": "_last_terminal_alpha_mean",
    "terminal_alpha_max": "_last_terminal_alpha_max",
    "terminal_tilt_saturation_ratio": "_last_terminal_tilt_saturation_ratio",
    "terminal_attitude_conflict_mean": "_last_terminal_attitude_conflict_mean",
    "terminal_attitude_conflict_max": "_last_terminal_attitude_conflict_max",
    "attitude_reference_rate_max": "_last_attitude_reference_rate_max",
    "contact_relative_angular_speed_max": "_last_contact_relative_angular_speed_max",
    "terminal_relative_angular_speed": "_last_terminal_relative_angular_speed",
}


def has_px4_hierarchical_diagnostics(task: Any) -> bool:
    """Return whether ``task`` exposes the complete optional M2 terminal diagnostic contract."""
    latch_names = tuple(PX4_HIERARCHICAL_SCALAR_LATCHES.values()) + tuple(PX4_HIERARCHICAL_VECTOR_LATCHES.values())
    return all(hasattr(task, name) for name in latch_names)


def has_continuous_stage_diagnostics(task: Any) -> bool:
    """Return whether ``task`` exposes the complete Continuous-Stage episode latch contract."""
    return all(hasattr(task, attr_name) for attr_name in CONTINUOUS_STAGE_SCALAR_LATCHES.values())


def pad_speed_bucket(pad_speed: float) -> str:
    """Return the half-open horizontal pad-speed bucket containing ``pad_speed``."""
    if pad_speed < 0.05:
        return PAD_SPEED_BUCKETS[0]
    if pad_speed < 0.10:
        return PAD_SPEED_BUCKETS[1]
    if pad_speed < 0.15:
        return PAD_SPEED_BUCKETS[2]
    return PAD_SPEED_BUCKETS[3]


def deck_tilt_bucket(tilt_radians: float) -> str:
    """Return the requested first-contact deck-tilt bucket."""
    tilt_degrees = math.degrees(abs(float(tilt_radians)))
    if tilt_degrees < 2.0:
        return DECK_TILT_BUCKETS[0]
    if tilt_degrees < 4.0:
        return DECK_TILT_BUCKETS[1]
    if tilt_degrees < 6.0:
        return DECK_TILT_BUCKETS[2]
    return DECK_TILT_BUCKETS[3]


def deck_angular_speed_bucket(angular_speed: float) -> str:
    """Return a half-open deck angular-speed bucket in rad/s."""
    angular_speed = abs(float(angular_speed))
    if angular_speed < 0.04:
        return DECK_ANGULAR_SPEED_BUCKETS[0]
    if angular_speed < 0.08:
        return DECK_ANGULAR_SPEED_BUCKETS[1]
    if angular_speed < 0.12:
        return DECK_ANGULAR_SPEED_BUCKETS[2]
    return DECK_ANGULAR_SPEED_BUCKETS[3]


def select_terminal_value(latched: Any, fallback: Any, valid: bool) -> Any:
    """Prefer an exact terminal latch and use a pre-step fallback only for legacy tasks."""
    return latched if valid else fallback


def mean_or_nan(values: Iterable[float]) -> float:
    """Compute a mean without dividing by zero or replacing an empty set with a misleading zero."""
    collected = [float(value) for value in values]
    return sum(collected) / len(collected) if collected else float("nan")


def percentile_or_nan(values: Iterable[float], percentile: float) -> float:
    """Compute a linearly interpolated percentile, returning NaN for an empty collection."""
    collected = sorted(float(value) for value in values)
    if not collected:
        return float("nan")
    if not 0.0 <= percentile <= 100.0:
        raise ValueError("percentile must be in [0, 100]")
    if len(collected) == 1:
        return collected[0]
    position = (len(collected) - 1) * percentile / 100.0
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return collected[lower]
    weight = position - lower
    return collected[lower] * (1.0 - weight) + collected[upper] * weight


def successful_values(episodes: Sequence[Mapping[str, Any]], key: str) -> list[float]:
    """Collect one touchdown metric only from episodes explicitly marked successful."""
    return [float(episode[key]) for episode in episodes if bool(episode.get("success", False))]


def summarize_continuous_stage_sanity(episodes: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    """Summarize the fixed S7 physical/stage/controller evidence from per-episode evaluator records."""
    if not episodes:
        return {"episodes": 0.0}

    def rate(key: str) -> float:
        return sum(bool(ep.get(key, False)) for ep in episodes) / len(episodes)

    def values(key: str, *, absolute: bool = False) -> list[float]:
        collected = [float(ep[key]) for ep in episodes if key in ep]
        return [abs(value) for value in collected] if absolute else collected

    def mean(key: str, *, absolute: bool = False) -> float:
        return mean_or_nan(values(key, absolute=absolute))

    def p95(key: str, *, absolute: bool = False) -> float:
        return percentile_or_nan(values(key, absolute=absolute), 95.0)

    controller_saturation_keys = (
        "controller_acceleration_saturation_ratio",
        "controller_tilt_saturation_ratio",
        "controller_thrust_saturation_ratio",
        "controller_body_rate_saturation_ratio",
        "controller_moment_saturation_ratio",
    )
    per_episode_controller_saturation = [
        max(float(ep.get(key, 0.0)) for key in controller_saturation_keys) for ep in episodes
    ]

    return {
        "episodes": float(len(episodes)),
        "normalized_return_mean": mean("normalized_return"),
        "normalized_return_p95": p95("normalized_return"),
        "settled_landing_rate": rate("settled_landing"),
        "landing_success_rate": rate("success"),
        "timeout_rate": rate("time_out"),
        "deck_miss_rate": rate("deck_miss"),
        "hard_contact_rate": rate("hard_contact"),
        "ground_crash_rate": rate("ground_crash"),
        "terminal_xy_error_mean": mean("terminal_xy_error"),
        "terminal_xy_error_p95": p95("terminal_xy_error"),
        "terminal_normal_relative_speed_abs_mean": mean("terminal_normal_relative_speed", absolute=True),
        "terminal_normal_relative_speed_abs_p95": p95("terminal_normal_relative_speed", absolute=True),
        "terminal_tangential_relative_speed_mean": mean("terminal_tangential_relative_speed"),
        "terminal_tangential_relative_speed_p95": p95("terminal_tangential_relative_speed"),
        "terminal_relative_angular_speed_mean": mean("terminal_relative_angular_speed"),
        "terminal_relative_angular_speed_p95": p95("terminal_relative_angular_speed"),
        "terminal_body_deck_normal_angle_mean": mean("terminal_body_deck_normal_angle"),
        "terminal_body_deck_normal_angle_p95": p95("terminal_body_deck_normal_angle"),
        "max_contact_impulse_mean": mean("max_contact_impulse"),
        "max_contact_impulse_p95": p95("max_contact_impulse"),
        "stage_mean": mean("stage_mean"),
        "stage_std": mean("stage_std"),
        "stage_min": mean("stage_min"),
        "stage_max": mean("stage_max"),
        "stage_variation": mean("stage_variation"),
        "stage_saturation_ratio": mean("stage_saturation_ratio"),
        "reference_saturation_ratio": mean("reference_saturation_ratio"),
        "velocity_tracking_error_mean": mean("controller_velocity_tracking_error_mean"),
        "velocity_tracking_error_p95_of_episode_max": p95("controller_velocity_tracking_error_max"),
        "terminal_alpha_mean": mean("terminal_alpha_mean"),
        "terminal_alpha_max": mean("terminal_alpha_max"),
        "terminal_attitude_conflict_mean": mean("terminal_attitude_conflict_mean"),
        "terminal_tilt_saturation_ratio": mean("terminal_tilt_saturation_ratio"),
        "attitude_reference_rate_max_p95": p95("attitude_reference_rate_max"),
        "controller_saturation_ratio_mean": mean_or_nan(per_episode_controller_saturation),
        "controller_saturation_ratio_p95": percentile_or_nan(per_episode_controller_saturation, 95.0),
        "action_stage_mean": mean("action_stage_mean"),
        "action_stage_std": mean("action_stage_std"),
        "action_stage_abs_max": p95("action_stage_abs_max"),
    }


def summarize_ship_landing(episodes: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    """Build the core ship-landing summary from per-episode records."""
    episode_count = len(episodes)
    if episode_count == 0:
        return {
            "episodes": 0.0,
            "landing_success_rate": float("nan"),
            "align_success_rate": float("nan"),
            "crash_rate": float("nan"),
            "timeout_rate": float("nan"),
            "touchdown_distance_mean": float("nan"),
            "touchdown_distance_p50": float("nan"),
            "touchdown_distance_p90": float("nan"),
            "touchdown_distance_p95": float("nan"),
        }

    touchdown_distances = successful_values(episodes, "touchdown_distance")
    return {
        "episodes": float(episode_count),
        "landing_success_rate": sum(bool(ep.get("success", False)) for ep in episodes) / episode_count,
        "align_success_rate": sum(bool(ep.get("align_success", False)) for ep in episodes) / episode_count,
        "crash_rate": sum(bool(ep.get("crash", False)) for ep in episodes) / episode_count,
        "timeout_rate": sum(bool(ep.get("time_out", False)) for ep in episodes) / episode_count,
        "touchdown_distance_mean": mean_or_nan(touchdown_distances),
        "touchdown_distance_p50": percentile_or_nan(touchdown_distances, 50.0),
        "touchdown_distance_p90": percentile_or_nan(touchdown_distances, 90.0),
        "touchdown_distance_p95": percentile_or_nan(touchdown_distances, 95.0),
    }
