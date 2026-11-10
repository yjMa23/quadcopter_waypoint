"""Acceptance checks for measured deck motion and contact, independent of Isaac Sim imports."""

import math


def qualify_probe(summary: dict) -> dict:
    """Return qualification/reasons from all six A/B cases; tolerances measure tracking, not landing success."""
    reasons = []
    scenarios = ("static", "translation", "heave", "rotation", "mixed", "separation")
    modes = ("policy_rate_absolute_v0", "physics_rate_kinematic_v1")
    limits = {
        "max_analytic_position_error_m": 1.0e-5,
        "max_analytic_orientation_error_rad": 1.0e-4,
        "max_fd_velocity_error_mps": 1.0e-4,
        "max_fd_angular_velocity_error_radps": 2.0e-4,
    }
    for scenario in scenarios:
        for mode in modes:
            cases = [c for c in summary["cases"] if c["scenario"] == scenario and c["mode"] == mode]
            if len(cases) != 1:
                reasons.append(f"Missing or duplicate case: {scenario}/{mode}")
                continue
            metrics = cases[0]["env_metrics"]
            if sorted(m["env_id"] for m in metrics) != list(range(summary["num_envs"])):
                reasons.append(f"Incomplete environment coverage: {scenario}/{mode}")
            if mode != "physics_rate_kinematic_v1":
                continue
            for metric in metrics:
                label = f"{scenario}/env_{metric['env_id']}"
                for key, tolerance in limits.items():
                    value = metric[key]
                    if not math.isfinite(value) or value < 0.0 or value > tolerance:
                        reasons.append(f"{label}: {key}={value} exceeds {tolerance}")
                if scenario == "separation":
                    if not metric["separation_detected"]:
                        reasons.append(f"{label}: physical separation not detected")
                elif metric["contact_fraction"] != 1.0:
                    reasons.append(f"{label}: contact was interrupted")
    return {"qualified": not reasons, "reasons": reasons, "measurement_limits": limits}
