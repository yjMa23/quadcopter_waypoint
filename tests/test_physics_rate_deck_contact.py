"""Guard probe acceptance against stationary-deck and incomplete-matrix false positives."""

from copy import deepcopy
import json
from pathlib import Path

from quadcopter_waypoint.utils.deck_contact_qualification import qualify_probe


def _summary() -> dict:
    """Return a complete synthetic good matrix; real physics traces are verified separately."""
    cases = []
    for scenario in ("static", "translation", "heave", "rotation", "mixed", "separation"):
        for mode in ("policy_rate_absolute_v0", "physics_rate_kinematic_v1"):
            cases.append({"scenario": scenario, "mode": mode, "env_metrics": [{
                "env_id": 0, "contact_fraction": 1.0, "max_analytic_position_error_m": 0.0,
                "max_analytic_orientation_error_rad": 0.0, "max_fd_velocity_error_mps": 0.0,
                "max_fd_angular_velocity_error_radps": 0.0, "separation_detected": scenario == "separation",
            }]})
    return {"num_envs": 1, "cases": cases}


def test_complete_motion_and_contact_matrix_passes():
    """Accept a full matrix only when movement, twist and genuine separation agree."""
    assert qualify_probe(_summary())["qualified"]


def test_perfect_contact_on_stationary_instead_of_heaving_deck_fails():
    """Reject the observed GPU USD false positive even with uninterrupted contact."""
    summary = _summary()
    heave = next(c for c in summary["cases"] if c["scenario"] == "heave" and c["mode"].endswith("v1"))
    heave["env_metrics"][0]["max_analytic_position_error_m"] = 0.08
    assert not qualify_probe(summary)["qualified"]


def test_incomplete_matrix_or_missing_environment_cannot_pass():
    """Require every scenario and environment, including an independent separation case."""
    summary = _summary()
    assert not qualify_probe({**summary, "cases": summary["cases"][:-1]})["qualified"]
    assert not qualify_probe({**summary, "num_envs": 16})["qualified"]


def test_rotation_twist_and_separation_are_independent_gates():
    """Contact alone cannot hide wrong orientation, inconsistent twist or suppressed separation."""
    for key, value in (("max_analytic_orientation_error_rad", 0.03),
                       ("max_fd_velocity_error_mps", 0.5),
                       ("max_fd_angular_velocity_error_radps", 0.1),
                       ("separation_detected", False)):
        summary = deepcopy(_summary())
        candidate = next(c for c in summary["cases"] if c["scenario"] == "separation" and c["mode"].endswith("v1"))
        candidate["env_metrics"][0][key] = value
        assert not qualify_probe(summary)["qualified"]


def test_saved_cpu_reference_covers_all_scenarios_and_environments():
    """Recheck measured 1/16-env reference summaries without requiring a simulator or checkpoint."""
    evidence = Path(__file__).resolve().parents[1] / "benchmarks/physics_rate_deck_contact_20261109"
    for name in ("cpu_1env", "cpu_16env"):
        summary = json.loads((evidence / f"{name}_summary.json").read_text())
        assert summary["device"] == "cpu"
        assert qualify_probe(summary)["qualified"]


def test_saved_gpu_candidates_cannot_be_promoted_from_contact_or_exit_status():
    """Reject measured GPU USD traces and retain the explicit tensor-backend error."""
    evidence = Path(__file__).resolve().parents[1] / "benchmarks/physics_rate_deck_contact_20261109"
    for name in ("gpu_usd_1env", "gpu_usd_16env"):
        summary = json.loads((evidence / f"{name}_summary.json").read_text())
        assert summary["device"] == "cuda:0"
        assert not qualify_probe(summary)["qualified"]
    error = json.loads((evidence / "gpu_tensor_runtime_error.json").read_text())
    assert not error["qualified"]
    assert "Failed to set rigid body kinematic targets in backend" in error["error"]
