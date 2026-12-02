"""Focused regressions for non-native calibration and held-out evaluation."""
import importlib.util
import subprocess
from pathlib import Path

import pytest


ROOT = Path(__file__).parents[2]
MODULE = ROOT / "scripts/landing/mpc_wait_value_wait_calibration.py"
SPEC = importlib.util.spec_from_file_location("wait_calibration", MODULE)
calibration = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(calibration)


def result(wave):
    """Return a minimal non-native empirical result for split-protocol tests."""
    return {"wave": wave, "native_admission": False,
            "conditional_empirical": {"position_error_max_m": 1.0},
            "observed_command_domain": {"minimum": [0.0] * 4, "maximum": [1.0] * 4},
            "provenance": {"registration": {"sha256": "a" * 64}}}


def test_freeze_is_empirical_and_not_a_bound():
    """Freeze 64211 estimates without converting a one-wave maximum into a bound."""
    frozen = calibration.freeze_calibration(result(64211))
    assert "bounds" not in frozen
    assert frozen["model_bounds"] == "UNKNOWN"
    assert frozen["guarantee"] is False and frozen["native_admission"] is False
    with pytest.raises(ValueError):
        calibration.freeze_calibration(result(64212))


def test_heldout_waves_require_frozen_calibration():
    """Keep calibration and each permitted held-out wave explicitly separated."""
    frozen = calibration.freeze_calibration(result(64211))
    checked = calibration.validate_heldout(result(64212), frozen)
    assert checked["within_calibration_estimates"] == {"position_error_max_m": True}
    assert checked["model_bounds"] == "UNKNOWN" and checked["native_admission"] is False
    with pytest.raises(ValueError):
        calibration.validate_heldout(result(64211), frozen)


def test_frozen_payload_and_command_domain_fail_closed():
    """Reject calibration tampering and held-out commands outside observed coverage."""
    frozen = calibration.freeze_calibration(result(64211))
    frozen["conditional_empirical_estimates"]["position_error_max_m"] = 2.0
    with pytest.raises(ValueError, match="payload hash"):
        calibration.validate_heldout(result(64212), frozen)
    frozen = calibration.freeze_calibration(result(64211))
    outside = result(64212)
    outside["observed_command_domain"]["maximum"][2] = 1.1
    with pytest.raises(ValueError, match="command"):
        calibration.validate_heldout(outside, frozen)


def test_scored_wave_and_wrong_model_fail_closed(tmp_path):
    """Exclude scored data and reject a model whose frozen file identity is wrong."""
    wrong = tmp_path / "model.json"
    wrong.write_text('{"mass_kg":1,"root_link_to_com_m":[0,0,0],'
                     '"inertia_kg_m2":[[1,0,0],[0,1,0],[0,0,1]]}')
    with pytest.raises(ValueError):
        calibration._model(wrong)
    with pytest.raises(ValueError):
        calibration.evaluate_run(tmp_path / "missing", tmp_path / "missing",
                                 tmp_path / "missing", wrong, 64200)


def test_registration_descriptions_are_read_only_and_distinct():
    """Prove the old default and three new identities without creating run roots."""
    script = ROOT / "scripts/landing/register_mpc_wait_value_acquisition.py"
    old = subprocess.check_output(["/usr/bin/python3", "-B", str(script), "--describe"], text=True)
    calibration_run = subprocess.check_output(
        ["/usr/bin/python3", "-B", str(script), "--describe-run", "64211"], text=True)
    validation_run = subprocess.check_output(
        ["/usr/bin/python3", "-B", str(script), "--describe-run", "64212"], text=True)
    assert '"scene": "w64210-i62210-d090"' in old
    assert "CALIBRATION" in calibration_run and "w64211-i62210-d090" in calibration_run
    assert "INDEPENDENT_VALIDATION" in validation_run and "w64212-i62210-d090" in validation_run
