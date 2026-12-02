"""Focused regressions for non-native calibration and held-out evaluation."""
import importlib.util
import json
import hashlib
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


def test_prediction_pairs_use_decision_arrival_and_require_truth():
    """Include sensor age in the horizon and fail when decision-time truth is absent."""
    def packet(tick):
        """Build one consistent physical packet for decision-clock validation."""
        arrival = tick * 0.01
        observation = {"tick": tick, "arrival_time_s": arrival,
                       "source_time_s": arrival - 0.02, "sensor_age_s": 0.02,
                       "body": {"p": [0.0] * 3, "v": [1.0, 0.0, 0.0],
                                "q": [1.0, 0.0, 0.0, 0.0], "w": [0.0] * 3}}
        return {"arrival_time_s": arrival, "source_time_s": arrival - 0.02,
                "sensor_age_s": 0.02, "arrived": observation,
                "record": {"tick": tick, "time_s": arrival,
                           "post_body": {"p": [0.0] * 3,
                                         "q": [1.0, 0.0, 0.0, 0.0]}}}
    continuous = [packet(index + 1) for index in range(6)]
    response = {"observation": continuous[0]["arrived"]}
    observation, truth = calibration._prediction_pairs(continuous, [response])[0]
    assert observation is response["observation"] and truth is continuous[5]["record"]
    horizon = truth["time_s"] - observation["source_time_s"]
    assert horizon == pytest.approx(0.07)
    with pytest.raises(ValueError, match="no truth"):
        calibration._prediction_pairs(continuous[:-1], [response])


def test_prediction_pairs_reject_observation_or_physical_clock_mismatch():
    """Reject forged observations and nonconsecutive truth instead of dropping them."""
    packets = []
    for tick in range(1, 7):
        observation = {"tick": tick, "arrival_time_s": tick * 0.01,
                       "source_time_s": tick * 0.01, "sensor_age_s": 0.0}
        packets.append({"arrival_time_s": tick * 0.01, "source_time_s": tick * 0.01,
                        "sensor_age_s": 0.0, "arrived": observation,
                        "record": {"tick": tick, "time_s": tick * 0.01}})
    forged = dict(packets[0]["arrived"])
    forged["sensor_age_s"] = 0.01
    with pytest.raises(ValueError, match="does not match"):
        calibration._prediction_pairs(packets, [{"observation": forged}])
    packets[3]["record"]["time_s"] += 0.01
    with pytest.raises(ValueError, match="consecutive"):
        calibration._prediction_pairs(packets, [{"observation": packets[0]["arrived"]}])


def test_screen_source_is_resolved_from_registration(tmp_path, monkeypatch):
    """Resolve the historical run beside the screen and reject a changed source hash."""
    screen = tmp_path / "screen.json"
    screen.write_text("{}")
    source = tmp_path / "observed_model_approach_acquisition_01" / "run" / "responses.jsonl"
    source.parent.mkdir(parents=True)
    source.write_text('{"historical":true}\n')
    digest = calibration._sha256(source)
    monkeypatch.setattr(calibration, "SCREEN_RESPONSES_SHA256", digest)
    registration = tmp_path / "otter089_approach_numerical_screen_registration_20261202.json"
    registration.write_text(json.dumps({
        "source_run": "observed_model_approach_acquisition_01",
        "source_responses_sha256": digest}))
    resolved, provenance = calibration._screen_source(screen)
    assert resolved == source and provenance["source_responses_sha256"] == digest
    source.write_text('{"historical":false}\n')
    with pytest.raises(ValueError, match="registration"):
        calibration._screen_source(screen)


def test_registration_requires_owner_exit_seal(tmp_path):
    """Reject a forged adjacent registration not sealed by the owner's exit record."""
    run = tmp_path / "owner" / "run"
    run.mkdir(parents=True)
    arrived = run / "arrived.jsonl"; responses = run / "responses.jsonl"
    arrived.write_text(""); responses.write_text("")
    artifacts = {}
    for name in ("input", "source", "trajectory", "model"):
        path = tmp_path / name
        path.write_text(name)
        artifacts[name] = path
    registration = {"scene": calibration.SCENES[64210],
                    "scenario_id": calibration.SCENES[64210], "output_dir": str(run),
                    "files": {str(path): calibration._sha256(path) for path in artifacts.values()},
                    **{name if name != "input" else "input_manifest": str(path)
                       for name, path in artifacts.items()}}
    registration["source_manifest"] = registration.pop("source")
    path = run.parent / "registration.json"
    path.write_text(json.dumps(registration))
    (run.parent / "owner_exit.json").write_text(json.dumps(
        {"returncode": 0, "registration_sha256": "0" * 64}))
    with pytest.raises(ValueError, match="owner exit"):
        calibration._registration(arrived, responses, 64210)
    seal = hashlib.sha256(path.read_bytes()).hexdigest()
    (run.parent / "owner_exit.json").write_text(json.dumps(
        {"returncode": 0, "registration_sha256": seal}))
    assert calibration._registration(arrived, responses, 64210)["sha256"] == seal
