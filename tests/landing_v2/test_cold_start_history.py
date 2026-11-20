"""Offline regressions for recorded CPU cold-start pulses and delayed observations."""

import json
from pathlib import Path
import sys

import pytest

from quadcopter_waypoint.landing_v2.contracts import OBS_SCHEMA

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "benchmarks/landing_v2/sea_deck_gap_v1"
sys.path.insert(0, str(ROOT / "scripts/landing"))

from _cold_start_checks import vector_error


@pytest.fixture(scope="module")
def startup_archive():
    """Return recorded startup excerpts and the original frozen tolerances."""
    recorded = json.loads((ARCHIVE / "recorded/startup_samples.json").read_text())
    tolerance = json.loads((ARCHIVE / "manifest.json").read_text())["tolerance"]
    return recorded["traces"], tolerance


@pytest.mark.parametrize("trace_name", ["sea_deck_gap_dir000", "archive_cold_h090"])
def test_archived_first_two_solves_are_rejected(startup_archive, trace_name):
    """Catch both measured x-speed pulses despite the fourth solve's clean projection."""
    traces, tolerance = startup_archive
    cold = traces[trace_name]
    first = cold["public_steps"][0]["physics"]
    assert [sample["sample_id"] for sample in first] == [1, 2, 3, 4]
    if trace_name == "archive_cold_h090":
        warm = traces["live_warm_h090"]["public_steps"][0]["physics"]
        clean_x = [sample["velocity"][0][:1] for sample in warm]
    else:
        # The archived 0° run has no matched warm reset. Its recovered third solve
        # provides a conservative local x-speed comparison for the archived pulse.
        clean_x = [first[2]["velocity"][0][:1]] * 4
    residuals = [vector_error(sample["velocity"][0][:1], expected)
                 for sample, expected in zip(first, clean_x, strict=True)]
    assert [i for i, residual in enumerate(residuals, 1)
            if residual > tolerance["native_twist"]] == [1, 2]
    assert [sample["velocity"][0][0] < 0 for sample in first[:2]] == [True, False]
    # Old traces carry deck-frame point errors and velocities. The reset and
    # first solved point projections show the position discontinuity separately.
    e_x = OBS_SCHEMA.slices["e_d"].start
    assert first[0]["error"][0][0] - cold["reset_observation"][e_x] < -.15


@pytest.mark.parametrize("trace_name", ["sea_deck_gap_dir000", "archive_cold_h090"])
def test_archived_pulse_survives_the_causal_delay(startup_archive, trace_name):
    """Verify the fourth control reference and delayed actor input still carry the impulse."""
    traces, tolerance = startup_archive
    first, second = traces[trace_name]["public_steps"]
    # The probe rows store the returned observation, whereas stage evaluation
    # rows store the observation used to choose each action.
    returned_obs = first["observation"][0] if trace_name == "sea_deck_gap_dir000" else second["observation"][0]
    fourth = first["physics"][3]
    second_source = first["physics"][1]
    u_x = OBS_SCHEMA.slices["u_d"].start
    age_s = OBS_SCHEMA.slices["age_s"].start
    assert returned_obs[age_s] == pytest.approx(.02, abs=tolerance["reset_s"])
    assert vector_error([returned_obs[u_x]], second_source["velocity"][0][:1]) <= tolerance["observation"]
    assert vector_error([returned_obs[u_x]], fourth["velocity"][0][:1]) > 10.
    # The fourth command is computed before its solve. It sees the first
    # packet at control time .03 s, while the returned actor input sees #2.
    first_impulse = first["physics"][0]["velocity"][0][0]
    assert fourth["raw_reference"][0][0] == pytest.approx(-first_impulse, abs=.02)
    assert all(abs(sample["raw_reference"][0][0]) < .1 for sample in first["physics"][:3])
