"""Check ordering, coverage, and deterministic common placement before any physical attempt."""

import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/landing"))

from vessel_motion_registration import common_translation, schedule


def test_schedule_pairs_methods_contiguously_without_aliasing_wave_and_initial_seed():
    """Require all 12 product cells and exactly the fixed three methods per cell."""
    scenarios = {
        f"w{wave}-i{initial}-d{direction:03}": dict(
            wave_seed=wave, initial_state_seed=initial, direction_deg=direction,
            scene_fingerprint=f"{wave}/{initial}/{direction}",
        )
        for wave in (64000, 64001) for initial in (62000, 62003) for direction in (0, 45, 90)
    }
    planned = schedule(scenarios)
    formal = planned["formal"]
    assert len(formal) == len({row["slot"] for row in formal}) == 36
    assert Counter(row["scenario_id"] for row in formal) == Counter(dict.fromkeys(scenarios, 3))
    for i in range(0, 36, 3):
        pair = formal[i:i + 3]
        assert [row["method"] for row in pair] == ["u020", "u020_descent_decoupled", "rules"]
        assert len({row["scene_fingerprint"] for row in pair}) == 1
        assert all(row["seed"] == row["initial_state_seed"] for row in pair)
    assert len(planned["qualification"]) == 2
    assert all(row["max_transitions"] == 5 for row in planned["qualification"])


def test_common_translation_preserves_safe_scenes_and_checks_shared_vertical_window():
    """Use one minimum common altitude offset and reject an impossible geometric placement."""
    assert common_translation(np.array([0.11, 0.30]), np.array([1.3, 1.5])) == 0
    assert common_translation(np.array([-0.03, 0.20]), np.array([1.1, 1.5])) == pytest.approx(0.05)
    with pytest.raises(ValueError, match="flight height"):
        common_translation(np.array([-0.03, 0.20]), np.array([2.47, 1.5]))
