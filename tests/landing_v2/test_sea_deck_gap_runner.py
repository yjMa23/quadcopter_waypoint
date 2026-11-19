"""Check the experiment's fail-closed gates without starting Kit."""

import io
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/landing"))
from sea_deck_gap_v1 import Ledger, anchor_errors, slots


def test_registration_and_remaining_budget():
    """Reject duplicate or over-budget admissions before stepping."""
    profiles = {str(i): str(i) for i in (0, 45, 90)}
    assert len(slots(profiles, list(range(62000, 62008)))) == 48
    slot = dict(kind="formal", profile="0", seed=62000, method="u020", slot="formal/0/62000/u020")
    journal = Ledger(io.StringIO(), {"attempts": 59, "formal": 47, "transitions": 14999,
                                    "physical": 63996})
    journal.begin(slot)
    journal.reserve_policy_step()
    for _ in range(4):
        journal.on_physics(.01)
    journal.end()
    with pytest.raises(ValueError, match="cap"):
        journal.begin(slot)


def test_anchor_exact_categories_and_one_solve_events():
    """Accept quantized timing only, with exact terminal categories and event occurrence."""
    row = dict(success=False, reason="deadline", terminated=True, truncated=False,
               first_contact_seen=True, elapsed_s=10.0)
    actual = dict(row=row, metrics={"events_s": {"touch": 8.8}},
                  initial={"observation": [1.0]}, transitions=250)
    expected = dict(row=row, events_s={"touch": 8.81}, initial={"observation": [1.0]},
                    transitions=250)
    assert anchor_errors(actual, expected, {"observation": 1e-5}) == []
    assert anchor_errors(actual, {**expected, "events_s": {"touch": None}},
                         {"observation": 1e-5}) == ["events.touch"]
