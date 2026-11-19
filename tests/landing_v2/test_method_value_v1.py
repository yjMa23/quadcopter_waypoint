"""Regression checks for frozen evaluation slots and step accounting."""

import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/landing"))
from method_value_v1 import Journal, validate_cells


def test_changed_seed_cannot_enter_formal_schedule():
    """Reject a changed seed even if the mutated cell still has 16 entries."""
    root = Path(__file__).resolve().parents[2] / "benchmarks/landing_v2"
    manifest = json.loads((root / "method_value_v1/manifest.json").read_text())
    envelope = json.loads((root / "envelope_v1/plan.json").read_text())
    validate_cells(manifest, envelope)
    manifest["cells"][0]["seeds"][-1] = 4016
    with pytest.raises(ValueError, match="registration"):
        validate_cells(manifest, envelope)


def test_journal_rejects_an_outstanding_or_over_budget_step():
    """A pending call and a 251st call have no journal entry and cannot be executed."""
    stream = io.StringIO()
    task = SimpleNamespace(extras={"physics": [{}, {}, {}, {}]})
    journal = Journal(stream, task)
    key = ("candidate/combined_warm", "combined_warm", 4000)
    journal.active = key
    journal.evaluation_step(*key, returned=False)
    with pytest.raises(ValueError, match="outstanding"):
        journal.evaluation_step(*key, returned=False)
    journal.evaluation_step(*key, returned=True)
    for _ in range(249):
        journal.evaluation_step(*key, returned=False)
        journal.evaluation_step(*key, returned=True)
    with pytest.raises(ValueError, match="cap"):
        journal.evaluation_step(*key, returned=False)
    events = [json.loads(line)["event"] for line in stream.getvalue().splitlines()]
    assert events == ["invoke", "return"] * 250
