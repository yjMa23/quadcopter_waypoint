"""Regression checks for admission and scenario pairing before any simulator step."""

import io
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/landing"))

import stage_confirmation_v1 as confirmation


def test_registered_order_controls_and_seeds():
    """Admit the frozen panel and reject an order change, substituted seed or extra episode."""
    manifest = json.loads(confirmation.MANIFEST.read_text())
    confirmation.validate_registration(manifest)
    manifest["cells"][0]["seeds"][-1] = 60064
    with pytest.raises(ValueError, match="registration"):
        confirmation.validate_registration(manifest)
    manifest = json.loads(confirmation.MANIFEST.read_text())
    manifest["cells"][0], manifest["cells"][1] = manifest["cells"][1], manifest["cells"][0]
    with pytest.raises(ValueError, match="registration"):
        confirmation.validate_registration(manifest)
    manifest = json.loads(confirmation.MANIFEST.read_text())
    manifest["budget"]["attempts_cap"] = 197
    with pytest.raises(ValueError, match="registration"):
        confirmation.validate_registration(manifest)


def test_reject_mismatched_realized_pair_before_stepping():
    """Preserve both recorded realizations and stop a seed whose method fingerprint changed."""
    stream = io.StringIO()
    profile = "combined_centered_h090"
    trajectory = {"profile": {"velocity": .15}}
    journal = confirmation.PairedJournal(stream, None, {profile: trajectory["profile"]})
    case = dict(seed=60000, trajectory=trajectory)
    journal.record("initial", label=f"candidate/{profile}", fingerprint="same", **case)
    journal.record("initial", label=f"fixed-stage/{profile}", fingerprint="same", **case)
    with pytest.raises(ValueError, match="fingerprint"):
        journal.record("initial", label=f"rules/{profile}", fingerprint="different", **case)
    assert [json.loads(line)["fingerprint"] for line in stream.getvalue().splitlines()] == [
        "same", "same", "different",
    ]
