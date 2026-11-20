"""Verify the archived post-episode export recovery without importing Kit."""

import json
from pathlib import Path
import shutil
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/landing"))

from _formal_export_recovery import FIRST_SLOT, recover_export_failure
from cold_start_recovery_v1 import CONTACT_BENCH, inherited, lines, read_json


def _verify(archive):
    """Read the frozen inputs, then replay the archived formal attempt."""
    manifest = {**inherited(), **read_json(CONTACT_BENCH / "manifest.json")}
    launch = read_json(archive / "launch.json")
    return recover_export_failure(archive, launch["slots"], launch["prior"], manifest,
                                  list(lines(archive / "events.jsonl")))


def test_recover_closed_formal_episode_from_original_post_return_artifacts():
    """A missing export marker cannot erase a physically valid, fully returned episode."""
    event, proof = _verify(CONTACT_BENCH / "recorded/formal")
    assert event["slot"] == FIRST_SLOT
    assert event["row"]["success"] is True
    assert event["metrics"]["verdict_time_s"] == pytest.approx(8.08)
    assert (event["transitions"], event["physical_samples"], proof["physical"]) == (202, 808, 810)
    assert proof["status"] == "RECOVERED_POST_EPISODE_SERIALIZATION"
    assert len(proof["artifact_sha256"][f"{FIRST_SLOT}/episodes.csv"]) == 64


def test_recovery_rejects_missing_public_return(tmp_path):
    """A trace and native samples alone cannot make an unreturned transition valid."""
    archive = tmp_path / "formal"
    shutil.copytree(CONTACT_BENCH / "recorded/formal", archive)
    path = archive / "events.jsonl"
    records = list(lines(path))
    assert records[-2]["event"] == "return"
    del records[-2]
    path.write_text("".join(json.dumps(row) + "\n" for row in records))
    with pytest.raises(ValueError, match="incomplete final call"):
        _verify(archive)
