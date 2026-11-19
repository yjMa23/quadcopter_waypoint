"""Offline tests for solved-sample diagnostics and strict scenario pairing."""

import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/landing"))

from _sea_deck_gap_analysis import episode_metrics, rebuild


def sample(index, **updates):
    """Build one vectorized N=1 physics row, with a zero-based episode index."""
    fields = dict(contact=False, estimated_contact=False, qualified_support=False,
                  true_support_s=0., actual_unload_s=0., zero_output_retention_s=0.,
                  next_authority=True, actual_authority=True, aborted=False, scale=1.,
                  applied_terminal=False, applied_force_b_n=[0., 0., 1.], applied_torque_b_nm=[0.] * 3,
                  reference_limited=False, applied_reference=[.2, 0., 0.], force=0.,
                  footprint_inside=False, missed_deck_footprint=False,
                  body_linear_velocity_w_mps=[.1, 0., 0.], error=[.3, .4, .1], velocity=[0.] * 3)
    fields.update(updates)
    return dict(sample_id=100 + index, **{key: [value] for key, value in fields.items()})


def test_sampled_failure_stage_and_valid_force():
    """Keep post-verdict force samples separate and preserve distinct estimate/truth transitions."""
    first = [sample(0), sample(1, estimated_contact=True),
             sample(2, contact=True, footprint_inside=True, force=.25),
             sample(3, contact=True, qualified_support=True, true_support_s=.12, force=.26)]
    second = [sample(4, contact=True, next_authority=False, force=.23),
              sample(5, contact=True, actual_authority=False, applied_terminal=True,
                     actual_unload_s=.01, force=.22),
              sample(6, actual_authority=False, applied_terminal=True),
              sample(7, contact=True, force=.5, actual_authority=False)]
    terminal = dict(success=False, reason="contact_lost_during_unload", elapsed_s=.07,
                    first_contact_seen=True, first_contact_s=.03, max_force_n=.5,
                    first_estimated_contact_s=.02, saturation_fraction=0.,
                    terminal_observation=[0.] * 38 + [9.93])
    metrics = episode_metrics([dict(physics=first), dict(physics=second)], terminal)
    assert metrics["events_s"] == dict(
        touch=.03, estimated_touch=.02, qualified_support=.04, support_confirmed=.04,
        supervisor_lock=.05, unload_start=.06, unload_complete=None, zero_output=None,
        hold_start=None, hold_complete=None,
    )
    assert metrics["first_touch"] and metrics["truth_support_established"] and not metrics["completed"]
    assert metrics["failure_stage"] == "unload"
    assert metrics["deadline_margin_s"] == pytest.approx(9.93)
    assert metrics["force"]["peak_n"] == .5 and metrics["force"]["peak_after_verdict"]
    assert metrics["tracking"]["enu_reference_rms_mps"] == pytest.approx(.1)
    assert metrics["footprint"]["outside_samples"] == 7


def test_no_contact_has_no_peak_and_missed_footprint_is_contact_stage():
    """Exclude no-touch force from comparisons while recording a fatal below-deck miss."""
    data = [sample(0), sample(1, missed_deck_footprint=True), sample(2), sample(3)]
    terminal = dict(success=False, reason="fatal", elapsed_s=.02, first_contact_seen=False,
                    max_force_n=0., first_estimated_contact_s=-1., saturation_fraction=0.,
                    terminal_observation=[0.] * 38 + [9.98])
    metrics = episode_metrics([dict(physics=data)], terminal)
    assert metrics["force"]["peak_n"] is None
    assert metrics["footprint"]["missed_below_deck_samples"] == 1
    assert metrics["failure_stage"] == "contact"
    broken = dict(data[3], sample_id=105)
    with pytest.raises(ValueError, match="sample"):
        episode_metrics([dict(physics=[*data[:3], broken])], terminal)


def test_rebuild_excludes_mismatched_pair_and_retains_unfinished_attempt(tmp_path):
    """Pair only matching completed realizations, preserving all calls and consumed physics."""
    formal = [dict(kind="formal", profile="wave", method=method, seed=seed,
                   slot=f"{method}/{seed}") for seed in (62000, 62001, 62002) for method in ("u020", "rules")]
    manifest = dict(formal_slots=formal, anchor_slots=[], technical_slots=[], profiles={"0": "wave"},
                    budget=dict(formal=6, anchor=0, technical=4, attempts=10, transitions=15, physical=60))
    events = [dict(event="physical", phase="initialization", slot=None)]
    for i, plan in enumerate(formal[:-1]):
        slot = plan["slot"]
        events.extend((dict(event="admit", **plan),
                       dict(event="initial", fingerprint="mismatch" if i == 3 else "match", **plan),
                       dict(event="invoke", slot=slot)))
        events.extend(dict(event="physical", phase="slot", slot=slot) for _ in range(4 if i < 4 else 1))
        if i < 4:
            events.extend((dict(event="return", slot=slot),
                           dict(event="terminal", **plan, row=dict(success=False, reason="deadline"),
                                metrics=dict(first_touch=False, truth_support_established=False,
                                             failure_stage="approach"),
                                transitions=1, physical_samples=4, trace_sha256="0" * 64, trace=f"{slot}.gz")))
    run_dir = tmp_path / "formal"
    run_dir.mkdir()
    (run_dir / "events.jsonl").write_text("".join(json.dumps(event) + "\n" for event in events))
    (run_dir / "completion.json").write_text(json.dumps(dict(run_completed=False, stage="formal")))
    output = tmp_path / "rebuild"
    report = rebuild(manifest, [run_dir], output)
    assert report["budget"]["physical"] == 18 and report["budget"]["transitions"] == 5
    assert report["budget"]["returned_transitions"] == 4
    assert report["cells"]["0"]["matched_pairs"] == 1
    assert report["cells"]["0"]["excluded_pairs"] == {"62001": "fingerprint_mismatch", "62002": "incomplete"}
    assert [row["slot"] for row in report["missing_formal_slots"]] == ["u020/62002", "rules/62002"]
    assert len(report["attempts"]) == 5
    assert not report["formal_completed"]
    assert (output / "summary.json").is_file() and (output / "diagnostic.png").is_file()
