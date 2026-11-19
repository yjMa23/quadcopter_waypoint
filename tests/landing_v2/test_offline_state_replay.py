"""Analytic and adversarial acceptance cases for the simulator-free replay."""

import copy
import json
import math

import pytest

from quadcopter_waypoint.landing_v2.offline_replay import replay

MS = 1_000_000
POSE = dict(p_m=[0, 0, .06], q=[1, 0, 0, 0], v_mps=[0, 0, 0], omega_rps=[0, 0, 0])
DECK = dict(POSE, p_m=[0, 0, 0])


def manifest():
    """Return explicit synthetic calibrations with no inherited vehicle constants."""
    pose = dict(world="ENU", local_axes="FLU", quaternion_order="wxyz",
                quaternion_direction="local_to_world", twist_axes="world",
                q_sr_wxyz=[1, 0, 0, 0], r_sr_m=[0, 0, 0], evidence="analytic")
    return dict(
        format="real_state_replay_v1", kind="SYNTHETIC", logger_clock="host",
        clocks={"host": dict(offset_ns=0, uncertainty_ns=0, evidence="analytic clock")},
        sources={name: dict(clock="host", device=f"synthetic {name}", fields="fixture mapping")
                 for name in ("body", "deck", "imu", "actuator", "memory")},
        body=copy.deepcopy(pose), deck=copy.deepcopy(pose),
        model=dict(r_bf_m=[0, 0, -.06], r_dc_m=[0, 0, 0], mass_kg=.2,
                   gravity_w_mps2=[0, 0, -9.81], evidence="analytic point mass"),
        imu=dict(kind="specific_force", q_bi_wxyz=[1, 0, 0, 0], r_bi_m=[0, 0, 0],
                 bias_i_mps2=[0, 0, 0], evidence="analytic IMU"),
        force_model=dict(evidence="analytic executed force", calibrated=True),
        reference=dict(evidence="independent analytic fixture", definition="imposed contact and sustained load",
                       resolution_ns=MS, position_uncertainty_m=0, velocity_uncertainty_mps=0,
                       attitude_uncertainty_rad=0),
        alignment_bound_ns=MS, continuity_gap_ns=25 * MS,
        segments={"a": dict(start_ns=0, task_start_ns=0, capture_id="analytic-A",
                            split="exploratory", control_history_evidence="synthetic snapshots")},
    )


def event(source, time_ms, *, at_ms=None, segment="a", **data):
    """Build a JSONL row with separate sample and available times in integer ns."""
    if source == "decision":
        return dict(kind=source, segment=segment, time_ns=time_ms * MS)
    return dict(kind=source, segment=segment, sample_ns=time_ms * MS,
                arrival_ns=(time_ms if at_ms is None else at_ms) * MS, **data)


def frames(time_ms, *, segment="a", force=True, memory=False, residual=1., decision=True):
    """Build one aligned pose and load set with optional logged control memory."""
    rows = [event("body", time_ms, segment=segment, **POSE),
            event("deck", time_ms, segment=segment, **DECK)]
    if force:
        rows += [event("actuator", time_ms, end_ns=time_ms * MS, segment=segment,
                       force_b_n=[0, 0, 1.962], execution_id=str(time_ms)),
                 event("imu", time_ms, start_ns=time_ms * MS, segment=segment,
                       acc_i_mps2=[0, 0, 9.81 + residual], alpha_b_rps2=None)]
    if memory:
        rows.append(event("memory", time_ms, segment=segment, previous_v_w=[1, 2, 3],
                          previous_a_w=[4, 5, 6], stage=.4, supervisor=0))
    if decision:
        rows.append(event("decision", time_ms, segment=segment))
    return rows


def test_rotated_source_reference_points_and_velocity_transport():
    """Check rotated axes, reference-point offsets, both omega×r terms and e-dot."""
    cfg = manifest()
    cfg["body"].update(world="NED", local_axes="FRD", quaternion_order="xyzw",
                       q_sr_wxyz=[0, 1, 0, 0], r_sr_m=[.2, 0, 0])
    cfg["deck"].update(r_sr_m=[-.1, 0, 0], local_axes="MARKER")
    cfg["model"].update(r_dc_m=[.1, 0, 0])
    s = math.sqrt(.5)
    body = dict(p_m=[.3, .5, -.06], q=[0, 0, 0, 1],
                v_mps=[1, 2, -3], omega_rps=[0, 0, -1])
    deck = dict(p_m=[0, 0, 0], q=[s, 0, 0, s],
                v_mps=[2, 1, 3], omega_rps=[0, 0, 2])
    [row], _ = replay(cfg, [event("deck", 0, **deck), event("body", 0, **body), event("decision", 0)])
    assert row["fields"]["e_d"] == pytest.approx([.5, -.5, 0])
    assert row["fields"]["u_d"] == pytest.approx([0, .2, 0])
    assert row["e_dot_d"] == pytest.approx([-1, -.8, 0])


def test_future_arrivals_labels_and_eof_do_not_change_prefix():
    """Mutations of not-yet-arrived values and scoring records preserve earlier rows."""
    cfg = manifest()
    base = frames(0, memory=True) + frames(10, memory=True)
    future = [event("body", 5, at_ms=20, **dict(POSE, p_m=[99, 0, 0])), event("decision", 20)]
    label = dict(kind="reference", segment="a", event="first_touch", interval_ns=[0, MS])
    old, _ = replay(cfg, base + future + [label])
    changed, _ = replay(cfg, [dict(label, interval_ns=[MS, 2 * MS])] + base)
    assert old[:len(changed)] == changed
    assert changed[-1]["observation"][38] == pytest.approx(9.99, abs=1e-6)


def test_load_uses_oldest_execution_and_keeps_pose_when_missing():
    """A recent IMU cannot make an old actuator interval fresh."""
    cfg = manifest()
    rows = frames(0) + frames(40, force=False)
    rows += [event("actuator", 1, at_ms=40, end_ns=40 * MS,
                   force_b_n=[0, 0, 1.962], execution_id="old"),
             event("imu", 40, start_ns=40 * MS, acc_i_mps2=[0, 0, 10.81], alpha_b_rps2=None)]
    replayed, _ = replay(cfg, rows)
    row = replayed[-1]
    assert row["pose_valid"] and row["residual_computable"]
    assert not row["load_valid"] and not row["qualified_support"]
    assert "load_stale" in row["reasons"]
    assert row["load_proxy_n"] == pytest.approx(.2)
    assert row["fields"]["contact_estimate"] is None
    assert row["sources"]["actuator"]["age_ns"] == 39 * MS


def test_dwell_uses_elapsed_distinct_evidence_and_resets():
    """Support requires 120 ms of consecutive elapsed evidence, even with duplicate packets."""
    cfg = manifest()
    cfg["segments"]["b"] = dict(cfg["segments"]["a"], start_ns=131 * MS, task_start_ns=131 * MS)
    times = (0, 9, 21, 37, 56, 75, 95, 111, 120, 130)
    records = [row for t in times for row in frames(t)]
    records += [event("decision", 2), event("decision", 3)] + frames(9, decision=False)
    records += frames(131, segment="b") + [event("decision", 141, segment="b")]
    rows, _ = replay(cfg, records)
    assert [row["elapsed_ns"] for row in rows if row["handover"]] == [120 * MS]
    assert rows[-1]["support_s"] == 0
    assert rows[-1]["supervisor"] == 1
    gap = [row for t in (0, 20, 51, 70) for row in frames(t)]
    rows, _ = replay(manifest(), gap)
    assert rows[1]["support_s"] == pytest.approx(.02)
    assert rows[2]["support_s"] == 0
    assert rows[3]["support_s"] == pytest.approx(.019)


@pytest.mark.parametrize("bad_position", [None, float("nan")])
def test_out_of_order_missing_nonfinite_and_large_clock(bad_position):
    """Late old data and malformed payloads cannot create valid observations."""
    cfg = manifest()
    rows = frames(0) + frames(10) + [
        event("body", 5, at_ms=12, **POSE),
        event("deck", 13, **dict(DECK, p_m=[bad_position, 0, 0])),
        event("decision", 12), event("decision", 13), event("decision", 200),
    ]
    first, _ = replay(cfg, rows)
    assert "body_out_of_order" in first[2]["reasons"]
    assert not first[3]["pose_valid"] and "deck_invalid_payload" in first[3]["reasons"]
    assert not first[-1]["pose_valid"] and first[-1]["support_s"] == 0
    offset = 1_700_000_000_000_000_000
    for row in rows:
        for key in ("sample_ns", "arrival_ns", "time_ns", "start_ns", "end_ns"):
            if key in row:
                row[key] += offset
    cfg["segments"]["a"].update(start_ns=offset, task_start_ns=offset)
    second, _ = replay(cfg, rows)
    for a, b in zip(first, second):
        assert a["fields"] == b["fields"]
        assert a["support_s"] == b["support_s"]


def test_full39_requires_recorded_initialization_and_not_diagnostic_supervisor():
    """Partial history stays explicit and recorded memory is distinct from diagnostic authority."""
    cfg = manifest()
    records = frames(0, memory=True) + frames(10, memory=True) + frames(20)
    records[4]["supervisor"] = 2
    rows, summary = replay(cfg, records)
    assert rows[0]["evidence"] == "FULL39D_RECORDED"
    assert rows[0]["fields"]["supervisor"] == [0, 0, 1, 0]
    assert rows[0]["supervisor"] == 1
    assert rows[0]["observation"][24:31] == pytest.approx([1, 2, 3, 4, 5, 6, .4])
    assert rows[-1]["observation"] is None
    assert summary["observation_evidence"] == "KINEMATICS_ONLY"
    replayed, _ = replay(cfg, frames(0) + frames(10, memory=True))
    assert replayed[1]["observation"] is None and "missing_initial_memory" in replayed[1]["reasons"]


def test_clock_basis_and_exact_common_time_required():
    """Reject absent mapping and report a newer unmatched body state without refreshing pose age."""
    cfg = manifest()
    source = event("body", 10, **POSE)
    rows, _ = replay(cfg, frames(0) + [source, event("decision", 10)])
    assert rows[-1]["pose_valid"] and rows[-1]["elapsed_ns"] == 10 * MS
    assert rows[-1]["pose_epoch_ns"] == 0 and "pose_unaligned" in rows[-1]["reasons"]
    with pytest.raises(ValueError, match="clock"):
        replay(dict(cfg, clocks={}), frames(0))
    with pytest.raises(ValueError, match="arrival_ns"):
        replay(cfg, [dict(source, arrival_ns=None), event("decision", 10)])


def test_imu_extrinsic_bias_lever_arm_and_force_interval():
    """Specific force in a rotated IMU includes bias and angular acceleration at its origin."""
    cfg = manifest()
    cfg["imu"].update(q_bi_wxyz=[0, 1, 0, 0], r_bi_m=[.1, 0, 0], bias_i_mps2=[.01, .02, .03])
    body = dict(POSE, omega_rps=[0, 0, .5])
    rows = [event("body", 10, **body), event("deck", 10, **DECK),
            event("actuator", 2, at_ms=10, end_ns=10 * MS, force_b_n=[0, 0, 1.962], execution_id="act"),
            event("imu", 10, start_ns=3 * MS, acc_i_mps2=[-.015, -.08, -10.78], alpha_b_rps2=[0, 0, 1]),
            event("decision", 10)]
    [row], _ = replay(cfg, rows)
    assert row["load_valid"] and row["residual_normal_mps2"] == pytest.approx(1)
    assert row["used_sources"]["imu"]["support_elapsed_ns"] == [3 * MS, 10 * MS]
    rows[2]["end_ns"] = 9 * MS
    [row], _ = replay(cfg, rows)
    assert row["pose_valid"] and row["residual_normal_mps2"] is None
    assert "load_actuator_coverage_missing" in row["reasons"]


def test_unmapped_time_skew_and_distinct_clock_uncertainty():
    """Nominal clock equality does not bypass the declared cross-clock alignment bound."""
    cfg = manifest()
    cfg["clocks"]["nav"] = dict(offset_ns=10 * MS, uncertainty_ns=2 * MS, evidence="test PPS")
    cfg["sources"]["body"]["clock"] = "nav"
    body = event("body", 1, at_ms=14, **POSE)
    deck = event("deck", 11, at_ms=14, **DECK)
    [row], _ = replay(cfg, [body, deck, event("decision", 14)])
    assert not row["pose_valid"] and row["alignment_failed"]
    cfg["alignment_bound_ns"] = 2 * MS
    [row], _ = replay(cfg, [body, deck, event("decision", 14)])
    assert row["pose_valid"] and row["fields"]["age_s"] == pytest.approx(.005)
    assert row["used_sources"]["body"]["sample_ns"] == MS


def test_relative_scoring_keeps_other_errors_unavailable():
    """A position-only reference produces one matched error and no invented velocity or attitude."""
    rows = frames(0) + [dict(kind="reference", segment="a", event="relative_state",
                            time_ns=0, e_d_m=[.1, 0, 0], u_d_mps=None, relative_q_wxyz=None)]
    _, summary = replay(manifest(), rows)
    scores = summary["segments"]["a"]["scores"]
    assert scores["relative_errors"]["position_m"]["median"] == pytest.approx(.1)
    assert scores["relative_errors"]["velocity_mps"]["n"] == 0
    assert scores["relative_errors"]["attitude_rad"]["status"] == "UNAVAILABLE"
    assert scores["false_positives"] == "UNAVAILABLE"


def test_synthetic_cli_is_repeatable_and_does_not_overwrite(tmp_path):
    """Run the actual CPU command twice and compare all evidence by content."""
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    fixture = Path(__file__).parent / "fixtures/offline_replay_v1/manifest.json"
    base = [sys.executable, str(root / "scripts/landing/offline_state_replay_v1.py"), str(fixture)]
    first, second = tmp_path / "first", tmp_path / "second"
    for dest in (first, second):
        subprocess.run(base + ["--output-dir", str(dest)], cwd=tmp_path, check=True, capture_output=True)
    assert {p.name for p in first.iterdir()} == {
        "diagnostics.jsonl", "summary.json", "field_sources.json", "fingerprints.json", "timeline.png",
    }
    assert all(p.read_bytes() == (second / p.name).read_bytes() for p in first.iterdir())
    summary = json.loads((first / "summary.json").read_text())
    evaluation = summary["segments"]["a"]
    assert summary["data_kind"] == "SYNTHETIC" and summary["full39d_decisions"] == 0
    assert evaluation["pose"]["valid"] == evaluation["pose"]["denominator"] == 23
    assert evaluation["load"]["valid"] == 19
    assert evaluation["load"]["longest_observed_failure_ns"] == 30 * MS
    scores = evaluation["scores"]
    assert scores["first_touch"]["detected_ns"] == 30 * MS
    assert scores["qualified_support"]["delay_interval_ns"] == [-20 * MS, -18 * MS]
    assert scores["handover"]["detected_ns"] == 150 * MS
    assert len(json.loads((first / "field_sources.json").read_text())["fields"]) == 39
    refusal = subprocess.run(base + ["--output-dir", str(first)], cwd=tmp_path, capture_output=True)
    assert refusal.returncode != 0


def test_pose_only_with_unknown_mass_has_no_fabricated_load():
    """Kinematics remain available with an unknown mass and absent force or IMU data."""
    cfg = manifest()
    cfg["model"]["mass_kg"] = None
    cfg.update(imu=None, force_model=None)
    [row], _ = replay(cfg, frames(0, force=False))
    assert row["pose_valid"] and not row["residual_computable"]
    assert row["load_proxy_n"] is None and row["load_lower_n"] is None


@pytest.mark.parametrize("intervals", [
    [(11, 25, 25), (5, 22, 26)],
    [(0, 30, 30), (10, 11, 31), (12, 20, 32)],
    [(11, 25, 25), (11, 25, 26)],
])
def test_conflicting_execution_never_qualifies_load(intervals):
    """An out-of-order or duplicated timestamp cannot hide a contradictory active interval."""
    records = frames(15, force=False, decision=False)
    for i, (start, end, arrival) in enumerate(intervals):
        records.append(event("actuator", start, at_ms=arrival, end_ns=end * MS,
                             force_b_n=[0, 0, 1.962 if i != 1 else 9], execution_id=str(i)))
    t = intervals[-1][2]
    records += [event("imu", 15, at_ms=t, start_ns=15 * MS, acc_i_mps2=[0, 0, 10.81], alpha_b_rps2=None),
                event("decision", t)]
    [row], _ = replay(manifest(), records)
    assert row["pose_valid"] and not row["load_valid"] and not row["qualified_support"]
    assert "load_actuator_ambiguous" in row["reasons"]


def test_relative_reference_requires_logger_clock_alignment():
    """Shared pose-clock offset cancels between body and deck but not against logger truth."""
    cfg = manifest()
    cfg["clocks"]["nav"] = dict(offset_ns=0, uncertainty_ns=20 * MS, evidence="bound only")
    for key in ("body", "deck"):
        cfg["sources"][key]["clock"] = "nav"
    records = [event("body", 100, at_ms=120, **POSE), event("deck", 100, at_ms=120, **DECK),
               event("decision", 120), dict(kind="reference", segment="a", event="relative_state",
                                           time_ns=100 * MS, e_d_m=[0, 0, 0], u_d_mps=None,
                                           relative_q_wxyz=None)]
    [row], summary = replay(cfg, records)
    assert row["pose_valid"]
    score = summary["segments"]["a"]["scores"]["relative_errors"]["position_m"]
    assert score["reference_count"] == 1 and score["n"] == 0
    assert score["missing_reasons"] == {"reference_clock_uncertain": 1}


def test_uncalibrated_force_preserves_residual_withholds_full39d():
    """A numeric force residual is insufficient for support or actor evidence without calibration."""
    cfg = manifest()
    cfg["force_model"]["calibrated"] = False
    [row], summary = replay(cfg, frames(0, memory=True))
    assert row["pose_valid"] and row["residual_computable"] and row["load_proxy_n"] == pytest.approx(.2)
    assert not row["load_valid"] and not row["qualified_support"]
    assert summary["observation_evidence"] == "KINEMATICS_ONLY"


def test_empty_calibration_manifest_does_not_count_as_real_evidence():
    """A declared but empty calibration run leaves the actual evaluation exploratory."""
    cfg = manifest()
    cfg["kind"] = "REAL"
    cfg["segments"]["a"]["split"] = "evaluation"
    cfg["segments"]["b"] = dict(cfg["segments"]["a"], capture_id="empty", split="calibration")
    _, summary = replay(cfg, frames(0))
    assert summary["real_replay"] == "ANALYZED"
    assert summary["evaluation_scope"] == "EXPLORATORY"


def test_invalid_arrival_does_not_backdate_supervisor_timeout():
    """An invalid observation starts invalid time at its decision, without backdating."""
    records = frames(0) + [event("deck", 20, **dict(DECK, p_m=[None, 0, 0]))]
    records += [event("decision", t) for t in range(20, 121, 20)]
    records += [row for t in range(130, 251, 10) for row in frames(t)]
    rows, _ = replay(manifest(), records)
    assert not any(row["supervisor_aborted"] for row in rows)
    assert [row["elapsed_ns"] for row in rows if row["handover"]] == [250 * MS]


def test_nonfinite_derived_acceleration_degrades_to_pose_only():
    """A finite payload that overflows conversion never borrows a prior residual."""
    cfg = manifest()
    cfg["model"]["mass_kg"] = 1e-209
    records = frames(0) + frames(10)
    records[2]["force_b_n"] = [0, 0, 0]
    records[7]["force_b_n"] = [0, 0, 1e100]
    rows, _ = replay(cfg, records)
    last = rows[-1]
    assert last["pose_valid"] and last["pose_epoch_ns"] == 10 * MS
    assert not last["load_valid"] and last["residual_normal_mps2"] is None
    assert "load_nonfinite_derived_acceleration" in last["reasons"]
