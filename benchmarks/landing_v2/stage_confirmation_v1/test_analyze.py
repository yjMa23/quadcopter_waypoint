"""Check frozen stage metrics and pairing without simulator episodes."""

import pytest

from analyze import paired_interval, pair_cell, phase_evidence


def sample(index, force=0., **fields):
    """Return a scalar solved-sample fixture with initial airborne evidence."""
    return dict(sample_id=100 + index, force=force, contact=force > .02, safe=force > .02,
                stage=.5, stage_action=0., true_support_s=0., estimated_dwell_s=0., next_authority=True,
                actual_authority=True, aborted=False, applied_terminal=False, scale=1.,
                actual_unload_s=0., zero_output_retention_s=0., applied_reference=[0., 0., -.1],
                applied_force_b_n=[0., 0., .2], applied_torque_b_nm=[0., 0., 0.],
                velocity=[0., 0., -.1], error=[0., 0., 0.], angle=0., angular_speed=0.) | fields


def test_phase_edges_keep_canonical_peak_and_include_ten_samples_after_touch():
    """Count the zero-wrench boundary as unload and preserve later public-step samples."""
    rows = [sample(i) for i in range(14)]
    rows[1] = sample(1, .1)
    rows[2] = sample(2, .2, true_support_s=.12, next_authority=False)
    rows[3] = sample(3, .3, applied_terminal=True)
    rows[4] = sample(4, .4, applied_terminal=True, actual_unload_s=.4, scale=0.,
                     actual_authority=False, applied_force_b_n=[0., 0., 0.])
    rows[5] = sample(5, .3, applied_terminal=True, zero_output_retention_s=.01)
    rows[11] = sample(11, .6, applied_terminal=True, zero_output_retention_s=1.)
    rows[12] = sample(12, .9, applied_terminal=True, zero_output_retention_s=1.)
    rows[13] = sample(13, .9, applied_terminal=True, zero_output_retention_s=1.)
    result = phase_evidence(rows, dict(elapsed_s=.12, max_force_n=.9, success=True))
    assert result["peak"]["phase"] == "hold"
    assert result["peak"]["after_verdict"]
    assert result["peak"]["time_s"] == .13
    assert result["events_s"]["unload_complete"] == .05
    assert result["events_s"]["zero_output"] == .05
    assert result["events_s"]["hold_start"] == .06
    assert result["durations_s"]["hold"] == pytest.approx(.07)
    assert result["phase_peaks"]["unload"]["force_n"] == .4
    assert result["phase_peaks"]["unload"]["reference_authoritative"] is False
    assert result["contact_window"]["force_n"] == .6
    assert result["contact_window"]["samples"] == 11


def test_no_detected_contact_has_no_peak_or_window():
    """Keep below-threshold force observations outside the contact estimand, never zero-fill."""
    result = phase_evidence([sample(0, .01)], dict(elapsed_s=.01, max_force_n=.01, success=False))
    assert result["peak"] is None
    assert result["canonical_max_n"] == .01
    assert result["contact_window"] is None
    assert result["events_s"]["touch"] is None


def test_joint_contacts_keep_failures_and_exclude_unpaired_or_missing_force():
    """Use all valid pairs for time but only common-contact pairs for force."""
    rows = {}
    for method, observations in {
        "candidate": [(1, False, 10., .3), (2, True, 4., None), (3, True, 4., .1)],
        "fixed-stage": [(1, True, 5., .4), (2, True, 3., .2), (3, True, 3., .2)],
    }.items():
        for seed, success, time, force in observations:
            initial = dict(initial={}, trajectory={}, sensor={}, observation=[], fingerprint=str(seed))
            if seed == 3 and method == "fixed-stage":
                initial["trajectory"] = {"phase": [4.]}
            peak = {"force_n": force} if force is not None else None
            rows[method, seed] = dict(status="valid", initial=initial, fingerprint=str(seed),
                                      seed=seed, success=success, metrics=dict(time_score_s=time),
                                      stage=dict(peak=peak, phase_peaks={}, durations_s={},
                                                 events_s={}, contact_window=None))
    result = pair_cell(rows, "fixed-stage", [1, 2, 3], primary=True)
    assert result["matched_n"] == 2
    assert result["common_contact_n"] == 1
    assert result["excluded"] == {"3": "fingerprint_mismatch"}
    assert result["time_difference_s"]["mean"] == 3.
    assert result["force_difference_n"]["mean"] == pytest.approx(-.1)
    assert result["force_interval"]["bounds"] is None


def test_predeclared_intervals_are_deterministic_and_mark_degenerate_bca():
    """Use a repeatable paired resample and never substitute for unavailable BCa."""
    effects = [-2., -.8, .1, -.2, -.4, -1., -.5]
    bca = paired_interval(effects, primary=True)
    assert bca == paired_interval(effects, primary=True)
    assert bca["bounds"] == pytest.approx([-1.3857142857, -.2714285714])
    assert bca["confidence"] == .975
    assert paired_interval([.2, .2], primary=True)["bounds"] is None
    assert paired_interval([.2, .2], primary=False)["bounds"] == [.2, .2]


def test_terminal_timing_survives_missing_force_and_late_detected_contact():
    """Retain phase events after an early terminal command without assigning an unobserved peak."""
    rows = [sample(0), sample(1, applied_terminal=True), sample(2, .3, applied_terminal=True)]
    del rows[2]["force"]
    result = phase_evidence(rows, dict(elapsed_s=.02, max_force_n=.3, success=False))
    assert result["contact_detected"] is True
    assert result["force_complete"] is False
    assert result["contact_window"] is None
    assert result["peak"] is None
    assert result["events_s"]["unload_start"] == .02
    assert result["events_s"]["touch"] == .03
    assert result["durations_s"]["support"] is None
    assert result["phase_controls"]["approach"]["samples"] == 1
    assert result["phase_controls"]["unload"]["samples"] == 2


def test_supervisor_at_peak_distinguishes_applied_and_post_sample_states():
    """Reconstruct authority transitions from causal dwell and the original unload timer."""
    rows = [sample(i) for i in range(44)]
    rows[1] = sample(1, .6, estimated_dwell_s=.01)
    rows[2] = sample(2, .2, estimated_dwell_s=.12, next_authority=False, true_support_s=.12)
    for i in range(3, 44):
        rows[i] = sample(i, .3, estimated_dwell_s=.12, next_authority=False,
                         actual_authority=False, applied_terminal=True,
                         actual_unload_s=(i - 2) * .01)
    rows[42].update(force=.8)
    rows[43].update(scale=0., applied_force_b_n=[0., 0., 0.])
    result = phase_evidence(rows, dict(elapsed_s=.44, max_force_n=.8, success=False))
    early = result["phase_peaks"]["support"]
    assert early["applied_supervisor_state"] == "FLYING"
    assert early["post_sample_supervisor_state"] == "SUPPORT"
    assert result["peak"]["applied_supervisor_state"] == "UNLOADING"
    assert result["peak"]["post_sample_supervisor_state"] == "RETAIN"
