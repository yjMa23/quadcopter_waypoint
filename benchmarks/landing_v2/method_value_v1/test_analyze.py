"""Check paired scoring and physics evidence without consuming episodes."""

import pytest

from analyze import pair_cell, wilson


def test_paired_delta_uses_failed_attempts_and_excludes_invalid_rows():
    """Score an observed failure at 10 s and use only fingerprint-matched valid pairs."""
    rows = {}
    for method, items in (
        ("candidate", [(4000, True, 6., "a"), (4001, False, 10., "b"), (4002, True, 7., "c")]),
        ("rules", [(4000, False, 10., "a"), (4001, True, 8., "b"), (4002, True, 9., "different")]),
    ):
        for seed, win, time_s, fingerprint in items:
            rows[method, seed] = dict(status="valid", fingerprint=fingerprint, success=win,
                                      metrics=dict(time_score_s=time_s))
    pair = pair_cell(rows, "rules", range(4000, 4004))
    assert pair["outcomes"] == dict(gained=1, lost=1, both_success=0, both_failure=0)
    assert pair["matched_n"] == 2
    assert pair["excluded"] == {"4002": "fingerprint_mismatch", "4003": "incomplete"}
    assert pair["success_difference_pp"] == 0
    assert pair["time_difference_s"]["mean"] == -1.


def test_wilson_keeps_the_small_sample_bound_for_a_perfect_cell():
    """A perfect count of 16 still has appreciable lower uncertainty."""
    assert wilson(16, 16) == pytest.approx([.8063923195, 1.])
    assert wilson(0, 0) is None
