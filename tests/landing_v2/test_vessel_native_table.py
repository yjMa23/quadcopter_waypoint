"""Offline regressions for the preregistered 100 Hz native-motion boundary."""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/landing"))

from quadcopter_waypoint.landing_v2.motion import initial_root_offset
from quadcopter_waypoint.landing_v2.vessel_deck_table import VesselDeckTable, vessel_reset_pose
from test_cold_start_checks import audit_rows, TOLERANCE
from vessel_motion_source_v1 import check_vessel_sample


def test_vessel_reset_composes_in_the_actual_deck_frame():
    """A rotated deck carries the legacy seeded offset and the relative body orientation."""
    offset = initial_root_offset(62000, False, [0.04, -0.03])
    rng = np.random.default_rng(62000 + 901)
    radius, azimuth, clearance = rng.uniform(0, .30), rng.uniform(-np.pi, np.pi), rng.uniform(.4, 1.)
    np.testing.assert_array_equal(offset, [radius*np.cos(azimuth)+.04, radius*np.sin(azimuth)-.03,
                                          clearance+.035])
    top_pose = torch.tensor([[1., 2., 3., 2**-.5, 0., 0., 2**-.5]], dtype=torch.float64)
    template = dict(root_offset_d_m=offset, root_orientation_d_wxyz=[1., 0., 0., 0.], root_twist_d=[0.]*6)
    state = vessel_reset_pose(top_pose, template)[0]
    torch.testing.assert_close(state[:3], torch.tensor([1-offset[1], 2+offset[0], 3+offset[2]], dtype=state.dtype))
    torch.testing.assert_close(state[3:7], top_pose[0, 3:])
    assert not state[7:].any()


def test_vessel_table_uses_exact_clock_ticks_and_preserves_analytic_twist():
    """Native driving samples the registered table, preserving its separate instantaneous twist."""
    time = np.arange(1001) / 100.
    pose = np.tile([0., 0., .28, 1., 0., 0., 0.], (1001, 1))
    pose[:, 1] = time**2
    twist = np.zeros((1001, 6))
    twist[:, 1] = 2*time
    table = VesselDeckTable(time, pose, twist, {"easy": False})
    table.reset(torch.tensor([0]), [62000], torch.zeros(1, 3))
    p, v = table.sample(torch.tensor([.01 + 1e-14], dtype=torch.float64))
    np.testing.assert_array_equal(p[0].numpy(), pose[1])
    np.testing.assert_array_equal(v[0].numpy(), twist[1])
    assert float(v[0, 1]) != float((p[0, 1] - pose[0, 1]) / .01)
    for invalid in [-.01, .025, 10.01]:
        with pytest.raises(ValueError, match="100 Hz"):
            table.sample(torch.tensor([invalid], dtype=torch.float64))


def test_native_audit_rejects_self_consistent_target_pose_outside_registered_motion():
    """Matching the echoed driver target cannot substitute for matching frozen endpoints."""
    rows = audit_rows()
    archived = {
        "com_pose": [[*r["deck_pose_xyzw"][:3], 1., 0., 0., 0.] for r in rows],
        "com_twist": [r["analytic_twist_w"] for r in rows],
        "top_pose": [[*r["deck_top"]["p_w"], *r["deck_top"]["q_w"]] for r in rows],
    }
    template = dict(root_offset_d_m=[0., 0., .33], root_orientation_d_wxyz=[1., 0., 0., 0.],
                    root_twist_d=[0.]*6)
    check_vessel_sample(rows[0], None, TOLERANCE, source=None, table=archived, template=template)
    check_vessel_sample(rows[1], rows[0], TOLERANCE, source=rows[0], table=archived, template=template)
    moved = dict(archived, com_pose=[*archived["com_pose"]])
    moved["com_pose"][1] = [.04, *moved["com_pose"][1][1:]]
    with pytest.raises(ValueError, match="registered COM pose"):
        check_vessel_sample(rows[1], rows[0], TOLERANCE, source=rows[0], table=moved, template=template)
