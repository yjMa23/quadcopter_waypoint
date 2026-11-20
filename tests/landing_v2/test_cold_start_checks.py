"""Unit checks for native pose and interval-twist math without Kit."""

import math
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/landing"))

from _cold_start_checks import interval_twist, native_pose_error, vector_error


def test_pose_comparison_treats_quaternion_sign_as_equivalent():
    """An opposite quaternion sign represents the same world rotation."""
    pose = [1., 2., 3., 0., 0., math.sqrt(0.5), math.sqrt(0.5)]
    equivalent = pose[:3] + [-x for x in pose[3:]]
    assert native_pose_error(pose, equivalent) == pytest.approx(0.)
    equivalent[0] += .1
    assert native_pose_error(pose, equivalent) == pytest.approx(.1)


def test_native_interval_angular_velocity_uses_a_world_frame_quaternion_delta():
    """A world-z rotation stays on z when the initial body is rolled 90°."""
    c, s = math.cos(.005), math.sin(.005)
    r = math.sqrt(.5)
    previous = [0., 0., 0., r, 0., 0., r]
    current = [.02, 0., 0., -r * c, -r * s, -r * s, -r * c]
    assert interval_twist(previous, current, .01) == pytest.approx([2., 0., 0., 0., 0., 1.])


def test_invalid_vector_is_detected_before_threshold_comparison():
    """A missing component or NaN cannot reduce the reported maximum error."""
    assert math.isinf(vector_error([0., 1.], [1.]))
    assert math.isinf(vector_error([0., math.nan], [0., 0.]))


def audit_rows(count=4, reset_sample_id=100):
    """Create a consistent reset and count solves with shifted clocks and delayed native packets."""
    rows = []
    zero = [0.] * 3
    wxyz = [1., 0., 0., 0.]
    xyzw = [0., 0., 0., 1.]
    body = dict(p_w=[0., 0., .65], q_w=wxyz, v_w=zero, omega_w=zero)
    memory = dict(velocity=zero, acceleration=zero, final_acceleration=zero, stage=0., supervisor=[1, 0, 0, 0])
    for index in range(count + 1):
        sample_id = reset_sample_id + index
        now = sample_id * .01
        x = index * .001
        deck_v = [0. if index == 0 else .1, 0., 0.]
        deck_top = dict(p_w=[x, 0., .32], q_w=wxyz, v_w=deck_v, omega_w=zero)
        truth = dict(p_c_w=deck_top["p_w"], v_c_w=deck_v, p_f_w=[0., 0., .615], v_f_w=zero,
                     e_d=[-x, 0., .295], u_d=[-deck_v[0], 0., 0.], e_dot_d=[-deck_v[0], 0., 0.])
        packet = dict(packet_id=index + reset_sample_id, episode_id=3, sample_id=sample_id,
                      episode_sample_id=index, sample_time_s=now, arrival_time_s=now + (.02 if index else 0.),
                      body=body, deck=deck_top, valid=True, imu_acc_w=zero, predicted_acc_w=[0., 0., -9.81])
        source = rows[max(0, index - 2)] if index else dict(packet=packet, truth=truth)
        consumed = source["packet"]
        age = min(index, 2) * .01
        estimate = dict(e_d=source["truth"]["e_d"], u_d=source["truth"]["u_d"], age_s=age,
                        sample_time_s=consumed["sample_time_s"], valid=True, contact_estimate=False)
        obs = [*estimate["e_d"], *estimate["u_d"], *zero, 0., 0., 1., *zero, *zero, *zero, 0., 0., 1.,
               *zero, *zero, 0., 1., 0., 0., 0., 0., age, 1., 10. - index * .01]
        pose = [x, 0., .30, *xyzw]
        rows.append(dict(
            kind="solved" if index else "reset", sample_id=sample_id,
            global_sample_id=sample_id + 1, global_time_s=now + .01, task_time_s=now,
            episode_id=3, episode_sample_id=index, episode_time_s=index * .01, dt_s=.01 if index else 0.,
            policy_boundary=index % 4 == 0, sdk_policy_steps=index // 4,
            target_pose_xyzw=pose, deck_pose_xyzw=pose, body_pose_xyzw=[*body["p_w"], *xyzw],
            deck_twist_w=[*deck_v, *zero], body_twist_w=zero * 2,
            deck_com_local_xyzw=[*zero, *xyzw], body_com_local_xyzw=[.01, 0., 0., *xyzw],
            analytic_twist_w=[.15, 0., 0., *zero], command_interval_twist_w=[*deck_v, *zero],
            sdk_body=body, deck_top=deck_top, truth=truth, offsets=dict(r_dc_m=zero, r_bf_m=[0., 0., -.035]),
            packet=packet, consumed=consumed, estimate=estimate, observation=obs,
            installed_packet_ids=([consumed["packet_id"]] if index == 0 or index > 2 else []),
            pending_packet_ids=[reset_sample_id + k for k in range(max(1, index - 1), index + 1)],
            pending_packets=[dict(episode_id=3, valid=True, sampled=True,
                                  arrival_time_s=(reset_sample_id + k) * .01 + .02)
                             for k in range(max(1, index - 1), index + 1)],
            action=[0.] * 4, force_b_n=zero, torque_b_nm=zero,
            reference=dict(command=dict(time_s=now, valid_until_s=now + .08)) if index else None,
            reference_packet_id=rows[-1]["consumed"]["packet_id"] if index else None,
            prior_imu_velocity_w=zero, previous_velocity_w=zero,
            memory=memory, supervisor={"state": 0},
            evaluator=dict(last_sample=sample_id, elapsed_s=index * .01, terminal_events={"reason_code": 0}),
            contact=False, ground_contact=False, applied_authority=True, applied_terminal=False,
            applied_scale=1., raw_contact_force_n=0.,
        ))
    return rows


TOLERANCE = dict(native_pose=1e-5, native_twist=2e-4, observation=1e-5, pose=2e-6, twist=1e-6, reset_s=1e-6)


def test_rejects_stale_packet_even_when_the_native_deck_and_its_clock_are_correct():
    """The third solved sample must consume sample one alongside its actual measured payload."""
    from _cold_start_checks import check_sample

    rows = audit_rows()
    for index, row in enumerate(rows):
        check_sample(row, rows[index - 1] if index else None, TOLERANCE,
                     source=rows[max(0, index - 2)])
    wrong = dict(rows[3], consumed=rows[0]["packet"])
    with pytest.raises(ValueError, match="consumed packet"):
        check_sample(wrong, rows[2], TOLERANCE, source=rows[1])


def test_cold_warm_comparison_preserves_uptime_and_rejects_the_first_solve():
    """Episode alignment uses relative clocks while leaving distinct underlying timestamps intact."""
    from _cold_start_checks import compare_startup

    cold, warm = audit_rows(20, 100), audit_rows(20, 220)
    assert compare_startup(cold, warm, TOLERANCE) == []
    assert cold[1]["global_time_s"] != warm[1]["global_time_s"]
    warm[1]["body_twist_w"] = [0., .02, 0., 0., 0., 0.]
    assert compare_startup(cold, warm, TOLERANCE) == ["sample 1: body_twist_w error=0.02"]


def test_contact_audit_reset_preserves_the_solved_source_without_refreshing_sdk_data():
    """Reset must inspect cleared cache storage without the getter that reloads prior force."""
    from types import SimpleNamespace

    import torch

    from quadcopter_waypoint.landing_v2.backends import isaac

    class LazyContact:
        """Model the pinned SDK's reset cache and mutating .data getter without Kit."""

        def __init__(self, force):
            """Keep the last PhysX force in newtons and allocate current and history cache buffers."""
            self.force = force
            self._data = SimpleNamespace(force_matrix_w=torch.zeros(1, 1, 1, 3),
                                         force_matrix_w_history=torch.zeros(1, 3, 1, 1, 3))
            self.reads = 0

        @property
        def data(self):
            """Refresh from the last PhysX solve, overwriting current and history as the SDK can."""
            self.reads += 1
            self._data.force_matrix_w[..., 2] = self.force
            self._data.force_matrix_w_history[:, 0].copy_(self._data.force_matrix_w)
            return self._data

    deck, ground = LazyContact(.2771618664), LazyContact(.01)
    prior = dict(global_sample_id=698, episode_id=1, episode_sample_id=696)
    current = dict(global_sample_id=698, episode_id=2, episode_sample_id=0)
    cold = isaac.snapshot_contact_audit(deck, ground, current, threshold=.025, reset=True)
    assert cold["contact_readback"] is None
    assert (deck.reads, ground.reads) == (0, 0)
    # Only the existing truth path refreshes the SDK caches after a solve.
    _ = deck.data, ground.data
    solved = isaac.snapshot_contact_audit(deck, ground, prior, threshold=.025)
    assert solved["contact"] is True and solved["ground_contact"] is False
    assert solved["contact_readback"]["force_n"] == pytest.approx([.2771618664, .01])
    for sensor in (deck, ground):
        sensor._data.force_matrix_w.zero_()
        sensor._data.force_matrix_w_history.zero_()
    reset = isaac.snapshot_contact_audit(deck, ground, current, threshold=.025, reset=True,
                                         last_solved=solved["contact_readback"])
    assert (deck.reads, ground.reads) == (1, 1)
    assert reset["contact_readback"] == solved["contact_readback"]
    assert reset["contact_readback_fresh"] is False
    assert reset["raw_contact_force_n"] is None and reset["contact"] is None
    assert reset["contact_cache_n"] == [[0., 0.], [0., 0.]]
    reset["contact_readback"]["force_n"][0] = .5
    assert solved["contact_readback"]["force_n"][0] == pytest.approx(.2771618664)

    ground.force = .025
    _ = ground.data
    boundary = isaac.snapshot_contact_audit(deck, ground, prior, threshold=.025)
    assert boundary["ground_contact"] is False


def test_reset_contact_gate_checks_clear_cache_and_original_solve_identity():
    """A real previous force may survive as evidence while a stale cache or fresh label must fail."""
    from _cold_start_checks import check_sample

    solved = audit_rows()[-1]
    readback = dict(global_sample_id=solved["global_sample_id"], episode_id=solved["episode_id"],
                    episode_sample_id=solved["episode_sample_id"], force_n=[.2771618664, 0.])
    solved.update(contact_audit_version=2, contact=True, raw_contact_force_n=readback["force_n"][0],
                  contact_readback=readback, contact_readback_fresh=True, contact_cache_n=None)
    reset, = audit_rows(0, reset_sample_id=solved["sample_id"])
    reset.update(contact_audit_version=2, episode_id=4, sdk_policy_steps=solved["sdk_policy_steps"],
                 contact=None, ground_contact=None, raw_contact_force_n=None,
                 contact_readback=readback, contact_readback_fresh=False, contact_cache_n=[[0., 0.], [0., 0.]])
    reset["packet"].update(episode_id=4, packet_id=solved["packet"]["packet_id"] + 1)
    reset["installed_packet_ids"] = [reset["packet"]["packet_id"]]
    check_sample(reset, solved, TOLERANCE)
    again = dict(reset, episode_id=5)
    again["packet"] = dict(reset["packet"], episode_id=5, packet_id=reset["packet"]["packet_id"] + 1)
    again["consumed"] = again["packet"]
    again["installed_packet_ids"] = [again["packet"]["packet_id"]]
    check_sample(again, reset, TOLERANCE)
    for corrupt, match in (
        (dict(contact_readback_fresh=True), "reset contact readback freshness"),
        (dict(contact_cache_n=[[0., .277], [0., 0.]]), "reset contact cache"),
        (dict(contact_readback=dict(readback, episode_id=4)), "previous contact source"),
    ):
        with pytest.raises(ValueError, match=match):
            check_sample(dict(reset, **corrupt), solved, TOLERANCE)


def test_solved_contact_gate_rejects_an_old_force_labeled_as_the_current_solve():
    """The next actual solve must provide its own force source even if the values match."""
    from _cold_start_checks import check_sample

    reset, solved = audit_rows(1)
    reset.update(contact_audit_version=2, contact=None, ground_contact=None, raw_contact_force_n=None,
                 contact_readback=None, contact_readback_fresh=False, contact_cache_n=[[0., 0.], [0., 0.]])
    solved.update(contact_audit_version=2, contact_readback_fresh=True, contact_cache_n=None,
                  contact_readback={**{key: solved[key] for key in (
                      "global_sample_id", "episode_id", "episode_sample_id"
                  )}, "force_n": [0., 0.]})
    check_sample(reset, None, TOLERANCE)
    check_sample(solved, reset, TOLERANCE, source=reset)
    solved["contact_readback"]["global_sample_id"] -= 1
    with pytest.raises(ValueError, match="solved contact readback provenance"):
        check_sample(solved, reset, TOLERANCE, source=reset)
