import math

import torch

from quadcopter_waypoint.utils.physical_deck_attitude_math import quat_apply, quat_from_euler_xyz
from quadcopter_waypoint.utils.px4_reference_adapter import deck_contact_point_velocity


TOL = 1.0e-6


def _f32(values):
    return torch.tensor(values, dtype=torch.float32)


def _case_velocity(
    r_d,
    omega_w,
    center_velocity=(0.0, 0.0, 0.0),
    euler_deg=(0.0, 0.0, 0.0),
):
    deck_position = _f32([[1.2, -0.7, 0.3]])
    roll, pitch, yaw = (math.radians(value) for value in euler_deg)
    quat = quat_from_euler_xyz(_f32([roll]), _f32([pitch]), _f32([yaw]))
    r_world = quat_apply(quat, _f32([r_d]))
    contact_point = deck_position + r_world
    center_velocity_t = _f32([center_velocity])
    omega_t = _f32([omega_w])
    oracle = center_velocity_t + torch.cross(omega_t, r_world, dim=-1)
    proposed = deck_contact_point_velocity(deck_position, center_velocity_t, omega_t, contact_point)
    return r_world, oracle, proposed


def test_zero_offset_and_zero_angular_velocity_negative_controls():
    _, oracle_zero_omega, proposed_zero_omega = _case_velocity(
        r_d=(0.20, -0.15, 0.02),
        omega_w=(0.0, 0.0, 0.0),
        center_velocity=(0.2, -0.1, 0.05),
    )
    torch.testing.assert_close(proposed_zero_omega, oracle_zero_omega, atol=TOL, rtol=0.0)

    _, oracle_zero_offset, proposed_zero_offset = _case_velocity(
        r_d=(0.0, 0.0, 0.0),
        omega_w=(0.2, -0.3, 0.4),
        center_velocity=(0.2, -0.1, 0.05),
    )
    torch.testing.assert_close(proposed_zero_offset, oracle_zero_offset, atol=TOL, rtol=0.0)


def test_pure_roll_pitch_and_yaw_signs_match_right_hand_rule():
    _, roll_oracle, roll_proposed = _case_velocity(r_d=(0.0, 0.15, 0.03), omega_w=(0.4, 0.0, 0.0))
    assert float(roll_oracle[0, 2]) > 0.0
    assert float(roll_oracle[0, 1]) < 0.0
    torch.testing.assert_close(roll_proposed, roll_oracle, atol=TOL, rtol=0.0)

    _, pitch_oracle, pitch_proposed = _case_velocity(r_d=(0.20, 0.0, 0.03), omega_w=(0.0, 0.3, 0.0))
    assert float(pitch_oracle[0, 2]) < 0.0
    assert float(pitch_oracle[0, 0]) > 0.0
    torch.testing.assert_close(pitch_proposed, pitch_oracle, atol=TOL, rtol=0.0)

    _, yaw_oracle, yaw_proposed = _case_velocity(r_d=(0.20, 0.0, 0.0), omega_w=(0.0, 0.0, 0.35))
    torch.testing.assert_close(yaw_oracle, _f32([[0.0, 0.07, 0.0]]), atol=TOL, rtol=0.0)
    torch.testing.assert_close(yaw_proposed, yaw_oracle, atol=TOL, rtol=0.0)


def test_positive_y_mixed_xy_and_rotated_deck_offsets_match_independent_oracle():
    cases = (
        ((0.0, 0.15, 0.0), (0.0, 0.0, -math.radians(20.0)), (0.0, 0.0, 0.0)),
        ((0.20, -0.15, 0.02), (0.2, -0.1, 0.3), (0.0, 0.0, 0.0)),
        ((0.20, 0.10, 0.03), (0.2, -0.25, 0.35), (8.0, -6.0, 25.0)),
    )
    for r_d, omega_w, euler_deg in cases:
        _, oracle, proposed = _case_velocity(
            r_d=r_d,
            omega_w=omega_w,
            center_velocity=(0.18, -0.12, 0.06),
            euler_deg=euler_deg,
        )
        torch.testing.assert_close(proposed, oracle, atol=TOL, rtol=0.0)


def test_combined_linear_and_angular_motion_has_float32_level_max_abs_error():
    _, oracle, proposed = _case_velocity(
        r_d=(0.20, -0.12, 0.025),
        omega_w=(0.18, -0.22, 0.31),
        center_velocity=(0.25, -0.14, 0.09),
        euler_deg=(7.0, -5.0, 18.0),
    )
    max_abs_error = torch.max(torch.abs(proposed - oracle))
    assert float(max_abs_error) <= TOL
