"""Rigid point kinematics: catch missing cross products, frame/sign and schema errors."""

import pytest
import torch
from quadcopter_waypoint.landing_v2.contracts import (
    KinematicState,
    VehicleModel,
    OBS_SCHEMA,
)
from quadcopter_waypoint.landing_v2.geometry import (
    contact_state,
    relative_action_to_body_reference,
)
from quadcopter_waypoint.utils.physical_deck_attitude_math import quat_from_euler_xyz


def state(p=(0, 0, 0), v=(0, 0, 0), w=(0, 0, 0), q=(1, 0, 0, 0)):
    """Build an SI single-body state with literal world-frame values."""
    return KinematicState(
        *(torch.tensor([x], dtype=torch.float64) for x in (p, q, v, w))
    )


def test_rotating_eccentric_target_and_foot_compensation():
    """Both deck target and body foot velocities need their own rigid-body terms."""
    body, deck = state(w=(0, 1, 0)), state(w=(0, 0, 1))
    model = VehicleModel(r_dc_m=(0.1, 0, 0))
    c = contact_state(body, deck, model)
    assert c.v_c_w.tolist()[0] == pytest.approx([0, 0.1, 0])
    assert c.v_f_w.tolist()[0] == pytest.approx([-0.035, 0, 0])
    assert relative_action_to_body_reference(
        body, deck, model, torch.zeros(1, 3, dtype=torch.float64)
    ).tolist()[0] == pytest.approx([0.035, 0.1, 0])


def test_rotating_error_derivative_includes_transport_term():
    """Zero physical relative velocity does not freeze position in a rotating frame."""
    body, deck = state(p=(1, 0, 0.035)), state(w=(0, 0, 1))
    c = contact_state(body, deck, VehicleModel())
    assert c.e_dot_d.tolist()[0] == pytest.approx([0, -1, 0])
    translated = contact_state(
        state(p=(1, 0, 0.035), v=(1, 2, 3)), state(v=(1, 2, 3)), VehicleModel()
    )
    assert translated.u_d.abs().max() == 0


def test_quaternion_sign_and_rotated_points():
    """q/-q must produce equal positions and physical relative velocities."""
    a = state(q=(0.7071067811865476, 0, 0, 0.7071067811865476))
    b = state(q=(-0.7071067811865476, 0, 0, -0.7071067811865476))
    ca, cb = [
        contact_state(state(p=(1, 0, 0.035)), d, VehicleModel(r_dc_m=(0.1, 0, 0)))
        for d in (a, b)
    ]
    assert ca.e_d.tolist()[0] == pytest.approx([-0.1, -1, 0])
    torch.testing.assert_close(ca.e_d, cb.e_d)


def test_schema_slices_hash_and_units_are_explicit():
    """Encoding changes must alter the schema hash; offsets cannot silently be mm."""
    assert sum(f.size for f in OBS_SCHEMA.fields) == OBS_SCHEMA.dim
    assert OBS_SCHEMA.slices["remaining_s"].stop == OBS_SCHEMA.dim
    assert OBS_SCHEMA.hash != OBS_SCHEMA.with_field_unit("e_d", "mm").hash
    with pytest.raises(ValueError):
        VehicleModel(offset_unit="mm")
    with pytest.raises(ValueError):
        contact_state(state(), state(), VehicleModel(r_bf_m=(0, 0, -35)))


def test_isaac_reader_uses_link_pose_and_link_velocity_at_the_same_point():
    """Isaac's legacy root_pos is link-based but root_lin_vel is COM-based; avoid that mixed state."""
    from types import SimpleNamespace
    from quadcopter_waypoint.landing_v2.backends.isaac import read_body_state

    link = state(w=(0, 1, 0))
    data = SimpleNamespace(
        root_pos_w=link.p_w,
        root_quat_w=link.q_w,
        root_lin_vel_w=torch.tensor([[0.1, 0, 0]], dtype=torch.float64),
        root_ang_vel_w=link.omega_w,
        root_link_pos_w=link.p_w,
        root_link_quat_w=link.q_w,
        root_link_lin_vel_w=link.v_w,
        root_link_ang_vel_w=link.omega_w,
    )
    body = read_body_state(SimpleNamespace(data=data))
    c = contact_state(body, state(), VehicleModel())
    assert c.v_f_w.tolist()[0] == pytest.approx([-0.035, 0, 0])
