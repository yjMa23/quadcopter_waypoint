"""Rigid-point mathematics shared by estimation, reference conversion and truth metrics."""

import torch
from .contracts import ContactState, KinematicState, VehicleModel
from quadcopter_waypoint.utils.physical_deck_attitude_math import (
    quat_apply,
    quat_apply_inverse,
)


def contact_state(
    body: KinematicState, deck: KinematicState, model: VehicleModel
) -> ContactState:
    """Compute c/f motion in SI; D origin is the deck top centre, not its COM."""
    r_c = quat_apply(deck.q_w, deck.p_w.new_tensor(model.r_dc_m).expand_as(deck.p_w))
    r_f = quat_apply(body.q_w, body.p_w.new_tensor(model.r_bf_m).expand_as(body.p_w))
    pc, pf = deck.p_w + r_c, body.p_w + r_f
    vc = deck.v_w + torch.cross(deck.omega_w, r_c, dim=-1)
    vf = body.v_w + torch.cross(body.omega_w, r_f, dim=-1)
    e = quat_apply_inverse(deck.q_w, pf - pc)
    u = quat_apply_inverse(deck.q_w, vf - vc)
    # Physical relative point velocity differs from the derivative in rotating deck coordinates.
    edot = u - torch.cross(quat_apply_inverse(deck.q_w, deck.omega_w), e, dim=-1)
    return ContactState(pc, vc, pf, vf, e, u, edot)


def relative_action_to_body_reference(body, deck, model, u_d):
    """Convert desired physical foot-relative velocity [N,3] to body-point ENU m/s."""
    contact = contact_state(body, deck, model)
    r_f = quat_apply(body.q_w, body.p_w.new_tensor(model.r_bf_m).expand_as(body.p_w))
    return (
        contact.v_c_w
        + quat_apply(deck.q_w, u_d)
        - torch.cross(body.omega_w, r_f, dim=-1)
    )
