"""Truth-only evaluation must reject false handovers and consume each physical interval once."""

import pytest
import torch
from quadcopter_waypoint.landing_v2.evaluator import LandingEvaluator
from quadcopter_waypoint.landing_v2.contracts import TruthSnapshot, VehicleModel
from quadcopter_waypoint.landing_v2.geometry import contact_state
from test_geometry import state


def feed(e, i, contact=True, safe=True, fatal=False, unload=False, scale=1.0):
    """Feed one physical sample with explicit actually-applied authority and wrench scale."""
    flags = [torch.full((e.n,), x, dtype=torch.bool) for x in (contact, safe, fatal)]
    z = torch.zeros(e.n)
    truth = TruthSnapshot(
        *flags, contact_state(state(), state(), VehicleModel()), z, z, z
    )
    return e.consume(
        i, 0.01, truth, torch.full((e.n,), unload), torch.full((e.n,), scale)
    )


def test_support_unload_retention_boundaries_and_fatal_priority():
    """Last support/unload samples cannot count twice; a final fatal prevents success."""
    e = LandingEvaluator(1, "cpu")
    for i in range(1, 12):
        feed(e, i)
    assert not e.support_confirmed.item()
    feed(e, 12)
    assert e.support_confirmed.item()
    for i in range(13, 53):
        feed(e, i, unload=True, scale=0.0 if i == 52 else 0.5)
    assert e.retention_s.item() == 0
    for i in range(53, 152):
        feed(e, i, unload=True, scale=0.0)
    assert not e.success.item()
    feed(e, 152, unload=True, scale=0.0, fatal=True)
    assert e.failure.item() and not e.success.item()


def test_false_estimate_unload_is_rejected_and_duplicate_reverse_reset_are_safe():
    """Estimated contact cannot certify truth support or advance other rows on reset."""
    e = LandingEvaluator(2, "cpu")
    feed(e, 1, contact=False, safe=False, unload=True, scale=0.99)
    assert e.failure.all() and not e.success.any()
    before = e.elapsed_s.clone()
    feed(e, 1)
    assert torch.equal(e.elapsed_s, before)
    with pytest.raises(ValueError):
        feed(e, 0)
    e.reset(torch.tensor([1]), 1)
    feed(e, 2)
    assert e.samples.tolist() == [1, 1]


def test_executed_zero_output_hold_is_required_for_success():
    """True support alone cannot substitute for executed unload and a full safe hold."""
    e = LandingEvaluator(1, "cpu")
    for i in range(1, 13):
        feed(e, i)
    for i in range(13, 53):
        feed(e, i, unload=True, scale=0.0 if i == 52 else 0.5)
    for i in range(53, 153):
        feed(e, i, unload=True, scale=0.0)
    assert e.success.item() and not e.failure.item()
    assert e.elapsed_s.item() == pytest.approx(1.52)


def test_historical_support_does_not_authorize_a_later_premature_handover():
    """A support loss before unload invalidates confirmation and requires a new continuous interval."""
    e = LandingEvaluator(1, "cpu")
    for i in range(1, 13):
        feed(e, i)
    feed(e, 13, contact=False, safe=False)
    feed(e, 14, unload=True, scale=0.99)
    assert e.failure.item() and not e.success.item()


def test_contact_loss_on_first_unload_interval_is_failure():
    """The first actually-unloading interval cannot evade contact-loss checks via the prior phase."""
    e = LandingEvaluator(1, "cpu")
    for i in range(1, 13):
        feed(e, i)
    feed(e, 13, contact=False, safe=False, unload=True, scale=0.99)
    assert e.failure.item()
