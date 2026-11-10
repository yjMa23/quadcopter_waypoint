"""Exercise physical-time lifecycle sequences independently of Kit."""

import pytest
import torch
from quadcopter_waypoint.utils.landing_lifecycle import (
    LandingLifecycle,
    LandingLifecycleCfg,
)


def sample(life, i, dt=0.01, contact=True, safe=True, fatal=False):
    """Feed one completed interval with broadcast test predicates."""
    flags = [
        torch.full((life.num_envs,), x, dtype=torch.bool)
        for x in (contact, safe, fatal)
    ]
    return life.update(i, dt, *flags)


@pytest.mark.parametrize("dt,count", [(0.01, 12), (0.005, 24)])
def test_support_and_full_retention_have_physical_time(dt, count):
    """Support is intermediate, and its final sample never counts toward unloading."""
    life = LandingLifecycle(1, "cpu", LandingLifecycleCfg())
    for i in range(1, count):
        sample(life, i, dt)
        assert life.stage.item() == life.SUPPORT_CONFIRM
    sample(life, count, dt)
    assert life.stage.item() == life.UNLOADING
    assert not life.success.item()
    for i in range(count + 1, count + round(0.4 / dt) + 1):
        sample(life, i, dt)
    assert life.stage.item() == life.RETAIN
    assert life.retention_s.item() == 0
    end = count + round(0.4 / dt) + round(1 / dt)
    for i in range(count + round(0.4 / dt) + 1, end):
        sample(life, i, dt)
        assert not life.success.item()
    sample(life, end, dt)
    assert life.success.item() and not life.failure.item()
    assert life.confirmed_s.item() == pytest.approx(1.52)


def test_duplicate_reverse_partial_reset_and_snapshot():
    """A selected reset discards old samples without changing continuing rows."""
    life = LandingLifecycle(2, "cpu", LandingLifecycleCfg())
    for i in range(1, 7):
        sample(life, i)
    before = life.snapshot(torch.tensor([0, 1]))
    sample(life, 6)
    assert torch.equal(before["support_s"], life.support_s)
    with pytest.raises(ValueError, match="order"):
        sample(life, 5)
    life.reset(torch.tensor([1]), 6)
    sample(life, 6)
    assert life.support_s[1] == 0
    sample(life, 7)
    assert life.support_s.tolist() == pytest.approx([0.07, 0.01])
    assert before["support_s"].tolist() == pytest.approx([0.06, 0.06])
    assert life.samples.tolist() == [7, 1]


def test_unsafe_support_resets_and_hover_never_succeeds():
    """Only continuous safe support can initiate terminal handover."""
    life = LandingLifecycle(1, "cpu", LandingLifecycleCfg())
    for i in range(1, 12):
        sample(life, i)
    sample(life, 12, safe=False)
    assert life.support_s.item() == 0
    sample(life, 13, contact=False, safe=False)
    assert life.stage.item() == life.FLYING
    for i in range(14, 200):
        sample(life, i, contact=False, safe=False)
    assert not life.success.item() and not life.failure.item()


@pytest.mark.parametrize("phase,reason", [("unload", 2), ("retain", 3)])
def test_active_separation_is_failure_after_historical_support(phase, reason):
    """A historical support event cannot hide terminal separation."""
    life = LandingLifecycle(1, "cpu", LandingLifecycleCfg())
    last = 12 if phase == "unload" else 52
    for i in range(1, last + 1):
        sample(life, i)
    sample(life, last + 1, contact=False, safe=False)
    assert life.failure.item() and life.failure_code.item() == reason
    assert life.first_support_s.item() == pytest.approx(0.12)
    for i in range(last + 2, 200):
        sample(life, i)
    assert not life.success.item()


def test_fatal_wins_on_success_sample_and_events_latch():
    """Fatal contact wins even on the exact sample that would complete retention."""
    life = LandingLifecycle(1, "cpu", LandingLifecycleCfg())
    for i in range(1, 152):
        sample(life, i)
    sample(life, 152, fatal=True)
    assert life.failure.item() and not life.success.item()
    assert life.failure_code.item() == 1
    sample(life, 153)
    assert life.failure_code.item() == 1
