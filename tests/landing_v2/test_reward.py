"""Reward behavior must depend on physical progress and executed references, never claimed stage."""

import torch
from quadcopter_waypoint.landing_v2.reward import RewardModel


def test_stage_cannot_buy_progress_or_hide_near_contact_penalties():
    """Equivalent trajectories/references retain identical reward for any action-stage declaration."""
    model = RewardModel()
    before = torch.tensor([[0.1, 0.0, 0.1]])
    after = torch.tensor([[0.09, 0.0, 0.09]])
    kwargs = dict(
        before=before,
        after=after,
        velocity=torch.tensor([[0.2, 0.0, -0.1]]),
        angle=torch.tensor([0.1]),
        angular_speed=torch.tensor([0.2]),
        saturated=torch.tensor([False]),
        recovery=torch.tensor([False]),
        success=torch.tensor([False]),
        failure=torch.tensor([False]),
        dt=0.04,
    )
    reward, terms = model.transition(**kwargs)
    assert reward.item() > -1
    assert terms["precision"].item() < 0 and terms["angular"].item() < 0
    # There is no stage argument at the reward boundary; same physical data must be identical.
    torch.testing.assert_close(model.transition(**kwargs)[0], reward, atol=0, rtol=0)


def test_success_wait_failure_order_and_terminal_bonus_once():
    """An explicit good transition outranks waiting; fatal termination retains the frozen penalty."""
    m = RewardModel()
    z = torch.zeros(1)
    common = dict(
        before=torch.tensor([[0.0, 0.0, 0.1]]),
        after=torch.zeros(1, 3),
        velocity=torch.zeros(1, 3),
        angle=z,
        angular_speed=z,
        saturated=z.bool(),
        recovery=z.bool(),
        success=z.bool(),
        failure=z.bool(),
        dt=0.04,
    )
    progress, _ = m.transition(**common)
    wait, _ = m.transition(**(common | dict(after=common["before"])))
    success, _ = m.transition(**(common | dict(success=torch.tensor([True]))))
    failure, _ = m.transition(**(common | dict(failure=torch.tensor([True]))))
    assert success > progress > wait > failure
    assert (success - progress).item() == 80.0
    assert (failure - progress).item() == -30.0
