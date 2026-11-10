"""Exercise the target API boundary without starting Kit; runtime checks use the real task."""

import pytest
import torch

from quadcopter_waypoint.utils.deck_kinematic_motion import require_cpu_target_backend, submit_pose_target
from quadcopter_waypoint.utils.deck_kinematic_motion import require_zero_reset_twist, reset_kinematic_native_state


class NativeResetView:
    """Model indexed flag/reset side effects for API-boundary tests, not physics qualification."""

    def __init__(self, fail=False):
        """Create three moving/enabled bodies and an optional one-shot backend error."""
        self.count = 3
        self.flags = torch.zeros(3, 1, dtype=torch.uint8)
        self.velocity = torch.arange(18, dtype=torch.float32).reshape(3, 6)
        self.fail = fail
        self.calls = 0

    def get_disable_simulations(self):
        """Return current activation flags; callers must clone before changing them."""
        return self.flags

    def get_velocities(self):
        """Return native-like velocity storage used to test postconditions."""
        return self.velocity

    def set_disable_simulations(self, flags, ids):
        """Change selected flags and clear velocity on disable, optionally raising once."""
        self.calls += 1
        self.flags[ids] = flags[ids]
        disabled_ids = ids[flags[ids].flatten().bool()]
        self.velocity[disabled_ids] = 0
        if self.fail and disabled_ids.numel():
            self.fail = False
            raise RuntimeError("injected backend error")


def test_native_reset_clears_selected_twist_and_restores_flags():
    """Reordered reset must clear real backing storage while preserving the unselected body."""
    view = NativeResetView()
    before = view.velocity.clone()
    ids = torch.tensor([2, 0])
    reset_kinematic_native_state(view, ids)
    torch.testing.assert_close(view.velocity[ids], torch.zeros(2, 6), atol=0, rtol=0)
    torch.testing.assert_close(view.velocity[1], before[1], atol=0, rtol=0)
    assert view.calls == 2 and torch.count_nonzero(view.flags) == 0


def test_native_reset_restores_activation_after_backend_error():
    """An exception must not leave selected bodies disabled and silently remove collisions."""
    view = NativeResetView(fail=True)
    with pytest.raises(RuntimeError, match="injected backend error"):
        reset_kinematic_native_state(view, torch.tensor([2, 0]))
    assert torch.count_nonzero(view.flags) == 0


def test_native_reset_validates_indices_and_preserves_pre_disabled_body():
    """Reject invalid input before writes; never re-enable an intentionally disabled body."""
    view = NativeResetView()
    for ids in (torch.tensor([1, 1]), torch.tensor([-1]), torch.tensor([3])):
        with pytest.raises(ValueError):
            reset_kinematic_native_state(view, ids)
    reset_kinematic_native_state(view, torch.tensor([], dtype=torch.long))
    assert view.calls == 0
    view.flags[1] = 1
    with pytest.raises(RuntimeError, match="already disabled"):
        reset_kinematic_native_state(view, torch.tensor([1]))
    assert view.calls == 0 and view.flags[1] == 1


class TargetView:
    """Capture PhysX-bound buffers; count is the full rigid-body view size."""

    count = 3

    def set_kinematic_targets(self, targets, indices):
        """Keep copies of world xyz/xyzw targets and selected view indices; return nothing."""
        self.targets = targets.clone()
        self.indices = indices.clone()


def test_partial_target_uses_full_buffer_and_preserves_other_environments():
    """A reordered reset must update only indexed poses and convert wxyz to xyzw once."""
    view = TargetView()
    targets = torch.arange(21, dtype=torch.float32).reshape(3, 7)
    before = targets.clone()
    ids = torch.tensor([2, 0])
    poses = torch.tensor([[5., 6., 7., 1., 0., 0., 0.], [1., 2., 3., 0., 1., 0., 0.]])
    submit_pose_target(view, targets, poses, ids)
    assert view.targets.shape == (3, 7)
    torch.testing.assert_close(view.targets[1], before[1])
    torch.testing.assert_close(view.targets[ids], poses[:, [0, 1, 2, 4, 5, 6, 3]])
    torch.testing.assert_close(view.indices, ids)


def test_target_boundary_rejects_short_buffer_and_duplicate_or_invalid_indices():
    """Reject malformed PhysX writes before they can affect another environment."""
    for buffer, ids in ((torch.zeros(2, 7), [0]), (torch.zeros(3, 7), [1, 1]),
                        (torch.zeros(3, 7), [-1]), (torch.zeros(3, 7), [3])):
        with pytest.raises(ValueError):
            submit_pose_target(TargetView(), buffer, torch.zeros(len(ids), 7), torch.tensor(ids))


def test_unqualified_backends_raise_instead_of_teleport_fallback():
    """Only the qualified CPU/readback backend may enable corrected runtime semantics."""
    require_cpu_target_backend("cpu", False, False)
    for device, gpu, suppress in (("cuda:0", True, True), ("cpu", True, False), ("cpu", False, True)):
        with pytest.raises(RuntimeError, match="qualified CPU"):
            require_cpu_target_backend(device, gpu, suppress)


def test_reset_rejects_carried_native_twist_before_a_new_episode_can_use_it():
    """Do not turn a previous episode's native CPU twist into a new held policy reference."""
    require_zero_reset_twist(torch.zeros(2, 6))
    for stale in (torch.tensor([[0.15, 0., 0., 0., 0., 0.]]),
                  torch.tensor([[0., 0., 0., 0.02, 0., 0.]])):
        with pytest.raises(RuntimeError, match="reset twist isolation"):
            require_zero_reset_twist(stale)
