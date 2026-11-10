"""Exercise the target API boundary without starting Kit; runtime checks use the real task."""

import pytest
import torch

from quadcopter_waypoint.utils.deck_kinematic_motion import require_cpu_target_backend, submit_pose_target
from quadcopter_waypoint.utils.deck_kinematic_motion import require_zero_reset_twist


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
