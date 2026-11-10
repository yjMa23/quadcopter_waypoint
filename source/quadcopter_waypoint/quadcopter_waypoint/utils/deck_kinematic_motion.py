"""Qualified CPU kinematic-target boundary; all poses are in world meters."""

import torch


def require_cpu_target_backend(device: str, gpu_dynamics: bool, suppress_readback: bool) -> None:
    """Raise for unqualified scene/device settings; never fall back to absolute pose writes.

    Args are the actual simulation device, GPU-dynamics flag and readback setting.
    Only CPU tensors with CPU dynamics and readback passed the frozen six-case gate.
    """
    if str(device) != "cpu" or gpu_dynamics or suppress_readback:
        raise RuntimeError("physics_rate_kinematic_v1 requires the qualified CPU target backend")


def require_zero_reset_twist(twist_w: torch.Tensor) -> None:
    """Reject carried native world twist (m/s, rad/s) before changing any reset state.

    CPU kinematic velocity writes are unsupported. A nonzero previous interval
    would contaminate the new episode's observation and held policy reference.
    This guard returns nothing and never masks raw state with command-cache zeros.
    """
    if torch.any(twist_w != 0):
        raise RuntimeError(
            "CPU kinematic reset twist isolation is unsupported: native previous-interval twist remains; "
            "refusing to initialize a new episode with a stale held reference"
        )


def submit_pose_target(view, targets_xyzw: torch.Tensor, pose_wxyz: torch.Tensor, env_ids: torch.Tensor) -> None:
    """Submit indexed world poses (meters, wxyz) using a persistent full-view xyzw buffer.

    Mutates only selected target rows; returns nothing. Indices must be unique and
    within the view. PhysX requires a full buffer even for a partial environment reset.
    This submits solver targets and never writes the asset's actual-state cache.
    """
    if targets_xyzw.shape != (view.count, 7) or pose_wxyz.shape != (env_ids.numel(), 7):
        raise ValueError("Kinematic targets require a full-view buffer and one pose per selected index")
    if env_ids.ndim != 1 or env_ids.unique().numel() != env_ids.numel():
        raise ValueError("Kinematic target indices must be a unique vector")
    if torch.any((env_ids < 0) | (env_ids >= view.count)):
        raise ValueError("Kinematic target index outside the rigid-body view")
    targets_xyzw[env_ids] = pose_wxyz[:, [0, 1, 2, 4, 5, 6, 3]]
    view.set_kinematic_targets(targets_xyzw, env_ids)
