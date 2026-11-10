"""Pure append-only observation schema and mandatory checkpoint version contract."""

import torch

TASK_ID = "Isaac-Quadcopter-ShipLanding-Px4ReferenceLoop-Direct-v1"
CONTRACT = dict(
    task=TASK_ID,
    observation="reference_loop_obs_v1:42",
    action="continuous_stage_relative_velocity_v1:4",
    physics="physics_rate_kinematic_v1:cpu:100Hz",
    evaluator="landing_lifecycle_v1:0.12:0.40:1.00",
    control="reference_loop_v1:25Hz:velocity_attitude:unload",
)


def check_contract(saved: dict) -> None:
    """Reject missing or unequal semantic tags before model/RMS restoration."""
    if saved != CONTRACT:
        raise ValueError(
            f"incompatible reference-loop checkpoint: expected {CONTRACT}, got {saved}"
        )


def build_observation(
    base,
    error_d,
    velocity_d,
    reference_d,
    quaternion_wxyz,
    stage,
    support_s,
    retention_s,
    unload_fraction,
):
    """Append SI deck-frame contact error/velocity, held references and bounded lifecycle state."""
    q = quaternion_wxyz / quaternion_wxyz.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    return torch.cat(
        (
            base,
            error_d,
            velocity_d,
            reference_d,
            q,
            torch.nn.functional.one_hot(stage, 4).to(base.dtype),
            support_s.clamp(0, 0.12).to(base.dtype)[:, None],
            retention_s.clamp(0, 1.0).to(base.dtype)[:, None],
            unload_fraction.clamp(0, 1).to(base.dtype)[:, None],
        ),
        dim=-1,
    )
