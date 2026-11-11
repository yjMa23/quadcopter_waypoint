"""SI, ENU/FLU, wxyz contracts for the v2 reference pipeline."""
from dataclasses import dataclass
import torch

TASK_ID = 'Isaac-Quadcopter-ShipLanding-Hierarchical-Direct-v2'
CONTROL_VERSION = 'route-a-velocity-acceleration-yaw-v2'
ACTION_VERSION = 'foot-relative-physical-velocity-stage-v2'


@dataclass(frozen=True)
class ReferenceCommand:
    """Batched Route A setpoint; time/expiry in seconds, vectors [N,3] in ENU SI."""
    time_s: float
    valid_until_s: float
    mode: str
    v_enu_mps: torch.Tensor
    a_ff_enu_mps2: torch.Tensor
    yaw_enu_rad: torch.Tensor
    yaw_rate_enu_rps: torch.Tensor
