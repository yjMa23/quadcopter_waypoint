"""Pure PX4 v1.16 message contract; no implicit connection or hardware commands."""

import math
from urllib.parse import urlparse
from ..contracts import ReferenceCommand


def flu_to_frd(vector):
    """Convert one body vector from FLU to FRD; preserve SI units."""
    return [vector[0], -vector[1], -vector[2]]


def encode_px4_command(command: ReferenceCommand, now_s: float, index: int = 0) -> dict:
    """Encode one fresh Route A row into ROS-neutral PX4 fields; reject other modes."""
    if command.mode != "velocity":
        raise ValueError("Only Route A velocity mode is qualified by this contract")
    if not command.time_s <= now_s <= command.valid_until_s:
        raise ValueError("Reference is future-dated or expired")
    v, a = command.v_enu_mps[index].tolist(), command.a_ff_enu_mps2[index].tolist()
    yaw, rate = float(command.yaw_enu_rad[index]), float(
        command.yaw_rate_enu_rps[index]
    )
    if not all(math.isfinite(x) for x in v + a + [yaw, rate]):
        raise ValueError("Nonfinite velocity/acceleration/heading")
    stamp = int(now_s * 1e6)
    return {
        "offboard": dict(
            timestamp=stamp,
            position=False,
            velocity=True,
            acceleration=False,
            attitude=False,
            body_rate=False,
            thrust_and_torque=False,
            direct_actuator=False,
        ),
        "trajectory": dict(
            timestamp=stamp,
            position=[math.nan] * 3,
            velocity=[v[1], v[0], -v[2]],
            acceleration=[a[1], a[0], -a[2]],
            jerk=[math.nan] * 3,
            yaw=math.atan2(math.cos(yaw), math.sin(yaw)),
            yawspeed=-rate,
        ),
    }


def validate_sitl_endpoint(endpoint: str, simulator_identity: str) -> tuple[str, int]:
    """Accept only explicit loopback UDP and a separately verified PX4 SITL identity."""
    parsed = urlparse(endpoint)
    if (
        parsed.scheme != "udp"
        or parsed.hostname not in ("localhost", "127.0.0.1", "::1")
        or not parsed.port
        or simulator_identity != "PX4 SITL"
    ):
        raise ValueError("An identified loopback PX4 SITL endpoint is required")
    return parsed.hostname, parsed.port


class StreamLifecycle:
    """Track 25 Hz prestream readiness; loss removes authority without arming anything."""

    def __init__(self):
        """Initialize a disconnected stream; this object never sends mode/arm commands."""
        self.first_s = None
        self.last_s = None

    def update(self, now_s: float, valid: bool) -> bool:
        """Return ready after 1 s of valid heartbeats with gaps below 0.5 s."""
        if not valid or (self.last_s is not None and now_s - self.last_s >= 0.5):
            self.first_s = None
        if not valid:
            self.last_s = None
            return False
        if self.first_s is None:
            self.first_s = now_s
        self.last_s = now_s
        return now_s - self.first_s >= 1.0
