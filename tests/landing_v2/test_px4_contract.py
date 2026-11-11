"""Catch frame, authority, expiry, and endpoint errors at the PX4 boundary."""

import math
import pytest
import torch
from quadcopter_waypoint.landing_v2.contracts import ReferenceCommand
from quadcopter_waypoint.landing_v2.backends.px4 import (
    encode_px4_command,
    flu_to_frd,
    validate_sitl_endpoint,
    StreamLifecycle,
)


def command(**changes):
    """Return one SI/ENU velocity command, optionally replacing named fields."""
    fields = dict(
        time_s=1.0,
        valid_until_s=1.2,
        mode="velocity",
        v_enu_mps=torch.tensor([[1.0, 2.0, 3.0]]),
        a_ff_enu_mps2=torch.tensor([[0.1, 0.2, 0.3]]),
        yaw_enu_rad=torch.tensor([0.0]),
        yaw_rate_enu_rps=torch.tensor([0.4]),
    )
    return ReferenceCommand(**(fields | changes))


def test_velocity_mapping_and_unique_control_mode():
    """An ENU reference must select only velocity control with position disabled."""
    msg = encode_px4_command(command(), now_s=1.1)
    assert msg["trajectory"]["velocity"] == [2.0, 1.0, -3.0]
    assert msg["trajectory"]["acceleration"] == pytest.approx([0.2, 0.1, -0.3])
    assert all(math.isnan(x) for x in msg["trajectory"]["position"])
    assert msg["trajectory"]["yaw"] == pytest.approx(math.pi / 2)
    assert msg["trajectory"]["yawspeed"] == pytest.approx(-0.4)
    assert [k for k, v in msg["offboard"].items() if v is True] == ["velocity"]
    assert flu_to_frd([1, 2, 3]) == [1, -2, -3]


def test_expired_future_and_conflicting_commands_are_rejected():
    """Stale/anticipatory packets or attitude modes cannot pass a velocity boundary."""
    for now in (0.9, 1.21):
        with pytest.raises(ValueError):
            encode_px4_command(command(), now_s=now)
    with pytest.raises(ValueError):
        encode_px4_command(command(mode="velocity+attitude"), now_s=1.0)


@pytest.mark.parametrize(
    "endpoint",
    [
        "udp://192.168.1.1:14540",
        "/dev/ttyACM0",
        "udp://0.0.0.0:14540",
        "udp://localhost.evil:14540",
    ],
)
def test_only_explicit_local_simulator_is_allowed(endpoint):
    """A transport address alone never authorizes real autopilot access."""
    with pytest.raises(ValueError):
        validate_sitl_endpoint(endpoint, simulator_identity="PX4 SITL")
    assert validate_sitl_endpoint(
        "udp://127.0.0.1:14540", simulator_identity="PX4 SITL"
    ) == ("127.0.0.1", 14540)
    with pytest.raises(ValueError):
        validate_sitl_endpoint("udp://localhost:14540", simulator_identity="unknown")


def test_heartbeat_requires_prestream_and_loss_exits():
    """One second of healthy stream is required, then expiry removes authority."""
    stream = StreamLifecycle()
    for i in range(26):
        ready = stream.update(i * 0.04, valid=True)
    assert ready
    assert not stream.update(1.6, valid=False)
