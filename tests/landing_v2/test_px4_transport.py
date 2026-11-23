"""Exercise the PX4 transport without importing ROS or opening a connection."""

from types import SimpleNamespace
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "source/quadcopter_waypoint"))
from quadcopter_waypoint.landing_v2.backends.px4_transport import Px4Transport
from test_px4_contract import command


class FakeNode:
    """Provide the minimal injected ROS node surface with a controllable clock."""

    def __init__(self):
        """Initialize endpoint registries and a node-domain clock."""
        self.time_s, self.publishers, self.subscriptions = 101.0, {}, {}

    def create_publisher(self, message_type, topic, qos):
        """Create a recorder carrying its registration metadata."""
        publisher = SimpleNamespace(messages=[], publish=lambda message: publisher.messages.append(message))
        self.publishers[topic] = (message_type, qos, publisher)
        return publisher

    def create_subscription(self, message_type, topic, callback, qos):
        """Retain a callback so tests can inject packets synchronously."""
        self.subscriptions[topic] = (message_type, qos, callback)
        return callback

    def get_clock(self):
        """Return this fixture's controllable node clock."""
        return self

    def now(self):
        """Expose the current node time in ROS-compatible nanoseconds."""
        return SimpleNamespace(nanoseconds=round(self.time_s * 1e9))


TYPES = {name: type(name, (SimpleNamespace,), {}) for name in (
    "OffboardControlMode", "TrajectorySetpoint", "VehicleLocalPosition", "VehicleStatus"
)}


def make_transport(offset=100.0):
    """Return an isolated fake node and dependency-injected transport."""
    node = FakeNode()
    return node, Px4Transport(node, TYPES, qos_profile="sensor", clock_offset_s=offset)


def deliver_pair(node):
    """Deliver one coherent local-position and status pair on distinct clocks."""
    node.time_s = 101.02
    node.subscriptions["/fmu/out/vehicle_local_position"][2](TYPES["VehicleLocalPosition"](
        timestamp_sample=1_000_000, timestamp=1_010_000, x=1.0, y=2.0, z=-3.0,
        vx=0.1, vy=0.2, vz=-0.3, xy_valid=True, z_valid=True,
        v_xy_valid=True, v_z_valid=True))
    node.time_s = 101.03
    node.subscriptions["/fmu/out/vehicle_status"][2](TYPES["VehicleStatus"](
        timestamp=1_010_000, nav_state=14, arming_state=2))


def deliver(node, stream, source_us, received_s, **changes):
    """Deliver one packet with independently controlled source and receive times."""
    node.time_s = received_s
    if stream == "local_position":
        fields = dict(timestamp_sample=source_us, timestamp=source_us, x=1.0, y=2.0, z=-3.0,
                      vx=0.1, vy=0.2, vz=-0.3, xy_valid=True, z_valid=True,
                      v_xy_valid=True, v_z_valid=True)
        message_type = TYPES["VehicleLocalPosition"]
    else:
        fields = dict(timestamp=source_us, nav_state=14, arming_state=2)
        message_type = TYPES["VehicleStatus"]
    node.subscriptions[f"/fmu/out/vehicle_{stream}"][2](message_type(**(fields | changes)))


def test_publish_is_atomic_after_encoder_validation():
    """Publish both generated messages only after the reference passes validation."""
    node, transport = make_transport()
    encoded = transport.publish_reference(command(time_s=101.0, valid_until_s=101.1), 101.02)
    assert encoded["offboard"]["velocity"] is True
    assert [len(item[2].messages) for item in node.publishers.values()] == [1, 1]
    node, transport = make_transport()
    with pytest.raises(ValueError):
        transport.publish_reference(command(time_s=101.03, valid_until_s=101.1), 101.02)
    assert all(not item[2].messages for item in node.publishers.values())


def test_snapshot_maps_frames_and_requires_both_fresh_clocks():
    """Map NED to ENU while independently qualifying source and receive ages."""
    node, transport = make_transport()
    deliver_pair(node)
    state = transport.snapshot(101.04, 0.1)
    assert state["valid"] and state["position_enu_m"] == [2.0, 1.0, 3.0]
    assert state["sample_time_s"] == pytest.approx(101.0)
    assert state["received_time_s"] == pytest.approx(101.02)
    assert not transport.snapshot(101.14, 0.1)["valid"]
    node, unknown = make_transport(offset=None)
    deliver_pair(node)
    assert not unknown.snapshot(101.04, 0.1)["valid"]


def test_regression_invalidates_until_both_watermarks_are_reached():
    """Reject a clock regression and recover only with a coherent newer packet."""
    node, transport = make_transport()
    deliver_pair(node)
    callback = node.subscriptions["/fmu/out/vehicle_status"][2]
    node.time_s = 101.04
    callback(TYPES["VehicleStatus"](timestamp=1_005_000, nav_state=14, arming_state=2))
    assert not transport.snapshot(101.05, 0.1)["valid"]
    node.time_s = 101.06
    callback(TYPES["VehicleStatus"](timestamp=1_060_000, nav_state=14, arming_state=2))
    assert transport.snapshot(101.06, 0.1)["valid"]


@pytest.mark.parametrize("stream", ["local_position", "status"])
def test_rejected_future_packet_does_not_poison_recovery(stream):
    """Recover above accepted watermarks even below a rejected future timestamp."""
    node, transport = make_transport()
    deliver_pair(node)
    deliver(node, stream, 5_000_000, 101.04)
    assert not transport.snapshot(101.05, 0.25)["valid"]
    deliver(node, stream, 1_060_000, 101.07)
    assert transport.snapshot(101.08, 0.25)["valid"]


@pytest.mark.parametrize("stream", ["local_position", "status"])
def test_rejected_future_packet_cannot_self_heal(stream):
    """Keep impossible source-after-arrival evidence rejected until replacement."""
    node, transport = make_transport()
    deliver_pair(node)
    deliver(node, stream, 1_080_000, 101.04)
    assert not transport.snapshot(101.05, 0.25)["valid"]
    other = "status" if stream == "local_position" else "local_position"
    deliver(node, other, 1_070_000, 101.085)
    assert not transport.snapshot(101.09, 0.25)["valid"]
    deliver(node, stream, 1_090_000, 101.10)
    assert transport.snapshot(101.11, 0.25)["valid"]


@pytest.mark.parametrize("field,value", [
    ("xy_valid", False), ("z_valid", False), ("v_xy_valid", False), ("v_z_valid", False),
    ("x", float("nan")), ("vz", float("inf")),
])
def test_invalid_position_packet_does_not_poison_recovery(field, value):
    """Reject invalid position payloads without advancing accepted watermarks."""
    node, transport = make_transport()
    deliver_pair(node)
    deliver(node, "local_position", 1_080_000, 101.09, **{field: value})
    assert not transport.snapshot(101.10, 0.25)["valid"]
    deliver(node, "local_position", 1_050_000, 101.06)
    assert transport.snapshot(101.11, 0.25)["valid"]


@pytest.mark.parametrize("field", ["time_s", "valid_until_s"])
@pytest.mark.parametrize("value", [-float("inf"), float("inf"), float("nan")])
def test_nonfinite_reference_times_publish_nothing(field, value):
    """Reject nonfinite command bounds before constructing or publishing messages."""
    node, transport = make_transport()
    fields = {"time_s": 101.0, "valid_until_s": 101.1}
    fields[field] = value
    with pytest.raises((ValueError, TypeError, RuntimeError, OverflowError)):
        transport.publish_reference(command(**fields), 101.02)
    assert all(not item[2].messages for item in node.publishers.values())


@pytest.mark.parametrize("value", [-float("inf"), float("inf"), float("nan")])
def test_nonfinite_publication_time_publishes_nothing(value):
    """Reject a nonfinite publication time before constructing either message."""
    node, transport = make_transport()
    with pytest.raises(ValueError):
        transport.publish_reference(command(time_s=101.0, valid_until_s=101.1), value)
    assert all(not item[2].messages for item in node.publishers.values())


def test_snapshot_age_boundary_is_inclusive_with_representation_tolerance():
    """Accept only boundary roundoff while rejecting a genuine age excess."""
    node, transport = make_transport()
    deliver(node, "local_position", 1_100_000, 101.1)
    deliver(node, "status", 1_100_000, 101.1)
    assert transport.snapshot(101.2, 0.1)["valid"]
    assert not transport.snapshot(101.200001, 0.1)["valid"]
