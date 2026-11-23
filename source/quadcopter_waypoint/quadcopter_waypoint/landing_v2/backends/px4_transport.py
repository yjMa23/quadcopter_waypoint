"""Dependency-injected ROS 2 transport for the PX4 Route A contract."""

import math

from .px4 import encode_px4_command


DEFAULT_TOPICS = {
    "offboard": "/fmu/in/offboard_control_mode",
    "trajectory": "/fmu/in/trajectory_setpoint",
    "local_position": "/fmu/out/vehicle_local_position",
    "status": "/fmu/out/vehicle_status",
}
_TYPE_NAMES = {
    "offboard": "OffboardControlMode",
    "trajectory": "TrajectorySetpoint",
    "local_position": "VehicleLocalPosition",
    "status": "VehicleStatus",
}


class Px4Transport:
    """Publish validated references and retain causally qualified PX4 telemetry."""

    def __init__(self, node, message_types, *, qos_profile, clock_offset_s=None, topics=None):
        """Create the four fixed endpoints using injected node and message classes."""
        self.node = node
        self.clock_offset_s = clock_offset_s
        self.topics = dict(DEFAULT_TOPICS if topics is None else topics)
        if set(self.topics) != set(DEFAULT_TOPICS):
            raise ValueError("topics must define exactly offboard, trajectory, local_position, status")
        missing = set(_TYPE_NAMES.values()) - set(message_types)
        if missing:
            raise ValueError(f"missing message types: {sorted(missing)}")
        self.types = message_types
        self.publishers = {
            key: node.create_publisher(message_types[_TYPE_NAMES[key]], self.topics[key], qos_profile)
            for key in ("offboard", "trajectory")
        }
        self._streams = {
            "local_position": self._new_stream(),
            "status": self._new_stream(),
        }
        self.subscriptions = {
            "local_position": node.create_subscription(
                message_types["VehicleLocalPosition"], self.topics["local_position"],
                self._receive_local_position, qos_profile
            ),
            "status": node.create_subscription(
                message_types["VehicleStatus"], self.topics["status"],
                self._receive_status, qos_profile
            ),
        }

    @staticmethod
    def _new_stream():
        """Return accepted evidence, watermarks, and rejection state for one stream."""
        return {"data": None, "source_high": None, "receive_high": None, "rejection": None}

    def _receive(self, name, source_us, values):
        """Validate a packet before replacing accepted evidence or advancing watermarks."""
        received_s = self.node.get_clock().now().nanoseconds * 1e-9
        stream = self._streams[name]
        source_s = float(source_us) * 1e-6
        source_high, receive_high = stream["source_high"], stream["receive_high"]
        rejection = None
        if not math.isfinite(source_s):
            rejection = "source_nonfinite"
        elif not math.isfinite(received_s):
            rejection = "receive_nonfinite"
        elif (self.clock_offset_s is not None and math.isfinite(self.clock_offset_s)
              and source_s + self.clock_offset_s > received_s):
            rejection = "source_after_receive"
        elif source_high is not None and source_s < source_high:
            rejection = "source_regressed"
        elif receive_high is not None and received_s < receive_high:
            rejection = "receive_regressed"
        elif name == "local_position":
            if not all(values[key] for key in ("xy_valid", "z_valid", "v_xy_valid", "v_z_valid")):
                rejection = "invalid"
            elif not all(math.isfinite(values[key]) for key in ("x", "y", "z", "vx", "vy", "vz")):
                rejection = "nonfinite"
        if rejection is not None:
            stream["rejection"] = rejection
            return
        stream["source_high"] = source_s if source_high is None else max(source_high, source_s)
        stream["receive_high"] = received_s if receive_high is None else max(receive_high, received_s)
        stream["data"] = dict(values, source_s=source_s, received_s=received_s)
        stream["rejection"] = None

    def _receive_local_position(self, message):
        """Copy the PX4 local-position measurement and its validity flags."""
        fields = ("x", "y", "z", "vx", "vy", "vz", "xy_valid", "z_valid", "v_xy_valid", "v_z_valid")
        self._receive("local_position", message.timestamp_sample,
                      {field: getattr(message, field) for field in fields})

    def _receive_status(self, message):
        """Copy PX4 navigation and arming state with the status source clock."""
        self._receive("status", message.timestamp,
                      {"nav_state": message.nav_state, "arming_state": message.arming_state})

    def publish_reference(self, command, now_s):
        """Validate and publish exactly one heartbeat and trajectory message."""
        if not all(math.isfinite(value) for value in (command.time_s, command.valid_until_s, now_s)):
            raise ValueError("command and publication times must be finite")
        encoded = encode_px4_command(command, now_s)
        messages = {}
        for key in ("offboard", "trajectory"):
            message = self.types[_TYPE_NAMES[key]]()
            for field, value in encoded[key].items():
                setattr(message, field, list(value) if isinstance(value, list) else value)
            messages[key] = message
        self.publishers["offboard"].publish(messages["offboard"])
        self.publishers["trajectory"].publish(messages["trajectory"])
        return encoded

    def snapshot(self, now_s, max_age_s):
        """Return an ENU snapshot valid only when both causal streams are fresh."""
        reasons = []
        if not math.isfinite(now_s) or not math.isfinite(max_age_s) or max_age_s < 0:
            raise ValueError("now_s and nonnegative max_age_s must be finite")
        if self.clock_offset_s is None or not math.isfinite(self.clock_offset_s):
            reasons.append("clock_mapping_missing")
        for name, stream in self._streams.items():
            data = stream["data"]
            if data is None:
                reasons.append(f"{name}_missing")
                continue
            if stream["rejection"] is not None:
                reasons.append(f"{name}_{stream['rejection']}")
            mapped = data["source_s"] + self.clock_offset_s if self.clock_offset_s is not None else math.nan
            for clock, value in (("source", mapped), ("receive", data["received_s"])):
                if not math.isfinite(value):
                    reasons.append(f"{name}_{clock}_nonfinite")
                elif value > now_s:
                    reasons.append(f"{name}_{clock}_future")
                # Absorb only subtraction representation error at the inclusive boundary.
                elif now_s - value > max_age_s + 4 * max(
                        math.ulp(now_s), math.ulp(value), math.ulp(max_age_s)):
                    reasons.append(f"{name}_{clock}_stale")
        position = self._streams["local_position"]["data"]
        status = self._streams["status"]["data"]
        if position is not None:
            if not all(position[key] for key in ("xy_valid", "z_valid", "v_xy_valid", "v_z_valid")):
                reasons.append("local_position_invalid")
            if not all(math.isfinite(position[key]) for key in ("x", "y", "z", "vx", "vy", "vz")):
                reasons.append("local_position_nonfinite")
        return {
            "valid": not reasons,
            "reasons": reasons,
            "position_enu_m": None if position is None else [position["y"], position["x"], -position["z"]],
            "velocity_enu_mps": None if position is None else [position["vy"], position["vx"], -position["vz"]],
            "sample_time_s": None if position is None or self.clock_offset_s is None else position["source_s"] + self.clock_offset_s,
            "received_time_s": None if position is None else position["received_s"],
            "nav_state": None if status is None else status["nav_state"],
            "arming_state": None if status is None else status["arming_state"],
        }


def create_ros2_transport(node, **configuration):
    """Lazily bind generated PX4 messages and ROS sensor-data-compatible QoS."""
    from px4_msgs.msg import (OffboardControlMode, TrajectorySetpoint,
                              VehicleLocalPosition, VehicleStatus)
    from rclpy.qos import qos_profile_sensor_data

    message_types = {cls.__name__: cls for cls in (
        OffboardControlMode, TrajectorySetpoint, VehicleLocalPosition, VehicleStatus
    )}
    configuration.setdefault("qos_profile", qos_profile_sensor_data)
    return Px4Transport(node, message_types, **configuration)
