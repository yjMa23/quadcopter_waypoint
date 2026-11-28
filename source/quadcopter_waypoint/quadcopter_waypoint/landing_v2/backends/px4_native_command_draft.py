"""Build offline PX4 command drafts from disarmed native-HRT evidence."""

import copy
import math

from .px4_native_hrt_gate import NativeHrtGate
from .px4_native_hrt_interval import decision_interval_us


_STREAMS = frozenset(("status", "attitude", "position"))
_UINT64_MAX = 2**64 - 1
_FLOAT32_MAX = float.fromhex("0x1.fffffep+127")


def _finite_number(value):
    """Return whether a built-in number fits the finite float32 magnitude."""
    return (
        type(value) in (int, float)
        and -_FLOAT32_MAX <= value <= _FLOAT32_MAX
        and math.isfinite(value)
    )


def _positive_int(value):
    """Return whether value is a positive built-in integer."""
    return type(value) is int and value > 0


class DisarmedNativeCommandDraft:
    """Bind archived disarmed state to a velocity-only offline command draft.

    Args:
        epoch: Nonempty token identifying the evidence epoch.
        process_identity: Nonempty external process identity token.
        screen: Exact gate freshness, skew, and clock-width limits.

    This class only prepares dictionaries for offline inspection. It provides
    no transport or control-authority interface.
    """

    def __init__(self, epoch, process_identity, screen):
        """Validate and defensively retain identity and screening limits."""
        if type(epoch) is not str or not epoch:
            raise ValueError("epoch must be a nonempty string")
        if type(process_identity) is not str or not process_identity:
            raise ValueError("process_identity must be a nonempty string")
        if not self._valid_screen(screen):
            raise ValueError("invalid native-HRT screen")
        self._epoch = epoch
        self._process_identity = process_identity
        self._screen = copy.deepcopy(screen)
        self._gate = NativeHrtGate()
        self._gate.start_epoch(epoch)
        self._payloads = {}

    @staticmethod
    def _valid_screen(screen):
        """Return whether screen exactly satisfies the frozen gate contract."""
        keys = {
            "max_native_age_us",
            "max_receipt_age_ns",
            "max_pose_skew_us",
            "max_clock_width_us",
        }
        if type(screen) is not dict or screen.keys() != keys:
            return False
        for name in ("max_native_age_us", "max_receipt_age_ns"):
            limits = screen[name]
            if (
                type(limits) is not dict
                or limits.keys() != _STREAMS
                or any(type(value) is not int or value < 0 for value in limits.values())
            ):
                return False
        return (
            type(screen["max_pose_skew_us"]) is int
            and screen["max_pose_skew_us"] >= 0
            and type(screen["max_clock_width_us"]) is int
            and screen["max_clock_width_us"] > 0
        )

    @staticmethod
    def _valid_payload(stream, row):
        """Validate disarmed status or finite pose fields from an archive row."""
        if stream == "status":
            return (
                row.get("arming_state") == 1
                and type(row.get("arming_state")) is int
                and type(row.get("nav_state")) is int
                and row["nav_state"] >= 0
                and row.get("pre_flight_checks_pass") is True
            )
        timestamp_sample = row.get("timestamp_sample")
        if not _positive_int(timestamp_sample) or timestamp_sample > row["timestamp"]:
            return False
        if stream == "attitude":
            q = row.get("q")
            return (
                type(q) is list
                and len(q) == 4
                and all(_finite_number(value) for value in q)
                and 0.9 <= sum(value * value for value in q) <= 1.1
            )
        values = ("x", "y", "z", "vx", "vy", "vz")
        flags = ("xy_valid", "z_valid", "v_xy_valid", "v_z_valid")
        return all(_finite_number(row.get(name)) for name in values) and all(
            row.get(name) is True for name in flags
        )

    def observe(self, epoch, process_identity, stream, row):
        """Validate and cache one actual archive row.

        Args:
            epoch: Exact epoch supplied at construction.
            process_identity: Exact external identity token supplied at construction.
            stream: Status, attitude, or position stream name.
            row: Archive payload containing source, receipt, and sequence metadata.

        Returns:
            True only if the gate accepts a valid, fresh row. A rejected row for
            a matching stream clears that stream's wrapper payload.
        """
        if (
            type(epoch) is not str
            or type(process_identity) is not str
            or epoch != self._epoch
            or process_identity != self._process_identity
        ):
            return False
        if type(stream) is not str or stream not in _STREAMS:
            return False
        self._payloads.pop(stream, None)
        if type(row) is not dict:
            return False
        timestamp = row.get("timestamp")
        receipt_ns = row.get("arrival_monotonic_ns")
        sequence = row.get("sequence")
        if not all(_positive_int(value) for value in (timestamp, receipt_ns, sequence)):
            return False
        valid = self._valid_payload(stream, row)
        source_us = timestamp if stream == "status" else row.get("timestamp_sample")
        if not _positive_int(source_us):
            return False
        accepted = self._gate.ingest(
            self._epoch, stream, source_us, receipt_ns, valid=valid
        )
        if accepted:
            self._payloads[stream] = copy.deepcopy(row)
        return accepted

    @staticmethod
    def _valid_witness(witness):
        """Return whether witness has exactly four positive integer timestamps."""
        keys = {"sample_us", "query_begin_ns", "query_end_ns", "decision_ns"}
        return type(witness) is dict and witness.keys() == keys and all(
            _positive_int(value) for value in witness.values()
        )

    @staticmethod
    def _valid_reference(reference):
        """Validate an exact, already-converted NED reference dictionary."""
        keys = {
            "valid_from_us",
            "valid_until_us",
            "velocity_ned",
            "acceleration_ned",
            "yaw_ned",
            "yaw_rate_ned",
        }
        if type(reference) is not dict or reference.keys() != keys:
            return False
        if not all(
            _positive_int(reference[name]) and reference[name] <= _UINT64_MAX
            for name in ("valid_from_us", "valid_until_us")
        ):
            return False
        for name in ("velocity_ned", "acceleration_ned"):
            vector = reference[name]
            if type(vector) is not list or len(vector) != 3 or not all(
                _finite_number(value) for value in vector
            ):
                return False
        return _finite_number(reference["yaw_ned"]) and _finite_number(
            reference["yaw_rate_ned"]
        )

    def prepare(self, epoch, process_identity, witness, reference):
        """Prepare a detached velocity-only draft when all evidence is ready.

        Args:
            epoch: Exact bound evidence epoch.
            process_identity: Exact bound external process identity token.
            witness: Native-HRT query and host decision timestamps.
            reference: Exact already-converted NED velocity reference.

        Returns:
            A six-key offline draft, or None when identity, timing, state, or
            reference validation fails. Inputs and cached payloads are not exposed.
        """
        if (
            type(epoch) is not str
            or type(process_identity) is not str
            or epoch != self._epoch
            or process_identity != self._process_identity
        ):
            return None
        if not self._valid_witness(witness) or not self._valid_reference(reference):
            return None
        interval = decision_interval_us(
            witness["sample_us"],
            witness["query_begin_ns"],
            witness["query_end_ns"],
            witness["decision_ns"],
            self._screen["max_clock_width_us"],
        )
        if interval is None:
            return None
        lower, upper = interval
        if (
            upper > _UINT64_MAX
            or reference["valid_from_us"] > lower
            or reference["valid_until_us"] < upper
            or self._payloads.keys() != _STREAMS
            or not self._gate.ready(
                self._epoch,
                witness["decision_ns"],
                lower,
                upper,
                self._screen["max_native_age_us"],
                self._screen["max_receipt_age_ns"],
                self._screen["max_pose_skew_us"],
                self._screen["max_clock_width_us"],
            )
        ):
            return None
        result = {
            "epoch": self._epoch,
            "process_identity": self._process_identity,
            "interval_us": interval,
            "state": copy.deepcopy(self._payloads),
            "offboard": {
                "timestamp": lower,
                "position": False,
                "velocity": True,
                "acceleration": False,
                "attitude": False,
                "body_rate": False,
                "thrust_and_torque": False,
                "direct_actuator": False,
            },
            "trajectory": {
                "timestamp": lower,
                "position": [math.nan] * 3,
                "velocity": copy.deepcopy(reference["velocity_ned"]),
                "acceleration": copy.deepcopy(reference["acceleration_ned"]),
                "jerk": [math.nan] * 3,
                "yaw": reference["yaw_ned"],
                "yawspeed": reference["yaw_rate_ned"],
            },
        }
        return copy.deepcopy(result)
