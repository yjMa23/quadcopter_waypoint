"""Bounded receive-only observation for an already isolated PX4 ROS owner.

The authorized owner supplies its post-start process identity and an initialized
node.  This component neither launches nor spins ROS and grants no launch,
flight, or native qualification.
"""

import copy
import math
import numbers
import threading
from collections.abc import Mapping


_TOPICS = {
    "status": ("VehicleStatus", "/fmu/out/vehicle_status_v1"),
    "mode": ("VehicleControlMode", "/fmu/out/vehicle_control_mode"),
    "ack": ("VehicleCommandAck", "/fmu/out/vehicle_command_ack"),
    "attitude": ("VehicleAttitude", "/fmu/out/vehicle_attitude"),
    "position": ("VehicleLocalPosition", "/fmu/out/vehicle_local_position"),
}


def _normalize_value(value):
    """Copy a ROS field into bounded plain data, mapping nonfinite reals to None."""
    if isinstance(value, bool):
        return value
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        result = float(value)
        return result if math.isfinite(result) else None
    if isinstance(value, str) or value is None:
        return value
    if isinstance(value, (bytes, bytearray, memoryview)):
        return [int(item) for item in bytes(value)]
    if isinstance(value, Mapping):
        raise TypeError("mapping is not a declared scalar or array field")
    if isinstance(value, (list, tuple)):
        return [_normalize_value(item) for item in value]
    try:
        return [_normalize_value(item) for item in value]
    except (TypeError, ValueError, OverflowError) as error:
        raise TypeError("unsupported ROS field value") from error


def _normalize_gid(value):
    """Return a nonempty endpoint GID as byte integers or reject malformed input."""
    if value is None:
        raise ValueError("publisher endpoint has no GID")
    if hasattr(value, "value"):
        value = value.value
    try:
        items = list(value)
    except TypeError as error:
        raise ValueError("publisher endpoint GID is not iterable") from error
    if not items or len(items) > 24:
        raise ValueError("publisher endpoint GID has an invalid length")
    result = []
    for item in items:
        if isinstance(item, bool) or not isinstance(item, numbers.Integral):
            raise ValueError("publisher endpoint GID contains a non-byte")
        item = int(item)
        if not 0 <= item <= 255:
            raise ValueError("publisher endpoint GID byte is out of range")
        result.append(item)
    return result


class PassiveNativeObservation:
    """Attach five typed, receive-only subscriptions to an owner-managed node.

    Args:
        node: An initialized node owned and spun by the authorized caller.
        epoch: Caller-defined clock/session epoch evidence.
        process_identity: Actual owner identity observed after process start.
        max_samples_per_topic: Strict positive record cap for every topic.
        monotonic_ns: Host monotonic nanosecond callable.
        qos: QoS passed unchanged to each subscription.

    Snapshots are passive evidence only.  Graph endpoints are observed
    separately and are never represented as callback writer attribution.
    """

    def __init__(self, node, *, epoch, process_identity, max_samples_per_topic,
                 monotonic_ns, qos):
        """Initialize bounded storage without importing or initializing ROS."""
        if (isinstance(max_samples_per_topic, bool)
                or not isinstance(max_samples_per_topic, int)
                or max_samples_per_topic <= 0):
            raise ValueError("max_samples_per_topic must be a positive integer")
        if not callable(monotonic_ns):
            raise TypeError("monotonic_ns must be callable")
        self._node = node
        self._epoch = copy.deepcopy(epoch)
        self._process_identity = copy.deepcopy(process_identity)
        self._limit = max_samples_per_topic
        self._monotonic_ns = monotonic_ns
        self._qos = qos
        self._records = {key: [] for key in _TOPICS}
        self._counts = {key: 0 for key in _TOPICS}
        self._invalid = {key: 0 for key in _TOPICS}
        self._overflow = False
        self._sequence = 0
        self._incremental_cursors = {key: 0 for key in _TOPICS}
        self._graph = {}
        self._subscriptions = []
        self._message_types = None
        self._started = False
        self._closed = False
        self._lock = threading.RLock()

    def start(self):
        """Import PX4 types and atomically acquire the five subscriptions."""
        with self._lock:
            if self._closed:
                raise RuntimeError("observation is closed")
            if self._started or self._subscriptions:
                raise RuntimeError("observation has already been started")
            from px4_msgs import msg as px4_msg

            message_types = {
                key: getattr(px4_msg, class_name)
                for key, (class_name, _topic) in _TOPICS.items()
            }
            created = []
            try:
                for key, (_class_name, topic) in _TOPICS.items():
                    callback = lambda message, topic_key=key: self._capture(
                        topic_key, message)
                    created.append(self._node.create_subscription(
                        message_types[key], topic, callback, self._qos))
            except Exception:
                for subscription in reversed(created):
                    try:
                        self._node.destroy_subscription(subscription)
                    except Exception:
                        pass
                raise
            self._message_types = message_types
            self._subscriptions = created
            self._started = True
        return self

    def refresh_graph(self):
        """Replace graph evidence only when all topics have one valid typed source."""
        with self._lock:
            if not self._started or self._closed:
                self._graph = {}
                return False
            candidate = {}
            try:
                for key, (class_name, topic) in _TOPICS.items():
                    publishers = self._node.get_publishers_info_by_topic(topic)
                    if len(publishers) != 1:
                        raise ValueError("topic does not have exactly one publisher")
                    publisher = publishers[0]
                    expected_type = "px4_msgs/msg/" + class_name
                    if publisher.topic_type != expected_type:
                        raise ValueError("publisher type does not match topic")
                    candidate[key] = {
                        "topic": topic,
                        "type": expected_type,
                        "gid": _normalize_gid(publisher.endpoint_gid),
                        "node_name": publisher.node_name,
                        "node_namespace": publisher.node_namespace,
                    }
            except Exception:
                # A failed refresh invalidates the whole current observation;
                # stale endpoints must never remain qualified evidence.
                self._graph = {}
                return False
            self._graph = candidate
            return True

    def graph_metadata(self):
        """Return only a locked copy of current graph metadata without moving cursors."""
        with self._lock:
            return copy.deepcopy(self._graph)

    def _capture(self, key, message):
        """Spend an attempt and sequence before retaining one normalized callback."""
        with self._lock:
            self._counts[key] += 1
            self._sequence += 1
            sequence = self._sequence
            try:
                receipt_ns = self._monotonic_ns()
                if (isinstance(receipt_ns, bool)
                        or not isinstance(receipt_ns, numbers.Integral)
                        or int(receipt_ns) <= 0):
                    raise ValueError("invalid monotonic receipt time")
                schema = type(message).get_fields_and_field_types()
                if not isinstance(schema, dict) or not schema:
                    raise TypeError("message schema is invalid")
                fields = {
                    field: _normalize_value(getattr(message, field))
                    for field in schema
                }
            except Exception:
                self._invalid[key] += 1
                return
            if len(self._records[key]) >= self._limit:
                self._overflow = True
                return
            graph_reference = copy.deepcopy(self._graph.get(key))
            self._records[key].append({
                "fields": fields,
                "receipt_ns": int(receipt_ns),
                "writer_gid": None,
                "sequence": sequence,
                "graph_observation": graph_reference,
            })

    def snapshot(self):
        """Return a deep copy of bounded evidence without granting qualification."""
        with self._lock:
            return copy.deepcopy({
                "epoch": self._epoch,
                "process_identity": self._process_identity,
                "records": self._records,
                "counts": self._counts,
                "sequence": self._sequence,
                "invalid": self._invalid,
                "overflow": self._overflow,
                "graph": self._graph,
                "native_qualified": False,
            })

    def incremental_snapshot(self, cursors):
        """Copy records after validated per-topic cursors and return atomic metadata.

        Args:
            cursors: Exact topic-to-index mapping. Indices must be non-boolean,
                nonnegative integers equal to the last issued cursor positions.

        Returns:
            A metadata snapshot whose records contain only rows after each cursor,
            plus the corresponding new cursor positions.
        """
        with self._lock:
            if not isinstance(cursors, Mapping) or set(cursors) != set(_TOPICS):
                raise ValueError("incremental cursors must name every topic exactly once")
            normalized = {}
            for key in _TOPICS:
                cursor = cursors[key]
                if (isinstance(cursor, bool) or not isinstance(cursor, numbers.Integral)
                        or int(cursor) != self._incremental_cursors[key]):
                    raise ValueError("incremental cursor is invalid")
                normalized[key] = int(cursor)
            ends = {key: len(self._records[key]) for key in _TOPICS}
            self._incremental_cursors = ends.copy()
            return copy.deepcopy({
                "epoch": self._epoch,
                "process_identity": self._process_identity,
                "records": {
                    key: self._records[key][normalized[key]:ends[key]]
                    for key in _TOPICS
                },
                "cursors": ends,
                "counts": self._counts,
                "sequence": self._sequence,
                "invalid": self._invalid,
                "overflow": self._overflow,
                "graph": self._graph,
                "native_qualified": False,
            })

    def close(self):
        """Destroy each owned subscription once without shutting down its node."""
        with self._lock:
            if self._closed:
                return
            subscriptions = self._subscriptions
            self._subscriptions = []
            self._started = False
            self._closed = True
            self._graph = {}
            for subscription in subscriptions:
                try:
                    self._node.destroy_subscription(subscription)
                except Exception:
                    pass
