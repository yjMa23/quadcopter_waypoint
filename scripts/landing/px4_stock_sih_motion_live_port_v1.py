"""Direct, bounded adapter for an already isolated PX4 owner."""

import copy

from scripts.landing.px4_stock_sih_motion_observer_v1 import run_post_offboard


class LiveMotionPort:
    """Expose existing owner closures to the bounded motion observer.

    Every dependency is supplied by the owner.  This class creates no ROS node,
    executor, process, or clock substitute.
    """

    def __init__(self, *, guard, spin, collect, identity, query, refresh_graph,
                 graph_metadata, monotonic_ns, expected_epoch,
                 expected_identity, expected_graph, ack_records, publishers,
                 message_types, previous_heartbeat, initial_spent, caps, gate):
        """Bind the live owner APIs and immutable authority expectations."""
        self.guard = guard
        self.spin = spin
        self.collect = collect
        self.identity = identity
        self.query = query
        self.refresh_graph = refresh_graph
        self.graph_metadata = graph_metadata
        self.monotonic_ns = monotonic_ns
        self.expected_epoch = expected_epoch
        self.expected_identity = copy.deepcopy(expected_identity)
        self.expected_graph = copy.deepcopy(expected_graph)
        self.ack_records = ack_records
        self.publishers = publishers
        self.message_types = message_types
        self.previous_heartbeat = copy.deepcopy(previous_heartbeat)
        self.initial_spent = copy.deepcopy(initial_spent)
        self.caps = copy.deepcopy(caps)
        self.gate = copy.deepcopy(gate)
        self.attempted_sends = []
        self.sent = []

    def _budget_available(self, kind):
        """Return whether the requested effect remains inside every hard cap."""
        prior = self.initial_spent.get("heartbeats", 0) + self.initial_spent.get("mode_requests", 0)
        if prior + len(self.attempted_sends) >= self.caps.get("application_tx", 0):
            return False
        counts = {name: sum(item["kind"] == name for item in self.attempted_sends)
                  for name in ("heartbeat", "hold", "arm", "probe")}
        limits = {"heartbeat": ("heartbeat_cap", self.initial_spent.get("heartbeats", 0)),
                  "hold": ("hold_reference_cap", 0),
                  "arm": ("normal_sim_arm_request_cap", 0),
                  "probe": ("probe_reference_cap", 0)}
        cap, used = limits[kind]
        return used + counts[kind] < self.caps.get(cap, 0)

    def _authorized(self):
        """Require the owner's lease and stable process/graph authority."""
        if self.guard() is not True:
            raise RuntimeError("owner guard refused authority")
        if self.identity() != self.expected_identity:
            raise RuntimeError("process identity drift")
        if self.refresh_graph() is not True or self.graph_metadata() != self.expected_graph:
            raise RuntimeError("graph drift")

    def next_frame(self):
        """Collect one fresh typed snapshot bracketed by native HRT queries."""
        if self.guard() is not True:
            raise RuntimeError("owner guard refused authority")
        self.spin()
        self._authorized()
        before_identity = self.identity()
        data = self.collect()
        if (not isinstance(data, dict) or data.get("overflow") is not False or
                data.get("invalid") or data.get("epoch") != self.expected_epoch or
                data.get("process_identity") != self.expected_identity or
                data.get("graph") != self.expected_graph):
            raise RuntimeError("invalid incremental snapshot")
        records = data.get("records", {})
        if any(not isinstance(records.get(key), list) or not records[key]
               for key in ("status", "mode", "attitude", "position")):
            raise RuntimeError("incomplete typed snapshot")
        before = self.query()
        decision_ns = self.monotonic_ns()
        after = self.query()
        after_identity = self.identity()
        if (before_identity != self.expected_identity or
                after_identity != self.expected_identity or
                self.refresh_graph() is not True or
                self.graph_metadata() != self.expected_graph):
            raise RuntimeError("authority drift during snapshot")
        rows = {key: copy.deepcopy(records[key][-1])
                for key in ("status", "mode", "attitude", "position")}
        return {
            "binding": {"expected_epoch": self.expected_epoch,
                        "observed_epoch": data["epoch"],
                        "expected_identity": copy.deepcopy(self.expected_identity),
                        "before_identity": before_identity,
                        "after_identity": after_identity,
                        "expected_graph": copy.deepcopy(self.expected_graph),
                        "before_graph": copy.deepcopy(data["graph"]),
                        "after_graph": copy.deepcopy(self.graph_metadata())},
            "rows": rows,
            "acks": copy.deepcopy(self.ack_records),
            "subscribers": {key: self.publishers[key].get_subscription_count()
                            for key in ("heartbeat", "arm", "reference")},
            "timing": {"before": before, "after": after,
                       "decision_ns": decision_ns},
        }

    def send(self, kind, payload, frame):
        """Publish one typed owner-provided message after final live checks."""
        if kind not in ("heartbeat", "hold", "arm", "probe") or not isinstance(payload, dict):
            raise ValueError("unsupported effect")
        self._authorized()
        binding = frame.get("binding", {}) if isinstance(frame, dict) else {}
        if (binding.get("expected_epoch") != self.expected_epoch or
                binding.get("expected_identity") != self.expected_identity or
                binding.get("expected_graph") != self.expected_graph):
            raise RuntimeError("stale frame authority")
        pubkey = "heartbeat" if kind == "heartbeat" else ("arm" if kind == "arm" else "reference")
        publisher = self.publishers[pubkey]
        if publisher.get_subscription_count() != 1 or not self._budget_available(kind):
            raise RuntimeError("subscriber drift")
        after = frame.get("timing", {}).get("after", {})
        stamp = after.get("sample_us")
        begin = self.monotonic_ns()
        if (not isinstance(stamp, int) or isinstance(stamp, bool) or stamp <= 0 or
                not isinstance(after.get("end_ns"), int) or begin <= after["end_ns"]):
            raise RuntimeError("stale send clock")
        msg = self.message_types[pubkey]()
        msg.timestamp = stamp
        if kind == "heartbeat":
            msg.position = payload.get("offboard") is True
        elif kind in ("hold", "probe"):
            position = payload.get("position")
            if not isinstance(position, (list, tuple)) or len(position) != 3:
                raise ValueError("invalid reference")
            msg.x, msg.y, msg.z = position
        else:
            if (payload.get("command"), payload.get("target_system"),
                    payload.get("target_component"), payload.get("arm"),
                    payload.get("simulation_only")) != (400, 244, 191, True, True):
                raise ValueError("invalid arm request")
            msg.command = 400
            msg.param1 = 1.0
            msg.target_system = 244
            msg.target_component = 191
            msg.source_system = 244
            msg.source_component = 191
            msg.from_external = True
        # Authority and subscriber state are live inputs, so check them again
        # at the last possible point before registering and publishing an effect.
        self._authorized()
        if publisher.get_subscription_count() != 1 or not self._budget_available(kind):
            raise RuntimeError("effect admission drift")
        attempt = {"kind": kind, "payload": copy.deepcopy(payload),
                   "stamp": stamp, "send_begin_ns": begin}
        self.attempted_sends.append(attempt)
        publisher.publish(msg)
        end = self.monotonic_ns()
        native_hi = self.query()
        receipt = {"kind": kind, **copy.deepcopy(payload), "stamp": stamp,
                   "native_lo_us": stamp, "native_hi_us": native_hi["sample_us"],
                   "send_begin_ns": begin, "send_end_ns": end}
        self.sent.append(copy.deepcopy(receipt))
        return receipt


def continue_from_owner(*, journal, spent, mode_tx, previous_heartbeat,
                        freshness, caps, gate, response, simulation_only=True,
                        **port_dependencies):
    """Validate actual priming continuity, then invoke the existing observer."""
    if (not isinstance(journal, list) or not journal or
            not isinstance(spent, dict) or spent.get("heartbeats") != len(journal) or
            spent.get("mode_requests") != 1 or not isinstance(mode_tx, list) or
            len(mode_tx) != 1):
        raise ValueError("invalid owner continuation")
    floor = gate.get("heartbeat_interval_floor_ms", 0) * 1000000
    ceiling = gate.get("heartbeat_gap_max_ms", 0) * 1000000
    for left, right in zip(journal, journal[1:]):
        host_gap = right.get("begin_ns", 0) - left.get("begin_ns", 0)
        native_gap = (right.get("stamp", 0) - left.get("stamp", 0)) * 1000
        if not (floor <= host_gap <= ceiling and floor <= native_gap <= ceiling):
            raise ValueError("discontinuous owner journal")
    if previous_heartbeat != journal[-1]:
        raise ValueError("previous heartbeat is not journal tail")
    port = LiveMotionPort(previous_heartbeat=previous_heartbeat,
                          initial_spent=spent, caps=caps, gate=gate,
                          **port_dependencies)
    return run_post_offboard(port, simulation_only=simulation_only,
                             mode_tx=mode_tx, previous_heartbeat=previous_heartbeat,
                             initial_spent=spent, freshness=freshness, caps=caps,
                             gate=gate, response=response)
