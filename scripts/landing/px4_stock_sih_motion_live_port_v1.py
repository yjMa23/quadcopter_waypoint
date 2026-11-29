"""Direct, bounded adapter for an already isolated PX4 owner."""

import copy

from scripts.landing.px4_stock_sih_motion_observer_v1 import (
    _valid_query_record,
    run_post_offboard,
)


class LiveMotionPort:
    """Expose existing owner closures to the bounded motion observer.

    Every dependency is supplied by the owner.  This class creates no ROS node,
    executor, process, or clock substitute.
    """

    def __init__(self, *, guard, spin, collect, identity, query, refresh_graph,
                 graph_metadata, monotonic_ns, expected_epoch,
                 expected_identity, expected_graph, ack_records, publishers,
                 message_types, previous_heartbeat, initial_spent, caps, gate,
                 freshness):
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
        self.freshness = copy.deepcopy(freshness)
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
        """Pace and collect one fresh snapshot bracketed by native HRT queries."""
        target_ns = self.previous_heartbeat.get("begin_ns", 0) + 150000000
        for _ in range(128):
            if self.guard() is not True:
                raise RuntimeError("owner guard refused authority")
            self.spin()
            if self.monotonic_ns() >= target_ns:
                break
        else:
            raise RuntimeError("heartbeat pacing timeout")
        self._authorized()
        before_identity = self.identity()
        before = self.query()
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
        decision_ns = self.monotonic_ns()
        after = self.query()
        after_identity = self.identity()
        floor_ns = self.gate.get("heartbeat_interval_floor_ms", 0) * 1000000
        ceiling_ns = self.gate.get("heartbeat_gap_max_ms", 0) * 1000000
        host_gap = decision_ns - self.previous_heartbeat.get("begin_ns", 0)
        native_gap_ns = (after.get("sample_us", 0) -
                         self.previous_heartbeat.get("stamp", 0)) * 1000
        if (before_identity != self.expected_identity or
                after_identity != self.expected_identity or
                self.refresh_graph() is not True or
                self.graph_metadata() != self.expected_graph or
                not (floor_ns <= host_gap <= ceiling_ns) or
                not (floor_ns <= native_gap_ns <= ceiling_ns)):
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
        """Publish one typed owner message at a freshly validated final boundary."""
        if kind not in ("heartbeat", "hold", "arm", "probe") or not isinstance(payload, dict):
            raise ValueError("unsupported effect")
        self._authorized()
        binding = frame.get("binding", {}) if isinstance(frame, dict) else {}
        if (binding.get("expected_epoch") != self.expected_epoch or
                binding.get("observed_epoch") != self.expected_epoch or
                binding.get("expected_identity") != self.expected_identity or
                binding.get("before_identity") != self.expected_identity or
                binding.get("after_identity") != self.expected_identity or
                binding.get("expected_graph") != self.expected_graph or
                binding.get("before_graph") != self.expected_graph or
                binding.get("after_graph") != self.expected_graph):
            raise RuntimeError("stale frame authority")
        pubkey = "heartbeat" if kind == "heartbeat" else ("arm" if kind == "arm" else "reference")
        publisher = self.publishers[pubkey]
        if publisher.get_subscription_count() != 1 or not self._budget_available(kind):
            raise RuntimeError("subscriber drift")
        after = frame.get("timing", {}).get("after", {})
        pre_send = self.query()
        positive = lambda value: isinstance(value, int) and not isinstance(value, bool) and value > 0
        if (not _valid_query_record(pre_send, self.freshness) or
                not positive(after.get("sample_us")) or not positive(after.get("end_ns")) or
                after["sample_us"] > pre_send["sample_us"] or
                pre_send["sample_us"] - after["sample_us"] > self.freshness.get("max_clock_width_us", 0) or
                after["end_ns"] > pre_send["begin_ns"]):
            raise RuntimeError("stale send clock")
        rows = frame.get("rows")
        if not isinstance(rows, dict) or set(rows) != {"status", "mode", "attitude", "position"}:
            raise RuntimeError("stale frame rows")

        def validate_freshness(boundary_ns):
            """Recheck original row and heartbeat ages at a host clock boundary."""
            if (not positive(boundary_ns) or pre_send["end_ns"] > boundary_ns or
                    boundary_ns - pre_send["end_ns"] > self.freshness.get("max_query_host_ns", 0)):
                raise RuntimeError("stale send clock")
            for topic, row in rows.items():
                values = row.get("fields") if isinstance(row, dict) else None
                receipt_ns = row.get("receipt_ns") if isinstance(row, dict) else None
                timestamp = values.get("timestamp") if isinstance(values, dict) else None
                if (not positive(receipt_ns) or not positive(timestamp) or receipt_ns > pre_send["begin_ns"] or
                        boundary_ns - receipt_ns > self.freshness["receipt_age_ns"][topic] or
                        timestamp > pre_send["sample_us"] or
                        pre_send["sample_us"] - timestamp > self.freshness["native_age_us"][topic]):
                    raise RuntimeError("stale frame rows")
            if kind == "heartbeat":
                floor_ns = self.gate.get("heartbeat_interval_floor_ms", 0) * 1000000
                ceiling_ns = self.gate.get("heartbeat_gap_max_ms", 0) * 1000000
                host_gap = boundary_ns - self.previous_heartbeat.get("begin_ns", 0)
                native_gap = (pre_send["sample_us"] - self.previous_heartbeat.get("stamp", 0)) * 1000
                if not (floor_ns <= host_gap <= ceiling_ns and floor_ns <= native_gap <= ceiling_ns):
                    raise RuntimeError("heartbeat gap")

        validate_freshness(pre_send["end_ns"])
        stamp = pre_send["sample_us"]
        msg = self.message_types[pubkey]()
        msg.timestamp = stamp
        if kind == "heartbeat":
            msg.position = payload.get("offboard") is True
        elif kind in ("hold", "probe"):
            position = payload.get("position")
            if not isinstance(position, (list, tuple)) or len(position) != 3:
                raise ValueError("invalid reference")
            inactive = float("nan")
            msg.position = list(position)
            msg.velocity = [inactive] * 3
            msg.acceleration = [inactive] * 3
            msg.jerk = [inactive] * 3
            msg.yaw = inactive
            msg.yawspeed = inactive
        else:
            if (payload.get("command"), payload.get("target_system"),
                    payload.get("target_component"), payload.get("arm"),
                    payload.get("simulation_only")) != (400, 244, 191, True, True):
                raise ValueError("invalid arm request")
            msg.command = 400
            msg.param1 = 1.0
            # PX4 is the command destination.  The 244/191 payload identity is
            # retained below as the external source used for ACK attribution.
            msg.target_system = 1
            msg.target_component = 1
            msg.source_system = 244
            msg.source_component = 191
            msg.from_external = True
        # Authority and subscriber state are live inputs, so check them again
        # at the last possible point before registering and publishing an effect.
        self._authorized()
        if publisher.get_subscription_count() != 1 or not self._budget_available(kind):
            raise RuntimeError("effect admission drift")
        # Authorization can consume most of the freshness window.  This clock
        # is therefore the actual publication boundary, not the earlier query.
        begin = self.monotonic_ns()
        validate_freshness(begin)
        attempt = {"kind": kind, "payload": copy.deepcopy(payload),
                   "stamp": stamp, "send_begin_ns": begin,
                   "pre_send": copy.deepcopy(pre_send)}
        self.attempted_sends.append(attempt)
        publisher.publish(msg)
        end = self.monotonic_ns()
        attempt["send_end_ns"] = end
        post_send = self.query()
        attempt["post_send"] = copy.deepcopy(post_send)
        if (not _valid_query_record(post_send, self.freshness, pre_send["alias"]) or
                pre_send["sample_us"] > post_send["sample_us"] or
                post_send["sample_us"] - pre_send["sample_us"] > self.freshness.get("max_clock_width_us", 0) or
                not (begin <= end <= post_send["begin_ns"] <= post_send["end_ns"])):
            raise RuntimeError("invalid post-send clock")
        receipt = {"kind": kind, **copy.deepcopy(payload), "stamp": stamp,
                   "native_lo_us": stamp, "native_hi_us": post_send["sample_us"],
                   "send_begin_ns": begin, "send_end_ns": end,
                   "pre_send": copy.deepcopy(pre_send),
                   "post_send": copy.deepcopy(post_send)}
        self.sent.append(copy.deepcopy(receipt))
        if kind == "heartbeat":
            self.previous_heartbeat = {"stamp": stamp, "begin_ns": begin,
                                       "end_ns": end}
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
    priming = gate.get("priming_both_clocks_ms", 0) * 1000000
    if (not all(isinstance(row, dict) and
                all(isinstance(row.get(key), int) and not isinstance(row.get(key), bool)
                    and row[key] > 0 for key in ("stamp", "begin_ns", "end_ns")) and
                row["begin_ns"] <= row["end_ns"] for row in journal) or
            journal[-1]["begin_ns"] - journal[0]["begin_ns"] < priming or
            (journal[-1]["stamp"] - journal[0]["stamp"]) * 1000 < priming or
            spent.get("heartbeats", 0) + spent.get("mode_requests", 0) !=
            len(journal) + len(mode_tx)):
        raise ValueError("owner journal is outside the registered window")
    for left, right in zip(journal, journal[1:]):
        host_gap = right.get("begin_ns", 0) - left.get("begin_ns", 0)
        native_gap = (right.get("stamp", 0) - left.get("stamp", 0)) * 1000
        if not (floor <= host_gap <= ceiling and floor <= native_gap <= ceiling):
            raise ValueError("discontinuous owner journal")
    if previous_heartbeat != journal[-1]:
        raise ValueError("previous heartbeat is not journal tail")
    tx = mode_tx[0]
    fields = tx.get("fields") if isinstance(tx, dict) else None
    if (not isinstance(fields, dict) or
            tuple(fields.get(key) for key in
                  ("command", "source_system", "source_component")) != (176, 244, 191) or
            not all(isinstance(tx.get(key), int) and not isinstance(tx.get(key), bool)
                    and tx[key] > 0 for key in
                    ("msg_stamp", "native_lo_us", "native_hi_us",
                     "send_begin_ns", "send_end_ns")) or
            tx["msg_stamp"] != journal[-1]["stamp"] or
            tx["native_lo_us"] != tx["msg_stamp"] or
            tx["native_lo_us"] > tx["native_hi_us"] or
            not (journal[-1]["end_ns"] <= tx["send_begin_ns"] <=
                 tx["send_end_ns"])):
        raise ValueError("mode request is not continuous with priming")
    # The owner guard is the single live authority for its foreground lease,
    # registered deadline, process identity, and remaining hard budgets.
    guard = port_dependencies.get("guard")
    if not callable(guard) or guard() is not True:
        raise RuntimeError("owner guard refused continuation")
    port = LiveMotionPort(previous_heartbeat=previous_heartbeat,
                          initial_spent=spent, caps=caps, gate=gate,
                          freshness=freshness,
                          **port_dependencies)
    result = run_post_offboard(port, simulation_only=simulation_only,
                               mode_tx=mode_tx, previous_heartbeat=previous_heartbeat,
                               initial_spent=spent, freshness=freshness, caps=caps,
                               gate=gate, response=response)
    result["attempted_sends"] = copy.deepcopy(port.attempted_sends)
    result["successful_sends"] = copy.deepcopy(port.sent)
    result["application_tx"] = (spent["heartbeats"] + spent["mode_requests"] +
                                len(port.attempted_sends))
    if result.get("first_failure") is not None:
        result["native_qualified"] = False
    return result
