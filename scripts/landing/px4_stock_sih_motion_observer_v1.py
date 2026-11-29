"""Bounded, software-only continuation after accepted disarmed Offboard evidence."""

import copy
import math


_TOPICS = ("status", "mode", "attitude", "position")


def _positive_int(value):
    """Return true for positive integer protocol values, excluding booleans."""
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _finite(value):
    """Return true for finite numeric evidence values, excluding booleans."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _frame(frame, freshness, expected_binding):
    """Validate one typed frame without changing its actual armed state.

    Args:
        frame: Injected four-topic observation and its clock bracket.
        freshness: Original typed-evidence freshness limits.
        expected_binding: Stable epoch, identity, and graph from the first frame.

    Returns:
        The validated fields mapping, or ``None`` on any boundary failure.
    """
    if not isinstance(frame, dict) or not isinstance(freshness, dict):
        return None
    binding, rows, timing = frame.get("binding"), frame.get("rows"), frame.get("timing")
    if not isinstance(binding, dict) or not isinstance(rows, dict) or set(rows) != set(_TOPICS):
        return None
    identity, graph, epoch = (binding.get("expected_identity"), binding.get("expected_graph"),
                              binding.get("expected_epoch"))
    stable = (epoch and identity and isinstance(graph, dict) and
              binding.get("observed_epoch") == epoch and
              binding.get("before_identity") == identity == binding.get("after_identity") and
              binding.get("before_graph") == graph == binding.get("after_graph"))
    if not stable or set(graph) != {"status", "mode", "attitude", "position", "ack"}:
        return None
    current = (epoch, identity, graph)
    if expected_binding is not None and current != expected_binding:
        return None

    if not isinstance(timing, dict):
        return None
    before, after, decision = timing.get("before"), timing.get("after"), timing.get("decision_ns")
    if not isinstance(before, dict) or not isinstance(after, dict):
        return None
    keys = ("sample_us", "begin_ns", "end_ns")
    if not all(_positive_int(q.get(k)) for q in (before, after) for k in keys):
        return None
    if before.get("scope") != "PX4_NATIVE_HRT" or after.get("scope") != "PX4_NATIVE_HRT":
        return None
    if not _positive_int(decision) or not (before["begin_ns"] <= before["end_ns"] <= decision <=
                                           after["begin_ns"] <= after["end_ns"]):
        return None
    if (before["end_ns"] - before["begin_ns"] > freshness.get("max_query_host_ns", 0) or
            after["end_ns"] - after["begin_ns"] > freshness.get("max_query_host_ns", 0) or
            before["sample_us"] > after["sample_us"] or
            after["sample_us"] - before["sample_us"] > freshness.get("max_clock_width_us", 0)):
        return None

    fields = {}
    for topic in _TOPICS:
        row = rows[topic]
        if not isinstance(row, dict) or row.get("graph_observation") != graph[topic]:
            return None
        writer = row.get("writer_gid")
        if writer is not None and writer != graph[topic].get("gid"):
            return None
        values, receipt = row.get("fields"), row.get("receipt_ns")
        if not isinstance(values, dict) or not _positive_int(values.get("timestamp")) or not _positive_int(receipt):
            return None
        if (receipt > decision or decision - receipt > freshness["receipt_age_ns"][topic] or
                values["timestamp"] > before["sample_us"] or
                after["sample_us"] - values["timestamp"] > freshness["native_age_us"][topic]):
            return None
        fields[topic] = values

    attitude, position = fields["attitude"], fields["position"]
    samples = (attitude.get("timestamp_sample"), position.get("timestamp_sample"))
    if (not all(_positive_int(v) for v in samples) or
            samples[0] > attitude["timestamp"] or samples[1] > position["timestamp"] or
            abs(samples[0] - samples[1]) > freshness.get("max_pose_skew_us", 0)):
        return None
    if any(position.get(k) is not True for k in ("xy_valid", "z_valid", "v_xy_valid", "v_z_valid")):
        return None
    if not all(_finite(position.get(k)) for k in ("x", "y", "z", "vx", "vy", "vz")):
        return None
    quaternion = attitude.get("q")
    if not isinstance(quaternion, (list, tuple)) or len(quaternion) != 4 or not all(_finite(v) for v in quaternion) or not any(quaternion):
        return None
    return fields, current


def _safe_state(fields, armed):
    """Require exact healthy Offboard enums and booleans for the current phase."""
    status, mode = fields["status"], fields["mode"]
    return (status.get("arming_state") == (2 if armed else 1) and
            status.get("nav_state") == 14 and status.get("pre_flight_checks_pass") is True and
            status.get("failsafe") is False and mode.get("flag_armed") is armed and
            mode.get("flag_control_offboard_enabled") is True and
            mode.get("flag_control_termination_enabled") is False)


def _valid_receipt(receipt, kind, payload, frame):
    """Validate an injected send receipt and preservation of its exact payload."""
    if not isinstance(receipt, dict) or receipt.get("kind") != kind:
        return False
    if any(receipt.get(k) != v for k, v in payload.items()):
        return False
    numeric = tuple(receipt.get(k) for k in ("stamp", "native_lo_us", "native_hi_us",
                                              "send_begin_ns", "send_end_ns"))
    if not all(_positive_int(v) for v in numeric):
        return False
    stamp, lo, hi, begin, end = numeric
    after = frame["timing"]["after"]
    return (stamp == lo == after["sample_us"] and lo <= hi and
            begin > after["end_ns"] and begin <= end)


def run_post_offboard(port, *, simulation_only, mode_tx, previous_heartbeat,
                      initial_spent, freshness, caps, gate, response):
    """Run one bounded injected continuation and return software capture state.

    Args:
        port: Inert test port exposing ``next_frame`` and ``send``.
        simulation_only: Must be exactly ``True``.
        mode_tx: The single already accepted actual mode transmission.
        previous_heartbeat: Last actual heartbeat receipt used for continuity.
        initial_spent: Prior heartbeat and mode-request counts.
        freshness: Original typed-evidence clock and freshness limits.
        caps: Per-effect and total application limits.
        gate: Heartbeat and ACK timing protocol.
        response: Probe magnitude and observation window.

    Returns:
        A fail-closed software-only result; it never grants native qualification.
    """
    spent = copy.deepcopy(initial_spent) if isinstance(initial_spent, dict) else {}
    spent.update({"hold_references": 0, "arm_requests": 0, "probe_references": 0})
    result = {"native_qualified": False, "capture_complete": False, "receipts": [],
              "spent": spent, "first_failure": None, "state": "initial"}

    def fail(reason):
        """Record only the first fail-closed boundary and return the result."""
        if result["first_failure"] is None:
            result["first_failure"] = reason
        result["state"] = "failed"
        return result

    try:
        static_ok = (simulation_only is True and isinstance(mode_tx, list) and len(mode_tx) == 1 and
                     initial_spent == {"heartbeats": 20, "mode_requests": 1} and
                     isinstance(caps, dict) and caps.get("mode_request_cap") == 1 and
                     caps.get("normal_sim_arm_request_cap", 0) >= 1 and
                     caps.get("hold_reference_cap", 0) >= 1 and caps.get("probe_reference_cap", 0) >= 1 and
                     caps.get("heartbeat_cap", 0) > 20 and _positive_int(caps.get("application_tx")) and
                     caps.get("policy") == caps.get("training") == caps.get("hardware") == 0 and
                     isinstance(previous_heartbeat, dict) and _positive_int(previous_heartbeat.get("stamp")) and
                     _positive_int(previous_heartbeat.get("end_ns")) and
                     response.get("reference_up_m") == 0.6 and response.get("window_us") == 5000000)
        tx = mode_tx[0] if static_ok else {}
        fields = tx.get("fields") if isinstance(tx, dict) else None
        if (not static_ok or not isinstance(fields, dict) or fields.get("command") != 176 or
                not all(_positive_int(tx.get(k)) for k in ("native_lo_us", "native_hi_us", "send_begin_ns", "send_end_ns")) or
                tx["native_lo_us"] > tx["native_hi_us"] or tx["send_begin_ns"] > tx["send_end_ns"]):
            return fail("initial_gate")

        frame = port.next_frame()
        checked = _frame(frame, freshness, None)
        if checked is None:
            return fail("first_frame")
        observed, binding = checked
        if not _safe_state(observed, False):
            return fail("initial_state")
        subscribers = frame.get("subscribers")
        if not isinstance(subscribers, dict) or subscribers != {"heartbeat": 1, "arm": 1, "reference": 1}:
            return fail("subscribers")

        last_stamp = previous_heartbeat["stamp"]
        arm_receipt = probe_receipt = None
        armed_seen = False
        for iteration in range(48):
            if iteration:
                frame = port.next_frame()
                if frame is None:
                    return fail("port_exhausted")
                checked = _frame(frame, freshness, binding)
                if checked is None:
                    return fail("frame")
                observed, _ = checked
                if frame.get("subscribers") != subscribers:
                    return fail("subscribers")

            stamp = frame["timing"]["after"]["sample_us"]
            delta = stamp - last_stamp
            if delta < gate.get("heartbeat_interval_floor_ms", 0) * 1000 or delta > gate.get("heartbeat_gap_max_ms", 0) * 1000:
                return fail("heartbeat_gap")
            # Reserve the complete effect sequence that this frame can produce so
            # a heartbeat cannot consume the capacity needed for hold/arm/probe.
            pending_effects = 3 if arm_receipt is None else (2 if probe_receipt is None else 1)
            application_spent = initial_spent["heartbeats"] + initial_spent["mode_requests"] + len(result["receipts"])
            effect_budget_ok = (spent["heartbeats"] < caps["heartbeat_cap"] and
                                application_spent + pending_effects <= caps["application_tx"])
            if arm_receipt is None:
                effect_budget_ok = (effect_budget_ok and
                                    spent["hold_references"] < caps["hold_reference_cap"] and
                                    spent["arm_requests"] < caps["normal_sim_arm_request_cap"])
            elif probe_receipt is None:
                effect_budget_ok = (effect_budget_ok and
                                    spent["probe_references"] < caps["probe_reference_cap"])
            if not effect_budget_ok:
                return fail("budget")
            heartbeat = {"offboard": True}
            receipt = port.send("heartbeat", heartbeat, frame)
            result["receipts"].append(receipt)
            spent["heartbeats"] += 1
            if not _valid_receipt(receipt, "heartbeat", heartbeat, frame):
                return fail("heartbeat_receipt")
            last_stamp = stamp

            if arm_receipt is None:
                if not _safe_state(observed, False):
                    return fail("pre_arm_state")
                position = observed["position"]
                hold = {"position": [position["x"], position["y"], position["z"]]}
                hold_receipt = port.send("hold", hold, frame)
                result["receipts"].append(hold_receipt)
                spent["hold_references"] += 1
                if not _valid_receipt(hold_receipt, "hold", hold, frame):
                    return fail("hold_receipt")
                arm = {"command": 400, "target_system": 244, "target_component": 191,
                       "arm": True, "simulation_only": True}
                arm_receipt = port.send("arm", arm, frame)
                result["receipts"].append(arm_receipt)
                spent["arm_requests"] += 1
                if not _valid_receipt(arm_receipt, "arm", arm, frame):
                    return fail("arm_receipt")
                result["state"] = "awaiting_arm"
                continue

            matches = []
            for ack in frame.get("acks", []):
                af = ack.get("fields", {}) if isinstance(ack, dict) else {}
                if (af.get("command"), af.get("target_system"), af.get("target_component")) == (400, 244, 191):
                    if (af.get("result") == 0 and _positive_int(af.get("timestamp")) and
                            _positive_int(ack.get("receipt_ns")) and
                            af["timestamp"] > arm_receipt["native_hi_us"] and
                            ack["receipt_ns"] > arm_receipt["send_end_ns"]):
                        matches.append(ack)
                    else:
                        return fail("arm_ack")
            if len(matches) > 1:
                return fail("ambiguous_arm_ack")
            if matches and _safe_state(observed, True):
                # Both actual feedback records must independently postdate the
                # complete native and host arm-send brackets.
                feedback_after_arm = all(
                    observed[topic]["timestamp"] > arm_receipt["native_hi_us"] and
                    frame["rows"][topic]["receipt_ns"] > arm_receipt["send_end_ns"]
                    for topic in ("status", "mode")
                )
                if not feedback_after_arm:
                    return fail("arm_feedback_order")
                armed_seen = True
            elif armed_seen or not _safe_state(observed, False):
                return fail("arm_feedback")

            if armed_seen and probe_receipt is None:
                position = observed["position"]
                baseline = [position["x"], position["y"], position["z"]]
                probe = {"baseline_position": baseline,
                         "position": [baseline[0], baseline[1], baseline[2] - response["reference_up_m"]]}
                probe_receipt = port.send("probe", probe, frame)
                result["receipts"].append(probe_receipt)
                spent["probe_references"] += 1
                if (not _valid_receipt(probe_receipt, "probe", probe, frame) or
                        probe_receipt["native_lo_us"] <= arm_receipt["native_hi_us"]):
                    return fail("probe_receipt")
                result["state"] = "observing"

            if probe_receipt is not None:
                if not _safe_state(observed, True):
                    return fail("post_probe_state")
                if stamp >= probe_receipt["native_hi_us"] + response["window_us"]:
                    result["capture_complete"] = True
                    result["state"] = "software_capture_complete"
                    return result
        return fail("loop_limit")
    except Exception:
        return fail("malformed")
