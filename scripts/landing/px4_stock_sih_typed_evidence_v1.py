"""Offline, fail-closed predicates for captured PX4 typed evidence."""

import copy
import math


_TOPICS = ("status", "mode", "attitude", "position")
_GRAPH_TOPICS = frozenset((*_TOPICS, "ack"))


def _positive_int(value):
    """Return whether value is a positive integer, excluding booleans."""
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _finite(value):
    """Return whether value is a finite real number, excluding booleans."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _result(reason, **values):
    """Build a result that can never grant native qualification or control admission."""
    result = {"native_qualified": False, "control_admitted": False, "reason": reason}
    result.update(values)
    return result


def _exact_graph(graph):
    """Validate the fixed five-topic graph and its nonempty endpoint identities."""
    if not isinstance(graph, dict) or set(graph) != _GRAPH_TOPICS:
        return False
    for endpoint in graph.values():
        if not isinstance(endpoint, dict) or not endpoint:
            return False
        if not isinstance(endpoint.get("gid"), list) or not endpoint["gid"]:
            return False
        if any(not isinstance(v, int) or isinstance(v, bool) for v in endpoint["gid"]):
            return False
        if any(not isinstance(endpoint.get(k), str) or not endpoint[k]
               for k in ("topic", "type", "node_name", "node_namespace")):
            return False
    return True


def _clock(timing, limits):
    """Validate independent native-clock queries bracketing the host decision."""
    if not isinstance(timing, dict) or not isinstance(limits, dict):
        return None
    before, after = timing.get("before"), timing.get("after")
    decision = timing.get("decision_ns")
    max_query = limits.get("max_query_host_ns")
    max_width = limits.get("max_clock_width_us")
    if not all(isinstance(x, dict) for x in (before, after)):
        return None
    if before.get("scope") != "PX4_NATIVE_HRT" or after.get("scope") != "PX4_NATIVE_HRT":
        return None
    keys = ("sample_us", "begin_ns", "end_ns")
    if not all(_positive_int(q.get(k)) for q in (before, after) for k in keys):
        return None
    if not all(_positive_int(v) for v in (decision, max_query, max_width)):
        return None
    if not (before["begin_ns"] <= before["end_ns"] <= decision <=
            after["begin_ns"] <= after["end_ns"]):
        return None
    if before["end_ns"] - before["begin_ns"] > max_query:
        return None
    if after["end_ns"] - after["begin_ns"] > max_query:
        return None
    if not before["sample_us"] <= after["sample_us"]:
        return None
    if after["sample_us"] - before["sample_us"] > max_width:
        return None
    return before, after, decision


def evaluate_readiness(rows, *, binding, timing, limits):
    """Evaluate captured readiness; return evidence state without admitting control.

    Args:
        rows: Mapping of the four required typed topic samples.
        binding: Expected epoch, process identity, and graph snapshots.
        timing: Native HRT queries and the host decision timestamp.
        limits: Per-topic freshness and pose-skew limits.

    Returns:
        A fail-closed result mapping. ``ready`` is only the offline predicate.
    """
    try:
        base = {"ready": False, "writer_attributed": False}
        if not isinstance(binding, dict):
            return _result("identity", **base)
        epoch = binding.get("expected_epoch")
        identity = binding.get("expected_identity")
        if not epoch or binding.get("observed_epoch") != epoch or not identity:
            return _result("identity", **base)
        if binding.get("before_identity") != identity or binding.get("after_identity") != identity:
            return _result("identity", **base)

        graph = binding.get("expected_graph")
        if not _exact_graph(graph) or binding.get("before_graph") != graph or binding.get("after_graph") != graph:
            return _result("graph", **base)
        if not isinstance(rows, dict) or set(rows) != set(_TOPICS):
            return _result("row", **base)
        writer_count = 0
        for topic in _TOPICS:
            row = rows[topic]
            if not isinstance(row, dict) or row.get("graph_observation") != graph[topic]:
                return _result("graph", **base)
            writer = row.get("writer_gid")
            if writer is not None:
                if writer != graph[topic]["gid"]:
                    return _result("graph", **base)
                writer_count += 1
        base["writer_attributed"] = writer_count == len(_TOPICS)

        bracket = _clock(timing, limits)
        if bracket is None:
            return _result("clock", **base)
        before, after, decision = bracket
        receipt_limits = limits.get("receipt_age_ns")
        native_limits = limits.get("native_age_us")
        if not isinstance(receipt_limits, dict) or set(receipt_limits) != set(_TOPICS):
            return _result("freshness", **base)
        if not isinstance(native_limits, dict) or set(native_limits) != set(_TOPICS):
            return _result("freshness", **base)

        fields = {}
        for topic in _TOPICS:
            row = rows[topic]
            value = row.get("fields")
            receipt = row.get("receipt_ns")
            if not isinstance(value, dict) or not _positive_int(value.get("timestamp")):
                return _result("row", **base)
            if not _positive_int(receipt):
                return _result("row", **base)
            if not _positive_int(receipt_limits[topic]) or not _positive_int(native_limits[topic]):
                return _result("freshness", **base)
            if receipt > decision or decision - receipt > receipt_limits[topic]:
                return _result("freshness", **base)
            native = value["timestamp"]
            if native > before["sample_us"] or after["sample_us"] - native > native_limits[topic]:
                return _result("freshness", **base)
            fields[topic] = value

        attitude, position = fields["attitude"], fields["position"]
        att_sample, pos_sample = attitude.get("timestamp_sample"), position.get("timestamp_sample")
        max_skew = limits.get("max_pose_skew_us")
        if not all(_positive_int(v) for v in (att_sample, pos_sample, max_skew)):
            return _result("pose", **base)
        if att_sample > attitude["timestamp"] or pos_sample > position["timestamp"]:
            return _result("pose", **base)
        if abs(att_sample - pos_sample) > max_skew:
            return _result("pose", **base)
        if any(position.get(k) is not True for k in ("xy_valid", "z_valid", "v_xy_valid", "v_z_valid")):
            return _result("pose", **base)
        if not all(_finite(position.get(k)) for k in ("x", "y", "z", "vx", "vy", "vz")):
            return _result("pose", **base)
        quaternion = attitude.get("q")
        if not isinstance(quaternion, (list, tuple)) or len(quaternion) != 4:
            return _result("pose", **base)
        if not all(_finite(v) for v in quaternion) or not any(v != 0 for v in quaternion):
            return _result("pose", **base)

        status, mode = fields["status"], fields["mode"]
        arming_state = status.get("arming_state")
        if (not isinstance(arming_state, int) or isinstance(arming_state, bool) or
                arming_state != 1 or status.get("pre_flight_checks_pass") is not True):
            return _result("not_ready", **base)
        if status.get("failsafe") is not False:
            return _result("not_ready", **base)
        unsafe = ("flag_armed", "flag_control_offboard_enabled", "flag_control_termination_enabled")
        if any(mode.get(k) is not False for k in unsafe):
            return _result("not_ready", **base)
        return _result("ready", ready=True, writer_attributed=base["writer_attributed"])
    except Exception:
        return _result("malformed", ready=False, writer_attributed=False)


def correlate_ack(tx_records, ack_records):
    """Find one structural ACK candidate without inferring a native response proof.

    Args:
        tx_records: Caller-provided local transmission records.
        ack_records: Captured native typed ACK records.

    Returns:
        A fail-closed candidate result preserving the matched raw ACK fields.
    """
    base = {"matched": False, "writer_attributed": False}
    try:
        if not isinstance(tx_records, list) or not tx_records:
            return _result("zero_tx", **base)
        if len(tx_records) != 1:
            return _result("ambiguous_tx", **base)
        tx = tx_records[0]
        if not isinstance(tx, dict) or not isinstance(ack_records, list):
            return _result("malformed", **base)
        request_id = tx.get("request_id")
        fields = tx.get("fields")
        numeric = (tx.get("native_lo_us"), tx.get("native_hi_us"),
                   tx.get("send_begin_ns"), tx.get("send_end_ns"))
        if not isinstance(request_id, str) or not request_id or not isinstance(fields, dict):
            return _result("malformed", **base)
        if not all(_positive_int(v) for v in numeric):
            return _result("malformed", **base)
        lo, hi, send_begin, send_end = numeric
        if lo > hi or send_begin > send_end:
            return _result("malformed", **base)
        ids = (fields.get("command"), fields.get("source_system"), fields.get("source_component"))
        if not all(_positive_int(v) for v in ids):
            return _result("malformed", **base)

        matches = []
        for record in ack_records:
            if not isinstance(record, dict) or not isinstance(record.get("fields"), dict):
                continue
            ack_fields = record["fields"]
            timestamp, receipt = ack_fields.get("timestamp"), record.get("receipt_ns")
            if not _positive_int(timestamp) or not _positive_int(receipt):
                continue
            if timestamp <= hi or receipt <= send_end:
                continue
            ack_ids = (ack_fields.get("command"), ack_fields.get("target_system"),
                       ack_fields.get("target_component"))
            if not all(_positive_int(value) for value in ack_ids) or ack_ids != ids:
                continue
            result = ack_fields.get("result")
            if not isinstance(result, int) or isinstance(result, bool) or result != 0:
                continue
            matches.append(record)
        if len(matches) != 1:
            return _result("ambiguous_ack" if len(matches) > 1 else "no_match", **base)

        matched = matches[0]
        graph = matched.get("graph_observation")
        writer = matched.get("writer_gid")
        attributed = False
        if graph is not None:
            if not isinstance(graph, dict) or not isinstance(graph.get("gid"), list) or not graph["gid"]:
                return _result("malformed", **base)
            if writer is not None:
                if writer != graph["gid"]:
                    return _result("malformed", **base)
                attributed = True
        elif writer is not None:
            return _result("malformed", **base)
        return _result("candidate_only", matched=True, writer_attributed=attributed,
                       request_id=request_id, ack=copy.deepcopy(matched))
    except Exception:
        return _result("malformed", **base)
