"""Execute a registered, injected software-only authority observation trace."""

import math


_TOPICS = ("status", "mode", "attitude", "position", "ack", "response")
_BASE_TOPICS = ("status", "mode", "attitude", "position")


class _TraceFailure(Exception):
    """Represent a fail-closed trace outcome with a stable retained reason."""


def _number(value):
    """Return whether value is a finite real number, excluding booleans."""
    return type(value) in (int, float) and math.isfinite(value)


def _positive_number(value):
    """Return whether value is a finite number strictly greater than zero."""
    return _number(value) and value > 0


def _validate_registration(reg, spent):
    """Validate injected configuration and the caller-owned effect ledger."""
    required = {
        "research", "candidate", "tree", "owner", "epoch", "identity", "graph",
        "deadline", "scope", "limits", "receipt_age", "native_age",
        "max_pose_skew", "max_clock_width", "priming_ticks", "heartbeat_gap",
        "response_ticks", "response_min", "request_ids", "reference_id",
        "heartbeat_id", "stop_id",
    }
    if type(reg) is not dict or not required.issubset(reg):
        raise _TraceFailure("invalid registration")
    identities = ("research", "candidate", "tree", "owner", "epoch", "identity", "graph", "scope")
    if any(type(reg[key]) is not str or not reg[key] for key in identities):
        raise _TraceFailure("invalid registration identity")
    if type(reg["limits"]) is not dict or set(reg["limits"]) != {"start", "sample", "emit", "cleanup"}:
        raise _TraceFailure("invalid effect limits")
    if type(spent) is not dict or set(spent) != set(reg["limits"]):
        raise _TraceFailure("invalid spent ledger")
    if any(type(reg["limits"][key]) is not int or reg["limits"][key] < 0
           or type(spent[key]) is not int or spent[key] < 0
           or spent[key] > reg["limits"][key] for key in reg["limits"]):
        raise _TraceFailure("invalid effect budget")
    if (type(reg["receipt_age"]) is not dict or type(reg["native_age"]) is not dict
            or set(reg["receipt_age"]) != set(_TOPICS)
            or set(reg["native_age"]) != set(_TOPICS)
            or any(not _positive_number(reg[table][topic])
                   for table in ("receipt_age", "native_age") for topic in _TOPICS)):
        raise _TraceFailure("invalid topic age limits")
    numeric = ("deadline", "max_pose_skew", "max_clock_width", "priming_ticks",
               "heartbeat_gap", "response_ticks", "response_min")
    if any(not _positive_number(reg[key]) for key in numeric):
        raise _TraceFailure("invalid trace limits")
    if (type(reg["request_ids"]) not in (list, tuple) or not reg["request_ids"]
            or any(type(token) is not str or not token for token in reg["request_ids"])):
        raise _TraceFailure("invalid request sequence")
    tokens = [*reg["request_ids"], reg["reference_id"], reg["heartbeat_id"], reg["stop_id"]]
    if any(type(token) is not str or not token for token in tokens) or len(set(tokens)) != len(tokens):
        raise _TraceFailure("invalid effect tokens")


def _validate_guard(reg, authority):
    """Verify the independently supplied authority record before side effects."""
    if type(authority) is not dict:
        raise _TraceFailure("invalid guard record")
    for key in ("research", "candidate", "tree", "owner", "epoch", "identity", "graph", "scope"):
        if authority.get(key) != reg[key]:
            raise _TraceFailure("guard identity mismatch")
    if (authority.get("active") is not True or authority.get("registered") is not True
            or authority.get("active_job") is not False or authority.get("active_phase") is not False):
        raise _TraceFailure("observer is not exclusively registered")
    now, lease = authority.get("now"), authority.get("lease_until")
    if (not _number(now) or not _number(lease) or lease < reg["deadline"]
            or reg["deadline"] <= now):
        raise _TraceFailure("registration lease expired")


def _charge(reg, spent, kind, now):
    """Charge one attempted effect before invoking its injected I/O method."""
    # Teardown remains permitted after a deadline so an owned startup is never
    # abandoned; its separately registered cleanup cap still applies.
    if kind != "cleanup" and _number(now) and now >= reg["deadline"]:
        raise _TraceFailure("trace deadline reached")
    if spent[kind] >= reg["limits"][kind]:
        raise _TraceFailure("effect budget exhausted")
    spent[kind] += 1


def _validate_frame(reg, frame, previous_now, sequences):
    """Validate identity, conservative freshness, clocks, and pose coherence."""
    if type(frame) is not dict or set(frame) != {"now", "lo", "hi", "epoch", "identity", "graph", "events"}:
        raise _TraceFailure("malformed observation frame")
    now, lo, hi = frame["now"], frame["lo"], frame["hi"]
    if (not all(_number(value) for value in (now, lo, hi)) or hi < lo
            or hi - lo > reg["max_clock_width"] or now <= previous_now):
        raise _TraceFailure("invalid observation clock")
    if previous_now >= 0 and now - previous_now > reg["heartbeat_gap"]:
        raise _TraceFailure("heartbeat continuity lost")
    if (frame["epoch"] != reg["epoch"] or frame["identity"] != reg["identity"]
            or frame["graph"] != reg["graph"] or type(frame["events"]) is not dict):
        raise _TraceFailure("observation identity changed")
    for topic in _BASE_TOPICS:
        if topic not in frame["events"]:
            raise _TraceFailure("required observation missing")
    for topic, event in frame["events"].items():
        if topic not in _TOPICS or type(event) is not dict:
            raise _TraceFailure("malformed topic observation")
        needed = {"kind", "epoch", "source", "seq", "native", "received", "payload"}
        if not needed.issubset(event) or event["kind"] != topic or event["epoch"] != reg["epoch"] \
                or event["source"] != reg["graph"] or type(event["payload"]) is not dict:
            raise _TraceFailure("topic provenance mismatch")
        seq, native, received = event["seq"], event["native"], event["received"]
        if (type(seq) is not int or seq <= 0 or not _number(native) or not _number(received)
                or received > now or native > hi
                or (topic in _BASE_TOPICS
                    and (now - received > reg["receipt_age"][topic]
                         or hi - native > reg["native_age"][topic]))
                or seq < sequences.get(topic, 0)):
            raise _TraceFailure("stale or unordered topic observation")
        sequences[topic] = seq
        if topic in _BASE_TOPICS and event["payload"].get("valid") is not True:
            raise _TraceFailure("invalid state observation")
    pose = frame["events"]
    if abs(pose["attitude"]["native"] - pose["position"]["native"]) > reg["max_pose_skew"]:
        raise _TraceFailure("pose clock skew exceeded")
    return now


def run_registered_observer(reg, io, spent):
    """Run the complete injected observer path and retain its software result.

    Args:
        reg: Frozen registration, opaque tokens, identities, and safety limits.
        io: Independent guard and side-effect boundary supplied by the adapter.
        spent: Caller-owned counters, charged before every attempted side effect.

    Returns:
        The retained result dictionary passed to ``io.finish``. This software-only
        path never grants native qualification.

    Opaque phases are admitted before every emission. A pending transition may
    expose either its prior confirmed phase or its requested phase independently
    in status and mode, but no other phase is safe to observe.
    """
    result = {"status": "TRACE_FAILED", "reason": "trace did not complete",
              "cleanup_ok": False, "spent": spent, "native_qualified": False}
    started = False
    now = -1
    try:
        _validate_registration(reg, spent)
        _validate_guard(reg, io.guard())
        _charge(reg, spent, "start", now)
        started = True
        io.start()

        sequences = {}
        first_now = None
        request_index = 0
        confirmed_phase = 0
        pending = None
        diagnostic_now = None
        diagnostic_hi = None
        response_events = set()
        complete = False
        while not complete:
            _charge(reg, spent, "sample", now)
            frame = io.sample()
            previous_now = now
            now = _validate_frame(reg, frame, previous_now, sequences)
            if first_now is None:
                first_now = now

            events = frame["events"]
            status_phase = events["status"]["payload"].get("phase")
            mode_phase = events["mode"]["payload"].get("phase")
            admitted_phases = ({confirmed_phase, request_index} if pending is not None
                               else {confirmed_phase})
            if status_phase not in admitted_phases or mode_phase not in admitted_phases:
                raise _TraceFailure("invalid authority phase")

            # Heartbeats are emitted from every valid snapshot, including all
            # acknowledgement and response waits.
            _charge(reg, spent, "emit", now)
            io.emit(reg["heartbeat_id"])

            if pending is not None:
                ack = events.get("ack")
                status, mode = events["status"], events["mode"]
                ack_ok = (ack is not None and ack["payload"].get("request") == pending["token"]
                          and ack["payload"].get("accepted") is True
                          and ack["payload"].get("target") == reg["owner"]
                          and ack["received"] >= pending["now"]
                          and now - ack["received"] <= reg["receipt_age"]["ack"]
                          and frame["hi"] - ack["native"] <= reg["native_age"]["ack"]
                          and ack["native"] >= pending["lo"])
                state_ok = (status["payload"].get("phase") == request_index
                            and mode["payload"].get("phase") == request_index
                            and status["native"] > pending["hi"]
                            and mode["native"] > pending["hi"]
                            and status["received"] > pending["now"]
                            and mode["received"] > pending["now"])
                if ack_ok and state_ok:
                    confirmed_phase = request_index
                    pending = None

            if pending is None and request_index < len(reg["request_ids"]):
                if request_index or now - first_now >= reg["priming_ticks"]:
                    token = reg["request_ids"][request_index]
                    _charge(reg, spent, "emit", now)
                    io.emit(token)
                    request_index += 1
                    pending = {"token": token, "now": now, "lo": frame["lo"], "hi": frame["hi"]}
            elif pending is None and diagnostic_now is None:
                _charge(reg, spent, "emit", now)
                io.emit(reg["reference_id"])
                diagnostic_now = now
                diagnostic_hi = frame["hi"]
            elif diagnostic_now is not None and now > diagnostic_now:
                response = events.get("response")
                if (response is not None
                        and response["payload"].get("reference") == reg["reference_id"]
                        and response["received"] > diagnostic_now
                        and response["native"] > diagnostic_hi
                        and now - response["received"] <= reg["receipt_age"]["response"]
                        and frame["hi"] - response["native"] <= reg["native_age"]["response"]
                        and _number(response["payload"].get("value"))
                        and response["payload"]["value"] >= reg["response_min"]):
                    # Count independently sequenced response events, not frames
                    # that may repeat one still-fresh cached observation.
                    response_events.add((response["source"], response["seq"]))
                if len(response_events) >= reg["response_ticks"]:
                    _charge(reg, spent, "emit", now)
                    io.emit(reg["stop_id"])
                    complete = True

        result["status"] = "TRACE_COMPLETE"
        result["reason"] = "complete registered software trace"
    except Exception as exc:
        result["reason"] = str(exc) or exc.__class__.__name__
    finally:
        if started:
            try:
                _charge(reg, spent, "cleanup", now)
                io.cleanup()
                result["cleanup_ok"] = True
            except Exception as exc:
                result["status"] = "TRACE_FAILED"
                result["reason"] = str(exc) or exc.__class__.__name__
                result["cleanup_ok"] = False
        result["spent"] = spent
        result["native_qualified"] = False
        io.finish(result)
    return result
