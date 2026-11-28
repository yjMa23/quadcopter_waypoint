"""Deterministic evaluator for synthetic PX4 authority protocol evidence."""

_CONFIG_KEYS = {
    "epoch", "max_age_us", "min_prime_pairs", "min_prime_span_us",
    "max_prime_gap_us", "mode_command", "arm_command", "accepted_result",
    "offboard_nav", "armed_state", "disarmed_state",
}
_COMMON_KEYS = {"kind", "epoch", "hrt_us"}
_STATE_KEYS = _COMMON_KEYS | {
    "status_us", "mode_us", "position_us", "attitude_us", "nav_state",
    "arming_state", "offboard", "armed", "preflight_ok", "position_valid",
    "attitude_valid", "failsafe",
}
_EVENT_KEYS = {
    "prime_pair": _COMMON_KEYS | {"offboard_us", "reference_us"},
    "mode_request": _COMMON_KEYS | {"command"},
    "mode_ack": _COMMON_KEYS | {"command", "result", "from_external"},
    "arm_request": _COMMON_KEYS | {"command"},
    "arm_ack": _COMMON_KEYS | {"command", "result", "from_external"},
    "response_reference": _COMMON_KEYS | {"reference_us"},
    "stop": _COMMON_KEYS,
}
_MAX_INTEGER = (1 << 63) - 1


def _result(status, reason):
    """Build a protocol result that can never represent flight qualification."""
    return {"status": status, "reason": reason, "flight_qualified": False}


def _integer(value, positive=False):
    """Return whether value is a bounded exact integer, optionally positive."""
    return (type(value) is int and (value > 0 if positive else value >= 0)
            and value <= _MAX_INTEGER)


def _valid_config(config):
    """Validate the complete, closed protocol configuration schema."""
    if type(config) is not dict or set(config) != _CONFIG_KEYS:
        return False
    if type(config["epoch"]) is not str or not config["epoch"]:
        return False
    limits = ("max_age_us", "min_prime_pairs", "min_prime_span_us",
              "max_prime_gap_us")
    codes = ("mode_command", "arm_command", "accepted_result", "offboard_nav",
             "armed_state", "disarmed_state")
    return (all(_integer(config[key], True) for key in limits)
            and all(_integer(config[key]) for key in codes)
            and config["mode_command"] != config["arm_command"]
            and config["armed_state"] != config["disarmed_state"])


def _valid_state(event, config):
    """Validate native state fields and their freshness at the snapshot."""
    if set(event) != _STATE_KEYS:
        return False
    native = (event["status_us"], event["mode_us"], event["position_us"],
              event["attitude_us"])
    flags = ("offboard", "armed", "preflight_ok", "position_valid",
             "attitude_valid", "failsafe")
    if (not all(_integer(value, True) for value in native)
            or not all(type(event[key]) is bool for key in flags)
            or not _integer(event["nav_state"])
            or not _integer(event["arming_state"])):
        return False
    if any(value > event["hrt_us"] or event["hrt_us"] - value > config["max_age_us"]
           for value in native):
        return False
    return (event["preflight_ok"] and event["position_valid"]
            and event["attitude_valid"] and not event["failsafe"])


def _fresh(state, hrt_us, max_age_us):
    """Return whether every native field remains fresh at an action time."""
    if state is None:
        return False
    return all(timestamp <= hrt_us and hrt_us - timestamp <= max_age_us
               for timestamp in (state["status_us"], state["mode_us"],
                                 state["position_us"], state["attitude_us"]))


def assess_protocol(events, config):
    """Assess an ordered evidence prefix without authorizing or sending actions.

    Args:
        events: Ordered protocol evidence records.
        config: Closed schema of synthetic enum codes and timing limits.

    Returns:
        A status, stable reason, and an exact-false flight qualification flag.
        This evaluator only checks evidence structure; it never proves cleanup,
        controller response, physical qualification, or authority to act.
    """
    if not _valid_config(config):
        return _result("REJECTED", "invalid config")
    if type(events) not in (list, tuple):
        return _result("REJECTED", "events must be an ordered sequence")
    if not events:
        return _result("INCOMPLETE", "awaiting initial state")

    phase = "initial"
    state = None
    pair_times = []
    previous_hrt = 0
    for index, event in enumerate(events):
        if type(event) is not dict:
            return _result("REJECTED", "event is not a record")
        kind = event.get("kind")
        keys = _STATE_KEYS if kind == "state" else _EVENT_KEYS.get(kind)
        if keys is None or set(event) != keys:
            return _result("REJECTED", "unknown event or invalid event schema")
        hrt_us = event.get("hrt_us")
        if (event.get("epoch") != config["epoch"] or not _integer(hrt_us, True)
                or hrt_us <= previous_hrt):
            return _result("REJECTED", "invalid epoch or event ordering")
        previous_hrt = hrt_us

        integer_fields = {
            "prime_pair": ("offboard_us", "reference_us"),
            "mode_request": ("command",),
            "mode_ack": ("command", "result"),
            "arm_request": ("command",),
            "arm_ack": ("command", "result"),
            "response_reference": ("reference_us",),
        }.get(kind, ())
        if not all(_integer(event[key], key != "result") for key in integer_fields):
            return _result("REJECTED", "invalid event field type")
        if kind in ("mode_ack", "arm_ack") and type(event["from_external"]) is not bool:
            return _result("REJECTED", "invalid acknowledgement field type")

        if kind == "state":
            if not _valid_state(event, config):
                return _result("REJECTED", "invalid or stale native state")
            if phase in ("initial", "priming"):
                if (event["offboard"] or event["armed"]
                        or event["nav_state"] == config["offboard_nav"]
                        or event["arming_state"] != config["disarmed_state"]):
                    return _result("REJECTED", "authority appeared before acknowledgement")
                phase = "priming"
            elif phase == "await_offboard_state":
                if (not event["offboard"] or event["armed"]
                        or event["nav_state"] != config["offboard_nav"]
                        or event["arming_state"] != config["disarmed_state"]):
                    return _result("REJECTED", "invalid offboard disarmed state")
                phase = "ready_arm_request"
            elif phase == "await_armed_state":
                if (not event["offboard"] or not event["armed"]
                        or event["nav_state"] != config["offboard_nav"]
                        or event["arming_state"] != config["armed_state"]):
                    return _result("REJECTED", "invalid offboard armed state")
                phase = "ready_response"
            else:
                return _result("REJECTED", "state event in wrong phase")
            state = event
            continue

        if not _fresh(state, hrt_us, config["max_age_us"]):
            return _result("REJECTED", "state is stale at action")
        if kind == "prime_pair" and phase == "priming":
            if event["offboard_us"] != hrt_us or event["reference_us"] != hrt_us:
                return _result("REJECTED", "prime timestamps do not match")
            if pair_times and hrt_us - pair_times[-1] > config["max_prime_gap_us"]:
                return _result("REJECTED", "prime pair gap exceeded")
            pair_times.append(hrt_us)
        elif kind == "mode_request" and phase == "priming":
            if (event["command"] != config["mode_command"]
                    or len(pair_times) < config["min_prime_pairs"]
                    or pair_times[-1] - pair_times[0] < config["min_prime_span_us"]):
                return _result("REJECTED", "invalid mode request or insufficient priming")
            phase = "await_mode_ack"
        elif kind == "mode_ack" and phase == "await_mode_ack":
            if (event["command"] != config["mode_command"]
                    or event["result"] != config["accepted_result"]
                    or event["from_external"] is not True):
                return _result("REJECTED", "mode acknowledgement rejected or mismatched")
            phase = "await_offboard_state"
        elif kind == "arm_request" and phase == "ready_arm_request":
            if event["command"] != config["arm_command"]:
                return _result("REJECTED", "arm request command mismatched")
            phase = "await_arm_ack"
        elif kind == "arm_ack" and phase == "await_arm_ack":
            if (event["command"] != config["arm_command"]
                    or event["result"] != config["accepted_result"]
                    or event["from_external"] is not True):
                return _result("REJECTED", "arm acknowledgement rejected or mismatched")
            phase = "await_armed_state"
        elif kind == "response_reference" and phase == "ready_response":
            if event["reference_us"] != hrt_us:
                return _result("REJECTED", "response reference timestamp mismatched")
            phase = "ready_stop"
        elif kind == "stop" and phase == "ready_stop":
            if index != len(events) - 1:
                return _result("REJECTED", "events found after stop")
            return _result("PROTOCOL_COMPLETE", "trace reached explicit stop marker")
        else:
            return _result("REJECTED", "event in wrong protocol phase")

    return _result("INCOMPLETE", "valid protocol prefix")
