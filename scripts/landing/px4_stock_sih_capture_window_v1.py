"""Bounded passive capture window over the unchanged native observation adapter."""

import copy
import importlib.util
import math
import numbers
import pathlib


_TOPICS = ("status", "mode", "ack", "attitude", "position")
_REQUIRED = ("status", "mode", "attitude", "position")
_GRAPH_TOPICS = {
    "status": ("VehicleStatus", "/fmu/out/vehicle_status_v1"),
    "mode": ("VehicleControlMode", "/fmu/out/vehicle_control_mode"),
    "ack": ("VehicleCommandAck", "/fmu/out/vehicle_command_ack"),
    "attitude": ("VehicleAttitude", "/fmu/out/vehicle_attitude"),
    "position": ("VehicleLocalPosition", "/fmu/out/vehicle_local_position"),
}


def _adapter_class():
    """Load the sibling adapter without requiring scripts to be a package."""
    path = pathlib.Path(__file__).with_name("px4_stock_sih_native_observation_v1.py")
    spec = importlib.util.spec_from_file_location("px4_stock_sih_native_observation_v1", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.PassiveNativeObservation


def _positive_integer(value):
    """Return whether value is a strict positive, non-boolean integer."""
    return not isinstance(value, bool) and isinstance(value, int) and value > 0


def _subscription_handles(node):
    """Snapshot caller-visible subscription identities for leak detection."""
    values = getattr(node, "subscriptions")
    return tuple(id(value) for value in values)


def _identity(value):
    """Copy a nonempty external process identity or reject it."""
    if not isinstance(value, dict) or not value:
        raise ValueError("process identity is invalid")
    return copy.deepcopy(value)


def _query_record(query_hrt, monotonic_ns):
    """Invoke one native HRT query and validate its raw host/native evidence."""
    outer_begin = monotonic_ns()
    value = query_hrt()
    outer_end = monotonic_ns()
    if not isinstance(value, dict):
        raise ValueError("HRT query result is invalid")
    result = copy.deepcopy(value)
    for key in ("begin_ns", "end_ns", "sample_us"):
        item = result.get(key)
        if isinstance(item, bool) or not isinstance(item, numbers.Integral) or item <= 0:
            raise ValueError("HRT query fields are invalid")
        result[key] = int(item)
    if result["begin_ns"] > result["end_ns"]:
        raise ValueError("HRT host bracket is reversed")
    if (isinstance(outer_begin, bool) or not isinstance(outer_begin, numbers.Integral)
            or isinstance(outer_end, bool) or not isinstance(outer_end, numbers.Integral)
            or outer_begin <= 0 or outer_end < outer_begin):
        raise ValueError("query monotonic clock is invalid")
    if result["begin_ns"] < outer_begin or result["end_ns"] > outer_end:
        raise ValueError("HRT host bracket exceeds measured call bracket")
    result["call_begin_ns"] = int(outer_begin)
    result["call_end_ns"] = int(outer_end)
    return result


def _discovery_graph_state(node):
    """Classify discovery as incomplete or reject malformed/ambiguous endpoints."""
    incomplete = False
    for class_name, topic in _GRAPH_TOPICS.values():
        publishers = node.get_publishers_info_by_topic(topic)
        if not isinstance(publishers, (list, tuple)):
            raise ValueError("publisher graph response is malformed")
        if not publishers:
            incomplete = True
            continue
        if len(publishers) != 1:
            raise ValueError("publisher graph is ambiguous")
        if getattr(publishers[0], "topic_type", None) != "px4_msgs/msg/" + class_name:
            raise ValueError("publisher graph has a wrong type")
    return "incomplete" if incomplete else "complete"


def _validate_rows(snapshot, starts, *, pre_roll):
    """Validate the complete callback history and return requested topic slices."""
    rows = {key: snapshot["records"][key][starts[key]:] for key in _TOPICS}
    previous_receipt = None
    for row in sorted((row for values in snapshot["records"].values() for row in values),
                      key=lambda item: item["sequence"]):
        receipt = row.get("receipt_ns")
        if (isinstance(receipt, bool) or not isinstance(receipt, int) or receipt <= 0
                or previous_receipt is not None and receipt <= previous_receipt):
            raise ValueError("callback receipts are nonmonotonic")
        previous_receipt = receipt
    for key, values in snapshot["records"].items():
        previous_stamp = None
        previous_sample = None
        for index, row in enumerate(values):
            fields = row.get("fields", {})
            stamp = fields.get("timestamp")
            if isinstance(stamp, bool) or not isinstance(stamp, int) or stamp <= 0:
                raise ValueError("native publication timestamp is invalid")
            if previous_stamp is not None and stamp <= previous_stamp:
                raise ValueError("native publication timestamp did not increase")
            previous_stamp = stamp
            if key in ("attitude", "position"):
                sample = fields.get("timestamp_sample")
                if (isinstance(sample, bool) or not isinstance(sample, int)
                        or sample <= 0 or sample > stamp):
                    raise ValueError("native sample timestamp is invalid")
                if previous_sample is not None and sample <= previous_sample:
                    raise ValueError("native sample timestamp did not increase")
                previous_sample = sample
            if key == "attitude":
                q = fields.get("q")
                if not isinstance(q, list) or len(q) != 4 or any(
                        not isinstance(item, numbers.Real) or isinstance(item, bool)
                        or not math.isfinite(float(item)) for item in q):
                    raise ValueError("attitude quaternion is invalid")
            if key == "position":
                valid = all(fields.get(name) is True for name in
                            ("xy_valid", "z_valid", "v_xy_valid", "v_z_valid"))
                if not pre_roll and index >= starts[key] and not valid:
                    raise ValueError("local position validity is incomplete")
                if any(not isinstance(fields.get(name), numbers.Real)
                       or isinstance(fields.get(name), bool)
                       or not math.isfinite(float(fields[name]))
                       for name in ("x", "y", "z", "vx", "vy", "vz")):
                    raise ValueError("local position values are invalid")
            if key == "status" and fields.get("arming_state") != 1:
                raise ValueError("armed or unknown vehicle status observed")
            if key == "mode" and (fields.get("flag_armed") is not False
                                  or fields.get("flag_control_offboard_enabled") is not False):
                raise ValueError("armed or offboard mode observed")
    return rows


def _latest_required_rows_ready(rows):
    """Return whether every required topic has a currently admissible sample."""
    if not all(rows[key] for key in _REQUIRED):
        return False
    position = rows["position"][-1]["fields"]
    return all(position.get(name) is True for name in
               ("xy_valid", "z_valid", "v_xy_valid", "v_z_valid"))


def observe_passive_window(node, *, process_identity, query_hrt, spin_once,
                           monotonic_ns, qos, epoch, limits):
    """Capture a passive bracket on a caller-owned node.

    Args:
        node: Already initialized caller-owned ROS node.
        process_identity: Callable returning the owner's post-start identity.
        query_hrt: Callable returning raw native HRT bracket evidence.
        spin_once: Callable performing exactly one caller-defined spin step.
        monotonic_ns: Host monotonic nanosecond callable.
        qos: Subscription QoS passed unchanged to the sibling adapter.
        epoch: Caller-defined session epoch evidence.
        limits: Positive integer spin, storage, wall, and minimum bounds.

    Returns:
        A passive-only PASS_PASSIVE_WINDOW or fail-closed BLOCKED evidence dict.
    """
    result = {"status": "BLOCKED", "native_qualified": False,
              "query_attempts": 0, "spin_attempts": 0,
              "cleanup_verified": False, "snapshot": None,
              "pre_roll_counts": {key: 0 for key in _TOPICS},
              "admitted_counts": {key: 0 for key in _TOPICS},
              "pre_roll_samples": {key: [] for key in _TOPICS},
              "stale_prefix_samples": {key: [] for key in _TOPICS},
              "admitted_samples": {key: [] for key in _TOPICS},
              "post_query_samples": {key: [] for key in _TOPICS},
              "hrt_queries": [], "secondary_failures": [],
              "reason": "invalid configuration"}
    names = {"max_spins", "max_samples_per_topic", "max_wall_ns",
             "min_samples_per_required_topic"}
    if (not isinstance(limits, dict) or set(limits) != names
            or not all(_positive_integer(limits[name]) for name in names)
            or limits["max_samples_per_topic"] < limits["min_samples_per_required_topic"] + 1
            or limits["max_spins"] < limits["min_samples_per_required_topic"] + 1
            or not all(callable(value) for value in
                       (process_identity, query_hrt, spin_once, monotonic_ns))):
        return result

    adapter = None
    before_handles = None
    ready_to_pass = False
    cursors = {key: 0 for key in _TOPICS}
    last_sequence = 0
    last_receipt = None
    last_stamp = {key: None for key in _TOPICS}
    last_sample = {key: None for key in _TOPICS}
    baseline_graph = None
    initial_identity = None
    final_metadata = None
    primary_failure = False
    try:
        before_handles = _subscription_handles(node)
        initial_identity = _identity(process_identity())
        start_ns = monotonic_ns()
        if isinstance(start_ns, bool) or not isinstance(start_ns, int) or start_ns <= 0:
            raise ValueError("initial monotonic time is invalid")
        last_ns = start_ns

        def check_time(label):
            """Validate the caller clock and the wall deadline at an effect boundary."""
            nonlocal last_ns
            now = monotonic_ns()
            if (isinstance(now, bool) or not isinstance(now, int) or now <= 0
                    or now < last_ns):
                raise ValueError(label + " monotonic time is invalid")
            last_ns = now
            if now - start_ns > limits["max_wall_ns"]:
                raise ValueError(label + " wall budget exhausted")
            return now

        def external(call, label):
            """Measure and deadline-check one injected or caller-owned operation."""
            check_time("before " + label)
            value = call()
            check_time("after " + label)
            return value

        adapter = _adapter_class()(node, epoch=epoch,
                                   process_identity=initial_identity,
                                   max_samples_per_topic=limits["max_samples_per_topic"],
                                   monotonic_ns=monotonic_ns, qos=qos).start()

        def require_baseline_graph(label):
            """Reject graph metadata changes immediately before a caller effect."""
            if external(adapter.graph_metadata, label + " graph metadata") != baseline_graph:
                raise ValueError("publisher graph changed " + label)

        def consume(phase, first=None):
            """Consume each newly stored row once and update validation state.

            Args:
                phase: One of ``pre``, ``capture``, or ``post``.
                first: First HRT bracket, required for capture classification.

            Returns:
                The atomic incremental metadata snapshot.
            """
            nonlocal cursors, last_sequence, last_receipt, final_metadata
            snap = external(lambda: adapter.incremental_snapshot(cursors),
                            phase + " incremental snapshot")
            if (snap["process_identity"] != initial_identity or snap["overflow"]
                    or any(snap["invalid"].values())):
                raise ValueError("adapter rejected, overflowed, or changed identity")
            if baseline_graph is not None and snap["graph"] != baseline_graph:
                raise ValueError("publisher graph changed")
            if snap["counts"] != {key: snap["cursors"][key] + snap["invalid"][key]
                                  for key in _TOPICS}:
                raise ValueError("callback counts do not match retained storage")
            new_rows = [(row["sequence"], key, row)
                        for key in _TOPICS for row in snap["records"][key]]
            for sequence, key, row in sorted(new_rows):
                if sequence != last_sequence + 1:
                    raise ValueError("callback sequence is not contiguous")
                receipt = row.get("receipt_ns")
                if (isinstance(receipt, bool) or not isinstance(receipt, int)
                        or receipt <= 0 or last_receipt is not None
                        and receipt <= last_receipt):
                    raise ValueError("callback receipts are nonmonotonic")
                fields = row.get("fields", {})
                stamp = fields.get("timestamp")
                if (isinstance(stamp, bool) or not isinstance(stamp, int) or stamp <= 0
                        or last_stamp[key] is not None and stamp <= last_stamp[key]):
                    raise ValueError("native publication timestamp did not increase")
                sample = None
                if key in ("attitude", "position"):
                    sample = fields.get("timestamp_sample")
                    if (isinstance(sample, bool) or not isinstance(sample, int)
                            or sample <= 0 or sample > stamp
                            or last_sample[key] is not None
                            and sample <= last_sample[key]):
                        raise ValueError("native sample timestamp did not increase")
                if key == "attitude":
                    q = fields.get("q")
                    if not isinstance(q, list) or len(q) != 4 or any(
                            not isinstance(item, numbers.Real) or isinstance(item, bool)
                            or not math.isfinite(float(item)) for item in q):
                        raise ValueError("attitude quaternion is invalid")
                if key == "position":
                    valid = all(fields.get(name) is True for name in
                                ("xy_valid", "z_valid", "v_xy_valid", "v_z_valid"))
                    if phase != "pre" and not valid:
                        raise ValueError("local position validity is incomplete")
                    if any(not isinstance(fields.get(name), numbers.Real)
                           or isinstance(fields.get(name), bool)
                           or not math.isfinite(float(fields[name]))
                           for name in ("x", "y", "z", "vx", "vy", "vz")):
                        raise ValueError("local position values are invalid")
                if key == "status" and fields.get("arming_state") != 1:
                    raise ValueError("armed or unknown vehicle status observed")
                if key == "mode" and (fields.get("flag_armed") is not False or
                                      fields.get("flag_control_offboard_enabled") is not False):
                    raise ValueError("armed or offboard mode observed")
                if phase == "pre":
                    target = result["pre_roll_samples"][key]
                elif phase == "post":
                    target = result["post_query_samples"][key]
                else:
                    if receipt < first["end_ns"]:
                        raise ValueError("callback receipt lies below HRT host bracket")
                    if stamp < first["sample_us"]:
                        if result["admitted_samples"][key]:
                            raise ValueError("stale callback followed fresh callback")
                        target = result["stale_prefix_samples"][key]
                    else:
                        target = result["admitted_samples"][key]
                target.append(copy.deepcopy(row))
                last_sequence, last_receipt = sequence, receipt
                last_stamp[key], last_sample[key] = stamp, sample
            cursors = snap["cursors"].copy()
            if snap["sequence"] != last_sequence:
                raise ValueError("sequence metadata does not match retained rows")
            final_metadata = snap
            result["pre_roll_counts"] = {
                key: len(result["pre_roll_samples"][key]) for key in _TOPICS}
            result["admitted_counts"] = {
                key: len(result["admitted_samples"][key]) for key in _TOPICS}
            return snap

        while not _latest_required_rows_ready(result["pre_roll_samples"]):
            if result["spin_attempts"] >= limits["max_spins"]:
                raise ValueError("pre-roll spin budget exhausted")
            check_time("pre-roll")
            if _identity(external(process_identity, "identity read")) != initial_identity:
                raise ValueError("identity changed before spin")
            state_before = external(lambda: _discovery_graph_state(node), "graph inspection")
            if baseline_graph is not None:
                if state_before != "complete" or not external(
                        adapter.refresh_graph, "graph refresh"):
                    raise ValueError("publisher graph lost before spin")
                require_baseline_graph("before spin")
            result["spin_attempts"] += 1
            external(spin_once, "spin")
            if _identity(external(process_identity, "identity read")) != initial_identity:
                raise ValueError("identity changed after spin")
            state_after = external(lambda: _discovery_graph_state(node), "graph inspection")
            if state_after == "incomplete":
                if baseline_graph is not None:
                    raise ValueError("publisher graph lost after readiness")
                continue
            if not external(adapter.refresh_graph, "graph refresh"):
                raise ValueError("publisher graph is invalid after spin")
            snap = consume("pre")
            graph_after = snap["graph"]
            baseline_graph = graph_after if baseline_graph is None else baseline_graph
            if graph_after != baseline_graph:
                raise ValueError("publisher graph changed after readiness")

        def checked_query():
            """Charge and perform one query while preserving identity and graph."""
            check_time("before query admission")
            if (_identity(external(process_identity, "identity read")) != initial_identity
                    or not external(adapter.refresh_graph, "graph refresh")):
                raise ValueError("identity or graph unavailable before query")
            require_baseline_graph("before query")
            result["query_attempts"] += 1
            query = _query_record(query_hrt, monotonic_ns)
            check_time("after HRT query")
            if (_identity(external(process_identity, "identity read")) != initial_identity
                    or not external(adapter.refresh_graph, "graph refresh")):
                raise ValueError("identity or graph unavailable after query")
            result["hrt_queries"].append(query)
            return query

        first = checked_query()
        consume("capture", first)
        while not all(result["admitted_counts"][key] >= limits["min_samples_per_required_topic"]
                      for key in _REQUIRED):
            if result["spin_attempts"] >= limits["max_spins"]:
                raise ValueError("capture spin budget exhausted")
            check_time("capture")
            if (_identity(external(process_identity, "identity read")) != initial_identity
                    or not external(adapter.refresh_graph, "graph refresh")):
                raise ValueError("identity or graph unavailable before capture spin")
            require_baseline_graph("before capture spin")
            result["spin_attempts"] += 1
            external(spin_once, "capture spin")
            if (_identity(external(process_identity, "identity read")) != initial_identity
                    or not external(adapter.refresh_graph, "graph refresh")):
                raise ValueError("identity or graph unavailable after capture spin")
            consume("capture", first)

        check_time("before final query")
        last = checked_query()
        consume("post")
        if first["sample_us"] >= last["sample_us"]:
            raise ValueError("HRT samples did not strictly increase")
        for row in (row for key in _TOPICS for row in result["admitted_samples"][key]):
            stamp = row["fields"]["timestamp"]
            if not first["end_ns"] <= row["receipt_ns"] <= last["begin_ns"]:
                raise ValueError("callback receipt lies outside HRT host bracket")
            if not first["sample_us"] <= stamp <= last["sample_us"]:
                raise ValueError("publication lies outside HRT native bracket")
        ready_to_pass = True
        result["reason"] = "passive fixture window captured; no native qualification"
    except Exception as error:
        result["reason"] = str(error) or type(error).__name__
        primary_failure = True
    finally:
        if adapter is not None:
            def record_final_failure(phase, error):
                """Keep the first failure primary and retain later finalization evidence."""
                nonlocal primary_failure, ready_to_pass
                reason = str(error) or type(error).__name__
                result["secondary_failures"].append({"phase": phase, "reason": reason})
                if not primary_failure:
                    result["reason"] = phase + " failed: " + reason
                    primary_failure = True
                ready_to_pass = False

            def final_effect(call, label):
                """Run mandatory evidence or cleanup work despite an expired deadline."""
                timing_error = None
                try:
                    check_time("before " + label)
                except Exception as error:
                    timing_error = error
                try:
                    value = call()
                finally:
                    try:
                        check_time("after " + label)
                    except Exception as error:
                        if timing_error is None:
                            timing_error = error
                if timing_error is not None:
                    raise timing_error
                return value

            final_snapshot = {}
            try:
                def retain_snapshot():
                    """Retain the final raw snapshot even if its post-effect deadline check fails."""
                    final_snapshot["value"] = adapter.snapshot()
                    return final_snapshot["value"]

                result["snapshot"] = final_effect(retain_snapshot, "final evidence snapshot")
            except Exception as error:
                if "value" in final_snapshot:
                    result["snapshot"] = final_snapshot["value"]
                record_final_failure("snapshot", error)
            try:
                if result["snapshot"] is not None:
                    records = result["snapshot"]["records"]
                    for key in _TOPICS:
                        joined = (result["pre_roll_samples"][key]
                                  + result["stale_prefix_samples"][key]
                                  + result["admitted_samples"][key]
                                  + result["post_query_samples"][key])
                        if joined != records[key] or cursors[key] != len(records[key]):
                            raise ValueError("final snapshot partition is inconsistent")
                    if final_metadata is not None and any(
                            final_metadata[name] != result["snapshot"][name]
                            for name in ("counts", "sequence", "invalid", "overflow", "graph")):
                        raise ValueError("final snapshot metadata is inconsistent")
                    if ready_to_pass:
                        _validate_rows(result["snapshot"], result["pre_roll_counts"],
                                       pre_roll=False)
            except Exception as error:
                record_final_failure("snapshot validation", error)
            try:
                final_effect(adapter.close, "adapter cleanup")
            except Exception as error:
                record_final_failure("cleanup", error)
        if before_handles is not None:
            try:
                handles = (final_effect(lambda: _subscription_handles(node),
                                        "cleanup verification")
                           if adapter is not None else _subscription_handles(node))
                result["cleanup_verified"] = handles == before_handles
            except Exception as error:
                result["cleanup_verified"] = False
                if adapter is not None:
                    record_final_failure("cleanup verification", error)
                else:
                    result["reason"] = "cleanup verification failed: " + str(error)
                    ready_to_pass = False
        if ready_to_pass and result["cleanup_verified"]:
            try:
                check_time("before pass")
            except Exception as error:
                result["reason"] = str(error) or type(error).__name__
                ready_to_pass = False
        if ready_to_pass and result["cleanup_verified"]:
            result["status"] = "PASS_PASSIVE_WINDOW"
        elif ready_to_pass:
            result["reason"] = "subscription cleanup could not be verified"
    return result
