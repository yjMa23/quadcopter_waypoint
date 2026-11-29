"""Fail-closed bridge from passive SIH readiness to one heartbeat attempt."""

import pathlib
import runpy


_TOPICS = ("status", "mode", "attitude", "position")
_PREDICATES = runpy.run_path(
    str(pathlib.Path(__file__).with_name("px4_stock_sih_typed_evidence_v1.py")))
evaluate_readiness = _PREDICATES["evaluate_readiness"]


def _result(reason, *, sent=False, readiness=None):
    """Build a result that never claims control admission or native qualification."""
    result = {
        "sent": sent,
        "reason": reason,
        "control_admitted": False,
        "native_qualified": False,
    }
    if readiness is not None:
        result["readiness"] = readiness
    return result


def attempt_readiness_heartbeat(*, snapshot, process_identity, query_hrt,
                                monotonic_ns, expected_epoch,
                                expected_identity, expected_graph, limits,
                                spent, publish_heartbeat):
    """Attempt one position-mode heartbeat from live, bound readiness evidence.

    Args:
        snapshot: Callable returning one PassiveNativeObservation snapshot.
        process_identity: Callable reading the live owner's process identity.
        query_hrt: Callable performing one native PX4 HRT query.
        monotonic_ns: Callable reading the host monotonic decision time.
        expected_epoch: Trusted observation epoch.
        expected_identity: Trusted owner process identity.
        expected_graph: Trusted five-topic publisher graph.
        limits: Limits passed unchanged to ``evaluate_readiness``.
        spent: Caller-owned mapping containing ``heartbeat_attempts``.
        publish_heartbeat: Callable publishing one heartbeat with a native stamp.

    Returns:
        A fail-closed result. ``readiness`` is included only when evaluated.

    The caller owns isolation, graph refresh, deadlines, and publication. This
    function never retries and charges the attempt before invoking the publisher.
    """
    try:
        attempts = spent.get("heartbeat_attempts") if isinstance(spent, dict) else None
        if isinstance(attempts, bool) or not isinstance(attempts, int) or attempts < 0:
            return _result("spent")

        observed = snapshot()
        if not isinstance(observed, dict):
            return _result("snapshot")
        if observed.get("overflow") is not False:
            return _result("overflow")
        invalid = observed.get("invalid")
        if (not isinstance(invalid, dict) or set(invalid) != set((*_TOPICS, "ack"))
                or any(isinstance(value, bool) or not isinstance(value, int) or value != 0
                       for value in invalid.values())):
            return _result("invalid")

        records = observed.get("records")
        if not isinstance(records, dict):
            return _result("row")
        rows = {}
        for topic in _TOPICS:
            topic_rows = records.get(topic)
            if not isinstance(topic_rows, list) or not topic_rows:
                return _result("row")
            rows[topic] = topic_rows[-1]

        observed_identity = observed.get("process_identity")
        observed_graph = observed.get("graph")
        if (not expected_epoch or observed.get("epoch") != expected_epoch
                or not expected_identity or observed_identity != expected_identity):
            return _result("identity")
        if observed_graph != expected_graph:
            return _result("graph")

        # These calls deliberately bracket the host decision with native HRT
        # samples, while live identity reads bracket the complete clock check.
        before_identity = process_identity()
        before_hrt = query_hrt()
        decision_ns = monotonic_ns()
        after_hrt = query_hrt()
        after_identity = process_identity()

        binding = {
            "expected_epoch": expected_epoch,
            "observed_epoch": observed["epoch"],
            "expected_identity": expected_identity,
            "before_identity": before_identity,
            "after_identity": after_identity,
            "expected_graph": expected_graph,
            "before_graph": observed_graph,
            "after_graph": observed_graph,
        }
        timing = {
            "before": before_hrt,
            "decision_ns": decision_ns,
            "after": after_hrt,
        }
        readiness = evaluate_readiness(
            rows, binding=binding, timing=timing, limits=limits)
        if readiness.get("ready") is not True:
            return _result(readiness.get("reason", "not_ready"), readiness=readiness)
        if attempts != 0:
            return _result("spent", readiness=readiness)

        # Spending first makes a publisher failure non-retryable in this call
        # and preserves the owner's exact effect-attempt accounting.
        spent["heartbeat_attempts"] = attempts + 1
        try:
            publish_heartbeat(after_hrt["sample_us"])
        except Exception as error:
            return _result("publish:" + type(error).__name__, readiness=readiness)
        return _result("sent", sent=True, readiness=readiness)
    except Exception as error:
        return _result("exception:" + type(error).__name__)
