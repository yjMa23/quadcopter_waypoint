"""Offline phase038 tests; no PX4, Agent, ROS node, hardware, or build is run."""
import importlib.util
import copy
from pathlib import Path
import sys
import tempfile
import types

MODULE_PATH = Path(__file__).parents[2] / "scripts/landing/px4_native_dds_rx_only_v1.py"
SPEC = importlib.util.spec_from_file_location("rx_only_tested", MODULE_PATH)
module = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = module
SPEC.loader.exec_module(module)


def _python(code):
    """Return a harmless Python child specification for supervisor tests."""
    return ("child", [sys.executable, "-B", "-c", code], {}, Path.cwd())


def test_plan_and_namespace_are_receive_only(tmp_path):
    """Freeze containment, corrected names, topics, aliases, and zero TX."""
    plan = module.runtime_plan(tmp_path)
    assert plan == module.runtime_plan(tmp_path)
    assert plan["max_tx_messages"] == 0
    assert plan["paths"]["python_typesupport"].endswith("px4_msgs_s__rosidl_typesupport_c.cpython-310-x86_64-linux-gnu.so")
    assert set(plan["aliases"]) == {"px4-param", "px4-commander", "px4-uxrce_dds_client", "px4-listener"}
    command = module.namespace_command(plan)
    assert all(flag in command for flag in ("--unshare-net", "--unshare-pid", "--as-pid-1", "--die-with-parent", "--ro-bind", "--proc", "--dev", "--tmpfs", "--bind"))


def test_discovery_profile_is_fixed_and_binding_copies_environment():
    """Require the reviewed profile bytes and bind it only through a copied environment."""
    plan = module.runtime_plan()
    manifest = module.discovery_profile_manifest(plan)
    environment = {"PATH": "/usr/bin", "ROS_LOCALHOST_ONLY": "1"}
    original = copy.deepcopy(environment)
    bound = module.bind_ros_discovery_environment(plan, environment)
    assert environment == original and bound is not environment
    assert bound["FASTRTPS_DEFAULT_PROFILES_FILE"] == manifest["path"]
    assert bound["ROS_LOCALHOST_ONLY"] == "0"


def test_discovery_profile_rejects_missing_and_wrong_digest(tmp_path):
    """Fail closed when the reviewed profile is missing or its digest differs."""
    missing = module.runtime_plan()
    missing["discovery_profile_path"] = str(tmp_path / "missing.xml")
    wrong = module.runtime_plan()
    wrong["discovery_profile_sha256"] = "0" * 64
    for plan in (missing, wrong):
        try:
            module.discovery_profile_manifest(plan)
        except (module.Blocked, OSError, ValueError):
            pass
        else:
            raise AssertionError("unsafe discovery profile accepted")


def test_discovery_snapshot_keeps_graph_and_endpoint_counts_separate():
    """Capture bounded ROS/raw-DDS endpoints without treating graph counts as matches."""
    class Node:
        """Provide the exact low-level node context and graph-count surface."""
        depth = 0
        def __enter__(self):
            """Enter the native handle context while deliberately returning None."""
            self.depth += 1
        def __exit__(self, *_):
            """Leave the native handle context."""
            self.depth -= 1
        def get_count_publishers(self, topic):
            """Return a graph count independent of endpoint query sizes."""
            assert self.depth and topic.startswith("/fmu/out/")
            return 7
    class Graph:
        """Return nine signature-compatible endpoint dictionaries per query."""
        def rclpy_get_publishers_info_by_topic(self, node, topic, no_mangle):
            """Validate ROS/raw naming and return normalized fake endpoint data."""
            assert node.depth and topic == (("rt" if no_mangle else "") + topic.removeprefix("rt"))
            return [{"node_name": "", "node_namespace": "", "topic_type": "T",
                     "endpoint_type": 1, "endpoint_gid": [index] * 24,
                     "qos_profile": {"reliability": 2, "durability": 1,
                                     "history": 1, "depth": 0}}
                    for index in range(9)]
    snapshot = module.capture_discovery_snapshot(Node(), Graph(), clock_ns=lambda: 10)
    for row in snapshot["topics"].values():
        assert row["graph_discovered_publishers"] == 7
        assert row["ros_endpoint_count"] == row["dds_endpoint_count"] == 9
        assert len(row["ros_endpoints"]) == len(row["dds_endpoints"]) == 4
        assert row["truncated"] is True


def test_default_preflight_does_not_create_target(tmp_path):
    """A missing owner tree blocks read-only preflight without creating its target."""
    plan = module.runtime_plan(tmp_path)
    result = module.preflight(plan)
    assert result["status"] == "BLOCKED" and result["runtime"] == "NOT_RUN"
    assert not Path(plan["runtime_target"]).exists()


def test_evidence_rejects_boolean_and_non_increasing_values():
    """Accept a complete shape and reject numeric booleans or stale callbacks."""
    rows = [{"timestamp": i, "receive_monotonic_ns": 10 + i} for i in range(1, 4)]
    evidence = {"status_samples": [{**row, "arming_state": 1} for row in rows],
                "timesync_samples": rows, "identity_verified": True,
                "isolated_loopback": True, "modules_verified": True,
                "cleanup_complete": True, "child_returncodes": {"agent": -15, "px4": -15, "observer": 0},
                "elapsed_seconds": 1.0, "output_bytes": 0, "tx_count": 0, "runtime_errors": []}
    assert module.validate_rx_evidence(evidence)
    evidence["tx_count"] = False
    assert not module.validate_rx_evidence(evidence)


def test_supervisor_normal_exit_and_reaping():
    """Exercise the actual supervisor with a harmless normally exiting child."""
    result = module.supervise_children([_python("print('ok')")], 2, expected_early=frozenset({"child"}))
    assert result["errors"] == [] and result["child_returncodes"] == {"child": 0}
    assert result["child_output"] == {"child": b"ok\n"}
    assert result["cleanup_complete"] and result["reaped"]


def test_completion_requires_peers_running():
    """Reject observer completion if a required native peer has already exited."""
    specs = [
        ("agent", [sys.executable, "-B", "-c", "pass"], {}, Path.cwd()),
        ("px4", [sys.executable, "-B", "-c", "import time; time.sleep(5)"], {}, Path.cwd()),
        ("observer", [sys.executable, "-B", "-c", "import time; time.sleep(.1)"], {}, Path.cwd()),
    ]
    result = module.supervise_children(specs, 2, completion_child="observer")
    assert any("unexpected early exit: agent" == error for error in result["errors"])
    assert result["returncodes_before_cleanup"]["agent"] == 0
    assert result["reaped"]


def test_supervisor_detects_unexpected_early_death():
    """Treat an early harmless child exit as a fail-closed runtime error."""
    result = module.supervise_children([_python("pass"), ("peer", [sys.executable, "-B", "-c", "import time; time.sleep(5)"], {}, Path.cwd())], 2)
    assert any("unexpected early exit" in error for error in result["errors"])
    assert result["reaped"]


def test_supervisor_caps_combined_output():
    """Stop and reap a real child that floods the shared output budget."""
    result = module.supervise_children([_python("import os; os.write(1,b'x'*4096)")], 2, max_output=100)
    assert result["errors"] == ["output limit exceeded"] and result["output_bytes"] == 101
    assert result["reaped"]


def test_supervisor_timeout_and_term_ignoring_escalation():
    """Bound and reap a real child even when it ignores TERM."""
    code = "import signal,time; signal.signal(signal.SIGTERM,signal.SIG_IGN); time.sleep(5)"
    result = module.supervise_children([_python(code)], .2)
    assert "timeout" in result["errors"] and result["elapsed_seconds"] < 1.5
    assert result["reaped"] and result["child_returncodes"]["child"] == -9


def test_supervisor_reaps_child_after_later_spawn_failure(monkeypatch):
    """Reap an already-started harmless child when a later Popen raises OSError."""
    real_popen = module.subprocess.Popen
    calls = 0

    def failing_popen(*args, **kwargs):
        """Start the first child and fail the second spawn deterministically."""
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("focused spawn failure")
        return real_popen(*args, **kwargs)

    monkeypatch.setattr(module.subprocess, "Popen", failing_popen)
    specs = [_python("import time; time.sleep(5)"),
             ("second", [sys.executable, "-B", "-c", "pass"], {}, Path.cwd())]
    result = module.supervise_children(specs, 1)
    assert result["errors"] == ["supervision error: focused spawn failure"]
    assert result["cleanup_complete"] and result["reaped"]


def test_receive_helper_and_observer_share_exact_source():
    """Exercise pointer readiness and require the tested helper in the observer."""
    class Clock:
        """Provide deterministic deadline and receive clocks."""
        def __init__(self):
            """Initialize both fake clock domains."""
            self.seconds, self.nanoseconds = 0.0, 0
        def now(self):
            """Advance the deadline clock."""
            self.seconds += .01
            return self.seconds
        def stamp(self):
            """Advance the receive clock."""
            self.nanoseconds += 1
            return self.nanoseconds

    class Subscription:
        """Return three messages from one fake native subscription."""
        def __init__(self, pointer):
            """Initialize one fake low-level pointer."""
            self.pointer, self.count = pointer, 0
        def take_message(self, msg_type, raw):
            """Return the next fake low-level message tuple."""
            self.count += 1
            return types.SimpleNamespace(timestamp=self.count, arming_state=1), {}

    class WaitSet:
        """Model Humble pointer readiness and repeated entity rebuilding."""
        def clear_entities(self):
            """Clear all fake entities."""
            self.entities = []
        def add_subscription(self, subscription):
            """Add one fake subscription."""
            self.entities.append(subscription)
        def wait(self, timeout_ns):
            """Reject an out-of-contract wait duration."""
            assert 0 <= timeout_ns <= 100000000
        def get_ready_entities(self, kind):
            """Return integer pointers as installed Humble does."""
            assert kind == "subscription"
            return [subscription.pointer for subscription in self.entities]

    clock = Clock()
    samples = module._receive_native_samples(
        WaitSet(), [Subscription(1), Subscription(2)], (object, object), .4,
        clock=clock.now, receive_clock=clock.stamp)
    assert [len(samples[key]) for key in ("status_samples", "timesync_samples")] == [3, 3]
    import inspect
    assert inspect.getsource(module._receive_native_samples).strip() in module._observer_program(
        module.runtime_plan(), Path("/tmp/not-written.json"))


def test_loopback_namespace_validation_is_strict():
    """Accept only an UP dual-stack loopback interface without a default route."""
    addresses = [{"ifname": "lo", "flags": ["LOOPBACK", "UP", "LOWER_UP"],
                  "addr_info": [{"family": "inet", "local": "127.0.0.1", "prefixlen": 8},
                                {"family": "inet6", "local": "::1", "prefixlen": 128}]}]
    assert module._validate_loopback_namespace(addresses, [])
    assert not module._validate_loopback_namespace(addresses + [{"ifname": "eth0"}], [])
    assert not module._validate_loopback_namespace([{**addresses[0], "flags": ["LOOPBACK"]}], [])
    assert not module._validate_loopback_namespace(
        [{**addresses[0], "addr_info": addresses[0]["addr_info"][:1]}], [])
    assert not module._validate_loopback_namespace(addresses, [{"dst": "default"}])


def test_atomic_report_refuses_overwrite(tmp_path):
    """Create one raw report and reject replacement of existing evidence."""
    path = tmp_path / "raw.json"
    module._atomic_report(path, {"status": "BLOCKED"})
    try:
        module._atomic_report(path, {"status": "PASS"})
    except module.Blocked:
        pass
    else:
        raise AssertionError("overwrite accepted")


def _good_provenance(plan):
    """Return the exact frozen phase039 provenance fixture."""
    paths = plan["paths"]
    return {"typesupport_module": "_px4_msgs_support",
            "rclpy_path": "/opt/ros/humble/local/lib/python3.10/dist-packages/rclpy/__init__.py",
            "px4_msgs_path": str(Path(paths["python_typesupport"]).parent / "__init__.py"),
            "typesupport_path": paths["python_typesupport"],
            "typesupport_sha256": plan["pins"]["python_typesupport"], "rmw": "rmw_fastrtps_cpp",
            "vehicle_status_version": 1, "disarmed_constant": 1, "timesync_version": None,
            "status_typesupport_loaded": True, "timesync_typesupport_loaded": True,
            "loaded_middleware_paths": ["/opt/ros/humble/lib/libfastrtps.so.2.6.11",
                                        "/opt/ros/humble/lib/libfastcdr.so.1.0.29"]}


def _good_native_provenance(plan):
    """Return the exact owner-observed phase040 provenance fixture."""
    fixture = _good_provenance(plan)
    fixture["loaded_middleware_paths"] = sorted(fixture["loaded_middleware_paths"])
    return fixture


def test_exact_provenance_rejects_wrong_values_and_boolean_numbers(tmp_path):
    """Require canonical module identity, exact paths, and strict numeric constants."""
    plan = module.runtime_plan(tmp_path)
    good = _good_provenance(plan)
    assert module.validate_observer_provenance(plan, good)
    for key, value in (("typesupport_module", "guessed"), ("rmw", "wrong"),
                       ("vehicle_status_version", True), ("disarmed_constant", False)):
        bad = copy.deepcopy(good); bad[key] = value
        assert not module.validate_observer_provenance(plan, bad)


def test_observer_uses_canonical_import_and_observed_publishers(tmp_path):
    """Require low-level subscriptions and three native publisher inventories."""
    source = module._observer_program(module.runtime_plan(tmp_path), tmp_path / "evidence.json")
    assert "import_type_support('px4_msgs')" in source
    assert "px4_msgs._px4_msgs_s" not in source
    assert "rclpy_implementation.Node(" in source
    assert "rclpy_implementation.Subscription(" in source
    assert "rclpy_implementation.WaitSet(" in source
    assert "rclpy.create_node(" not in source
    assert "create_publisher" not in source and ".publish(" not in source
    assert all(f"['{stage}']" in source for stage in ("before", "during", "end"))


def test_native_provenance_is_complete_and_separate(tmp_path):
    """Accept actual sorted libraries and reject omissions and the legacy fixture."""
    plan = module.runtime_plan(tmp_path)
    actual = _good_native_provenance(plan)
    assert module.validate_native_observer_provenance(plan, actual)
    missing = copy.deepcopy(actual); missing.pop("typesupport_module")
    assert not module.validate_native_observer_provenance(plan, missing)
    assert not module.validate_native_observer_provenance(plan, _good_provenance(plan))


def test_clean_ros_environment_drops_inherited_sensitive_values(tmp_path, monkeypatch):
    """Ensure environment sourcing starts without inherited secrets or Agent paths."""
    captured = {}
    class Result:
        """Provide a minimal successful sourced-environment result."""
        returncode = 0
        stdout = b"PATH=/usr/bin\0SECRET_TOKEN=bad\0LD_LIBRARY_PATH=/opt/ros/humble/lib\0"
    def fake_run(*args, **kwargs):
        """Capture the subprocess environment without launching a shell."""
        captured.update(kwargs["env"])
        return Result()
    monkeypatch.setenv("SECRET_TOKEN", "bad")
    monkeypatch.setattr(module.subprocess, "run", fake_run)
    environment = module._sourced_ros_environment(module.runtime_plan(tmp_path), module.time.monotonic() + 1)
    assert "SECRET_TOKEN" not in captured and "SECRET_TOKEN" not in environment


def test_late_linked_report_is_removed(tmp_path, monkeypatch):
    """Remove a durable report if the clock crosses the deadline after linking."""
    ticks = iter((1.0, 1.0, 3.0))
    monkeypatch.setattr(module.time, "monotonic", lambda: next(ticks))
    path = tmp_path / "late.json"
    try:
        module._atomic_report(path, {"status": "RX_ONLY_QUALIFIED"}, 2.0)
    except module.Blocked:
        pass
    else:
        raise AssertionError("late durable report accepted")
    assert not path.exists()


def test_real_evidence_requires_empty_publisher_inventories(tmp_path):
    """Reject a runtime claim when any application publisher was observed."""
    rows = [{"timestamp": i, "receive_monotonic_ns": 10 + i} for i in range(1, 4)]
    evidence = {"status_samples": [{**row, "arming_state": 1} for row in rows],
                "timesync_samples": rows, "identity_verified": True, "isolated_loopback": True,
                "modules_verified": True, "cleanup_complete": True,
                "child_returncodes": {"agent": -15, "px4": -15, "observer": 0},
                "returncodes_before_cleanup": {"agent": None, "px4": None, "observer": 0},
                "elapsed_seconds": 1.0, "output_bytes": 0, "runtime_errors": [],
                "application_publishers": {"before": [], "during": [], "end": []},
                "zero_application_tx": True,
                "observer_provenance": _good_provenance(module.runtime_plan()),
                "provenance": {"hashes": module.runtime_plan()["pins"],
                               "commits": module.runtime_plan()["source_commits"],
                               "aliases": {name: "px4" for name in module.runtime_plan()["aliases"]}},
                "launches": {name: {"command": [], "environment": {}, "cwd": "/tmp"}
                             for name in ("agent", "px4", "observer")},
                "child_output": {name: "" for name in ("agent", "px4", "observer")}}
    assert module.validate_rx_evidence(evidence)
    evidence["application_publishers"]["during"] = [{"name": "/bad", "types": ["Bad"]}]
    assert not module.validate_rx_evidence(evidence)


def test_runtime_evidence_rejects_wrong_identity_values(tmp_path):
    """Reject altered artifact hashes, source commits, and resolved alias targets."""
    plan = module.runtime_plan()
    rows = [{"timestamp": i, "receive_monotonic_ns": 10 + i} for i in range(1, 4)]
    base = {"status_samples": [{**row, "arming_state": 1} for row in rows],
            "timesync_samples": rows, "identity_verified": True, "isolated_loopback": True,
            "modules_verified": True, "cleanup_complete": True,
            "child_returncodes": {"agent": -15, "px4": -15, "observer": 0},
            "returncodes_before_cleanup": {"agent": None, "px4": None, "observer": 0},
            "elapsed_seconds": 1.0, "output_bytes": 0, "runtime_errors": [],
            "application_publishers": {"before": [], "during": [], "end": []},
            "zero_application_tx": True,
            "observer_provenance": _good_provenance(plan),
            "provenance": {"hashes": copy.deepcopy(plan["pins"]),
                           "commits": copy.deepcopy(plan["source_commits"]),
                           "aliases": {name: "px4" for name in plan["aliases"]}},
            "launches": {name: {"command": [], "environment": {}, "cwd": "/tmp"}
                         for name in ("agent", "px4", "observer")},
            "child_output": {name: "" for name in ("agent", "px4", "observer")}}
    assert module.validate_rx_evidence(base)
    for group in ("hashes", "commits", "aliases"):
        bad = copy.deepcopy(base)
        first = next(iter(bad["provenance"][group]))
        bad["provenance"][group][first] = "wrong"
        assert not module.validate_rx_evidence(bad)


def test_direct_inside_runtime_is_rejected_before_network_change(tmp_path, monkeypatch):
    """Reject a host invocation before preflight or any namespace network command."""
    monkeypatch.setattr(module.os, "getpid", lambda: 42)
    monkeypatch.setattr(module, "preflight", lambda *args: (_ for _ in ()).throw(AssertionError()))
    assert module._inside_runtime(module.runtime_plan(tmp_path), tmp_path) == 3


def test_atomic_report_rejects_expired_shared_deadline(tmp_path):
    """Include JSON serialization and durable report creation in deadline acceptance."""
    path = tmp_path / "late.json"
    try:
        module._atomic_report(path, {"status": "PASS"}, module.time.monotonic() - 1)
    except module.Blocked:
        pass
    else:
        raise AssertionError("expired report deadline accepted")
    assert not path.exists()
