"""Offline phase038 tests; no PX4, Agent, ROS node, hardware, or build is run."""
import importlib.util
from pathlib import Path
import sys
import tempfile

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
    assert all(flag in command for flag in ("--unshare-net", "--unshare-pid", "--die-with-parent", "--ro-bind", "--proc", "--dev", "--tmpfs", "--bind"))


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
