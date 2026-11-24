#!/usr/bin/env python3
"""Qualify a bounded, isolated, receive-only PX4 native DDS smoke."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import selectors
import signal
import stat
import subprocess
import sys
import time
from typing import Mapping, Sequence

OWNER = Path("/home/wlsea1/.devspace/worktrees/quadcopter_waypoint-3cc8ef01")
WALL_SECONDS = 45
MAX_OUTPUT = 262144
FINAL_METHOD = "NOT_COMPLETE"


class Blocked(RuntimeError):
    """Represent a fail-closed preflight or runtime result."""


def runtime_plan(owner: Path = OWNER) -> dict:
    """Return the deterministic phase038 contract for an owner checkout."""
    owner = Path(owner).absolute()
    native = owner / ".dual_ai_runtime/rl_campaign/native_builds"
    px4 = native / "px4_sih_v1/PX4-Autopilot/build/px4_sitl_default"
    agent = native / "xrce_agent_v1"
    msgs = native / "px4_msgs_v1"
    install = msgs / "install/px4_msgs"
    pylib = install / "local/lib/python3.10/dist-packages/px4_msgs"
    paths = {
        "px4_source": str(native / "px4_sih_v1/PX4-Autopilot"),
        "px4_elf": str(px4 / "bin/px4"),
        "px4_rootfs": str(px4 / "etc"),
        "dds_topics_generated": str(px4 / "src/modules/uxrce_dds_client/dds_topics.h"),
        "dds_utilities": str(native / "px4_sih_v1/PX4-Autopilot/src/modules/uxrce_dds_client/utilities.hpp"),
        "px4_main": str(native / "px4_sih_v1/PX4-Autopilot/platforms/posix/src/px4/common/main.cpp"),
        "agent_source": str(agent / "source"),
        "agent_executable": str(agent / "agent_fastdds214_native/install/bin/MicroXRCEAgent"),
        "agent_library": str(agent / "agent_fastdds214_native/install/lib/libmicroxrcedds_agent.so.2.4.3"),
        "fastcdr_library": str(agent / "fastcdr2/install/lib/libfastcdr.so.2.2.0"),
        "fastdds_library": str(agent / "fastdds214_native/install/lib/libfastrtps.so.2.14.5"),
        "build_report": str(agent / "agent_fastdds214_native/native_build_report.json"),
        "msgs_source": str(msgs / "src/px4_msgs"),
        "px4_msgs_typesupport": str(install / "lib/libpx4_msgs__rosidl_typesupport_fastrtps_c.so"),
        "generator_py": str(install / "lib/libpx4_msgs__rosidl_generator_py.so"),
        "python_typesupport": str(pylib / "px4_msgs_s__rosidl_typesupport_c.cpython-310-x86_64-linux-gnu.so"),
        "python_fastrtps": str(pylib / "px4_msgs_s__rosidl_typesupport_fastrtps_c.cpython-310-x86_64-linux-gnu.so"),
        "ros_setup": "/opt/ros/humble/setup.bash",
        "overlay_setup": str(msgs / "install/local_setup.bash"),
    }
    return {
        "schema_version": 1, "goal": "PX4_NATIVE_DDS_RX_ONLY_QUALIFICATION_V1",
        "owner": str(owner), "domain_id": 37, "udp_port": 20235,
        "wall_seconds": WALL_SECONDS, "max_output_bytes": MAX_OUTPUT,
        "max_tx_messages": 0,
        "topics": {"status": "/fmu/out/vehicle_status_v1", "timesync": "/fmu/out/timesync_status"},
        "startup_lines": ["set -e", "px4-param set UXRCE_DDS_DOM_ID 37",
                          "px4-param set UXRCE_DDS_KEY 1", "px4-commander start",
                          "px4-uxrce_dds_client start -t udp -h 127.0.0.1 -p 20235"],
        "agent_args": ["udp4", "-p", "20235", "-m", "dds"],
        "aliases": {name: str(px4 / "bin" / name) for name in
                    ("px4-param", "px4-commander", "px4-uxrce_dds_client", "px4-listener")},
        "paths": paths,
        "pins": {
            "px4_elf": "0e98b66c5727f0a75fbf61ca8bcb9db0e60705660950c0b716cb888d7c734ca5",
            "dds_topics_generated": "e5372f75bf6ba2fdad015af41ffb1b94e05de9d67195b53d07bd8ab7ff019d06",
            "agent_executable": "b030ae67d03ea2ef77c60e152c7f189f0eb5b6d00beaaf697b498bcc8f89f96d",
            "agent_library": "c4476e06f10099b7d313783cffabee9f7418c653e8e0572687be708e81d279b0",
            "fastcdr_library": "8b5233f181add5da2dd18641abee4f061377d01e78ca05d93706e67c54e6576b",
            "fastdds_library": "ab1bb3b64683482bc7c333699a7165fa90355c1cdbe0993789af29fd7662e19b",
            "build_report": "5a8acba61f71e4f046c3fdf0d9b6f030bad5c007a9b26e0f7389f12bc013e0cf",
            "px4_msgs_typesupport": "0f452a0458aa02d0c76c2c603761e253545de9e4d325d9031a7a328f1afc3d95",
            "generator_py": "f9c6de91f25e9cd51267f92f6a3dc993949c5a98486a4a52286e59c58a9a9016",
            "python_typesupport": "a0598a38c1611a3c088875fd724f9ff004e86cdc8068d078b1c9044a8ce58d42",
            "python_fastrtps": "0b64d3b4b7c47c07faf1aa19751f43d380bddead85cfcf67c88aabf5665ef029",
        },
        "source_commits": {"px4": "6ea3539157ca358c70a515878b77077af7d4611d",
                           "agent": "73622810d984349b80bbac0ef55fc0b694d62222",
                           "px4_msgs": "392e831c1f659429ca83902e66820d7094591410"},
        "runtime_target": str(native / "native_dds_rx_only_v1"),
        "research_budget": {"policy_inference": 0, "rl_episodes": 0,
                            "physics_samples": 0, "training": 0},
        "native_dds": "NOT_RUN", "final_method": FINAL_METHOD,
    }


def _safe_hash(path: Path) -> str:
    """Hash one regular, non-symlink, single-link file without following it."""
    fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise Blocked(f"unsafe artifact: {path}")
        digest = hashlib.sha256()
        while chunk := os.read(fd, 1024 * 1024):
            digest.update(chunk)
        return digest.hexdigest()
    finally:
        os.close(fd)


def preflight(plan: Mapping) -> dict:
    """Perform only read-only owner checks; never create a target or launch native code."""
    errors, observed = [], {"hashes": {}, "commits": {}, "aliases": {}}
    paths = {key: Path(value) for key, value in plan["paths"].items()}
    for key, expected in plan["pins"].items():
        try:
            actual = _safe_hash(paths[key])
            observed["hashes"][key] = actual
            if actual != expected:
                errors.append(f"hash mismatch: {key}")
        except (OSError, Blocked) as exc:
            errors.append(f"{key}: {exc}")
    for key in ("px4_elf", "agent_executable"):
        if not os.access(paths[key], os.X_OK):
            errors.append(f"not executable: {key}")
    for key, expected in plan["source_commits"].items():
        source = paths[{"px4": "px4_source", "agent": "agent_source", "px4_msgs": "msgs_source"}[key]]
        try:
            result = subprocess.run(["git", "--no-optional-locks", "rev-parse", "HEAD"], cwd=source,
                                    text=True, capture_output=True, timeout=5, check=False)
            actual = result.stdout.strip() if result.returncode == 0 else None
        except (OSError, subprocess.SubprocessError):
            actual = None
        observed["commits"][key] = actual
        if actual != expected:
            errors.append(f"source commit mismatch: {key}")
    for name, raw in plan["aliases"].items():
        path = Path(raw)
        try:
            target = os.readlink(path)
            observed["aliases"][name] = target
            if Path(target).name != "px4":
                errors.append(f"alias does not resolve to px4: {name}")
        except OSError as exc:
            errors.append(f"alias invalid: {name}: {exc}")
    try:
        header = paths["dds_topics_generated"].read_text(encoding="utf-8")
        utilities = paths["dds_utilities"].read_text(encoding="utf-8")
        if "/fmu/out/vehicle_status" not in header or "get_message_version" not in header:
            errors.append("generated base topic/version API missing")
        if '"_v%u"' not in utilities or "message_version != 0" not in utilities:
            errors.append("utilities version suffix behavior missing")
    except OSError as exc:
        errors.append(f"DDS source inspection failed: {exc}")
    rootfs = paths["px4_rootfs"]
    if rootfs.is_symlink() or not (rootfs / "init.d-posix/rcS").is_file():
        errors.append("PX4 rootfs invalid")
    try:
        main_source = paths["px4_main"].read_text(encoding="utf-8")
        if "<rootfs_directory>" not in main_source or "case 'w':" not in main_source:
            errors.append("PX4 positional rootfs/-w CLI contract missing")
    except OSError as exc:
        errors.append(f"PX4 CLI source inspection failed: {exc}")
    if not paths["ros_setup"].is_file() or not paths["overlay_setup"].is_file():
        errors.append("ROS setup/overlay missing")
    observed["runtime_target_exists"] = Path(plan["runtime_target"]).exists()
    return {"status": "PASS" if not errors else "BLOCKED", "runtime": "NOT_RUN",
            "errors": errors, "observed": observed, "plan": dict(plan)}


def namespace_command(plan: Mapping, output: Path | None = None) -> list[str]:
    """Build the single required network/PID-isolated owner command."""
    output = Path(output or plan["runtime_target"]).absolute()
    return ["bwrap", "--unshare-net", "--unshare-pid", "--die-with-parent",
            "--ro-bind", "/", "/", "--proc", "/proc", "--dev", "/dev",
            "--tmpfs", "/tmp", "--tmpfs", "/dev/shm", "--bind", str(output), str(output),
            "--", sys.executable, "-B", str(Path(__file__).absolute()),
            "--inside-runtime", "--output", str(output)]


def supervise_children(specs: Sequence[tuple[str, Sequence[str], Mapping[str, str], Path]],
                       timeout: float, max_output: int = MAX_OUTPUT,
                       expected_early: frozenset[str] = frozenset(),
                       completion_child: str | None = None) -> dict:
    """Stream and reap real children under one deadline and one output ceiling."""
    started, output, errors = time.monotonic(), bytearray(), []
    child_output: dict[str, bytearray] = {}
    children, streams, trace = {}, {}, []
    selector = selectors.DefaultSelector()
    try:
        for name, argv, env, cwd in specs:
            process = subprocess.Popen(list(argv), cwd=cwd, env=dict(env), stdin=subprocess.DEVNULL,
                                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       start_new_session=True, bufsize=0)
            children[name] = process
            child_output[name] = bytearray()
            assert process.stdout is not None
            os.set_blocking(process.stdout.fileno(), False)
            selector.register(process.stdout, selectors.EVENT_READ, name)
            streams[name] = process.stdout
        deadline = started + timeout
        while selector.get_map() or any(p.poll() is None for p in children.values()):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                errors.append("timeout")
                break
            for key, _ in selector.select(min(.05, remaining)):
                chunk = os.read(key.fd, min(65536, max_output + 1 - len(output)))
                if chunk:
                    output.extend(chunk)
                    child_output[key.data].extend(chunk)
                    if len(output) > max_output:
                        errors.append("output limit exceeded")
                        break
                else:
                    selector.unregister(key.fileobj)
            if errors:
                break
            polled = {name: process.poll() for name, process in children.items()}
            if completion_child and polled[completion_child] is not None:
                if polled[completion_child] != 0:
                    errors.append(f"completion child failed: {completion_child}")
                for name, returncode in polled.items():
                    if name != completion_child and returncode is not None:
                        errors.append(f"unexpected early exit: {name}")
                break
            for name, process in children.items():
                if polled[name] is not None and name not in expected_early and selector.get_map():
                    errors.append(f"unexpected early exit: {name}")
                    break
            if errors:
                break
        returncodes_before_cleanup = {name: process.poll() for name, process in children.items()}
    except (OSError, subprocess.SubprocessError) as exc:
        errors.append(f"supervision error: {exc}")
        returncodes_before_cleanup = {name: process.poll() for name, process in children.items()}
    finally:
        selector.close()
        for name, process in children.items():
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGTERM); trace.append({"child": name, "signal": "TERM"})
                except ProcessLookupError:
                    pass
        cleanup_deadline = min(started + timeout, time.monotonic() + .5)
        for process in children.values():
            try:
                process.wait(timeout=max(0, cleanup_deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        for name, process in children.items():
            if process.poll() is None:
                process.wait()
                trace.append({"child": name, "signal": "KILL"})
            if process.stdout:
                process.stdout.close()
    return {"errors": errors, "output": bytes(output),
            "child_output": {name: bytes(raw) for name, raw in child_output.items()},
            "output_bytes": len(output),
            "elapsed_seconds": time.monotonic() - started,
            "returncodes_before_cleanup": returncodes_before_cleanup,
            "child_returncodes": {name: process.returncode for name, process in children.items()},
            "termination_trace": trace,
            "cleanup_complete": all(process.poll() is not None for process in children.values()),
            "reaped": all(process.returncode is not None for process in children.values())}


def _strict_int(value: object) -> bool:
    """Accept JSON integers while rejecting booleans."""
    return isinstance(value, int) and not isinstance(value, bool)


def validate_rx_evidence(evidence: Mapping) -> bool:
    """Validate authentic phase038 RX evidence without filling missing observations."""
    try:
        if any(evidence.get(k) is not True for k in
               ("identity_verified", "isolated_loopback", "modules_verified", "cleanup_complete")):
            return False
        if not _strict_int(evidence.get("tx_count")) or evidence["tx_count"] != 0:
            return False
        elapsed = evidence.get("elapsed_seconds")
        if isinstance(elapsed, bool) or not isinstance(elapsed, (int, float)) or not math.isfinite(elapsed):
            return False
        if elapsed < 0 or elapsed > WALL_SECONDS:
            return False
        size = evidence.get("output_bytes")
        if not _strict_int(size) or not 0 <= size <= MAX_OUTPUT or evidence.get("runtime_errors") != []:
            return False
        codes = evidence.get("child_returncodes", {})
        if codes.get("observer") != 0 or codes.get("agent") not in (0, -15) or codes.get("px4") not in (0, -15):
            return False
        before = evidence.get("returncodes_before_cleanup")
        if before is not None and before != {"agent": None, "px4": None, "observer": 0}:
            return False
        if before is not None:
            # Runtime reports must retain audit material; the optional branch keeps the
            # original frozen schema sample valid while making owner evidence stricter.
            provenance = evidence.get("provenance", {})
            launches = evidence.get("launches", {})
            outputs = evidence.get("child_output", {})
            if (set(provenance.get("hashes", {})) != set(runtime_plan()["pins"]) or
                    set(provenance.get("commits", {})) != set(runtime_plan()["source_commits"]) or
                    set(provenance.get("aliases", {})) != set(runtime_plan()["aliases"])):
                return False
            if set(launches) != {"agent", "px4", "observer"} or set(outputs) != set(launches):
                return False
            if not all(isinstance(row.get("command"), list) and
                       isinstance(row.get("environment"), dict) and
                       isinstance(row.get("cwd"), str) for row in launches.values()):
                return False
        for stream in ("status_samples", "timesync_samples"):
            samples = evidence.get(stream)
            if not isinstance(samples, list) or len(samples) < 3:
                return False
            for field in ("timestamp", "receive_monotonic_ns"):
                values = [row.get(field) for row in samples]
                if not all(_strict_int(value) and value > 0 for value in values):
                    return False
                if any(right <= left for left, right in zip(values, values[1:])):
                    return False
        return all(_strict_int(row.get("arming_state")) and row["arming_state"] == 1
                   for row in evidence["status_samples"])
    except (KeyError, TypeError):
        return False


def _atomic_report(path: Path, report: Mapping) -> None:
    """Create a finite JSON report atomically while refusing every overwrite."""
    if path.exists():
        raise Blocked(f"report already exists: {path}")
    raw = (json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    temporary = path.with_name(path.name + ".tmp")
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        os.write(fd, raw); os.fsync(fd)
    finally:
        os.close(fd)
    os.link(temporary, path); temporary.unlink()


def execute_owner(plan: Mapping) -> dict:
    """Provision an exclusive mode-0700 target and run exactly one isolated supervisor."""
    checked = preflight(plan)
    if checked["status"] != "PASS":
        return checked
    target = Path(plan["runtime_target"])
    target.mkdir(mode=0o700, parents=False, exist_ok=False)
    supervised = supervise_children(
        [("namespace", namespace_command(plan, target), dict(os.environ), Path.cwd())],
        WALL_SECONDS, expected_early=frozenset({"namespace"}))
    inside_path = target / "inside_report.json"
    inside = json.loads(inside_path.read_text(encoding="utf-8")) if inside_path.is_file() else None
    qualified = (supervised["errors"] == [] and
                 supervised["child_returncodes"].get("namespace") == 0 and
                 isinstance(inside, dict) and validate_rx_evidence(inside))
    report = {"status": "RX_ONLY_QUALIFIED" if qualified else "BLOCKED",
              "runtime": "EXECUTED", "plan": dict(plan), "inside_evidence": inside,
              "preflight_observations": checked["observed"],
              "namespace_command": namespace_command(plan, target),
              "namespace_returncode": supervised["child_returncodes"].get("namespace"),
              "namespace_returncode_before_cleanup": supervised["returncodes_before_cleanup"].get("namespace"),
              "namespace_output": supervised["output"].decode("utf-8", errors="backslashreplace"),
              "output_bytes": supervised["output_bytes"],
              "runtime_errors": supervised["errors"],
              "cleanup_complete": supervised["cleanup_complete"] and supervised["reaped"],
              "termination_trace": supervised["termination_trace"]}
    _atomic_report(target / "raw_report.json", report)
    return report


def _observer_program(plan: Mapping, evidence_path: Path) -> str:
    """Return the fixed native ROS subscriber program used inside containment."""
    return f'''import importlib, json, pathlib, time
import rclpy
from px4_msgs.msg import VehicleStatus, TimesyncStatus
out={{"status_samples":[],"timesync_samples":[],"module_paths":{{}}}}
for name in ("rclpy", "px4_msgs", "px4_msgs._px4_msgs_s"):
    mod=importlib.import_module(name); out["module_paths"][name]=str(pathlib.Path(mod.__file__).resolve())
rclpy.init(); node=rclpy.create_node("phase038_rx_only")
q=rclpy.qos.QoSProfile(depth=10, reliability=rclpy.qos.ReliabilityPolicy.BEST_EFFORT)
def status(msg):
    out["status_samples"].append({{"timestamp":int(msg.timestamp),"receive_monotonic_ns":time.monotonic_ns(),"arming_state":int(msg.arming_state)}})
def timesync(msg):
    out["timesync_samples"].append({{"timestamp":int(msg.timestamp),"receive_monotonic_ns":time.monotonic_ns()}})
subs=[node.create_subscription(VehicleStatus,{plan["topics"]["status"]!r},status,q),node.create_subscription(TimesyncStatus,{plan["topics"]["timesync"]!r},timesync,q)]
deadline=time.monotonic()+25
while time.monotonic()<deadline and not all(len(out[k])>=3 for k in ("status_samples","timesync_samples")):
    rclpy.spin_once(node,timeout_sec=.1)
node.destroy_node(); rclpy.shutdown()
pathlib.Path({str(evidence_path)!r}).write_text(json.dumps(out,sort_keys=True),encoding="utf-8")
raise SystemExit(0 if all(len(out[k])>=3 for k in ("status_samples","timesync_samples")) else 2)
'''


def _inside_runtime(plan: Mapping, output: Path) -> int:
    """Run the three native children after proving a loopback-only namespace."""
    started = time.monotonic()
    identity = preflight(plan)
    if identity["status"] != "PASS":
        return 5
    link = subprocess.run(["ip", "link", "set", "lo", "up"], capture_output=True, check=False)
    addresses = subprocess.run(["ip", "-j", "address"], text=True, capture_output=True, check=False)
    routes = subprocess.run(["ip", "-j", "route"], text=True, capture_output=True, check=False)
    errors = []
    try:
        address_rows, route_rows = json.loads(addresses.stdout), json.loads(routes.stdout)
        isolated = (link.returncode == addresses.returncode == routes.returncode == 0 and
                    {row["ifname"] for row in address_rows} <= {"lo"} and
                    not any(row.get("dst") == "default" for row in route_rows))
    except (json.JSONDecodeError, KeyError, TypeError):
        isolated = False
    if not isolated:
        return 3
    startup = output / "phase038_startup.px4"
    startup.write_text("\n".join(plan["startup_lines"]) + "\n", encoding="ascii")
    work = output / "px4_work"; work.mkdir(mode=0o700)
    paths = plan["paths"]
    agent_lib = str(Path(paths["agent_library"]).parent) + ":" + str(Path(paths["fastdds_library"]).parent) + ":" + str(Path(paths["fastcdr_library"]).parent)
    base_env = {"PATH": "/usr/bin:/bin", "HOME": str(output), "LC_ALL": "C"}
    agent_env = {**base_env, "LD_LIBRARY_PATH": agent_lib}
    ros_lib = "/opt/ros/humble/lib:/opt/ros/humble/lib/x86_64-linux-gnu:" + str(Path(paths["px4_msgs_typesupport"]).parent)
    ros_python = "/opt/ros/humble/local/lib/python3.10/dist-packages:" + str(Path(paths["python_typesupport"]).parent.parent)
    ros_env = {**base_env, "ROS_DOMAIN_ID": "37", "RMW_IMPLEMENTATION": "rmw_fastrtps_cpp",
               "LD_LIBRARY_PATH": ros_lib, "PYTHONPATH": ros_python}
    px4_env = {**base_env, "PATH": str(Path(paths["px4_elf"]).parent) + ":/usr/bin:/bin"}
    observer_path = output / "observer.json"
    specs = [
        ("agent", [paths["agent_executable"], *plan["agent_args"]], agent_env, output),
        ("px4", [paths["px4_elf"], "-w", str(work), "-s", str(startup), paths["px4_rootfs"]], px4_env, work),
        ("observer", [sys.executable, "-B", "-c", _observer_program(plan, observer_path)], ros_env, output),
    ]
    supervised = supervise_children(specs, max(.1, 42 - (time.monotonic() - started)),
                                    completion_child="observer")
    if observer_path.is_file():
        observed = json.loads(observer_path.read_text(encoding="utf-8"))
    else:
        observed = {"status_samples": [], "timesync_samples": [], "module_paths": {}}
    module_values = list(observed["module_paths"].values())
    modules_verified = (len(module_values) == 3 and
                        all(str(Path(value)).startswith(("/opt/ros/humble/", str(Path(paths["python_typesupport"]).parents[1])))
                            for value in module_values) and
                        all(str(Path(paths["agent_library"]).parent) not in value for value in module_values))
    evidence = {**observed, "identity_verified": identity["status"] == "PASS",
                "isolated_loopback": isolated, "modules_verified": modules_verified,
                "cleanup_complete": supervised["cleanup_complete"] and supervised["reaped"],
                "child_returncodes": supervised["child_returncodes"],
                "returncodes_before_cleanup": supervised["returncodes_before_cleanup"],
                "elapsed_seconds": time.monotonic() - started,
                "output_bytes": supervised["output_bytes"], "tx_count": 0,
                "runtime_errors": errors + supervised["errors"],
                "namespace": {"addresses": address_rows, "routes": route_rows},
                "termination_trace": supervised["termination_trace"],
                "provenance": identity["observed"],
                "launches": {name: {"command": list(argv), "environment": dict(env),
                                     "cwd": str(cwd)}
                             for name, argv, env, cwd in specs},
                "child_output": {name: raw.decode("utf-8", errors="backslashreplace")
                                 for name, raw in supervised["child_output"].items()}}
    _atomic_report(output / "inside_report.json", evidence)
    return 0 if validate_rx_evidence(evidence) else 4


def main(argv: Sequence[str] | None = None) -> int:
    """Default to read-only preflight; require explicit owner execution selection."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--inside-runtime", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    plan = runtime_plan()
    if args.inside_runtime:
        if args.output is None:
            return 2
        return _inside_runtime(plan, args.output)
    result = execute_owner(plan) if args.execute else preflight(plan)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0 if result["status"] in ("PASS", "RX_ONLY_QUALIFIED") else 1


if __name__ == "__main__":
    raise SystemExit(main())
