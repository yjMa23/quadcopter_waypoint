#!/usr/bin/env python3
"""Qualify a bounded, isolated, receive-only PX4 native DDS smoke."""
from __future__ import annotations

import argparse
import hashlib
import inspect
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


def _receive_native_samples(wait_set, subscriptions, msg_types, deadline, *, clock,
                            receive_clock) -> dict:
    """Receive up to three native status and timesync samples before a deadline."""
    keys = ("status_samples", "timesync_samples")
    samples = {key: [] for key in keys}
    while clock() < deadline and not all(len(samples[key]) >= 3 for key in keys):
        wait_set.clear_entities()
        for subscription in subscriptions:
            wait_set.add_subscription(subscription)
        timeout_ns = min(100000000, max(0, int((deadline - clock()) * 1000000000)))
        wait_set.wait(timeout_ns)
        ready = wait_set.get_ready_entities("subscription")
        for index, (subscription, msg_type, key) in enumerate(
                zip(subscriptions, msg_types, keys)):
            if subscription.pointer not in ready or len(samples[key]) >= 3:
                continue
            taken = subscription.take_message(msg_type, False)
            if taken is None:
                continue
            message, _ = taken
            row = {"timestamp": int(message.timestamp),
                   "receive_monotonic_ns": receive_clock()}
            if index == 0:
                row["arming_state"] = int(message.arming_state)
            samples[key].append(row)
    return samples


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
    profile = Path(__file__).resolve().parents[2] / "configs/landing_v2/px4_native_dds_loopback_unicast_v1.xml"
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
        "runtime_target": str(native / "native_dds_rx_loopback_unicast_v2"),
        "discovery_profile_path": str(profile),
        "discovery_profile_sha256": "d09bd4428809e55d60bc4a0b8aeb5ab147eff7845c66c21c40d8f4410c31eb0d",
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


def discovery_profile_manifest(plan: Mapping) -> dict[str, str]:
    """Validate and return the reviewed ROS discovery profile path and digest."""
    path = Path(plan["discovery_profile_path"]).absolute()
    actual = _safe_hash(path)
    expected = plan["discovery_profile_sha256"]
    if not isinstance(expected, str) or actual != expected:
        raise Blocked("discovery profile digest mismatch")
    return {"path": str(path), "sha256": actual}


def bind_ros_discovery_environment(plan: Mapping, environment: Mapping[str, str]) -> dict[str, str]:
    """Return a copied ROS-child environment bound to the reviewed profile."""
    manifest = discovery_profile_manifest(plan)
    bound = dict(environment)
    bound["FASTRTPS_DEFAULT_PROFILES_FILE"] = manifest["path"]
    bound["ROS_LOCALHOST_ONLY"] = "0"
    return bound


def capture_discovery_snapshot(node, graph_api, *, clock_ns):
    """Capture one bounded publisher-graph snapshot for the two RX topics."""
    def field(value, name):
        """Read a required field from either a native mapping or binding object."""
        if isinstance(value, dict):
            if name not in value:
                raise ValueError("missing endpoint field")
            return value[name]
        if not hasattr(value, name):
            raise ValueError("missing endpoint attribute")
        return getattr(value, name)

    def integer(value):
        """Normalize an integer or binding enum without accepting booleans."""
        value = getattr(value, "value", value)
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("invalid integer field")
        return value

    def endpoint(value):
        """Normalize one graph endpoint without inventing unavailable metadata."""
        qos = field(value, "qos_profile")
        gid = field(value, "endpoint_gid")
        if isinstance(gid, bytes):
            gid = list(gid)
        else:
            gid = list(gid)
        return {
            "node_name": field(value, "node_name"),
            "node_namespace": field(value, "node_namespace"),
            "topic_type": field(value, "topic_type"),
            "endpoint_type": integer(field(value, "endpoint_type")),
            "endpoint_gid": [integer(item) for item in gid],
            "qos": {name: integer(field(qos, name))
                    for name in ("reliability", "durability", "history", "depth")},
        }

    topics = {"status": "/fmu/out/vehicle_status_v1",
              "timesync": "/fmu/out/timesync_status"}
    snapshot = {"monotonic_ns": clock_ns(), "topics": {}}
    with node:
        for key, ros_topic in topics.items():
            dds_topic = "rt" + ros_topic
            graph_count = node.get_count_publishers(ros_topic)
            ros_rows = graph_api.rclpy_get_publishers_info_by_topic(node, ros_topic, False)
            dds_rows = graph_api.rclpy_get_publishers_info_by_topic(node, dds_topic, True)
            snapshot["topics"][key] = {
                "ros_topic": ros_topic, "dds_topic": dds_topic,
                "graph_discovered_publishers": graph_count,
                "ros_endpoint_count": len(ros_rows), "dds_endpoint_count": len(dds_rows),
                "ros_endpoints": [endpoint(row) for row in ros_rows[:4]],
                "dds_endpoints": [endpoint(row) for row in dds_rows[:4]],
                "truncated": len(ros_rows) > 4 or len(dds_rows) > 4,
            }
    return snapshot


def preflight(plan: Mapping, deadline: float | None = None) -> dict:
    """Perform only read-only owner checks; never create a target or launch native code."""
    deadline = deadline if deadline is not None else time.monotonic() + WALL_SECONDS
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
    if not errors:
        try:
            environment = _sourced_ros_environment(plan, deadline)
            provenance = _run_import_observation(plan, environment, deadline)
            observed["observer_provenance"] = provenance
            if not validate_native_observer_provenance(plan, provenance):
                errors.append("observer provenance mismatch")
        except (Blocked, OSError, subprocess.SubprocessError, ValueError) as exc:
            errors.append(f"observer import blocked: {exc}")
    observed["runtime_target_exists"] = Path(plan["runtime_target"]).exists()
    return {"status": "PASS" if not errors else "BLOCKED", "runtime": "NOT_RUN",
            "errors": errors, "observed": observed, "plan": dict(plan)}


def namespace_command(plan: Mapping, output: Path | None = None,
                      deadline: float | None = None) -> list[str]:
    """Build the single required network/PID-isolated owner command."""
    output = Path(output or plan["runtime_target"]).absolute()
    command = ["bwrap", "--unshare-net", "--unshare-pid", "--as-pid-1", "--die-with-parent",
            "--ro-bind", "/", "/", "--proc", "/proc", "--dev", "/dev",
            "--tmpfs", "/tmp", "--tmpfs", "/dev/shm", "--bind", str(output), str(output),
            "--", sys.executable, "-B", str(Path(__file__).absolute()),
            "--inside-runtime", "--output", str(output)]
    if deadline is not None:
        command.extend(["--absolute-deadline", repr(deadline)])
    return command


def supervise_children(specs: Sequence[tuple[str, Sequence[str], Mapping[str, str], Path]],
                       timeout: float, max_output: int = MAX_OUTPUT,
                       expected_early: frozenset[str] = frozenset(),
                       completion_child: str | None = None) -> dict:
    """Stream and reap real children under one deadline and one output ceiling."""
    started, output, errors = time.monotonic(), bytearray(), []
    cleanup_reserve = min(.5, timeout / 2)
    deadline = started + timeout - cleanup_reserve
    cleanup_deadline = started + timeout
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
        term_deadline = min(cleanup_deadline, time.monotonic() + cleanup_reserve / 2)
        for process in children.values():
            try:
                process.wait(timeout=max(0, term_deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        for name, process in children.items():
            if process.poll() is None:
                trace.append({"child": name, "signal": "KILL"})
                try:
                    process.wait(timeout=max(0, cleanup_deadline - time.monotonic()))
                except subprocess.TimeoutExpired:
                    errors.append(f"cleanup incomplete: {name}")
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


def validate_observer_provenance(plan: Mapping, observed: Mapping) -> bool:
    """Validate every frozen phase039 Python and loaded-library provenance fact."""
    paths = plan["paths"]
    expected = {
        "rclpy_path": "/opt/ros/humble/local/lib/python3.10/dist-packages/rclpy/__init__.py",
        "px4_msgs_path": str(Path(paths["python_typesupport"]).parent / "__init__.py"),
        "typesupport_path": paths["python_typesupport"],
        "typesupport_sha256": plan["pins"]["python_typesupport"],
        "rmw": "rmw_fastrtps_cpp",
        "vehicle_status_version": 1,
        "disarmed_constant": 1,
        "timesync_version": None,
        "status_typesupport_loaded": True,
        "timesync_typesupport_loaded": True,
        "loaded_middleware_paths": ["/opt/ros/humble/lib/libfastrtps.so.2.6.11",
                                    "/opt/ros/humble/lib/libfastcdr.so.1.0.29"],
    }
    observed = dict(observed)
    if "typesupport_module" in observed and observed.pop("typesupport_module") != "_px4_msgs_support":
        return False
    if set(observed) != set(expected):
        return False
    for key, value in expected.items():
        actual = observed[key]
        if key in ("vehicle_status_version", "disarmed_constant") and not _strict_int(actual):
            return False
        if actual != value or type(actual) is not type(value):
            return False
    return True


def validate_native_observer_provenance(plan: Mapping, observed: Mapping) -> bool:
    """Validate the complete phase040 owner-observed Humble import provenance."""
    paths = plan["paths"]
    expected = {
        "typesupport_module": "_px4_msgs_support",
        "rclpy_path": "/opt/ros/humble/local/lib/python3.10/dist-packages/rclpy/__init__.py",
        "px4_msgs_path": str(Path(paths["python_typesupport"]).parent / "__init__.py"),
        "typesupport_path": paths["python_typesupport"],
        "typesupport_sha256": plan["pins"]["python_typesupport"],
        "rmw": "rmw_fastrtps_cpp",
        "vehicle_status_version": 1,
        "disarmed_constant": 1,
        "timesync_version": None,
        "status_typesupport_loaded": True,
        "timesync_typesupport_loaded": True,
        "loaded_middleware_paths": ["/opt/ros/humble/lib/libfastcdr.so.1.0.29",
                                    "/opt/ros/humble/lib/libfastrtps.so.2.6.11"],
    }
    if not isinstance(observed, Mapping) or set(observed) != set(expected):
        return False
    for key, value in expected.items():
        actual = observed[key]
        if key in ("vehicle_status_version", "disarmed_constant") and not _strict_int(actual):
            return False
        if type(actual) is not type(value) or actual != value:
            return False
    return True


def _sourced_ros_environment(plan: Mapping, deadline: float) -> dict[str, str]:
    """Source pinned ROS setups from a minimal environment and return an allowlist."""
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise Blocked("shared deadline exhausted before environment setup")
    command = f'source "{plan["paths"]["ros_setup"]}" && source "{plan["paths"]["overlay_setup"]}" && env -0'
    clean = {"HOME": "/tmp", "PATH": "/usr/bin:/bin", "LC_ALL": "C"}
    result = subprocess.run(["/bin/bash", "--noprofile", "--norc", "-c", command],
                            env=clean, capture_output=True, timeout=remaining, check=False)
    if result.returncode != 0 or len(result.stdout) > MAX_OUTPUT:
        raise Blocked("unable to source bounded ROS environment")
    sourced = dict(item.split("=", 1) for item in result.stdout.decode().split("\0") if "=" in item)
    allowed = {"HOME", "PATH", "LC_ALL", "LANG", "PYTHONPATH", "LD_LIBRARY_PATH",
               "AMENT_PREFIX_PATH", "COLCON_PREFIX_PATH", "CMAKE_PREFIX_PATH",
               "ROS_DISTRO", "ROS_VERSION", "ROS_PYTHON_VERSION", "ROS_LOCALHOST_ONLY"}
    environment = {key: value for key, value in sourced.items() if key in allowed}
    agent_roots = {str(Path(plan["paths"][key]).parent) for key in
                   ("agent_library", "fastdds_library", "fastcdr_library")}
    for key in ("LD_LIBRARY_PATH", "PYTHONPATH", "PATH"):
        environment[key] = ":".join(part for part in environment.get(key, "").split(":")
                                    if part and all(not part.startswith(root) for root in agent_roots))
    environment.update({"ROS_DOMAIN_ID": str(plan["domain_id"]),
                        "RMW_IMPLEMENTATION": "rmw_fastrtps_cpp"})
    return bind_ros_discovery_environment(plan, environment)


def _import_observation_program() -> str:
    """Return the reusable import-only provenance probe; it never initializes rclpy."""
    return '''import hashlib, json, pathlib
import rclpy, px4_msgs
from rclpy.impl.implementation_singleton import rclpy_implementation
from rosidl_generator_py import import_type_support
from px4_msgs.msg import VehicleStatus, TimesyncStatus
support=import_type_support('px4_msgs')
VehicleStatus.__class__.__import_type_support__()
TimesyncStatus.__class__.__import_type_support__()
maps=pathlib.Path('/proc/self/maps').read_text()
loaded=sorted({line.split()[-1] for line in maps.splitlines() if line.endswith(('libfastrtps.so.2.6.11','libfastcdr.so.1.0.29'))})
p=pathlib.Path(support.__file__).resolve()
out={'typesupport_module':support.__name__,'rclpy_path':str(pathlib.Path(rclpy.__file__).resolve()),'px4_msgs_path':str(pathlib.Path(px4_msgs.__file__).resolve()),'typesupport_path':str(p),'typesupport_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'rmw':rclpy_implementation.rclpy_get_rmw_implementation_identifier(),'vehicle_status_version':VehicleStatus.MESSAGE_VERSION,'disarmed_constant':VehicleStatus.ARMING_STATE_DISARMED,'timesync_version':getattr(TimesyncStatus,'MESSAGE_VERSION',None),'status_typesupport_loaded':VehicleStatus.__class__._TYPE_SUPPORT is not None,'timesync_typesupport_loaded':TimesyncStatus.__class__._TYPE_SUPPORT is not None,'loaded_middleware_paths':loaded}
print(json.dumps(out,sort_keys=True))'''


def _run_import_observation(plan: Mapping, environment: Mapping[str, str], deadline: float) -> dict:
    """Run the shared no-node import probe within the caller's absolute deadline."""
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise Blocked("shared deadline exhausted before import observation")
    result = subprocess.run([sys.executable, "-B", "-c", _import_observation_program()],
                            env=dict(environment), text=True, capture_output=True,
                            timeout=remaining, check=False)
    if result.returncode != 0 or len(result.stdout) + len(result.stderr) > MAX_OUTPUT:
        raise Blocked("canonical import observation failed")
    return json.loads(result.stdout)


def validate_rx_evidence(evidence: Mapping) -> bool:
    """Validate authentic phase038 RX evidence without filling missing observations."""
    try:
        if any(evidence.get(k) is not True for k in
               ("identity_verified", "isolated_loopback", "modules_verified", "cleanup_complete")):
            return False
        real_runtime = "returncodes_before_cleanup" in evidence
        if real_runtime:
            inventories = evidence.get("application_publishers")
            if (not isinstance(inventories, dict) or set(inventories) != {"before", "during", "end"} or
                    any(value != [] for value in inventories.values()) or
                    evidence.get("zero_application_tx") is not True):
                return False
            if not validate_observer_provenance(runtime_plan(), evidence.get("observer_provenance", {})):
                return False
        elif not _strict_int(evidence.get("tx_count")) or evidence["tx_count"] != 0:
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
            expected = runtime_plan()
            if (provenance.get("hashes") != expected["pins"] or
                    provenance.get("commits") != expected["source_commits"] or
                    provenance.get("aliases") != {name: "px4" for name in expected["aliases"]}):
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


def validate_native_rx_evidence(evidence: Mapping) -> bool:
    """Validate only complete phase040 low-level native RX evidence."""
    required = {
        "schema_version", "status_samples", "timesync_samples", "observer_provenance",
        "application_publishers", "zero_application_tx", "identity_verified",
        "isolated_loopback", "modules_verified", "cleanup_complete", "reaped",
        "child_returncodes", "returncodes_before_cleanup", "elapsed_seconds",
        "output_bytes", "runtime_errors", "namespace", "termination_trace",
        "provenance", "launches", "child_output",
    }
    try:
        if not isinstance(evidence, Mapping) or set(evidence) != required:
            return False
        if evidence["schema_version"] != 2 or not _strict_int(evidence["schema_version"]):
            return False
        if any(evidence[key] is not True for key in
               ("identity_verified", "isolated_loopback", "modules_verified",
                "cleanup_complete", "reaped", "zero_application_tx")):
            return False
        inventories = evidence["application_publishers"]
        if (not isinstance(inventories, dict) or set(inventories) != {"before", "during", "end"} or
                any(rows != [] for rows in inventories.values())):
            return False
        if not validate_native_observer_provenance(runtime_plan(), evidence["observer_provenance"]):
            return False
        elapsed = evidence["elapsed_seconds"]
        if (isinstance(elapsed, bool) or not isinstance(elapsed, (int, float)) or
                not math.isfinite(elapsed) or not 0 <= elapsed <= WALL_SECONDS):
            return False
        if (not _strict_int(evidence["output_bytes"]) or
                not 0 <= evidence["output_bytes"] <= MAX_OUTPUT or evidence["runtime_errors"] != []):
            return False
        serialized_size = len(json.dumps(evidence, sort_keys=True, allow_nan=False).encode("utf-8"))
        if evidence["output_bytes"] + serialized_size > MAX_OUTPUT:
            return False
        if evidence["returncodes_before_cleanup"] != {"agent": None, "px4": None, "observer": 0}:
            return False
        codes = evidence["child_returncodes"]
        if codes.get("observer") != 0 or codes.get("agent") not in (0, -15) or codes.get("px4") not in (0, -15):
            return False
        expected = runtime_plan()
        provenance = evidence["provenance"]
        if (set(provenance) != {"hashes", "commits", "aliases", "observer_provenance",
                                "runtime_target_exists"} or
                provenance.get("hashes") != expected["pins"] or
                provenance.get("commits") != expected["source_commits"] or
                provenance.get("aliases") != {name: "px4" for name in expected["aliases"]} or
                provenance.get("runtime_target_exists") is not True or
                not validate_native_observer_provenance(expected, provenance.get("observer_provenance", {}))):
            return False
        namespace = evidence["namespace"]
        if (not isinstance(namespace, dict) or set(namespace) != {"addresses", "routes"} or
                not _validate_loopback_namespace(namespace["addresses"], namespace["routes"])):
            return False
        if not isinstance(evidence["termination_trace"], list):
            return False
        launches, outputs = evidence["launches"], evidence["child_output"]
        if set(launches) != {"agent", "px4", "observer"} or set(outputs) != set(launches):
            return False
        for row in launches.values():
            if (not isinstance(row.get("command"), list) or not isinstance(row.get("environment"), dict) or
                    not isinstance(row.get("cwd"), str)):
                return False
            if any(key.upper().endswith(("TOKEN", "SECRET", "PASSWORD")) or "AGENT" in key.upper()
                   for key in row["environment"]):
                return False
        for stream in ("status_samples", "timesync_samples"):
            samples = evidence[stream]
            if not isinstance(samples, list) or len(samples) < 3:
                return False
            for field in ("timestamp", "receive_monotonic_ns"):
                values = [sample.get(field) for sample in samples]
                if (not all(_strict_int(value) and value > 0 for value in values) or
                        any(right <= left for left, right in zip(values, values[1:]))):
                    return False
        return all(_strict_int(row.get("arming_state")) and row["arming_state"] == 1
                   for row in evidence["status_samples"])
    except (KeyError, TypeError):
        return False


def validate_discovery_diagnostics(value: object) -> bool:
    """Validate the fixed profile and exactly two bounded graph snapshots."""
    def integer(item: object, minimum: int = 0) -> bool:
        """Accept only genuine integers at or above the requested lower bound."""
        return not isinstance(item, bool) and isinstance(item, int) and item >= minimum

    def endpoint(item: object) -> bool:
        """Validate one normalized endpoint against fixed string, GID, and QoS bounds."""
        if not isinstance(item, dict) or set(item) != {
                "node_name", "node_namespace", "topic_type", "endpoint_type", "endpoint_gid", "qos"}:
            return False
        if (not isinstance(item["node_name"], str) or len(item["node_name"]) > 128 or
                not isinstance(item["node_namespace"], str) or len(item["node_namespace"]) > 128 or
                not isinstance(item["topic_type"], str) or len(item["topic_type"]) > 256 or
                not integer(item["endpoint_type"])):
            return False
        gid = item["endpoint_gid"]
        if (not isinstance(gid, list) or len(gid) > 24 or
                any(not integer(byte) or byte > 255 for byte in gid)):
            return False
        qos = item["qos"]
        return (isinstance(qos, dict) and set(qos) == {"reliability", "durability", "history", "depth"} and
                all(integer(qos[key]) for key in qos))

    try:
        if not isinstance(value, dict) or set(value) != {"profile", "snapshots"}:
            return False
        if value["profile"] != discovery_profile_manifest(runtime_plan()):
            return False
        if len(json.dumps(value, sort_keys=True, allow_nan=False).encode("utf-8")) > 32768:
            return False
        snapshots = value["snapshots"]
        if not isinstance(snapshots, list) or len(snapshots) != 2:
            return False
        previous = 0
        topics = {"status": "/fmu/out/vehicle_status_v1",
                  "timesync": "/fmu/out/timesync_status"}
        row_keys = {"ros_topic", "dds_topic", "graph_discovered_publishers",
                    "ros_endpoint_count", "dds_endpoint_count", "ros_endpoints",
                    "dds_endpoints", "truncated"}
        for snapshot in snapshots:
            if not isinstance(snapshot, dict) or set(snapshot) != {"monotonic_ns", "topics"}:
                return False
            stamp = snapshot["monotonic_ns"]
            if not integer(stamp, 1) or stamp <= previous:
                return False
            previous = stamp
            if not isinstance(snapshot["topics"], dict) or set(snapshot["topics"]) != set(topics):
                return False
            for key, ros_topic in topics.items():
                row = snapshot["topics"][key]
                if not isinstance(row, dict) or set(row) != row_keys:
                    return False
                if row["ros_topic"] != ros_topic or row["dds_topic"] != "rt" + ros_topic:
                    return False
                if any(not integer(row[name]) for name in
                       ("graph_discovered_publishers", "ros_endpoint_count", "dds_endpoint_count")):
                    return False
                ros_rows, dds_rows = row["ros_endpoints"], row["dds_endpoints"]
                if (not isinstance(ros_rows, list) or not isinstance(dds_rows, list) or
                        len(ros_rows) != min(row["ros_endpoint_count"], 4) or
                        len(dds_rows) != min(row["dds_endpoint_count"], 4) or
                        any(not endpoint(item) for item in ros_rows + dds_rows)):
                    return False
                truncated = row["ros_endpoint_count"] > 4 or row["dds_endpoint_count"] > 4
                if not isinstance(row["truncated"], bool) or row["truncated"] is not truncated:
                    return False
        return True
    except (KeyError, TypeError, ValueError, OSError, Blocked):
        return False


def validate_discovery_rx_evidence(evidence: Mapping) -> bool:
    """Validate discovery extension, then delegate unchanged native RX gates."""
    try:
        if not isinstance(evidence, Mapping):
            return False
        diagnostics = evidence["discovery_diagnostics"]
        if not validate_discovery_diagnostics(diagnostics):
            return False
        environment = evidence["launches"]["observer"]["environment"]
        profile = diagnostics["profile"]
        if (environment.get("FASTRTPS_DEFAULT_PROFILES_FILE") != profile["path"] or
                environment.get("ROS_LOCALHOST_ONLY") != "0"):
            return False
        output_bytes = evidence["output_bytes"]
        if (not _strict_int(output_bytes) or output_bytes < 0 or
                output_bytes + len(json.dumps(evidence, sort_keys=True, allow_nan=False).encode("utf-8")) > MAX_OUTPUT):
            return False
        native = dict(evidence)
        del native["discovery_diagnostics"]
        return validate_native_rx_evidence(native)
    except (KeyError, TypeError, ValueError):
        return False


def _read_json_bounded(path: Path, max_bytes: int) -> tuple[object, int]:
    """Read one JSON file within the remaining cumulative byte budget."""
    if max_bytes < 0:
        raise Blocked("cumulative output limit exceeded")
    with path.open("rb") as stream:
        raw = stream.read(max_bytes + 1)
        if len(raw) > max_bytes or stream.read(1):
            raise Blocked("cumulative output limit exceeded")
    try:
        return json.loads(raw), len(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise Blocked("invalid bounded JSON evidence") from exc


def _atomic_report(path: Path, report: Mapping, deadline: float | None = None,
                   max_bytes: int = MAX_OUTPUT) -> int:
    """Create a size-bounded atomic report and return its serialized byte count."""
    if path.exists():
        raise Blocked(f"report already exists: {path}")
    raw = (json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    if len(raw) > max_bytes:
        raise Blocked("cumulative output limit exceeded")
    if deadline is not None and time.monotonic() >= deadline:
        raise Blocked("shared deadline exhausted before report write")
    temporary = path.with_name(path.name + ".tmp")
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        os.write(fd, raw); os.fsync(fd)
    finally:
        os.close(fd)
    if deadline is not None and time.monotonic() >= deadline:
        temporary.unlink()
        raise Blocked("shared deadline exhausted during report write")
    os.link(temporary, path); temporary.unlink()
    if deadline is not None and time.monotonic() > deadline:
        # A late qualified report must never remain as durable acceptance evidence.
        path.unlink(missing_ok=True)
        raise Blocked("shared deadline exceeded by report write")
    return len(raw)


def execute_owner(plan: Mapping) -> dict:
    """Provision an exclusive mode-0700 target and run exactly one isolated supervisor."""
    started = time.monotonic()
    deadline = started + WALL_SECONDS
    checked = preflight(plan, deadline)
    if checked["status"] != "PASS":
        return checked
    if deadline - time.monotonic() <= 2:
        return {**checked, "status": "BLOCKED",
                "errors": [*checked["errors"], "shared deadline exhausted before namespace launch"]}
    target = Path(plan["runtime_target"])
    target.mkdir(mode=0o700, parents=False, exist_ok=False)
    supervised = supervise_children(
        [("namespace", namespace_command(plan, target, deadline),
          {"HOME": str(target), "PATH": "/usr/bin:/bin", "LC_ALL": "C"}, Path.cwd())],
        max(.1, deadline - time.monotonic() - 2), expected_early=frozenset({"namespace"}))
    inside_path = target / "inside_report.json"
    inside, inside_bytes = None, 0
    if inside_path.is_file():
        try:
            inside, inside_bytes = _read_json_bounded(
                inside_path, MAX_OUTPUT - supervised["output_bytes"])
        except Blocked as exc:
            supervised["errors"].append(str(exc))
    outer_elapsed = time.monotonic() - started
    qualified = (supervised["errors"] == [] and time.monotonic() < deadline and
                 supervised["cleanup_complete"] and supervised["reaped"] and
                 supervised["child_returncodes"].get("namespace") == 0 and
                 isinstance(inside, dict) and validate_discovery_rx_evidence(inside))
    report = {"status": "RX_ONLY_QUALIFIED" if qualified else "BLOCKED",
              "runtime": "EXECUTED", "plan": dict(plan), "inside_evidence": inside,
              "preflight_observations": checked["observed"],
              "namespace_command": namespace_command(plan, target, deadline),
              "namespace_returncode": supervised["child_returncodes"].get("namespace"),
              "namespace_returncode_before_cleanup": supervised["returncodes_before_cleanup"].get("namespace"),
              "namespace_output": supervised["output"].decode("utf-8", errors="backslashreplace"),
              "output_bytes": supervised["output_bytes"],
              "elapsed_seconds": outer_elapsed,
              "runtime_errors": supervised["errors"],
              "cleanup_complete": supervised["cleanup_complete"] and supervised["reaped"],
              "termination_trace": supervised["termination_trace"]}
    try:
        _atomic_report(target / "raw_report.json", report, deadline,
                       MAX_OUTPUT - supervised["output_bytes"] - inside_bytes)
    except Blocked:
        report["status"] = "BLOCKED"
        report["cleanup_complete"] = False
    return report


def _observer_program(plan: Mapping, evidence_path: Path) -> str:
    """Return a low-level Humble subscriber with no implicit publisher creation."""
    receiver_source = inspect.getsource(_receive_native_samples).strip()
    discovery_source = inspect.getsource(capture_discovery_snapshot).strip()
    return f'''import hashlib, json, pathlib, time
{receiver_source}
{discovery_source}
import rclpy, px4_msgs
from rclpy.context import Context
from rclpy.impl.implementation_singleton import rclpy_implementation
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rosidl_generator_py import import_type_support
from px4_msgs.msg import VehicleStatus, TimesyncStatus
support=import_type_support('px4_msgs')
VehicleStatus.__class__.__import_type_support__(); TimesyncStatus.__class__.__import_type_support__()
p=pathlib.Path(support.__file__).resolve()
maps=pathlib.Path('/proc/self/maps').read_text()
loaded=sorted({{line.split()[-1] for line in maps.splitlines() if line.endswith(('libfastrtps.so.2.6.11','libfastcdr.so.1.0.29'))}})
provenance={{'typesupport_module':support.__name__,'rclpy_path':str(pathlib.Path(rclpy.__file__).resolve()),'px4_msgs_path':str(pathlib.Path(px4_msgs.__file__).resolve()),'typesupport_path':str(p),'typesupport_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'rmw':rclpy_implementation.rclpy_get_rmw_implementation_identifier(),'vehicle_status_version':VehicleStatus.MESSAGE_VERSION,'disarmed_constant':VehicleStatus.ARMING_STATE_DISARMED,'timesync_version':getattr(TimesyncStatus,'MESSAGE_VERSION',None),'status_typesupport_loaded':VehicleStatus.__class__._TYPE_SUPPORT is not None,'timesync_typesupport_loaded':TimesyncStatus.__class__._TYPE_SUPPORT is not None,'loaded_middleware_paths':loaded}}
out={{"status_samples":[],"timesync_samples":[],"observer_provenance":provenance,"application_publishers":{{}}}}
context=Context(); context.init(args=[],domain_id={plan["domain_id"]})
node=rclpy_implementation.Node("phase040_rx_only","/",context.handle,[],False,False)
def publishers():
    rows=rclpy_implementation.rclpy_get_publisher_names_and_types_by_node(node,False,"phase040_rx_only","/")
    return [{{'name':name,'types':types}} for name,types in rows]
q=QoSProfile(depth=10,reliability=ReliabilityPolicy.BEST_EFFORT)
wait_set=None; subs=[]
try:
    out['application_publishers']['before']=publishers()
    subs=[rclpy_implementation.Subscription(node,VehicleStatus,{plan["topics"]["status"]!r},q.get_c_qos_profile()),rclpy_implementation.Subscription(node,TimesyncStatus,{plan["topics"]["timesync"]!r},q.get_c_qos_profile())]
    wait_set=rclpy_implementation.WaitSet(2,0,0,0,0,0,context.handle)
    snapshots=[capture_discovery_snapshot(node,rclpy_implementation,clock_ns=time.monotonic_ns)]
    out['application_publishers']['during']=publishers()
    deadline=time.monotonic()+25
    out.update(_receive_native_samples(wait_set,subs,(VehicleStatus,TimesyncStatus),deadline,clock=time.monotonic,receive_clock=time.monotonic_ns))
    out['application_publishers']['end']=publishers()
    snapshots.append(capture_discovery_snapshot(node,rclpy_implementation,clock_ns=time.monotonic_ns))
    out['discovery_diagnostics']={{'profile':{discovery_profile_manifest(plan)!r},'snapshots':snapshots}}
finally:
    # Native handles are released in dependency order before context shutdown.
    wait_set=None
    for sub in subs: sub.destroy_when_not_in_use()
    subs.clear(); node.destroy_when_not_in_use(); node=None
    context.shutdown()
out['zero_application_tx']=all(not rows for rows in out['application_publishers'].values())
raw=json.dumps(out,sort_keys=True).encode('utf-8')
if len(raw) > {MAX_OUTPUT}: raise SystemExit(3)
pathlib.Path({str(evidence_path)!r}).write_bytes(raw)
raise SystemExit(0 if all(len(out[k])>=3 for k in ("status_samples","timesync_samples")) else 2)
'''


def _validate_loopback_namespace(address_rows: object, route_rows: object) -> bool:
    """Require one UP loopback interface, both loopback families, and no default route."""
    if not isinstance(address_rows, list) or len(address_rows) != 1 or not isinstance(route_rows, list):
        return False
    row = address_rows[0]
    if row.get("ifname") != "lo" or "UP" not in row.get("flags", []):
        return False
    addresses = {(item.get("family"), item.get("local"), item.get("prefixlen"))
                 for item in row.get("addr_info", [])}
    return (("inet", "127.0.0.1", 8) in addresses and
            ("inet6", "::1", 128) in addresses and
            not any(route.get("dst") == "default" for route in route_rows))


def _inside_runtime(plan: Mapping, output: Path, absolute_deadline: float | None = None) -> int:
    """Run the three native children after proving a loopback-only namespace."""
    started = time.monotonic()
    deadline = absolute_deadline if absolute_deadline is not None else started + WALL_SECONDS
    try:
        contained = (os.getpid() == 1 and
                     os.stat("/proc/self/ns/net").st_ino == os.stat("/proc/1/ns/net").st_ino)
    except OSError:
        contained = False
    if not contained:
        return 3
    identity = preflight(plan, deadline - 4)
    if identity["status"] != "PASS":
        return 5
    def bounded_ip(argv, text=False):
        """Run one namespace inspection command within the shared deadline."""
        remaining = min(3, deadline - time.monotonic())
        if remaining <= 0:
            raise Blocked("shared deadline exhausted during namespace setup")
        return subprocess.run(argv, text=text, capture_output=True, timeout=remaining, check=False)
    try:
        addresses = bounded_ip(["ip", "-j", "address"], text=True)
        routes = bounded_ip(["ip", "-j", "route"], text=True)
    except (Blocked, subprocess.SubprocessError):
        return 3
    errors = []
    try:
        address_rows, route_rows = json.loads(addresses.stdout), json.loads(routes.stdout)
        isolated = (addresses.returncode == routes.returncode == 0 and
                    _validate_loopback_namespace(address_rows, route_rows))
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
    try:
        ros_env = _sourced_ros_environment(plan, deadline - 4)
    except (Blocked, OSError, subprocess.SubprocessError):
        return 5
    ros_env["HOME"] = str(output)
    px4_env = {**base_env, "PATH": str(Path(paths["px4_elf"]).parent) + ":/usr/bin:/bin"}
    observer_path = output / "observer.json"
    specs = [
        ("agent", [paths["agent_executable"], *plan["agent_args"]], agent_env, output),
        ("px4", [paths["px4_elf"], "-d", "-w", str(work), "-s", str(startup), paths["px4_rootfs"]], px4_env, work),
        ("observer", [sys.executable, "-B", "-c", _observer_program(plan, observer_path)], ros_env, output),
    ]
    supervised = supervise_children(specs, max(.1, deadline - time.monotonic() - 2),
                                    completion_child="observer")
    observer_bytes = 0
    if observer_path.is_file():
        try:
            observed, observer_bytes = _read_json_bounded(
                observer_path, MAX_OUTPUT - supervised["output_bytes"])
        except Blocked as exc:
            errors.append(str(exc))
            observed = {"status_samples": [], "timesync_samples": []}
    else:
        observed = {"status_samples": [], "timesync_samples": []}
    modules_verified = validate_native_observer_provenance(plan, observed.get("observer_provenance", {}))
    evidence = {**observed, "schema_version": 2, "identity_verified": identity["status"] == "PASS",
                "isolated_loopback": isolated, "modules_verified": modules_verified,
                "cleanup_complete": supervised["cleanup_complete"] and supervised["reaped"],
                "reaped": supervised["reaped"],
                "child_returncodes": supervised["child_returncodes"],
                "returncodes_before_cleanup": supervised["returncodes_before_cleanup"],
                "elapsed_seconds": time.monotonic() - started,
                "output_bytes": supervised["output_bytes"],
                "runtime_errors": errors + supervised["errors"],
                "namespace": {"addresses": address_rows, "routes": route_rows},
                "termination_trace": supervised["termination_trace"],
                "provenance": identity["observed"],
                "launches": {name: {"command": list(argv), "environment": dict(env),
                                     "cwd": str(cwd)}
                             for name, argv, env, cwd in specs},
                "child_output": {name: raw.decode("utf-8", errors="backslashreplace")
                                 for name, raw in supervised["child_output"].items()}}
    accepted = validate_discovery_rx_evidence(evidence) and time.monotonic() < deadline
    try:
        _atomic_report(output / "inside_report.json", evidence, deadline,
                       MAX_OUTPUT - supervised["output_bytes"] - observer_bytes)
    except Blocked:
        return 4
    return 0 if accepted and time.monotonic() <= deadline else 4


def main(argv: Sequence[str] | None = None) -> int:
    """Default to read-only preflight; require explicit owner execution selection."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--inside-runtime", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--absolute-deadline", type=float, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    plan = runtime_plan()
    if args.inside_runtime:
        if args.output is None:
            return 2
        return _inside_runtime(plan, args.output, args.absolute_deadline)
    result = execute_owner(plan) if args.execute else preflight(plan)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0 if result["status"] in ("PASS", "RX_ONLY_QUALIFIED") else 1


if __name__ == "__main__":
    raise SystemExit(main())
