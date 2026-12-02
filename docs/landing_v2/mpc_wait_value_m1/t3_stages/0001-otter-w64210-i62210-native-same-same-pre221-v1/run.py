#!/usr/bin/env python3
"""Run or independently check the registered Otter 089 SAME/SAME prefix."""
from contextlib import ExitStack
from copy import deepcopy
from datetime import datetime
from hashlib import sha256
import fcntl
import importlib.util
import json
import math
import os
from pathlib import Path
import posixpath
import platform
import re
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import time
from zoneinfo import ZoneInfo

ROOT = Path("/home/wlsea1/.local/state/t3-rl-deployment")
STAGE = ROOT / "campaign/stages/0001"
REGISTRATION_SHA = "2d87a3af81c2575bb15784f4dac7b3426639fd9389e5fe6b7c7236c3a3977ad5"
KEY = "otter-w64210-i62210-native-same-same-pre221-v1"
GOAL = "RL_MPC_COMMIT_WAIT_VALUE_V1"
BASE = "678e44175cc479129eeaf76a7d8a9925fd7f7319"
TREE = "96f49228f8685d0a24731fe0683fc80a8d626c27"
STOP = 221
TICKS = range(1, STOP, 5)
LIMITS = {"command": 221, "physics": 223, "solver": 44}
EXPECTED = dict(tick=221, solver_requested=44, handoff_tick=211, sdk_steps=223,
                absolute_deadline_tick=1000, minimum_dwell_s=1.0,
                plant_prefix_sha256="dada803deaa855ccb25d2e3e3a8b6c80ca8e1d37106e8b0d7d06a21b2e275314",
                solver_transcript_sha256="37921f9182772862aa695e84af17a1ce6f548271b8e85a895e0f8d7118a5e3d6")
CLI = ["--headless", "--device", "cpu", "--num-envs", "1", "--profile", "otter_source_v1",
       "--state-source", "sensor_emulated", "--seed", "62210", "--video"]
MODULES = {
    "_runtime": "scripts/landing/_runtime.py",
    "_isaaclab_launcher": "scripts/rl_games/_isaaclab_launcher.py",
    "mpc_wait_value_adapter": "scripts/landing/mpc_wait_value_adapter.py",
    "mpc_wait_value_approach": "scripts/landing/mpc_wait_value_approach.py",
    "mpc_wait_value_terminal_diagnostic": "scripts/landing/mpc_wait_value_terminal_diagnostic.py",
    "mpc_wait_value_qualification_owner": "scripts/landing/mpc_wait_value_qualification_owner.py",
    "native_solve_budget_v1": "scripts/landing/native_solve_budget_v1.py",
    **{f"quadcopter_waypoint.landing_v2.{name}":
       f"source/quadcopter_waypoint/quadcopter_waypoint/landing_v2/{name.replace('.', '/')}.py"
       for name in ("mpc_wait_value.isaac_bridge", "vessel_deck_table", "supervisor", "evaluator")},
    **{f"quadcopter_waypoint.tasks.direct.ship_landing_v2.{name}":
       f"source/quadcopter_waypoint/quadcopter_waypoint/tasks/direct/ship_landing_v2/{name}.py"
       for name in ("env", "env_cfg")},
}
NATIVE_DT = 0.009999999776482582
ASSET_MANIFEST = ROOT / "evidence/isaac51-offline-assets/manifest.json"
ASSET_MANIFEST_SHA = "da2f2269929ee4366d9e70aeaa1e9eb5de8087b906fddcb6e8eb99820dba73a3"
ASSET_ROOT = ASSET_MANIFEST.parent / "content"
ROBOT_USD = "Isaac/Robots/Bitcraze/Crazyflie/cf2x.usd"
GRID_USD = "Isaac/Environments/Grid/default_environment.usd"
ASSET_ORIGIN = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1/"
PBR_SHA = "685a82c18b381f1cd29831490e4c356e61dbeac2d86803babc115cd6a4a845db"
UNOBSERVABLE = ["PhysX internal caches", "acados internal caches"]


class AdmissionError(RuntimeError):
    """Identify a failed identity or device admission."""


class BoundaryStop(Exception):
    """Exit the scheduler at a gated prefix boundary."""


def require(condition, message):
    """Stop on a missing or invalid invariant."""
    if not condition:
        raise ValueError(message)


def now():
    """Timestamp process evidence in Hong Kong time."""
    return datetime.now(ZoneInfo("Asia/Hong_Kong")).isoformat()


def canonical(value):
    """Encode finite JSON with exact Python scalar representations."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def read(path):
    """Read a JSON evidence document."""
    return json.loads(Path(path).read_bytes())


def rows(path):
    """Read consecutive raw JSONL records."""
    with Path(path).open("rb") as stream:
        return [json.loads(line) for line in stream]


def digest(path):
    """Hash an original file in bounded memory."""
    with Path(path).open("rb") as stream:
        return sha256_stream(stream)


def sha256_stream(stream):
    """Hash a binary stream without loading its entire content."""
    checksum = sha256()
    for chunk in iter(lambda: stream.read(1048576), b""):
        checksum.update(chunk)
    return checksum.hexdigest()


def append(stream, record):
    """Durably persist one raw record before its corresponding external event."""
    stream.write(canonical(record) + b"\n")
    stream.flush()
    os.fsync(stream.fileno())


def save(path, record):
    """Exclusively create and sync an evidence document and directory entry."""
    with Path(path).open("xb") as stream:
        append(stream, record)
    fd = os.open(Path(path).parent, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def command(argv, *, cwd=None, timeout=12):
    """Read a local process result without invoking a shell."""
    return subprocess.check_output(argv, cwd=cwd, text=True, timeout=timeout).strip()


def isaac_install(python):
    """Locate the archived installation without importing Kit."""
    return python.parents[1] / "lib/python3.11/site-packages/isaacsim"


def asset_files(python):
    """Check the script-bound original USD bytes and the installed MDL module."""
    checked_hash(ASSET_MANIFEST, ASSET_MANIFEST_SHA)
    index = read(ASSET_MANIFEST)
    require(index["source"] == ASSET_ORIGIN and index["kitMaterialModules"] == ["OmniPBR.mdl"]
            and index["physicsEpisodes"] == 0, "offline asset manifest identity")
    for name, record in index["artifacts"].items():
        path = ASSET_ROOT / name
        require(path.resolve(strict=True) == path and path.is_relative_to(ASSET_ROOT)
                and path.stat().st_size == record["bytes"] and record["url"] == ASSET_ORIGIN + name
                and record["matchingLocalCacheFiles"], f"local archive asset path or provenance {name}")
        checked_hash(path, record["sha256"])
    checked_hash(isaac_install(python) / "kit/mdl/core/Base/OmniPBR.mdl", PBR_SHA)
    return index["artifacts"]


def no_network():
    """Require the isolated worker network view."""
    # sysfs can expose the host's interface names through the read-only root mount.
    interfaces = [line.split(":", 1)[0].strip()
                  for line in Path("/proc/net/dev").read_text().splitlines()[2:]]
    require(interfaces == ["lo"], f"expected disconnected network namespace: {interfaces}")
    return os.readlink("/proc/self/ns/net")


def parse_usd(python):
    """Parse layers and resolve the entire USD file closure without importing a simulator."""
    from pxr import Ar, Sdf, UsdUtils
    namespace = no_network()
    files = asset_files(python)
    todo = [ROBOT_USD, GRID_USD]
    resolved = {}
    while todo:
        name = todo.pop()
        if name in resolved:
            continue
        path = ASSET_ROOT / name
        require(name in files and str(Ar.GetResolver().Resolve(str(path))) == str(path),
                f"unbound USD dependency {name}")
        refs = []
        if path.suffix in (".usd", ".usda", ".usdc"):
            layer = Sdf.Layer.FindOrOpen(str(path))
            require(layer is not None, f"cannot parse {name}")
            refs = sorted(set().union(*UsdUtils.ExtractExternalReferences(str(path))))
            require(refs == files[name]["references"], f"frozen USD references differ in {name}")
            for ref in refs:
                if ref != "OmniPBR.mdl":
                    child = posixpath.normpath(posixpath.join(posixpath.dirname(name), ref))
                    require(not ref.startswith("/") and "://" not in ref and child in files,
                            f"external dependency at {name}: {ref}")
                    todo.append(child)
        resolved[name] = dict(sha256=files[name]["sha256"], references=refs)
    require(resolved.keys() == files.keys(), "unreferenced asset entries")
    return dict(outcome="OFFLINE_USD_RESOLVED", network_namespace=namespace,
                manifest_sha256=ASSET_MANIFEST_SHA, files=resolved, mdl_sha256=PBR_SHA,
                episodes=0, updates=0, physics_steps=0)


def check_assets(python):
    """Run the installed OpenUSD parser as a zero-episode child in the same namespace."""
    no_network()
    libraries = list((isaac_install(python) / "extscache").glob("omni.usd.libs-*"))
    require(len(libraries) == 1, "archived OpenUSD installation")
    usd, = libraries
    py_lib = command([str(python), "-B", "-c",
                      "import sysconfig; print(sysconfig.get_config_var('LIBDIR'))"])
    env = {**os.environ, "PYTHONPATH": str(usd),
           "LD_LIBRARY_PATH": f"{usd}/bin:{usd}/bin/deps:{py_lib}"}
    probe = subprocess.run([str(python), "-B", str(Path(__file__).resolve()), "--usd-parser"],
                           env=env, capture_output=True, text=True, timeout=20)
    require(probe.returncode == 0, f"offline USD parser exit {probe.returncode}: {probe.stderr}")
    evidence = json.loads(probe.stdout)
    require(evidence["network_namespace"] == no_network()
            and evidence["outcome"] == "OFFLINE_USD_RESOLVED" and evidence["physics_steps"] == 0,
            "offline parser provenance")
    return dict(**evidence, exit=probe.returncode, stderr=probe.stderr)


def source_paths(repo):
    """Give the frozen source precedence over editable installations."""
    sys.path[:0] = [str(repo / name) for name in (
        "scripts/landing", "scripts/rl_games", "source/quadcopter_waypoint")]


def checked_hash(path, expected):
    """Require equality with a frozen byte digest."""
    require(digest(path) == expected, f"SHA-256 differs: {path}")


def load_reference(contract, repo):
    """Load the registered archive and the hash-bound comparator and witnesses."""
    reg = read(contract)
    plan = reg["plan"]
    for field, value in dict(kind="simulation", experimentKey=KEY, paths=[], maxEpisodes=2,
                             maxUpdates=0, wallSeconds=1200, trainEvidence=[]).items():
        require(plan[field] == value, f"plan field {field}")
    require(reg["base"] == BASE and reg["goal"] == GOAL, "base or goal differs")
    require(set(plan["inputs"]) == reg["inputs"].keys(), "registration inputs differ")
    for name, value in reg["inputs"].items():
        checked_hash(name, value)
    git = ["git", "-c", "safe.directory=" + str(repo), "-C", str(repo)]
    require(command([*git, "rev-parse", "HEAD", "HEAD^{tree}"]).splitlines() == [BASE, TREE]
            and not command([*git, "status", "--porcelain", "--untracked-files=all"]),
            "frozen project tree differs")

    boundary = ROOT / "ownership/contracts/capture-boundary-v1.json"
    snapshot = ROOT / "evidence/64210-exploration/snapshot.json"
    for path in (boundary, snapshot):
        checked_hash(path, reg["inputs"][str(path)])
    evidence = snapshot.parent
    index = read(snapshot)
    for name, value in index.items():
        path = evidence / name
        require(path.resolve().is_relative_to(evidence), f"snapshot path {name}")
        checked_hash(path, value)

    archive = Path(read(boundary)["native"])
    arch_reg = archive / "terminal_diagnostic_registration.json"
    source = read(arch_reg)
    run = archive / "terminal_diagnostic"
    for path in (arch_reg, archive / "stdout.log", run / "replay/prefix.jsonl",
                 run / "arrived_packets.jsonl", run / "responses.jsonl", run / "commands.jsonl",
                 run / "solvers.jsonl", run / "native_solves.jsonl"):
        checked_hash(path, reg["inputs"][str(path)])
    for key in ("trajectory", "initial_template", "model", "executable", "input_manifest",
                "source_manifest"):
        checked_hash(source[key], source["files"][source[key]])
    manifest = Path(source["input_manifest"])
    checked_hash(manifest, source["input_manifest_sha256"])
    for name, value in read(manifest)["files_sha256"].items():
        path = manifest.parent / name
        require(path.resolve().is_relative_to(manifest.parent), f"input manifest path {name}")
        checked_hash(path, value)
        require(source["files"][str(path)] == value, f"transfer registration hash {name}")
    frozen = evidence / "64210-native-prefix-v1"
    for line in (frozen / "SHA256SUMS").read_text().splitlines():
        value, name = line.split()
        checked_hash(frozen / name, value)
    prospective = read(frozen / "prospective-stage.json")
    require(prospective["git"] == BASE and prospective["wave"] == 64210
            and prospective["reset_seed"] == 62210
            and prospective["per_arm_max"] ==
            dict(native=223, commands=221, solves=44, ab_branches=0, training_updates=0)
            and prospective["clock"] == dict(physics_s=.01, planning_s=.05,
                                              stop_before_solver_tick=221,
                                              absolute_deadline_tick=1000, minimum_dwell_s=1.0),
            "prospective stage differs")

    exe = Path(source["executable"])
    static = exe.with_name("libmpc_089.a")
    numeric = evidence / "64210-tick221-init-v1"
    numeric_reg = read(numeric / "registration.json")
    native = [exe, *map(Path, source["libraries"]), static]
    require(len(native) == 6 and len({p.name for p in native}) == 6, "native dependency set")
    for path in native:
        value = reg["inputs"][str(path)]
        checked_hash(path, value)
        require(numeric_reg["files"][str(path)] == value
                and (path == static or source["files"][str(path)] == value), f"native identity {path}")
    require(str(static) in read(numeric / "build.json")["commands"][-1], "static build receipt")
    require("Build ID: d390c18d3a7e841d2552b896f2ca4fdd55bfbcd4"
            in command(["readelf", "-n", str(exe)]), "original ELF build ID")
    history = read(ROOT / "evidence/transfer-capture-v1/t3-workflow-final.json")
    require(history["run"]["result"]["delivery"]["commit"] == BASE
            and history["run"]["result"]["delivery"]["tree"] == TREE, "transfer source identity")

    source_paths(repo)
    import mpc_wait_value_approach
    require(Path(mpc_wait_value_approach.__file__).resolve() ==
            repo / MODULES["mpc_wait_value_approach"], "comparator approach source")
    spec = importlib.util.spec_from_file_location("sealed_prefix_gate", frozen / "prefix_gate.py")
    gate = importlib.util.module_from_spec(spec)
    saved_path = sys.path[:]
    try:
        spec.loader.exec_module(gate)
    finally:
        sys.path[:] = saved_path
    require(gate.REG == source and gate.ARCHIVE_RUN == run, "comparator archive binding")
    gate.CHECKOUT, gate.LANDING = repo, repo / "scripts/landing"
    gate.require(gate.STOP == STOP and gate.SEED == 62210, "sealed comparator clock")
    wire = gate.read_rows(numeric / "production.wire.jsonl")
    archive_receipt = gate.archive_self_check(wire)
    require(canonical(archive_receipt) == canonical(read(frozen / "archive-prefix-receipt.json")),
            "archival receipt recomputation differs")
    legacy_negatives = read(frozen / "comparator-self-check.json")
    require(legacy_negatives["identical"] is True
            and legacy_negatives["first_difference"] == [None, None, None]
            and canonical(legacy_negatives["left"]) == canonical(legacy_negatives["right"])
            and archive_receipt["comparison_negative_controls"] == 2,
            "sealed comparison fixture or archive negative controls differ")
    prefix, packets, replies = gate.load_prefix(run)
    archive_events = Reference(prefix, packets, replies, run)
    for name in archive_events.rng:
        path = run / "replay/rng" / (name + ".json")
        checked_hash(path, reg["inputs"][str(path)])
    verify_ledgers(run, source["budget"]["command_steps"], source["budget"]["native_solves"],
                   source["budget"]["solver_calls"], archive=True)
    return gate, source, archive_events, archive_receipt, native


def observe_request(reply):
    """Represent the complete request accepted by the original protocol."""
    return dict(op="observe", observation=reply["observation"], previous_control=reply["prior_control"])


def rng_payload(run, key):
    """Verify a persisted RNG payload and retain all original numeric values."""
    require(re.fullmatch(r"[0-9a-f]{64}", key) is not None, "invalid RNG key")
    raw = (run / "replay/rng" / (key + ".json")).read_bytes()
    value = json.loads(raw)
    require(sha256(raw).hexdigest() == key and canonical(value) == raw, "invalid RNG payload")
    require(set(value) == {"python", "numpy", "torch_cpu", "gym_env", "gym_action", "gym_observation"},
            "incomplete RNG streams")
    return value


class Reference:
    """Index the archive and compare only fields exported by the legacy boundary."""
    def __init__(self, prefix, packets, replies, run):
        """Create the event sequence independently of worker reports."""
        self.events = {}
        self.receipts = {}
        self.rng = {}
        for tick, row in enumerate(prefix):
            key = row["state"]["rng_state_sha256"]
            if key not in self.rng:
                self.rng[key] = rng_payload(run, key)
            self.receipts[tick] = row["receipt"]
            self.events[tick, "boundary"] = dict(
                rng=self.rng[key], state=row["state"], packet=None if tick == 0 else packets[tick-1])
        for tick, reply in zip(TICKS, replies, strict=True):
            self.events[tick, "request"] = observe_request(reply)
            self.events[tick, "response"] = reply

    def science(self, key):
        """Apply the single schema mapping when old state proves no unloading."""
        value = self.events[key]
        if key[1] == "boundary" and key[0]:
            record = value["packet"]["record"]
            if "capture_owned_next" not in record:
                require(type(record["supervisor_state"]) is int and record["supervisor_state"] < 2
                        and record["capture_owned"] is False and record["applied_terminal"] is False,
                        f"archive cannot establish pre-unloading at tick {key[0]}")
                value = deepcopy(value)
                value["packet"]["record"]["capture_owned_next"] = False
        return value


MISSING = object()


def first_difference(left, right, path=""):
    """Locate the first unequal raw value with a JSON pointer and exact scalar types."""
    if type(left) is type(right):
        if isinstance(left, dict):
            for key in sorted(left.keys() | right.keys()):
                segment = key.replace("~", "~0").replace("/", "~1")
                difference = first_difference(left.get(key, MISSING), right.get(key, MISSING),
                                              f"{path}/{segment}")
                if difference:
                    return difference
            return None
        if isinstance(left, list) and len(left) == len(right):
            for index, (a, b) in enumerate(zip(left, right, strict=True)):
                difference = first_difference(a, b, f"{path}/{index}")
                if difference:
                    return difference
            return None
        if left is MISSING or canonical(left) == canonical(right):
            return None
    return dict(field=path or "/", expected=None if left is MISSING else left,
                actual=None if right is MISSING else right,
                expected_present=left is not MISSING, actual_present=right is not MISSING)


def event_keys():
    """Yield mandatory reset, state, request, response and final reservation-entry events."""
    yield 0, "boundary"
    for tick in range(1, STOP + 1):
        yield tick, "boundary"
        if tick in TICKS:
            yield tick, "request"
            yield tick, "response"
    yield STOP, "pre_reserve"


def diagnostic_stop(event):
    """Use scheduler priority for native terminal flags at an observed boundary."""
    if event["kind"] == "boundary" and event["tick"]:
        record = event["science"]["packet"]["record"]
        for name, reason in (("fatal", "INDEPENDENT_FATAL"),
                             ("evaluator_failure", "INDEPENDENT_EVALUATOR_FAILURE"),
                             ("control_abort", "CONTROL_ABORT"),
                             ("evaluator_success", "PROXY_EVALUATOR_SUCCESS")):
            if record[name]:
                return reason
        if record["capture_owned_next"]:
            return ("UNEXPECTED_PRE_HANDOFF_SUPPORT" if record["ownership"] == "APPROACH"
                    else "EARLY_CAPTURE_AUTHORITY")
    if event["kind"] == "response" and event["tick"] >= 201:
        reply = event["science"]
        if reply["ownership_before"] == "DIAGNOSTIC_NATIVE" and reply["validated_u0"] is None:
            return "INVALID_NATIVE_RESULT"
    return None


def divergence(reference, key, event, left):
    """Compare archive fields and then compare the complete left and right stage fields."""
    if key[1] != "pre_reserve":
        diff = first_difference(reference.science(key), event["science"])
        if diff:
            return dict(reference="archive", **diff)
    if left is not None:
        payload = {name: event[name] for name in ("science", "hidden") if name in event}
        expected = {name: left[name] for name in payload}
        diff = first_difference(expected, payload, "")
        if diff:
            return dict(reference="left", **diff)
    return None


def negative_controls(reference, live=None):
    """Check the live comparator using copies only, with an explicit hidden-state fixture."""
    cases = []
    for key, field, change in (
            ((221, "boundary"), "/state/queued", lambda x: x["state"].update(queued=[])),
            ((216, "response"), "/response/raw_status", lambda x: x["response"].update(raw_status=4))):
        science = deepcopy(reference.science(key))
        change(science)
        diff = divergence(reference, key, dict(science=science), None)
        require(diff and diff["field"] == field, f"negative control {field}")
        cases.append(dict(tick=key[0], event=key[1], field=field))
    key = (110, "boundary")
    left = (live[key] if live is not None else
            dict(science=reference.science(key), hidden=dict(evaluator=dict(support_s=[0.0]))))
    right = deepcopy(left)
    right["hidden"]["evaluator"]["support_s"][0] += 0.01
    diff = divergence(reference, key, right, left)
    require(diff and diff["reference"] == "left" and diff["field"] == "/hidden/evaluator/support_s/0",
            "intermediate hidden negative control")
    cases.append(dict(tick=key[0], event=key[1], field=diff["field"], fixture=live is None))
    return cases


def verify_ledgers(run, commands, physics, solves, *, archive=False, tick=STOP, solved=None):
    """Reconcile every ordered reservation and completion with the fixed native grid."""
    solver_ticks = [*TICKS, STOP] if archive else list(TICKS)[:solves if solved is None else solved]
    require(0 <= tick <= STOP and len(solver_ticks) <= solves, "ledger counts exceed frozen limits")
    for operation, file, limit, ticks in (("command", "commands.jsonl", commands, range(tick)),
                                          ("solver", "solvers.jsonl", solves, solver_ticks)):
        expected = [dict(event="reserve", operation=operation, count=i, limit=limit, tick=tick)
                    for i, tick in enumerate(ticks, 1)]
        require(canonical(rows(run / file)) == canonical(expected), f"{file} sequence or cap")
    native = rows(run / "native_solves.jsonl")
    require(tick + 2 <= physics and len(native) == 2 * (tick + 2), "native ledger length")
    for i in range(1, tick + 3):
        reserve, complete = native[2*i-2:2*i]
        dt = reserve["dt"]
        require(type(dt) is float and dt == NATIVE_DT
                and canonical(reserve) == canonical(dict(event="reserve", reserved=i,
                    completed=i-1, limit=physics, dt=dt))
                and canonical(complete) == canonical(dict(event="complete", reserved=i,
                    completed=i, limit=physics, dt=dt)), f"native reservation/completion {i}")


def vulkan_devices():
    """Read Vulkan physical-device properties without an Isaac launch or a logical device."""
    import ctypes as c

    class AppInfo(c.Structure):
        _fields_ = [("sType", c.c_uint32), ("pNext", c.c_void_p),
                    ("application", c.c_char_p), ("application_version", c.c_uint32),
                    ("engine", c.c_char_p), ("engine_version", c.c_uint32),
                    ("api_version", c.c_uint32)]

    class CreateInfo(c.Structure):
        _fields_ = [("sType", c.c_uint32), ("pNext", c.c_void_p), ("flags", c.c_uint32),
                    ("application", c.POINTER(AppInfo)), ("layer_count", c.c_uint32),
                    ("layers", c.c_void_p), ("extension_count", c.c_uint32),
                    ("extensions", c.c_void_p)]

    vk = c.CDLL("libvulkan.so.1")
    vk.vkCreateInstance.argtypes = [c.POINTER(CreateInfo), c.c_void_p, c.POINTER(c.c_void_p)]
    vk.vkEnumeratePhysicalDevices.argtypes = [c.c_void_p, c.POINTER(c.c_uint32), c.c_void_p]
    vk.vkGetPhysicalDeviceProperties.argtypes = [c.c_void_p, c.c_void_p]
    vk.vkGetPhysicalDeviceProperties.restype = None
    vk.vkDestroyInstance.argtypes = [c.c_void_p, c.c_void_p]
    vk.vkDestroyInstance.restype = None
    app = AppInfo(0, None, b"otter089-stage-device-check", 0, None, 0, 1 << 22)
    instance = c.c_void_p()
    require(vk.vkCreateInstance(c.byref(CreateInfo(1, None, 0, c.pointer(app), 0, None, 0, None)),
                                None, c.byref(instance)) == 0, "Vulkan instance creation")
    try:
        count = c.c_uint32()
        require(vk.vkEnumeratePhysicalDevices(instance, c.byref(count), None) == 0
                and 0 < count.value <= 64, "Vulkan physical device count")
        devices = (c.c_void_p * count.value)()
        require(vk.vkEnumeratePhysicalDevices(instance, c.byref(count), devices) == 0,
                "Vulkan physical device enumeration")
        found = []
        for device in devices[:count.value]:
            # VkPhysicalDeviceProperties starts with five uint32s and a 256-byte name.
            props = (c.c_uint64 * 512)()
            vk.vkGetPhysicalDeviceProperties(device, props)
            api, driver, vendor, device_id, kind = (c.c_uint32 * 5).from_buffer(props)
            name = c.string_at(c.addressof(props) + 20, 256).split(b"\0", 1)[0].decode()
            found.append(dict(api=api, driver=driver, vendor=vendor, device=device_id,
                              device_type=kind, name=name))
        return found
    finally:
        vk.vkDestroyInstance(instance, None)


def renderer(log):
    """Extract the active GPU row and its vendor/device IDs from Kit's own log."""
    text = log.read_text(errors="replace")
    header = re.search(r"Driver Version:\s*580\.178\.04\s*\|\s*Graphics API:\s*Vulkan", text)
    if header:
        active = re.search(
            r"(?im)^\|\s*\d+\s*\|\s*(NVIDIA GeForce RTX 5090 D v2)\s*"
            r"\|\s*Yes:\s*\d+\s*\|[^\n]*\|\s*10de\s*\|[^\n]*\n"
            r"\|[^\n]*\|\s*2b8c\s*\|[^\n]*", text[header.end():])
        if active:
            return dict(driver="580.178.04", api="Vulkan", pci="10de:2b8c",
                        name=active[1], original_lines=[header[0], *active[0].splitlines()])
    raise AdmissionError("Kit log lacks the registered active Vulkan renderer")


def process_identity(pid):
    """Record PID, PPID, native process start time, actual argv and executable."""
    proc = Path("/proc") / str(pid)
    stat = (proc / "stat").read_text().rsplit(")", 1)[1].split()
    return dict(pid=pid, ppid=int(stat[1]), start_ticks=int(stat[19]),
                argv=[os.fsdecode(value) for value in (proc / "cmdline").read_bytes().split(b"\0")[:-1]],
                executable=str((proc / "exe").resolve(strict=True)))


def solver_identity(session, registration):
    """Check the running solver's mapped libraries before any numerical request."""
    pid = session.process.pid
    expected = {Path(name).name: str(Path(name).resolve(strict=True))
                for name in registration["libraries"]}
    until = time.monotonic() + 3.0
    while True:
        require(session.process.poll() is None, "native solver exited before its first request")
        maps = (Path("/proc") / str(pid) / "maps").read_text()
        mapped = set(line.split(maxsplit=5)[-1] for line in maps.splitlines()
                     if len(line.split(maxsplit=5)) == 6 and line.split(maxsplit=5)[-1].startswith("/"))
        matches = {name: sorted(path for path in mapped if Path(path.removesuffix(" (deleted)")).name
                                in (name, Path(expected[name]).name)) for name in expected}
        if all(matches.values()) or time.monotonic() >= until:
            break
        time.sleep(.01)
    if matches != {name: [path] for name, path in expected.items()}:
        raise AdmissionError(f"native dynamic mappings differ: {matches}")
    hashes = {name: digest(expected[name]) for name in expected}
    for name in registration["libraries"]:
        require(hashes[Path(name).name] == registration["native_files"][name],
                f"mapped library bytes differ: {name}")
    identity = process_identity(pid)
    require(identity["ppid"] == os.getpid() and identity["argv"] == [registration["executable"]]
            and Path(identity["executable"]) == Path(registration["executable"]).resolve()
            and digest(identity["executable"]) == registration["native_files"][registration["executable"]],
            "actual solver identity")
    return dict(process=identity, libraries=expected, sha256=hashes, raw_maps=maps)


def verify_origins(repo):
    """Record runtime module files and reject project imports outside the candidate."""
    found = {}
    for name, relative in MODULES.items():
        actual = Path(sys.modules[name].__file__).resolve(strict=True)
        require(actual == repo / relative, f"module origin {name}: {actual}")
        found[name] = dict(file=str(actual), sha256=digest(actual))
    for name, module in list(sys.modules.items()):
        file = getattr(module, "__file__", None)
        if file and (name == "quadcopter_waypoint" or name.startswith("quadcopter_waypoint.")):
            require(Path(file).resolve().is_relative_to(repo / "source/quadcopter_waypoint"),
                    f"import outside candidate: {name}")
    for name in ("isaaclab", "isaacsim", "torch", "numpy", "gymnasium", "PIL"):
        module = sys.modules[name]
        found[name] = dict(file=module.__file__, version=getattr(module, "__version__", None))
    return found


def authorize_worker(reg_path, channel_fd):
    """Bind this fork to T3 and consume its single-use arm receipt before Isaac imports."""
    stage = Path(os.environ["RL_STAGE"])
    repo = Path(os.environ["RL_REPO"])
    contract = Path(os.environ["RL_CONTRACT"])
    owner_out = Path(os.environ["RL_OUT"])
    out = Path.cwd()
    arm = out.name
    require(arm in ("left", "right") and reg_path == out / "launch.json"
            and reg_path.resolve(strict=True) == reg_path, "canonical T3 arm registration path")
    authority, isolation = admit(stage, contract, repo, owner_out, arm=arm)
    script = str(Path(__file__).resolve(strict=True))
    owner = process_identity(os.getppid())
    require(owner["ppid"] == 1 and owner["argv"] == owner_argv(script)
            and owner["executable"] == str(Path("/usr/bin/python3").resolve(strict=True)),
            "native arm must be forked by the frozen T3 owner")
    claim = read(owner_out / "owner-claim.json")
    require(claim["identity"] == owner and claim["authority_sha256"] == authority
            and claim["isolation"] == isolation, "worker lacks the live T3 owner claim")
    reg = read(reg_path)
    launch_sha = digest(reg_path)
    identify = process_identity(os.getpid())
    python = Path(os.environ["RL_ISAAC_PYTHON"])
    argv = [str(python), "-B", "-u", script, "--worker", str(reg_path), str(channel_fd),
            "--output-dir", str(out), *CLI]
    require(os.environ["PREFIX_REG_SHA"] == launch_sha and identify["argv"] == reg["argv"] == argv
            and sys.argv == argv[3:] and sys.executable == str(python)
            and identify["executable"] == str(python.resolve(strict=True))
            and digest(python) == reg["interpreter_sha256"]
            and os.getsid(0) == os.getpgrp() == identify["pid"], "worker invocation identity")
    require(reg["out"] == reg["directory"] == str(out) and reg["arm"] == arm
            and reg["launch_id"] == f"{KEY}-{arm}-01"
            and reg["launch_index"] == (1 if arm == "left" else 2)
            and reg["repo"] == str(repo) and reg["limits"] == LIMITS
            and reg["parent_pid"] == owner["pid"] and reg["frozen_authority"] == authority
            and reg["script_sha256"] == authority[script]
            and 0 < reg["deadline"] - time.monotonic() <= 540
            and os.environ["LANDING_V2_WORKER"] == "1", "worker launch or budget identity")
    # The parent durably records the actual fork before releasing this inherited channel.
    with socket.socket(fileno=os.dup(channel_fd)) as channel:
        require(channel.family == socket.AF_UNIX and channel.type == socket.SOCK_STREAM,
                "worker launch channel")
        credentials = struct.Struct("3i")
        peer = credentials.unpack(channel.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, credentials.size))
        require(peer == (owner["pid"], os.getuid(), os.getgid()), "worker launch channel owner")
        channel.settimeout(max(.001, reg["deadline"] - time.monotonic()))
        require(channel.recv(1) == b"A", "T3 owner did not authorize this fork")
    spawn = read(out / "spawned.json")
    require(spawn["pid"] == identify["pid"] and spawn["ppid"] == owner["pid"]
            and spawn["registration_sha256"] == launch_sha
            and read(out / "parent-worker-process.json") == identify
            and process_identity(os.getppid()) == owner and time.monotonic() < reg["deadline"],
            "T3 owner fork receipt differs")
    save(out / "started.json", dict(identity=identify, isolation=isolation, arm=arm,
                                    launch_id=reg["launch_id"], registration_sha256=launch_sha,
                                    time_hkt=now()))
    return reg, out, repo, identify


def worker(reg_path, channel_fd):
    """Execute one admitted Isaac process and await the sidecar at each causal edge."""
    try:
        reg, out, repo, identify = authorize_worker(reg_path, channel_fd)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise AdmissionError(str(exc)) from exc
    del sys.argv[1:4]
    source_paths(repo)
    from _runtime import bootstrap
    from mpc_wait_value_adapter import NumericalSession
    from mpc_wait_value_approach import ObservedApproach
    from mpc_wait_value_qualification_owner import DurableLedger
    from mpc_wait_value_terminal_diagnostic import run_terminal_diagnostic
    from native_solve_budget_v1 import create_worker_guard

    def deadline():
        """Check the same monotonic wall bound as the launch supervisor."""
        if time.monotonic() >= reg["deadline"]:
            raise TimeoutError("arm exceeded its 540 s wall bound")

    def active_renderer():
        """Verify Kit's own active device before the environment is constructed."""
        import ctypes
        sys.stdout.flush()
        ctypes.CDLL(None).fflush(None)
        save(out / "kit-renderer.json", renderer(out / "kit.log"))
        # Set assets before importing IsaacLab's spawners and the task.
        import carb
        settings = carb.settings.get_settings()
        for key in ("cloud", "default"):
            settings.set(f"/persistent/isaac/asset_root/{key}", str(ASSET_ROOT))
        from isaaclab.sim import GroundPlaneCfg
        from isaaclab_assets import CRAZYFLIE_CFG
        paths = dict(robot=CRAZYFLIE_CFG.spawn.usd_path, grid=GroundPlaneCfg().usd_path)
        if paths != dict(robot=str(ASSET_ROOT / ROBOT_USD), grid=str(ASSET_ROOT / GRID_USD)):
            raise AdmissionError(f"runtime asset path did not resolve to the frozen tree: {paths}")
        save(out / "asset-paths.json", dict(paths=paths, manifest_sha256=ASSET_MANIFEST_SHA))

    def checkpoint(schedule):
        """Capture actual controller, estimator and independent evaluator fields."""
        return serial(dict(
            approach=approach.state_receipt(),
            supervisor=vars(task.supervisor),
            evaluator={key: value for key, value in vars(task.evaluator).items()
                       if key != "terminal_events"},
            evaluator_events=vars(task.evaluator.terminal_events),
            arrived_estimate=task.estimate,
            diagnostic_sample=plant._diagnostic_sample,
            frozen_force=plant._frozen_force,
            frozen_torque=plant._frozen_torque,
            scheduler=schedule))

    def emit(kind, tick, science, hidden=None):
        """Persist the actual event and block until the independent comparator replies."""
        event = dict(kind=kind, tick=tick, science=science)
        if hidden is not None:
            event["hidden"] = hidden
        append(events, event)
        deadline()
        channel.settimeout(reg["deadline"] - time.monotonic())
        channel.sendall(b"E")
        answer = channel.recv(1)
        if answer == b"N":
            raise BoundaryStop
        require(answer == b"Y", "sidecar disconnected")

    def frame(tick):
        """Retain the archived RGB cadence without advancing either physical clock."""
        from PIL import Image
        before = guard.reserved, guard.completed, task.sim.current_time_step_index, plant.tick
        for _ in range(12):
            deadline()
            task.sim.render()
            rgb = task.render(recompute=True)
            if rgb is not None and rgb.shape == (720, 1280, 3) and rgb.any():
                break
        require(before == (guard.reserved, guard.completed, task.sim.current_time_step_index, plant.tick)
                and rgb is not None and rgb.shape == (720, 1280, 3)
                and rgb.any() and str(rgb.dtype) == "uint8", "archive render-clock or RGB mismatch")
        name = f"frame-{tick:04d}.png"
        Image.fromarray(rgb).save(out / name)
        append(frames, dict(tick=tick, time_s=tick * .01, path=name, sha256=digest(out / name)))

    def proof_image():
        """Make an overview of the retained native frames without advancing Kit."""
        from PIL import Image, ImageDraw
        captured = rows(out / "frames.jsonl")
        if not captured:
            return
        thumb_w, thumb_h, columns = 256, 144, 5
        stride = thumb_h + 18
        sheet = Image.new("RGB", (thumb_w * columns, stride * ((len(captured) + columns - 1) // columns)))
        labels = ImageDraw.Draw(sheet)
        for index, item in enumerate(captured):
            x, y = index % columns * thumb_w, index // columns * stride
            with Image.open(out / item["path"]) as rgb:
                sheet.paste(rgb.resize((thumb_w, thumb_h)), (x, y))
            labels.text((x + 4, y + thumb_h), f"{item['time_s']:.2f} s", fill="white")
        path = out / "native-frames.png"
        sheet.save(path)
        save(out / "visual.json", dict(frames=len(captured), path=path.name, sha256=digest(path)))

    def boundary(packet, schedule):
        """Record a native prefix, RNG payload, and hidden state before any next operation."""
        tick = plant.tick
        receipt = plant.prefix(session, out / "replay")
        if tick == 0:
            readers["prefix"] = stack.enter_context((out / "replay/prefix.jsonl").open("rb"))
        row = json.loads(readers["prefix"].readline())
        require(row["receipt"] == receipt and row["state"]["tick"] == tick, "native prefix cursor")
        require(commands.count == tick and guard.reserved == guard.completed == tick + 2
                and row["state"]["raw"]["sdk_steps"] == tick + 2
                and task.evaluator.durations[2] == 1.0 and task.cfg.episode_length_s == 10.0,
                f"clock or physical budget at tick {tick}")
        rng = rng_payload(out, row["state"]["rng_state_sha256"])
        emit("boundary", tick, dict(state=row["state"], packet=packet, rng=rng), checkpoint(schedule))
        if tick % 5 == 0:
            frame(tick)

    def on_tick(record, observation):
        """Write the applied command and inspect the frozen scheduler's actual callback state."""
        advance = sys._getframe(1)
        scheduler = advance.f_back
        require(scheduler.f_code is run_terminal_diagnostic.__code__ and advance.f_code.co_name == "advance",
                "unexpected terminal scheduler callback")
        local = scheduler.f_locals
        packet = dict(record=record, arrived=observation, source_time_s=observation["source_time_s"],
                      arrival_time_s=record["time_s"], sensor_age_s=observation["sensor_age_s"],
                      collision_manifold=record["contact_points"])
        append(packets, packet)
        boundary(packet, dict(ownership=local["ownership"], handoff_tick=local["handoff_tick"],
                              capture_owned=local["capture_owned"], prior_in_scheduler=local["prior"],
                              advanced_control=advance.f_locals["control"], phase=advance.f_locals["phase"]))

    def reserve_solver(tick):
        """Intercept the real reserve entry, before the target tick can be charged."""
        scheduler = sys._getframe(1)
        require(scheduler.f_code is run_terminal_diagnostic.__code__, "unexpected solver scheduler")
        actual = scheduler.f_locals
        request = dict(op="observe", observation=actual["observation"], previous_control=actual["prior"])
        if tick == STOP:
            emit("pre_reserve", tick, dict(observation=request["observation"], prior_control=actual["prior"],
                 ownership=actual["ownership"], handoff_tick=actual["handoff_tick"],
                 capture_owned=actual["capture_owned"], approach_calls=approach.calls,
                 solver_state=session.state_receipt(), solver_reserved=solves.count,
                 commands_reserved=commands.count, native_completed=guard.completed))
            raise BoundaryStop
        require(tick in TICKS and solves.count == (tick - 1) // 5, "unexpected solver tick")
        emit("request", tick, request)
        solves.reserve(tick)

    def on_solve(observation, prior, response, control, ownership):
        """Persist the real solver response and gate before applying any candidate."""
        reply = dict(observation=observation, prior_control=prior, response=response,
                     validated_u0=control, ownership_before=ownership)
        append(replies, reply)
        emit("response", plant.tick, reply)

    readers = {}
    app = env = None
    try:
        with ExitStack() as stack:
            channel = stack.enter_context(socket.socket(fileno=channel_fd))
            os.set_inheritable(channel_fd, False)
            guard = create_worker_guard(out / "native_solves.jsonl", LIMITS["physics"])
            commands = DurableLedger(out / "commands.jsonl", LIMITS["command"], "command")
            stack.callback(commands.close)
            solves = DurableLedger(out / "solvers.jsonl", LIMITS["solver"], "solver")
            stack.callback(solves.close)
            events, packets, replies, frames, stderr = [
                stack.enter_context((out / name).open("xb")) for name in (
                    "events.jsonl", "arrived_packets.jsonl", "responses.jsonl", "frames.jsonl", "solver.stderr")]
            deadline()
            _, app, env = bootstrap(pre_solve_guard=guard, initial_profile="combined_warm",
                                    after_launch=active_renderer)
            import numpy as np
            import PIL
            from quadcopter_waypoint.landing_v2.mpc_wait_value.isaac_bridge import IsaacMpcStep, serial
            from quadcopter_waypoint.landing_v2.vessel_deck_table import VesselDeckTable

            import omni.usd
            stage = omni.usd.get_context().get_stage()
            layer_paths = sorted({layer.realPath for layer in stage.GetUsedLayers() if layer.realPath})
            relevant = {str(ASSET_ROOT / name) for name in read(ASSET_MANIFEST)["artifacts"]
                        if name.endswith(".usd")}
            if not relevant.issubset(layer_paths):
                raise AdmissionError(f"missing active local USD layers: {sorted(relevant - set(layer_paths))}")
            save(out / "usd-layers.json", layer_paths)
            save(out / "modules.json", verify_origins(repo))
            task = env.unwrapped
            with np.load(reg["trajectory"], allow_pickle=False) as data:
                table = VesselDeckTable(data["time_s"], data["com_pose"], data["com_twist"], reg["table_config"])
            task.set_profile("otter_source_v1", [62210], vessel_trajectory=table,
                             vessel_initial_template=read(reg["initial_template"]))
            deadline()
            env.reset(seed=62210)
            profile = read(reg["model"])
            plant = IsaacMpcStep(task, profile, diagnostic_terminal=True)
            approach = ObservedApproach(profile, reg["approach_settings"])
            prior = [float(task.mass) * 9.81, 0., 0., 0.]
            with NumericalSession(reg["executable"], stderr) as session:
                save(out / "solver-process.json", solver_identity(session, reg))
                try:
                    boundary(None, dict(ownership="APPROACH", handoff_tick=None, capture_owned=False,
                                        prior_in_scheduler=prior, advanced_control=None, phase=None))
                    stop = run_terminal_diagnostic(
                        plant, session, approach, prior,
                        dict(max_thrust_n=prior[0] * profile["max_thrust_weight_ratio"],
                             max_body_rate_radps=profile["max_body_rate_radps"]),
                        dict(reserve_command=commands.reserve, reserve_solver=reserve_solver,
                             on_tick=on_tick, on_solve=on_solve), check_deadline=deadline)
                except BoundaryStop:
                    stop = dict(status="GATED_STOP", physics_ticks=plant.tick)
            require(session.process.returncode == 0, "numerical session exit")
            deadline()
            proof_image()
            save(out / "worker-stop.json", dict(
                stop=stop, solver_exit=session.process.returncode, solver_state=session.state_receipt(),
                command_reserved=commands.count, native_reserved=guard.reserved,
                native_completed=guard.completed, solver_reserved=solves.count, time_hkt=now()))
    except AdmissionError as exc:
        save(out / "admission-error.json", dict(error=str(exc), time_hkt=now()))
        raise
    finally:
        failed = sys.exc_info()[0] is not None
        try:
            if env is not None:
                env.close()
            if not failed and app is not None:
                save(out / "worker-preclose.json", dict(
                    identity=identify, time_hkt=now(), completion_sha256=digest(out / "worker-stop.json"),
                    registration_sha256=digest(reg_path)))
        except BaseException as exc:
            save(out / "cleanup-error.json", dict(error=str(exc), time_hkt=now()))
            raise
        finally:
            if app is not None:
                try:
                    app.close()
                except BaseException as exc:
                    if not (out / "cleanup-error.json").exists():
                        save(out / "cleanup-error.json", dict(error=str(exc), time_hkt=now()))
                    raise


def owner_argv(script):
    """Return the exact Python command started by the registered T3 sandbox."""
    return ["/usr/bin/python3", "-B", str(script)]


def sandbox_receipt(unit, script, out, protected):
    """Check the live service, bubblewrap namespaces and mount permissions."""
    cgroup = Path("/proc/self/cgroup").read_text().splitlines()
    require(len(cgroup) == 1 and cgroup[0].startswith("0::/")
            and Path(cgroup[0][3:]).name == unit, "not in the charged T3 systemd unit")
    init = process_identity(1)
    sandbox = ["/usr/bin/bwrap", "--die-with-parent", "--new-session", "--unshare-net", "--unshare-pid",
               "--ro-bind", "/", "/", "--proc", "/proc", "--dev", "/dev",
               "--tmpfs", "/tmp", "--tmpfs", "/dev/shm", "--bind", str(out), str(out), "--chdir", str(out)]
    require(init["ppid"] == 0 and init["executable"] == sandbox[0]
            and init["argv"][:len(sandbox)] == sandbox
            and init["argv"][-4:] == ["--", *owner_argv(script)], "T3 bubblewrap init identity")
    namespaces = {name: os.readlink(f"/proc/self/ns/{name}") for name in ("pid", "net", "mnt")}
    require(namespaces["net"] == no_network()
            and all(os.readlink(f"/proc/1/ns/{name}") == value for name, value in namespaces.items()),
            "T3 PID, network or mount namespace")
    mounts = [line.split(" - ", 1)[0].split() for line in Path("/proc/self/mountinfo").read_text().splitlines()]
    require(any(item[4] == str(out) and "rw" in item[5].split(",") for item in mounts)
            and not (os.statvfs(out).f_flag & os.ST_RDONLY), "canonical T3 output bind")
    for path in (Path("/"), *protected):
        require(os.statvfs(path).f_flag & os.ST_RDONLY, f"T3 protected mount is writable: {path}")
    for path in ("/tmp", "/dev/shm"):
        require(not (os.statvfs(path).f_flag & os.ST_RDONLY)
                and any(item[4] == path and "rw" in item[5].split(",") for item in mounts),
                f"T3 scratch mount missing: {path}")
    return dict(unit=unit, cgroup=cgroup[0], namespaces=namespaces, output=str(out))


def admit(stage, contract, repo, out, *, arm=None, live=True):
    """Require the T3 preregistration, reviewed frozen bundle and exclusive execution charge."""
    script = Path(__file__).resolve(strict=True)
    require(stage == STAGE and contract == stage / "registration.json" and out == stage / "output"
            and repo == ROOT / "campaign/candidate"
            and all(p.resolve(strict=True) == p for p in (stage, contract, repo, out))
            and (not live or Path.cwd() == (out if arm is None else out / arm)), "T3 stage paths")
    checked_hash(contract, REGISTRATION_SHA)
    registration = read(contract)
    ownership = ROOT / "ownership/rl.json"
    owner = read(ownership)
    require(owner["authority"] == "t3-research.service" and owner["goal"] == GOAL
            and owner["simulationAuthorized"] is True, "T3 simulation ownership")
    admission_path = stage / "admission.json"
    charge_path = ROOT / "campaign/ledger" / (KEY + ".json")
    started_path = stage / "started.json"
    admitted = read(admission_path)
    charge = read(charge_path)
    started = read(started_path)
    attempt = started["attempt"]
    require(type(attempt) is int and 1 <= attempt <= 3
            and type(started["pid"]) is int and started["pid"] > 1, "T3 started receipt")
    unit = f"t3-rl-research-{stage.name}-{attempt}.service"
    require(admitted["admit"] is True and bool(admitted["evidence"].strip())
            and charge["stage"] == stage.name and charge["attempt"] == attempt
            and charge["kind"] == "simulation" and charge["episodesReserved"] == 2
            and charge["updatesReserved"] == 0 and charge["unit"] == unit
            and datetime.fromisoformat(registration["registeredAt"])
            <= datetime.fromisoformat(charge["reserved"]) <= datetime.fromisoformat(started["time"]),
            "independent T3 admission or reservation")
    bundle_path = stage / f"attempt-{attempt}" / "bundle.json"
    bundle = read(bundle_path)
    require(bundle["ok"] is True and bundle["tree"] == TREE and bundle["candidateCommit"] == BASE
            and bundle["assetManifest"] == ASSET_MANIFEST_SHA
            and bundle["changed"] == [] and script == bundle_path.with_name("run.py")
            and bundle["dir"] == str(script.parent), "frozen T3 script or tree")
    checked_hash(script, bundle["script"])
    patch = script.with_name("change.patch")
    require(patch.stat().st_size == 0, "unexpected project patch")
    checked_hash(patch, bundle["patch"])
    git = ["git", "-c", "safe.directory=" + str(repo), "-C", str(repo)]
    tree = [line for line in command([*git, "ls-tree", TREE]).splitlines()
            if line.split("\t", 1)[1] != "docs"]
    binding = ["simulation", bundle["script"], tree, registration["inputs"], 2, 0]
    require(charge["launchIdentity"] == sha256(json.dumps(binding, sort_keys=True).encode()).hexdigest(),
            "T3 launch identity digest")
    frozen = (script, bundle_path, patch, contract, admission_path, started_path, charge_path)
    isolation = None
    if live:
        require(os.environ["RL_MAX_EPISODES"] == "2" and os.environ["RL_MAX_UPDATES"] == "0"
                and not (stage / "execution.json").exists(), "T3 worker budget or already settled")
        isolation = sandbox_receipt(unit, script, out, (
            stage, repo, ownership, ASSET_MANIFEST, *frozen, *registration["inputs"],
            Path(os.environ["RL_ISAAC_PYTHON"]),
        ))
        lock = stage / "worker.lock"
        with lock.open("rb") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                pass
            else:
                raise AdmissionError("T3 outer worker lock is not held")
        if arm is None:
            identity = process_identity(os.getpid())
            require(identity["ppid"] == 1 and identity["argv"] == owner_argv(script)
                    and identity["executable"] == str(Path("/usr/bin/python3").resolve(strict=True)),
                    "frozen T3 owner process identity")
    return {str(path): digest(path) for path in frozen}, isolation


def host_receipt(out, python, archive):
    """Record worker software and require the archive GPU and driver before any arm launch."""
    require(str(python) == archive["interpreter"] and os.access(python, os.X_OK),
            "archive Isaac interpreter differs")
    nvidia_argv = ["nvidia-smi", "--query-gpu=name,pci.device_id,pci.bus_id,driver_version,uuid",
                   "--format=csv,noheader"]
    nvidia = command(nvidia_argv)
    devices = vulkan_devices()
    save(out / "host.json", dict(time_hkt=now(), node=platform.node(), platform=platform.uname()._asdict(),
              machine_id=Path("/etc/machine-id").read_text().strip(),
              parent=process_identity(os.getpid()), os_release=platform.freedesktop_os_release(),
              processor=next((line.split(":", 1)[-1].strip() for line in
                              Path("/proc/cpuinfo").read_text().splitlines()
                              if line.startswith("model name")), None),
              interpreter=dict(path=str(python), resolved=str(python.resolve()), sha256=digest(python),
                               version=command([str(python), "-B", "--version"])),
              nvidia_argv=nvidia_argv, nvidia_smi=nvidia, vulkan_devices=devices,
              environment={key: os.environ.get(key) for key in
                           ("CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                            "LANG", "PYTHONHASHSEED", "HOME", "TMPDIR", "PATH")}))
    check_host_gpu(nvidia, devices)


def check_host_gpu(nvidia, devices):
    """Recompute GPU admission from NVIDIA and Vulkan device records."""
    driver = 580 << 22 | 178 << 14 | 4 << 6
    matches = [line.split(", ")[:4] for line in nvidia.splitlines()]
    require(any(name == "NVIDIA GeForce RTX 5090 D v2" and pci.lower() == "0x2b8c10de"
                and version == "580.178.04" for name, pci, _, version in matches)
            and any(item["vendor"] == 0x10de and item["device"] == 0x2b8c
                    and item["name"] == "NVIDIA GeForce RTX 5090 D v2"
                    and (item["driver"] >> 6) == (driver >> 6) for item in devices),
            "registered NVIDIA Vulkan device/driver unavailable")


def expected_boundary(reference):
    """Derive the final scheduler witness from the original packet and solved history."""
    state = reference.events[STOP, "boundary"]["state"]
    last = reference.events[216, "response"]
    return dict(observation=state["causal"], prior_control=last["validated_u0"],
                ownership="DIAGNOSTIC_NATIVE", handoff_tick=211, capture_owned=False, approach_calls=42,
                solver_state=state["solver_state"], solver_reserved=44,
                commands_reserved=221, native_completed=223)


def exact_keys(value, keys, label):
    """Reject absent and additional fields in a required evidence object."""
    require(type(value) is dict and value.keys() == set(keys.split()), label)


def vector(value, size, scalar):
    """Check the exported tensor dimensions and scalar type for one sample."""
    return (type(value) is list and len(value) == size
            and all(type(x) is scalar and (scalar is not float or math.isfinite(x))
                    for x in value))


def check_rows(record, names, scalar, label):
    """Require scalar tensors with exactly one environment row."""
    for name in names.split():
        require(vector(record[name], 1, scalar), f"{label}/{name}")


def check_hidden(event):
    """Check the frozen hidden-state schema independently for each arm and tick."""
    tick = event["tick"]
    label = f"tick {tick} /hidden"
    hidden = event.get("hidden")
    exact_keys(hidden, "approach supervisor evaluator evaluator_events arrived_estimate "
               "diagnostic_sample frozen_force frozen_torque scheduler", label)

    sup = hidden["supervisor"]
    exact_keys(sup, "support_required unload_duration state support_s unload_s recoveries "
               "aborted abort_reason loss_s invalid_s support_seen", label + "/supervisor")
    check_rows(sup, "state recoveries abort_reason", int, label + "/supervisor")
    check_rows(sup, "support_s unload_s loss_s invalid_s", float, label + "/supervisor")
    check_rows(sup, "aborted support_seen", bool, label + "/supervisor")
    require([sup["support_required"], sup["unload_duration"]] == [.12, .40],
            label + "/supervisor durations")

    ev = hidden["evaluator"]
    exact_keys(ev, "n durations latest elapsed_s support_s unload_s retention_s state samples "
               "failure_code last_sample support_confirmed success failure", label + "/evaluator")
    check_rows(ev, "state samples failure_code last_sample", int, label + "/evaluator")
    check_rows(ev, "elapsed_s support_s unload_s retention_s", float, label + "/evaluator")
    check_rows(ev, "support_confirmed success failure", bool, label + "/evaluator")
    require(type(hidden["diagnostic_sample"]) is type(ev["latest"]) is type(ev["n"]) is int
            and ev["n"] == 1 and ev["durations"] == [.12, .40, 1.]
            and hidden["diagnostic_sample"] == ev["latest"] == ev["samples"][0]
            == ev["last_sample"][0] == tick
            and math.isclose(ev["elapsed_s"][0], tick * .01, rel_tol=0, abs_tol=1e-12),
            label + "/evaluator solved sample clock")
    latches = hidden["evaluator_events"]
    exact_keys(latches, "reason_code success_event_count failure_event_count", label + "/evaluator_events")
    check_rows(latches, "reason_code success_event_count failure_event_count", int,
               label + "/evaluator_events")

    estimate = hidden["arrived_estimate"]
    exact_keys(estimate, "body deck contact contact_estimate age_s valid residual_mps2 "
               "load_proxy_n load_lower_n load_valid sample_time_s qualified_support",
               label + "/arrived_estimate")
    check_rows(estimate, "contact_estimate valid load_valid qualified_support", bool,
               label + "/arrived_estimate")
    check_rows(estimate, "age_s residual_mps2 sample_time_s", float, label + "/arrived_estimate")
    for name in ("load_proxy_n", "load_lower_n"):
        require(estimate[name] is None or vector(estimate[name], 1, float), label + "/" + name)
    state = event["science"]["state"]
    causal = state["causal"]
    for name in ("body", "deck"):
        body = estimate[name]
        exact_keys(body, "p_w q_w v_w omega_w", label + "/arrived_estimate/" + name)
        for field, exported, size in (("p_w", "p", 3), ("q_w", "q", 4),
                                      ("v_w", "v", 3), ("omega_w", "w", 3)):
            require(type(body[field]) is list and len(body[field]) == 1
                    and vector(body[field][0], size, float)
                    and canonical(body[field][0]) == canonical(causal[name][exported]),
                    label + f"/arrived_estimate/{name}/{field}")
    contact = estimate["contact"]
    exact_keys(contact, "p_c_w v_c_w p_f_w v_f_w e_d u_d e_dot_d", label + "/arrived_estimate/contact")
    require(all(type(row) is list and len(row) == 1 and vector(row[0], 3, float)
                for row in contact.values()), label + "/arrived_estimate/contact shape")
    require(estimate["valid"] == [True] and estimate["age_s"] == [causal["sensor_age_s"]]
            and estimate["contact_estimate"] == [causal["contact"]]
            and estimate["qualified_support"] == [causal["support"]]
            and estimate["sample_time_s"] == state["provider_stamp"], label + "/arrived_estimate causal")

    approach = hidden["approach"]
    exact_keys(approach, "calls history last_arrival_time_s model_limits settings", label + "/approach")
    from mpc_wait_value_approach import SETTINGS
    exact_keys(approach["settings"], " ".join(SETTINGS), label + "/approach/settings")
    exact_keys(approach["model_limits"], "mass_kg max_thrust_n max_body_rate_radps proxy_contact_flu_m",
               label + "/approach/model_limits")
    exact_keys(approach["history"], "body deck", label + "/approach/history")
    calls = approach["calls"]
    require(type(calls) is int and 0 <= calls <= len(range(1, tick, 5))
            and ((calls == 0 and approach["last_arrival_time_s"] is None)
                 or type(approach["last_arrival_time_s"]) is float), label + "/approach/calls")
    for name, history in approach["history"].items():
        require(type(history) is list and (not history if not calls else 1 <= len(history) <= min(3, calls)),
                label + "/approach/history/" + name)
        for entry in history:
            exact_keys(entry, "source_time_s state", label + "/approach/history entry")
            body = entry["state"]
            exact_keys(body, "p q v w material_offset", label + "/approach/history state")
            require(type(entry["source_time_s"]) is float
                    and all(vector(item, 4 if field == "q" else 3, float)
                            for field, item in body.items()), label + "/approach/history state shape")

    scheduler = hidden["scheduler"]
    exact_keys(scheduler, "ownership handoff_tick capture_owned prior_in_scheduler advanced_control phase",
               label + "/scheduler")
    require(scheduler["ownership"] in ("APPROACH", "DIAGNOSTIC_NATIVE")
            and type(scheduler["capture_owned"]) is bool
            and vector(scheduler["prior_in_scheduler"], 4, float), label + "/scheduler")
    for name in ("frozen_force", "frozen_torque"):
        value = hidden[name]
        staged = sup["state"][0] >= 2
        require((not staged and value is None)
                or (type(value) is list and len(value) == 1 and len(value[0]) == 1
                    and vector(value[0][0], 3, float)), label + "/" + name)
    if tick:
        packet = event["science"]["packet"]
        record = packet["record"]
        require(all(type(record[name]) is bool for name in (
                    "fatal", "evaluator_failure", "control_abort", "evaluator_success", "capture_owned_next"))
                and sup["state"][0] == record["supervisor_state"]
                and sup["aborted"][0] == record["control_abort"] == record["supervisor_aborted"]
                and record["capture_owned_next"] == (sup["state"][0] >= 2)
                and ev["failure"] == [record["evaluator_failure"]]
                and ev["success"] == [record["evaluator_success"]]
                and (ev["failure_code"][0] == 1) == record["fatal"]
                and scheduler["ownership"] == record["ownership"]
                and scheduler["handoff_tick"] == record["handoff_tick"]
                and scheduler["phase"] == record["control_phase"]
                and canonical(scheduler["advanced_control"]) == canonical(record["applied_control"])
                and vector(scheduler["advanced_control"], 4, float), label + "/scheduler or terminal flags")
    else:
        require(event["science"]["packet"] is None and scheduler["ownership"] == "APPROACH"
                and all(scheduler[name] is None for name in ("handoff_tick", "advanced_control", "phase"))
                and not scheduler["capture_owned"], label + "/scheduler reset")


def check_boundary_clock(event):
    """Read the native and external clocks on every live or replayed boundary."""
    tick = event["tick"]
    state = event["science"]["state"]
    raw = state["raw"]
    causal = state["causal"]
    require(all(type(x) is int and x == tick for x in (
                state["tick"], state["absolute_motion_tick"], raw["task_steps"], causal["tick"]))
            and type(raw["sdk_steps"]) is int and raw["sdk_steps"] == tick + 2
            and type(raw["sdk_time_s"]) is float and raw["sdk_time_s"] == (tick + 2) * NATIVE_DT
            and vector(state["driver_clock"], 1, float)
            and math.isclose(state["driver_clock"][0], tick * .01, rel_tol=0, abs_tol=1e-12)
            and causal["arrival_time_s"] == tick * .01, f"native clock at tick {tick}")
    rng = event["science"]["rng"]
    require(sha256(canonical(rng)).hexdigest() == state["rng_state_sha256"], f"RNG hash at {tick}")
    if tick:
        packet = event["science"]["packet"]
        require(packet["record"]["tick"] == tick and packet["record"]["time_s"] == tick / 100
                and packet["arrival_time_s"] == packet["record"]["time_s"]
                and canonical(packet["arrived"]) == canonical(causal)
                and canonical(packet["record"]["force_flu_n"]) == canonical(state["force"][0][0])
                and canonical(packet["record"]["torque_flu_nm"]) == canonical(state["torque"][0][0]),
                f"observed command/wrench/packet at tick {tick}")


def interpret_event(reference, key, actual, left):
    """Find an exact mismatch while retaining the native diagnostic's stop priority."""
    boundary = key[1] == "boundary"
    exact_keys(actual, "tick kind science" + (" hidden" if boundary else ""), f"event fields at {key}")
    require(type(actual["tick"]) is int and (actual["tick"], actual["kind"]) == key,
            f"event order at {key}")
    if boundary:
        check_hidden(actual)
        check_boundary_clock(actual)
    diff = divergence(reference, key, actual, left)
    if key[1] == "pre_reserve" and diff is None:
        final = first_difference(expected_boundary(reference), actual["science"])
        if final:
            diff = dict(reference="archive-derived boundary", **final)
    reason = diagnostic_stop(actual)
    if not diff and not reason:
        return None
    return dict(tick=key[0], event=key[1], first_difference=diff, diagnostic_stop=reason)


def kit_log_path(stdout, python):
    """Locate the internal Kit log in the worker's private log mount."""
    match = re.search(r"(?m)^\[Info\] \[carb\] Logging to file: (.+)$",
                      stdout.read_text(errors="replace"))
    require(match is not None, "missing Kit file logging path")
    path = Path(match[1].strip())
    root = isaac_install(python) / "kit/logs"
    require(path.resolve() == path and path.is_relative_to(root), "unexpected Kit log path")
    return path


def verify_settlement(out, repo, contract, source, authority):
    """Validate the same parent-observed launch and exit for both evidence outcomes."""
    side = out.name
    require(side in ("left", "right") and out.parent == contract.parent / "output",
            "no registered T3 output binding")
    claim = read(out.parent / "owner-claim.json")
    isolation = claim["isolation"]
    unit = read(ROOT / "campaign/ledger" / (KEY + ".json"))["unit"]
    require(claim["authority_sha256"] == authority and claim["identity"]["pid"] > 0,
            "T3 owner claim or frozen identity")
    worker_id = read(out / "started.json")
    require(worker_id["isolation"] == isolation and isolation["unit"] == unit
            and isolation["output"] == str(out.parent), "T3 arm sandbox receipt")
    launch = read(out / "launch.json")
    launch_sha = digest(out / "launch.json")
    spawned = read(out / "spawned.json")
    parent_worker = read(out / "parent-worker-process.json")
    parent_solver = read(out / "parent-solver-process.json")
    ended = read(out / "exit.json")
    preclose = read(out / "worker-preclose.json")
    closed = read(out / "worker-stop.json")
    solver = read(out / "solver-process.json")
    pid = parent_worker["pid"]
    solver_pid = parent_solver["pid"]
    parent_pid = claim["identity"]["pid"]
    require(len({pid, solver_pid, parent_pid}) == 3
            and all(type(i) is int and i > 0 for i in (pid, solver_pid, parent_pid))
            and parent_worker == worker_id["identity"] == preclose["identity"]
            and parent_solver == solver["process"] and parent_solver["ppid"] == pid
            and parent_worker["ppid"] == launch["parent_pid"] == spawned["ppid"] == parent_pid
            and pid == spawned["pid"] == ended["pid"]
            and 0 < parent_worker["start_ticks"] <= parent_solver["start_ticks"]
            and claim["identity"]["start_ticks"] <= parent_worker["start_ticks"],
            "parent-observed process identities")
    script = str(Path(__file__).resolve())
    python = Path(source["interpreter"])
    argv = [str(python), "-B", "-u", script, "--worker", str(out / "launch.json")]
    require(len(launch["argv"]) == len(argv) + 3 + len(CLI)
            and launch["argv"] == parent_worker["argv"] == [
                *argv, launch["argv"][len(argv)], "--output-dir", str(out), *CLI]
            and launch["argv"][len(argv)].isdigit()
            and launch["frozen_authority"] == authority
            and launch["script_sha256"] == authority[script]
            and launch["out"] == launch["directory"] == str(out) and launch["repo"] == str(repo)
            and launch["arm"] == worker_id["arm"] == side
            and launch["launch_id"] == worker_id["launch_id"] == f"{KEY}-{side}-01"
            and launch["launch_index"] == {"left": 1, "right": 2}[side]
            and launch["limits"] == LIMITS
            and launch["interpreter_sha256"] == digest(python)
            and Path(parent_worker["executable"]) == python.resolve()
            and worker_id["registration_sha256"] == spawned["registration_sha256"]
            == preclose["registration_sha256"] == ended["registration_sha256"] == launch_sha,
            "frozen runtime argv, executable or receipt")
    for name in ("trajectory", "table_config", "initial_template", "model", "approach_settings",
                 "executable", "libraries"):
        require(launch[name] == source[name], f"frozen runtime {name}")
    exe = Path(source["executable"])
    inputs = read(contract)["inputs"]
    native_paths = [str(exe), *source["libraries"], str(exe.with_name("libmpc_089.a"))]
    require(launch["native_files"] == {name: inputs[name] for name in native_paths}
            and parent_solver["argv"] == [str(exe)]
            and Path(parent_solver["executable"]) == exe.resolve(), "registered numerical process")
    libs = {Path(name).name: str(Path(name).resolve(strict=True)) for name in source["libraries"]}
    require(solver["libraries"] == libs
            and solver["sha256"] == {Path(name).name: inputs[name] for name in source["libraries"]},
            "native library hashes or paths")
    mapped = {parts[-1] for line in solver["raw_maps"].splitlines()
              if len(parts := line.split(maxsplit=5)) == 6}
    require(set(libs.values()).issubset(mapped), "actual solver mappings")
    for name in native_paths:
        checked_hash(name, inputs[name])
    origins = read(out / "modules.json")
    for name, relative in MODULES.items():
        path = repo / relative
        require(origins[name]["file"] == str(path), f"actual module {name}")
        checked_hash(path, origins[name]["sha256"])
    host = read(out.parent / "host.json")
    require(host["parent"] == claim["identity"] and host["interpreter"]["path"] == str(python)
            and host["interpreter"]["sha256"] == launch["interpreter_sha256"],
            "host interpreter and owner identity")
    check_host_gpu(host["nvidia_smi"], host["vulkan_devices"])
    require((out / "solver.stderr").is_file(), "missing solver stderr")
    asset_probe = read(out.parent / "offline-assets.json")
    require(asset_probe["outcome"] == "OFFLINE_USD_RESOLVED" and asset_probe["exit"] == 0
            and asset_probe["episodes"] == asset_probe["updates"] == asset_probe["physics_steps"] == 0
            and asset_probe["manifest_sha256"] == ASSET_MANIFEST_SHA
            and asset_probe["mdl_sha256"] == PBR_SHA
            and asset_probe["files"] == {name: {k: value[k] for k in ("sha256", "references")}
                                         for name, value in asset_files(python).items()}
            and read(out / "asset-paths.json") == dict(manifest_sha256=ASSET_MANIFEST_SHA,
                paths=dict(robot=str(ASSET_ROOT / ROBOT_USD), grid=str(ASSET_ROOT / GRID_USD))),
            "offline asset and active spawner receipts")
    require(renderer(out / "kit.log") == read(out / "kit-renderer.json"), "actual renderer receipt")
    require({str(ASSET_ROOT / name) for name in asset_probe["files"] if name.endswith(".usd")}
            .issubset(read(out / "usd-layers.json")), "active composed USD layers")
    kit_path = kit_log_path(out / "kit.log", python)
    require(ended["kit_internal_log"] == dict(source=str(kit_path), sha256=digest(out / "kit-internal.log")),
            "parent-retained Kit internal log")
    require(type(ended["exit"]) is type(closed["solver_exit"]) is int
            and ended["exit"] == closed["solver_exit"] == 0 and ended["timed_out"] is False
            and 0 < ended["elapsed_s"] <= 540 and not (out / "cleanup-error.json").exists()
            and preclose["completion_sha256"] == digest(out / "worker-stop.json")
            and "Simulation App Shutting Down" in (out / "kit-internal.log").read_text(errors="replace"),
            "parent wait or pre-close shutdown evidence")
    timestamps = [claim["time_hkt"], launch["start_hkt"], worker_id["time_hkt"], closed["time_hkt"],
                  preclose["time_hkt"], ended["time_hkt"]]
    times = [datetime.fromisoformat(value) for value in timestamps]
    require(times == sorted(times) and all(time.utcoffset().total_seconds() == 28800 for time in times),
            "arm Hong Kong time ordering")
    return dict(worker_pid=pid, worker_start_ticks=parent_worker["start_ticks"],
                solver_pid=solver_pid, solver_start_ticks=parent_solver["start_ticks"],
                launch_id=launch["launch_id"], started_hkt=launch["start_hkt"],
                ended_hkt=ended["time_hkt"])


def verify_records(out, events, source):
    """Reconcile independent raw logs, native counters and chain hashes for any prefix."""
    boundaries = [e for e in events if e["kind"] == "boundary"]
    requests = [e for e in events if e["kind"] == "request"]
    responses = [e for e in events if e["kind"] == "response"]
    tick, solves = boundaries[-1]["tick"], len(responses)
    prefix = rows(out / "replay/prefix.jsonl")
    packets = rows(out / "arrived_packets.jsonl")
    replies = rows(out / "responses.jsonl")
    require(len(prefix) == tick + 1 and len(packets) == tick and len(replies) == solves,
            "standalone event counts")
    verify_ledgers(out, LIMITS["command"], LIMITS["physics"], LIMITS["solver"], tick=tick, solved=solves)
    chain, transcript = sha256(), sha256()
    binary = source["files"][source["executable"]]
    last_tick = None
    solve_by_tick = {e["tick"]: e["science"] for e in responses}
    request_by_tick = {e["tick"]: e["science"] for e in requests}
    from mpc_wait_value_terminal_diagnostic import validated_control
    profile = read(source["model"])
    hover = boundaries[0]["hidden"]["scheduler"]["prior_in_scheduler"][0]
    controls = dict(max_thrust_n=hover * profile["max_thrust_weight_ratio"],
                    max_body_rate_radps=profile["max_body_rate_radps"])
    previous_record = None
    for i, (boundary, row) in enumerate(zip(boundaries, prefix, strict=True)):
        science = boundary["science"]
        state = science["state"]
        chain.update(i.to_bytes(8, "big") + sha256(canonical(state)).digest())
        require(row["receipt"] == dict(tick=i, sha256=chain.hexdigest())
                and canonical(row["state"]) == canonical(state)
                and canonical(rng_payload(out, state["rng_state_sha256"])) == canonical(science["rng"])
                and canonical(None if i == 0 else packets[i-1]) == canonical(science["packet"]),
                f"standalone boundary, RNG or receipt at {i}")
        require(state["solver_state"] == dict(binary_sha256=binary, last_tick=last_tick,
                    accepted_transcript_sha256=transcript.hexdigest(), failed=False),
                f"numerical session state at {i}")
        prior = boundary["hidden"]["scheduler"]["prior_in_scheduler"]
        if previous_record is not None:
            require(canonical(prior) == canonical(previous_record["applied_control"]),
                    f"scheduler previous command at {i}")
        if i:
            previous_record = packets[i-1]["record"]
        # The final request may be rejected by the gate before it reaches the solver.
        if i in solve_by_tick:
            reply = solve_by_tick[i]
            request = request_by_tick[i]
            require(canonical(reply) == canonical(replies[(i-1)//5])
                    and canonical(observe_request(reply)) == canonical(request)
                    and request["observation"] == state["causal"]
                    and request["previous_control"] == previous_record["applied_control"]
                    and reply["ownership_before"] == previous_record["ownership"]
                    and reply["response"]["tick"] == i
                    and canonical(validated_control(reply["response"], controls))
                        == canonical(reply["validated_u0"]),
                    f"actual numerical IO at {i}")
            transcript.update(canonical([request, reply["response"]]) + b"\n")
            last_tick = i
    stop = read(out / "worker-stop.json")
    require(stop["stop"] == dict(status="GATED_STOP", physics_ticks=tick)
            and stop["solver_state"] == dict(binary_sha256=binary, last_tick=last_tick,
                accepted_transcript_sha256=transcript.hexdigest(), failed=False)
            and all(stop[k] == v for k, v in dict(command_reserved=tick, native_reserved=tick+2,
                                                native_completed=tick+2, solver_reserved=solves).items()),
            "sealed settlement disagrees with independently rebuilt operation records")
    return prefix, packets, replies


def verify_arm(gate, reference, out, repo, contract, source, authority, left=None):
    """Recompute the completed arm from raw files, independent of its completion summary."""
    identity = verify_settlement(out, repo, contract, source, authority)
    events = rows(out / "events.jsonl")
    keys = list(event_keys())
    require(len(events) == len(keys), "event count")
    for key, actual in zip(keys, events, strict=True):
        diff = interpret_event(reference, key, actual, None if left is None else left[key])
        require(diff is None, f"persisted event mismatch: {diff}")
    by_key = dict(zip(keys, events, strict=True))
    prefix, packets, replies = verify_records(out, events, source)
    require(read(out / "exit.json")["last_agreed"] == agreed_receipt(reference, keys[-1], events[-1]),
            "parent final acknowledged event")
    final = by_key[STOP, "boundary"]["hidden"]
    receipt = gate.replay_receipt(prefix, packets, replies, out, live_approach=final["approach"])
    require(all(receipt[key] == value for key, value in EXPECTED.items())
            and receipt["approach"]["calls"] == 42
            and receipt["prior_control"] == replies[-1]["validated_u0"]
            and packets[-1]["record"]["time_s"] == 2.21, "recomputed final boundary")
    frames = verify_frames(out, STOP + 1)
    return dict(**receipt, **identity, boundaries=len(prefix), commands=len(packets),
                physical_steps=STOP + 2, rgb_frames=frames, simulation_time_s=2.21), by_key


def verify_frames(out, before_tick):
    """Verify the render cadence through the last gate-accepted boundary."""
    frames = rows(out / "frames.jsonl")
    require([row["tick"] for row in frames] == list(range(0, before_tick, 5)), "original RGB grid")
    for item in frames:
        tick = item["tick"]
        require(item["time_s"] == tick * .01 and item["path"] == f"frame-{tick:04d}.png",
                "RGB provenance")
        checked_hash(out / item["path"], item["sha256"])
    if frames:
        visual = read(out / "visual.json")
        require(visual["frames"] == len(frames) and visual["path"] == "native-frames.png", "visual proof")
        checked_hash(out / visual["path"], visual["sha256"])
    return len(frames)


def operation_counts(out):
    """Count durable reservations and completed evidence even for a stopped arm."""
    def existing(name):
        """Read observed rows and preserve partial logs on failure."""
        path = out / name
        return rows(path) if path.exists() else []

    native = existing("native_solves.jsonl")
    return dict(commands_reserved=len(existing("commands.jsonl")),
                commands_observed=len(existing("arrived_packets.jsonl")),
                physics_reserved=sum(row["event"] == "reserve" for row in native),
                physics_completed=sum(row["event"] == "complete" for row in native),
                solver_reserved=len(existing("solvers.jsonl")),
                solver_responses=len(existing("responses.jsonl")))


def agreed_receipt(reference, key, event):
    """Retain a digest of the last actual event and its archival boundary."""
    receipt = dict(tick=key[0], event=key[1],
                   raw_event_sha256=sha256(canonical(event)).hexdigest(),
                   archive_prefix_sha256=reference.receipts[key[0]]["sha256"])
    if key[1] == "boundary":
        receipt["live_solver_state"] = event["science"]["state"]["solver_state"]
    return receipt


def verify_stop(reference, out, repo, contract, source, authority, left=None):
    """Recalculate a scientific stop from the complete partial event stream and raw counts."""
    identity = verify_settlement(out, repo, contract, source, authority)
    saved = read(out / "first-stop.json")
    raw = rows(out / "events.jsonl")
    require(0 < len(raw) <= len(list(event_keys())), "invalid stopped event length")
    last = None
    for index, (key, event) in enumerate(zip(event_keys(), raw)):
        diff = interpret_event(reference, key, event, None if left is None else left[key])
        if diff:
            require(index == len(raw) - 1, "events continued after first disagreement")
            break
        last = agreed_receipt(reference, key, event)
    else:
        raise ValueError("no causal stop reproduced from the last observed event")
    require(all(canonical(saved[key]) == canonical(value) for key, value in diff.items())
            and saved["last_agreed"] == last == read(out / "exit.json")["last_agreed"]
            and saved["arm"] == out.name and saved["launch_id"] == identity["launch_id"],
            "retained first disagreement differs")
    verify_records(out, raw, source)
    counts = operation_counts(out)
    tick, kind = saved["tick"], saved["event"]
    verify_frames(out, tick if kind == "boundary" else tick + 1)
    replies = len([row for row in raw if row["kind"] == "response"])
    require(counts == dict(commands_reserved=tick, commands_observed=tick,
                           physics_reserved=tick+2, physics_completed=tick+2,
                           solver_reserved=replies, solver_responses=replies)
            and saved["counts"] == counts, f"operation occurred past {kind} at {tick}")
    return saved, identity


def launch_arm(side, out, repo, python, source, native, sidecar, reference, left, result):
    """Claim one arm, supervise its event gate and enforce the wall bound for its process group."""
    arm = out / side
    arm.mkdir(mode=0o700)
    script = Path(__file__).resolve()
    reg_path = arm / "launch.json"
    started = time.monotonic()
    deadline = started + 540.
    parent, child = socket.socketpair()
    proc = None
    summary = dict(arm=side, launch_id=f"{KEY}-{side}-01", directory=str(arm))
    result["arms"].append(summary)
    stop = None
    last = None
    timed_out = False
    try:
        with parent, child, (arm / "kit.log").open("xb") as log:
            argv = [str(python), "-B", "-u", str(script), "--worker", str(reg_path),
                    str(child.fileno()), "--output-dir", str(arm), *CLI]
            native_hashes = {str(path): digest(path) for path in native}
            expected_files = read(os.environ["RL_CONTRACT"])["inputs"]
            require(all(expected_files[path] == value for path, value in native_hashes.items()),
                    "arm native input changed after admission")
            source_fields = {name: source[name] for name in (
                "trajectory", "table_config", "initial_template", "model", "approach_settings",
                "executable", "libraries")}
            reg = dict(**source_fields, **summary, repo=str(repo), out=str(arm), parent_pid=os.getpid(),
                       launch_index=1 if side == "left" else 2, argv=argv, deadline=deadline,
                       start_hkt=now(), native_files=native_hashes, limits=LIMITS,
                       interpreter_sha256=digest(python), script_sha256=digest(script),
                       frozen_authority=sidecar)
            save(reg_path, reg)
            env = {**os.environ, "LANDING_V2_WORKER": "1", "PREFIX_REG_SHA": digest(reg_path)}
            proc = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, cwd=arm, env=env,
                                    pass_fds=(child.fileno(),), start_new_session=True)
            result["episodes"] += 1
            summary.update(pid=proc.pid, armed_at_hkt=reg["start_hkt"])
            save(arm / "spawned.json", dict(pid=proc.pid, ppid=os.getpid(), time_hkt=now(),
                                            registration_sha256=digest(reg_path)))
            save(arm / "parent-worker-process.json", process_identity(proc.pid))
            child.close()
            try:
                parent.sendall(b"A")
            except (BrokenPipeError, ConnectionResetError) as exc:
                if proc.wait(timeout=max(0, deadline - time.monotonic())) == 78:
                    raise AdmissionError(f"{side} pre-bootstrap T3 admission failed; see {log.name}") from exc
                raise
            with ExitStack() as stack:
                reader = None
                for key in event_keys():
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError("arm deadline before next event")
                    parent.settimeout(remaining)
                    tag = parent.recv(1)
                    if not tag:
                        break
                    require(tag == b"E", "invalid arm event message")
                    if reader is None:
                        reader = stack.enter_context((arm / "events.jsonl").open("rb"))
                    event = json.loads(reader.readline())
                    if key == (0, "boundary"):
                        solver_pid = read(arm / "solver-process.json")["process"]["pid"]
                        save(arm / "parent-solver-process.json", process_identity(solver_pid))
                    stop = interpret_event(reference, key, event, None if left is None else left[key])
                    if stop:
                        stop.update(arm=side, launch_id=summary["launch_id"], last_agreed=last,
                                    counts=operation_counts(arm))
                        save(arm / "first-stop.json", stop)
                        parent.sendall(b"N")
                        break
                    last = agreed_receipt(reference, key, event)
                    parent.sendall(b"Y")
            if proc is not None:
                proc.wait(timeout=max(0, deadline - time.monotonic()))
    except (TimeoutError, subprocess.TimeoutExpired) as exc:
        timed_out = True
        raise TimeoutError(f"{summary['launch_id']} wall deadline") from exc
    finally:
        if proc is not None:
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait(timeout=5)
            # A native guard can exit Isaac without executing the solver context manager.
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            elapsed = time.monotonic() - started
            durable_exit = dict(pid=proc.pid, exit=proc.returncode, elapsed_s=elapsed, time_hkt=now(),
                                timed_out=timed_out, last_agreed=last,
                                registration_sha256=digest(reg_path))
            # Kit fast shutdown can exit before Python resumes. The parent owns exit evidence.
            try:
                original = kit_log_path(arm / "kit.log", python)
                raw_log = original.read_bytes()
                with (arm / "kit-internal.log").open("xb") as copied:
                    copied.write(raw_log)
                    copied.flush()
                    os.fsync(copied.fileno())
                durable_exit["kit_internal_log"] = dict(
                    source=str(original), sha256=sha256(raw_log).hexdigest())
            except (ValueError, OSError) as exc:
                durable_exit["kit_log_error"] = str(exc)
            save(arm / "exit.json", durable_exit)
            summary.update(durable_exit)
            summary["counts"] = operation_counts(arm)
    if (arm / "admission-error.json").exists():
        raise AdmissionError(read(arm / "admission-error.json")["error"])
    if proc.returncode == 78:
        raise AdmissionError(f"{side} pre-bootstrap T3 admission failed; see {arm / 'kit.log'}")
    require(proc.returncode == 0 and (arm / "worker-preclose.json").is_file()
            and (arm / "worker-stop.json").is_file(), f"{side} worker exit or cleanup evidence")
    require(not timed_out and summary["elapsed_s"] <= 540, f"{side} wall limit")
    if stop:
        summary["stop"] = {**stop, "counts": summary["counts"]}
        return False
    require(last is not None and (last["tick"], last["event"]) == (STOP, "pre_reserve"),
            f"{side} incomplete event sequence")
    return True


def verify_pair(left, right):
    """Require two distinct native process trees and exact launch identities."""
    require(left["launch_id"] == KEY + "-left-01" and right["launch_id"] == KEY + "-right-01"
            and datetime.fromisoformat(left["ended_hkt"]) <= datetime.fromisoformat(right["started_hkt"])
            and len({left["worker_pid"], right["worker_pid"],
                     left["solver_pid"], right["solver_pid"]}) == 4, "distinct fresh processes")


def verify_saved_run(repo, contract):
    """Bind offline verification to the external T3 execution and frozen files."""
    stage = contract.parent
    out = stage / "output"
    gate, archive, reference, receipt, _ = load_reference(contract, repo)
    authority, _ = admit(stage, contract, repo, out, live=False)
    outer = read(stage / "execution.json")
    require(outer["started"] is True and outer["ok"] is True and outer["exit"] == 0
            and outer["output"] == str(out)
            and outer["attempt"] == read(stage / "started.json")["attempt"],
            "T3 external execution receipt")
    require(len(sys.argv) == 4 or not (out / "right").exists(), "right arm evidence omitted")
    events = None
    verified = []
    for side, name in zip(("left", "right"), sys.argv[2:]):
        arm = Path(name).resolve(strict=True)
        require(arm == out / side, "verification arm path or order")
        if (arm / "first-stop.json").is_file():
            require(side == "right" or len(sys.argv) == 3, "right arm exists after left stop")
            stop, identity = verify_stop(reference, arm, repo, contract, archive, authority, events)
            if verified:
                verify_pair(verified[0], identity)
            print(json.dumps(dict(outcome="SCIENTIFIC_STOP_VERIFIED", stop=stop, prior=verified)))
            return 0
        arm_receipt, events = verify_arm(gate, reference, arm, repo, contract, archive, authority, events)
        verified.append(arm_receipt)
    if len(verified) == 2:
        verify_pair(*verified)
    print(json.dumps(dict(outcome="SAME_SAME_PREFIX_VERIFIED" if len(verified) == 2 else
                          "LEFT_PREFIX_VERIFIED", archive=receipt, arms=verified,
                          negative_controls=negative_controls(reference, events))))
    return 0


def software_checks(reference, repo, contract, source):
    """Exercise evidence rejection using explicit software-only records in temporary storage."""
    cases = negative_controls(reference)
    for tick in range(STOP + 1):
        check_boundary_clock(dict(tick=tick, kind="boundary", science=reference.science((tick, "boundary"))))
    key = (73, "boundary")
    blank = dict(tick=73, kind="boundary", science=reference.science(key), hidden={})
    try:
        interpret_event(reference, key, blank, deepcopy(blank))
    except ValueError as exc:
        require(str(exc) == "tick 73 /hidden", "wrong missing hidden-state rejection")
        cases.append(dict(tick=73, field="/hidden", outcome="EVIDENCE_INCOMPLETE"))
    else:
        raise ValueError("jointly missing hidden state was accepted")
    with tempfile.TemporaryDirectory(prefix="software-only-stop-") as temp:
        arm = Path(temp) / "left"
        arm.mkdir()
        with (arm / "events.jsonl").open("xb") as log:
            append(log, dict(tick=0, kind="boundary", science=reference.science((0, "boundary")), hidden={}))
        with (arm / "native_solves.jsonl").open("xb") as log:
            for tag in ("reserve", "complete") * 2:
                append(log, dict(event=tag))
        for name in ("first-stop.json", "worker-stop.json"):
            save(arm / name, dict(stop=dict(status="SOFTWARE_ONLY_NEVER_NATIVE", physics_ticks=0),
                                 diagnostic_stop="SOFTWARE_ONLY_NEVER_NATIVE", tick=0,
                                 event="scheduler_return"))
        try:
            verify_stop(reference, arm, repo, contract, source, {})
        except ValueError as exc:
            require(str(exc) == "no registered T3 output binding", "wrong launch evidence rejection")
            cases.append(dict(fixture="SOFTWARE_ONLY_NEVER_NATIVE", outcome="EVIDENCE_INCOMPLETE"))
        else:
            raise ValueError("self-reported stop was accepted")
        # Try the tag-only counterexample again with both zero-operation ledgers present.
        (arm / "commands.jsonl").touch()
        (arm / "solvers.jsonl").touch()
        try:
            verify_ledgers(arm, LIMITS["command"], LIMITS["physics"], LIMITS["solver"], tick=0, solved=0)
        except KeyError as exc:
            require(exc.args == ("dt",), "wrong tagged-only ledger rejection")
            cases.append(dict(fixture="tag-only PhysX", outcome="EVIDENCE_INCOMPLETE"))
        else:
            raise ValueError("tag-only PhysX ledger was accepted")
    return cases


def main():
    """Run the formal owner entry point or opt into a purely offline verification."""
    repo = Path(os.environ["RL_REPO"]).resolve(strict=True)
    contract = Path(os.environ["RL_CONTRACT"]).resolve(strict=True)
    if sys.argv[1:] == ["--check"]:
        _, source, reference, receipt, _ = load_reference(contract, repo)
        print(json.dumps(dict(outcome="SOFTWARE_FIXTURES_PASS", archive=receipt,
                              negative_controls=software_checks(reference, repo, contract, source),
                              boundary_clocks_checked=STOP + 1, episodes=0, updates=0, physics_steps=0)))
        return 0
    if len(sys.argv) in (3, 4) and sys.argv[1] == "--verify":
        try:
            return verify_saved_run(repo, contract)
        except (OSError, ValueError, TypeError, KeyError, IndexError, AdmissionError) as exc:
            print(json.dumps(dict(outcome="EVIDENCE_INCOMPLETE", error=f"{type(exc).__name__}: {exc}")))
            return 1
    require(len(sys.argv) == 1, "unsupported runner arguments")
    stage = Path(os.environ["RL_STAGE"])
    out = Path(os.environ["RL_OUT"])
    python = Path(os.environ["RL_ISAAC_PYTHON"])
    result = dict(experiment_key=KEY, started_hkt=now(), episodes=0, updates=0, scored_episodes=0,
                  commit_wait_branches=0, wait_value_samples=0, unobservable=UNOBSERVABLE, arms=[])
    # Refuse to mutate a previously claimed output even on a rejected manual replay.
    require(not (out / "result.json").exists(), "stage result already exists")
    authority = False
    entered_arm = False
    try:
        sidecar, isolation = admit(stage, Path(os.environ["RL_CONTRACT"]), Path(os.environ["RL_REPO"]), out)
        save(out / "owner-claim.json", dict(identity=process_identity(os.getpid()), time_hkt=now(),
                                           authority_sha256=sidecar, isolation=isolation))
        authority = True
        gate, archive, reference, receipt, native = load_reference(contract, repo)
        result["archive"] = receipt
        result["negative_controls"] = negative_controls(reference)
        save(out / "reference-check.json", dict(archive=receipt, negatives=result["negative_controls"]))
        host_receipt(out, python, archive)
        save(out / "offline-assets.json", check_assets(python))
        entered_arm = True
        left_events = None
        left_identity = None
        for side in ("left", "right"):
            if not launch_arm(side, out, repo, python, archive, native, sidecar, reference,
                              left_events, result):
                stop, identity = verify_stop(
                    reference, out / side, repo, contract, archive, sidecar, left_events)
                if left_identity is not None:
                    verify_pair(left_identity, identity)
                result["outcome"] = ("DIAGNOSTIC_STOP" if stop["diagnostic_stop"]
                                     else "PREFIX_DIVERGENCE")
                break
            receipt, left_events = verify_arm(gate, reference, out / side, repo, contract, archive, sidecar, left_events)
            result["arms"][-1]["verified"] = receipt
            if side == "left":
                left_identity = receipt
        else:
            verify_pair(*(entry["verified"] for entry in result["arms"]))
            result["outcome"] = "SAME_SAME_PREFIX_VERIFIED"
            result["negative_controls"] = negative_controls(reference, left_events)
        result["ended_hkt"] = now()
        save(out / "result.json", result)
        return 0
    except Exception as exc:
        if authority:
            result.update(outcome="EVIDENCE_INCOMPLETE" if entered_arm and not isinstance(exc, AdmissionError)
                          else "ADMISSION_BLOCKED", error=f"{type(exc).__name__}: {exc}", ended_hkt=now())
            save(out / "result.json", result)
        raise


if __name__ == "__main__":
    if sys.argv[1:] == ["--usd-parser"]:
        print(json.dumps(parse_usd(Path(sys.executable))))
    elif sys.argv[1:] == ["--check-assets"]:
        print(json.dumps(check_assets(Path(os.environ["RL_ISAAC_PYTHON"]))))
    elif len(sys.argv) >= 2 and sys.argv[1] == "--worker":
        try:
            worker(Path(sys.argv[2]), int(sys.argv[3]))
        except AdmissionError as exc:
            print(f"ADMISSION_BLOCKED: {exc}", file=sys.stderr)
            sys.exit(78)
    else:
        sys.exit(main())
