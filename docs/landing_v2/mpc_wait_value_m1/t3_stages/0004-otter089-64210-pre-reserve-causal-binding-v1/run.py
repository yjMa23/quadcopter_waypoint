#!/usr/bin/env python3
"""Stage 0004 software runner for Otter 089 pre-reservation causal binding.

--check checks inputs, source order, and inherited software controls without
running the registered matrix. The frozen copy prints a digest binding the
candidate, script and fixture rules. Record frozen_admission_binding verbatim
in the independent T3 admission evidence.
--verify reopens the sealed case prefixes and recomputes decisions without
workers or historical log suffixes.
The argument-free entry is the single registered T3 software run. The native
worker body and parent supervisor share the callbacks, with no native CLI.
"""
import ast
import base64
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from datetime import datetime
from hashlib import sha256
import fcntl
import importlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time
import traceback
from types import SimpleNamespace


ROOT = Path("/home/wlsea1/.local/state/t3-rl-deployment")
CAMPAIGN = ROOT / "campaign"
STAGE = CAMPAIGN / "stages/0004"
PREVIOUS = STAGE.with_name("0003")
OLD_BUNDLE = PREVIOUS / "attempt-3/bundle.json"
OLD_SCRIPT = OLD_BUNDLE.with_name("run.py")
OLD_SHA = "08d973eab4d0f821325e60135aeecf4d3414c614b14bee486a903f90342185b3"
CONTRACT_SHA = "2de9e9b7e2ade03925308510f463ce07ba3497dee43f55a5887e5e8619543adb"
CAPTURE = ROOT / "ownership/contracts/capture-boundary-v1.json"
OWNER = ROOT / "ownership/rl.json"
GOAL = "RL_MPC_COMMIT_WAIT_VALUE_V1"
KEY = "otter089-64210-pre-reserve-causal-binding-v1"
BASE = "074cfcb1d071b35fa8ac7c73ce36b6afa39c09b7"
BASE_TREE = "9d90f5dc61b064d5adf0f55a768957f15e9101de"
CANDIDATE = "285d26b358ab409af9b227f4b044f8559347e22d"
TREE = "54ccfaed036b7356a0dcf89ccb684d7fce442617"
WALL = 1800
STOP = 221
RNG_TICK = 110
POSE_FIELDS = ("p", "v", "w", "q")
OBS_FIELDS = ("tick", "source_time_s", "arrival_time_s", "sensor_age_s", "body", "deck",
              "contact", "support", "target_offset_deck_m")
REQUEST_FIELDS = ("op", "observation", "previous_control")
BRIDGE = "source/quadcopter_waypoint/quadcopter_waypoint/landing_v2/mpc_wait_value/isaac_bridge.py"
LANDING = "scripts/landing"
MODULES = ("mpc_wait_value_adapter", "mpc_wait_value_terminal_diagnostic",
           "mpc_wait_value_approach", "mpc_wait_value_qualification_owner", "native_solve_budget_v1")
SOURCE_FILES = (BRIDGE, f"{LANDING}/_runtime.py", *(f"{LANDING}/{name}.py" for name in MODULES))
ARCHIVE_LOGS = ("replay/prefix.jsonl", "arrived_packets.jsonl", "responses.jsonl",
                "commands.jsonl", "native_solves.jsonl", "solvers.jsonl")
RAW_LEDGER_NAMES = ("commands.jsonl", "native_solves.jsonl", "solvers.jsonl")
ARM_LOGS = ("events.jsonl", "arrived_packets.jsonl", "responses.jsonl", "command-payloads.jsonl",
            "requests-wire.jsonl", "responses-wire.jsonl", "operation-trace.jsonl", "ack-seen.jsonl")
FIXTURE_LOGS = ("native_solves.jsonl", "original/prefix.jsonl",
                *(f"original/{name}" for name in RAW_LEDGER_NAMES))
NATIVE_HIDDEN = ("supervisor", "evaluator", "evaluator_events", "arrived_estimate",
                 "diagnostic_sample", "frozen_force", "frozen_torque")
ORIGINAL_FILES = {
    "replay/prefix.jsonl": "original/prefix.jsonl",
    "arrived_packets.jsonl": "arrived_packets.jsonl",
    "responses.jsonl": "responses.jsonl",
    **{name: f"original/{name}" for name in RAW_LEDGER_NAMES},
}
ARCHIVE_BY_LOCAL = {local: archived for archived, local in ORIGINAL_FILES.items()}
TIMES = dict(physics_s=.01, planning_s=.05, latency_s=.02, deadline_s=10., dwell_s=1.)
SCOPE = dict(otter="089", scene="w64210-i62210-d090", wave=64210, seed=62210,
             protocol="ISAAC089_NUMERICAL_V1", **TIMES)
BASE_COUNTS = dict(native_launches=0, native_commands=0, physx_reservations=0, physx_completions=0,
                   mpc_reservations=0, mpc_sends=0, mpc_responses=0, episodes=0, scored_episodes=0,
                   legal_pairs=0, wait_value_samples=0, updates=0)
FAULTS = {
    "source_time": dict(tick=216, event="request", field="/observation/source_time_s",
                        replacement_tick=221, before=2.14, after=2.19),
    "old_control": dict(tick=216, event="request", field="/previous_control", replacement_tick=211),
    "terminal": dict(tick=221, event="pre_reserve", field="/observation/source_time_s",
                     replacement_tick=216, before=2.19, after=2.14),
    "seed91": dict(tick=RNG_TICK, event="boundary", field="/science/rng/torch_cpu", seed=91),
}
CASES = (
    ("clean-left", (None,)), ("clean-pair", (None, None)),
    ("a-left", ("source_time",)), ("a-right", (None, "source_time")),
    ("a-both", ("source_time", "source_time")),
    ("b-left", ("old_control",)), ("b-right", (None, "old_control")),
    ("b-both", ("old_control", "old_control")),
    ("terminal-bad", ("terminal",)), ("rng-seed91-pair", (None, "seed91")),
)
RULES = dict(cases=CASES, faults=FAULTS, scope=SCOPE, source_tree=TREE,
             limits=dict(commands=221, physics=223, solver=44), stop_before_solve=STOP,
             serializer=dict(utf8=True, trailing_newline=True, allow_nan=False, separators=[",", ":"]),
             order=dict(request=REQUEST_FIELDS, observation=OBS_FIELDS, pose=POSE_FIELDS),
             shared_path=("RunnerCallbacks.run", "RunnerCallbacks.reserve_solver",
                          "RunnerCallbacks.emit", "supervise_arms", "decide", "ArmEvidence.bind_request"))
ORIGINS = dict(
    archive="Byte-for-byte prefix of the registered 64210 JSONL files and content-addressed RNG.",
    replay="Frozen scheduler and adapter with archive-backed plant and solver pipes. "
           "Event order, commands, reservations, TX/RX and stop are produced by the fixture.",
    requests_wire="Exact NumericalSession.observe writes to fixture OS pipes.",
    responses_wire="Exact reads from fixture OS pipes fed by compact encoding of archived response objects.",
    prefix="Byte-for-byte archived prefix except the declared seed-91 RNG reference and rebuilt chain.",
    pending_wire="Reconstructed production-order UTF-8 bytes, including one terminal newline.",
    absent="Unavailable native boundary fields are null in fixtures. PhysX and acados private state is unobserved.",
)
old = None


class MatrixFailure(ValueError):
    """Record a completed software observation that refutes a registered expectation."""


class Finding(ValueError):
    """Preserve an exact difference and its same-arm source references."""

    def __init__(self, difference, reason, proof=None):
        super().__init__(f"{difference['field']}: {reason}")
        self.difference = difference
        self.proof = proof


class BoundaryStop(Exception):
    """Unwind the actual scheduler before any following operation."""


def file_module(name, path):
    """Load one verified local Python file without executing its CLI."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_previous():
    """Reuse the reviewed attempt-3 validators and original evidence readers."""
    if sha256(OLD_SCRIPT.read_bytes()).hexdigest() != OLD_SHA:
        raise ValueError("attempt-3 runner SHA-256 differs")
    return file_module("otter089_attempt3", OLD_SCRIPT)


def git(repo, *args, data=None):
    """Read immutable Git objects or write only inside the scratch checkout."""
    argv = ["git", "-c", f"safe.directory={repo}", "-C", str(repo), *args]
    return subprocess.run(argv, input=data, capture_output=True, check=True, timeout=30,
                          env={**os.environ, "GIT_OPTIONAL_LOCKS": "0",
                               "GIT_LFS_SKIP_SMUDGE": "1", "GIT_TERMINAL_PROMPT": "0"}).stdout


def checkout_identity(repo):
    """Require an exact clean checkout and return its commit and tree."""
    head, tree = git(repo, "rev-parse", "HEAD", "HEAD^{tree}").decode().splitlines()
    old.require(not git(repo, "status", "--porcelain", "--untracked-files=all"), "RL_REPO is dirty")
    return head, tree


def verify_registration(contract, *, sealed_only=False):
    """Verify all registered inputs at admission and just static inputs at sealed replay."""
    old.checked_hash(contract, CONTRACT_SHA)
    reg = old.read(contract)
    plan = reg["plan"]
    expected = dict(kind="software", experimentKey=KEY, paths=[], maxEpisodes=0, maxUpdates=0,
                    wallSeconds=WALL, trainEvidence=[])
    old.require(reg["goal"] == GOAL and reg["base"] == BASE
                and all(plan[key] == value for key, value in expected.items()), "stage identity")
    old.require(len(plan["inputs"]) == len(reg["inputs"]) == 20
                and set(plan["inputs"]) == reg["inputs"].keys(), "registered input count or names")
    excluded = set()
    if sealed_only:
        old.checked_hash(CAPTURE, reg["inputs"][str(CAPTURE)])
        archive = Path(old.read(CAPTURE)["native"]) / "terminal_diagnostic"
        excluded = {str(archive / name) for name in ARCHIVE_LOGS}
    for path, expected_sha in reg["inputs"].items():
        if path not in excluded:
            old.checked_hash(path, expected_sha)
    owner = old.read(OWNER)
    old.require(owner["authority"] == "t3-research.service" and owner["goal"] == GOAL,
                "T3 research ownership")
    bundle = old.read(OLD_BUNDLE)
    old.require(bundle["ok"] is True and bundle["script"] == OLD_SHA
                and bundle["candidateCommit"] == CANDIDATE and bundle["tree"] == TREE
                and bundle["patch"] == old.PATCH_SHA and bundle["changed"] == [old.PATCH_PATH],
                "attempt-3 bundle identity")
    old.require(RULES["limits"] == dict(commands=old.LIMITS["command"], physics=old.LIMITS["physics"],
                                       solver=old.LIMITS["solver"]), "attempt-3 budget identity")
    return reg


@contextmanager
def restored_candidate(repo):
    """Materialize only the used paths of the exact prior tree in a temporary Git index."""
    head, tree = checkout_identity(repo)
    old.require((head, tree) in ((BASE, BASE_TREE), (CANDIDATE, TREE)), "unexpected RL_REPO identity")
    old.require(git(repo, "rev-parse", f"{CANDIDATE}^", f"{CANDIDATE}^{{tree}}").decode().splitlines()
                == [BASE, TREE], "prior candidate object identity")
    patch = git(repo, "diff", "--binary", "--no-ext-diff", "--no-textconv", BASE, CANDIDATE)
    old.require(patch == OLD_BUNDLE.with_name("change.patch").read_bytes(), "prior restoration patch differs")
    objects = git(repo, "rev-parse", "--path-format=absolute", "--git-path", "objects").decode().strip()
    with tempfile.TemporaryDirectory(prefix="otter089-source-", dir="/tmp") as tmp:
        target = Path(tmp)
        git(target, "init", "--quiet", "--template=")
        (target / ".git/objects/info/alternates").write_text(objects + "\n", encoding="utf-8")
        git(target, "sparse-checkout", "set", "--no-cone", "--stdin",
            data="".join(f"/{name}\n" for name in SOURCE_FILES).encode())
        git(target, "checkout", "--quiet", "--detach", CANDIDATE)
        old.require(old.candidate_source(target) == CANDIDATE, "restored source check")
        for name in SOURCE_FILES:
            old.require((target / name).read_bytes() == git(repo, "show", f"{TREE}:{name}"),
                        f"restored bytes at {name}")
        yield target


def frozen_binding(script, repo, reg):
    """Bind the independent review to the empty patch, worker source, and fixture rules."""
    bundle_path = script.with_name("bundle.json")
    bundle = old.read(bundle_path)
    patch = script.with_name("change.patch")
    old.require(script.parent.parent == STAGE and re.fullmatch(r"attempt-[1-3]", script.parent.name)
                and bundle["dir"] == str(script.parent)
                and bundle["ok"] is True and bundle["changed"] == [] and bundle["tree"] == BASE_TREE
                and bundle["candidateCommit"] == reg["base"] == BASE and patch.read_bytes() == b""
                and checkout_identity(repo) == (BASE, BASE_TREE), "stage 0004 freeze identity")
    old.checked_hash(script, bundle["script"])
    old.checked_hash(patch, bundle["patch"])
    binding = dict(registration_sha256=CONTRACT_SHA, bundle_sha256=old.digest(bundle_path),
                   script_sha256=bundle["script"], stage_tree=BASE_TREE, restored_tree=TREE,
                   baseline_script_sha256=OLD_SHA, fixture_rules_sha256=sha256(old.canonical(RULES)).hexdigest())
    return dict(**binding, frozen_admission_binding="otter089-causal-preflight-v1:"
                + sha256(old.canonical(binding)).hexdigest())


def authorize(stage, contract, repo, out, script, reg, binding):
    """Require the T3 admission, unique charge, live worker lock and protected mount."""
    old.require(stage == STAGE and contract == stage / "registration.json"
                and repo == CAMPAIGN / "candidate" and out == stage / "output" == Path.cwd(),
                "T3 worker paths")
    old.require(os.environ.get("RL_MAX_EPISODES") == os.environ.get("RL_MAX_UPDATES") == "0"
                and not (stage / "execution.json").exists() and not (out / "result.json").exists(),
                "T3 zero budget or prior settlement")
    admission = old.read(stage / "admission.json")
    charge_path = CAMPAIGN / "ledger" / (KEY + ".json")
    charge, started = old.read(charge_path), old.read(stage / "started.json")
    attempt = started["attempt"]
    old.require(type(attempt) is int and 1 <= attempt <= 3 and script.parent.name == f"attempt-{attempt}",
                "T3 worker attempt")
    unit = f"t3-rl-research-{stage.name}-{attempt}.service"
    old.require(admission["admit"] is True and type(admission["evidence"]) is str
                and binding["frozen_admission_binding"] in admission["evidence"]
                and charge["stage"] == stage.name and charge["attempt"] == attempt and charge["unit"] == unit
                and charge["kind"] == "software" and charge["episodesReserved"] == charge["updatesReserved"] == 0
                and charge["launchIdentity"] is None
                and datetime.fromisoformat(reg["registeredAt"]) <= datetime.fromisoformat(charge["reserved"])
                <= datetime.fromisoformat(started["time"]), "T3 review or unique software reservation")
    with (stage / "worker.lock").open("rb") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            pass
        else:
            raise ValueError("T3 worker lock is not held")
    cgroup = Path("/proc/self/cgroup").read_text().strip()
    old.require(cgroup.startswith("0::/") and cgroup.endswith("/" + unit), "T3 service cgroup")
    for path in (Path("/"), repo, stage, script, charge_path, OWNER, *map(Path, reg["inputs"])):
        old.require(os.statvfs(path).f_flag & os.ST_RDONLY, f"T3 input is writable: {path}")
    old.require(not (os.statvfs(out).f_flag & os.ST_RDONLY), "T3 output is not writable")
    return dict(unit=unit, cgroup=cgroup, network_namespace=old.no_network(),
                admission_sha256=old.digest(stage / "admission.json"), charge_sha256=old.digest(charge_path))


def dict_keywords(node):
    """Read the literal dict keyword order from a frozen production statement."""
    old.require(isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == "dict" and not node.args, "production dict expression")
    return tuple(item.arg for item in node.keywords)


def production_sources(repo):
    """Verify the source codec and load the exact scheduler, bridge and adapter."""
    adapter_path = repo / LANDING / "mpc_wait_value_adapter.py"
    observe = old.method_node(adapter_path, "observe", "NumericalSession")
    body = observe.body
    message = next(node for node in body if isinstance(node, ast.Assign)
                   and ast.unparse(node.targets[0]) == "message")
    payload = next(node for node in body if isinstance(node, ast.Assign)
                   and ast.unparse(node.targets[0]) == "payload")
    serializer = ast.parse(r"""(json.dumps(message, allow_nan=False, separators=(",", ":")) + "\n").encode()""",
                           mode="eval").body
    request = ast.parse('dict(op="observe", observation=observation, previous_control=prior_control)', mode="eval").body
    old.require(dict_keywords(message.value) == REQUEST_FIELDS and ast.dump(message.value) == ast.dump(request)
                and ast.dump(payload.value) == ast.dump(serializer), "production request codec")
    for method, owner, fields in (("observe", "IsaacMpcStep", OBS_FIELDS), ("state_record", None, POSE_FIELDS)):
        node = old.method_node(repo / BRIDGE, method, owner)
        old.require(isinstance(node.body[-1], ast.Return)
                    and dict_keywords(node.body[-1].value) == fields, f"production field order at {method}")
    modules = [importlib.import_module(name) for name in MODULES]
    for name, module in zip(MODULES, modules, strict=True):
        old.require(Path(module.__file__).resolve() == repo / LANDING / f"{name}.py",
                    f"production import at {name}")
    adapter, diagnostic, approach, owner, budget = modules
    return SimpleNamespace(adapter=adapter, scheduler=diagnostic.run_terminal_diagnostic,
                           validate_control=diagnostic.validated_control, Approach=approach.ObservedApproach,
                           Ledger=owner.DurableLedger, Budget=budget.NativeSolveBudget,
                           bridge=file_module("otter089_frozen_bridge", repo / BRIDGE),
                           files={name: old.digest(repo / name) for name in SOURCE_FILES})


def read_line(stream):
    """Read one complete JSONL line while preserving its original bytes."""
    raw = stream.readline()
    old.require(raw.endswith(b"\n"), f"missing or partial line in {stream.name}")
    return raw, json.loads(raw)


def write_bytes(stream, raw):
    """Make raw byte evidence visible and durable before releasing one event."""
    old.require(stream.write(raw) == len(raw), f"short evidence write to {stream.name}")
    stream.flush()
    os.fsync(stream.fileno())


def ordered_request(observation, control):
    """Rebuild the transport order from the independently bound observation and control."""
    ordered = {name: observation[name] for name in OBS_FIELDS}
    for side in ("body", "deck"):
        ordered[side] = {name: observation[side][name] for name in POSE_FIELDS}
    return dict(op="observe", observation=ordered, previous_control=control)


def check_equal(expected, actual, field, reason, proof=None):
    """Reject a raw-value mismatch at the precise differing path."""
    diff = old.first_difference(expected, actual, field)
    if diff:
        raise Finding(diff, reason, proof)


def archive_source():
    """Resolve the frozen native path from the capture boundary contract."""
    native = Path(old.read(CAPTURE)["native"])
    source = old.read(native / "terminal_diagnostic_registration.json")
    old.require(source["scene"] == SCOPE["scene"] == source["table_config"]["scenario_id"]
                and source["table_config"]["initial_state_seed"] == SCOPE["seed"]
                and source["mode"] == "TERMINAL_CONTROLLER_DIAGNOSTIC_V1"
                and source["scoring"] is False, "native archive scope")
    return native / "terminal_diagnostic", source


def load_model(source):
    """Use the registered model without opening an archived response or interval."""
    model = Path(source["model"])
    raw = model.read_bytes()
    old.require(sha256(raw).hexdigest() == source["files"][str(model)], "registered model digest")
    return json.loads(raw)


def limits(profile):
    """Rebuild the frozen prime and control bounds from the loaded model."""
    hover = [float(profile["mass_kg"]) * 9.81, 0., 0., 0.]
    return hover, dict(max_thrust_n=hover[0] * profile["max_thrust_weight_ratio"],
                       max_body_rate_radps=profile["max_body_rate_radps"])


class VectorRow(list):
    """Expose the single archived estimate row consumed by state_record."""

    def tolist(self):
        """Return the original finite numeric sequence in its original order."""
        return list(self)


def bridge_estimate(observation):
    """Give the production observation method its archived estimate fields."""
    poses = {
        side: SimpleNamespace(**{name: [VectorRow(observation[side][field])] for field, name in
                                zip(POSE_FIELDS, ("p_w", "v_w", "omega_w", "q_w"), strict=True)})
        for side in ("body", "deck")
    }
    return SimpleNamespace(**poses, valid=[True], age_s=[observation["sensor_age_s"]],
                           contact_estimate=[observation["contact"]],
                           qualified_support=[observation["support"]])


class ReplayPlant:
    """Advance the archive cursor while exercising the real SDK budget callbacks."""

    def __init__(self, worker, bridge):
        """Expose only the reset observation and the archive-backed physics guard."""
        self.worker, self.bridge = worker, bridge
        self.tick = 0
        self.packet_raw = self.packet = None
        self.next_prefix = read_line(worker.archive_logs["replay/prefix.jsonl"])
        self.observation = self.next_prefix[1]["state"]["causal"]
        self.prefix_history = bridge.PrefixHistory()

    def observe(self):
        """Use IsaacMpcStep.observe with a one-row archived estimate and no simulator."""
        self.env = SimpleNamespace(estimate=bridge_estimate(self.observation),
                                   vehicle=SimpleNamespace(r_dc_m=self.observation["target_offset_deck_m"]))
        return self.bridge.IsaacMpcStep.observe(self)

    def prefix(self, session, evidence_dir):
        """Materialize only this archived tick and its actual content-addressed RNG."""
        worker, tick = self.worker, self.tick
        raw, ancestor = self.next_prefix if tick == 0 else read_line(worker.archive_logs["replay/prefix.jsonl"])
        state = deepcopy(ancestor["state"])
        original_key = state["rng_state_sha256"]
        rng = old.read_rng_bytes(worker.archive, original_key)
        original_path = worker.path / "original" / (original_key + ".json")
        if not original_path.exists():
            with original_path.open("xb") as target:
                write_bytes(target, old.canonical(rng))
        altered = worker.factor == "seed91" and tick == RNG_TICK
        if altered:
            rng["torch_cpu"] = worker.replacements["seed91"]
            state["rng_state_sha256"] = sha256(old.canonical(rng)).hexdigest()
        rng_file = evidence_dir / "rng" / (state["rng_state_sha256"] + ".json")
        if not rng_file.exists():
            with rng_file.open("xb") as target:
                write_bytes(target, old.canonical(rng))
        receipt = self.prefix_history.append(tick, state)
        write_bytes(worker.logs["original/prefix.jsonl"], raw)
        if altered:
            old.save(worker.path / "mutation.json", dict(factor=worker.factor, rule=FAULTS[worker.factor],
                     original_rng_sha256=original_key, derived_rng_sha256=state["rng_state_sha256"],
                     original_prefix=ancestor["receipt"], derived_prefix=receipt))
            raw = old.canonical(dict(state=state, receipt=receipt)) + b"\n"
        else:
            check_equal(ancestor["receipt"], receipt, "/receipt", "unchanged archive prefix")
        with (evidence_dir / "prefix.jsonl").open("xb" if tick == 0 else "ab") as target:
            write_bytes(target, raw)
        check_equal(state["solver_state"], session.state_receipt(), "/state/solver_state",
                    "issued response prefix differs from the archive")
        return receipt

    def physics_step(self):
        """Generate one reservation and completion and retain their archived counterparts."""
        worker = self.worker
        worker.guard.pre(old.NATIVE_DT)
        worker.copy_original("native_solves.jsonl")
        worker.guard.post(old.NATIVE_DT)
        worker.copy_original("native_solves.jsonl")

    def advance(self, command):
        """Consume an interval only after the actual command gate and reservation."""
        self.worker.copy_original("commands.jsonl")
        self.physics_step()
        self.packet_raw, self.packet = read_line(self.worker.archive_logs["arrived_packets.jsonl"])
        self.tick += 1
        self.observation = self.packet["arrived"]
        record = self.packet["record"]
        check_equal(record["applied_control"], command["control"], "/science/control",
                    "scheduler chose a different applied control")
        check_equal(record["control_phase"], command["control_phase"], "/science/control_phase",
                    "scheduler chose a different applied phase")
        return packet_projection(self.packet)["record"]


def packet_projection(packet):
    """Project the one frozen compatibility field from the legacy packet."""
    record = packet["record"]
    if "capture_owned_next" not in record:
        old.require(type(record["supervisor_state"]) is int and record["supervisor_state"] < 2
                    and record["capture_owned"] is record["applied_terminal"] is False,
                    "legacy capture authority is unavailable")
        return dict(packet, record=dict(record, capture_owned_next=False))
    return packet


class ArchivePipe:
    """Supply prior archived responses behind real fixture request and response pipes."""

    def __init__(self, worker, stack):
        """Use real OS pipes without launching a solver or physics process."""
        self.worker = worker
        self.request_reader, self.request_writer = self.open_pipe(stack)
        self.response_reader, self.response_writer = self.open_pipe(stack)
        self.reply_line = self.reply = None

    @staticmethod
    def open_pipe(stack):
        """Manage both endpoints of one local unbuffered pipe."""
        reader, writer = os.pipe()
        return (stack.enter_context(os.fdopen(reader, "rb", buffering=0)),
                stack.enter_context(os.fdopen(writer, "wb", buffering=0)))

    def write(self, data):
        """Consume one request write and feed one archived response line."""
        tick = self.worker.plant.tick
        old.require(b"\n" not in data[:-1] and data.endswith(b"\n")
                    and len(data) <= os.fpathconf(self.request_writer.fileno(), "PC_PIPE_BUF"),
                    "fixture request pipe frame")
        size = self.request_writer.write(data)
        old.require(size == len(data) and self.request_reader.read(size) == data, "fixture request pipe bytes")
        self.worker.copy_original("solvers.jsonl")
        self.reply_line, self.reply = read_line(self.worker.archive_logs["responses.jsonl"])
        old.require(self.reply["observation"]["tick"] == tick, "archived response cursor")
        response = old.wire_request(self.reply["response"])
        old.require(len(response) <= os.fpathconf(self.response_writer.fileno(), "PC_PIPE_BUF")
                    and self.response_writer.write(response) == len(response), "fixture response pipe frame")
        return size

    def flush(self):
        """Expose the same flush used by NumericalSession.observe."""
        self.request_writer.flush()


class RecordedSolverInput:
    """Match the approved bytes at the adapter's actual input writer."""

    def __init__(self, callbacks, stream):
        self.callbacks = callbacks
        self.stream = stream

    def write(self, data):
        """Retain one successful write after its one approved reservation."""
        gate = self.callbacks
        old.require(gate.pending_wire == [data] and gate.solves.count == gate.sent_count + 1,
                    "adapter wire differs from authorized request")
        size = self.stream.write(data)
        old.require(size == len(data), "short solver write")
        gate.pending_wire.pop()
        write_bytes(gate.logs["requests-wire.jsonl"], data)
        gate.sent_count += 1
        gate.trace("send")
        return size

    def flush(self):
        """Flush the underlying input writer."""
        return self.stream.flush()

    def close(self):
        """Close the underlying input writer on native session exit."""
        return self.stream.close()


class RunnerCallbacks:
    """Own the attempt-3 scheduler callbacks for both native and replay arms."""

    def __init__(self, path, channel, deadline, logs, stack, production, plant, approach,
                 commands, guard, solves, *, boundary_details, write_packet, write_reply,
                 mutate_request=None, after_boundary=None):
        self.path, self.channel, self.deadline = path, channel, deadline
        self.logs, self.stack, self.production = logs, stack, production
        self.plant, self.approach = plant, approach
        self.commands, self.guard, self.solves = commands, guard, solves
        self.boundary_details, self.write_packet, self.write_reply = boundary_details, write_packet, write_reply
        self.mutate_request, self.after_boundary = mutate_request, after_boundary
        self.plant_advance = plant.advance
        self.prefix_reader = None
        self.pending_command, self.pending_wire, self.received_wire = [], [], bytearray()
        self.sent_count, self.last_reply = 0, None

    def emit(self, kind, tick, science, hidden=None, *, wire=None):
        """Persist the attempt-3 event and synchronously require a parent ACK."""
        event = dict(kind=kind, tick=tick, science=science)
        if hidden is not None:
            event["hidden"] = hidden
        if wire is not None:
            event["wire"] = wire
        old.append(self.logs["events.jsonl"], event)
        self.channel.settimeout(time_left(self.deadline))
        self.channel.sendall(b"E")
        answer = self.channel.recv(1)
        old.append(self.logs["ack-seen.jsonl"], dict(byte=answer.decode("ascii"),
                   **old.agreed_receipt((tick, kind), event)))
        if answer == b"N":
            raise BoundaryStop
        old.require(answer == b"Y", "parent gate disconnected")

    def trace(self, phase):
        """Record the exact queue and operation order for an admitted solve."""
        old.append(self.logs["operation-trace.jsonl"],
                   dict(tick=self.plant.tick, phase=phase, index=(self.plant.tick - 1) // 5 + 1))

    def boundary(self, packet, schedule):
        """Persist a prefix and emit the native boundary envelope before the next operation."""
        tick = self.plant.tick
        receipt = self.plant.prefix(self.session, self.path / "replay")
        if self.prefix_reader is None:
            self.prefix_reader = self.stack.enter_context((self.path / "replay/prefix.jsonl").open("rb"))
        _, row = read_line(self.prefix_reader)
        state = row["state"]
        old.require(row["receipt"] == receipt and state["tick"] == tick == self.commands.count
                    and self.guard.reserved == self.guard.completed == tick + 2
                    and state["raw"]["sdk_steps"] == tick + 2, f"boundary or ledger clock at {tick}")
        try:
            rng = old.read_rng_bytes(self.path, state.get("rng_state_sha256"))
        except (OSError, ValueError, TypeError, KeyError):
            rng = None
        detail, hidden = self.boundary_details(tick)
        hidden = dict(**hidden, approach=self.approach.state_receipt(), scheduler=schedule)
        self.emit("boundary", tick, dict(state=state, packet=packet, rng=rng, **detail), hidden)
        if self.after_boundary is not None and tick % 5 == 0:
            self.after_boundary(tick)

    def on_tick(self, record, observation):
        """Persist the completed interval at the actual diagnostic scheduler callback."""
        advance = sys._getframe(1)
        scheduler = advance.f_back
        old.require(scheduler.f_code is self.production.scheduler.__code__ and advance.f_code.co_name == "advance",
                    "unexpected terminal scheduler callback")
        local = scheduler.f_locals
        packet = dict(record=record, arrived=observation, source_time_s=observation["source_time_s"],
                      arrival_time_s=record["time_s"], sensor_age_s=observation["sensor_age_s"],
                      collision_manifold=record["contact_points"])
        self.write_packet(packet)
        self.boundary(packet, dict(ownership=local["ownership"], handoff_tick=local["handoff_tick"],
                                   capture_owned=local["capture_owned"], prior_in_scheduler=local["prior"],
                                   advanced_control=advance.f_locals["control"], phase=advance.f_locals["phase"]))

    def enter_command(self, tick):
        """Bind the scheduler reservation to the actual plant interface."""
        time_left(self.deadline)
        old.require(not self.pending_command and tick == self.plant.tick == self.commands.count,
                    "native command cursor")
        self.pending_command.append(tick)

    def advance_command(self, command):
        """Require the command ACK before recording the operation or entering the plant."""
        tick = self.plant.tick
        old.require(self.pending_command == [tick], "unscheduled plant command")
        self.emit("command", tick, command)
        old.append(self.logs["command-payloads.jsonl"], dict(tick=tick, command=command))
        self.commands.reserve(self.pending_command.pop())
        return self.plant_advance(command)

    def reserve_solver(self, tick):
        """Intercept the real reserve entry and require causal approval before any side effect."""
        scheduler = sys._getframe(1)
        old.require(scheduler.f_code is self.production.scheduler.__code__, "unexpected solver scheduler")
        old.require(tick == self.plant.tick and (tick == STOP or tick in old.TICKS)
                    and self.solves.count == (tick - 1) // 5 and self.sent_count == self.solves.count
                    and not self.pending_wire, "unexpected solver cursor or pending wire")
        actual = scheduler.f_locals
        request = dict(op="observe", observation=actual["observation"], previous_control=actual["prior"])
        terminal = tick == STOP
        kind = "pre_reserve" if terminal else "request"
        witness = {}
        if terminal:
            witness = dict(observation=deepcopy(actual["observation"]), prior_control=list(actual["prior"]),
                           ownership=actual["ownership"], handoff_tick=actual["handoff_tick"],
                           capture_owned=actual["capture_owned"], approach_calls=self.approach.calls,
                           solver_state=self.session.state_receipt(), last_solver_receipt=self.last_reply,
                           solver_reserved=self.solves.count, commands_reserved=self.commands.count,
                           native_reserved=self.guard.reserved, native_completed=self.guard.completed,
                           requests_sent=self.sent_count)
        if self.mutate_request is not None:
            self.mutate_request(tick, kind, request)
        wire = old.wire_request(request)
        self.emit(kind, tick, dict(**witness, message=request, wire=wire.decode("utf-8")))
        if terminal:
            raise BoundaryStop
        self.pending_wire.append(wire)
        self.trace("queue")
        self.solves.reserve(tick)
        self.trace("reserve")

    def on_solve(self, observation, prior, response, control, ownership):
        """Retain the exact response and wait for approval before applying a candidate."""
        self.last_reply = dict(observation=observation, prior_control=prior, response=response,
                               validated_u0=control, ownership_before=ownership)
        self.write_reply(self.last_reply)
        self.trace("response")
        raw = bytes(self.received_wire)
        self.received_wire.clear()
        self.emit("response", self.plant.tick, self.last_reply, wire=raw.decode("utf-8"))

    def run(self, session, prior, bounds):
        """Enter the actual diagnostic once and unwind both ACK and tick-221 stops."""
        self.session = session
        self.plant.advance = self.advance_command
        session.process.stdin = RecordedSolverInput(self, session.process.stdin)
        handlers = dict(reserve_command=self.enter_command, reserve_solver=self.reserve_solver,
                        on_tick=self.on_tick, on_solve=self.on_solve)
        with old.capture_solver_stdout(self.production.adapter, session.process.stdout,
                                       self.logs["responses-wire.jsonl"], self.received_wire):
            try:
                self.boundary(None, dict(ownership="APPROACH", handoff_tick=None, capture_owned=False,
                                        prior_in_scheduler=prior, advanced_control=None, phase=None))
                result = self.production.scheduler(self.plant, session, self.approach,
                                                   prior, bounds, handlers,
                                                   check_deadline=lambda: time_left(self.deadline))
            except BoundaryStop:
                result = dict(status="GATED_STOP", physics_ticks=self.plant.tick)
        return dict(stop=result, state=session.state_receipt(), pending=len(self.pending_wire),
                    pending_command=len(self.pending_command), commands=self.commands.count,
                    physics_reserved=self.guard.reserved, physics_completed=self.guard.completed,
                    solver_reserved=self.solves.count, sent=self.sent_count, approach_calls=self.approach.calls)


def arm_streams(path, stack, names):
    """Create each arm log exclusively and keep it open for the worker."""
    return {name: stack.enter_context((path / name).open("xb")) for name in names}


class FixtureWorker:
    """Provide archive-backed effects to the same callbacks as the native worker."""

    def __init__(self, path, channel, production, archive, source, factor, replacements, deadline, stack):
        """Supply the archived plant and solver pipe and use the real caps."""
        self.path, self.archive, self.factor, self.replacements = path, archive, factor, replacements
        self.archive_logs = {name: stack.enter_context((archive / name).open("rb")) for name in ARCHIVE_LOGS}
        (path / "replay/rng").mkdir(parents=True)
        (path / "original").mkdir()
        self.logs = arm_streams(path, stack, (*ARM_LOGS, *FIXTURE_LOGS))
        self.plant = ReplayPlant(self, production.bridge)
        commands = production.Ledger(path / "commands.jsonl", old.LIMITS["command"], "command")
        stack.callback(commands.close)
        solves = production.Ledger(path / "solvers.jsonl", old.LIMITS["solver"], "solver")
        stack.callback(solves.close)
        self.guard = production.Budget(old.LIMITS["physics"],
                                       lambda row: old.append(self.logs["native_solves.jsonl"], row),
                                       self.deny_physics)
        self.pipe = ArchivePipe(self, stack)

        class ReplaySession(production.adapter.NumericalSession):
            """Run the inherited production IO methods with local pipes."""

            def __init__(session):
                session.process = SimpleNamespace(stdin=self.pipe, stdout=self.pipe.response_reader)
                session.binary_sha256 = source["files"][source["executable"]]
                session.last_tick, session.transcript, session.failed = None, sha256(), False

        self.session = ReplaySession()
        profile = load_model(source)
        self.hover, self.bounds = limits(profile)
        self.callbacks = RunnerCallbacks(
            path, channel, deadline, self.logs, stack, production, self.plant,
            production.Approach(profile, source["approach_settings"]), commands, self.guard, solves,
            boundary_details=self.boundary_details, write_packet=self.write_packet,
            write_reply=self.write_reply, mutate_request=self.mutate_request)

    @staticmethod
    def deny_physics(code):
        """Return a software error if the actual budget guard denies another count."""
        raise RuntimeError(f"fixture physics ledger denied an operation ({code})")

    def copy_original(self, name):
        """Retain an exact archived operation record only when it is reached."""
        raw, _ = read_line(self.archive_logs[name])
        write_bytes(self.logs[ORIGINAL_FILES[name]], raw)

    @staticmethod
    def boundary_details(tick):
        """Keep the native envelope and explicitly mark unavailable original fields."""
        detail = dict(gym=None)
        if tick == 0:
            detail.update(reset=None, gym_startup=None)
        return detail, dict.fromkeys(NATIVE_HIDDEN)

    def write_packet(self, packet):
        """Retain the byte-exact legacy row corresponding to the native-shaped event."""
        check_equal(packet_projection(self.plant.packet), packet, "/science/packet",
                    "fixture callback and arrived original disagree")
        write_bytes(self.logs["arrived_packets.jsonl"], self.plant.packet_raw)

    def write_reply(self, reply):
        """Retain the byte-exact reply consumed by the adapter at this event."""
        check_equal(self.pipe.reply, reply, "/science", "scheduler reply differs from archived original")
        write_bytes(self.logs["responses.jsonl"], self.pipe.reply_line)

    def mutate_request(self, tick, kind, request):
        """Modify only the current adapter operands after constructing the outbound object."""
        rule = FAULTS.get(self.factor)
        if rule is None or self.factor == "seed91" or (tick, kind) != (rule["tick"], rule["event"]):
            return
        original = deepcopy(request)
        if self.factor == "old_control":
            request["previous_control"][:] = self.replacements[self.factor]
        else:
            request["observation"]["source_time_s"] = self.replacements[self.factor]
        old.save(self.path / "mutation.json", dict(factor=self.factor, rule=rule, before=original,
                 after=request, before_wire=old.wire_request(original).decode("utf-8"),
                 after_wire=old.wire_request(request).decode("utf-8")))

    def run(self):
        """Account for the two archived reset steps and enter the shared runner."""
        self.plant.physics_step()
        self.plant.physics_step()
        settlement = self.callbacks.run(self.session, self.hover, self.bounds)
        old.save(self.path / "worker-stop.json", settlement)


def require_native_admission():
    """Keep the retained native integration unavailable in the software contract."""
    global old
    if old is None:
        old = load_previous()
    stage = Path(os.environ["RL_STAGE"]).resolve(strict=True)
    contract = Path(os.environ["RL_CONTRACT"]).resolve(strict=True)
    old.require(contract == stage / "registration.json", "native registration path")
    reg = old.read(contract)
    old.require(reg["goal"] == GOAL and reg["plan"]["kind"] == "simulation"
                and old.read(stage / "admission.json")["admit"] is True,
                "native work requires a separate admitted T3 simulation")


def native_worker(reg, out, repo, channel_fd, identify):
    """Run the attempt-3 worker body after a separately admitted native launch.

    The software dispatcher exposes no native launcher or worker argument.
    The admitted launcher supplies its validated arm, process and launch records.
    """
    require_native_admission()
    old.source_paths(repo)
    production = production_sources(repo)
    from _runtime import bootstrap
    from native_solve_budget_v1 import create_worker_guard

    def before_make(cfg):
        """Use the attempt-3 pre-construction hook and record actual seeding."""
        from isaaclab.envs.utils.spaces import sample_space, spec_to_gym_space
        import gymnasium as gym

        old.require(not startup, "repeated before_make hook")
        old.verify_lab_modules()
        python = Path(sys.executable)
        inputs = old.read(os.environ["RL_CONTRACT"])["inputs"]
        identity = old.torch_backend_identity(python, inputs)
        old.verify_torch_backend(identity, old.read(out.parent / "torch-cpu-backend.json"))
        old.save(out / "torch-backend.json", identity)
        startup["packages_before_make"] = old.package_modules(python, old.record_paths(python, inputs))
        startup["seeded"] = old.seed_spaces(cfg, spec_to_gym_space)
        startup["cfg"] = cfg
        sample_code = gym.spaces.Box.sample.__code__
        initializer_code = sample_space.__code__

        def observe_initializer(frame, event, arg):
            """Observe the action initializer's temporary Box without advancing its RNG."""
            if (event in ("call", "return") and frame.f_code is sample_code
                    and frame.f_back.f_code is initializer_code):
                init_sampler[event] = old.box_record(frame.f_locals["self"], "action", batch=True)

        sys.setprofile(observe_initializer)

    def inspect_spaces():
        """Read the actual spaces and preserve any absent generator."""
        return old.gym_spaces(env, startup["cfg"])

    def boundary_details(tick):
        """Keep the native Gym, estimator, supervisor and evaluator evidence."""
        old.require(task.evaluator.durations[2] == 1.0 and task.cfg.episode_length_s == 10.0,
                    f"native deadline or dwell at tick {tick}")
        detail = dict(gym=inspect_spaces())
        if tick == 0:
            detail.update(reset=reset_evidence, gym_startup=dict(seeded=startup["seeded"],
                          after_make=startup["after_make"], action_sampler=init_sampler))
        hidden = serial(dict(
            supervisor=vars(task.supervisor),
            evaluator={key: value for key, value in vars(task.evaluator).items()
                       if key != "terminal_events"},
            evaluator_events=vars(task.evaluator.terminal_events),
            arrived_estimate=task.estimate,
            diagnostic_sample=plant._diagnostic_sample,
            frozen_force=plant._frozen_force,
            frozen_torque=plant._frozen_torque))
        return detail, hidden

    def active_renderer():
        """Bind Kit's actual renderer and the approved offline assets before constructing the task."""
        import ctypes
        sys.stdout.flush()
        ctypes.CDLL(None).fflush(None)
        old.save(out / "kit-renderer.json", old.renderer(out / "kit.log"))
        import carb
        settings = carb.settings.get_settings()
        for key in ("cloud", "default"):
            settings.set(f"/persistent/isaac/asset_root/{key}", str(old.ASSET_ROOT))
        from isaaclab.sim import GroundPlaneCfg
        from isaaclab_assets import CRAZYFLIE_CFG
        paths = dict(robot=CRAZYFLIE_CFG.spawn.usd_path, grid=GroundPlaneCfg().usd_path)
        old.require(paths == dict(robot=str(old.ASSET_ROOT / old.ROBOT_USD),
                                  grid=str(old.ASSET_ROOT / old.GRID_USD)), "native asset paths")
        old.save(out / "asset-paths.json", dict(paths=paths, manifest_sha256=old.ASSET_MANIFEST_SHA))

    def frame(tick):
        """Record the existing RGB cadence with no extra physical steps."""
        from PIL import Image
        before = guard.reserved, guard.completed, task.sim.current_time_step_index, plant.tick
        for _ in range(12):
            time_left(reg["deadline"])
            task.sim.render()
            rgb = task.render(recompute=True)
            if rgb is not None and rgb.shape == (720, 1280, 3) and rgb.any():
                break
        old.require(before == (guard.reserved, guard.completed, task.sim.current_time_step_index, plant.tick)
                    and rgb is not None and rgb.shape == (720, 1280, 3) and rgb.any()
                    and str(rgb.dtype) == "uint8", "native render-clock or RGB mismatch")
        name = f"frame-{tick:04d}.png"
        Image.fromarray(rgb).save(out / name)
        old.append(logs["frames.jsonl"], dict(tick=tick, time_s=tick * .01, path=name,
                                             sha256=old.digest(out / name)))

    startup, init_sampler = {}, {}
    app = env = None
    try:
        with ExitStack() as stack:
            channel = stack.enter_context(socket.socket(fileno=channel_fd))
            os.set_inheritable(channel_fd, False)
            guard = create_worker_guard(out / "native_solves.jsonl", old.LIMITS["physics"])
            commands = production.Ledger(out / "commands.jsonl", old.LIMITS["command"], "command")
            stack.callback(commands.close)
            solves = production.Ledger(out / "solvers.jsonl", old.LIMITS["solver"], "solver")
            stack.callback(solves.close)
            logs = arm_streams(out, stack, (*ARM_LOGS, "frames.jsonl", "solver.stderr"))
            time_left(reg["deadline"])
            profiler = sys.getprofile()
            try:
                _, app, env = bootstrap(pre_solve_guard=guard, initial_profile="combined_warm",
                                        after_launch=active_renderer, before_make=before_make)
            finally:
                sys.setprofile(profiler)
            old.verify_lab_modules()
            startup["after_make"] = inspect_spaces()
            old.check_space_observation(startup["after_make"], startup["seeded"])
            import numpy as np
            import PIL
            from quadcopter_waypoint.landing_v2.mpc_wait_value.isaac_bridge import IsaacMpcStep, serial
            from quadcopter_waypoint.landing_v2.vessel_deck_table import VesselDeckTable
            import omni.usd

            layer_paths = sorted({layer.realPath for layer in omni.usd.get_context().get_stage().GetUsedLayers()
                                  if layer.realPath})
            relevant = {str(old.ASSET_ROOT / name) for name in old.read(old.ASSET_MANIFEST)["artifacts"]
                        if name.endswith(".usd")}
            old.require(relevant.issubset(layer_paths), "missing active offline USD layers")
            old.save(out / "usd-layers.json", layer_paths)
            old.save(out / "modules.json", old.verify_origins(repo))
            old.save(out / "packages-before-make.json", startup["packages_before_make"])
            task = env.unwrapped
            with np.load(reg["trajectory"], allow_pickle=False) as data:
                table = VesselDeckTable(data["time_s"], data["com_pose"], data["com_twist"], reg["table_config"])
            task.set_profile("otter_source_v1", [62210], vessel_trajectory=table,
                             vessel_initial_template=old.read(reg["initial_template"]))
            time_left(reg["deadline"])
            observations, extras = env.reset(seed=62210)
            reset_evidence = dict(observations={name: old.tensor_record(value)
                                               for name, value in observations.items()},
                                  extras=serial(extras), action_init=old.tensor_record(task.actions))
            old.save(out / "gym-startup.json", dict(seeded=startup["seeded"], after_make=startup["after_make"],
                     action_sampler=init_sampler, after_reset=inspect_spaces(), reset=reset_evidence))
            profile = old.read(reg["model"])
            plant = IsaacMpcStep(task, profile, diagnostic_terminal=True)
            approach = production.Approach(profile, reg["approach_settings"])
            prior = [float(task.mass) * 9.81, 0., 0., 0.]
            bounds = dict(max_thrust_n=prior[0] * profile["max_thrust_weight_ratio"],
                          max_body_rate_radps=profile["max_body_rate_radps"])
            callbacks = RunnerCallbacks(
                out, channel, reg["deadline"], logs, stack, production, plant, approach, commands, guard, solves,
                boundary_details=boundary_details,
                write_packet=lambda packet: old.append(logs["arrived_packets.jsonl"], packet),
                write_reply=lambda reply: old.append(logs["responses.jsonl"], reply),
                after_boundary=frame)
            start = old.now()
            with production.adapter.NumericalSession(reg["executable"], logs["solver.stderr"]) as session:
                identity = old.solver_identity(session, reg)
                old.save(out / "solver-process.json", dict(**identity, start_hkt=start, identified_hkt=old.now()))
                settlement = callbacks.run(session, prior, bounds)
            old.require(session.process.returncode == 0, "numerical session exit")
            time_left(reg["deadline"])
            python = Path(sys.executable)
            inputs = old.read(os.environ["RL_CONTRACT"])["inputs"]
            old.save(out / "package-modules.json", old.package_modules(python, old.record_paths(python, inputs)))
            old.save(out / "worker-stop.json", settlement)
            old.save(out / "native-exit.json", dict(solver_exit=session.process.returncode, time_hkt=old.now()))
    finally:
        failed = sys.exc_info()[0] is not None
        try:
            if env is not None:
                env.close()
            if not failed:
                old.save(out / "worker-preclose.json", dict(identity=identify, time_hkt=old.now(),
                         completion_sha256=old.digest(out / "worker-stop.json")))
        finally:
            if app is not None:
                app.close()


def time_left(deadline):
    """Raise before losing the enclosing T3 wall clock and bound IPC waits."""
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("software stage wall deadline")
    return min(60., remaining)


def child_main(path, channel, production, archive, source, factor, replacements, deadline):
    """Run the software worker and retain exceptions before closing its ACK channel."""
    try:
        with channel, ExitStack() as stack:
            FixtureWorker(path, channel, production, archive, source, factor, replacements, deadline, stack).run()
    except BaseException as exc:
        old.save(path / "worker-error.json", dict(type=type(exc).__name__, message=str(exc),
                 traceback=traceback.format_exc()))
        return 1
    return 0


class ArmEvidence:
    """Reconstruct each arm from its own incremental logs, including after a restart."""

    def __init__(self, path, production, source, rng_check, stack, *, fixture=False, archive=None):
        """Start from reset with same-arm cursors and optional online provenance checks."""
        old.require(path.resolve(strict=True) == path and path.name in ("left", "right"), "arm path identity")
        self.path, self.production, self.rng_check, self.stack = path, production, rng_check, stack
        self.scope = dict(case=path.parent.name, arm=path.name)
        self.fixture = fixture
        self.streams, self.positions, self.checked_rng = {}, {}, {}
        self.archive, self.originals = archive, {}
        self.chain, self.original_chain, self.transcript = sha256(), sha256(), sha256()
        self.binary = source["files"][source["executable"]]
        self.trajectory = source["table_config"]["registered_table"]["sha256"]
        profile = load_model(source)
        self.hover, self.limits = limits(profile)
        self.model = sha256(old.canonical(profile)).hexdigest()
        self.archive_budget = source["budget"]
        self.last = self.boundary_event = self.boundary_links = self.command = self.request = None
        self.last_reply = self.last_solver_tick = None
        self.offer_ref = self.applied_interval = None
        self.approach = production.Approach(profile, source["approach_settings"])
        self.ownership, self.handoff = "APPROACH", None
        self.control, self.phase = self.hover, "DIAGNOSTIC_HOVER_PRIME"

    def stream(self, name):
        """Open one bounded-arm log on first use and keep an ordered read cursor."""
        if name not in self.streams:
            path = self.path / name
            old.require(path.resolve(strict=True) == path and path.is_file(), f"nonlocal arm path {name}")
            self.streams[name] = self.stack.enter_context(path.open("rb"))
        return self.streams[name]

    def line(self, name):
        """Return the raw row and an arm-relative, one-based content reference."""
        raw, row = read_line(self.stream(name))
        number = self.positions.get(name, 0) + 1
        self.positions[name] = number
        ref = dict(path=name, line=number, sha256=sha256(raw).hexdigest())
        if self.archive is not None and name in ARCHIVE_BY_LOCAL:
            if name not in self.originals:
                original = self.archive / ARCHIVE_BY_LOCAL[name]
                self.originals[name] = self.stack.enter_context(original.open("rb"))
            # Only consume the counterpart already captured at this event.
            original = self.originals[name].readline()
            old.require(raw == original, f"{self.scope['arm']} {name} original differs at line {number}")
        return raw, row, ref

    def offer(self):
        """Read the event the worker persisted before requesting a gate byte."""
        raw, event, self.offer_ref = self.line("events.jsonl")
        old.require(raw == old.canonical(event) + b"\n", "worker event encoding")
        return event

    def session(self):
        """Rebuild the numerical adapter state from responses already seen in order."""
        return dict(binary_sha256=self.binary, last_tick=self.last_solver_tick, failed=False,
                    accepted_transcript_sha256=self.transcript.hexdigest())

    def ledger(self, operation, tick, index):
        """Check the worker reservation and, for fixtures, the corresponding archive row."""
        name = operation + "s.jsonl"
        _, row, ref = self.line(name)
        expected = dict(event="reserve", operation=operation, tick=tick, count=index,
                        limit=old.LIMITS[operation])
        check_equal(expected, row, "/" + name, "worker reservation")
        archived_ref = None
        if self.fixture:
            _, archived, archived_ref = self.line(ORIGINAL_FILES[name])
            archive_limit = self.archive_budget["command_steps" if operation == "command" else "solver_calls"]
            check_equal(dict(expected, limit=archive_limit), archived, "/original/" + name,
                        "archived reservation")
        return ref, archived_ref

    def physics(self, step):
        """Consume exactly one pre/post pair on the reserved physics grid."""
        for phase, completed in (("reserve", step - 1), ("complete", step)):
            _, row, _ = self.line("native_solves.jsonl")
            expected = dict(event=phase, reserved=step, completed=completed,
                            limit=old.LIMITS["physics"], dt=old.NATIVE_DT)
            check_equal(expected, row, "/native_solves.jsonl", "worker physics ledger")
            if self.fixture:
                _, original, _ = self.line("original/native_solves.jsonl")
                check_equal(dict(expected, limit=self.archive_budget["native_solves"]), original,
                            "/original/native_solves.jsonl", "archived physics ledger")

    def bind_archived_prefix(self, tick, raw, state, rng):
        """Prove the fixture boundary's derivation from its original state and RNG."""
        original_raw, original, original_ref = self.line("original/prefix.jsonl")
        original_state = original["state"]
        self.original_chain.update(tick.to_bytes(8, "big") + sha256(old.canonical(original_state)).digest())
        old.require(original["receipt"] == {"tick": tick, "sha256": self.original_chain.hexdigest()},
                    f"archived boundary chain at {tick}")
        original_key, key = original_state["rng_state_sha256"], state["rng_state_sha256"]
        check_equal(dict(original_state, rng_state_sha256=key), state, "/science/state",
                    "unexpected change to the original boundary state")
        if original_key == key:
            old.require(original_raw == raw, "unchanged prefix row bytes")
        old.require(type(original_key) is str and re.fullmatch(r"[0-9a-f]{64}", original_key),
                    "original RNG reference")
        original_rng = self.path / "original" / (original_key + ".json")
        old.require(original_rng.resolve(strict=True) == original_rng, "original RNG path")
        before = original_rng.read_bytes()
        old.require(sha256(before).hexdigest() == original_key, "original RNG file digest")
        check_equal(dict(json.loads(before), torch_cpu=rng["torch_cpu"]), rng, "/science/rng",
                    "only Torch CPU may differ in the recovered state witness")
        return dict(original_prefix_row=original_ref, original_rng_sha256=original_key)

    def check_boundary_details(self, event):
        """Check the preserved native fields or the explicit fixture availability."""
        tick, science, hidden = event["tick"], event["science"], event["hidden"]
        detail = " reset gym_startup" if tick == 0 else ""
        old.exact_keys(science, "state packet rng gym" + detail, "/science")
        old.exact_keys(hidden, "approach scheduler " + " ".join(NATIVE_HIDDEN), "/hidden")
        if self.fixture:
            old.require(all(science[name] is None for name in ("gym" + detail).split())
                        and all(hidden[name] is None for name in NATIVE_HIDDEN),
                        "fixture boundary exposes only archived or rebuilt state")
        else:
            old.check_event_fields((tick, "boundary"), event)
        record = science["packet"]["record"] if tick else None
        prior = self.applied_interval[1] if self.applied_interval is not None else self.hover
        expected = dict(ownership=self.ownership, handoff_tick=self.handoff, capture_owned=False,
                        prior_in_scheduler=prior, advanced_control=record["applied_control"] if record else None,
                        phase=self.phase if tick else None)
        check_equal(expected, hidden["scheduler"], "/hidden/scheduler", "boundary scheduler state")
        check_equal(self.approach.state_receipt(), hidden["approach"], "/hidden/approach",
                    "independently rebuilt approach state")

    def bind_boundary(self, event):
        """Verify raw state, rolling digests, arrival times and the completed command."""
        tick, science = event["tick"], event["science"]
        state = science["state"]
        raw, prefix, prefix_ref = self.line("replay/prefix.jsonl")
        state_digest = sha256(old.canonical(state))
        self.chain.update(tick.to_bytes(8, "big") + state_digest.digest())
        receipt = dict(tick=tick, sha256=self.chain.hexdigest())
        check_equal(dict(receipt=receipt, state=state), prefix, "/replay/prefix.jsonl", "boundary prefix row")
        key = state["rng_state_sha256"]
        rng = old.read_rng_bytes(self.path, key)
        check_equal(rng, science["rng"], "/science/rng", "RNG differs from same-arm file")
        archived = self.bind_archived_prefix(tick, raw, state, rng) if self.fixture else {}
        if key not in self.checked_rng:
            self.checked_rng[key] = old.validate_rng(rng, key, self.rng_check)
        self.check_boundary_details(event)
        old.check_native_state(state)
        old.check_observation(state["causal"], "/science/state/causal")
        old.check_boundary_clock(event)
        old.require(state["scene_seed"] == [SCOPE["seed"]] and state["environment_seed"] == SCOPE["seed"]
                    and state["trajectory_sha256"] == self.trajectory and state["model_sha256"] == self.model,
                    "scene, seed, trajectory or model differs")
        check_equal(self.session(), state["solver_state"], "/science/state/solver_state",
                    "boundary session does not match previous accepted replies")
        links = dict(**self.scope, **archived, prefix_row=prefix_ref, boundary_event=self.offer_ref,
                     prefix_receipt=receipt, state_sha256=state_digest.hexdigest(), rng_sha256=key)
        if tick:
            links.update(self.bind_interval(event))
        else:
            old.require(science["packet"] is None and self.last is None, "nonempty reset")
            self.physics(1)
            self.physics(2)
        self.boundary_event, self.boundary_links = event, links
        return dict(evidence=links, recovered_torch_cpu_sha256=self.checked_rng[key]["state_sha256"])

    def bind_interval(self, event):
        """Bind the original arrival and applied control to the preceding approved command."""
        tick, science = event["tick"], event["science"]
        _, original, packet_ref = self.line("arrived_packets.jsonl")
        packet, record = science["packet"], original["record"]
        expected_packet = packet_projection(original) if self.fixture else original
        check_equal(expected_packet, packet, "/science/packet", "same-arm arrived original")
        old.exact_keys(original, "record arrived source_time_s arrival_time_s sensor_age_s collision_manifold",
                       "/science/packet")
        old.check_interval(record)
        observation = science["state"]["causal"]
        check_equal(observation, original["arrived"], "/science/packet/arrived", "causal state and arrived packet")
        for name, value in (("tick", tick), ("arrival_time_s", tick * .01),
                            ("source_time_s", tick * .01 - observation["sensor_age_s"])):
            check_equal(value, observation[name], "/science/state/causal/" + name, "causal observation grid")
        # The outer interval clock uses tick / 100; the bridge uses tick * .01.
        for name, value in (("arrival_time_s", tick / 100), ("source_time_s", observation["source_time_s"]),
                            ("sensor_age_s", observation["sensor_age_s"]),
                            ("collision_manifold", record["contact_points"])):
            check_equal(value, original[name], "/science/packet/" + name, "outer packet value")
        old.require(math.isclose(observation["sensor_age_s"], min(tick, 2) * .01, rel_tol=0., abs_tol=1e-12)
                    and all(type(record[name]) is bool for name in ("fatal", "evaluator_failure",
                            "control_abort", "evaluator_success", "capture_owned"))
                    and type(packet["record"]["capture_owned_next"]) is bool,
                    "sensor latency or independent stop flags")
        command_ack = old.agreed_receipt((tick - 1, "command"), self.command)
        check_equal(command_ack, self.last, "/acknowledgments/command", "completed command was not approved")
        _, command, command_ref = self.line("command-payloads.jsonl")
        check_equal(dict(tick=tick - 1, command=self.command["science"]), command,
                    "/command-payloads.jsonl", "previous approved command bytes")
        expected = dict(control=record["applied_control"], control_phase=record["control_phase"],
                        applied_scale=record["applied_scale"], applied_terminal=record["applied_terminal"])
        check_equal(expected, command["command"], "/command-payloads.jsonl/command",
                    "command differs from the just-completed applied interval")
        ledger_ref, archived_ref = self.ledger("command", tick - 1, tick)
        self.physics(tick + 2)
        self.applied_interval = original["arrived"], record["applied_control"]
        return dict(arrived_packet=packet_ref, command=command_ref, command_acknowledgment=command_ack,
                    command_reservation=ledger_ref, original_command_reservation=archived_ref)

    def check_command(self, event):
        """Validate the outbound command against the last approved boundary order."""
        science, tick = event["science"], event["tick"]
        old.check_event_fields((tick, "command"), event)
        old.require(self.boundary_event["tick"] == tick, "command is not from the current boundary")
        last_kind = "response" if tick in old.TICKS else "boundary"
        old.require(self.last is not None and (self.last["tick"], self.last["event"]) == (tick, last_kind),
                    "command misses the immediately preceding ACK")
        check_equal(dict(control=self.control, control_phase=self.phase, applied_scale=1., applied_terminal=False),
                    science, "/science", "outbound command differs from rebuilt scheduler control")
        self.command = event

    def bind_request(self, key, event):
        """Bind the complete object and production bytes before any current response exists."""
        tick, kind = key
        check_equal(old.agreed_receipt((tick, "boundary"), self.boundary_event), self.last,
                    "/acknowledgments/boundary", "current same-arm boundary was not approved")
        old.require(self.boundary_event["tick"] == tick, "boundary does not precede this request")
        boundary = self.boundary_event["science"]
        observation, control = self.applied_interval
        science = event["science"]
        extra = (" observation prior_control ownership handoff_tick capture_owned approach_calls"
                 " solver_state last_solver_receipt solver_reserved commands_reserved native_reserved"
                 " native_completed requests_sent") if kind == "pre_reserve" else ""
        old.exact_keys(science, "message wire" + extra, "/science")
        message, wire = science["message"], science["wire"]
        old.exact_keys(message, "op observation previous_control", "/science/message")
        old.check_observation(message["observation"], "/science/message/observation")
        old.require(type(message["op"]) is str and old.vector(message["previous_control"], 4, float)
                    and type(wire) is str and all(math.isfinite(message["observation"][name])
                    for name in ("source_time_s", "arrival_time_s", "sensor_age_s")),
                    "pending request scalar types or nonfinite clock")
        expected = ordered_request(observation, control)
        expected_wire = old.wire_request(expected)
        actual_wire = wire.encode("utf-8", "strict")
        submitted = ordered_request(message["observation"], message["previous_control"])
        submitted["op"] = message["op"]
        self_wire = old.wire_request(submitted)
        decoded = json.loads(actual_wire)
        encoding = dict(utf8=True, single_terminal_newline=actual_wire.endswith(b"\n") and actual_wire.count(b"\n") == 1,
                        basis="reconstructed from production order before reservation",
                        object_matches_decoded=old.first_difference(message, decoded) is None,
                        production_order_encoding=actual_wire == self_wire,
                        causal_bytes_equal=expected_wire == actual_wire,
                        expected_bytes=len(expected_wire), actual_bytes=len(actual_wire),
                        expected_sha256=sha256(expected_wire).hexdigest(),
                        actual_sha256=sha256(actual_wire).hexdigest())
        proof = dict(evidence=dict(**self.boundary_links, boundary_acknowledgment=self.last), encoding=encoding)
        if not all(encoding[name] for name in
                   ("single_terminal_newline", "object_matches_decoded", "production_order_encoding")):
            check_equal(self_wire.decode("utf-8"), wire, "/science/wire", "pending encoding differs", proof)
            check_equal(decoded, message, "/science/message", "pending object differs from decoded wire", proof)
        check_equal(expected["op"], message["op"], "/science/message/op", "pending operation differs", proof)
        check_equal(observation, message["observation"], "/science/message/observation",
                    "pending observation differs from the acknowledged arrived packet", proof)
        difference = old.first_difference(control, message["previous_control"], "/science/message/previous_control")
        if difference:
            whole = dict(field="/science/message/previous_control", expected=control,
                         actual=message["previous_control"], expected_present=True, actual_present=True,
                         first_component=difference)
            raise Finding(whole, "pending previous control differs from the just-completed command", proof)
        check_equal(expected_wire.decode("utf-8"), wire, "/science/wire", "pending bytes differ from causal bytes", proof)
        if kind == "pre_reserve":
            record = boundary["packet"]["record"]
            expected_entry = dict(observation=observation, prior_control=control,
                                  ownership=record["ownership"], handoff_tick=record["handoff_tick"],
                                  capture_owned=record["capture_owned_next"], approach_calls=self.approach.calls,
                                  solver_state=self.session(), last_solver_receipt=self.last_reply,
                                  solver_reserved=len(old.TICKS), commands_reserved=tick,
                                  native_reserved=tick+2, native_completed=tick+2, requests_sent=len(old.TICKS))
            check_equal(expected_entry, {name: science[name] for name in expected_entry}, "/science",
                        "pre-reservation witness differs from the causal prefix", proof)
        else:
            self.request = event
        return proof

    def bind_response(self, event):
        """Check the earlier Y and actual pipe writes and reads at the response event."""
        tick, reply = event["tick"], event["science"]
        check_equal(old.agreed_receipt((tick, "request"), self.request), self.last,
                    "/acknowledgments/request", "response without an approved request")
        old.require(self.request["tick"] == tick, "response request tick")
        number = (tick - 1) // 5 + 1
        self.ledger("solver", tick, number)
        for phase in ("queue", "reserve", "send", "response"):
            _, row, _ = self.line("operation-trace.jsonl")
            check_equal(dict(tick=tick, phase=phase, index=number), row, "/operation-trace.jsonl",
                        "queue, reservation, send and response order")
        sent, message, _ = self.line("requests-wire.jsonl")
        received, response, _ = self.line("responses-wire.jsonl")
        _, archived, _ = self.line("responses.jsonl")
        check_equal(self.request["science"]["wire"], sent.decode("utf-8"), "/requests-wire.jsonl",
                    "adapter write differs from the approved bytes")
        check_equal(event["wire"], received.decode("utf-8"), "/responses-wire.jsonl",
                    "adapter read differs from the response event")
        old.require(received.count(b"\n") == 1, "invalid response framing")
        check_equal(reply, archived, "/responses.jsonl", "response differs from the same-arm retained row")
        check_equal(reply["response"], response, "/wire", "decoded response differs")
        check_equal(self.request["science"]["message"], message, "/science/message",
                    "transmitted request object differs")
        check_equal(message, old.observe_request(reply), "/science", "response input differs from the earlier send")
        check_equal(self.production.validate_control(response, self.limits), reply["validated_u0"],
                    "/science/validated_u0", "response control validation differs")
        old.check_solver_reply(reply, tick, "/science")
        check_equal(self.ownership, reply["ownership_before"], "/science/ownership_before",
                    "response ownership differs from rebuilt scheduler")
        self.transcript.update(old.canonical([message, response]) + b"\n")
        self.last_solver_tick, self.last_reply = tick, reply

    def inspect(self, key, event):
        """Self-validate one event with only the logs available up to that event."""
        kind = key[1]
        reason = proof = None
        try:
            extra = {"boundary": " hidden", "response": " wire"}.get(kind, "")
            old.exact_keys(event, "tick kind science" + extra, "/")
            old.require(type(event["tick"]) is int and key == (event["tick"], event["kind"]), "event grid")
            try:
                reason = old.diagnostic_stop(event)
            except (KeyError, TypeError):
                # Schema failures are recorded by the corresponding arm validator.
                pass
            if kind == "boundary":
                proof = self.bind_boundary(event)
            elif kind == "command":
                self.check_command(event)
            elif kind == "response":
                self.bind_response(event)
            else:
                proof = self.bind_request(key, event)
        except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError, OverflowError) as exc:
            error = dict(type=type(exc).__name__, message=str(exc))
            if isinstance(exc, Finding):
                error.update(exc.difference)
                proof = exc.proof
            elif isinstance(exc, old.EvidenceFieldError):
                error.update(field=exc.field, raw_value=exc.value, value_present=exc.present,
                             error_type=exc.error_type)
            elif isinstance(exc, old.FieldSetError):
                error.update(missing_fields=exc.missing, unexpected_fields=exc.unexpected)
            return dict(valid=False, evidence_error=error, diagnostic_stop=reason, proof=proof)
        return dict(valid=True, evidence_error=None, diagnostic_stop=reason, proof=proof)

    def approve(self, key, event):
        """Move the trusted cursor only after the common Y decision."""
        self.last = old.agreed_receipt(key, event)
        if key[1] == "response":
            tick = key[0]
            reply = event["science"]
            candidate = reply["validated_u0"]
            if tick < 201 or (self.ownership == "APPROACH" and candidate is None):
                self.control = self.approach.observe(reply["observation"], reply["prior_control"])["control"]
                self.phase = "OBSERVED_MODEL_APPROACH"
            else:
                self.control, self.phase = candidate, "DIAGNOSTIC_NATIVE_U0"
                if self.ownership == "APPROACH":
                    self.ownership, self.handoff = "DIAGNOSTIC_NATIVE", tick

    def counts(self):
        """Read only the retained operation receipts to settle the stop counters."""
        return old.operation_counts(self.path)

    def finish(self, key):
        """Ensure the case contains no operations or original lines after the first stop."""
        ledger_logs = ("replay/prefix.jsonl", "commands.jsonl", "solvers.jsonl")
        extra_logs = FIXTURE_LOGS if self.fixture else ("native_solves.jsonl",)
        for name in (*ARM_LOGS, *ledger_logs, *extra_logs):
            old.require(self.stream(name).read(1) == b"", f"unconsumed arm data in {name}")
        count = self.counts()
        tick, kind = key
        completed = sum(previous < tick or (previous == tick and kind in ("response", "command"))
                        for previous in old.TICKS)
        expected = dict(commands_reserved=tick, commands_observed=tick, plant_payloads=tick,
                        requests_sent=completed, physics_reserved=tick+2, physics_completed=tick+2,
                        solver_reserved=completed, solver_responses=completed)
        check_equal(expected, count, "/counts", "operation after first stop or missing operation")
        settled = old.read(self.path / "worker-stop.json")
        check_equal(dict(stop=dict(status="GATED_STOP", physics_ticks=tick), state=self.session(),
                         pending=0, pending_command=int(kind == "command"), commands=tick,
                         physics_reserved=tick+2, physics_completed=tick+2,
                         solver_reserved=completed, sent=completed, approach_calls=self.approach.calls),
                    settled, "/worker-stop.json", "worker stop does not reconcile with verified events")
        return count


def decide(key, audits, events):
    """Validate all local originals before comparing any arm fields."""
    checks = {side: audit.inspect(key, events[side]) for side, audit in audits.items()}
    bad = [side for side, check in checks.items() if not check["valid"]]
    stops = {side: check["diagnostic_stop"] for side, check in checks.items() if check["diagnostic_stop"]}
    difference = None
    if bad:
        outcome = "EVIDENCE_INCOMPLETE"
    elif stops:
        outcome = "DIAGNOSTIC_STOP"
    else:
        if "right" in checks:
            difference = old.divergence(events["right"], events["left"])
        outcome = ("PREFIX_DIVERGENCE" if difference else
                   "PRE_RESERVE_VERIFIED" if key == (STOP, "pre_reserve") else "CONTINUE")
    return dict(tick=key[0], event=key[1], outcome=outcome,
                byte="Y" if outcome in ("CONTINUE", "PRE_RESERVE_VERIFIED") else "N",
                bad_arms=bad, arms=checks, first_difference=difference, diagnostic_stops=stops,
                last_agreed={side: audit.last for side, audit in audits.items()})


def delivery(side, event, decision):
    """Name the local delivery and distinguish a valid arm held by the paired stop."""
    outcome = decision["outcome"]
    if outcome == "EVIDENCE_INCOMPLETE" and side not in decision["bad_arms"]:
        outcome = "PEER_STOP"
    return dict(arm=side, byte=decision["byte"], outcome=outcome,
                offered=old.agreed_receipt((decision["tick"], decision["event"]), event),
                last_agreed=decision["last_agreed"][side], local=decision["arms"][side])


def reap(pid, deadline):
    """Wait briefly for normal teardown and bound cleanup on a broken worker."""
    while True:
        child, status = os.waitpid(pid, os.WNOHANG)
        if child:
            return os.waitstatus_to_exitcode(status)
        if time.monotonic() >= deadline:
            os.kill(pid, signal.SIGKILL)
            os.waitpid(pid, 0)
            raise TimeoutError("software fixture worker did not settle")
        time.sleep(.005)


def launch_fixture(path, production, archive, source, factor, replacements, deadline, peers):
    """Fork a local software fixture worker and leave only its ACK channel attached."""
    parent, child = socket.socketpair()
    try:
        pid = os.fork()
    except BaseException:
        parent.close()
        child.close()
        raise
    if pid == 0:
        parent.close()
        for peer in peers.values():
            peer.close()
        os._exit(child_main(path, child, production, archive, source, factor, replacements, deadline))
    child.close()
    return pid, parent


def case_spec(case):
    """Describe the frozen matrix arm assignment and expected stopping event."""
    name, factors = case
    arms = dict(zip(("left", "right"), factors))
    factor = next((value for value in factors if value), None)
    rule = FAULTS.get(factor, {})
    key = rule.get("tick", STOP), rule.get("event", "pre_reserve")
    outcome = ("PRE_RESERVE_VERIFIED" if factor is None else
               "PREFIX_DIVERGENCE" if factor == "seed91" else "EVIDENCE_INCOMPLETE")
    return dict(case=name, arms=arms, target=list(key), expected_outcome=outcome)


def supervise_arms(path, channels, production, source, rng_check, deadline, *, archive=None, target=None):
    """Read blocked worker offers, run the common parent decision and durably deliver it."""
    old.require(tuple(channels) in (("left",), ("left", "right")), "ordered arm channels")
    with ExitStack() as stack:
        audits, acks, deliveries = {}, {}, {}
        for side in channels:
            arm = path / side
            audits[side] = ArmEvidence(arm, production, source, rng_check, stack,
                                       fixture=archive is not None, archive=archive)
            acks[side] = stack.enter_context((arm / "acknowledgments.jsonl").open("xb"))
            deliveries[side] = stack.enter_context((arm / "delivery.jsonl").open("xb"))
        for key in old.event_keys():
            events = {}
            for side, channel in channels.items():
                channel.settimeout(time_left(deadline))
                old.require(channel.recv(1) == b"E", f"{side} worker event missing at {key}")
                events[side] = audits[side].offer()
                if archive is None and key == (0, "boundary"):
                    arm = path / side
                    solver_pid = old.read(arm / "solver-process.json")["process"]["pid"]
                    old.save(arm / "parent-solver-process.json", old.process_identity(solver_pid))
            decision = decide(key, audits, events)
            final = decision["outcome"] != "CONTINUE"
            missed_stop = not final and key == target
            if final or missed_stop:
                decision["counts"] = {side: audit.counts() for side, audit in audits.items()}
                old.save(path / "online-stop.json", decision)
            if missed_stop:
                # Preserve the observed Y decision without releasing an unexpected operation.
                raise MatrixFailure(f"{path.name}: gate proposed Y and continuation at the required stop")
            for side, audit in audits.items():
                event = events[side]
                old.append(deliveries[side], delivery(side, event, decision))
                if decision["byte"] == "Y":
                    audit.approve(key, event)
                    old.append(acks[side], audit.last)
            for channel in channels.values():
                channel.sendall(decision["byte"].encode("ascii"))
            if final:
                return decision
        raise ValueError("worker did not settle at the reservation hard stop")


def supervise_native_arms(path, channels, production, source, rng_check, deadline):
    """Use the same parent and ACK loop with the separately admitted native channels."""
    require_native_admission()
    return supervise_arms(path, channels, production, source, rng_check, deadline)


def online_case(path, spec, production, archive, source, replacements, rng_check, deadline):
    """Launch only fixture processes and feed their channels to the parent supervisor."""
    channels, pids = {}, {}
    try:
        for side, factor in spec["arms"].items():
            arm = path / side
            arm.mkdir()
            pids[side], channels[side] = launch_fixture(
                arm, production, archive, source, factor, replacements, deadline, channels)
        decision = supervise_arms(path, channels, production, source, rng_check, deadline,
                                  archive=archive, target=tuple(spec["target"]))
        for side, pid in tuple(pids.items()):
            try:
                exit_code = reap(pid, min(time.monotonic() + 5., deadline))
            finally:
                pids.pop(side)
            old.require(exit_code == 0, f"{side} fixture worker exit {exit_code}")
        return decision
    finally:
        for channel in channels.values():
            channel.close()
        for pid in pids.values():
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            os.waitpid(pid, 0)


def original_receipt(path, archive=None):
    """Describe the retained originals and optionally compare only those rows to the source."""
    origins = {}
    for external, internal in ORIGINAL_FILES.items():
        with ExitStack() as stack:
            retained = stack.enter_context((path / internal).open("rb"))
            source = stack.enter_context((archive / external).open("rb")) if archive is not None else None
            count = 0
            for count, raw in enumerate(retained, 1):
                if source is not None:
                    old.require(raw == source.readline(), f"{path.name} {internal} differs at line {count}")
        origins[internal] = dict(archive_file=external, retained_lines=count)
    if archive is not None:
        for path_rng in (path / "original").glob("*.json"):
            old.require(path_rng.read_bytes() == (archive / "replay/rng" / path_rng.name).read_bytes(),
                        f"{path.name} original RNG bytes")
    return origins


def manifest(path, spec, *, sync=False):
    """Hash the case declaration and sealed same-arm evidence files."""
    return dict(case=spec["case"], spec_sha256=old.digest(path / "case.json"),
                files={side: old.seal_files(path / side, sync=sync) for side in spec["arms"]})


def seal_case(path, spec):
    """Retain separately the data manifest and the witnessed online settlement."""
    old.save(path / "seal.json", dict(evidence=manifest(path, spec, sync=True),
             online_stop_sha256=old.digest(path / "online-stop.json")))


def reconcile_online(path, decision):
    """Compare the completed independent reconstruction to the sealed online verdict."""
    online = path / "online-stop.json"
    old.checked_hash(online, old.read(path / "seal.json")["online_stop_sha256"])
    check_equal(decision, old.read(online), "/online-stop", "offline decision differs")


def offline_case(path, spec, production, source, rng_check, deadline, *, fixture=True):
    """Recompute the gate using sealed local prefixes and actual ACK bytes."""
    prospective = manifest(path, spec)
    check_equal(prospective, old.read(path / "seal.json")["evidence"], "/seal", "case seal differs")
    check_equal(spec, old.read(path / "case.json"), "/case", "frozen case declaration")
    with ExitStack() as stack:
        audits = {side: ArmEvidence(path / side, production, source, rng_check, stack, fixture=fixture)
                  for side in spec["arms"]}
        expected_deliveries = {side: [] for side in audits}
        for key in old.event_keys():
            time_left(deadline)
            events = {side: audit.offer() for side, audit in audits.items()}
            decision = decide(key, audits, events)
            for side, audit in audits.items():
                event = events[side]
                expected_deliveries[side].append(delivery(side, event, decision))
                seen = audit.line("ack-seen.jsonl")[1]
                check_equal(dict(byte=decision["byte"], **old.agreed_receipt(key, event)), seen,
                            "/ack-seen", "worker saw a different ACK")
                if decision["byte"] == "Y":
                    audit.approve(key, event)
                    approved = audit.line("acknowledgments.jsonl")[1]
                    check_equal(audit.last, approved, "/acknowledgments", "positive receipt digest")
            if decision["outcome"] != "CONTINUE":
                break
        decision["counts"] = {side: audit.finish(key) for side, audit in audits.items()}
        for side, audit in audits.items():
            for expected in expected_deliveries[side]:
                check_equal(expected, audit.line("delivery.jsonl")[1], "/delivery", "parent gate receipt")
            for name in ("acknowledgments.jsonl", "delivery.jsonl"):
                old.require(audit.stream(name).read(1) == b"", "unconsumed gate receipt")
    check_equal(prospective, manifest(path, spec), "/seal", "arm changed during audit")
    return decision


def replacements_from_original(reference, rng_check):
    """Resolve intervention values from their registered 211, 216, and 221 origins."""
    at = {tick: reference.science((tick, "boundary")) for tick in (211, 216, 221)}
    applied = {tick: entry["packet"]["record"]["applied_control"] for tick, entry in at.items()}
    source_times = {tick: entry["packet"]["arrived"]["source_time_s"] for tick, entry in at.items()}
    old.require(source_times[216] == 2.14 and source_times[221] == 2.19
                and applied[216][0] == 0.22211381197229466 and applied[211][0] == 0.27467579642170137,
                "registered mutation origins")
    seeded = rng_check.query(dict(seed=91))
    old.require("error" not in seeded
                and sha256(base64.b64decode(seeded["base64"], validate=True)).hexdigest() == seeded["state_sha256"],
                "seed-91 Torch CPU restore")
    return dict(source_time=source_times[221], terminal=source_times[216],
                old_control=applied[211], seed91=seeded["base64"])


def check_request_mutation(path, case, factor, decision, replacements):
    """Check that only the registered outbound field changed and both encodings are exact."""
    rule = FAULTS[factor]
    mutation = old.read(path / "mutation.json")
    after = deepcopy(mutation["before"])
    if factor == "old_control":
        # The replacement is independently present in the truncated same-arm history.
        prior_packet = old.rows(path / "arrived_packets.jsonl")[rule["replacement_tick"] - 1]
        replacement = prior_packet["record"]["applied_control"]
        expected = mutation["before"]["previous_control"]
        old.require(expected[0] == 0.22211381197229466 and replacement[0] == 0.27467579642170137,
                    "registered control vectors")
        after["previous_control"] = replacement
    else:
        replacement = rule["after"]
        expected = rule["before"]
        after["observation"]["source_time_s"] = replacement
    finding = decision["arms"][path.name]["evidence_error"]
    proof = decision["arms"][path.name]["proof"]
    target = old.rows(path / "events.jsonl")[-1]
    local = target["science"]
    old.require(finding["field"] == "/science/message" + rule["field"]
                and finding["expected"] == expected and finding["actual"] == replacement
                and replacement == replacements[factor], f"{case} wrong causal finding")
    check_equal(after, mutation["after"], "/mutation/after", "mutation changed extra fields")
    check_equal(after, local["message"], "/science/message", "sealed request does not match the mutation")
    old.require(mutation["factor"] == factor and mutation["rule"] == rule
                and mutation["before_wire"] == old.wire_request(ordered_request(
                    mutation["before"]["observation"], mutation["before"]["previous_control"])).decode("utf-8")
                and sha256(mutation["before_wire"].encode("utf-8")).hexdigest()
                == proof["encoding"]["expected_sha256"]
                and mutation["after_wire"] == local["wire"] and proof["encoding"]["production_order_encoding"]
                and proof["encoding"]["object_matches_decoded"] and proof["encoding"]["single_terminal_newline"]
                and not proof["encoding"]["causal_bytes_equal"], f"{case} request was not self-consistently encoded")
    old.require(proof["evidence"]["arm"] == path.name and proof["evidence"]["case"] == case
                and proof["evidence"]["boundary_acknowledgment"] == decision["last_agreed"][path.name]
                and (decision["last_agreed"][path.name]["tick"], decision["last_agreed"][path.name]["event"])
                == (rule["tick"], "boundary"), f"{case} last agreed boundary")


def assert_case(path, spec, decision, replacements, baseline):
    """Check each registered endpoint after the independent receipt replay."""
    name = spec["case"]
    expected = spec["expected_outcome"]
    if (decision["outcome"] != expected or [decision["tick"], decision["event"]] != spec["target"]
            or decision["byte"] != ("Y" if expected == "PRE_RESERVE_VERIFIED" else "N")):
        raise MatrixFailure(f"{name}: unexpected {decision['outcome']} at "
                            f"{decision['tick']}/{decision['event']}")
    tick = decision["tick"]
    if expected == "EVIDENCE_INCOMPLETE":
        bad = [side for side, factor in spec["arms"].items() if factor]
        if decision["bad_arms"] != bad or decision["first_difference"] is not None:
            raise MatrixFailure(f"{name}: incorrect bad-arm attribution")
    if expected == "PREFIX_DIVERGENCE":
        diff = decision["first_difference"]
        if (decision["bad_arms"] or not diff or diff["field"] != TORCH_POINTER
                or diff["actual"] != replacements["seed91"]
                or any(sha256(base64.b64decode(diff[field], validate=True)).hexdigest() !=
                       decision["arms"][side]["proof"]["recovered_torch_cpu_sha256"]
                       for side, field in (("left", "expected"), ("right", "actual")))
                or diff["expected"] == diff["actual"]):
            raise MatrixFailure(f"{name}: genuine first divergence was missed")
    counts = decision["counts"]
    solved = sum(previous < tick for previous in old.TICKS)
    deltas = {}
    for side, factor in spec["arms"].items():
        arm = path / side
        held = counts[side]
        deltas[side] = dict(command=held["commands_reserved"] - tick,
                            physics_reserved=held["physics_reserved"] - (tick + 2),
                            physics_completed=held["physics_completed"] - (tick + 2),
                            mpc_reserved=held["solver_reserved"] - solved,
                            mpc_sent=held["requests_sent"] - solved,
                            mpc_responses=held["solver_responses"] - solved)
        old.require(not any(deltas[side].values()), f"{name}/{side} operation past target")
        acknowledgments = old.rows(arm / "acknowledgments.jsonl")
        if baseline is not None:
            check_equal(baseline[:len(acknowledgments)], acknowledgments, "/acknowledgments",
                        "prefix was changed ahead of the controlled event")
        prefix_path, raw_path = arm / "replay/prefix.jsonl", arm / "original/prefix.jsonl"
        if factor != "seed91":
            old.require(old.digest(prefix_path) == old.digest(raw_path), f"{name}/{side} changed the original prefix")
        if factor in ("source_time", "old_control", "terminal"):
            check_request_mutation(arm, name, factor, decision, replacements)
        elif factor == "seed91":
            mutation = old.read(arm / "mutation.json")
            prefix_lines = prefix_path.read_bytes().splitlines(keepends=True)
            raw_lines = raw_path.read_bytes().splitlines(keepends=True)
            old.require(prefix_lines[:-1] == raw_lines[:-1], "seed-91 changed a preceding boundary")
            terminal, raw = json.loads(prefix_lines[-1]), json.loads(raw_lines[-1])
            expected_mutation = dict(factor="seed91", rule=FAULTS["seed91"],
                                     original_rng_sha256=raw["state"]["rng_state_sha256"],
                                     derived_rng_sha256=terminal["state"]["rng_state_sha256"],
                                     original_prefix=raw["receipt"], derived_prefix=terminal["receipt"])
            check_equal(expected_mutation, mutation, "/mutation", "rebuilt RNG reference and prefix")
            old.require(raw["receipt"] != terminal["receipt"]
                        and expected_mutation["original_rng_sha256"] != expected_mutation["derived_rng_sha256"]
                        and (arm / "replay/rng" / (expected_mutation["derived_rng_sha256"] + ".json")).is_file(),
                        "seed-91 did not rebuild its recovery witness")
        else:
            old.require(not (arm / "mutation.json").exists(), "unmodified arm has a mutation record")
    return deltas


TORCH_POINTER = "/science/rng/torch_cpu"


def preflight(repo, python, rng_check):
    """Recompute the recursive baseline and inherited negative controls without matrix workers."""
    source, reference, archive_receipt, native_files = old.load_reference(
        PREVIOUS / "registration.json", repo, rng_check)
    archive, registered = archive_source()
    check_equal(registered, source, "/archive", "capture contract and recursive baseline disagree")
    controls = old.software_checks(reference, python, PREVIOUS / "registration.json", rng_check)
    replacements = replacements_from_original(reference, rng_check)
    return archive, source, replacements, archive_receipt, native_files, controls


def run_matrix(out, production, archive, source, replacements, rng_check, deadline, result):
    """Execute the fixed case matrix once and stop on its first unmet requirement."""
    case_root = out / "cases"
    case_root.mkdir()
    baseline = None
    for case in CASES:
        spec = case_spec(case)
        path = case_root / spec["case"]
        path.mkdir()
        try:
            old.save(path / "case.json", spec)
            online_case(path, spec, production, archive, source, replacements, rng_check, deadline)
            seal_case(path, spec)
            offline = offline_case(path, spec, production, source, rng_check, deadline)
            reconcile_online(path, offline)
            deltas = assert_case(path, spec, offline, replacements, baseline)
            if baseline is None:
                baseline = old.rows(path / "left/acknowledgments.jsonl")
            provenance = {side: original_receipt(path / side, archive) for side in spec["arms"]}
            seal = old.digest(path / "seal.json")
            old.save(path / "review.json", dict(offline=offline, next_operation_deltas=deltas,
                     seal_sha256=seal, original_line_provenance=provenance))
            result["cases"].append(dict(**offline, case=spec["case"], next_operation_deltas=deltas,
                                        seal_sha256=seal, report=f"cases/{spec['case']}/review.json"))
        except Exception as exc:
            counterexample = dict(case=spec["case"], error=str(exc), type=type(exc).__name__, time_hkt=old.now())
            stop = path / "online-stop.json"
            if stop.is_file():
                counterexample["online_stop"] = old.read(stop)
            if isinstance(exc, Finding):
                counterexample.update(difference=exc.difference, proof=exc.proof)
            result["first_counterexample"] = dict(**counterexample, manifest="first-counterexample.json")
            old.save(out / "first-counterexample.json", dict(**counterexample, files=old.seal_files(path, sync=True)))
            raise
    time_left(deadline)
    result.update(matrix_metrics(result["cases"]))


def matrix_metrics(cases):
    """Summarize measured settlements after both online and offline verdicts agree."""
    causal = sum(case["outcome"] == "EVIDENCE_INCOMPLETE" and case["tick"] == 216 for case in cases)
    clean = sum(case["outcome"] == "PRE_RESERVE_VERIFIED" for case in cases)
    terminal = sum(case["outcome"] == "EVIDENCE_INCOMPLETE" and case["tick"] == STOP for case in cases)
    divergent = sum(case["outcome"] == "PREFIX_DIVERGENCE" for case in cases)
    old.require(len(cases) == len(CASES) and (causal, clean, terminal, divergent) == (6, 2, 1, 1),
                "matrix case count")
    return dict(outcome="PRE_RESERVE_CAUSAL_BINDING_VERIFIED", causal_216_online_rejections=causal,
                causal_216_offline_reproductions=causal, controls_221_verified=clean,
                terminal_221_rejections=terminal, rng_prefix_divergences=divergent)


def verify_saved(out, production, binding, rng_check, deadline):
    """Recompute the results with static source identity and sealed case files only."""
    _, source = archive_source()
    result = old.read(out / "result.json")
    old.require(result["outcome"] == "PRE_RESERVE_CAUSAL_BINDING_VERIFIED"
                and all(result[name] == value for name, value in BASE_COUNTS.items()), "completed software result")
    check_equal(binding, result["binding"], "/binding", "result did not use the frozen source and rules")
    for name, checksum in result["preflight_artifacts"].items():
        old.checked_hash(out / name, checksum)
    # These expected intervention values are frozen in the plan, inferred from the
    # truncated arm where available, or produced by the read-only RNG validator.
    seeded = rng_check.query(dict(seed=91))
    replacements = dict(source_time=FAULTS["source_time"]["after"], terminal=FAULTS["terminal"]["after"],
                        seed91=seeded["base64"])
    baseline = None
    audited = []
    for case, recorded in zip(CASES, result["cases"], strict=True):
        spec = case_spec(case)
        path = out / "cases" / spec["case"]
        if "old_control" in spec["arms"].values():
            arm = next(side for side, factor in spec["arms"].items() if factor == "old_control")
            replacements["old_control"] = old.rows(path / arm / "arrived_packets.jsonl")[210]["record"]["applied_control"]
        offline = offline_case(path, spec, production, source, rng_check, deadline)
        reconcile_online(path, offline)
        deltas = assert_case(path, spec, offline, replacements, baseline)
        if baseline is None:
            baseline = old.rows(path / "left/acknowledgments.jsonl")
        expected = dict(offline=offline, next_operation_deltas=deltas, seal_sha256=old.digest(path / "seal.json"),
                        original_line_provenance={side: original_receipt(path / side) for side in spec["arms"]})
        check_equal(expected, old.read(path / "review.json"), "/review", "retained independent review differs")
        check_equal(dict(**offline, case=spec["case"], next_operation_deltas=deltas,
                         seal_sha256=expected["seal_sha256"], report=f"cases/{spec['case']}/review.json"),
                    recorded, "/result/cases", "result case differs")
        audited.append(dict(case=spec["case"], outcome=offline["outcome"], tick=offline["tick"],
                            event=offline["event"], bad_arms=offline["bad_arms"], counts=offline["counts"]))
    metrics = matrix_metrics(audited)
    check_equal(metrics, {name: result.get(name) for name in metrics}, "/result", "aggregate counts differ")
    print(json.dumps(dict(**metrics, verification="SEALED_SOFTWARE_CASES_REPRODUCED",
                          cases=audited, **BASE_COUNTS)))
    return 0


def main():
    """Dispatch reviewed formal execution, read-only preparation, or sealed replay."""
    global old
    old = load_previous()
    mode = sys.argv[1:]
    old.require(mode in ([], ["--check"], ["--verify"]), "only the software stage, --check and --verify are enabled")
    repo = Path(os.environ["RL_REPO"]).resolve(strict=True)
    contract = Path(os.environ["RL_CONTRACT"]).resolve(strict=True)
    python = Path(os.environ["RL_ISAAC_PYTHON"])
    script = Path(__file__).resolve(strict=True)
    deadline = time.monotonic() + WALL - 20.
    old.require(contract == STAGE / "registration.json", "unexpected RL_CONTRACT")
    reg = verify_registration(contract, sealed_only=mode == ["--verify"])
    binding = None if mode == ["--check"] and script.parent == CAMPAIGN / "work" else frozen_binding(script, repo, reg)
    if not mode:
        stage = Path(os.environ["RL_STAGE"]).resolve(strict=True)
        out = Path(os.environ["RL_OUT"]).resolve(strict=True)
        authority = authorize(stage, contract, repo, out, script, reg, binding)
    result = dict(experiment_key=KEY, binding=binding, scope=SCOPE, origins=ORIGINS, cases=[],
                  started_hkt=old.now(), **BASE_COUNTS)
    try:
        with restored_candidate(repo) as restored, old.rng_checker(python, PREVIOUS / "registration.json") as rng:
            old.source_paths(restored)
            production = production_sources(restored)
            if mode == ["--verify"]:
                return verify_saved(Path(os.environ["RL_OUT"]).resolve(strict=True), production, binding,
                                    rng, deadline)
            with ExitStack() as stack:
                if not mode:
                    rng.audit = stack.enter_context((out / "rng-roundtrips.jsonl").open("xb"))
                    old.save(out / "authority.json", authority)
                    old.save(out / "torch-cpu-backend.json", rng.identity)
                archive, source, replacements, archive_receipt, native_files, controls = preflight(
                    restored, python, rng)
                prepared = dict(registered_inputs=len(reg["inputs"]), restored_source=production.files,
                                archive_path=str(archive), archive=archive_receipt,
                                checked_native_file_hashes={str(path): old.digest(path) for path in native_files},
                                restored_candidate=CANDIDATE, restored_tree=TREE, fixture_rules=RULES,
                                fixture_rules_sha256=sha256(old.canonical(RULES)).hexdigest(),
                                inherited_boundary_count=controls["archived_boundary_clocks"],
                                inherited_offline_asset_count=controls["offline_asset_count"])
                if mode:
                    print(json.dumps(dict(outcome="SOFTWARE_PREPARATION_CHECKED", prepared=prepared,
                                          binding=binding,
                                          frozen_admission_binding=None if binding is None else
                                          binding["frozen_admission_binding"],
                                          episodes=0, updates=0)))
                    return 0
                old.save(out / "preflight.json", prepared)
                old.save(out / "inherited-software-controls.json", controls)
                run_matrix(out, production, archive, source, replacements, rng, deadline, result)
        result["preflight_artifacts"] = {name: old.digest(out / name) for name in (
            "authority.json", "torch-cpu-backend.json", "preflight.json",
            "inherited-software-controls.json", "rng-roundtrips.jsonl")}
        result["ended_hkt"] = old.now()
        old.save(out / "result.json", result)
        return 0
    except Exception as exc:
        if mode:
            raise
        refuted = isinstance(exc, MatrixFailure)
        if "first_counterexample" not in result:
            counterexample = dict(phase="preflight_or_settlement", error=str(exc),
                                  type=type(exc).__name__, time_hkt=old.now())
            old.save(out / "first-counterexample.json", counterexample)
            result["first_counterexample"] = dict(**counterexample, manifest="first-counterexample.json")
        result.update(outcome="CAUSAL_BINDING_REFUTED" if refuted else "SOFTWARE_ERROR",
                      error=f"{type(exc).__name__}: {exc}", ended_hkt=old.now())
        old.save(out / "result.json", result)
        if refuted:
            return 0
        raise


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    os.umask(0o077)
    raise SystemExit(main())
