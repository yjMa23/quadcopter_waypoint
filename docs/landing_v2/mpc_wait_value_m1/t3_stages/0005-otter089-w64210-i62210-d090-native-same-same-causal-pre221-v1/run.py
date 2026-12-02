#!/usr/bin/env python3
"""T3 native SAME/SAME prefix stage. --check uses zero-physics fixtures.

Run --check on the frozen candidate to obtain the independent admission binding.
Run --verify against sealed output for a read-only replay of the native verdicts.
"""
import ast
from contextlib import contextmanager, ExitStack
from datetime import datetime
from hashlib import sha256
import fcntl
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import resource
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

ROOT = Path("/home/wlsea1/.local/state/t3-rl-deployment")
CAMPAIGN = ROOT / "campaign"
STAGE = CAMPAIGN / "stages/0005"
PRIOR = STAGE.with_name("0004")
REG_SHA = "e19110ee284f50086ca15658adff0a5fdb7d8c5139ca0995fa7ebba2cd8c274c"
KEY = "otter089-w64210-i62210-d090-native-same-same-causal-pre221-v1"
BASE = "dbc01cc302f346075ba27fe10abbc45540b9c65a"
SCRIPT = Path(__file__).resolve()
PATCH = SCRIPT.with_name("change.patch")
PRIOR_CONTRACT = PRIOR / "registration.json"
RNG_CONTRACT = STAGE.with_name("0003") / "registration.json"
PRIOR_SCRIPT = PRIOR / "attempt-2/run.py"
PRIOR_FILES = {
    "attempt-2/bundle.json": "40c6a11004dfdf3afc808aaadf6eadc88d1a9b970672f958c540a67df6640d98",
    "execution.json": "d4131124f01180141fde7b49f4412fa2edd07ba9fd6cff8198c77c074f22edd5",
    "review.json": "f2c834f361b102b12f9130e309f1e1193794dee39f5400801a172fee5a45cf97",
    "output/result.json": "88be3166e215cf074ab335742ee722c09d28508efe7839aae268c83b3da213d1",
}
BOUNDS = dict(wall_s=1200, arm_wall_s=540, episodes=2, commands=442, physics=446, mpc=88)


def import_runners():
    """Load the two reviewed implementations by content identity."""
    expected = "b6717f326a819536edd455f1c7aeebd62a0c5ed8f04151c61abc0f8b3e6cd7db"
    if sha256(PRIOR_SCRIPT.read_bytes()).hexdigest() != expected:
        raise ValueError("0004 runner digest")
    spec = importlib.util.spec_from_file_location("causal_stage", PRIOR_SCRIPT)
    causal = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = causal
    spec.loader.exec_module(causal)
    causal.old = causal.load_previous()
    return causal, causal.old


C, O = import_runners()
check = O.require
equal = C.check_equal
save = O.save
read = O.read
digest = O.digest
git = C.git
KEYS = tuple(O.event_keys())
USED_SOURCE = tuple(dict.fromkeys((*O.MODULES.values(), *C.SOURCE_FILES)))


def registration(contract):
    """Verify current inputs and the recursively bound software acceptance."""
    check(contract == STAGE / "registration.json", "current registration path")
    O.checked_hash(contract, REG_SHA)
    reg = read(contract)
    expected = dict(kind="simulation", experimentKey=KEY, paths=[O.PATCH_PATH],
                    wallSeconds=BOUNDS["wall_s"], maxEpisodes=2, maxUpdates=0, trainEvidence=[])
    check(reg["goal"] == O.GOAL and reg["base"] == BASE and
          all(reg["plan"][name] == value for name, value in expected.items()), "current registration identity")
    check(len(reg["plan"]["inputs"]) == len(reg["inputs"]) == 20 and
          set(reg["plan"]["inputs"]) == reg["inputs"].keys(), "current input set")
    for name, value in reg["inputs"].items():
        O.checked_hash(name, value)
    C.verify_registration(PRIOR_CONTRACT)
    prior = read(PRIOR_CONTRACT)
    for name, value in PRIOR_FILES.items():
        O.checked_hash(PRIOR / name, value)
    previous = read(C.PREVIOUS / "registration.json")
    check(prior["inputs"][str(C.OLD_BUNDLE)] == digest(C.OLD_BUNDLE)
          and previous["inputs"][str(C.CAPTURE)] == digest(C.CAPTURE), "recursive archive identity")
    evidence = read(PRIOR / "output/result.json")
    check(read(PRIOR / "review.json")["acceptEvidence"] is True
          and read(PRIOR / "execution.json")["ok"] is True
          and evidence["outcome"] == "PRE_RESERVE_CAUSAL_BINDING_VERIFIED"
          and evidence["episodes"] == evidence["updates"] == 0
          and evidence["causal_216_online_rejections"] == evidence["causal_216_offline_reproductions"] == 6
          and evidence["binding"]["bundle_sha256"] == PRIOR_FILES["attempt-2/bundle.json"],
          "0004 accepted software controls")
    O.checked_hash(PATCH, O.PATCH_SHA)
    return reg


@contextmanager
def prepared_repo(repo, allow_draft):
    """Build a private patched checkout for preparation when RL_REPO is the base."""
    head = git(repo, "rev-parse", "HEAD").decode().strip()
    if head != BASE or not allow_draft:
        yield repo
        return
    with tempfile.TemporaryDirectory(prefix="same-same-candidate-", dir="/tmp") as tmp:
        target = Path(tmp) / "repo"
        git(repo, "clone", "--quiet", "--shared", "--no-checkout", str(repo), str(target))
        git(target, "checkout", "--quiet", "--detach", BASE)
        git(target, "apply", "--index", "--whitespace=error", str(PATCH))
        git(target, "-c", "user.name=Fixture", "-c", "user.email=fixture@localhost",
            "commit", "--quiet", "-m", "Temporary software fixture candidate")
        yield target


def source_identity(repo):
    """Require the new parent, exactly the reviewed patch, and the old runtime blobs."""
    head, tree = C.checkout_identity(repo)
    check(git(repo, "rev-list", "--parents", "-n", "1", head).decode().split() == [head, BASE],
          "candidate is not a direct child of the registered base")
    check(git(repo, "diff", "--binary", "--no-ext-diff", "--no-textconv", BASE, head) == PATCH.read_bytes(),
          "candidate does not apply the reviewed patch verbatim")
    diff = git(repo, "diff", "--name-only", "-z", O.TREE, tree).decode().split("\0")[:-1]
    check(all(name.startswith("docs/") for name in diff), "runtime tree differs outside delivery history")
    files = {}
    for name in USED_SOURCE:
        raw = git(repo, "show", f"{tree}:{name}")
        check(raw == git(repo, "show", f"{O.TREE}:{name}") == (repo / name).read_bytes(),
              f"runtime blob differs: {name}")
        files[name] = sha256(raw).hexdigest()
    return dict(commit=head, tree=tree, runtime_source=files)


def binding(contract, identity):
    """Bind review to this stage's candidate, dependencies, rules and budgets."""
    path = SCRIPT.with_name("bundle.json")
    if SCRIPT.parent == CAMPAIGN / "work":
        return None
    check(path.parent.parent == STAGE and re.fullmatch(r"attempt-[1-3]", path.parent.name),
          "frozen attempt path")
    expected = dict(ok=True, dir=str(path.parent), tree=identity["tree"],
                    candidateCommit=identity["commit"], changed=[O.PATCH_PATH],
                    script=digest(SCRIPT), patch=O.PATCH_SHA, assetManifest=O.ASSET_MANIFEST_SHA)
    equal(expected, read(path), "/bundle", "frozen current bundle")
    rules = dict(bounds=BOUNDS, events=KEYS, fixture_rules=C.RULES, current_scope=C.SCOPE,
                 comparator="same-arm causal audit, then exact sealed-left comparison",
                 recovery="original launch inventory before summary; sealed offers and durable ACKs",
                 reservation="single complete write and fsync before operation; short write stops arm",
                 prior_files=PRIOR_FILES)
    fields = dict(registration=digest(contract), bundle=digest(path), identity=identity,
                  rules_sha256=sha256(O.canonical(rules)).hexdigest())
    return "otter089-native-same-same-causal-v1:" + sha256(O.canonical(fields)).hexdigest()


def authority(repo, out, *, live):
    """Verify the new T3 charge, independent review and live isolated owner."""
    stage = Path(os.environ["RL_STAGE"])
    contract = Path(os.environ["RL_CONTRACT"])
    check(stage == STAGE and contract == stage / "registration.json"
          and out == stage / "output" and repo == CAMPAIGN / "candidate"
          and all(path.resolve(strict=True) == path for path in (stage, contract, out, repo)),
          "canonical T3 paths")
    O.checked_hash(contract, REG_SHA)
    reg = read(contract)
    owner = read(C.OWNER)
    check(owner["authority"] == "t3-research.service" and owner["goal"] == O.GOAL
          and owner["simulationAuthorized"] is True, "T3 simulation authority")
    admission_path, started_path = stage / "admission.json", stage / "started.json"
    charge_path = CAMPAIGN / "ledger" / (KEY + ".json")
    admit, started, charge = map(read, (admission_path, started_path, charge_path))
    attempt = started["attempt"]
    check(type(attempt) is int and 1 <= attempt <= 3 and SCRIPT.parent == stage / f"attempt-{attempt}"
          and type(started["pid"]) is int and started["pid"] > 1, "T3 attempt")
    unit = f"t3-rl-research-{stage.name}-{attempt}.service"
    bundle = SCRIPT.with_name("bundle.json")
    frozen = read(bundle)
    identity = source_identity(repo)
    reviewed = binding(contract, identity)
    tree = [row for row in git(repo, "ls-tree", identity["tree"]).decode().splitlines()
            if row.split("\t", 1)[1] != "docs"]
    launch = ["simulation", frozen["script"], tree, reg["inputs"], 2, 0]
    check(admit["admit"] is True and reviewed in admit["evidence"]
          and charge["stage"] == stage.name and charge["attempt"] == attempt
          and charge["kind"] == "simulation" and charge["episodesReserved"] == 2
          and charge["updatesReserved"] == 0 and charge["unit"] == unit
          and charge["launchIdentity"] == sha256(json.dumps(launch, sort_keys=True).encode()).hexdigest()
          and datetime.fromisoformat(reg["registeredAt"]) <= datetime.fromisoformat(charge["reserved"])
          <= datetime.fromisoformat(started["time"]), "T3 independent admission or experiment debit")
    files = (SCRIPT, PATCH, bundle, contract, admission_path, started_path, charge_path)
    static = dict(files={str(path): digest(path) for path in files},
                  frozen_admission_binding=reviewed)
    if live:
        check(os.environ["RL_MAX_EPISODES"] == "2" and os.environ["RL_MAX_UPDATES"] == "0"
              and not (stage / "execution.json").exists(), "T3 simulation budget or prior exit")
        isolation = O.sandbox_receipt(unit, SCRIPT, out, (
            stage, repo, C.OWNER, C.CAPTURE, O.ASSET_MANIFEST, *files, *reg["inputs"],
            Path(os.environ["RL_ISAAC_PYTHON"])))
        with (stage / "worker.lock").open("rb") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                pass
            else:
                raise ValueError("T3 outer worker lock is not held")
    else:
        return recorded_authority(static, unit, out)
    validate_isolation(isolation, unit, out)
    return dict(**static, isolation=isolation)


def recorded_authority(static, unit, out):
    """Attach the original run's isolation receipt to the independently rebuilt binding."""
    claim = read(out / "owner-claim.json")
    isolation = claim["authority"]["isolation"]
    validate_isolation(isolation, unit, out)
    frozen = dict(**static, isolation=isolation)
    equal(frozen, claim["authority"], "/owner-claim/authority", "T3 owner authority differs")
    return frozen


def validate_isolation(receipt, unit, out):
    """Validate recorded isolation shape without consulting the verifier's namespaces."""
    check(type(receipt) is dict and receipt.keys() == {"unit", "cgroup", "namespaces", "output"}
          and receipt["unit"] == unit and receipt["output"] == str(out)
          and re.fullmatch(r"0::/[^\r\n]+", receipt["cgroup"])
          and Path(receipt["cgroup"][3:]).name == unit,
          "recorded T3 cgroup or output identity")
    namespaces = receipt["namespaces"]
    check(type(namespaces) is dict and namespaces.keys() == {"pid", "net", "mnt"}
          and all(type(value) is str and re.fullmatch(rf"{name}:\[[1-9][0-9]*\]", value)
                  for name, value in namespaces.items()), "recorded T3 namespace identity")


def verify_authority(launch, claim, frozen):
    """Compare the arm and owner receipts to the authenticated run authority."""
    equal(frozen, claim["authority"], "/owner-claim/authority", "T3 owner authority differs")
    equal(frozen, launch["authority"], "/launch/authority", "T3 arm authority differs")


def archive_preflight(repo, python, rng):
    """Reuse the prior recursive archive reader against the checked runtime blobs."""
    old_candidate_check = O.candidate_source
    O.candidate_source = lambda path: source_identity(path)["commit"]
    try:
        archive_inputs = C.preflight(repo, python, rng)
    finally:
        O.candidate_source = old_candidate_check
    archive, source, _, receipt, native, _ = archive_inputs
    check(receipt["request_count"] == 45 and archive == Path(read(C.CAPTURE)["native"]) / "terminal_diagnostic",
          "historical raw request audit")
    check(str(python) == source["interpreter"], "Isaac interpreter path")
    return archive_inputs


def check_native_entry(repo):
    """Check the native dispatch and reservation hook before opening either arm."""
    native = O.method_node(PRIOR_SCRIPT, "native_worker")
    calls = {node.func.id: node for node in ast.walk(native)
             if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)}
    callback = calls["RunnerCallbacks"]
    options = {keyword.arg: keyword.value for keyword in calls["bootstrap"].keywords}
    check(not ({"mutate_request", "archive", "replacements"} & {kw.arg for kw in callback.keywords})
          and ast.unparse(options["before_make"]) == "before_make"
          and ast.unparse(options["pre_solve_guard"]) == "guard"
          and ast.unparse(options["initial_profile"]) == "'combined_warm'"
          and calls["create_worker_guard"].lineno < calls["bootstrap"].lineno
          and C.production_sources is production_sources
          and len([node for node in ast.walk(native) if isinstance(node, ast.Call)
                   and ast.unparse(node.func) == "production.Ledger"]) == 2,
          "native callback, pre-make seeding or PhysX guard wiring")
    boot = O.method_node(repo / O.PATCH_PATH, "bootstrap")
    make = next(i for i, node in enumerate(boot.body) if isinstance(node, ast.Assign)
                and ast.unparse(node.targets[0]) == "env")
    check(ast.unparse(boot.body[make - 1]) == "if before_make is not None:\n    before_make(cfg)"
          and ast.unparse(boot.body[make].value.func) == "gym.make",
          "pre-make hook order")


class DurableLedger:
    """Retain the reviewed ledger format and fail closed on any write error."""

    def __init__(self, path, limit, operation):
        check(type(limit) is int and limit > 0, "ledger limit must be a positive integer")
        self.limit, self.operation, self.count = limit, operation, 0
        self.failed = False
        self.fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            directory = os.open(path.parent, os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        except BaseException:
            self.close()
            raise

    def reserve(self, tick):
        """Return only after a complete reservation is durable."""
        if self.failed or self.count >= self.limit:
            raise RuntimeError(f"{self.operation} ledger unavailable")
        count = self.count + 1
        row = O.canonical(dict(event="reserve", operation=self.operation, tick=tick,
                               count=count, limit=self.limit)) + b"\n"
        self.failed = True
        written = os.write(self.fd, row)
        os.fsync(self.fd)
        if written != len(row):
            raise OSError(f"{self.operation} reservation short write: {written}/{len(row)} bytes")
        self.count = count
        self.failed = False

    def close(self):
        os.close(self.fd)


reviewed_production_sources = C.production_sources


def production_sources(repo):
    """Install the same fail-closed ledger for the native and fixture runners."""
    production = reviewed_production_sources(repo)
    production.Ledger = DurableLedger
    return production


C.production_sources = production_sources


def counts(arm):
    """Bound actual operations using durable records and prerequisite reservations."""
    result, gaps, lower = {}, {}, {}
    groups = {
        "commands_reserved": ("commands.jsonl", None),
        "commands_observed": ("arrived_packets.jsonl", None),
        "plant_payloads": ("command-payloads.jsonl", None),
        "requests_sent": ("requests-wire.jsonl", None),
        "physics_reserved": ("native_solves.jsonl", "reserve"),
        "physics_completed": ("native_solves.jsonl", "complete"),
        "solver_reserved": ("solvers.jsonl", None),
        "solver_responses": ("responses-wire.jsonl", None),
        "validated_response_records": ("responses.jsonl", None),
        "queued": ("operation-trace.jsonl", "queue"),
    }
    for field, (name, phase) in groups.items():
        result[field] = count = 0
        path = arm / name
        number, raw = 0, None
        try:
            with path.open("rb") as stream:
                for number, raw in enumerate(stream, 1):
                    row = json.loads(raw)
                    check(raw.endswith(b"\n") and type(row) is dict, "partial operation record")
                    count += phase is None or row.get("event", row.get("phase")) == phase
                result[field] = count
        except (OSError, ValueError, TypeError) as exc:
            result[field] = None
            gaps[field] = dict(path=name, line=number or None, error_type=type(exc).__name__,
                               proven_minimum=count)
            if raw is not None:
                gaps[field]["sha256"] = sha256(raw).hexdigest()
        lower[field] = count
    effects = {
        "commands_observed": ("commands_reserved", "command"),
        "physics_completed": ("physics_reserved", "physics"),
        "requests_sent": ("solver_reserved", "solver"),
        "solver_responses": ("solver_reserved", "solver"),
    }
    for field, (reservation, limit) in effects.items():
        upper = result[reservation]
        if upper is None:
            upper = O.LIMITS[limit]
        if field not in gaps and lower[field] != upper:
            result[field] = None
            gaps[field] = dict(path=groups[field][0], line=lower[field] + 1,
                               reason="operation and evidence write can settle separately",
                               proven_minimum=lower[field], reservation_upper_bound=upper)
        elif field in gaps:
            gaps[field]["reservation_upper_bound"] = upper
    return result, gaps


def prefix_counts(audit):
    """Report operations already authenticated at the offered event."""
    rows = audit.positions
    physics = rows.get("native_solves.jsonl", 0)
    return dict(commands_reserved=rows.get("commands.jsonl", 0),
                commands_observed=rows.get("arrived_packets.jsonl", 0),
                physics_reserved=(physics + 1) // 2, physics_completed=physics // 2,
                solver_reserved=rows.get("solvers.jsonl", 0),
                requests_sent=rows.get("requests-wire.jsonl", 0),
                solver_responses=rows.get("responses-wire.jsonl", 0))


class SealedArm:
    """Read back a finished arm, authenticating every offered row against its seal."""

    def __init__(self, path, stack, *, fixture=False):
        self.path = path
        self.manifest = path.parent / f"{path.name}-seal.json"
        self.sha = digest(self.manifest)
        self.files = read(self.manifest)["files"]
        check(self.files == O.seal_files(path), f"{path.name} seal differs")
        self.rows = []
        if "events.jsonl" in self.files:
            with (path / "events.jsonl").open("rb") as stream:
                self.rows = [sha256(raw).hexdigest() for raw in stream]
        self.fixture, self.stack = fixture, stack

    def audit(self, production, source, rng):
        """Start a left-only cursor at reset with no archive provider."""
        return C.ArmEvidence(self.path, production, source, rng, self.stack, fixture=self.fixture)

    def offer(self, audit, cursor):
        """Authenticate a fresh read from the sealed event stream."""
        event = audit.offer()
        check(audit.offer_ref["sha256"] == self.rows[cursor], "sealed left event changed")
        return event

    def confirm(self):
        """Revalidate the complete file set at the end of the comparison."""
        O.checked_hash(self.manifest, self.sha)
        check(self.files == O.seal_files(self.path), "sealed originals changed during readback")


def seal(path, decision):
    """Seal a reaped arm's originals and make its descendants read-only."""
    files = O.seal_files(path, sync=True)
    for item in sorted(path.rglob("*"), key=lambda child: -len(child.parts)):
        item.chmod(0o500 if item.is_dir() else 0o400)
    path.chmod(0o500)
    manifest = path.parent / f"{path.name}-seal.json"
    save(manifest, dict(files=files, arm=path.name, time_hkt=O.now(),
                        outcome=decision["outcome"], launch_sha256=digest(path / "launch.json")
                        if (path / "launch.json").exists() else None))
    manifest.chmod(0o400)
    return digest(manifest)


def seen_ack(audit, event, key, byte):
    """Verify what the worker actually saw before any later operation."""
    equal(dict(byte=byte, **O.agreed_receipt(key, event)), audit.line("ack-seen.jsonl")[1],
          "/ack-seen", "worker ACK differs")


def arm_time_left(deadline):
    """Use the registered arm deadline for native startup, events and teardown."""
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("native arm wall deadline")
    return remaining


def sync_boundary(path, event):
    """Sync the production prefix and content-addressed RNG before ACK."""
    key = event.get("science", {}).get("state", {}).get("rng_state_sha256")
    if isinstance(key, str) and re.fullmatch(r"[0-9a-f]{64}", key):
        original = path / "replay/rng" / (key + ".json")
        for file in (path / "replay/prefix.jsonl", original, original.parent, original.parent.parent):
            fd = os.open(file, os.O_RDONLY | os.O_NOFOLLOW)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)


def decide_offer(key, mine, event, reference, left, cursor):
    """Self-audit the current offer and compare it with the sealed counterpart."""
    side = mine.path.name
    audits, events = {side: mine}, {side: event}
    if reference:
        audits = {"left": left, **audits}
        events = {"left": reference.offer(left, cursor), **events}
    decision = C.decide(key, audits, events)
    decision["active_arm"] = side
    decision["original_rows"] = {name: audit.offer_ref for name, audit in audits.items()}
    return decision, audits, events


def confirm_left(left, key, event):
    """Advance the sealed left cursor through its own positive receipts."""
    seen_ack(left, event, key, "Y")
    left.approve(key, event)
    equal(left.last, left.line("acknowledgments.jsonl")[1],
          "/left/acknowledgments", "sealed left positive ACK differs")


def settled_decision(arm, decision, audits):
    """Attach settled counts and the independently authenticated prefix counts."""
    totals, gaps = counts(arm)
    return dict(**decision, counts=totals, count_gaps=gaps, authenticated_prefix_counts={
        name: prefix_counts(audit) for name, audit in audits.items() if decision["arms"][name]["valid"]})


def gate(arm, production, source, rng, deadline, *, channel=None, reference=None, fixture=False,
         offered=None):
    """Use one causal decision and delivery path for live and read-only replay."""
    with ExitStack() as stack:
        mine = C.ArmEvidence(arm, production, source, rng, stack, fixture=fixture)
        side = arm.name
        left = reference.audit(production, source, rng) if reference else None
        acks = delivery = None
        if channel is not None:
            acks = stack.enter_context((arm / "acknowledgments.jsonl").open("xb"))
            delivery = stack.enter_context((arm / "delivery.jsonl").open("xb"))
        previous = None
        for cursor, key in enumerate(KEYS):
            decision = None
            delivered = False
            mine.offer_ref = None
            try:
                if channel is not None:
                    channel.settimeout(C.time_left(deadline) if fixture else arm_time_left(deadline))
                    tag = channel.recv(1)
                    check(tag == b"E", f"worker offer missing at {key}: {tag!r}")
                    if previous:
                        seen_ack(mine, *previous)
                event = mine.offer()
                if offered is not None:
                    offered(key)
                decision, audits, events = decide_offer(key, mine, event, reference, left, cursor)
                if channel is not None and not fixture and key[1] == "boundary" and decision["byte"] == "Y":
                    sync_boundary(arm, event)
                if reference:
                    confirm_left(left, key, events["left"])
                final = decision["outcome"] != "CONTINUE"
                row = C.delivery(side, event, decision)
                if channel is None:
                    seen_ack(mine, event, key, decision["byte"])
                    equal(row, mine.line("delivery.jsonl")[1], "/delivery", "parent delivery differs")
                else:
                    O.append(delivery, row)
                if decision["byte"] == "Y":
                    mine.approve(key, event)
                    if channel is None:
                        equal(mine.last, mine.line("acknowledgments.jsonl")[1],
                              "/acknowledgments", "positive ACK differs")
                    else:
                        O.append(acks, mine.last)
                if final:
                    decision = settled_decision(arm, decision, audits)
                    if channel is None:
                        mine.finish(key)
                        for name in ("delivery.jsonl", "acknowledgments.jsonl"):
                            check(not mine.stream(name).read(1), f"trailing {name}")
                        equal(read(arm / "decision.json"), decision, "/decision", "offline verdict differs")
                    else:
                        save(arm / "decision.json", decision)
                if channel is not None:
                    channel.sendall(decision["byte"].encode("ascii"))
                    delivered = True
                if final:
                    return decision
                previous = event, key, decision["byte"]
            except (ValueError, OSError, KeyError, TypeError, IndexError) as exc:
                if channel is not None:
                    save(arm / "gate-error.json", dict(tick=key[0], event=key[1],
                         error=str(exc), error_type=type(exc).__name__, last_parent_positive=mine.last,
                         original_row=mine.offer_ref, verdict=decision, time_hkt=O.now()))
                    if not delivered:
                        try:
                            channel.sendall(b"N")
                        except OSError:
                            pass
                raise
    raise ValueError("missing terminal gate decision")


class RecordedSolverInput(C.RecordedSolverInput):
    """Retain any bytes accepted by the native pipe, including a short write."""

    def write(self, data):
        gate_state = self.callbacks
        check(gate_state.pending_wire == [data] and gate_state.solves.count == gate_state.sent_count + 1,
              "unapproved solver pipe bytes")
        size = self.stream.write(data)
        if size:
            C.write_bytes(gate_state.logs["requests-wire.jsonl"], data[:size])
        check(size == len(data), "short solver write")
        gate_state.pending_wire.pop()
        gate_state.sent_count += 1
        gate_state.trace("send")
        return size


C.RecordedSolverInput = RecordedSolverInput


def worker(reg_path, fd):
    """Authenticate the fork and its one-time arm claim before importing Isaac."""
    out = Path(os.environ["RL_OUT"])
    repo = Path(os.environ["RL_REPO"])
    arm = Path.cwd()
    side = arm.name
    check(side in ("left", "right") and arm == out / side
          and reg_path == arm / "launch.json" and reg_path.resolve(strict=True) == reg_path,
          "native arm cwd and registration")
    frozen = authority(repo, out, live=True)
    parent = O.process_identity(os.getppid())
    claim = read(out / "owner-claim.json")
    check(claim["identity"] == parent and claim["authority"] == frozen
          and parent["ppid"] == 1 and parent["argv"] == O.owner_argv(SCRIPT)
          and parent["executable"] == str(Path("/usr/bin/python3").resolve()), "native owner identity")
    reg = read(reg_path)
    launch_sha = digest(reg_path)
    python = Path(os.environ["RL_ISAAC_PYTHON"])
    identity = O.process_identity(os.getpid())
    argv = [str(python), "-B", "-u", str(SCRIPT), "--worker", str(reg_path), str(fd),
            "--output-dir", str(arm), *O.CLI]
    check(os.environ.get("PREFIX_REG_SHA") == launch_sha and identity["argv"] == reg["argv"] == argv
          and sys.argv == argv[3:] and sys.executable == str(python)
          and identity["executable"] == str(python.resolve(strict=True))
          and digest(python) == O.INTERPRETER_SHA and os.getsid(0) == os.getpgrp() == identity["pid"]
          and reg["launch_id"] == f"{KEY}-{side}-01" and reg["arm"] == side
          and reg["repo"] == str(repo) and reg["parent_pid"] == parent["pid"]
          and reg["authority"] == frozen and reg["limits"] == O.LIMITS
          and os.environ.get("LANDING_V2_WORKER") == "1"
          and 0. < reg["deadline"] - time.monotonic() <= BOUNDS["arm_wall_s"], "native arm argv or budget")
    with socket.socket(fileno=os.dup(fd)) as channel:
        check(channel.family == socket.AF_UNIX and channel.type == socket.SOCK_STREAM, "owner channel type")
        size = struct.calcsize("3i")
        peer = struct.unpack("3i", channel.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, size))
        check(peer == (parent["pid"], os.getuid(), os.getgid()), "owner channel credentials")
        channel.settimeout(C.time_left(reg["deadline"]))
        check(channel.recv(1) == b"A", "missing arm release")
    spawn = read(arm / "spawned.json")
    check(spawn["pid"] == identity["pid"] and spawn["ppid"] == parent["pid"]
          and spawn["launch_sha256"] == launch_sha
          and read(arm / "parent-worker-process.json") == identity
          and O.process_identity(os.getppid()) == parent, "parent fork receipt")
    if side == "right":
        O.checked_hash(out / "left-seal.json", reg["reference_manifest_sha256"])
        check(read(out / "left-seal.json")["outcome"] == "PRE_RESERVE_VERIFIED", "left was not completed")
    else:
        check(reg["reference_manifest_sha256"] is None, "left unexpectedly has a reference")
    C.time_left(reg["deadline"])
    save(arm / "started.json", dict(identity=identity, launch_sha256=launch_sha, time_hkt=O.now()))
    del sys.argv[1:4]
    C.native_worker(reg, arm, repo, fd, identity)


def reap_group(proc):
    """Reap the arm and terminate any remaining process in its private group."""
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait(timeout=5)


def launch(side, repo, out, python, reg, source, production, native, rng, deadline, frozen, result, reference):
    """Claim one arm before its fork and supervise its only native session."""
    arm = out / side
    arm.mkdir(mode=0o700)
    start = time.monotonic()
    arm_deadline = min(deadline, start + BOUNDS["arm_wall_s"])
    launch_id = f"{KEY}-{side}-01"
    state = dict(arm=side, launch_id=launch_id, start_hkt=O.now())
    result["arms"].append(state)
    proc = None
    decision = None
    failure = None
    attempted_fork = False
    claim = arm / "launch.json"
    try:
        with ExitStack() as stack:
            parent, child = socket.socketpair()
            stack.enter_context(parent)
            stack.enter_context(child)
            log = stack.enter_context((arm / "kit.log").open("xb"))
            argv = [str(python), "-B", "-u", str(SCRIPT), "--worker", str(claim), str(child.fileno()),
                    "--output-dir", str(arm), *O.CLI]
            native_files = {str(path): reg["inputs"][str(path)] for path in native}
            for name, value in native_files.items():
                O.checked_hash(name, value)
            fields = {name: source[name] for name in ("trajectory", "table_config", "initial_template",
                                                       "model", "approach_settings", "executable", "libraries")}
            C.time_left(arm_deadline)
            save(claim, dict(**state, **fields, repo=str(repo), argv=argv, parent_pid=os.getpid(),
                             limits=O.LIMITS, native_files=native_files, authority=frozen, deadline=arm_deadline,
                             reference_manifest_sha256=reference.sha if reference else None))
            launch_sha = digest(claim)
            env = {**os.environ, "LANDING_V2_WORKER": "1", "PREFIX_REG_SHA": launch_sha}
            save(arm / "fork-intent.json", dict(launch_sha256=launch_sha, time_hkt=O.now()))
            output_fd = os.open(out, os.O_DIRECTORY)
            try:
                os.fsync(output_fd)
            finally:
                os.close(output_fd)
            attempted_fork = True
            proc = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, pass_fds=(child.fileno(),),
                                    start_new_session=True, cwd=arm, env=env)
            result["episodes"] += 1
            state["pid"] = proc.pid
            save(arm / "spawned.json", dict(pid=proc.pid, ppid=os.getpid(), launch_sha256=launch_sha,
                                           time_hkt=O.now()))
            save(arm / "parent-worker-process.json", O.process_identity(proc.pid))
            child.close()
            parent.sendall(b"A")

            def capture_identity(key):
                """Verify the solver process while it is blocked on its first request."""
                if key == (0, "boundary"):
                    receipt = read(arm / "solver-process.json")
                    actual = O.process_identity(receipt["process"]["pid"])
                    check(actual == receipt["process"] and actual["ppid"] == proc.pid,
                          "parent-observed solver differs")
                    save(arm / "parent-solver-process.json", actual)

            decision = gate(arm, production, source, rng, arm_deadline, channel=parent,
                            reference=reference, offered=capture_identity)
            proc.wait(timeout=arm_time_left(arm_deadline))
    except Exception as exc:
        failure = exc
        state["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        state["spawn_status"] = ("started" if proc is not None else
                                 "unknown" if attempted_fork else "not_started")
        if proc is not None:
            reap_group(proc)
            state.update(exit=proc.returncode, end_hkt=O.now(), elapsed_s=time.monotonic() - start)
            try:
                log_path = O.kit_log_path(arm / "kit.log", python)
                with (arm / "kit-internal.log").open("xb") as retained:
                    C.write_bytes(retained, log_path.read_bytes())
                state["kit_internal_log"] = dict(source=str(log_path), sha256=digest(arm / "kit-internal.log"))
            except (OSError, ValueError) as exc:
                state["kit_log_error"] = str(exc)
        else:
            state["end_hkt"] = O.now()
        state["counts"], state["count_gaps"] = counts(arm)
        if decision is not None:
            state["last_parent_positive"] = decision["last_agreed"][side]
            if decision["byte"] == "Y":
                state["last_parent_positive"] = read_last_ack(arm)
        elif (arm / "gate-error.json").exists():
            state["last_parent_positive"] = read(arm / "gate-error.json")["last_parent_positive"]
        save(arm / "exit.json", state)
    if failure is not None:
        raise failure
    check(proc.returncode == 0 and state["elapsed_s"] <= BOUNDS["arm_wall_s"], "native worker exit or wall budget")
    return decision


def read_last_ack(arm):
    """Read the final durable positive decision from the completed arm."""
    return O.rows(arm / "acknowledgments.jsonl")[-1]


def verify_runtime(arm, repo, source, frozen):
    """Check native identity, loaded assets, packages, exit and original RGB cadence."""
    claim = read(arm.parent / "owner-claim.json")
    launch = read(arm / "launch.json")
    end = read(arm / "exit.json")
    start = read(arm / "started.json")
    fork = read(arm / "spawned.json")
    intent = read(arm / "fork-intent.json")
    worker_id = read(arm / "parent-worker-process.json")
    solver_id = read(arm / "parent-solver-process.json")
    solver = read(arm / "solver-process.json")
    close = read(arm / "worker-preclose.json")
    session_exit = read(arm / "native-exit.json")
    verify_authority(launch, claim, frozen)
    python = Path(source["interpreter"])
    spec = dict((name, source[name]) for name in ("trajectory", "table_config", "initial_template",
                                                  "model", "approach_settings", "executable", "libraries"))
    equal(spec, {name: launch[name] for name in spec}, "/launch", "native source binding")
    prefix = [str(python), "-B", "-u", str(SCRIPT), "--worker", str(arm / "launch.json")]
    argv = launch["argv"]
    check(argv == [*prefix, argv[len(prefix)], "--output-dir", str(arm), *O.CLI]
          and argv[len(prefix)].isdigit() and argv == worker_id["argv"]
          and worker_id["executable"] == str(python.resolve(strict=True))
          and launch["launch_id"] == end["launch_id"] == f"{KEY}-{arm.name}-01"
          and launch["limits"] == O.LIMITS and launch["repo"] == str(repo)
          and start["launch_sha256"] == fork["launch_sha256"] == intent["launch_sha256"]
          == digest(arm / "launch.json") and end["spawn_status"] == "started"
          and worker_id == start["identity"] == close["identity"]
          and worker_id["pid"] == fork["pid"] == end["pid"]
          and worker_id["ppid"] == claim["identity"]["pid"] == fork["ppid"] == launch["parent_pid"]
          and solver_id == solver["process"] and solver_id["ppid"] == worker_id["pid"]
          and len({worker_id["pid"], worker_id["ppid"], solver_id["pid"]}) == 3
          and claim["identity"]["start_ticks"] <= worker_id["start_ticks"] <= solver_id["start_ticks"],
          "recorded native process or launch")
    exe = Path(source["executable"])
    inputs = read(STAGE / "registration.json")["inputs"]
    paths = [str(exe), *source["libraries"], str(exe.with_name("libmpc_089.a"))]
    mapped = {row.split(maxsplit=5)[-1] for row in solver["raw_maps"].splitlines()}
    libs = {Path(name).name: str(Path(name).resolve(strict=True)) for name in source["libraries"]}
    check(launch["native_files"] == {name: inputs[name] for name in paths}
          and solver_id["argv"] == [str(exe)] and Path(solver_id["executable"]) == exe.resolve()
          and solver["libraries"] == libs and set(libs.values()).issubset(mapped)
          and solver["sha256"] == {Path(name).name: inputs[name] for name in source["libraries"]},
          "native solver executable or mapped libraries")
    for name in paths:
        O.checked_hash(name, inputs[name])
    origins = read(arm / "modules.json")
    for name, relative in O.MODULES.items():
        check(origins[name]["file"] == str(repo / relative), f"native module path {name}")
        O.checked_hash(repo / relative, origins[name]["sha256"])
    for name, (relative, value) in O.LAB_SOURCES.items():
        check(origins[name] == dict(file=str(O.LAB / relative), sha256=value), f"Isaac Lab source {name}")
        O.checked_hash(O.LAB / relative, value)
    check(origins["isaaclab"]["version"] == "0.54.2", "Isaac Lab version")
    for name in ("package-modules.json", "packages-before-make.json"):
        O.verify_package_receipt(python, inputs, read(arm / name))
    O.verify_torch_backend(read(arm / "torch-backend.json"), read(arm.parent / "torch-cpu-backend.json"))
    check(read(arm / "kit-renderer.json") == O.renderer(arm / "kit.log"), "active renderer")
    assets = O.asset_files(python)
    equal(dict(paths=dict(robot=str(O.ASSET_ROOT / O.ROBOT_USD), grid=str(O.ASSET_ROOT / O.GRID_USD)),
               manifest_sha256=O.ASSET_MANIFEST_SHA), read(arm / "asset-paths.json"),
          "/asset-paths", "spawner assets")
    check({str(O.ASSET_ROOT / name) for name in assets if name.endswith(".usd")}
          .issubset(read(arm / "usd-layers.json")), "active USD layers")
    event = O.rows(arm / "events.jsonl")[0]["science"]
    equal(dict(**event["gym_startup"], after_reset=event["gym"], reset=event["reset"]),
          read(arm / "gym-startup.json"), "/gym-startup", "actual make/reset receipts")
    check(end["exit"] == session_exit["solver_exit"] == 0 and 0 < end["elapsed_s"] <= BOUNDS["arm_wall_s"]
          and close["completion_sha256"] == digest(arm / "worker-stop.json")
          and "Simulation App Shutting Down" in (arm / "kit-internal.log").read_text(errors="replace"),
          "native exit and Kit shutdown")
    O.checked_hash(arm / "kit-internal.log", end["kit_internal_log"]["sha256"])
    timestamps = [claim["time_hkt"], launch["start_hkt"], intent["time_hkt"], fork["time_hkt"], start["time_hkt"],
                  solver["start_hkt"], solver["identified_hkt"], session_exit["time_hkt"],
                  close["time_hkt"], end["end_hkt"]]
    times = [datetime.fromisoformat(value) for value in timestamps]
    check(times == sorted(times) and all(time.utcoffset().total_seconds() == 28800 for time in times),
          "arm time ordering")
    decision = read(arm / "decision.json")
    tick, kind = decision["tick"], decision["event"]
    frames = O.rows(arm / "frames.jsonl")
    expected = list(range(0, tick + (kind != "boundary" or decision["byte"] == "Y"), 5))
    check([row["tick"] for row in frames] == expected, "original RGB cadence")
    for row in frames:
        name = f"frame-{row['tick']:04d}.png"
        check(row["path"] == name and row["time_s"] == row["tick"] * .01, "RGB frame receipt")
        O.checked_hash(arm / name, row["sha256"])
    host = read(arm.parent / "host.json")
    check(host["parent"] == claim["identity"] and host["interpreter"]["path"] == str(python)
          and host["interpreter"]["sha256"] == O.INTERPRETER_SHA, "host and interpreter identity")
    O.check_host_gpu(host["nvidia_smi"], host["vulkan_devices"])
    probe = read(arm.parent / "offline-assets.json")
    check(probe["outcome"] == "OFFLINE_USD_RESOLVED" and probe["exit"] == 0
          and probe["physics_steps"] == 0 and probe["manifest_sha256"] == O.ASSET_MANIFEST_SHA
          and probe["mdl_sha256"] == O.PBR_SHA
          and probe["files"] == {name: {field: value[field] for field in ("sha256", "references")}
                                for name, value in assets.items()}, "offline USD closure receipt")
    return dict(worker=worker_id, solver=solver_id, rgb_frames=len(frames), elapsed_s=end["elapsed_s"])


def arm_summary(arm, decision):
    """Compute the scientific summary from this arm's actual accepted prefix."""
    events = O.rows(arm / "events.jsonl")
    boundaries = [event for event in events if event["kind"] == "boundary"]
    replies = O.rows(arm / "responses.jsonl")
    packet = boundaries[-1]["science"]["packet"]
    causal = boundaries[-1]["science"]["state"]["causal"]
    last = next((reply for reply in reversed(replies) if reply["validated_u0"] is not None), None)
    totals, gaps = counts(arm)
    equal(decision["counts"], totals, "/counts", "settled operation counts")
    check(not gaps, "completed verdict has uncertain counts")
    final = decision["outcome"] == "PRE_RESERVE_VERIFIED"
    if final:
        check(len(events) == 532 and len(O.rows(arm / "ack-seen.jsonl")) == 532
              and len(boundaries) == 222 and len(replies) == 44 and replies[-1]["observation"]["tick"] == 216
              and events[-1]["kind"] == "pre_reserve" and causal["arrival_time_s"] == 2.21
              and math.isclose(causal["source_time_s"], 2.19, rel_tol=0., abs_tol=1e-12),
              "full arm endpoint")
        equal(dict(commands_reserved=221, commands_observed=221, plant_payloads=221, requests_sent=44,
                   physics_reserved=223, physics_completed=223, solver_reserved=44, solver_responses=44,
                   validated_response_records=44, queued=44), totals, "/counts", "full arm counts")
    return dict(events=len(events), positive_acks=len(O.rows(arm / "acknowledgments.jsonl")),
                boundaries=len(boundaries), **O.materialized_chains(events),
                request_bytes_sha256=digest(arm / "requests-wire.jsonl"),
                response_bytes_sha256=digest(arm / "responses-wire.jsonl"),
                handoff_tick=packet["record"]["handoff_tick"] if packet else None,
                ownership=packet["record"]["ownership"] if packet else "APPROACH",
                applied_control=packet["record"]["applied_control"] if packet else None,
                arrival_time_s=causal["arrival_time_s"], source_time_s=causal["source_time_s"],
                last_solver_tick=replies[-1]["observation"]["tick"] if replies else None,
                last_validated_candidate=last, next_command_delta=0 if final else None,
                solve_45_deltas=dict(queue=0, reserve=0, send=0, response=0) if final else None)


def settle(arm, repo, production, source, rng, deadline, frozen, reference, *, verify=False):
    """Replay the verdict after process exit and verify the matching seal."""
    decision = gate(arm, production, source, rng, deadline, reference=reference)
    summary = dict(decision=decision, runtime=verify_runtime(arm, repo, source, frozen),
                   prefix=arm_summary(arm, decision))
    if verify:
        with ExitStack() as stack:
            sealed = SealedArm(arm, stack)
            manifest = read(sealed.manifest)
            check(manifest["outcome"] == decision["outcome"] and manifest["arm"] == arm.name
                  and manifest["launch_sha256"] == digest(arm / "launch.json"), "arm seal settlement")
            summary["seal_sha256"] = sealed.sha
    else:
        summary["seal_sha256"] = seal(arm, decision)
    if reference:
        left = read(reference.manifest)
        launch = read(arm / "launch.json")
        check(launch["reference_manifest_sha256"] == reference.sha
              and read(reference.path / "exit.json")["end_hkt"] <= left["time_hkt"] <= launch["start_hkt"],
              "right arm did not launch against reaped and sealed left")
        reference.confirm()
    return summary


def sequential_fixture(root, production, archive, source, replacements, rng, deadline):
    """Prove the left-seal/right-read route with actual fixture ACK handshakes."""
    path = root / "sequential-control"
    path.mkdir()
    evidence = {}
    with ExitStack() as stack:
        reference = None
        left_time = None
        for side, factor, expected in (("left", None, "PRE_RESERVE_VERIFIED"),
                                       ("right", "seed91", "PREFIX_DIVERGENCE")):
            arm = path / side
            arm.mkdir()
            pid, channel = C.launch_fixture(arm, production, archive, source, factor, replacements, deadline, {})
            try:
                with channel:
                    decision = gate(arm, production, source, rng, deadline, channel=channel,
                                    reference=reference, fixture=True)
                status = C.reap(pid, min(time.monotonic() + 5., deadline))
                pid = None
                check(status == 0, "sequential fixture worker exit")
            finally:
                if pid is not None:
                    try:
                        os.kill(pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    try:
                        os.waitpid(pid, 0)
                    except ChildProcessError:
                        pass
            equal(decision, gate(arm, production, source, rng, deadline, reference=reference, fixture=True),
                  "/sequential", "offline sequential fixture")
            check(decision["outcome"] == expected, "sequential fixture decision")
            evidence[side] = decision
            seal(arm, decision)
            if side == "left":
                reference = SealedArm(arm, stack, fixture=True)
                left_time = read(reference.manifest)["time_hkt"]
            else:
                check(left_time <= read(arm.parent / "right-seal.json")["time_hkt"], "sequential seal order")
                reference.confirm()
                check(decision["tick"] == 110 and decision["event"] == "boundary"
                      and decision["first_difference"]["field"] == C.TORCH_POINTER
                      and decision["counts"]["commands_reserved"] == 110
                      and decision["counts"]["physics_reserved"] == decision["counts"]["physics_completed"] == 112
                      and decision["counts"]["queued"] == decision["counts"]["solver_reserved"]
                      == decision["counts"]["requests_sent"] == decision["counts"]["solver_responses"] == 22,
                      "right crossed the first difference")
    return evidence


def short_reservation_controls(root, production, archive, source, rng, deadline):
    """Inject a real short write only at the selected fixture reservation."""
    cases = {}
    for operation, completed, last in (("command", 0, (0, "command")), ("solver", 1, (1, "request"))):
        arm = root / f"short-{operation}" / "left"
        arm.mkdir(parents=True)

        class ShortLedger(DurableLedger):
            """Constrain one ledger write without constraining ACKs or other logs."""

            def reserve(self, tick):
                if self.operation != operation:
                    return super().reserve(tick)
                limits = resource.getrlimit(resource.RLIMIT_FSIZE)
                resource.setrlimit(resource.RLIMIT_FSIZE, (17, limits[1]))
                try:
                    super().reserve(tick)
                finally:
                    resource.setrlimit(resource.RLIMIT_FSIZE, limits)

        fixture_production = SimpleNamespace(**vars(production))
        fixture_production.Ledger = ShortLedger
        pid, channel = C.launch_fixture(arm, fixture_production, archive, source, None, {}, deadline, {})
        try:
            with channel:
                try:
                    gate(arm, fixture_production, source, rng, deadline, channel=channel, fixture=True)
                except ValueError as exc:
                    check("worker offer missing" in str(exc), "unexpected short-write gate failure")
                else:
                    raise ValueError("short reservation did not stop the shared gate")
        finally:
            status = C.reap(pid, min(time.monotonic() + 5, deadline))
        error = read(arm / "worker-error.json")
        name = "commands.jsonl" if operation == "command" else "solvers.jsonl"
        raw = (arm / name).read_bytes()
        replay = replay_truncated(arm, production, source, rng, None, fixture=True)
        trace = [row["phase"] for row in O.rows(arm / "operation-trace.jsonl")]
        check(status == 1 and error["type"] == "OSError"
              and f"{operation} reservation short write: 17/" in error["message"]
              and raw == b'{"count":1,"event'
              and (replay["last_positive"]["tick"], replay["last_positive"]["event"]) == last,
              "short-write receipt or last ACK differs")
        check(len(O.rows(arm / "original/commands.jsonl")) == completed
              and len(O.rows(arm / "arrived_packets.jsonl")) == completed
              and len(O.rows(arm / "native_solves.jsonl")) == 2 * (completed + 2)
              and len(O.rows(arm / "original/native_solves.jsonl")) == 2 * (completed + 2)
              and trace == (["queue"] if operation == "solver" else [])
              and all((arm / log).stat().st_size == 0 for log in
                      ("requests-wire.jsonl", "responses-wire.jsonl", "original/solvers.jsonl",
                       "responses.jsonl")), "operation crossed an incomplete reservation")
        cases[operation] = dict(short_bytes=len(raw), sha256=sha256(raw).hexdigest(),
                                next_advances=0, next_sends=0, next_responses=0,
                                last_ack=replay["last_positive"], trace=trace)
    return cases


def denominator_controls(root, repo, production, source, rng, deadline):
    """Exercise the read-only verifier with valid, omitted and missing summaries."""
    out = root / "denominator-fixture"
    arm = out / "left"
    arm.mkdir(parents=True)
    frozen = dict(case="software-denominator-fixture")
    save(out / "owner-claim.json", dict(authority=frozen, identity=dict(pid=100)))
    launch_id = f"{KEY}-left-01"
    save(arm / "launch.json", dict(arm="left", launch_id=launch_id, repo=str(repo), parent_pid=100,
                                  limits=O.LIMITS, authority=frozen, reference_manifest_sha256=None))
    launch_sha = digest(arm / "launch.json")
    save(arm / "fork-intent.json", dict(launch_sha256=launch_sha, time_hkt=O.now()))
    save(arm / "spawned.json", dict(pid=101, ppid=100, launch_sha256=launch_sha, time_hkt=O.now()))
    end = dict(arm="left", launch_id=launch_id, pid=101, exit=1, spawn_status="started", end_hkt=O.now())
    save(arm / "exit.json", end)
    manifest = seal(arm, dict(outcome="EVIDENCE_INCOMPLETE"))
    totals, gaps = counts(arm)
    replay = replay_truncated(arm, production, source, rng, None, fixture=True)
    state = dict(**end, seal_sha256=manifest, counts=totals, count_gaps=gaps, truncated_replay=replay)
    summary = dict(experiment_key=KEY, outcome="EVIDENCE_INCOMPLETE", updates=0, episodes=1, arms=[state])
    result_path = out / "result.json"

    def verify_fixture():
        return verify_originals(out, repo, production, source, rng, deadline, frozen, fixture=True)

    save(result_path, summary)
    report, status = verify_fixture()
    check(status == 0 and report["original_episodes"] == 1, "consistent startup-only settlement")
    result_path.unlink()
    save(result_path, dict(summary, episodes=0, arms=[]))
    omitted, status = verify_fixture()
    check(status == 1 and omitted["original_episodes"] == 1
          and any("result arm list differs" in row["error"] for row in omitted["errors"])
          and omitted["arms"]["left"]["truncated_replay"] == replay, "omitted launch escaped verification")
    result_path.unlink()
    missing, status = verify_fixture()
    check(status == 1 and missing["original_episodes"] == 1
          and missing["arms"]["left"]["truncated_replay"] == replay, "missing result hid arm originals")
    right = out / "right"
    right.mkdir()
    save(right / "fork-intent.json", dict(launch_sha256="fixture-incomplete-fork", time_hkt=O.now()))
    unknown, status = verify_fixture()
    check(status == 1 and unknown["original_episodes"] is None
          and (unknown["started_minimum"], unknown["started_maximum"]) == (1, 2)
          and unknown["arms"]["right"]["status"] == "unknown"
          and unknown["arms"]["right"]["truncated_replay"]["missing_offer"] == dict(tick=0, event="boundary"),
          "fork without PID was silently excluded")
    return dict(consistent=1, omitted=1, missing=1, unknown_bounds=[1, 2])


def recovery_controls(root, production, source, rng, deadline):
    """Check recorded isolation, missing ACK, empty prefix and pipe log failure."""
    path = root / "recovery-controls"
    path.mkdir()
    scope = "t3-rl-research-0005-2.service"
    static = dict(files={str(SCRIPT): digest(SCRIPT)}, frozen_admission_binding="software-control")
    isolation = dict(unit=scope, cgroup=f"0::/system.slice/{scope}",
                     namespaces=dict(pid="pid:[101]", net="net:[102]", mnt="mnt:[103]"),
                     output=str(path))
    frozen = dict(**static, isolation=isolation)
    claim = dict(authority=frozen)
    save(path / "owner-claim.json", claim)
    left = root / "sequential-control/left"
    with ExitStack() as stack:
        sealed = SealedArm(left, stack, fixture=True)
        complete = gate(left, production, source, rng, deadline, fixture=True)
        verify_authority(dict(authority=frozen), claim, recorded_authority(static, scope, path))
        check(complete["outcome"] == "PRE_RESERVE_VERIFIED" and len(sealed.rows) == 532,
              "complete sealed control")
        sealed.confirm()

    arm = path / "a-left/left"
    shutil.copytree(root / "cases/a-left/left", arm)
    ack = arm / "ack-seen.jsonl"
    rows = ack.read_bytes().splitlines(keepends=True)
    check(len(rows) == 520 and json.loads(rows[-1])["byte"] == "N", "lost-ACK fixture source")
    ack.write_bytes(b"".join(rows[:-1]))
    seal(arm, dict(outcome="EVIDENCE_INCOMPLETE"))
    with ExitStack() as stack:
        sealed = SealedArm(arm, stack, fixture=True)
        lost = replay_truncated(arm, production, source, rng, None, fixture=True)
        sealed.confirm()
    last = lost["last_offer"]
    error = lost["observed_verdict"]["arms"]["left"]["evidence_error"]
    check(lost["observed_verdict"]["outcome"] == "EVIDENCE_INCOMPLETE"
          and (last["tick"], last["event"], last["row"]["line"]) == (216, "request", 520)
          and lost["verified_worker_acks"] == 519 and lost["verified_parent_deliveries"] == 520
          and not lost["unconsumed_rows"]
          and last["worker_ack"]["status"] == "missing" and last["parent_delivery"]["status"] == "matched"
          and error["field"] == "/science/message" + C.FAULTS["source_time"]["field"]
          and (error["expected"], error["actual"]) == (2.14, 2.19)
          and counts(arm)[0]["solver_responses"] == 43, "missing rejection ACK hid the bad request")

    early = path / "startup/left"
    early.mkdir(parents=True)
    save(early / "launch.json", dict(case="software-startup"))
    seal(early, dict(outcome="EVIDENCE_INCOMPLETE"))
    with ExitStack() as stack:
        sealed = SealedArm(early, stack, fixture=True)
        startup = replay_truncated(early, production, source, rng, None, fixture=True)
        check(not sealed.rows and startup["missing_offer"] == dict(tick=0, event="boundary")
              and startup["last_offer"] is None and startup["verified_worker_acks"] == 0,
              "startup-only sealed control")

    pipe = path / "pipe"
    pipe.mkdir()
    wire = O.wire_request(dict(op="observe", observation={}, previous_control=[0., 0., 0., 0.]))
    with ExitStack() as stack:
        ledger = production.Ledger(pipe / "solvers.jsonl", O.LIMITS["solver"], "solver")
        stack.callback(ledger.close)
        ledger.reserve(1)
        reader, writer = C.ArchivePipe.open_pipe(stack)
        log = (pipe / "requests-wire.jsonl").open("xb")
        log.close()
        callbacks = SimpleNamespace(pending_wire=[wire], solves=ledger, sent_count=0,
                                    logs={"requests-wire.jsonl": log})
        try:
            RecordedSolverInput(callbacks, writer).write(wire)
        except ValueError:
            pass
        else:
            raise ValueError("closed wire log accepted a write")
        writer.close()
        received = reader.read()
        totals, gaps = counts(pipe)
        check(received == wire and totals["solver_reserved"] == 1 and totals["requests_sent"] is None
              and gaps["requests_sent"]["proven_minimum"] == 0
              and gaps["requests_sent"]["reservation_upper_bound"] == 1, "pipe send was reported as zero")
    return dict(complete_events=532, lost_ack=lost, startup=startup,
                pipe=dict(received_bytes=len(received), counts=totals, gap=gaps["requests_sent"]))


def preflight(root, repo, python, rng, deadline, reviewed):
    """Run the inherited and merged zero-physics controls before any native arm."""
    archive, source, replacements, receipt, native, controls = archive_preflight(repo, python, rng)
    O.source_paths(repo)
    production = C.production_sources(repo)
    check_native_entry(repo)
    check(len(KEYS) == 532 and KEYS[-1] == (221, "pre_reserve"), "gate event grid")
    baseline = {**C.BASE_COUNTS, "cases": []}
    C.run_matrix(root, production, archive, source, replacements, rng, deadline, baseline)
    sequence = sequential_fixture(root, production, archive, source, replacements, rng, deadline)
    recovery = recovery_controls(root, production, source, rng, deadline)
    short_writes = short_reservation_controls(root, production, archive, source, rng, deadline)
    denominator = denominator_controls(root, repo, production, source, rng, deadline)
    check(baseline["causal_216_online_rejections"] == baseline["causal_216_offline_reproductions"] == 6
          and baseline["controls_221_verified"] == 2 and baseline["terminal_221_rejections"] == 1
          and baseline["rng_prefix_divergences"] == 1, "registered zero-physics controls")
    report = dict(registered_inputs=20, historical=receipt, runtime_source=production.files,
                  frozen_admission_binding=reviewed, software_matrix=baseline,
                  sequential_control=sequence, recovery_controls=recovery, short_writes=short_writes,
                  denominator_controls=denominator, inherited=controls, episodes=0, updates=0)
    save(root / "preflight.json", report)
    return source, production, native, report


def recovery_document(path, errors):
    """Read a whole receipt and name the retained bytes if parsing fails."""
    checksum = None
    try:
        raw = path.read_bytes()
        checksum = sha256(raw).hexdigest()
        row = json.loads(raw)
        check(raw.endswith(b"\n") and type(row) is dict, "partial or non-object document")
        return row
    except (OSError, ValueError) as exc:
        errors.append(dict(path=path.name, sha256=checksum, error=str(exc)))
        return None


def launch_inventory(out, repo, frozen):
    """Derive the launch denominator from original receipts before reading any summary."""
    arms, errors = {}, []
    claim = read(out / "owner-claim.json")
    parent_pid = claim["identity"]["pid"]
    for side in ("left", "right"):
        arm = out / side
        manifest = out / f"{side}-seal.json"
        if not (arm.exists() or arm.is_symlink() or manifest.exists() or manifest.is_symlink()):
            continue
        state = arms[side] = dict(arm=side, launch_id=f"{KEY}-{side}-01", status="unknown")
        if not arm.is_dir() or arm.is_symlink():
            errors.append(dict(arm=side, error="missing or invalid arm directory"))
            continue
        local = []
        names = ("launch.json", "fork-intent.json", "spawned.json", "started.json",
                 "parent-worker-process.json", "exit.json")
        rows = {name: recovery_document(arm / name, local)
                for name in names if (arm / name).exists() or (arm / name).is_symlink()}
        launch, intent, spawn, start, process, end = (rows.get(name) for name in names)
        totals, gaps = counts(arm)
        state.update(counts=totals, count_gaps=gaps, exit=end)
        state["receipts"] = {name: digest(arm / name) for name, row in rows.items() if row is not None}
        launch_sha = state["receipts"].get("launch.json")
        pids = set()
        for name, row in (("spawned.json", spawn), ("started.json", start),
                          ("parent-worker-process.json", process), ("exit.json", end)):
            if row is None:
                continue
            identity = row.get("identity") if name == "started.json" else row
            if name == "exit.json" and "pid" not in row and row.get("spawn_status") != "started":
                continue
            pid = identity.get("pid") if type(identity) is dict else None
            if type(pid) is int and pid > 1 and pid != parent_pid:
                pids.add(pid)
            else:
                local.append(dict(path=name, error="invalid worker PID"))
            if name != "exit.json" and (type(identity) is not dict or identity.get("ppid") != parent_pid):
                local.append(dict(path=name, error="worker parent differs"))
        activity = [name for name in ("events.jsonl", "ack-seen.jsonl", "delivery.jsonl",
                                      "commands.jsonl", "native_solves.jsonl", "requests-wire.jsonl")
                    if (arm / name).is_file() and (arm / name).stat().st_size > 0]
        state["activity_records"] = activity
        if pids:
            state["status"] = "started"
            if len(pids) == 1:
                state["pid"] = next(iter(pids))
            else:
                local.append(dict(error="worker PID missing or conflicting", pids=sorted(pids)))
            if spawn is None or intent is None:
                local.append(dict(error="missing fork intent or spawn receipt"))
            if end is None or end.get("spawn_status") != "started" or type(end.get("exit")) is not int:
                local.append(dict(path="exit.json", error="missing or conflicting worker exit"))
        elif end is not None and end.get("spawn_status") == "not_started" and "fork-intent.json" not in rows:
            state["status"] = "not_started"
        else:
            local.append(dict(error="worker start status unknown", activity_records=activity))
        if end is not None and (end.get("arm") != side or end.get("launch_id") != state["launch_id"]):
            local.append(dict(path="exit.json", error="exit arm or launch identifier differs"))
        if launch is not None:
            try:
                verify_authority(launch, claim, frozen)
                check(launch.get("arm") == side and launch.get("launch_id") == state["launch_id"]
                      and launch.get("repo") == str(repo) and launch.get("parent_pid") == parent_pid
                      and launch.get("limits") == O.LIMITS, "launch identity differs")
            except (ValueError, TypeError, KeyError) as exc:
                local.append(dict(path="launch.json", error=str(exc)))
        elif state["status"] != "not_started" or "launch.json" in rows:
            local.append(dict(path="launch.json", error="missing or unreadable launch receipt"))
        for name, row in (("fork-intent.json", intent), ("spawned.json", spawn), ("started.json", start)):
            if row is not None and (launch_sha is None or row.get("launch_sha256") != launch_sha):
                local.append(dict(path=name, error="launch digest differs"))
        errors.extend(dict(arm=side, **item) for item in local)
    known = sum(state["status"] == "started" for state in arms.values())
    unknown = sum(state["status"] == "unknown" for state in arms.values())
    return dict(arms=arms, started_minimum=known, started_maximum=known + unknown,
                original_episodes=None if unknown else known, errors=errors)


def summary_conflicts(result, inventory):
    """Compare the summary to the independently discovered arms and start count."""
    if result is None:
        return ["result.json missing or unreadable"]
    states = result.get("arms")
    if type(states) is not list or any(type(state) is not dict for state in states):
        return ["result arm list missing or invalid"]
    errors = []
    if [state.get("arm") for state in states] != list(inventory["arms"]):
        errors.append("result arm list differs from original receipts")
    if (inventory["original_episodes"] is None or type(result.get("episodes")) is not int
            or result["episodes"] != inventory["original_episodes"]):
        errors.append("result episodes differ from original receipts or denominator is unknown")
    if (result.get("experiment_key") != KEY or type(result.get("updates")) is not int
            or result["updates"] != 0):
        errors.append("result experiment identity or update count differs")
    for state in states:
        side = state.get("arm")
        original = inventory["arms"].get(side) if type(side) is str else None
        if original is not None and (state.get("pid") != original.get("pid")
                or state.get("launch_id") != original["launch_id"]
                or state.get("spawn_status") != original["status"]):
            errors.append(f"{side} summary start receipt differs")
    return errors


def verify(out, repo, rng, deadline):
    """Reconstruct all observed arms and verify any result against the originals."""
    O.no_network()
    _, source = C.archive_source()
    O.source_paths(repo)
    production = C.production_sources(repo)
    frozen = authority(repo, out, live=False)
    report, status = verify_originals(out, repo, production, source, rng, deadline, frozen)
    print(json.dumps(report))
    return status


def verify_originals(out, repo, production, source, rng, deadline, frozen, *, fixture=False):
    """Inventory both launch slots and replay evidence even when the summary is lost."""
    inventory = launch_inventory(out, repo, frozen)
    errors = inventory.pop("errors")
    result = recovery_document(out / "result.json", errors)
    errors.extend(dict(error=error) for error in summary_conflicts(result, inventory))
    states = result.get("arms") if result else None
    by_side = {state["arm"]: state for state in states
               if type(state) is dict and state.get("arm") in ("left", "right")} if type(states) is list else {}
    verified = []
    with ExitStack() as stack:
        left = None
        for side, original in inventory["arms"].items():
            arm = out / side
            state = by_side.get(side, {})
            if side == "right" and left is None:
                errors.append(dict(arm=side, error="right arm lacks a verified sealed left prefix"))
            if not arm.is_dir() or arm.is_symlink():
                continue
            try:
                original["truncated_replay"] = replay_truncated(arm, production, source, rng, left, fixture=fixture)
                sealed = SealedArm(arm, stack, fixture=fixture)
                manifest = read(sealed.manifest)
                check(manifest["arm"] == side
                      and manifest["launch_sha256"] == original["receipts"].get("launch.json"),
                      "launch seal differs")
                original["seal_sha256"] = sealed.sha
                if "launch.json" in original["receipts"]:
                    launch = read(arm / "launch.json")
                    check(launch["reference_manifest_sha256"] == (left.sha if left else None),
                          "reference launch binding differs")
                    if left:
                        check(read(left.path / "exit.json")["end_hkt"] <= read(left.manifest)["time_hkt"]
                              <= launch["start_hkt"], "right launch preceded left exit or seal")
                replay = original["truncated_replay"]
                terminal = replay.get("observed_verdict", {}).get("outcome")
                summary = None
                if manifest["outcome"] in ("PRE_RESERVE_VERIFIED", "PREFIX_DIVERGENCE", "DIAGNOSTIC_STOP"):
                    check(terminal == manifest["outcome"], "sealed scientific outcome differs from replay")
                    summary = settle(arm, repo, production, source, rng, deadline, frozen, left, verify=True)
                elif terminal == manifest["outcome"] == "EVIDENCE_INCOMPLETE":
                    try:
                        summary = settle(arm, repo, production, source, rng, deadline, frozen, left, verify=True)
                    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
                        original["terminal_settlement_error"] = str(exc)
                if summary is not None:
                    original["verified"] = summary
                    verified.append(summary)
                    if side == "left" and terminal == "PRE_RESERVE_VERIFIED":
                        left = sealed
                    equal(state.get("verified"), summary, "/verified", "scientific settlement")
                else:
                    check(manifest["outcome"] == "EVIDENCE_INCOMPLETE"
                          and result is not None and result.get("outcome") == "EVIDENCE_INCOMPLETE"
                          and "verified" not in state and state.get("seal_sha256") == sealed.sha,
                          "truncated verdict or seal differs")
                    equal([state.get("counts"), state.get("count_gaps")],
                          [original["counts"], original["count_gaps"]], "/counts", "truncated arm counts")
                    equal(state.get("truncated_replay"), replay, "/truncated", "truncated receipt replay")
                sealed.confirm()
            except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
                errors.append(dict(arm=side, error=str(exc), error_type=type(exc).__name__))
    outcome = result.get("outcome") if result else None
    try:
        if outcome == "SAME_SAME_PREFIX_VERIFIED":
            check(len(verified) == 2 and all(row["decision"]["outcome"] == "PRE_RESERVE_VERIFIED"
                                             for row in verified), "two verified independent arms")
            for name in ("worker", "solver"):
                first, second = (row["runtime"][name] for row in verified)
                check((first["pid"], first["start_ticks"]) != (second["pid"], second["start_ticks"]),
                      "arm processes were not independent")
            equal(result["comparator_controls"], comparator_controls(out / "left"),
                  "/comparator-controls", "sealed copy controls")
        elif outcome in ("PREFIX_DIVERGENCE", "DIAGNOSTIC_STOP"):
            check(len(verified) == len(inventory["arms"]) and verified
                  and verified[-1]["decision"]["outcome"] == outcome, "stopped scientific outcome")
        elif outcome == "EVIDENCE_INCOMPLETE":
            check(len(inventory["arms"]) > len(verified)
                  or any(row["decision"]["outcome"] == outcome for row in verified),
                  "incomplete result lacks an incomplete arm")
        else:
            check(outcome == "ADMISSION_BLOCKED" and not inventory["arms"], "unverified outcome")
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        errors.append(dict(error=str(exc), error_type=type(exc).__name__))
    report = dict(outcome="NATIVE_EVIDENCE_UNRESOLVED" if errors else "SEALED_NATIVE_EVIDENCE_REPLAYED",
                  verified_arms=len(verified), **inventory, errors=errors, episodes=0, updates=0)
    return report, int(bool(errors))


def recovery_row(arm, name, stack):
    """Read legible originals and retain byte references to any partial record."""
    path = arm / name
    if path.is_file():
        stream = stack.enter_context(path.open("rb"))
        for number, raw in enumerate(stream, 1):
            ref = dict(path=name, line=number, sha256=sha256(raw).hexdigest())
            try:
                row = json.loads(raw) if raw.endswith(b"\n") else None
            except ValueError:
                row = None
            yield row, ref


def receipt_status(original, expected):
    """Describe whether a specific durable receipt matches the rebuilt row."""
    if original is None:
        return dict(status="missing")
    value, ref = original
    try:
        matched = O.canonical(value) == O.canonical(expected)
    except (ValueError, TypeError):
        matched = False
    return dict(status="matched" if matched else "differs", row=ref)


def replay_truncated(arm, production, source, rng, reference, *, fixture=False):
    """Replay every reachable offer, including the final offer without a worker ACK."""
    with ExitStack() as stack:
        mine = C.ArmEvidence(arm, production, source, rng, stack, fixture=fixture)
        left = reference.audit(production, source, rng) if reference else None
        offers = recovery_row(arm, "events.jsonl", stack)
        deliveries = recovery_row(arm, "delivery.jsonl", stack)
        seen = recovery_row(arm, "ack-seen.jsonl", stack)
        positives = recovery_row(arm, "acknowledgments.jsonl", stack)
        report = dict(verified_worker_acks=0, verified_parent_deliveries=0,
                      last_positive=None, last_offer=None)
        for cursor, key in enumerate(KEYS):
            original = next(offers, None)
            if original is None:
                report["missing_offer"] = dict(tick=key[0], event=key[1])
                break
            try:
                event = mine.offer()
                check(mine.offer_ref == original[1], "offer changed during replay")
                decision, audits, events = decide_offer(key, mine, event, reference, left, cursor)
                if reference:
                    confirm_left(left, key, events["left"])
            except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
                report["last_offer"] = dict(tick=key[0], event=key[1], row=original[1],
                                            audit_error=str(exc), error_type=type(exc).__name__)
                break
            local = C.delivery(arm.name, event, decision)
            worker = receipt_status(next(seen, None), dict(byte=decision["byte"], **local["offered"]))
            parent = receipt_status(next(deliveries, None), local)
            report["verified_worker_acks"] += worker["status"] == "matched"
            report["verified_parent_deliveries"] += parent["status"] == "matched"
            positive = (receipt_status(next(positives, None), local["offered"])
                        if decision["byte"] == "Y" else None)
            report["last_offer"] = dict(tick=key[0], event=key[1], row=original[1],
                                        worker_ack=worker, parent_delivery=parent, parent_positive=positive)
            if decision["outcome"] != "CONTINUE":
                report["observed_verdict"] = decision
                receipt = arm / "decision.json"
                # A crash after persisting the verdict can change the legibility of counts,
                # but cannot change any adjudicated fields or their original references.
                if receipt.is_file():
                    expected = settled_decision(arm, decision, audits)
                    fields = expected.keys() - {"counts", "count_gaps"}
                    try:
                        saved = read(receipt)
                        report["terminal_receipt_matches"] = type(saved) is dict and (
                            O.canonical({k: saved.get(k) for k in fields}) ==
                            O.canonical({k: expected[k] for k in fields}))
                    except (ValueError, OSError):
                        report["terminal_receipt_matches"] = False
            if positive is not None and worker["status"] == parent["status"] == positive["status"] == "matched":
                mine.approve(key, event)
                report["last_positive"] = mine.last
            else:
                break
            if decision["outcome"] != "CONTINUE":
                break
        report["unconsumed_rows"] = [row[1] for stream in (offers, deliveries, seen, positives)
                                     if (row := next(stream, None)) is not None]
        return report


def comparator_controls(arm):
    """Mutate in-memory copies of sealed rows and leave their originals intact."""
    rows = O.rows(arm / "events.jsonl")
    return O.negative_controls(dict(zip(KEYS, rows, strict=True)))


def run_native(repo, out, python, reg, frozen, deadline):
    """Execute at most two sequential arms under T3's single native debit."""
    parent = O.process_identity(os.getpid())
    check(Path.cwd() == out and parent["ppid"] == 1 and parent["argv"] == O.owner_argv(SCRIPT)
          and parent["executable"] == str(Path("/usr/bin/python3").resolve()), "T3 owner process")
    save(out / "owner-claim.json", dict(identity=parent, authority=frozen, time_hkt=O.now()))
    result = dict(experiment_key=KEY, started_hkt=O.now(), episodes=0, updates=0,
                  scored_episodes=0, legal_pairs=0, wait_value_samples=0, commit_legal=None, wait_legal=None,
                  scope=C.SCOPE, unobservable=O.UNOBSERVABLE, limits=BOUNDS, arms=[])
    try:
        with ExitStack() as stack:
            rng = stack.enter_context(O.rng_checker(python, RNG_CONTRACT))
            rng.audit = stack.enter_context((out / "rng-roundtrips.jsonl").open("xb"))
            save(out / "torch-cpu-backend.json", rng.identity)
            _, archived_source = C.archive_source()
            O.host_receipt(out, python, archived_source)
            save(out / "offline-assets.json", O.check_assets(python))
            scratch = out / "software-controls"
            scratch.mkdir()
            source, production, native, report = preflight(
                scratch, repo, python, rng, min(deadline, time.monotonic() + 450),
                frozen["frozen_admission_binding"])
            result["preflight_sha256"] = digest(scratch / "preflight.json")
            result["historical"] = report["historical"]
            reference = None
            for side in ("left", "right"):
                arm = out / side
                try:
                    decision = launch(side, repo, out, python, reg, source, production, native, rng,
                                      deadline, frozen, result, reference)
                    summary = settle(arm, repo, production, source, rng, deadline, frozen, reference)
                except Exception:
                    if result["arms"] and result["arms"][-1]["arm"] == side:
                        result["arms"][-1]["truncated_replay"] = replay_truncated(
                            arm, production, source, rng, reference)
                    raise
                state = result["arms"][-1]
                state["verified"] = summary
                equal(decision, summary["decision"], "/verdict", "online and replayed verdict")
                if decision["outcome"] != "PRE_RESERVE_VERIFIED":
                    result["outcome"] = decision["outcome"]
                    break
                if side == "left":
                    reference = SealedArm(arm, stack)
                else:
                    left_runtime = result["arms"][0]["verified"]["runtime"]
                    for name in ("worker", "solver"):
                        prior, actual = left_runtime[name], summary["runtime"][name]
                        check((prior["pid"], prior["start_ticks"]) != (actual["pid"], actual["start_ticks"]),
                              "arm processes were not independent")
                    result["comparator_controls"] = comparator_controls(reference.path)
                    reference.confirm()
                    result["outcome"] = "SAME_SAME_PREFIX_VERIFIED"
            for field, cap in (("commands_reserved", 442), ("physics_reserved", 446), ("physics_completed", 446),
                               ("solver_reserved", 88), ("requests_sent", 88), ("solver_responses", 88)):
                total = sum(state["counts"][field] for state in result["arms"])
                check(total <= cap, f"stage cap exceeded: {field}")
                result.setdefault("totals", {})[field] = total
            C.time_left(deadline)
        result["ended_hkt"] = O.now()
        save(out / "result.json", result)
        return 0
    except Exception as exc:
        result.update(outcome="EVIDENCE_INCOMPLETE" if result["arms"] else "ADMISSION_BLOCKED",
                      error=f"{type(exc).__name__}: {exc}", ended_hkt=O.now())
        for state in result["arms"]:
            arm = out / state["arm"]
            manifest = out / f"{arm.name}-seal.json"
            if not manifest.exists():
                try:
                    state["seal_sha256"] = seal(arm, result)
                except (OSError, ValueError) as seal_error:
                    state["seal_error"] = str(seal_error)
            else:
                state["seal_sha256"] = digest(manifest)
        save(out / "result.json", result)
        raise


def main():
    """Expose only an admitted native entry and explicitly offline software modes."""
    start = time.monotonic()
    mode = sys.argv[1:]
    if len(mode) > 2 and mode[0] == "--worker":
        worker(Path(mode[1]), int(mode[2]))
        return 0
    check(mode in ([], ["--check"], ["--verify"]), "unsupported command line")
    contract = Path(os.environ["RL_CONTRACT"]).resolve(strict=True)
    repo = Path(os.environ["RL_REPO"]).resolve(strict=True)
    python = Path(os.environ["RL_ISAAC_PYTHON"])
    deadline = start + BOUNDS["wall_s"] - 12
    if not mode:
        out = Path(os.environ["RL_OUT"])
        frozen = authority(repo, out, live=True)
        try:
            reg = registration(contract)
        except Exception as exc:
            save(out / "result.json", dict(experiment_key=KEY, outcome="ADMISSION_BLOCKED",
                                           episodes=0, updates=0, error=str(exc), ended_hkt=O.now()))
            raise
        return run_native(repo, out, python, reg, frozen, deadline)
    registration(contract)
    if mode == ["--verify"]:
        with O.rng_checker(python, RNG_CONTRACT) as rng:
            return verify(Path(os.environ["RL_OUT"]).resolve(strict=True), repo, rng, deadline)
    with prepared_repo(repo, SCRIPT.parent == CAMPAIGN / "work") as candidate:
        identity = source_identity(candidate)
        reviewed = binding(contract, identity)
        with tempfile.TemporaryDirectory(prefix="same-same-software-") as tmp, O.rng_checker(python, RNG_CONTRACT) as rng:
            _, _, _, report = preflight(Path(tmp), candidate, python, rng, deadline, reviewed)
            assets = O.check_assets(python)
            print(json.dumps(dict(outcome="SOFTWARE_PREFLIGHT_PASSED", episodes=0, updates=0,
                                  physics_steps=0, candidate=identity, native_assets=len(assets["files"]),
                                  historical_requests=report["historical"]["request_count"],
                                  fixture_cases=len(report["software_matrix"]["cases"]) + 11,
                                  short_writes=report["short_writes"],
                                  denominator_controls=report["denominator_controls"],
                                  recovery_controls=dict(
                                      complete_events=report["recovery_controls"]["complete_events"],
                                      lost_ack_event=report["recovery_controls"]["lost_ack"]["last_offer"]["event"],
                                      early_exit_verified=True,
                                      pipe_gap=report["recovery_controls"]["pipe"]["gap"]),
                                  frozen_admission_binding=reviewed)))
    return 0


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    os.umask(0o077)
    raise SystemExit(main())
