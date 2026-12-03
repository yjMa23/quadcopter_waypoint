#!/usr/bin/python3
"""Run the registered Otter 089 shift arm or verify evidence without launching it."""
from collections import Counter
from contextlib import ExitStack
from datetime import datetime
import fcntl
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import signal
import shutil
import operator
import socket
import struct
import subprocess
import sys
import tempfile
import time
import traceback
from types import SimpleNamespace
from unittest.mock import patch
import uuid


ROOT = Path("/home/wlsea1/.local/state/t3-rl-deployment")
CAMP = ROOT / "campaign"
STAGE = CAMP / "stages/0014"
LEGACY_STAGE = STAGE.with_name("0013")
LEGACY_RUNNER = LEGACY_STAGE / "attempt-1/run.py"
LEGACY_RUNNER_SHA = "ea40459f25bbadeafa2400984b0206d26ef66d52cb7689da5c3390ce51950a4c"
LEGACY_REG_SHA = "7054238004ab54c06bebbddd5367217d84f53514b2c10029beee2f3ee1627628"
LEGACY_INDEX_SHA = "e86911bc5391370e9bb2686ff13f6579d49f0670e64980f69ab720a52ce9e873"
LEGACY_KEY = "otter089-64210-native-first-interval-causal-v3"
CONTROL_ROOT = LEGACY_STAGE / "output/a-cold"
CONTROL_SEAL = CONTROL_ROOT.with_name("a-cold-seal.json")
CONTROL_SHA = "19f6b30afaac2bacd74955ce235a0e383ed104ff7c4156fb9f1ad0c6ab85117e"
CONTROL_ID = f"{LEGACY_KEY}-a-cold-01"
ELF_SHA = "6a91e360c485c38f029039808e43e033c4af82ee077671bc18e90b78415d7a81"
FIXTURE_MANIFEST_SHA = "a2b5a01f1b761fc3f3bc5e42dde185e377566f2da20cc530ab316470731c13de"
SCRIPT = Path(__file__).resolve()
BASE = "4b455699252674ec531e6e615679ec57c9b1b035"
KEY = "otter-sealed-cold-native-shift-first-step"
B_ID = f"{KEY}-b-shift-01"
GOAL = "RL_MPC_COMMIT_WAIT_VALUE_V1"
REG_SHA = "f3575d76fb6c3e99320da4880ae0e0b752638c7a6c39a69f225bd31374dd06dd"
SOURCE = "isaac_physx"
NS = 1_000_000_000
FROZEN = {
    "0005/outputs.json": "75206e1df6002624747c71b4c9541a3e7cbec88197206cceaba86606e6f23215",
    "0005/kit-initial-config.json": "65fd25cb18db43ead45278ed83fe714c457bc5f89609d0b4428773bb1736a92c",
    "0009/outputs.json": "62f9de395895999a999a3cdb953a350e03938f0739feb6951072db62f04e3dce",
    "0009/review.json": "8bf4c90c8fadd608f4121b8619e7776cea749f256e67ad4eca464d313bbab03a",
    "0007/registration.json": "99bd09429d2c62a643bd390ba90d630b074c94723ba73d4657cd92d693dfa7fa",
    "0008/registration.json": "b119958c6058f1944e6ac293f149f0a9f911a047467cd028ac80dafac8850844",
    "0009/registration.json": "ea3e6ed7aa3456f0da5e905dc9985a42cef5c783c725e3fe3a2678e703088a63",
    "0011/registration.json": "1d9f99ef23e6b30231eae1c97264e48bee55780fa334dc7f8337b32a0272d1ca",
}
HISTORY = ROOT / "evidence/transfer-capture-v1/t3-workflow-final.json"
HISTORY_SHA = "ed0d49829ba602a7d2b98f2afd7ac8b068714ebe575ffa181ba05c8fce2e6254"
REAL_CAP = 45
INCOMPLETE = "EVIDENCE_INCOMPLETE"
TERMINAL = tuple((221, name) for name in
                 ("pre_reserve", "response", "selection", "command", "wrench", "physics_apply"))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load(name, path, expected):
    """Load the reviewed implementation by content, without writing bytecode."""
    if digest(path.read_bytes()) != expected:
        raise ValueError(f"sealed runner changed: {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


S = load("otter_endpoint_0008", STAGE.with_name("0008") / "attempt-3/run.py",
         "b283de7574aa7076ce670f81f40d1ca670c5742b4eae2a8f4dbf921640c81e67")
D = load("otter_receipts_0009", STAGE.with_name("0009") / "attempt-1/run.py",
         "9a5f2ae03ea73d05f0258a1c24a89c90d08a255d82d1a9e0a2d083a85f877acc")
P = S.P
D.S, D.P = S, P
P.STAGE, P.KEY, P.BASE, P.SCRIPT, P.REG_SHA = STAGE, KEY, BASE, SCRIPT, REG_SHA
F, C, O, N = P.F, P.C, P.O, P.N
ARMS, BUDGETS = P.ARMS, P.BUDGETS
WIRE_SHA = D.WIRE_SHA
GRID = (*F.KEYS[:-1], *TERMINAL, D.BOUNDARY, D.NEXT)
CAUSAL_PHASE = dict(boundary=0, request=10, pre_reserve=10, response=40, selection=50,
                    command=60, wrench=70, physics_apply=80, next_reservation=100)
eq, need, read, sha, save = N.equal, N.require, N.read, N.sha, P.save
CONTROL = SimpleNamespace(root=CONTROL_ROOT, seal=CONTROL_SEAL, seal_sha=CONTROL_SHA,
                          launch_id=CONTROL_ID, runner=LEGACY_RUNNER)
B_LIMITS = BUDGETS[ARMS[1]]

EVIDENCE_ERRORS = (OSError, ValueError, TypeError, KeyError, IndexError, N.BoundaryError, C.Finding)


def document(path, name):
    """Give absent evidence a stable file and line even after the raw tree moves."""
    if not (path / name).is_file():
        raise D.EvidenceIssue(name, "one complete JSON record", None, unavailable=True,
                              source=dict(path=name, line=1))
    return D.document(path, name)


def registration(path):
    """Verify the exact plan and all registered direct inputs."""
    eq(path, STAGE / "registration.json", "stage registration path")
    O.checked_hash(path, REG_SHA)
    reg = read(path)
    eq((reg["base"], reg["goal"]), (BASE, GOAL), "registered goal and base")
    plan = reg["plan"]
    for field, expected in dict(experimentKey=KEY, kind="simulation", wallSeconds=900,
                                maxEpisodes=1, maxUpdates=0, paths=[], trainEvidence=[]).items():
        eq(plan[field], expected, f"plan/{field}")
    eq(sorted(reg["inputs"]), sorted(plan["inputs"]), "registered input set")
    eq(len(reg["inputs"]), 20, "registered input count")
    for file, expected in reg["inputs"].items():
        O.checked_hash(file, expected)
    return reg


def probe_assets(python):
    """Verify the frozen asset closure and record its live isolation separately."""
    probe = O.check_assets(python)
    content = {key: probe[key] for key in ("manifest_sha256", "files", "mdl_sha256")}
    paths = [O.ASSET_MANIFEST, O.ASSET_ROOT, *(O.ASSET_ROOT / name for name in content["files"]),
             O.isaac_install(python) / "kit/mdl/core/Base/OmniPBR.mdl"]
    for path in paths:
        need(os.statvfs(path).f_flag & os.ST_RDONLY, f"runtime asset mount is writable: {path}")
    eq(probe["network_namespace"], O.no_network(), "live USD parser network namespace")
    receipt = {key: value for key, value in probe.items() if key not in content}
    receipt.update(asset_content_sha256=digest(O.canonical(content)), readonly_paths=sorted(map(str, paths)))
    return content, receipt


def verify_asset_receipt(receipt, data, namespace):
    """Join a parser receipt to its own sandbox and the current immutable asset content."""
    need(type(receipt["stderr"]) is str and re.fullmatch(r"net:\[[1-9][0-9]*\]", namespace),
         "offline asset parser receipt metadata")
    eq(receipt, dict(data.asset_receipt, network_namespace=namespace, stderr=receipt["stderr"]),
       "offline asset parser and mount receipt")


def preflight(repo, contract, python):
    """Verify immutable transitive evidence and the exact candidate and runtime."""
    reg = registration(contract)
    O.checked_hash(LEGACY_STAGE / "registration.json", LEGACY_REG_SHA)
    O.checked_hash(LEGACY_RUNNER, LEGACY_RUNNER_SHA)
    O.checked_hash(LEGACY_STAGE / "outputs.json", LEGACY_INDEX_SHA)
    old_reg = read(LEGACY_STAGE / "registration.json")
    eq([old_reg["base"], old_reg["goal"], old_reg["plan"]["experimentKey"]],
       [BASE, GOAL, LEGACY_KEY], "0013 registration identity")
    eq(sorted(old_reg["inputs"]), sorted(old_reg["plan"]["inputs"]), "0013 input set")
    for path, expected in old_reg["inputs"].items():
        O.checked_hash(path, expected)
    O.checked_hash(CONTROL_ROOT.parent / "build/diagnostic.elf", ELF_SHA)
    for name, expected in FROZEN.items():
        O.checked_hash(STAGE.parent / name, expected)
    O.checked_hash(HISTORY, HISTORY_SHA)
    eq(read(HISTORY)["run"]["result"]["review"]["decision"], "pass", "historical software review")
    prior = F.registration(P.FIVE / "registration.json")
    num, cmake, archive, libs = N.registration(P.SIX / "registration.json")
    eq(archive, Path(read(P.CAPTURE)["native"]) / "terminal_diagnostic", "capture contract native path")
    for stage in ("0007", "0008", "0009", "0011"):
        parent = read(STAGE.with_name(stage) / "registration.json")
        eq(sorted(parent["inputs"]), sorted(parent["plan"]["inputs"]), f"{stage}/input set")
        for path, expected in parent["inputs"].items():
            O.checked_hash(path, expected)
    eq(read(STAGE.with_name("0009") / "review.json")["acceptEvidence"], True, "0009 evidence review")
    five, six = (read(stage / "outputs.json") for stage in (P.FIVE, P.SIX))
    seals = {}
    for side in ("left", "right"):
        name = f"{side}-seal.json"
        file = N.seal_file(P.FIVE / "output", five, name)
        index = read(file)["files"]
        eq(len(index), 84, f"{side}/seal count")
        for relative, item in index.items():
            eq(item, five[f"{side}/{relative}"], f"{side}/{relative}/output index")
        P.verify_index(file.parent / side, index)
        seals[side] = sha(file)
    eq(len(six), 495, "0006 output count")
    P.verify_index(P.SIX / "output", six)
    fixture_sources = frozen_fixture_sources()
    _, source = C.archive_source()
    for file, expected in source["files"].items():
        O.checked_hash(file, expected)
    completion = read(archive / "completion.json")
    expected = dict(status="INVALID_NATIVE_RESULT", handoff_tick=211, command_completed=221,
                    command_reserved=221, native_reserved=223, native_completed=223,
                    solver_calls=45, solver_completed=45, solver_reserved=45,
                    commit_legal=None, wait_legal=None)
    eq({key: completion[key] for key in expected}, expected, "contract native completion")
    archives, refs = N.archives(cmake, archive, libs)
    historical_arm = archive.parent
    native_registration = historical_arm / "terminal_diagnostic_registration.json"
    read(native_registration)
    native_operations = {name: sha(archive / name) for name in
                         ("completion.json", "responses.jsonl", "replay/prefix.jsonl", "arrived_packets.jsonl")}
    N.lines(archive / "arrived_packets.jsonl", 221)
    for file, count in (("commands.jsonl", 221), ("solvers.jsonl", 45), ("native_solves.jsonl", 446)):
        N.lines(archive / file, count)
        native_operations[file] = sha(archive / file)
    original_reply = N.parse(N.lines(archive / "responses.jsonl", 45)[-1])["response"]
    eq((original_reply["solver_called"], original_reply["raw_status"], original_reply["control"]),
       (True, 4, None), "native 221 archived response")
    offered = (P.SIX / "output/0006-A-cold/45/offered.bin").read_bytes()
    eq((len(offered), digest(offered)), (908, WIRE_SHA), "archived 221 request bytes")
    numerical_prior = {}
    for arm, status, kkt in (("0006-A-cold", 4, 1844.413774887848),
                             ("0006-B-shift", 0, 6.080221052826757e-9)):
        pipe = P.SIX / "output" / arm / "45"
        eq((pipe / "offered.bin").read_bytes(), offered, f"{arm}/same request")
        response = N.parse((pipe / "read.bin").read_bytes())
        eq((response["raw_status"], response["kkt_max"]), (status, kkt), f"{arm}/prior")
        numerical_prior[arm] = dict(raw_status=status, kkt_max=kkt, response_sha256=sha(pipe / "read.bin"))
    original = S.chain_rows(archive / "replay/prefix.jsonl", sha(cmake / "isaac_observed_nmpc"))
    eq(len(original), 222, "contract native prefix")
    for row in original:
        O.read_rng_bytes(archive, row["state"]["rng_state_sha256"])
    old_build = read(P.SIX / "output/build/build.json")
    for field in ("headers", "frozen_sources", "libraries"):
        for path, value in old_build[field].items():
            O.checked_hash(path, value)
    for path, info in old_build["tools"].items():
        O.checked_hash(path, info["sha256"])
    denominators = read(P.SIX / "output/denominators.json")
    for arm in N.ARMS:
        item = denominators[arm]
        eq((item["real_attempts"], item["tick_221_real"]), ([45, 45], [1, 1]),
           f"{arm}/historical entry denominator")
    eq(C.git(repo, "rev-parse", "HEAD").decode().strip(), BASE, "exact candidate commit")
    eq(C.git(repo, "status", "--porcelain", "--untracked-files=all"), b"", "candidate status")
    for side in seals:
        for receipt in read(P.FIVE / "output" / side / "modules.json").values():
            if "sha256" in receipt:
                path = Path(receipt["file"])
                if path.is_relative_to(CAMP / "candidate"):
                    path = repo / path.relative_to(CAMP / "candidate")
                O.checked_hash(path, receipt["sha256"])
    F.check_native_entry(repo)
    eq(str(python), source["interpreter"], "Isaac interpreter path")
    O.checked_hash(python, O.INTERPRETER_SHA)
    records = O.record_paths(python, prior["inputs"])
    assets, asset_receipt = probe_assets(python)
    kit = read(P.FIVE / "kit-initial-config.json")
    return SimpleNamespace(reg=reg, prior=prior, numerical=num, source=source, cmake=cmake, libs=libs,
                           archive=archive, archives=archives, refs=refs, original=original,
                           old_build=old_build, seals=seals, records=records, assets=assets,
                           asset_receipt=asset_receipt, control=CONTROL,
                           kit=kit, repo=repo, fixture_sources=fixture_sources,
                           native_registration_sha256=sha(native_registration),
                           native_operations=native_operations, numerical_prior=numerical_prior)


ENTRY_BUDGET = r'''
struct EntryBudget {
  int used = 0;
  bool reserve() {
    if (used >= 45) return false;
    ++used;
    return true;
  }
};
EntryBudget budget;
int check_entry_budget();
'''

ENTRY_SELFTEST = r'''
int stage::check_entry_budget() {
  // Every probe enters the real wrapper with no capsule and no accepted request.
  arm = "fixture-entry-cap";
  log_fd = open("entry-selftest.jsonl",O_WRONLY|O_CREAT|O_EXCL|O_CLOEXEC,0600);
  if (log_fd < 0) return 4;
  for (int i = 1; i <= 47; ++i) {
    try {
      __wrap_terminal_landing_acados_solve(nullptr);
      return 5;
    } catch (const std::runtime_error &) {
      if (budget.used != std::min(i,45) || entries != i) return 6;
    }
  }
  close(log_fd);
  std::puts("47 wrapper probes, 45 charged, 2 over-cap, 0 forwarded");
  return 0;
}
'''


def build(data, scratch, report, python):
    """Compile the frozen pipeline with an aggregate native cap and a wire receipt."""
    original_modify = N.modify_once
    body = original_modify(N.CPP, "bool fixture = false;", "bool fixture = false;\n" + ENTRY_BUDGET)
    body = original_modify(body, '  event("wrapper_arrival",{{"capsule",address(c)}});',
        '''  const bool charged = !fixture && budget.reserve();
  event("wrapper_arrival",{{"capsule",address(c)},{"charged",charged},{"entries_total",budget.used}});''')
    body = original_modify(body, "    check(!fixture && c == original && sequence >= 1",
                                 "    check(charged && c && c == original && sequence >= 1")
    # An ordinary warm failure can reach the cold and then the fixed-step braking fallback.
    body = original_modify(body, "entries <= (tick == 221 ? 1 : 2)",
                                 "entries <= (tick == 221 ? 1 : 3)")

    def inject_protocol(source, anchor, replacement):
        if anchor == "int main()\n":
            source = original_modify(source, '    std::fprintf(wire, "%s\\n", j.dump().c_str());\n    std::fflush(wire);',
                r'''    const auto bytes = j.dump() + "\n";
    if (j.contains("protocol"))
      stage::event("response_wire",{{"wire",bytes}});
    else
      stage::event("protocol_error",{{"wire",bytes}});
    if (std::fwrite(bytes.data(),1,bytes.size(),wire) != bytes.size() || std::fflush(wire) != 0)
      _exit(111);''')
            source = original_modify(source, "      if (j == last_request) {\n        reply(last_response);\n        continue;\n      }",
                                     '      if (j == last_request) throw std::invalid_argument("duplicate stage request");')
            source = original_modify(source, '  Json last_request, last_response;', '  Json last_request;')
            source = original_modify(source, '      last_response = out;\n', '')
            replacement += '  if (std::getenv("OTTER_ENTRY_SELFTEST")) return stage::check_entry_budget();\n'
            # The prior builder's replacement ends in the signature. Put the test inside main.
            replacement = replacement.replace("int main()\n  if", "int main()\n{\n  if")
            source = original_modify(source, "int main()\n{\n", anchor)
        return original_modify(source, anchor, replacement)

    with patch.multiple(N, CPP=body + ENTRY_SELFTEST, modify_once=inject_protocol):
        elf, _, record = P.build(data.cmake, data.libs, scratch, report, data.old_build)
    sdk = python.parents[1] / "lib/python3.11/site-packages/isaacsim/extscache"
    api, = sdk.glob("omni.physics.tensors-*/omni/physics/tensors/impl/api.py")
    record["isaac_wrench_sources"][str(api.resolve(strict=True))] = sha(api)
    commands = read(report / "argv.json")
    commands = [[str(arg).replace(str(scratch) + "/", "$SCRATCH/") for arg in argv] for argv in commands]
    interpreters = {str(path): dict(resolved=str(path.resolve(strict=True)), sha256=sha(path))
                    for path in (Path("/usr/bin/python3"), python)}
    eq(record["elf_sha256"], ELF_SHA, "byte-identical 0013 diagnostic ELF")
    eq(elf.read_bytes(), (CONTROL_ROOT.parent / "build/diagnostic.elf").read_bytes(), "0013 ELF bytes")
    old_record = read(CONTROL_ROOT.parent / "build/live-binding.json")["record"]
    eq({k: v for k, v in record.items() if k != "runner_sha256"},
       {k: v for k, v in old_record.items() if k != "runner_sha256"}, "0013 executable dependencies")
    binding = dict(record=record, compile_argv=commands, interpreters=interpreters, isaac_cli=O.CLI,
                   candidate=BASE, candidate_tree=C.git(data.repo, "rev-parse", "HEAD^{tree}").decode().strip(),
                   registration_sha256=REG_SHA, direct_inputs=data.reg["inputs"], fixture_sources=FROZEN,
                   historical_sha256=HISTORY_SHA, seals_0005=data.seals,
                   outputs_0006_sha256=sha(P.SIX / "outputs.json"),
                   asset_manifest_sha256=sha(O.ASSET_MANIFEST), kit_initial_config=data.kit, physics_source=SOURCE,
                   historical_control=control_identity(data.control),
                   control_index_sha256=LEGACY_INDEX_SHA, historical_registration_sha256=LEGACY_REG_SHA,
                   historical_runner_sha256=LEGACY_RUNNER_SHA, fixed_fixture_manifest_sha256=FIXTURE_MANIFEST_SHA,
                   native_registration_sha256=data.native_registration_sha256,
                   native_file_sha256=data.native_operations, runtime_assets=data.assets,
                   launch_id=B_ID, wall_seconds=900, arm_wall_seconds=540,
                   per_arm={ARMS[1]: B_LIMITS}, real_entries_per_arm=REAL_CAP,
                   library_search_environment={name: N.ENV.get(name) for name in ("PATH", "LANG")})
    token = digest(O.canonical(binding))
    P.durable(report / "diagnostic.elf", elf.read_bytes())
    O.checked_hash(report / "diagnostic.elf", record["elf_sha256"])
    save(report / "live-binding.json", dict(**binding, token=f"0014-build-sha256:{token}"))
    save(report / "asset-receipt.json", data.asset_receipt)
    return elf, token, record


def authority(reg, repo, out, contract):
    """Require the worker charge, immutable review and exact frozen candidate."""
    eq([Path(os.environ["RL_STAGE"]), contract, repo, out, Path.cwd()],
       [STAGE, STAGE / "registration.json", CAMP / "candidate", STAGE / "output", out], "T3 paths")
    eq([os.environ["RL_MAX_EPISODES"], os.environ["RL_MAX_UPDATES"]], ["1", "0"], "T3 budget")
    owner_path = ROOT / "ownership/rl.json"
    owner = read(owner_path)
    eq([owner["authority"], owner["goal"], owner["simulationAuthorized"]],
       ["t3-research.service", GOAL, True], "owner authorization")
    admission, started, charge = (STAGE / "admission.json", STAGE / "started.json",
                                  CAMP / "ledger" / f"{KEY}.json")
    reviewed, start, debit = map(read, (admission, started, charge))
    eq([reviewed["admit"], reviewed["trainingGatePassed"]], [True, False], "independent admission")
    attempt = start["attempt"]
    need(type(attempt) is int and 1 <= attempt <= 3 and type(start["pid"]) is int and start["pid"] > 1,
         "T3 started receipt")
    eq(SCRIPT, STAGE / f"attempt-{attempt}/run.py", "T3 frozen runner")
    need(not (STAGE / "execution.json").exists(), "prior T3 execution")
    bundle_path, patch_path = (SCRIPT.with_name(name) for name in ("bundle.json", "change.patch"))
    bundle = read(bundle_path)
    eq([bundle[k] for k in ("ok", "dir", "script", "patch", "changed", "candidateCommit", "assetManifest")],
       [True, str(SCRIPT.parent), sha(SCRIPT), digest(b""), [], BASE, O.ASSET_MANIFEST_SHA], "T3 frozen bundle")
    O.checked_hash(patch_path, bundle["patch"])
    eq(C.git(repo, "rev-parse", "HEAD", "HEAD^{tree}").decode().splitlines(), [BASE, bundle["tree"]],
       "T3 candidate")
    unit = f"t3-rl-research-{STAGE.name}-{attempt}.service"
    tree = [row for row in C.git(repo, "ls-tree", bundle["tree"]).decode().splitlines()
            if row.split("\t", 1)[1] != "docs"]
    identity = digest(json.dumps(["simulation", bundle["script"], tree, reg["inputs"], 1, 0],
                                 sort_keys=True).encode())
    for field, expected in dict(stage=STAGE.name, unit=unit, attempt=attempt, kind="simulation",
                                episodesReserved=1, updatesReserved=0, launchIdentity=identity).items():
        eq(debit[field], expected, f"T3 debit/{field}")
    need(datetime.fromisoformat(reg["registeredAt"]) <= datetime.fromisoformat(debit["reserved"])
         <= datetime.fromisoformat(start["time"]), "T3 registration/debit/start")
    with (STAGE / "worker.lock").open("rb") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            pass
        else:
            raise ValueError("outer T3 worker lock is not held")
    protected = [STAGE, repo, owner_path, contract, SCRIPT, bundle_path, patch_path, admission, started,
                 charge, O.ASSET_MANIFEST, CONTROL_ROOT, CONTROL_SEAL, LEGACY_STAGE,
                 *map(Path, reg["inputs"])]
    isolation = O.sandbox_receipt(unit, SCRIPT, out, protected)
    F.validate_isolation(isolation, unit, out)
    tokens = {}
    for name in ("build", "fixture", "review"):
        matches = re.findall(rf"0014-{name}-sha256:([0-9a-f]{{64}})(?![0-9a-f])", reviewed["evidence"])
        eq(len(matches), 1, f"independent {name} binding")
        tokens[f"{name}_token"] = matches[0]
    return dict(debit=debit, isolation=isolation, bundle_sha256=sha(bundle_path),
                review_sha256=sha(admission), started=start, **tokens)


def check_kit_config(data, python, *, live):
    """Bind the writable Kit configuration to the archived initial preferences and assets."""
    path = O.isaac_install(python) / "kit/data/Kit/Isaac-Sim/5.1/user.config.json"
    if live:
        eq(read(STAGE / "kit-initial-config.json"), data.kit, "T3 initial Kit configuration")
        O.checked_hash(path, data.kit["sha256"])
        root = read(path)["persistent"]["isaac"]["asset_root"]
        eq([root["default"], root["cloud"]], [str(O.ASSET_ROOT)] * 2, "offline Kit asset root")
    else:
        config = read(path)
        actual = sha(path)
        if actual == data.kit["sourceSha256"]:
            config["persistent"]["isaac"]["asset_root"].update(cloud=str(O.ASSET_ROOT), default=str(O.ASSET_ROOT))
            actual = digest((json.dumps(config, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode())
        eq(actual, data.kit["sha256"], "reproducible offline Kit configuration")


def append(stream, record):
    C.write_bytes(stream, O.canonical(record) + b"\n")


def clock_limit(key, deadline):
    """Raise a structured refusal at the operation's monotonic cutoff."""
    if key in TERMINAL:
        P.before(deadline)


class LiveCallbacks(S.WitnessCallbacks):
    """Use the inherited scheduler hooks and record the actual child ACK stream."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.offer_index = 0
        self.session_id = read(self.path / "launch.json")["channel_session"]
        self.ack_bytes = self.stack.enter_context((self.path / "ack-wire.bin").open("xb"))
        self.ack_channel = self.stack.enter_context((self.path / "channel-receipts.jsonl").open("xb"))

    def emit(self, kind, tick, science, hidden=None, *, wire=None):
        """Persist one offer and attest the byte obtained from the actual socket."""
        key = (tick, kind)
        if key == (221, "pre_reserve"):
            save(self.path / "request-clock.json", dict(start_ns=self.final_deadline - NS,
                                                        deadline_ns=self.final_deadline))
        event = dict(tick=tick, kind=kind, science=science)
        if hidden is not None:
            event["hidden"] = hidden
        if wire is not None:
            event["wire"] = wire
        encoded = O.canonical(event) + b"\n"
        C.write_bytes(self.logs["events.jsonl"], encoded)
        self.offer_index += 1
        wait = C.time_left(self.deadline)
        if key in TERMINAL:
            # The parent may still give a durable refusal after expiration. Only a Y can release an effect.
            wait = min(wait, max(0., (self.final_deadline - time.monotonic_ns()) / NS) + 1.)
        self.channel.settimeout(wait)
        self.channel.sendall(b"E")
        raw = self.channel.recv(1)
        received = time.monotonic_ns()
        need(raw in (b"Y", b"N"), "missing or invalid parent ACK byte")
        C.write_bytes(self.ack_bytes, raw)
        byte = raw.decode("ascii")
        bound = O.agreed_receipt(key, event)
        append(self.logs["ack-seen.jsonl"], dict(byte=byte, **bound))
        clock = self.path / "request-clock.json"
        append(self.ack_channel, dict(
            arm=self.path.name, session=self.session_id, index=self.offer_index, byte=byte,
            offer=dict(path="events.jsonl", line=self.offer_index, sha256=digest(encoded)),
            request_clock_sha256=sha(clock) if (key in TERMINAL or tick >= 222) and clock.is_file() else None,
            received_ns=received))
        if raw == b"N":
            raise C.BoundaryStop
        clock_limit(key, self.final_deadline)

    def run(self, session, prior, bounds):
        """Use the original adapter with the request cutoff enforced at its actual poll."""
        adapter = self.production.adapter
        select_impl = adapter.selectors
        callback = self

        class DeadlineSelector(select_impl.DefaultSelector):
            def select(self, timeout=None):
                """Limit the actual pipe wait to the remainder of the admitted second."""
                if callback.plant.tick != 221:
                    return super().select(timeout)
                deadline = callback.final_deadline
                P.before(deadline)
                ready = super().select(min(timeout, max(0., (deadline - time.monotonic_ns()) / NS)))
                P.before(deadline)
                return ready

        with patch.object(adapter, "selectors", SimpleNamespace(DefaultSelector=DeadlineSelector,
                                                               EVENT_READ=select_impl.EVENT_READ)):
            return super().run(session, prior, bounds)

    def boundary(self, packet, schedule):
        """Preserve the running Python/Kit mappings while the reset witness is live."""
        if self.plant.tick == 0 and not self.fixture_capture:
            P.durable(self.path / "worker-maps.txt", Path("/proc/self/maps").read_bytes())
        return super().boundary(packet, schedule)

    def advance_command(self, command):
        """Witness the actual SDK tensor call inside the original articulation writer."""
        if self.plant.tick != 221:
            return super().advance_command(command)
        view = self.plant.env.robot.root_physx_view
        cls = type(view)
        original = cls.apply_forces_and_torques_at_position
        frozen_files = read(self.path / "launch.json")["isaac_wrench_sources"]
        module = str(Path(original.__code__.co_filename).resolve(strict=True))
        O.checked_hash(module, frozen_files[module])

        P.before(self.final_deadline)
        from torch import Tensor
        env = self.plant.env
        begin = S.sdk_clock(env)
        mass = view.get_masses()
        need(isinstance(mass, Tensor), "221 SDK mass tensor")
        save(self.path / "sdk-model-221.json", dict(
            source=SOURCE, clock=begin, clock_end=S.sdk_clock(env), view=id(view),
            dtype=str(mass.dtype), shape=list(mass.shape), masses=mass.tolist(), env_mass=float(env.mass)))
        P.before(self.final_deadline)

        def sdk_apply(receiver, force_data, torque_data, position_data, indices, is_global):
            need(receiver is view and not (self.path / "sdk-native-call.json").exists(),
                 "SDK view identity or repeated tensor call")
            permit_path = self.path / "sdk-permit.json"
            permit = read(permit_path)["wrench"]
            payload = dict(force=force_data.tolist(), torque=torque_data.tolist(),
                           dtype=str(force_data.dtype), body_ids=list(self.plant.env.body_ids),
                           is_global=is_global)
            shape = [list(force_data.shape), list(torque_data.shape)]
            eq(shape, [[P.BODY_COUNT, 3]] * 2, "SDK actual tensor shape")
            eq([payload["dtype"], str(torque_data.dtype), str(indices.dtype)],
               ["torch.float32", "torch.float32", "torch.int64"], "SDK actual tensor dtype")
            eq([position_data, indices.tolist()], [None, [0]], "SDK actual frame origin and actor")
            eq(payload, permit, "SDK actual tensor arguments")
            before = time.monotonic_ns()
            save(self.path / "sdk-native-call.json", dict(
                schema=1, entered_ns=before, wrench=payload, position=None, indices=indices.tolist(),
                shape=shape, indices_dtype=str(indices.dtype), view=id(receiver), permit_sha256=sha(permit_path),
                module=module, module_sha256=frozen_files[module]))
            P.before(self.final_deadline)
            returned = original(receiver, force_data, torque_data, position_data, indices, is_global)
            after = time.monotonic_ns()
            eq(returned, True, "SDK tensor wrench return")
            save(self.path / "sdk-native-return.json", dict(
                returned=returned, monotonic_ns=after, call_sha256=sha(self.path / "sdk-native-call.json")))
            return returned

        with patch.object(cls, "apply_forces_and_torques_at_position", sdk_apply):
            return super().advance_command(command)


def verify_native_sdk(path, witness, *, received_ns):
    """Join actual SDK tensor arguments and return with the surrounding writer."""
    call = read(path / "sdk-native-call.json")
    returned = read(path / "sdk-native-return.json")
    allow = path / "sdk-permit.json"
    writer = read(path / "sdk-write-return.json")
    eq((call["view"], call["wrench"], call["position"], call["indices"], call["permit_sha256"]),
       (witness["identity"]["body_view"], read(allow)["wrench"], None, [0], sha(allow)),
       "221 PhysX SDK arguments")
    eq([call["schema"], call["shape"], call["wrench"]["dtype"], call["indices_dtype"]],
       [1, [[P.BODY_COUNT, 3]] * 2, "torch.float32", "torch.int64"], "221 PhysX SDK tensor metadata")
    eq(call["module_sha256"], read(path / "launch.json")["isaac_wrench_sources"][call["module"]],
       "221 PhysX SDK method identity")
    eq([returned["returned"], returned["call_sha256"], writer["returned"], writer["wrench"]],
       [True, sha(path / "sdk-native-call.json"), True, call["wrench"]], "221 PhysX SDK return")
    edge = [call["entered_ns"], returned["monotonic_ns"], writer["monotonic_ns"]]
    edge.insert(0, received_ns)
    for i, value in enumerate(edge):
        D.require_ns(f"221/native_sdk/timestamp/{i}", value)
    if edge != sorted(edge):
        raise D.EvidenceIssue("221/native_sdk/timing", sorted(edge), edge, timing_edge=True)
    return dict(call=call, returned=returned, writer=writer)


def physical_flags(record, profile, cfg):
    """Recompute contact and support eligibility from measured force and endpoint geometry."""
    force = record["deck_force_n"]
    contact = force > cfg["contact_force_n"]
    ground = record["ground_force_n"] > cfg["contact_force_n"]
    e, velocity = record["proxy_error_deck_m"], record["proxy_velocity_deck_mps"]
    footprint = [err + target for err, target in zip(e[:2], profile["target_offset_deck_m"][:2], strict=True)]
    inside = all(abs(coord) < width / 2 - cfg["edge_margin_m"]
                 for coord, width in zip(footprint, profile["deck_size_m"], strict=True))
    penetration = max(0., -e[2])
    hard = contact and (force > cfg["hard_force_n"] or force * .01 > cfg["hard_impulse_ns"]
                        or abs(velocity[2]) > cfg["hard_normal_speed_mps"]
                        or penetration > cfg["fatal_penetration_m"])
    fatal = (ground or hard or (not inside and e[2] < 0)
             or not cfg["min_crash_height_m"] <= record["robot_z_m"] <= cfg["max_flight_height_m"]
             or math.hypot(*record["robot_xy_from_origin_m"]) > cfg["max_xy_distance_m"])
    _, qx, qy, _ = record["post_body"]["q"]
    safe = (contact and not ground and inside and not hard
            and math.hypot(*e[:2]) < cfg["success_radius_m"]
            and abs(velocity[2]) < cfg["safe_normal_speed_mps"]
            and math.hypot(*velocity[:2]) < cfg["safe_tangent_speed_mps"]
            and record["body_angular_speed_radps"] < cfg["safe_angular_speed_rps"]
            and record["body_deck_angle_rad"] < math.radians(cfg["safe_body_deck_angle_deg"])
            and 1 - 2 * (qx*qx + qy*qy) > cfg["safe_world_up"]
            and penetration <= cfg["success_penetration_m"])
    return dict(contact=contact, ground_contact=ground, footprint_inside=inside, safe=safe, fatal=fatal)


def next_capture(previous, current, cfg):
    """Recompute estimate-side ownership across the admitted flying interval."""
    old, new = (event["hidden"]["supervisor"] for event in (previous, current))
    estimate = current["hidden"]["arrived_estimate"]
    need(old["state"][0] < 2 and not old["aborted"][0], "221 selection had no flying authority")
    eq((old["support_required"], new["support_required"]), (cfg["support_s"],) * 2, "222 support threshold")
    valid = estimate["valid"][0] and (estimate["load_valid"] is None or estimate["load_valid"][0])
    contact = valid and estimate["qualified_support"] is not None and estimate["qualified_support"][0]
    invalid = 0. if valid else old["invalid_s"][0] + .01
    loss = old["loss_s"][0] + .01 if old["support_seen"][0] and valid and not contact else 0.
    lost = old["support_seen"][0] and loss >= .06 - 1e-9
    recoveries = old["recoveries"][0] + int(lost)
    aborted = invalid >= .12 - 1e-9 or recoveries > 3
    support = old["support_s"][0] + .01 if contact else 0.
    owned = contact and support >= cfg["support_s"] - 1e-9 and not aborted
    eq([new["invalid_s"], new["support_s"], new["recoveries"], new["aborted"], new["state"]],
       [[invalid], [support], [recoveries], [aborted], [2 if owned else int(contact)]],
       "222 recomputed estimate-side authority")
    return owned


def evaluator_edge(previous, current, profile, cfg):
    """Recompute the truth-side evaluator and next-interval capture at tick 222."""
    old = previous["hidden"]["evaluator"]
    new = current["hidden"]["evaluator"]
    record = current["science"]["packet"]["record"]
    supervisor = current["hidden"]["supervisor"]
    expected = [cfg[k] for k in ("support_s", "unload_s", "retention_s")]
    eq([old["durations"], new["durations"]], [expected, expected], "222 evaluator durations unchanged")
    flags = physical_flags(record, profile, cfg)
    eq({k: record[k] for k in flags}, flags, "222 independent contact and support")
    support_min, unload_min, retention_min = new["durations"]
    eq(retention_min, 1.0, "222 independent retention threshold")
    eq([old["last_sample"], new["last_sample"], new["latest"]], [[221], [222], 222],
       "222 truth evaluator sample")
    if record["safe"]:
        eq([record["contact"], record["ground_contact"], record["footprint_inside"]],
           [True, False, True], "222 safe support must be physical deck contact")
    elapsed, support, unloading, retained = (old[k][0] for k in ("elapsed_s", "support_s", "unload_s", "retention_s"))
    phase, failure_code = old["state"][0], old["failure_code"][0]
    confirmed, success, failure = (old[k][0] for k in ("support_confirmed", "success", "failure"))
    samples = old["samples"][0]
    dt = 0.01
    if not (success or failure):
        elapsed += dt
        samples += 1
        if phase == 0:
            support = support + dt if record["safe"] else 0.
            confirmed = support >= support_min - 1e-9
        applied, scale = record["applied_terminal"], record["applied_scale"]
        if record["fatal"]:
            failure_code = 1
        elif applied and not confirmed:
            failure_code = 2
        elif (phase == 1 or applied) and not record["contact"]:
            failure_code = 3
        elif phase == 2 and (not record["safe"] or scale > 1e-7):
            failure_code = 4
        failure = failure_code != 0
        if not failure:
            if applied and (phase == 1 or (phase == 0 and confirmed)):
                phase = 1
                unloading += dt
                if unloading >= unload_min - 1e-9 and scale <= 1e-7:
                    phase = 2
            elif phase == 2:
                retained += dt
                success = retained >= retention_min - 1e-9
    for key, expected in dict(elapsed_s=elapsed, support_s=support, unload_s=unloading,
                              retention_s=retained, state=phase, failure_code=failure_code,
                              support_confirmed=confirmed, success=success, failure=failure, samples=samples).items():
        eq(new[key], [expected], f"222 independent evaluator/{key}")
    state = supervisor["state"][0]
    eq([record["supervisor_state"], record["supervisor_aborted"], record["control_abort"],
        record["capture_owned_next"], record["evaluator_success"], record["evaluator_failure"]],
       [state, supervisor["aborted"][0], supervisor["aborted"][0],
        next_capture(previous, current, cfg), success, failure], "222 supervisor and truth flags")
    return dict(required_retention_s=retention_min, retention_s=retained, support_s=support,
                support_confirmed=confirmed, contact=record["contact"], safe=record["safe"],
                ground_contact=record["ground_contact"], deck_force_n=record["deck_force_n"],
                ground_force_n=record["ground_force_n"],
                collision_manifold=current["science"]["packet"]["collision_manifold"],
                qualified_first_contact=record["qualified_first_contact"],
                first_foot_identity=record["first_foot_identity"],
                failure_code=failure_code, capture_owned_next=record["capture_owned_next"],
                natural_stop=P.stop_222(record))


def backend_record(rows, offer, index, raw_request, raw_response, capsule, pid, arm):
    """Prove the stdout bytes with the call group emitted by the matched ELF."""
    tick = offer["tick"]
    forwards = [row for row in rows if row["event"] == "wrapper_arrival"]
    eq([(row["charged"], row["entries_total"]) for row in forwards],
       [(True, index)], f"{tick}/registered ordinary or diagnostic entry")
    # The original numerical runner names its arms differently from the live protocol.
    with patch.object(N, "ARMS", ARMS):
        result = N.receipts(rows[:-1], capsule, raw_request, arm, pid, tick, index)
    given = rows[-1]
    eq([given[k] for k in ("event", "arm", "pid", "tick", "sequence", "attempt")],
       ["response_wire", arm, pid, tick, index, len(result["attempts"])], f"{tick}/backend wire identity")
    eq(result["response"], N.parse(raw_response), f"{tick}/real return response")
    eq(given["wire"].encode(), raw_response, f"{tick}/backend emitted bytes")
    eq(offer["science"]["response"], result["response"], f"{tick}/scheduler response")
    eq(offer["wire"].encode(), raw_response, f"{tick}/scheduler raw response")
    eq(given["monotonic_ns"] >= rows[-2]["monotonic_ns"], True, f"{tick}/wire after result")
    return result


def check_216(result, group, reference):
    """Verify the retained candidate and its two validations against the sealed comparison."""
    known = N.inspect_216(result, group, reference)
    for side in ("0006-A-cold", "0006-B-shift"):
        frozen = read(P.SIX / "output" / side / "216-validated.json")
        eq(known, {k: frozen[k] for k in known}, "216 comparison with archived validation")
    return known


def check_primal(path, response, result, group, raw_request, retained, control):
    """Join the actual reset readbacks, shift source and validated result to this request."""
    before = N.one(group, "221_before")["actual"]
    submitted = N.one(group, "221_submitted")["actual"]
    plan = N.one(group, "221_plan")
    initial = plan["request"]["x0_augmented"]
    request = N.parse(raw_request)
    eq([len(initial), initial[-4:], before["x"][0], submitted["x"][0]],
       [17, request["previous_control"], initial, initial], "221 initial equality and applied prior")
    if path.name == ARMS[1]:
        permit = read(path / "permit.json")
        eq(permit["historical_control"], control_identity(control), "221 paired control identity")
        eq(permit["A_before"], read(control.root / "221-before.json"), "221 paired permit cold configuration")
        eq(before, permit["A_before"], "221 paired cold configuration")
        last = retained["candidate"]["u"]
        eq(submitted["u"], [last[min(i + 1, 19)] for i in range(20)], "221 shift from this arm's u216")
        initial_check = N.one(group, "221_offline")["initial"]["nodes"]
        eq(len(initial_check), 21, "221 independent RK4 node count")
        for i, node in enumerate(initial_check[:-1]):
            eq([node["control_memory_defect"], node["rk4_defect"]], [[0.] * 4, [0.] * 13],
               f"221 shift RK4 readback/{i}")
    else:
        eq(submitted, before, "221 constant cold initialization")
    candidate = result["candidate"]
    if candidate is not None:
        eq(candidate["u"][0], response["control"], "221 local validated u0")
    return before, N.describe_221(response, result, group)


class Gate(S.EndpointGate):
    """Release at most one durable verdict for each actual scheduler offer."""

    witness_source = SOURCE
    natural_prefix = None

    def __init__(self, *args, control, **kwargs):
        super().__init__(*args, **kwargs)
        self.control = control
        eq(self.prior_arm, control.root, "online sealed control root")
        self.control_prefix = control_events(control)
        self.session_id = read(self.path / "launch.json")["channel_session"]
        self.verdicts = {}
        self.last_sent = None

    def check_previous_receipt(self):
        """Check the child's preceding raw byte and event binding before the next decision."""
        if self.last_sent is None:
            return
        ref, bound, byte, issued = self.last_sent
        _, ack, _ = self.audit.line("ack-seen.jsonl")
        _, got, _ = self.audit.line("channel-receipts.jsonl")
        raw_ack = self.audit.stream("ack-wire.bin").read(1)
        eq(raw_ack, byte, "previous received ACK wire")
        eq(ack, dict(byte=byte.decode(), **bound), "previous child ACK binding")
        expected = dict(arm=self.path.name, session=self.session_id, index=ref["line"],
                        byte=byte.decode(), offer=ref,
                        request_clock_sha256=sha(self.path / "request-clock.json")
                        if (bound["tick"], bound["event"]) in TERMINAL or bound["tick"] >= 222 else None)
        eq({k: got[k] for k in expected}, expected, "previous channel receipt")
        self.previous_received_ns = D.require_ns("child_received_ns", got.get("received_ns"))
        need(self.previous_received_ns >= issued,
             "previous child ACK predates parent decision")

    def prefix(self, cursor, event, key):
        tick, kind = key
        if kind == "request":
            # The current cursor is still before any reservation or adapter send.
            index = (tick - 1) // 5
            packet = self.audit.boundary_event["science"]["packet"]
            live = event["science"]
            eq(live["message"]["observation"], packet["arrived"], f"{tick}/live arrived observation")
            eq(live["message"]["previous_control"], packet["record"]["applied_control"], f"{tick}/live prior")
            eq(live["wire"].encode(), self.archive[0][index], f"{tick}/ordinary request bytes")
        stop = O.diagnostic_stop(event) if kind == "boundary" else None
        if stop and stop != "EARLY_CAPTURE_AUTHORITY":
            local = self.audit.inspect(key, event)
            eq(local["valid"], True, f"{key}/early causal audit")
            self.natural_prefix = stop
            eq(local["diagnostic_stop"], self.natural_prefix, f"{key}/natural stop")
            old_sha = self.source["files"][self.source["executable"]]
            try:
                for side, references in self.reference_events.items():
                    eq(P.binary_projection(event, self.build_record["elf_sha256"]),
                       P.binary_projection(references[cursor], old_sha), f"{key}/{side}/natural first difference")
            except N.BoundaryError as exc:
                save(self.path / "natural-stop-difference.json", D.issue_detail(exc))
            F.sync_boundary(self.path, event)
            self.audit.approve(key, event)
            return
        eq(P.binary_projection(event, self.build_record["elf_sha256"]),
           P.binary_projection(self.control_prefix[cursor], ELF_SHA), f"{key}/0013 A scientific fields")

        def bind_permit(path, record):
            if path == self.path / "permit.json":
                record = dict(record, historical_control=control_identity(self.control))
            save(path, record)

        with patch.object(P, "save", bind_permit):
            super().prefix(cursor, event, key)
        if key == (0, "boundary") and self.witness_source == SOURCE:
            row = S.chain_rows(self.path / "replay/prefix.jsonl", self.build_record["elf_sha256"])[0]
            witness = S.validate_witness(self.path, row, SOURCE)
            tensor = witness["tensors"]
            eq(tensor["body_com"]["value"][0][0][:3], self.profile["root_link_to_com_m"], "reset SDK body COM")
            inertia = tensor["body_inertia"]["value"][0][0]
            expected = [self.profile["inertia_kg_m2"][i][j] for j in range(3) for i in range(3)]
            need(all(math.isclose(a, b, rel_tol=1e-7, abs_tol=1e-10)
                     for a, b in zip(inertia, expected, strict=True)), "reset SDK body inertia")
        if key == (221, "pre_reserve"):
            permit_file = self.path / "permit.json"
            eq((read(permit_file)["start_ns"], read(permit_file)["deadline_ns"]),
               (self.final_deadline - NS, self.final_deadline), "221 pre-reserve clock")

    def backend_response(self, index, tick, raw, response):
        group = []
        for _ in range(32):
            item = C.read_line(self.backend_rows)[1]
            group.append(item)
            if item["event"] == "response_wire":
                break
        eq(group[-1]["event"], "response_wire", f"{tick}/backend frame evidence")
        event = self.offered
        received = event["wire"].encode()
        result = backend_record(group, event, index + 1, raw, received,
                                self.ready["capsule"], self.pid, self.path.name)
        eq(response, result["response"], f"{tick}/native response identity")
        if tick < 221:
            self.hist[response["raw_status"]] += 1
        if tick == 216:
            known = check_216(result, group, self.refs[index])
            save(self.path / "216-validated.json", known)
        if tick == 221:
            pre, self.detail = check_primal(self.path, response, result, group, raw,
                                           read(self.path / "216-validated.json"), self.control)
            entered = read(self.path / "request-clock.json")["start_ns"]
            clock = [entered, group[0]["monotonic_ns"], group[-1]["monotonic_ns"]]
            if clock != sorted(clock) or clock[-1] >= self.final_deadline:
                raise D.EvidenceIssue("221/backend/causal_window", [entered, self.final_deadline], clock,
                                      timing_edge=True)
            save(self.path / "221-before.json", pre)
            save(self.path / "221-summary.json", self.detail)
            # A different legitimate result still belongs to this arm. Never grant its command.
            if self.path.name == ARMS[0]:
                eq(response, self.refs[index]["response"], "A original failure fields")
        return result

    def tail(self, event):
        key = (event["tick"], event["kind"])
        if key == (221, "selection"):
            need(self.path.name == ARMS[1], "control arm cannot own a new command")
        if key == D.NEXT:
            eq(event["science"], {}, "222 next command proposal envelope")
        if key == D.BOUNDARY:
            if self.witness_source == SOURCE:
                current = read(S.witness_path(self.path, 222))
                if current.get("source") != SOURCE:
                    raise S.Difference("witness/222/source", SOURCE, current.get("source"))
                verify_native_sdk(self.path, current, received_ns=self.previous_received_ns)
            cfg = evaluator_config(Path(read(self.path / "launch.json")["repo"]))
            independent = evaluator_edge(self.audit.boundary_event, event, self.profile, cfg)
        super().tail(event)
        if key == D.BOUNDARY:
            save(self.path / "222-truth-evaluator.json", independent)

    def handle_offer(self, decisions):
        """Persist the effective verdict before send and forbid a late positive release."""
        decision = dict(event=None, last_parent_positive=self.last_positive)
        byte = b"N"
        tentative = None
        try:
            self.check_previous_receipt()
            event = self.offered = self.audit.offer()
            self.current = (event["tick"], event["kind"])
            bound = decision["event"] = O.agreed_receipt(self.current, event)
            need(self.natural_prefix is None, "operation after natural independent stop")
            eq(self.current, GRID[self.cursor], "actual event order")
            if self.cursor < len(F.KEYS):
                self.prefix(self.cursor, event, self.current)
            else:
                self.tail(event)
            byte = b"N" if self.next_held else b"Y"
            clock_limit(self.current, self.final_deadline)
            stamp = time.monotonic_ns()
            if byte == b"Y" and self.current in TERMINAL:
                eq(stamp < self.final_deadline, True, "221 decision at expired deadline")
            record = dict(**decision, byte=byte.decode(), monotonic_ns=stamp)
            append(decisions, record)
            tentative = record
            clock_limit(self.current, self.final_deadline)
        except EVIDENCE_ERRORS as exc:
            self.first_failure = exc
            byte = b"N"
            stamp = time.monotonic_ns()
            rejection = dict(**decision, byte="N", monotonic_ns=stamp, detail=D.issue_detail(exc),
                             outcome=disposition(self.path, exc),
                             error_type=type(exc).__name__, supersedes_y=tentative is not None)
            save(self.path / "first-rejection.json", rejection)
            if tentative is None:
                append(decisions, rejection)
            # A failure to write the negative verdict also closes the channel in the launcher.
        self.channel.sendall(byte)
        if decision["event"] is not None:
            self.last_sent = (self.audit.offer_ref, decision["event"], byte, stamp)
        if byte == b"Y":
            self.last_positive = bound
            self.verdicts[self.current] = stamp
            self.cursor += 1
        return byte

    def run(self, decisions):
        """Read the live channel until the arm deadline, EOF, or a durable refusal."""
        while True:
            self.channel.settimeout(F.arm_time_left(self.deadline))
            offer = self.channel.recv(1)
            if not offer:
                return
            eq(offer, b"E", "worker event offer")
            if self.handle_offer(decisions) == b"N":
                return


def check_ack_tape(path, report, verified_events):
    """Join actual ACKs and retain each verified event even if a later receipt fails."""
    names = ("events.jsonl", "parent-decisions.jsonl", "ack-seen.jsonl", "channel-receipts.jsonl")
    tapes = []
    for name in names:
        tape, summary = D.scan_rows(path, name)
        tapes.append(tape)
        report["receipt_line_counts"][name] = summary
    events, parents, children, received = tapes
    wire_path = path / "ack-wire.bin"
    wire = wire_path.read_bytes() if wire_path.is_file() else b""
    tail = wire[len(F.KEYS) - 1:]
    report.update(raw_ack_bytes=tail.decode("ascii", "backslashreplace"), raw_ack_bytes_hex=tail.hex(),
                  raw_ack_length=len(tail), all_ack_sha256=digest(wire), all_ack_length=len(wire))
    report["last_received"] = (dict(byte=wire[-1:].decode("ascii", "backslashreplace"),
                                    source=dict(path="ack-wire.bin", byte_index=len(wire))) if wire else None)
    if report["receipt_line_counts"][names[0]]["rows"] is not None:
        report["next_reservation_offers"] = sum(D.event_key(e.record) == D.NEXT for e in events)
    for i, row in enumerate(events):
        field = {D.BOUNDARY: "boundary", D.NEXT: "next_reservation"}.get(D.event_key(row.record))
        if field and i < len(wire):
            report[f"raw_{field}_ack"] = wire[i:i + 1].decode("ascii", "backslashreplace")
            report[f"raw_{field}_ack_source"] = dict(event=row.location, wire_byte_index=i + 1)
    session = document(path, "channel-session.json").record
    eq((session["arm"], session["transport"], uuid.UUID(hex=session["session"]).hex),
       (path.name, "AF_UNIX/SOCK_STREAM", session["session"]), "ACK session identity")
    report["channel_session"] = session
    solver = path / "parent-solver-process.json"
    if solver.is_file():
        session["worker"] = read(solver)
    rejection = path / "first-rejection.json"
    if rejection.is_file():
        row = document(path, rejection.name)
        report["parent_rejection"] = row.record
        if row.record["supersedes_y"]:
            if not parents:
                raise D.EvidenceIssue("ack/superseded_parent", "positive decision", None, unavailable=True)
            eq(parents[-1].record["event"], row.record["event"], "ACK superseded offer")
            eq(parents[-1].record["byte"], "Y", "ACK superseded Y")
            parents[-1] = row
        elif parents and parents[-1].record != row.record:
            raise D.EvidenceIssue("ack/rejection_row", row.record, parents[-1].record, unavailable=True)
    last = None
    last_ns = -1
    length = len(events)
    for i, offered in enumerate(events):
        key = D.event_key(offered.record)
        report["checked_ack_event"] = offered.location
        bound = D.event_receipt(offered, key)
        if i >= min(len(parents), len(children), len(received)):
            raise D.EvidenceIssue("ack/count", [length] * 3,
                                  [len(parents), len(children), len(received)], unavailable=True,
                                  event=offered.location)
        if i >= len(wire):
            raise D.EvidenceIssue("ack/raw_bytes", length, len(wire), unavailable=True, event=offered.location,
                                  source=dict(path="ack-wire.bin", byte_index=i + 1))
        parent, child, actual = parents[i], children[i], received[i]
        byte = parent.record["byte"]
        if byte == "Y" and i < len(GRID):
            eq(key, GRID[i], "ACK positive event grid")
        else:
            eq((byte, i + 1), ("N", length), "ACK negative is final")
        eq(parent.record["event"], bound, "ACK parent event")
        eq(parent.record["last_parent_positive"], last, "ACK parent chain")
        eq(child.record, dict(**bound, byte=byte), "ACK seen in child")
        eq(wire[i:i + 1], byte.encode("ascii"), "ACK wire byte")
        stamp = D.require_ns("parent decision", parent.record.get("monotonic_ns"))
        arrival = D.require_ns("child receipt", actual.record.get("received_ns"))
        if byte == "Y" and key in TERMINAL:
            clock = read(path / "request-clock.json")
            if not clock["start_ns"] <= stamp < clock["deadline_ns"]:
                raise D.EvidenceIssue(f"221/{key[1]}/parent_decision/deadline", clock, stamp,
                                      timing_edge=True, event=offered.location)
            if not stamp <= arrival < clock["deadline_ns"]:
                raise D.EvidenceIssue(f"221/{key[1]}/child_receipt/deadline", clock, arrival,
                                      timing_edge=True, event=offered.location)
        if not last_ns <= stamp <= arrival:
            raise D.EvidenceIssue("ack/order", dict(previous_receipt_ns=last_ns, parent_ns=stamp),
                                  arrival, timing_edge=True)
        last_ns = arrival
        clock = actual.record["request_clock_sha256"]
        expected_clock = sha(path / "request-clock.json") if key in TERMINAL or key[0] >= 222 else None
        eq(clock, expected_clock, "ACK request clock binding")
        expected = dict(arm=path.name, session=session["session"], index=i + 1, byte=byte,
                        offer=offered.location, request_clock_sha256=clock, received_ns=arrival)
        eq(actual.record, expected, "ACK channel event and session")
        sources = dict(event=offered.location, parent=parent.location, child=child.location,
                       channel=actual.location, wire=dict(path="ack-wire.bin", byte_index=i + 1))
        joined = dict(**bound, byte=byte, sources=sources, parent_monotonic_ns=stamp, child_received_ns=arrival)
        report["last_verified_receipt"] = joined
        verified_events.append(offered)
        if i >= len(F.KEYS) - 1:
            report["ack_ledger"].append(joined)
            report["session_request_clock_sha256"] = clock
        if key in (D.BOUNDARY, D.NEXT):
            field = "boundary" if key == D.BOUNDARY else "next_reservation"
            report[f"verified_{field}_ack"] = byte
        if byte == "Y":
            last = bound
            report["last_positive"] = dict(**bound, byte="Y")
            report["last_positive_sources"] = sources
    if any(row["error"] is not None for row in report["receipt_line_counts"].values()):
        raise D.EvidenceIssue("ack/incomplete_record", "complete tapes", report["receipt_line_counts"],
                              unavailable=True)
    eq([len(parents), len(children), len(received), len(wire)], [length] * 4, "ACK final tape lengths")
    report.pop("checked_ack_event", None)
    report["receipt_chain_complete"] = True
    report["next_reservation_offer_count_complete"] = True
    return events


def event_backend_proof(path, events, report, binary, data, *, abrupt=False):
    """Reconstruct solve groups after the process exits, using only separate raw tapes."""
    if report["backend_log"]["error"] is not None:
        raise D.EvidenceIssue("backend/raw_tape", "complete backend log", report["backend_log"], unavailable=True)
    records = list(S.rows(path / "backend.jsonl"))
    identity = read(path / "parent-solver-process.json")
    child = read(path / "solver-process.json")
    pid = identity["pid"]
    eq((pid, identity["start_ticks"], identity["executable"]),
       tuple(child["process"][k] for k in ("pid", "start_ticks", "executable")), "solver identity readback")
    session = report["channel_session"]
    eq(child["process"]["ppid"], session["isaac_worker"]["pid"], "solver child process binding")
    eq(child["process"]["argv"], [identity["executable"]], "solver actual argv")
    libs = data.libs
    eq(identity["ready"]["solve_symbol"], "terminal_landing_acados_solve", "true solve symbol")
    eq(Path(identity["ready"]["solve_image"]).resolve(), libs[0].resolve(), "true solve image")
    eq(identity["libraries"][identity["executable"]]["sha256"], binary, "solver ELF readback")
    eq({str(p): sha(p) for p in libs},
       {str(p): identity["libraries"][str(p)]["sha256"] for p in libs}, "mapped library readback")
    eq(child["sha256"], {p.name: sha(p) for p in libs}, "child loaded library readback")
    for maps in (identity["raw_maps"], child["raw_maps"]):
        for image in (identity["executable"], *map(str, libs)):
            need(image in N.mapped_paths(maps), f"solver map missing {image}")
    address = identity["ready"]["solve_address"]
    spans = [tuple(int(v, 16) for v in pair.split("-"))
             for pair in identity["libraries"][str(libs[0])]["executable_ranges"]]
    need(any(start <= address < stop for start, stop in spans), "solver symbol mapping range")
    capsule = identity["ready"]["capsule"]
    eq([row["event"] for row in records[:3]], ["capsule_create", "capsule_configured", "ready"], "backend reset identity")
    eq(records[2], identity["ready"], "backend ready identity")
    requests = (path / "requests-wire.jsonl").read_bytes().splitlines(keepends=True)
    replies = (path / "responses-wire.jsonl").read_bytes().splitlines(keepends=True)
    responses = [row.record for row in events if row.record["kind"] == "response"]
    eq([len(requests), len(replies)], [len(responses)] * 2, "backend pipe denominator")
    need(all(line.endswith(b"\n") for line in (*requests, *replies)), "backend pipe frame termination")
    expected_requests, expected_replies, _ = data.archives["left" if path.name == ARMS[0] else "right"]
    retained = None
    pos = 3
    for i, (offer, request, reply) in enumerate(zip(responses, requests, replies, strict=True), 1):
        end = pos
        while end < len(records) and records[end]["event"] != "response_wire":
            end += 1
        if end == len(records):
            raise D.EvidenceIssue("backend/wire_receipt", "one complete backend frame", None, unavailable=True)
        group = records[pos:end + 1]
        result = backend_record(group, offer, i, request, reply, capsule, pid, path.name)
        tick = offer["tick"]
        eq(request, expected_requests[i - 1], f"{tick}/ordinary or 221 request bytes")
        if i < 45:
            eq(reply, expected_replies[i - 1], f"{tick}/ordinary raw response bytes")
        if i == 44:
            retained = check_216(result, group, data.refs[i - 1])
            eq(read(path / "216-validated.json"), retained, "216 retained receipt readback")
        if i == 45:
            granted = {row["event"]: row for row in report["ack_ledger"] if row["byte"] == "Y" and row["tick"] == 221}
            if "response" in granted:
                stamps = [granted["pre_reserve"]["child_received_ns"], group[0]["monotonic_ns"],
                          group[-1]["monotonic_ns"], granted["response"]["parent_monotonic_ns"]]
                clock = read(path / "request-clock.json")
                if not clock["start_ns"] <= stamps[0] <= stamps[1] <= stamps[2] <= stamps[3] < clock["deadline_ns"]:
                    raise D.EvidenceIssue("221/backend/causal_window", sorted(stamps), stamps, timing_edge=True)
            pre, detail = check_primal(path, result["response"], result, group, request, retained, data.control)
            eq(read(path / "221-before.json"), pre, "221 before readback")
            if path.name == ARMS[0]:
                eq(result["response"], data.refs[i - 1]["response"], "A original failure fields")
            report["numerical_221"] = detail
            report["numerical_221"]["response_wire_sha256"] = digest(reply)
            report["numerical_221"]["backend_wire_line"] = end + 1
        pos = end + 1
    teardown = [row["event"] for row in records[pos:]]
    expected_teardown = ["capsule_free", "capsule_free_pointer"]
    if abrupt:
        expected_teardown = expected_teardown[:len(teardown)]
    if len(teardown) < len(expected_teardown) and teardown == expected_teardown[:len(teardown)]:
        raise D.EvidenceIssue("backend/natural_teardown", expected_teardown, teardown, unavailable=True)
    eq(teardown, expected_teardown, "backend natural teardown")
    for row in records[pos:]:
        eq((row["arm"], row["pid"], row["capsule"], row["sequence"]),
           (path.name, pid, capsule, len(responses)), "backend teardown identity")
    return len(responses)


def operation_bounds(path, report, *, fixture, denial):
    """Join the readable prefix, independent counters and enforced ceilings."""
    tapes = D.read_operations(path, report)
    limits = BUDGETS[path.name]
    caps = dict(commands_reserved=limits["command"], commands_observed=limits["command"],
                plant_payloads=limits["command"], physics_reserved=limits["physics"],
                physics_completed=limits["physics"], solver_reserved=limits["solver"],
                requests_sent=limits["solver"], solver_responses=limits["solver"],
                validated_response_records=limits["solver"], queued=limits["solver"])
    raw_counts = report["readable_operation_counts"]
    floors = {field: raw_counts.get(field, 0) for field in caps}
    ceilings = caps.copy()
    claims, conflicts, disputed = {}, [], set()

    def conflict(field, expected, observed, *counters, source=None):
        detail = dict(field=f"operations/{field}", expected=expected, observed=observed)
        if source is not None:
            detail.update(source=source, position=list(operation_position(source["path"], source["line"])))
        conflicts.append(detail)
        disputed.update(counters)

    def claim(field, count, source, *, final=False):
        claims.setdefault(field, []).append(dict(source=source, count=count, final=final))
        if type(count) is not int or not 0 <= count <= caps[field]:
            conflict(field, [0, caps[field]], claims[field][-1], field)
            return
        floors[field] = max(floors[field], count)
        if final:
            ceilings[field] = min(ceilings[field], count)

    def read_receipt(name):
        if not (path / name).exists():
            return None
        try:
            return document(path, name)
        except D.EvidenceIssue as exc:
            report["ledger_gaps"][name] = D.issue_detail(exc)
            return None

    for op, field, archived_limit in (("command", "commands_reserved", 221),
                                      ("solver", "solver_reserved", 44)):
        name = f"{op}s.jsonl"
        for i, row in enumerate(tapes[name], 1):
            tick = i - 1 if op == "command" else 1 + 5 * (i - 1)
            limit = archived_limit if fixture and i <= archived_limit else limits[op]
            expected = dict(event="reserve", operation=op, count=i, tick=tick, limit=limit)
            if (row.record != expected or i > limit
                    or any(type(row.record.get(key)) is not int for key in ("count", "tick", "limit"))):
                # An invalid limit does not erase the independently observed reservation count.
                bad_count = (i > limit or type(row.record.get("count")) is not int
                             or row.record["count"] != i or row.record.get("event") != "reserve")
                counters = (field,) if bad_count else ()
                conflict(f"{name}:{i}", expected, row.record, *counters, source=row.location)
                break

    name = "native_solves.jsonl"
    physics = tapes[name]
    reason = denial.record.get("reason") if denial is not None else None
    physics_issue = None
    try:
        tail = check_physics_rows(physics, report["operation_line_counts"][name],
                                  limit=limits["physics"], fixture=fixture, reason=reason,
                                  complete=report["verified_boundary_ack"] == "Y")
        if reason and tail:
            report["verified_physx_denial_tail"] = tail
    except D.EvidenceIssue as exc:
        physics_issue = exc
        detail = exc.detail
        expected, observed = detail["expected"], detail["observed"]
        counters = ("reserved", "completed", "event")
        if not exc.unavailable and (not isinstance(expected, dict) or not isinstance(observed, dict)
                or any(type(observed.get(k)) is not type(expected.get(k))
                       or observed.get(k) != expected.get(k) for k in counters)):
            disputed.update(("physics_reserved", "physics_completed"))

    # Pre confirms reservation only. Post independently confirms that PhysX returned.
    for name, field, stamp in (("physics-pre.json", "physics_reserved", "reserved_ns"),
                               ("physics-post.json", "physics_completed", "completed_ns")):
        if (row := read_receipt(name)) is not None:
            if row.record.get("step") != 224 or type(row.record.get(stamp)) is not int or row.record[stamp] < 0:
                conflict(name, dict(step=224, **{stamp: "nonnegative integer"}), row.record, field)
            else:
                claim(field, row.record["step"], row.location)
    for name, keys in (("worker-stop.json", dict(commands_reserved="commands", solver_reserved="solver_reserved",
                    requests_sent="sent", physics_reserved="physics_reserved", physics_completed="physics_completed")),
                    ("physics-deadline-denial.json", dict(physics_reserved="reserved", physics_completed="completed"))):
        if (row := read_receipt(name)) is not None:
            if name == "worker-stop.json":
                preclose = read_receipt("worker-preclose.json")
                if preclose is not None and preclose.record.get("completion_sha256") != row.location["sha256"]:
                    conflict("worker-stop.json/sha256", preclose.record.get("completion_sha256"),
                             row.location, *keys)
            for field, key in keys.items():
                claim(field, row.record.get(key), row.location, final=True)
    for ack in report["ack_ledger"]:
        if ack["tick"] == 221 and ack["byte"] == "Y":
            if ack["event"] == "response":
                claim("solver_responses", 45, ack["sources"]["child"])
            elif ack["event"] == "wrench":
                claim("commands_reserved", 222, ack["sources"]["child"])
                claim("plant_payloads", 222, ack["sources"]["child"])
    if floors["commands_observed"]:
        claim("physics_completed", floors["commands_observed"] + 2, dict(path="arrived_packets.jsonl"))

    for field, lower in floors.items():
        if lower > ceilings[field]:
            conflict(field, dict(upper=ceilings[field]),
                     dict(lower=lower, readable=raw_counts.get(field), claims=claims.get(field, [])), field)
    for chain in (("validated_response_records", "solver_responses", "requests_sent", "solver_reserved", "queued"),
                  ("commands_observed", "commands_reserved"), ("physics_completed", "physics_reserved")):
        if not disputed.isdisjoint(chain):
            continue
        lower = [max(floors[field] for field in chain[:i + 1]) for i in range(len(chain))]
        upper = [min(ceilings[field] for field in chain[i:]) for i in range(len(chain))]
        if any(lo > hi for lo, hi in zip(lower, upper, strict=True)):
            conflict("/".join(chain), dict(upper=upper), dict(lower=lower), *chain)
        else:
            floors.update(zip(chain, lower, strict=True))
            ceilings.update(zip(chain, upper, strict=True))

    bounds = {field: [0, caps[field]] if field in disputed else [lower, ceilings[field]]
              for field, lower in floors.items()}
    report["operation_bounds"] = bounds
    report["operation_counter_claims"] = claims
    report["operation_conflicts"] = conflicts
    for field, (name, _) in S.OP_LOGS.items():
        lower, upper = bounds[field]
        report["counts"][field] = lower if field not in disputed and lower == upper else None
        if field not in disputed and raw_counts.get(field, 0) < lower:
            original_gap = report["ledger_gaps"].get(name)
            if not isinstance(original_gap, dict):
                original_gap = {} if original_gap is None else dict(error=original_gap)
                report["ledger_gaps"][name] = original_gap
            gap = original_gap
            gap.setdefault("first_missing_line", len(tapes[name]) + 1)
            gap.setdefault("short_counters", {})[field] = dict(readable=raw_counts.get(field, 0), lower=lower)
    report["actual_222_physics_bounds"] = [int(value >= 224) for value in bounds["physics_completed"]]

    rows, backend = D.scan_rows(path, "backend.jsonl")
    log = [item.record for item in rows]
    by_event = Counter(row["event"] for row in log)
    if not rows and not (path / "backend.jsonl").exists():
        backend["error"] = "backend.jsonl missing"
    report["backend_log"] = backend
    report["backend_events"] = dict(by_event)
    for label, scope, cap in (("all", log, REAL_CAP), ("221", [r for r in log if r["tick"] == 221], 1)):
        intent = sum(r["event"] == "real_call_intent" for r in scope)
        never = sum(r["event"] == "real_not_called" for r in scope)
        returned = sum(r["event"] == "real_return" for r in scope)
        charged = sum(r["event"] == "wrapper_arrival" and r["charged"] for r in scope)
        sent_upper = bounds["requests_sent"][1]
        upper = min(cap, sent_upper) if label == "all" else int(sent_upper >= REAL_CAP)
        # The intent tape can also lose a complete suffix. A return is positive evidence.
        actual = [returned, upper]
        if returned > upper or charged > cap:
            conflict(f"backend/{label}", dict(calls_at_most=upper, charges_at_most=cap),
                     dict(returns=returned, charges=charged))
            actual = [0, cap]
        report.setdefault("backend_denominators", {})[label] = dict(
            requests=sum(r["event"] == "request_accepted" for r in scope),
            wrapper_entries=sum(r["event"] == "wrapper_arrival" for r in scope),
            charged=charged, fallback_entries=sum(r["event"] == "wrapper_arrival" and r["attempt"] > 1 for r in scope),
            intents=intent, explicit_no_call=never, returns=returned, actual_calls=actual)
    if physics_issue is not None and not physics_issue.unavailable:
        conflicts.append(D.issue_detail(physics_issue))
    issues = [D.EvidenceIssue(**item) for item in conflicts]
    if physics_issue is not None and physics_issue.unavailable:
        issues.append(physics_issue)
    for name, gap in report["ledger_gaps"].items():
        gap = gap if isinstance(gap, dict) else dict(error=gap)
        line = gap.get("first_missing_line", gap.get("line", len(tapes.get(name, ())) + 1))
        expected = dict(complete=True, counters=gap.get("short_counters", {}))
        issues.append(D.EvidenceIssue(f"{name}:{line}", expected, gap, unavailable=True,
                                     source=dict(path=name, line=line), position=operation_position(name, line)))
    return first_causal_issue(path, None, *issues)


def disposition(path, exc):
    """Assign a recorded rejection to its first causal component."""
    field = D.issue_detail(exc).get("field", "")
    if isinstance(exc, D.EvidenceIssue) and exc.detail.get("timing_edge"):
        return D.CONTRADICTION
    if D.missing_evidence(exc) or field.endswith("/missing"):
        return INCOMPLETE
    if "deadline" in field.lower() or isinstance(exc, TimeoutError):
        return "REQUEST_DEADLINE"
    if path.name == ARMS[0] and field.startswith("A original failure fields"):
        return "CONTROL_NOT_REPRODUCED"
    if "raw response" in field and field.startswith("221"):
        return "SHIFT_RESPONSE_REJECTED" if path.name == ARMS[1] else "CONTROL_NOT_REPRODUCED"
    if any(part in field for part in ("scientific fields", "ordinary request bytes", "live prior",
                                      "live arrived", "raw response", "official", "retained u0",
                                      "registered ordinary or diagnostic entry")):
        return "PREFIX_DIVERGENCE"
    if field.startswith(("222", "witness/222", "221 PhysX SDK", "SDK", "221 selected",
                         "221 selection", "221 wrench", "audited capture", "221 actual command")):
        return "SHIFT_FIRST_COMMAND_REJECTED"
    if field.startswith("witness/"):
        return "PREFIX_DIVERGENCE"
    if field.startswith(("221 paired", "221 shift", "221 constant", "221 initial equality")):
        return "PRIMAL_ISOLATION_REJECTED"
    if field.startswith(("221/", "221 candidate", "221 local", "B validated")):
        return "SHIFT_RESPONSE_REJECTED" if path.name == ARMS[1] else "CONTROL_NOT_REPRODUCED"
    if field.startswith(("ack/", "ACK ", "previous child ACK", "previous channel receipt", "backend ",
                         "solver identity", "solver map", "settlement/", "operations/",
                         "denial/", "native_solves.jsonl:")):
        return "ENDPOINT_OR_LEDGER_CONTRADICTION"
    return INCOMPLETE


def verify_arm_identity(path, report, binary, control):
    """Bind the reaped child, actual command line and one-shot launch receipt."""
    worker = report["channel_session"]["isaac_worker"]
    owner = report["channel_session"]["owner"]
    claim = read(path.parent / "owner-claim.json")
    eq(owner, claim["process"], "ACK owner process")
    launch = read(path / "launch.json")
    launch_sha = sha(path / "launch.json")
    identity = read(path / "isaac-entry.json")
    preclose = read(path / "worker-preclose.json")
    eq([worker, identity["process"], preclose["identity"], read(path / "spawned.json")],
       [read(path / "started.json")["identity"]] * 4, "Isaac session process identity")
    eq([launch["channel_session"], worker["ppid"], worker["argv"],
        launch["git_sha"], identity["git_sha"], launch["native_files"][launch["executable"]]],
       [report["channel_session"]["session"], owner["pid"], launch["argv"], BASE, BASE, binary], "Isaac session launch")
    eq(identity["interpreter_sha256"], O.INTERPRETER_SHA, "Isaac process executable hash")
    eq([read(path / name)["launch_sha256"] for name in ("fork-intent.json", "started.json")],
       [launch_sha, launch_sha], "Isaac process launch seal")
    eq([identity["launch_id"], identity["reset_seed"], identity["reserved_limits"],
        preclose["completion_sha256"]],
       [control.launch_id if path.name == ARMS[0] else B_ID,
        62210, BUDGETS[path.name], sha(path / "worker-stop.json")],
       "Isaac charged reset and exit")
    expected_script = control.runner if path.name == ARMS[0] else SCRIPT
    verify_launch_argv(launch, path.name, expected_script)
    if path.name == ARMS[1]:
        eq(launch["historical_control"], control_identity(control), "B launch control identity")
    maps = (path / "worker-maps.txt").read_text()
    need(worker["executable"] in N.mapped_paths(maps), "Isaac interpreter mapping at reset")


def check_reference_prefix(path, events, data, binary):
    """Independently compare the actual prefix to this arm's sealed 0005 counterpart."""
    side = "left" if path.name == ARMS[0] else "right"
    ref = P.FIVE / "output" / side / "events.jsonl"
    expected = list(S.rows(ref))
    eq(len(expected), len(F.KEYS), "sealed per-arm prefix length")
    old_binary = data.source["files"][data.source["executable"]]
    for offered, frozen in zip(events, expected):
        key = D.event_key(offered.record)
        eq(P.binary_projection(offered.record, binary), P.binary_projection(frozen, old_binary),
           f"{key}/{side}/scientific fields")
        if key[1] == "boundary":
            state = offered.record["science"]["state"]
            eq(O.read_rng_bytes(path, state["rng_state_sha256"]), offered.record["science"]["rng"],
               f"{key}/{side}/raw RNG")
    if path.name == ARMS[1]:
        for row, control_event in zip(events, control_events(data.control)):
            eq(P.binary_projection(row.record, binary), P.binary_projection(control_event, ELF_SHA),
               f"{D.event_key(row.record)}/0013 A scientific fields")
    return dict(side=side, compared=min(len(events), len(expected)), sha256=sha(ref))


def summarize_terminal(path, events, report, data, binary, validator):
    """Credit a boundary only if the complete native ledgers independently agree."""
    stop = document(path, "worker-stop.json").record
    state = stop["stop"]
    report.update(worker_status=state["status"], worker_stop=stop)
    verify_arm_identity(path, report, binary, data.control)
    eq(read(path / "native-exit.json")["solver_exit"], 0, "native solver exit")
    tick = state["physics_ticks"]
    endpoint_key = D.event_key(events[-1].record)
    if endpoint_key[1] == "boundary" and endpoint_key[0] <= 221:
        if (cause := O.diagnostic_stop(events[-1].record)) and cause != "EARLY_CAPTURE_AUTHORITY":
            eq([state["status"], tick], [cause, endpoint_key[0]], "early natural stop identity")
            eq(report["last_positive"]["raw_event_sha256"], D.event_receipt(events[-1], endpoint_key)["raw_event_sha256"],
               "early natural stop ACK")
            report.update(outcome=cause, evidence_unavailable=False, next_reservations_executed=0)
            difference = path / "natural-stop-difference.json"
            if difference.is_file():
                report["first_difference"] = read(difference)
            return
    if tick not in (221, 222):
        return
    report["paired_prefix"] = check_reference_prefix(path, events, data, binary)
    totals = event_backend_proof(path, events, report, binary, data)
    eq(totals, 45, "completed request denominator")
    if tick == 221 and path.name == ARMS[1] and report["raw_ack_bytes"] == "YY":
        # Stage 0008 has no live natural B branch. Reuse its raw operation and witness predicates.
        raw_events = [event.record for event in events]
        logs, _, gaps = S.observed_operations(path)
        eq(gaps, {}, "B natural stop ledger coverage")
        prefixes = S.chain_rows(path / "replay/prefix.jsonl", binary)
        S.witnessed_coms(path, prefixes, SOURCE)
        session, reply, numerical = S.replay_completed_operations(
            path, binary, SOURCE, validator, raw_events, logs, prefixes, logs["arrived_packets.jsonl"])
        finished = S.replay_worker_stop(path, session, tick, SOURCE)
        eq([finished["ownership"], finished["handoff_tick"]], ["DIAGNOSTIC_NATIVE", 211], "B natural owner")
        if numerical["validated_u0"] is None:
            eq(finished["status"], "INVALID_NATIVE_RESULT", "B invalid command stop")
            outcome = "SHIFT_NO_ACCEPTED_CANDIDATE" if reply["control"] is None else "SHIFT_SCHEDULER_REJECTED"
        else:
            outcome = "SHIFT_NOT_ADOPTED"
        report.update(outcome=outcome, evidence_unavailable=False,
                      solver_221=numerical, next_reservations_executed=0,
                      response_control=reply["control"])
        return
    endpoint = S.settle_disk(path, binary, witness_source=SOURCE, validator=validator)
    report["endpoint_check"] = {key: endpoint[key] for key in
                                ("outcome", "first_difference", "evidence_error", "evidence_unavailable")
                                if key in endpoint}
    if endpoint["outcome"] not in ("CONTROL_REPRODUCED", "FIRST_NATIVE_COMMAND_COMPLETED"):
        difference = endpoint.get("first_difference") or endpoint.get("evidence_error")
        if difference:
            report["first_difference"] = difference
        if difference and not endpoint.get("evidence_unavailable") and not difference.get("field", "").endswith("/missing"):
            report.update(first_difference=difference, outcome="ENDPOINT_OR_LEDGER_CONTRADICTION",
                          evidence_unavailable=False)
        return
    if tick == 222:
        previous, current = (next(row.record for row in events if D.event_key(row.record) == (k, "boundary"))
                             for k in (221, 222))
        truth = evaluator_edge(previous, current, validator.profile, validator.evaluator)
        eq(truth, read(path / "222-truth-evaluator.json"), "222 evaluator readback")
        report["actual_sdk_application"] = check_application(path, events, report, validator)
        report["truth_at_222"] = truth
        report["natural_stop_222"] = truth["natural_stop"]
    report.update(outcome=endpoint["outcome"], evidence_unavailable=False,
                  accepted_222_completions=endpoint["accepted_222_completions"],
                  solver_221=endpoint["solver_221"], next_reservations_executed=endpoint["next_reservations_executed"])


DENIAL_DEADLINE_EDGE = "224/denial/observed_ns>=deadline_ns"


def check_timing(path, events, report, *, denial):
    """Bind permitted effects to the 221 request and evaluate every observed clock edge."""
    timing = report["timing"]
    granted = {(ack["tick"], ack["event"]): ack for ack in report["ack_ledger"] if ack["byte"] == "Y"}
    if (221, "pre_reserve") not in granted:
        return None

    request = document(path, "request-clock.json")
    S.equal("request-clock/channel_sha256", report["session_request_clock_sha256"], request.location["sha256"])
    start = D.require_ns("request-clock/start_ns", request.record.get("start_ns"))
    deadline = D.require_ns("request-clock/deadline_ns", request.record.get("deadline_ns"))
    timing.update(clock="CLOCK_MONOTONIC", start_ns=start, deadline_ns=deadline, clock_source=request.location)
    request_ack = granted[221, "pre_reserve"]
    pending = events[request_ack["sources"]["event"]["line"] - 1]
    previous = events[pending.location["line"] - 2]
    wire = pending.record["science"]["wire"].encode("utf-8")
    S.equal("request/frozen_bytes", (908, WIRE_SHA), (len(wire), digest(wire)))
    P.bind_final_request(pending.record, previous.record, wire)
    timing["request"] = dict(bytes=len(wire), sha256=digest(wire), event=pending.location,
                             raw_event_sha256=request_ack["raw_event_sha256"])
    if (221, "response") in granted:
        sent = (path / "requests-wire.jsonl").read_bytes().splitlines(keepends=True)
        if len(sent) < 45:
            raise D.EvidenceIssue("request/wire_count", 45, len(sent), unavailable=True)
        S.equal("request/wire_count", 45, len(sent))
        S.equal("request/sent_sha256", WIRE_SHA, digest(sent[-1]))
        timing["request"]["sent"] = dict(path="requests-wire.jsonl", line=45, sha256=digest(sent[-1]))

    def point(source, field, value):
        ns = D.require_ns(f"{source['path']}/{field}", value)
        return dict(ns=ns, remaining_to_request_deadline_ns=deadline - ns,
                    source=dict(source, field=field))

    lo = point(request.location, "start_ns", start)
    hi = point(request.location, "deadline_ns", deadline)

    def file_point(row, field):
        return point(row.location, field, row.record.get(field))

    def edge(field, lhs, op, rhs):
        relation = {"<": operator.lt, "<=": operator.le, "==": operator.eq, ">=": operator.ge}[op]
        valid = relation(lhs["ns"], rhs["ns"])
        timing["edges"].append(dict(field=field, left=lhs, operator=op, right=rhs, satisfied=valid))
        if not valid:
            raise D.EvidenceIssue(field, dict(operator=op, reference_ns=rhs["ns"]), lhs["ns"],
                                  timing_edge=True, deadline_ns=deadline,
                                  overrun_ns=lhs["ns"] - rhs["ns"], reference_ns=rhs["ns"], left=lhs, right=rhs)

    def event(record):
        return events[record["sources"]["event"]["line"] - 1].record

    span = dict(hi, ns=start + D.NANOSECOND_WINDOW, remaining_to_request_deadline_ns=deadline - start - D.NANOSECOND_WINDOW,
                source=dict(request.location, field="start_ns + 1000000000"))
    edge("request-clock/deadline_span", span, "==", hi)
    positive, child = {}, {}
    for name in D.STAMPS:
        if (221, name) in granted:
            ack = granted[221, name]
            stamp = point(ack["sources"]["parent"], "monotonic_ns", ack["parent_monotonic_ns"])
            positive[name] = stamp
            child[name] = point(ack["sources"]["channel"], "received_ns", ack["child_received_ns"])
            edge(f"221/{name}/parent/child", stamp, "<=", child[name])
            edge(f"221/{name}/child/deadline", child[name], "<", hi)
            edge(f"221/{name}/parent_decision/start", lo, "<=", stamp)
            edge(f"221/{name}/parent_decision/deadline", stamp, "<", hi)
    timing["all_221_y_inside_request"] = all(edge["satisfied"] for edge in timing["edges"])
    ordered = list(positive.items())
    for (first, lhs), (second, rhs) in zip(ordered, ordered[1:]):
        edge(f"221/{first}/before/{second}", lhs, "<=", rhs)

    permit = document(path, "permit.json")
    worker = report["channel_session"]["worker"]
    permit_values = dict(arm=path.name, pid=worker["pid"], start_ticks=worker["start_ticks"],
                         tick=221, sequence=45, wire_sha256=digest(wire), wire=wire.decode("utf-8"))
    for name, val in permit_values.items():
        S.equal(f"request/permit/{name}", val, permit.record[name])
    edge("permit.json/start_binding", file_point(permit, "start_ns"), "==", lo)
    edge("permit.json/deadline_binding", file_point(permit, "deadline_ns"), "==", hi)
    prior = permit
    for name, file, key, link in (
        ("selection", "command-permit.json", "selection", "permit_sha256"),
        ("command", "apply-permit.json", "command", "selection_sha256"),
        ("wrench", "wrench-permit.json", "wrench", "apply_sha256"),
        ("physics_apply", "sdk-permit.json", "wrench", "prior_permit_sha256"),
    ):
        if name not in positive:
            continue
        permit = document(path, file)
        S.equal(f"{file}/{key}", event(granted[221, name])["science"], permit.record[key])
        S.equal(f"{file}/{link}", prior.location["sha256"], permit.record[link])
        edge(f"{file}/deadline_binding", file_point(permit, "deadline_ns"), "==", hi)
        if name == "selection":
            S.equal(f"{file}/solver", worker["start_ticks"], permit.record["solver"])
        prior = permit

    if "physics_apply" in positive:
        composer = document(path, "composer-return.json")
        composed = file_point(composer, "monotonic_ns")
        edge("221/wrench/receipt/composer_return", child["wrench"], "<=", composed)
        edge("221/composer_return/physics_apply_decision", composed, "<=", positive["physics_apply"])
        if not (denial or D.BOUNDARY in granted
                or any((path / name).exists() for name in ("sdk-native-call.json", "sdk-native-return.json",
                                                          "sdk-write-return.json", "physics-pre.json"))):
            return None
        sdk_call = document(path, "sdk-native-call.json")
        edge("221/sdk/child_receipt/entry", child["physics_apply"], "<=", file_point(sdk_call, "entered_ns"))
        # A call alone proves no return. Later receipts make each missing predecessor observable.
        if not (denial or D.BOUNDARY in granted or any((path / name).exists() for name in
                ("sdk-native-return.json", "sdk-write-return.json", "physics-pre.json"))):
            return None
        sdk_return = document(path, "sdk-native-return.json")
        edge("221/sdk/entry/return", file_point(sdk_call, "entered_ns"), "<=", file_point(sdk_return, "monotonic_ns"))
        if not (denial or D.BOUNDARY in granted
                or any((path / name).exists() for name in ("sdk-write-return.json", "physics-pre.json"))):
            return None
        sdk = document(path, "sdk-write-return.json")
        returned = file_point(sdk, "monotonic_ns")
        edge("221/sdk/return/writer", file_point(sdk_return, "monotonic_ns"), "<=", returned)
        reason = denial.record["reason"] if denial else None
        if reason != "terminal_deadline_before_reserve" and (denial or D.BOUNDARY in granted
                or (path / "physics-pre.json").is_file()):
            pre = document(path, "physics-pre.json")
            eq(pre.record["step"], 224, "224 pre step")
            entered = file_point(pre, "entered_ns")
            reserved = file_point(pre, "reserved_ns")
            edge("224/request_deadline_binding", file_point(pre, "deadline_ns"), "==", hi)
            edge("224/sdk_return_binding", file_point(pre, "sdk_return_ns"), "==", returned)
            edge("224/sdk_return/entered", entered, ">=", returned)
            edge("224/entered/deadline", entered, "<", hi)
            edge("224/entered/reserved", entered, "<=", reserved)
            if denial:
                edge("224/reserved/denied", reserved, "<=", file_point(denial, "observed_ns"))
            else:
                edge("224/reserved/deadline", reserved, "<", hi)
                if D.BOUNDARY in granted or (path / "physics-post.json").is_file():
                    post = document(path, "physics-post.json")
                    eq(post.record["step"], 224, "224 post step")
                    completed = file_point(post, "completed_ns")
                    edge("224/reserved/completed", reserved, "<=", completed)
                    if D.BOUNDARY in granted:
                        ack = granted[D.BOUNDARY]
                        boundary = point(ack["sources"]["parent"], "monotonic_ns", ack["parent_monotonic_ns"])
                        edge("222/physics_completed/boundary_decision", completed, "<=", boundary)
        if denial:
            observed = file_point(denial, "observed_ns")
            edge("224/denial/deadline_binding", file_point(denial, "deadline_ns"), "==", hi)
            edge("224/denial/sdk_return_binding", file_point(denial, "sdk_return_ns"), "==", returned)
            edge("224/sdk_return/denied", returned, "<=", observed)
            # Save the late edge, but require the preceding effects to be proved first.
            try:
                edge(DENIAL_DEADLINE_EDGE, observed, ">=", hi)
            except D.EvidenceIssue as exc:
                return exc

    return None


def evaluator_config(repo):
    """Read the frozen truth-evaluator thresholds from the exact candidate."""
    import yaml
    return yaml.safe_load((repo / "configs/landing_v2/evaluator.yaml").read_bytes())


def stage_validator(data):
    """Use the project's original response validator for disk recomputation."""
    O.source_paths(data.repo)
    profile = C.load_model(data.source)
    return SimpleNamespace(profile=profile, bounds=C.limits(profile)[1], evaluator=evaluator_config(data.repo),
                           validate_control=F.production_sources(data.repo).validate_control)


def operation_position(name, line):
    """Project an operation row onto its causal scheduler stage."""
    index = max(0, line - 1)
    if name == "replay/prefix.jsonl":
        return (index, 0)
    if name == "solvers.jsonl":
        return (1 + 5 * index, 20)
    if name in ("requests-wire.jsonl", "responses-wire.jsonl", "responses.jsonl"):
        return (1 + 5 * index, 30)
    if name == "operation-trace.jsonl":
        return (1 + 5 * (index // 4), 20)
    if name == "native_solves.jsonl":
        # The first two steps occur before reset boundary 0. A denial at row 447
        # still belongs to interval 221, regardless of whether reserve 224 exists.
        return (max(-1, index // 2 - 2), 90 + index % 2)
    if name == "arrived_packets.jsonl":
        return (line, 0)
    if name in ("commands.jsonl", "command-payloads.jsonl"):
        return (index, 60)
    return (221, 90)


def prefix_issue(path, events, report):
    """Infer required prefix rows without using the prefix tape as its own witness."""
    name = "replay/prefix.jsonl"
    witnesses = {}
    for row in events:
        tick, kind = D.event_key(row.record)
        if kind == "boundary":
            witnesses.setdefault(tick, []).append(row.location)
    for tick in (0, 221, 222):
        sdk_path = S.witness_path(path, tick)
        rows, info = D.scan_rows(path, sdk_path.name)
        if info["error"] is None and len(rows) == 1:
            witness = rows[0]
            clock = witness.record.get("clock_begin")
            if (witness.record.get("source") == report["witness_source"]
                    and witness.record.get("prefix", {}).get("tick") == tick
                    and isinstance(clock, list) and clock and clock[0] == tick
                    and clock == witness.record.get("clock_end")):
                witnesses.setdefault(tick, []).append(witness.location)
    if not witnesses:
        return None
    rows, info = D.scan_rows(path, name)
    lower = max(witnesses) + 1
    report["prefix_lower_bound"] = dict(rows=lower, readable=len(rows), witnesses=witnesses[lower - 1])
    if len(rows) < lower:
        line = len(rows) + 1
        return D.EvidenceIssue(f"{name}:{line}", dict(minimum_rows=lower, tick=line - 1),
                               dict(readable_rows=len(rows), tick=None, read_error=info["error"]),
                               unavailable=True, source=dict(path=name, line=line),
                               witnesses=witnesses[lower - 1], position=operation_position(name, line))
    return None


def first_causal_issue(path, events, *issues):
    """Select the earliest located operation, receipt or clock edge."""
    ranked = []
    files = {"composer-return.json": (221, 75), "sdk-native-call.json": (221, 82),
             "sdk-native-return.json": (221, 83), "sdk-write-return.json": (221, 84),
             "physics-pre.json": (221, 90), "physics-post.json": (221, 91),
             "physics-deadline-denial.json": (221, 92), "reaped.json": (222, 110)}
    for issue in issues:
        if issue is None:
            continue
        detail = D.issue_detail(issue)
        if "position" in detail:
            position = tuple(detail["position"])
        elif isinstance(detail.get("event"), dict) and detail["event"].get("line"):
            rows = events
            if rows is None:
                rows, _ = D.scan_rows(path, "events.jsonl")
            event = rows[detail["event"]["line"] - 1].record
            tick, kind = D.event_key(event)
            position = (tick, CAUSAL_PHASE.get(kind, 100))
        else:
            field = detail.get("field", "")
            names = field.split("/")
            if names[0] in files:
                position = files[names[0]]
            elif names[0] == "221" and len(names) > 1:
                position = (221, CAUSAL_PHASE.get(names[1], 82))
            elif names[0] in ("request", "permit.json", "request-clock"):
                position = (221, 10)
            elif names[0] == "224" or field.startswith("physics-"):
                position = (221, 90)
            elif field == "222/physics_completed/boundary_decision":
                position = (222, CAUSAL_PHASE["boundary"])
            else:
                position = (222, 100)
        ranked.append((position, issue))
    return min(ranked, key=lambda item: item[0])[1] if ranked else None


def summarize_fixture(path, events, report, binary, validator):
    """Exercise the endpoint reconstruction with typed observations and zero native credit."""
    if report["verified_boundary_ack"] != "Y":
        return
    report["actual_sdk_application"] = check_application(path, events, report, validator)
    endpoint = {}
    # The historical routine expects its old ACK layout. Supply the newly joined socket ledger.
    with patch.object(S, "arm_acks", return_value=report["ack_ledger"]):
        S.reconstruct(path, binary, FIXTURE_SOURCE, endpoint, True, validator)
    if endpoint.get("outcome") != "FIRST_NATIVE_COMMAND_COMPLETED":
        difference = endpoint.get("first_difference", {})
        raise D.EvidenceIssue(difference.get("field", "settlement/fixture_endpoint"),
                              difference.get("expected", "verified endpoint"), difference.get("observed", endpoint))
    previous, current = (next(row.record for row in events if D.event_key(row.record) == (tick, "boundary"))
                         for tick in (221, 222))
    truth = evaluator_edge(previous, current, validator.profile, validator.evaluator)
    eq(truth, read(path / "222-truth-evaluator.json"), "fixture independent evaluator")
    report.update(outcome=endpoint["outcome"], fixture_endpoint_completions=1,
                  evidence_unavailable=False, next_reservations_executed=endpoint["next_reservations_executed"],
                  truth_at_222=truth)


def terminal_binding(path, *, fixture=False):
    """Bind the raw 45th request to the launched worker and its clock."""
    launch = document(path, "launch.json")
    started = document(path, "started.json")
    clock = document(path, "request-clock.json")
    session = document(path, "channel-session.json")
    raw = (path / "requests-wire.jsonl").read_bytes().splitlines(keepends=True)
    if len(raw) < 45:
        raise D.EvidenceIssue("requests-wire.jsonl:45", 45, len(raw), unavailable=True)
    eq((len(raw), len(raw[44]), digest(raw[44])), (45, 908, WIRE_SHA), "denial/request bytes")
    worker = started.record["identity"]
    eq((started.record["launch_sha256"], worker, session.record["session"]),
       (launch.location["sha256"], session.record["isaac_worker"], launch.record["channel_session"]),
       "denial/launch, worker and channel")
    eq(launch.record["launch_id"], f"{LEGACY_KEY}-{path.name}-01" if fixture else B_ID,
       "denial/launch id")
    return dict(launch_id=launch.record["launch_id"], launch_sha256=launch.location["sha256"],
                pid=worker["pid"], start_ticks=worker["start_ticks"], session=session.record["session"],
                tick=221, sequence=45, request_sha256=digest(raw[44]), request_clock_sha256=clock.location["sha256"])


class BoundTerminalPhysics(P.TerminalPhysics):
    """Write the child-side binding immediately before the native refusal."""

    def deny_deadline(self, dt, observed_ns, reason):
        try:
            save(self.path / "physics-denial-binding.json", terminal_binding(self.path))
        finally:
            super().deny_deadline(dt, observed_ns, reason)


def reaped_receipt(path, proc):
    """Persist the exit obtained by the launching parent's Popen wait."""
    if proc is None or proc.returncode is None:
        return
    launch = path / "launch.json"
    checked = path / "peer-checked.json"
    identity = read(checked)["worker"] if checked.is_file() else None
    save(path / "reaped.json", dict(pid=proc.pid, identity=identity, exit=proc.returncode,
                                    launch_sha256=sha(launch), reaper=O.process_identity(os.getpid()),
                                    monotonic_ns=time.monotonic_ns()))


def verify_reap(path, process_exit, fixture, report, control):
    """Join the observed child exit with both independent spawn observations."""
    launch = read(path / "launch.json")
    script = control.runner if path.name == ARMS[0] else SCRIPT
    if fixture:
        script = Path(launch["argv"][3])
        eq(launch["fixture_runner_sha256"], LEGACY_RUNNER_SHA, "fixture runner identity")
    verify_peer_tapes(path, launch, expected_owner_argv(fixture=fixture, script=script))
    session = read(path / "channel-session.json")
    reaped = document(path, "reaped.json")
    worker = session["isaac_worker"]
    eq((reaped.record["pid"], reaped.record["identity"], reaped.record["exit"],
        reaped.record["launch_sha256"], reaped.record["reaper"]),
       (worker["pid"], worker, process_exit, sha(path / "launch.json"), session["owner"]),
       "settlement/reaped process")
    reap_ns = D.require_ns("reaped.json/monotonic_ns", reaped.record["monotonic_ns"])
    bounds = []
    for name, stamp in (("physics-pre.json", "entered_ns"), ("physics-pre.json", "reserved_ns"),
                        ("physics-post.json", "completed_ns")):
        if (path / name).exists():
            row = document(path, name)
            eq(row.record["step"], 224, f"{name}/step")
            bounds.append((name, dict(row.location, field=stamp), D.require_ns(name, row.record[stamp])))
    if (last := report.get("last_verified_receipt")) is not None:
        source = dict(last["sources"]["channel"], wire=last["sources"]["wire"], byte=last["byte"])
        bounds.append(("last_ack", source, last["child_received_ns"]))
    edges = [dict(field=f"reaped.json/{name}/{source.get('field', 'received_ns')}", source=source,
                  child_ns=stamp, reaped_ns=reap_ns, difference_ns=reap_ns - stamp)
             for name, source, stamp in bounds]
    report["reap"] = dict(source=reaped.location, worker=worker, exit=process_exit, edges=edges)
    bad = next((edge for edge in edges if edge["difference_ns"] <= 0), None)
    if bad:
        raise D.EvidenceIssue(bad["field"], dict(strictly_after_ns=bad["child_ns"]), reap_ns,
                              timing_edge=True, overrun_ns=bad["difference_ns"], source=reaped.location,
                              child_source=bad["source"], edges=edges)
    return reaped


DEADLINE_DENIALS = {"terminal_deadline_before_reserve": 223,
                    "terminal_deadline_after_reserve": 224}


def check_physics_rows(rows, info, *, limit, fixture, reason, complete):
    """Validate the readable native tape and any independently required terminal rows."""
    name = "native_solves.jsonl"
    denial_step = DEADLINE_DENIALS.get(reason)
    denial_index = 446 + (denial_step - 223) if denial_step is not None else None
    required = 2 * limit if complete else 0
    if denial_index is not None:
        required = denial_index + 1
    maximum = required or 2 * limit

    def finding(index, expected, observed, *, unavailable=False):
        source = rows[index].location if index < len(rows) else dict(path=name, line=index + 1)
        position = operation_position(name, index + 1)
        raise D.EvidenceIssue(f"{name}:{index + 1}", expected, observed, unavailable=unavailable,
                              source=source, position=position)

    for index, row in enumerate(rows):
        step, offset = divmod(index, 2)
        archived = fixture and reason is None and step < 223
        expected = dict(event="complete" if offset else "reserve", reserved=step + 1,
                        completed=step + offset, dt=O.NATIVE_DT, limit=223 if archived else limit)
        if index == denial_index:
            expected.update(event="denied", reserved=denial_step, completed=223, reason=reason)
        elif not required and row.record.get("event") == "denied":
            # Other stops may record a denial without a deadline receipt. Validate
            # its counters and metadata without crediting it as a deadline result.
            if index != len(rows) - 1 or index > maximum:
                finding(index, "unique terminal denial", row.record)
            observed_reason = row.record.get("reason")
            if not isinstance(observed_reason, str) or not observed_reason:
                finding(index, "denial with a reason", row.record)
            expected.update(event="denied", reserved=step + offset, completed=step, reason=observed_reason)
        elif index >= maximum:
            finding(index, "end of native tape", row.record)
        if (row.record != expected or type(row.record.get("dt")) is not float
                or any(type(row.record.get(k)) is not int for k in ("reserved", "completed", "limit"))):
            finding(index, expected, row.record)

    if len(rows) < required or info["error"] is not None:
        finding(len(rows), "complete native tape through the required stage", info, unavailable=True)
    if denial_index is not None:
        return rows[denial_index].location
    return None


def check_application(path, events, report, validator):
    """Recompute the issued command and wrench before interpreting the PhysX outcome."""
    offered = {D.event_key(row.record): row.record for row in events}
    previous = offered[221, "boundary"]
    witness = read(S.witness_path(path, 221))
    eq(witness["source"], report["witness_source"], "221 SDK witness source")
    if report["witness_source"] == SOURCE:
        model = document(path, "sdk-model-221.json")
        eq([model.record[k] for k in ("source", "clock", "clock_end", "view", "dtype", "shape")],
           [SOURCE, witness["clock_begin"], witness["clock_end"], witness["identity"]["body_view"],
            "torch.float32", [1, P.BODY_COUNT]], "221 SDK mass mapping")
        for mass in (model.record["env_mass"], sum(model.record["masses"][0])):
            need(math.isclose(mass, validator.profile["mass_kg"], rel_tol=1e-7, abs_tol=1e-10),
                 "221 SDK mass does not match frozen model")
    tensors = witness["tensors"]
    profile = validator.profile
    eq(tensors["body_com"]["value"][0][0][:3], profile["root_link_to_com_m"], "221 SDK model COM")
    inertia = tensors["body_inertia"]["value"][0][0]
    sampled = [[inertia[3*j + i] for j in range(3)] for i in range(3)]
    if report["witness_source"] == SOURCE:
        for row, expected in zip(sampled, profile["inertia_kg_m2"], strict=True):
            need(all(math.isclose(a, b, rel_tol=1e-7, abs_tol=1e-10) for a, b in zip(row, expected, strict=True)),
                 "221 SDK model inertia")
    else:
        # The 0009 typed replay used the archived controller profile and synthetic getter inertia.
        sampled = profile["inertia_kg_m2"]
    selection = offered[221, "selection"]["science"]
    response = offered[221, "response"]["science"]
    raw = N.parse(offered[221, "response"]["wire"].encode())
    eq(response["response"], raw, "221 selected response wire")
    u0 = validator.validate_control(raw, validator.bounds)
    eq(response["validated_u0"], u0, "221 revalidated response")
    P.verify_selection(selection, u0, validator.bounds)
    eq(offered[221, "command"]["science"], selection["command"], "221 actual command")
    commands = list(S.rows(path / "command-payloads.jsonl"))
    eq(commands[221], dict(tick=221, command=selection["command"]), "221 actual command ledger")
    composer = document(path, "composer-return.json")
    eq((composer.record["returned"], composer.record["wrench"]),
       (True, offered[221, "wrench"]["science"]), "221 composer arguments and return")
    wrench = P.wrench(previous["science"]["packet"]["arrived"], selection["command"],
                      dict(profile, inertia_kg_m2=sampled), selection["dtype"])
    P.compare_wrench(composer.record["wrench"], wrench, selection["body_ids"])
    stamp = next(ack["child_received_ns"] for ack in report["ack_ledger"] if ack["event"] == "physics_apply")
    sdk = verify_native_sdk(path, witness, received_ns=stamp)
    P.compare_sdk_wrench(sdk["writer"]["wrench"], composer.record["wrench"])
    return sdk


def verify_denial(path, data, binary, events, report, denial, process_exit, fixture, validator,
                  *, deadline_issue, reap_issue):
    """Confirm an interrupted 224th step only with the complete pre-denial chain."""
    eq(path.name, ARMS[1], "denial/arm")
    eq([(row["tick"], row["event"], row["byte"]) for row in report["ack_ledger"]],
       [(*key, "Y") for key in TERMINAL], "denial/six actual ACKs")
    if not fixture:
        entry = document(path, "isaac-entry.json")
        eq(entry.record["process"], report["channel_session"]["isaac_worker"], "denial/Isaac entry identity")
        need(entry.record["process"]["executable"] in N.mapped_paths((path / "worker-maps.txt").read_text()),
             "denial/Isaac mapping")
        report["paired_prefix"] = check_reference_prefix(path, events, data, binary)
        eq(event_backend_proof(path, events, report, binary, data, abrupt=True), 45, "denial/real calls")
    report["actual_sdk_application"] = check_application(path, events, report, validator)
    reason = denial.record["reason"]
    eq(reason in DEADLINE_DENIALS, True, "denial/reason")
    before = reason == "terminal_deadline_before_reserve"
    eq((denial.record["reserved"], denial.record["completed"]), (223 if before else 224, 223), "denial/counters")
    tail = report["verified_physx_denial_tail"]
    forbidden = ["physics-post.json", "worker-stop.json", S.witness_path(path, 222).name,
                 "222-independent.json", "222-truth-evaluator.json"]
    if before:
        forbidden.append("physics-pre.json")
    for name in forbidden:
        eq((path / name).exists(), False, f"denial/forbidden/{name}")
    eq([len(list(S.rows(path / name))) for name in ("replay/prefix.jsonl", "arrived_packets.jsonl",
                                                   "operation-trace.jsonl")],
       [222, 221, 180], "denial/no later sample or request")
    prefixes = S.chain_rows(path / "replay/prefix.jsonl", binary)
    S.witnessed_coms(path, prefixes, report["witness_source"])
    logs, _, gaps = S.observed_operations(path)
    eq(gaps, {}, "denial/operation evidence")
    # The full reservation tape was checked above. Pass only the intervals with
    # returned PhysX steps to the historical completed-interval verifier.
    for name in ("commands.jsonl", "command-payloads.jsonl"):
        eq(len(logs[name]), 222, f"denial/{name} count")
    completed = dict(logs, **{name: logs[name][:221]
                            for name in ("commands.jsonl", "command-payloads.jsonl")})
    completed["native_solves.jsonl"] = logs["native_solves.jsonl"][:446]
    if fixture:
        completed["native_solves.jsonl"] = [dict(row, limit=223) for row in completed["native_solves.jsonl"]]
    report["terminal_command_reservation"] = logs["commands.jsonl"][221]
    prefix_events = [row.record for row in events if D.event_key(row.record) not in TERMINAL[2:]]
    _, _, report["solver_221"] = S.replay_completed_operations(
        path, binary, report["witness_source"], validator, prefix_events, completed, prefixes,
        completed["arrived_packets.jsonl"])
    eq([report["counts"][field] for field in ("solver_reserved", "requests_sent", "commands_reserved",
                                              "physics_reserved", "physics_completed")],
       [45, 45, 222, 223 if before else 224, 223], "denial/operation totals")
    if deadline_issue is not None:
        raise deadline_issue
    if reap_issue is not None:
        raise reap_issue
    if not fixture:
        reaped = document(path, "reaped.json")
        if reaped.record["monotonic_ns"] <= denial.record["observed_ns"]:
            raise D.EvidenceIssue("reaped.json/denial/observed_ns",
                                  dict(strictly_after_ns=denial.record["observed_ns"]),
                                  reaped.record["monotonic_ns"], timing_edge=True,
                                  source=reaped.location, child_source=denial.location)
    eq(process_exit, 75, "denial/native exit code")
    binding = terminal_binding(path, fixture=fixture)
    eq(document(path, "physics-denial-binding.json").record, binding, "denial/child binding")
    detail = dict(field=f"224/{reason}", expected=dict(observed_ns_at_least=denial.record["deadline_ns"]),
                  observed=denial.record["observed_ns"], overrun_ns=denial.record["observed_ns"] - denial.record["deadline_ns"],
                  record=denial.record, source=denial.location, native_tail=tail, reaped=report["reap"]["source"],
                  binding=binding)
    report.update(outcome="SHIFT_EXECUTION_INCOMPLETE", first_difference=detail,
                  evidence_unavailable=False, next_reservations_executed=0)


def settle_disk(path, data, binary, *, process_exit, witness_source, fixture=False):
    """Settle full and interrupted arms without promoting an online observation."""
    eq(witness_source, FIXTURE_SOURCE if fixture else SOURCE, "explicit settlement witness source")
    report = D.empty_settlement(path)
    report["witness_source"] = witness_source
    events, receipt_issue, timing_issue = None, None, None
    verified_events = []
    try:
        events = check_ack_tape(path, report, verified_events)
    except EVIDENCE_ERRORS as exc:
        detail = D.issue_detail(exc)
        location = detail.pop("event", report.get("checked_ack_event"))
        field = detail.pop("field")
        receipt_issue = D.EvidenceIssue(field, detail.pop("expected", "joined ACK evidence"),
                                         detail.pop("observed", None), unavailable=D.missing_evidence(exc),
                                         event=location, **detail)
    denial = None
    try:
        if (path / "physics-deadline-denial.json").is_file():
            denial = document(path, "physics-deadline-denial.json")
    except EVIDENCE_ERRORS as exc:
        timing_issue = exc
    try:
        operation_issue = operation_bounds(path, report, fixture=fixture, denial=denial)
    except EVIDENCE_ERRORS as exc:
        operation_issue = exc
    try:
        if verified_events and timing_issue is None:
            timing_issue = check_timing(path, verified_events, report, denial=denial)
    except EVIDENCE_ERRORS as exc:
        timing_issue = exc
    try:
        prefix_gap = prefix_issue(path, verified_events, report)
    except EVIDENCE_ERRORS as exc:
        prefix_gap = exc
    reap_issue = None
    if process_exit is not None and (events or verified_events or (path / "reaped.json").exists()):
        try:
            verify_reap(path, process_exit, fixture, report, data.control)
        except EVIDENCE_ERRORS as exc:
            reap_issue = exc
    issues = dict(receipt_issue=receipt_issue, timing_issue=timing_issue, operation_issue=operation_issue,
                  prefix_issue=prefix_gap, reap_issue=reap_issue)
    for field, issue in issues.items():
        report[field] = D.issue_detail(issue) if issue is not None else None
    deadline_issue = timing_issue if (denial is not None and timing_issue is not None
                                     and D.issue_detail(timing_issue)["field"] == DENIAL_DEADLINE_EDGE) else None
    issue = first_causal_issue(path, events, receipt_issue, operation_issue, prefix_gap,
                               None if deadline_issue is not None else timing_issue,
                               None if deadline_issue is not None else reap_issue)
    if verified_events and D.event_key(verified_events[0].record) == (0, "boundary"):
        epoch = verified_events[0].record["science"]["state"]["driver_clock"][0]
        report["task_deadline"] = dict(clock="simulation", reset_epoch_s=epoch, deadline_s=epoch + 10.0,
                                       duration_s=10.0, physics_dt_s=0.01, planning_dt_s=0.05,
                                       sensor_latency_s=0.02, independent_retention_s=1.0)
    try:
        if issue is not None:
            raise issue
        if "parent_rejection" in report and report["receipt_chain_complete"]:
            rejection = report["parent_rejection"]
            verdict = rejection["outcome"]
            report.update(first_difference=rejection["detail"], outcome=verdict,
                          evidence_unavailable=verdict == INCOMPLETE)
        elif events and (denial or process_exit == 0):
            validator = stage_validator(data)
            if denial:
                verify_denial(path, data, binary, events, report, denial, process_exit, fixture, validator,
                              deadline_issue=deadline_issue, reap_issue=reap_issue)
            elif fixture:
                summarize_fixture(path, events, report, binary, validator)
            else:
                summarize_terminal(path, events, report, data, binary, validator)
        elif not fixture and process_exit not in (None, 0) and report["receipt_chain_complete"]:
            refusal = backend_refusal(path)
            if refusal:
                report.update(first_difference=refusal["detail"], outcome=refusal["outcome"],
                              evidence_unavailable=refusal["outcome"] == INCOMPLETE)
    except EVIDENCE_ERRORS as exc:
        verdict = disposition(path, exc)
        report.update(first_difference=D.issue_detail(exc), outcome=verdict, evidence_unavailable=verdict == INCOMPLETE)
    rows, info = D.scan_rows(path, "worker-stop.json")
    if info["error"] is None and len(rows) == 1:
        report.setdefault("observed_worker_stop", rows[0].record.get("stop"))
    if report["first_difference"] is None and report["outcome"] == INCOMPLETE:
        missing = "physics-deadline-denial.json" if process_exit == 75 else "settlement/missing_terminal_proof"
        report["first_difference"] = dict(field=missing, expected="complete terminal evidence", observed=process_exit)
    report["next_ledger"] = [report["next_reservation_offers"], report["next_command_reservations"],
                             report["next_reservations_executed"]]
    return report


def native_refusal(path, data, binary, *, process_exit, witness_source, fixture=False):
    """Reconstruct any nonzero exit via the same disk settlement."""
    return settle_disk(path, data, binary, process_exit=process_exit,
                       witness_source=witness_source, fixture=fixture)


def backend_refusal(path):
    """Recover a pre-application backend stop from the original write-ahead tape."""
    rows, _ = D.scan_rows(path, "backend.jsonl")
    for row in rows:
        record = row.record
        kind = record["event"]
        phase = record["tick"]
        if kind == "difference":
            outcome = "PRIMAL_ISOLATION_REJECTED" if phase == 221 else "PREFIX_DIVERGENCE"
        elif kind in ("forward_denied", "real_not_called", "protocol_error"):
            detail = record.get("reason", record.get("wire", ""))
            if "deadline" in detail:
                outcome = "REQUEST_DEADLINE" if phase == 221 else "PREFIX_DIVERGENCE"
            elif kind == "forward_denied":
                outcome = "PRIMAL_ISOLATION_REJECTED" if phase == 221 else "PREFIX_DIVERGENCE"
            else:
                continue
        else:
            continue
        return dict(outcome=outcome, detail=dict(record, source=row.location))
    if (path / "worker-error.json").is_file():
        worker = read(path / "worker-error.json")
        if worker["detail"].get("field") == "221 cumulative deadline":
            return dict(outcome="REQUEST_DEADLINE", detail=worker["detail"])
        if "protocol truncated" in worker["detail"].get("observed", ""):
            return dict(outcome=INCOMPLETE, detail=worker["detail"])
    return None


def expected_owner_argv(*, fixture, script=None):
    """Use the exact owner invocation for this mode."""
    return O.owner_argv(script or SCRIPT) + (["--check"] if fixture else [])


def compare_peer_ready(launch, launch_sha, ready, observed_owner, observed_worker, owner_argv):
    """Require independent child and parent observations before release."""
    expected = dict(owner=owner_argv, worker=launch["argv"])
    eq(ready["expected_argv"], expected, "peer/child expected argv")
    eq(ready["launch_sha256"], launch_sha, "peer/child launch digest")
    eq(ready["session"], launch["channel_session"], "peer/child channel session")
    for role, observed in (("owner", observed_owner), ("worker", observed_worker)):
        eq(observed["argv"], expected[role], f"peer/{role}/actual argv")
        eq(observed["executable"], str(Path(expected[role][0]).resolve(strict=True)), f"peer/{role}/executable")
        eq(ready[role], observed, f"peer/{role}/independent identity")
    eq(observed_worker["ppid"], observed_owner["pid"], "peer/worker parent PID")


def verify_peer_tapes(arm, launch, owner_argv):
    """Recheck the two pre-release observations and their session binding."""
    ready_path = arm / "peer-ready.json"
    ready = read(ready_path)
    parent = read(arm / "peer-checked.json")
    launch_sha = sha(arm / "launch.json")
    eq((parent["byte"], parent["launch_sha256"], parent["ready_sha256"], parent["expected_argv"]),
       ("R", launch_sha, sha(ready_path), dict(owner=owner_argv, worker=launch["argv"])), "peer/readiness receipt")
    compare_peer_ready(launch, launch_sha, ready, parent["owner"], parent["worker"], owner_argv)
    eq(ready["peer_credentials"][0], parent["owner"]["pid"], "peer/child socket owner PID")
    session = read(arm / "channel-session.json")
    eq((parent["owner"], parent["worker"]), (session["owner"], session["isaac_worker"]), "peer/ACK binding")
    started = read(arm / "started.json")
    eq((started["identity"], started["launch_sha256"]), (parent["worker"], launch_sha), "peer/child consumed release")
    fork = read(arm / "fork-intent.json")["monotonic_ns"]
    need(fork <= ready["monotonic_ns"] <= parent["received_ns"], "peer/readiness monotonic order")


def start_peer(stack, arm, launch, env, and_record_start):
    """Wait for child readiness, then persist independent identities before release."""
    local, remote = socket.socketpair()
    stack.enter_context(local)
    stack.enter_context(remote)
    argv = launch["argv_prefix"] + [str(remote.fileno()), "--output-dir", str(arm), *O.CLI]
    config = {key: value for key, value in launch.items() if key != "argv_prefix"}
    file = arm / "launch.json"
    config["argv"] = argv
    save(file, config)
    launch_sha = sha(file)
    save(arm / "fork-intent.json", dict(time_hkt=O.now(), monotonic_ns=time.monotonic_ns(),
                                       launch_sha256=launch_sha))
    log = stack.enter_context((arm / "kit.log").open("xb"))
    F.arm_time_left(launch["deadline"])
    proc = subprocess.Popen(argv, cwd=arm, env=dict(env, FIRST_COMMAND_LAUNCH_SHA=launch_sha),
                            pass_fds=(remote.fileno(),), start_new_session=True,
                            stdout=log, stderr=subprocess.STDOUT)
    stack.callback(F.reap_group, proc)
    and_record_start(proc)
    remote.close()
    local.settimeout(F.arm_time_left(launch["deadline"]))
    receive_error = None
    try:
        byte = local.recv(1)
    except OSError as exc:
        byte, receive_error = b"", exc
    received_ns = time.monotonic_ns()
    ready_path = arm / "peer-ready.json"
    owner = O.process_identity(os.getpid())
    owner_argv = expected_owner_argv(fixture="OTTER_ZERO_EFFECT_FIXTURE" in env)
    identity_error = None
    try:
        identity = O.process_identity(proc.pid)
    except OSError as exc:
        identity, identity_error = None, str(exc)
    save(arm / "peer-checked.json", dict(
        byte=byte.decode("ascii", "backslashreplace"), received_ns=received_ns,
        expected_argv=dict(owner=owner_argv, worker=argv), launch_sha256=launch_sha,
        ready_sha256=sha(ready_path) if ready_path.is_file() else None,
        owner=owner, worker=identity, worker_identity_error=identity_error,
        receive_error=str(receive_error) if receive_error is not None else None,
    ))
    if receive_error is not None:
        raise receive_error
    eq(byte, b"R", "peer/child readiness byte")
    need(identity is not None, "peer/worker identity unavailable")
    eq(identity["pid"], proc.pid, "peer/worker PID")
    eq(owner, read(arm.parent / "owner-claim.json")["process"], "peer/registered owner")
    compare_peer_ready(config, launch_sha, read(ready_path), owner, identity, owner_argv)
    save(arm / "spawned.json", identity)
    save(arm / "channel-session.json", dict(
        arm=arm.name, session=launch["channel_session"], transport="AF_UNIX/SOCK_STREAM",
        isaac_worker=identity, owner=owner))
    return proc, local


def launch_config(arm, repo, python, deadline, earlier_seal):
    """Bind each one-shot arm to its interpreter, input envelope and socket session."""
    return dict(arm=arm.name, launch_id=f"{KEY}-{arm.name}-01", repo=str(repo),
                argv_prefix=[str(python), "-B", "-u", str(SCRIPT), "--worker", str(arm / "launch.json")],
                deadline=deadline, limits=BUDGETS[arm.name], control_seal=earlier_seal,
                channel_session=uuid.uuid4().hex, time_hkt=O.now())


def evidence_plot(arm):
    """Draw relative proxy height from the recorded solved intervals using the raw packet time."""
    packets, _ = D.scan_rows(arm, "arrived_packets.jsonl")
    points = [(row.record["record"]["time_s"], row.record["record"]["proxy_error_deck_m"][2])
              for row in packets]
    if not points:
        return
    duration = max(points[-1][0], .01)
    top, bottom = max(v for _, v in points), min(v for _, v in points)
    height = max(top - bottom, .001)
    shape = " ".join(f"{62 + 530*t/duration:.2f},{128 + 71*(top-v)/height:.2f}" for t, v in points)
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 260" role="img">
<title>Otter 089 {arm.name} recorded proxy-height error</title>
<rect width="640" height="260" fill="#fff"/>
<g font-family="sans-serif" fill="#18253b">
<text x="36" y="39" font-size="18">Otter 089 · {arm.name} · proxy-height error</text>
<text x="62" y="89" font-size="12">Deck-frame height error (m)</text>
<text x="17" y="130" font-size="12">{top:.3f}</text>
<text x="17" y="204" font-size="12">{bottom:.3f}</text>
<text x="62" y="225" font-size="12">0 s</text>
<text x="538" y="225" font-size="12">{duration:.2f} s</text>
</g>
<path d="M62 108V206H593" fill="none" stroke="#aab3c1"/>
<polyline points="{shape}" fill="none" stroke="#157282" stroke-width="2.5"/>
</svg>'''
    P.durable(arm / "recorded-proxy-height.svg", svg.encode("utf-8"))


def settle_launch_exit(arm, data, binary, *, process_exit, witness_source, fixture=False):
    """Seal exactly the same verdict used by offline settlement."""
    settle = settle_disk if process_exit in (None, 0) else native_refusal
    report = settle(arm, data, binary, process_exit=process_exit,
                    witness_source=witness_source, fixture=fixture)
    save(arm / "settlement.json", report)
    return report


def control_launch_proof(path, data):
    """Read the observed A stop and its raw counters before permitting B."""
    stop = read(path / "worker-stop.json")
    final = stop["stop"]
    eq((final["status"], final["physics_ticks"], final["ownership"], final["handoff_tick"],
        final["commit_legal"], final["wait_legal"]),
       ("INVALID_NATIVE_RESULT", 221, "DIAGNOSTIC_NATIVE", 211, None, None), "A natural stop")
    eq([stop[name] for name in ("commands", "physics_reserved", "physics_completed", "solver_reserved", "sent")],
       [221, 223, 223, 45, 45], "A stop counters")
    for name, count in (("commands.jsonl", 221), ("arrived_packets.jsonl", 221),
                        ("replay/prefix.jsonl", 222), ("native_solves.jsonl", 446), ("solvers.jsonl", 45)):
        N.lines(path / name, count)
    tape = list(S.rows(path / "native_solves.jsonl"))
    counts = dict(Counter(row["event"] for row in tape))
    try:
        eq(counts, {"reserve": 223, "complete": 223}, "A PhysX counters")
    except N.BoundaryError as exc:
        exc.detail["observed_counts"] = counts
        raise
    eq([row["event"] for row in tape], ["reserve", "complete"] * 223, "A PhysX ordering")
    requests = N.lines(path / "requests-wire.jsonl", 45)
    eq(requests, data.archives["left"][0], "A exact requests before B")
    raw = N.lines(path / "responses-wire.jsonl", 45)[-1]
    reply = N.parse(raw)
    eq(reply, data.refs[44]["response"], "A original native response before B")
    eq((reply["solver_called"], reply["raw_status"], reply["control"]), (True, 4, None), "A observed result")
    backend = list(S.rows(path / "backend.jsonl"))
    counts = Counter(row["event"] for row in backend)
    eq([counts["real_call_intent"], counts["real_return"]], [45, 45], "A real call and return count")
    cold = N.one(backend, "221_before")["actual"]
    eq([cold, N.one(backend, "221_submitted")["actual"]], [read(path / "221-before.json")] * 2,
       "A backend cold readback and actual submission")
    wire = (path / "ack-wire.bin").read_bytes()
    eq(wire, b"Y" * 533, "A actual ACK bytes before B")
    events = N.lines(path / "events.jsonl", len(wire))
    eq([D.event_key(N.parse(row)) for row in events[-2:]], [(221, "pre_reserve"), (221, "response")],
       "A final ACK events before B")
    reaped = read(path / "reaped.json")
    eq(reaped["exit"], 0, "A reaped before B")
    return dict(outcome="CONTROL_REPRODUCED", actual_222_physics_bounds=[0, 0], accepted_222_completions=0,
                last_received=dict(byte="Y", byte_index=len(wire)), next_ledger=[0, 0, 0],
                response_sha256=digest(raw), reaped_sha256=sha(path / "reaped.json"))


def control_identity(control):
    """Carry the registered source and identity through every B receipt."""
    return dict(root=str(control.root), seal=str(control.seal), seal_sha256=control.seal_sha,
                launch_id=control.launch_id, runner=str(control.runner))


def control_events(control):
    return [N.parse(row) for row in N.lines(control.root / "events.jsonl", 533)[:len(F.KEYS)]]


def verify_launch_argv(launch, name, script):
    """Check the complete recorded argument envelope, including the inherited fd."""
    arm = CONTROL_ROOT if name == ARMS[0] else STAGE / "output" / name
    fd = launch["argv"][6]
    need(fd.isdecimal() and int(fd) > 2, "worker socket descriptor")
    eq(launch["argv"], [str(launch_python()), "-B", "-u", str(script), "--worker",
                       str(arm / "launch.json"), fd, "--output-dir", str(arm), *O.CLI],
       "registered actual worker argv")


def launch_python():
    return Path(os.environ["RL_ISAAC_PYTHON"])


def indexed_inventory(root, expected):
    """Verify the exact set and report the first changed artifact."""
    observed = O.seal_files(root)
    eq(sorted(observed), sorted(expected), f"{root}/sealed file set")
    for name, item in expected.items():
        eq(observed[name], item, str(root / name))


def verify_control_index(control, binary, trace, *, isolated=False):
    """Bind A to its original output index or the independently hashed test copy."""
    index = read(LEGACY_STAGE / "outputs.json")
    trace.append("seal_digest")
    eq(sha(control.seal), control.seal_sha, str(control.seal))
    seal = read(control.seal)
    eq([seal["arm"], seal["outcome"], len(seal["files"])],
       [ARMS[0], "CONTROL_REPRODUCED", 100], "A sealed arm, result and file count")
    trace.append("seal_inventory")
    published = {name.removeprefix("a-cold/"): item for name, item in index.items()
                 if name.startswith("a-cold/")}
    if isolated:
        # Only the private operation tape can differ from the published inventory.
        published["native_solves.jsonl"] = seal["files"]["native_solves.jsonl"]
    else:
        P.verify_index(CONTROL_ROOT.parent, {CONTROL_SEAL.name: index[CONTROL_SEAL.name]})
    eq(seal["files"], published, "A seal and indexed file inventory")
    indexed_inventory(control.root, seal["files"])
    trace.append("original_owner_and_build")
    names = ("build/live-binding.json", "build/diagnostic.elf", "owner-claim.json")
    P.verify_index(CONTROL_ROOT.parent, {name: index[name] for name in names})
    binding = read(CONTROL_ROOT.parent / names[0])
    token = binding.pop("token")
    eq(token, "0013-build-sha256:" + digest(O.canonical(binding)), "A build binding digest")
    claim = read(control.root.parent / "owner-claim.json")
    eq(claim, read(CONTROL_ROOT.parent / "owner-claim.json"), "A original owner claim")
    eq([binding["record"]["runner_sha256"], binding["record"]["elf_sha256"],
        binding["registration_sha256"], claim["authority"]["build_token"], binding["candidate"],
        binding["direct_inputs"]],
       [LEGACY_RUNNER_SHA, binary, LEGACY_REG_SHA, token.split(":", 1)[1], BASE,
        read(LEGACY_STAGE / "registration.json")["inputs"]], "A owner, build and registration join")
    debit = CAMP / "ledger" / f"{LEGACY_KEY}.json"
    eq(claim["authority"]["debit"], read(debit), "A original stage debit")
    predebit = read(control.root / "predebit.json")
    eq([predebit["launch_id"], predebit["outer_debit_sha256"], predebit["limit"]],
       [control.launch_id, sha(debit), BUDGETS[ARMS[0]]], "A original exclusive debit")
    eq(sha(control.root / "launch.json"), seal["launch_sha256"], "A sealed launch SHA")
    launch = read(control.root / "launch.json")
    eq(launch["launch_id"], control.launch_id, "A original launch id")
    verify_launch_argv(launch, ARMS[0], control.runner)
    return seal


def before_b_debit(out, data, binary, result, control, trace, *, isolated=False):
    """Run the shared admission path. The caller owns the exclusive predebit."""
    trace.append("control_source")
    if isolated:
        need(control.root != CONTROL_ROOT and control.root.parent.parent == out
             and out.is_relative_to(CAMP / "work"), "private regression control source")
        eq([control.launch_id, control.runner], [CONTROL_ID, LEGACY_RUNNER], "regression A identity")
    else:
        eq([control.root, control.seal, control.launch_id, control.runner],
           [CONTROL.root, CONTROL.seal, CONTROL.launch_id, CONTROL.runner], "registered 0013 control source")
    seal = verify_control_index(control, binary, trace, isolated=isolated)
    if not isolated:
        eq(control.seal_sha, CONTROL_SHA, "registered 0013 control digest")
    trace.append("settle_disk")
    settled = settle_disk(control.root, data, binary, process_exit=read(control.root / "reaped.json")["exit"],
                          witness_source=SOURCE)
    trace.append("control_launch_proof")
    try:
        proof = control_launch_proof(control.root, data)
    except N.BoundaryError as exc:
        field = exc.detail["field"]
        if field.startswith("A PhysX counters") or field == f"{control.root / 'native_solves.jsonl'}/lines":
            exc.detail["source"] = dict(path=str(control.root / "native_solves.jsonl"), line=446)
        raise
    trace.append("four_settlement_fields")
    for field in ("outcome", "actual_222_physics_bounds", "accepted_222_completions", "next_ledger"):
        eq(proof[field], settled[field], f"A independent raw readback/{field}")
    eq(settled, read(control.root / "settlement.json"), "A original disk settlement")
    eq([settled["paired_prefix"]["compared"], len(control_events(control)), settled["all_ack_length"]],
       [532, 532, 533], "A raw event and receipt coverage")
    eq([settled["last_received"]["source"]["byte_index"], settled["last_positive_sources"]["wire"]["byte_index"],
        settled["last_positive"]["event"]],
       [533, 533, "response"], "A final received and positive ACK")
    trace.append("B_identity_and_budget")
    eq([result["experiment_key"], B_ID, result["arms"], result["episodes"], result["arm_predebits"],
        result["updates"], B_LIMITS, REAL_CAP],
       [KEY, "otter-sealed-cold-native-shift-first-step-b-shift-01", [], 0, 0, 0,
        dict(solver=45, command=222, physics=224), 45], "single B identity and unused budget")
    for name in (ARMS[0], ARMS[1], f"{ARMS[1]}-seal.json", "a-cold-before-b.json", CONTROL_SEAL.name):
        need(not (out / name).exists() and not (out / name).is_symlink(), f"already used arm path {name}")
    trace.append("before_exclusive_predebit")
    return dict(proof, historical_control=control_identity(control), sealed_files=len(seal["files"]),
                trace=trace[:], settlement_sha256=sha(control.root / "settlement.json"),
                launch_sha256=seal["launch_sha256"], channel_session=settled["channel_session"],
                counts=settled["counts"], backend=settled["backend_denominators"],
                final_received=settled["last_received"], last_positive=settled["last_positive"],
                last_positive_sources=settled["last_positive_sources"], reap=settled["reap"],
                prefix=settled["paired_prefix"], numerical_221=settled["numerical_221"])


def regression(work, data, binary):
    """Replay four actual admission paths and re-seal two isolated semantic faults."""
    reports = {}
    for case in ("clean", "wrong_count", "missing_line", "wrong_seal"):
        target = work / case
        target.mkdir()
        control = CONTROL
        if case in ("wrong_count", "missing_line"):
            private = target / "control"
            private.mkdir()
            root = private / ARMS[0]
            shutil.copytree(CONTROL.root, root)
            root.chmod(0o700)
            shutil.copyfile(CONTROL.root.parent / "owner-claim.json", private / "owner-claim.json")
            seal = private / CONTROL_SEAL.name
            shutil.copyfile(CONTROL_SEAL, seal)
            raw = N.lines(CONTROL.root / "native_solves.jsonl", 446)
            if case == "wrong_count":
                raw[-1] = O.canonical(dict(N.parse(raw[-1]), event="reserve")) + b"\n"
            else:
                raw.pop()
            modified = b"".join(raw)
            (root / "native_solves.jsonl").unlink()
            (root / "native_solves.jsonl").write_bytes(modified)
            control = SimpleNamespace(**dict(vars(CONTROL), root=root, seal=seal))
        elif case == "wrong_seal":
            control = SimpleNamespace(**dict(vars(CONTROL), seal_sha="0" * 64))

        def exercise(binding, isolated, expected):
            trace = []
            state = initial_result()
            baseline = initial_result()
            before = O.seal_files(target) if any(p.is_file() for p in target.rglob("*")) else {}
            try:
                proof = before_b_debit(target, data, binary, state, binding, trace, isolated=isolated)
            except N.BoundaryError as exc:
                first = D.issue_detail(exc)
                eq(first["field"], expected, f"{case}/first rejected check")
                if case in ("wrong_count", "missing_line"):
                    first.setdefault("source", dict(path=str(binding.root / "native_solves.jsonl"), line=446))
                proof = None
            else:
                eq(expected, None, f"{case}/expected acceptance")
                first = None
            after = O.seal_files(target) if before else list(target.iterdir())
            eq(after, before if before else [], f"{case}/no evidence changes during shared admission")
            eq(trace.count("before_exclusive_predebit"), int(expected is None), f"{case}/predebit sentinel")
            eq(state, baseline, f"{case}/no mutable launch accounting")
            # Paths are relative to the case so the review token survives relocation.
            prefix = str(target) + "/"
            def relative_detail(value):
                if isinstance(value, dict):
                    return {k: relative_detail(v) for k, v in value.items()}
                if isinstance(value, str) and value.startswith(prefix):
                    return value.removeprefix(prefix)
                return value
            return dict(trace=trace, first_difference=relative_detail(first), clean_control_proof=proof,
                        predebit_sentinel_hits=trace.count("before_exclusive_predebit"),
                        predebits=0, launches=0, real_calls=0, physics=0, updates=0)

        expected = None if case == "clean" else (str(CONTROL_SEAL) if case == "wrong_seal"
                                                  else f"{control.root / 'native_solves.jsonl'}/bytes")
        reports[case] = exercise(control, case in ("wrong_count", "missing_line"), expected)
        if case in ("wrong_count", "missing_line"):
            sealed = read(CONTROL_SEAL)
            sealed["files"]["native_solves.jsonl"] = dict(bytes=len(modified), sha256=digest(modified))
            independently_serialized = O.canonical(sealed) + b"\n"
            resealed = target / "isolated"
            resealed.mkdir()
            inner_root, inner_seal = resealed / ARMS[0], resealed / CONTROL_SEAL.name
            shutil.copytree(control.root, inner_root)
            shutil.copyfile(control.root.parent / "owner-claim.json", resealed / "owner-claim.json")
            inner_seal.write_bytes(independently_serialized)
            sealed_control = SimpleNamespace(**dict(vars(control), root=inner_root, seal=inner_seal,
                                                    seal_sha=digest(independently_serialized)))
            inner_field = "A PhysX counters/reserve" if case == "wrong_count" else f"{inner_root / 'native_solves.jsonl'}/lines"
            inner = exercise(sealed_control, True, inner_field)
            eq(inner["trace"][-1], "control_launch_proof", f"{case}/inner semantic check")
            observed = {"reserve": 224, "complete": 222} if case == "wrong_count" else 445
            key = "observed_counts" if case == "wrong_count" else "observed"
            eq(inner["first_difference"][key], observed, f"{case}/inner observed value")
            reports[case]["isolated_semantic_replay"] = dict(inner, independent_seal_sha256=sealed_control.seal_sha)
        save(target / "report.json", reports[case])
    return reports


def launch(out, data, python, end, build_info, production, rng, references, result):
    """Charge and run exactly one B, then reap and seal its actual output."""
    began = time.monotonic()
    deadline = min(end, began + 540)
    name = ARMS[1]
    arm = out / name
    repo, source, control = data.repo, data.source, data.control
    elf, record, libs = build_info
    prior_seal = control.seal_sha
    trace = result["predebit_trace"] = []
    proof = before_b_debit(out, data, record["elf_sha256"], result, control, trace)
    save(out / "a-cold-before-b.json", dict(proof, verified_at_hkt=O.now()))
    result["historical_A"] = proof
    # The retained worker expects a local seal receipt. Its referenced raw tree stays in 0013.
    P.durable(out / CONTROL_SEAL.name, control.seal.read_bytes())
    F.arm_time_left(deadline)
    arm.mkdir(mode=0o700)  # Exclusive and permanent even if predebit persistence fails.
    O.LIMITS = BUDGETS[name]
    state = dict(arm=name, launch_id=B_ID, spawned=False, exit=None,
                 cap=BUDGETS[name], backend_cap=REAL_CAP, outcome=INCOMPLETE)
    result["arms"].append(state)
    debit = CAMP / "ledger" / f"{KEY}.json"
    save(arm / "predebit.json", dict(launch_id=state["launch_id"], limit=BUDGETS[name],
         backend_entry_cap=REAL_CAP, outer_debit_sha256=sha(debit), earlier_arm_seal=prior_seal,
         control_proof_sha256=sha(out / "a-cold-before-b.json"), start_monotonic_s=began, deadline_monotonic_s=deadline, time_hkt=O.now()))
    result["arm_predebits"] = 1
    files = {str(path): sha(path) for path in libs}
    files[str(elf)] = record["elf_sha256"]
    config = dict(**launch_config(arm, repo, python, deadline, prior_seal),
                  **{key: source[key] for key in ("trajectory", "table_config", "initial_template",
                                                 "model", "approach_settings")},
                  executable=str(elf), native_files=files, libraries=list(map(str, libs)),
                  git_sha=BASE, isaac_wrench_sources=record["isaac_wrench_sources"],
                  historical_control=control_identity(control))
    gate = proc = fault = None

    def charged(process):
        nonlocal proc
        proc = process
        state["spawned"] = True
        result["episodes"] += 1

    try:
        with ExitStack() as stack:
            env = dict(os.environ, LANDING_V2_WORKER="1", PAIR_ARM=name)
            for flag in ("OTTER_ZERO_EFFECT_FIXTURE", "OTTER_ENTRY_SELFTEST"):
                env.pop(flag, None)
            proc, channel = start_peer(stack, arm, config, env, charged)
            decisions = stack.enter_context((arm / "parent-decisions.jsonl").open("xb"))
            audit_source = dict(source, executable=str(elf), files={**source["files"], str(elf): sha(elf)})
            audit = P.ArmEvidence(arm, production, audit_source, rng, stack)
            gate = Gate(arm, channel, deadline, audit, {"right": references}, data.archives["right"],
                        data.refs, data.original, elf, record, libs, C.load_model(source),
                        control.root, source, control=control)
            channel.sendall(b"A")
            gate.run(decisions)
            proc.wait(timeout=F.arm_time_left(deadline))
    except (TimeoutError, subprocess.TimeoutExpired) as exc:
        fault = exc
        save(arm / "wall-stop.json", dict(detail=str(exc), deadline=deadline, time_hkt=O.now()))
    except Exception as exc:
        fault = exc
        save(arm / "parent-error.json", dict(detail=D.issue_detail(exc), traceback=traceback.format_exc()))
    finally:
        if proc is not None:
            state["exit"] = proc.returncode
            try:
                kit_log = O.kit_log_path(arm / "kit.log", python)
                P.durable(arm / "kit-internal.log", kit_log.read_bytes())
            except (OSError, ValueError) as exc:
                state["kit_internal_log_error"] = str(exc)
        state["isaac_bootstrap_entered"] = (arm / "isaac-entry.json").is_file()
        state["elapsed_s"] = time.monotonic() - began
        reaped_receipt(arm, proc)
        evidence = settle_launch_exit(arm, data, record["elf_sha256"], process_exit=state["exit"], witness_source=SOURCE)
        try:
            evidence_plot(arm)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            save(arm / "plot-error.json", D.issue_detail(exc))
            fault = fault or exc
        state.update(outcome=evidence["outcome"], accepted_222=evidence["accepted_222_completions"],
                     evidence_unavailable=evidence["evidence_unavailable"],
                     actual_222_physics_bounds=(evidence["actual_222_physics_bounds"] if state["spawned"] else [0, 0]),
                     tail_ack=evidence["raw_ack_bytes"], last_received=evidence.get("last_received"),
                     next_ledger=evidence["next_ledger"],
                     first_difference=evidence["first_difference"], last_positive=evidence["last_positive"],
                     last_positive_sources=evidence.get("last_positive_sources"),
                     worker_status=evidence["worker_status"], numerical_221=evidence.get("numerical_221"),
                     natural_stop_222=evidence.get("natural_stop_222"),
                     operation_bounds=evidence.get("operation_bounds"), backend=evidence.get("backend_denominators"),
                     settlement_sha256=sha(arm / "settlement.json"))
        state["counts"], state["count_gaps"] = evidence["counts"], evidence["ledger_gaps"]
        save(arm / "exit.json", state)
        state["seal_sha256"] = F.seal(arm, state)
    if fault is not None and not isinstance(fault, (TimeoutError, subprocess.TimeoutExpired)):
        if ((arm / "plot-error.json").exists() or not state["spawned"]
                or (evidence.get("first_difference") or {}).get("field") == "settlement/missing_terminal_proof"
                or isinstance(fault, OSError)):
            raise fault
    if gate and isinstance(gate.first_failure, OSError) and not isinstance(gate.first_failure, FileNotFoundError):
        raise gate.first_failure
    if state["exit"] not in (None, 0) and evidence["outcome"] == INCOMPLETE and not fault:
        raise RuntimeError(f"{name} worker exited {state['exit']}; see sealed arm evidence")
    return state


def native_bootstrap(launch_record, arm, repo, fd, identity):
    """Enter the unchanged Isaac bootstrap with an exclusive launch receipt."""
    import _runtime

    eq(launch_record["git_sha"], BASE, "worker candidate identity")
    original = _runtime.bootstrap

    def entered(*args, **kwargs):
        save(arm / "isaac-entry.json", dict(process=identity, time_hkt=O.now(), monotonic_ns=time.monotonic_ns(),
             launch_id=launch_record["launch_id"], reserved_limits=launch_record["limits"],
             reset_seed=62210, git_sha=BASE, interpreter_sha256=sha(sys.executable)))
        return original(*args, **kwargs)

    with patch.object(_runtime, "bootstrap", entered):
        ORIGINAL_NATIVE(launch_record, arm, repo, fd, identity)


ORIGINAL_NATIVE = C.native_worker


def worker_entry(file, fd):
    """Authenticate the charged process handshake before choosing its bootstrap."""
    arm = file.parent
    case = os.environ.get("OTTER_ZERO_EFFECT_FIXTURE")
    expected = expected_owner_argv(fixture=False)
    need(case is None and arm.name == ARMS[1] and arm.parent == STAGE / "output"
         and SCRIPT.parent.parent == STAGE, "native entry requires frozen T3 B output")
    try:
        launch = read(file)
        launch_sha = sha(file)
        claim = read(arm.parent / "owner-claim.json")
        owner, worker = (O.process_identity(pid) for pid in (os.getppid(), os.getpid()))
        with socket.socket(fileno=os.dup(fd)) as channel:
            peer = struct.unpack("3i", channel.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
            ready = dict(
                expected_argv=dict(owner=expected, worker=launch["argv"]), owner=owner, worker=worker,
                launch_sha256=launch_sha, session=launch["channel_session"], peer_credentials=list(peer),
                monotonic_ns=time.monotonic_ns(),
            )
            save(arm / "peer-ready.json", ready)
            eq(launch_sha, os.environ["FIRST_COMMAND_LAUNCH_SHA"], "peer/worker launch digest")
            eq(owner, claim["process"], "peer/worker owner claim")
            compare_peer_ready(launch, launch_sha, ready, owner, worker, expected)
            eq(peer, (owner["pid"], os.getuid(), os.getgid()), "peer/worker socket owner")
            eq(claim["authority"]["debit"], read(CAMP / "ledger" / f"{KEY}.json"), "native T3 debit")
            eq(launch["historical_control"], control_identity(CONTROL), "native B control identity")
            O.checked_hash(CONTROL.seal, CONTROL.seal_sha)
            proof_path = arm.parent / "a-cold-before-b.json"
            proof = read(proof_path)
            eq(proof["historical_control"], launch["historical_control"], "native B control proof")
            debit = read(arm / "predebit.json")
            eq([debit["launch_id"], debit["earlier_arm_seal"], debit["control_proof_sha256"],
                debit["outer_debit_sha256"], debit["limit"], debit["backend_entry_cap"]],
               [B_ID, CONTROL_SHA, sha(proof_path), sha(CAMP / "ledger" / f"{KEY}.json"), B_LIMITS, REAL_CAP],
               "native B exclusive debit")
            channel.settimeout(F.arm_time_left(launch["deadline"]))
            channel.sendall(b"R")
        with patch.object(P, "NativeCallbacks", LiveCallbacks), patch.object(C, "native_worker", native_bootstrap), \
                patch.object(O, "owner_argv", lambda _path: expected), \
                patch.object(P, "TerminalPhysics", BoundTerminalPhysics):
            P.worker(file, fd)
    except Exception as exc:
        save(arm / "worker-error.json", dict(error_type=type(exc).__name__, detail=D.issue_detail(exc),
             traceback=traceback.format_exc(), time_hkt=O.now()))
        raise


FIXTURE_SOURCE = "typed_sdk_fixture"
FROZEN_FIXTURES = STAGE.with_name("0009") / "output"


def frozen_fixture_sources():
    """Verify the published paths, sizes and hashes for both original arms."""
    index = read(FROZEN_FIXTURES.parent / "outputs.json")
    sources = {}
    for case, arm, count in (("clean_A", ARMS[0], 26), ("clean_B", ARMS[1], 37)):
        relative = f"raw/{case}/{arm}"
        expected = {key.removeprefix(relative + "/"): item for key, item in index.items()
                    if key.startswith(relative + "/")}
        eq(len(expected), count, f"0009/{case} file count")
        path = FROZEN_FIXTURES / relative
        P.verify_index(path, expected)
        sources[case] = fixture_inventory(path)
        eq(sources[case]["files"], expected, f"0009/{case} exact files")
    return sources


def archived_control(path, data):
    """Recheck the control fixture using its original receipt schema."""
    binary = data.source["files"][data.source["executable"]]
    replay = (P.SIX / "output/0006-A-cold/45/read.bin").read_bytes()
    report = D.empty_settlement(path)
    D.settle_disk(path, binary, stage_validator(data), replay, report)
    eq((report["outcome"], report["raw_ack_bytes"], report["first_difference"],
        report["accepted_222_completions"], report["next_reservations_executed"]),
       ("CONTROL_REPRODUCED", "YY", None, 0, 0), "0009 clean A raw control")
    return report


def fixture_inventory(path):
    """Hash every raw fixture artifact, including its process receipts."""
    manifest = D.raw_manifest(path)
    manifest["files"].pop("settlement.json", None)
    return manifest


FIXTURE_EDITS = {
    "missing_solver": ("before_reserve", "solvers.jsonl", 45, None, None),
    "early_observed": ("before_reserve", "physics-deadline-denial.json", 1, "observed_ns", None),
    "before_reserve_command_limit": ("before_reserve", "commands.jsonl", 222, "limit", 221),
    "after_reserve_command_limit": ("after_reserve", "commands.jsonl", 222, "limit", 221),
    "early_observed_native_dt": ("early_observed", "native_solves.jsonl", 1, "dt", 0.02),
    "clean_B_early_entered": ("clean_B", "physics-pre.json", 1, "entered_ns", None),
    "clean_B_missing_next_ack": ("clean_B", "ack-wire.bin", None, None, None),
    "clean_B_both_faults": ("clean_B_early_entered", "ack-wire.bin", None, None, None),
    "clean_B_early_reap": ("clean_B", "reaped.json", 1, "monotonic_ns", None),
    "before_reserve_missing_prefix": ("before_reserve", "replay/prefix.jsonl", 222, None, None),
    "clean_B_missing_sdk_return_and_next_ack": ("clean_B_missing_next_ack", "sdk-native-return.json", None, None, None),
}


def fixture_edit(raw, line, key, value):
    """Change one canonical row or remove the final negative ACK byte."""
    if line is None:
        eq(raw[-8:], b"YYYYYYYN", "clean B ACK suffix")
        return raw[:-1]
    rows = raw.splitlines(keepends=True)
    index = line - 1
    if key is None:
        eq(len(rows), line, "row deletion source")
        del rows[index]
    else:
        record = N.parse(rows[index])
        eq(rows[index], O.canonical(record) + b"\n", "canonical fixture row")
        need(key in record, "fixture edit field exists")
        if key == "observed_ns":
            value = record["deadline_ns"] - 1
        elif key == "entered_ns":
            value = record["sdk_return_ns"] - 1
        rows[index] = O.canonical(dict(record, **{key: value})) + b"\n"
    return b"".join(rows)


def fixture_change(base, name, line, key, value):
    """Derive a mutation using only the specified mother's raw receipts."""
    if name == "sdk-native-return.json":
        return None
    if name == "reaped.json":
        value = read(base / "physics-pre.json")["entered_ns"] - 1
    return fixture_edit((base / name).read_bytes(), line, key, value)


LEDGER_CONTRADICTION = "ENDPOINT_OR_LEDGER_CONTRADICTION"
FIXTURE_EXPECTED = {
    "before_reserve": (75, "SHIFT_EXECUTION_INCOMPLETE", "YYYYYY", "physics_apply", [223, 223], [0, 0], [0, 0, 0]),
    "missing_solver": (75, INCOMPLETE, "YYYYYY", "physics_apply", [223, 223], [0, 0], [0, 0, None]),
    "early_observed": (75, D.CONTRADICTION, "YYYYYY", "physics_apply", [223, 223], [0, 0], [0, 0, None]),
    "after_reserve": (75, "SHIFT_EXECUTION_INCOMPLETE", "YYYYYY", "physics_apply", [224, 223], [0, 0], [0, 0, 0]),
    "clean_B": (0, "FIRST_NATIVE_COMMAND_COMPLETED", "YYYYYYYN", "boundary", [224, 224], [1, 1], [1, 0, 0]),
    "before_reserve_command_limit": (75, LEDGER_CONTRADICTION, "YYYYYY", "physics_apply", [223, 223], [0, 0], [0, 0, None]),
    "after_reserve_command_limit": (75, LEDGER_CONTRADICTION, "YYYYYY", "physics_apply", [224, 223], [0, 0], [0, 0, None]),
    "early_observed_native_dt": (75, LEDGER_CONTRADICTION, "YYYYYY", "physics_apply", [223, 223], [0, 0], [0, 0, None]),
    "clean_B_early_entered": (0, D.CONTRADICTION, "YYYYYYYN", "boundary", [224, 224], [1, 1], [1, 0, None]),
    "clean_B_missing_next_ack": (0, INCOMPLETE, "YYYYYYY", "boundary", [224, 224], [1, 1], [1, 0, None]),
    "clean_B_both_faults": (0, D.CONTRADICTION, "YYYYYYY", "boundary", [224, 224], [1, 1], [1, 0, None]),
    "clean_B_early_reap": (0, D.CONTRADICTION, "YYYYYYYN", "boundary", [224, 224], [1, 1], [1, 0, None]),
    "before_reserve_missing_prefix": (75, INCOMPLETE, "YYYYYY", "physics_apply", [223, 223], [0, 0], [0, 0, None]),
    "clean_B_missing_sdk_return_and_next_ack": (0, INCOMPLETE, "YYYYYYY", "boundary", [224, 224], [1, 1], [1, 0, None]),
}


def verify_fixtures(path, data, output):
    """Recompute all fixed contrasts directly from the retained fixture bytes."""
    O.checked_hash(path / "manifest.json", FIXTURE_MANIFEST_SHA)
    manifest = read(path / "manifest.json")
    eq([manifest[k] for k in ("stage", "runner_sha256", "registration_sha256", "witness_source")],
       [LEGACY_STAGE.name, LEGACY_RUNNER_SHA, LEGACY_REG_SHA, FIXTURE_SOURCE], "fixture binding")
    eq([manifest[k] for k in ("formal_launches", "formal_physics_completions", "formal_real_calls",
                              "formal_native_222", "training_contributions", "episodes", "updates")],
       [0] * 7, "zero formal effects")
    eq(manifest["source_index_sha256"], FROZEN["0009/outputs.json"], "fixture source index")
    for case, arm in zip(("clean_A", "clean_B"), ARMS):
        observed = fixture_inventory(path / "source" / case / arm)
        eq(observed, manifest["source_inventory"][case], f"{case}/retained source bytes")
        eq(observed, data.fixture_sources[case], f"{case}/published source bytes")
    eq(archived_control(path / "source/clean_A" / ARMS[0], data),
       read(path / "archived-control.json"), "0009 clean A readback")
    results = {}
    eq(sorted(manifest["transformations"]), sorted(FIXTURE_EDITS), "fixture edit set")
    for label, (base, name, line, key, value) in FIXTURE_EDITS.items():
        change = manifest["transformations"][label]
        eq((change["base_case"], change["changed_file"]), (base, name), f"{label}/single changed file")
        left, right = (manifest["cases"][case] for case in (base, label))
        left_files, right_files = (item["files"] for item in (left, right))
        eq(left["directories"], right["directories"], f"{label}/directory identity")
        eq(sorted(file for file in left_files.keys() | right_files.keys()
                  if left_files.get(file) != right_files.get(file)), [name], f"{label}/one raw edit")
        eq((change["original_file"], change["modified_file"]), (left_files[name], right_files.get(name)),
           f"{label}/edit hashes")
        eq([change["base_manifest_sha256"], change["derived_manifest_sha256"]],
           [digest(O.canonical(item)) for item in (left, right)], f"{label}/tree digests")
        target = path / label / ARMS[1] / name
        observed = target.read_bytes() if target.exists() else None
        eq(observed, fixture_change(path / base / ARMS[1], name, line, key, value), f"{label}/exact edit bytes")
    eq(sorted(manifest["cases"]), sorted(FIXTURE_EXPECTED), "fixed fixture set")
    for case, expected in FIXTURE_EXPECTED.items():
        arm = path / case / ARMS[1]
        eq(fixture_inventory(arm), manifest["cases"][case], f"{case}/fixture bytes")
        code = read(arm / "reaped.json")["exit"]
        report = settle_disk(arm, data, manifest["binary"], process_exit=code, witness_source=FIXTURE_SOURCE, fixture=True)
        eq(manifest["settlements"][case],
           dict(launch=sha(arm / "settlement.json"), disk=sha(arm.parent / "disk-settlement.json")),
           f"{case}/derived settlement hashes")
        eq(report, read(arm / "settlement.json"), f"{case}/launch exit readback")
        eq(report, read(arm.parent / "disk-settlement.json"), f"{case}/disk readback")
        eq((code, report["outcome"], report["raw_ack_bytes"], report["last_positive"]["event"],
            [report["counts"][key] for key in ("physics_reserved", "physics_completed")],
            report["actual_222_physics_bounds"], report["next_ledger"]), expected, f"{case}/fixed control")
        eq(report["accepted_222_completions"], 0, f"{case}/zero native credit")
        eq(report.get("fixture_endpoint_completions", 0), int(case == "clean_B"), f"{case}/typed endpoint credit")
        eq(report["verified_boundary_ack"], "Y" if case.startswith("clean_B") else None, f"{case}/boundary receipt")
        eq(report["evidence_unavailable"], expected[1] == INCOMPLETE, f"{case}/availability")
        eq((arm / "isaac-entry.json").exists(), False, f"{case}/no Isaac entry")
        eq((arm / "backend.jsonl").exists(), False, f"{case}/no backend")
        expected_index = 538 if case.startswith("clean_B") else 537
        eq(report["last_positive_sources"]["wire"]["byte_index"], expected_index, f"{case}/last Y byte")
        size = len(F.KEYS) - 1 + len(expected[2])
        eq(report["last_received"], dict(byte=expected[2][-1], source=dict(path="ack-wire.bin", byte_index=size)),
           f"{case}/actual receipt")
        diff = report["first_difference"]
        if case == "missing_solver":
            eq([diff["field"], diff["observed"]["short_counters"]["solver_reserved"]],
               ["solvers.jsonl:45", dict(readable=44, lower=45)], "first missing solver line")
        if case == "early_observed":
            eq([diff["field"], diff["overrun_ns"]], ["224/denial/observed_ns>=deadline_ns", -1], "early denial edge")
        if case.endswith("_command_limit"):
            eq((diff["field"], diff["source"]["path"], diff["source"]["line"]),
               ("operations/commands.jsonl:222", "commands.jsonl", 222), f"{case}/command first difference")
            eq((diff["expected"]["limit"], diff["observed"]["count"], diff["observed"]["limit"]),
               (222, 222, 221), f"{case}/command over limit")
        if case == "early_observed_native_dt":
            eq((diff["field"], diff["source"]["path"], diff["source"]["line"]),
               ("native_solves.jsonl:1", "native_solves.jsonl", 1), "initial native dt first difference")
            eq((diff["expected"]["dt"], diff["observed"]["dt"]), (O.NATIVE_DT, 0.02), "initial dt mismatch")
            eq(report["timing_issue"]["overrun_ns"], -1, "later clock fault retained")
        if case == "before_reserve":
            eq(diff["overrun_ns"], 44_145_022_131, "original deadline offset")
        if case == "clean_B":
            eq(report["fixture_endpoint_completions"], 1, "clean typed endpoint")
        if case in ("clean_B_early_entered", "clean_B_both_faults"):
            eq((diff["field"], diff["overrun_ns"]), ("224/sdk_return/entered", -1), f"{case}/first clock edge")
            eq(report["timing_issue"], diff, f"{case}/clock issue retained")
        if case in ("clean_B_missing_next_ack", "clean_B_both_faults", "clean_B_missing_sdk_return_and_next_ack"):
            receipt = report["receipt_issue"]
            eq((receipt["field"], receipt["event"]["line"], receipt["source"]),
               ("ack/raw_bytes", 539, dict(path="ack-wire.bin", byte_index=539)), f"{case}/missing next ACK")
            eq(report["last_positive_sources"]["event"]["line"], 538, f"{case}/last verified event")
            eq(report["receipt_chain_complete"], False, f"{case}/incomplete receipt chain")
            if case == "clean_B_missing_next_ack":
                eq(diff, receipt, f"{case}/first receipt issue")
                need(any(edge["field"] == "222/physics_completed/boundary_decision" and edge["satisfied"]
                         for edge in report["timing"]["edges"]), f"{case}/verified boundary clock")
        if case == "clean_B_early_reap":
            eq((diff["field"], diff["overrun_ns"]), ("reaped.json/physics-pre.json/entered_ns", -1), case)
            edges = diff["edges"]
            need(any(edge["field"] == "reaped.json/physics-post.json/completed_ns"
                     and edge["difference_ns"] < 0 for edge in edges), f"{case}/post edge")
            need(any(edge["field"] == "reaped.json/last_ack/received_ns" and edge["source"]["byte"] == "N"
                     and edge["difference_ns"] < 0 for edge in edges), f"{case}/N edge")
        if case == "before_reserve_missing_prefix":
            eq((diff["field"], diff["expected"]["minimum_rows"], diff["observed"]["readable_rows"]),
               ("replay/prefix.jsonl:222", 222, 221), case)
        if case == "clean_B_missing_sdk_return_and_next_ack":
            eq(diff["field"], "sdk-native-return.json", case)
        if output is not None:
            target = output / case / ARMS[1]
            target.parent.mkdir()
            shutil.copytree(arm, target)
            (target / "settlement.json").unlink()
            launched = settle_launch_exit(target, data, manifest["binary"], process_exit=code,
                                          witness_source=FIXTURE_SOURCE, fixture=True)
            eq(launched, report, f"{case}/candidate launch exit")
            eq(read(target / "settlement.json"), report, f"{case}/candidate launch exit disk")
            save(target.parent / "disk-settlement.json", report)
            eq(sha(target / "settlement.json"), sha(target.parent / "disk-settlement.json"),
               f"{case}/candidate identical persisted verdict")
        results[case] = {key: report[key] for key in
                         ("outcome", "raw_ack_bytes", "last_received", "last_positive", "last_positive_sources",
                          "first_difference", "receipt_issue", "timing_issue", "accepted_222_completions",
                          "actual_222_physics_bounds", "next_ledger", "operation_bounds", "evidence_unavailable")}
        results[case].update(exit=code, physics=[report["counts"][key] for key in
                                               ("physics_reserved", "physics_completed")])
    return results


def initial_result():
    return dict(experiment_key=KEY, goal=GOAL, git_sha=BASE, outcome="ADMISSION_BLOCKED",
                episodes=0, updates=0, arm_predebits=0, scored_episodes=0, legal_pairs=0,
                wait_value_samples=0, commit_legal=None, wait_legal=None, arms=[])


def fixture_root():
    return LEGACY_STAGE / "output/preparation/fixed-fixtures"


def preparation_dir():
    """Keep the review files for this runner revision alongside earlier preparations."""
    return CAMP / "work" / f"preparation-{STAGE.name}-{sha(SCRIPT)}"


def read_build(out, data):
    """Verify the admitted build and its current files without executing it."""
    binding = read(out / "build/live-binding.json")
    token = binding.pop("token")
    eq(token, "0014-build-sha256:" + digest(O.canonical(binding)), "B build binding")
    eq(binding["runtime_assets"], data.assets, "sealed runtime asset content")
    eq([binding["record"]["runner_sha256"], binding["record"]["elf_sha256"],
        binding["registration_sha256"], binding["direct_inputs"], binding["historical_control"],
        binding["launch_id"], binding["per_arm"]],
       [sha(SCRIPT), ELF_SHA, REG_SHA, data.reg["inputs"], control_identity(data.control),
        B_ID, {ARMS[1]: B_LIMITS}], "B build identities")
    O.checked_hash(out / "build/diagnostic.elf", ELF_SHA)
    return token.split(":", 1)[1]


def verify_seals(out, data):
    """Discover B directly and settle the historical control and B independently."""
    token = read_build(out, data)
    owner = read(out / "owner-claim.json")
    eq(owner["authority"]["build_token"], token, "B admitted build")
    verify_asset_receipt(read(out / "build/asset-receipt.json"), data,
                         owner["authority"]["isolation"]["namespaces"]["net"])
    seal = verify_control_index(data.control, ELF_SHA, [])
    replay = settle_disk(data.control.root, data, ELF_SHA,
                         process_exit=read(data.control.root / "reaped.json")["exit"], witness_source=SOURCE)
    eq(replay, read(data.control.root / "settlement.json"), "A original disk settlement")
    proof = read(out / "a-cold-before-b.json")
    eq([proof["historical_control"], proof["launch_sha256"], proof["settlement_sha256"]],
       [control_identity(data.control), seal["launch_sha256"], sha(data.control.root / "settlement.json")],
       "B predebit proof of A")
    for name, value in control_launch_proof(data.control.root, data).items():
        eq(proof[name], value, f"B recorded A proof/{name}")
    arm = out / ARMS[1]
    need(arm.is_dir(), "sealed B arm directory missing")
    sealed = read(out / f"{ARMS[1]}-seal.json")
    indexed_inventory(arm, sealed["files"])
    eq(sealed["launch_sha256"], sha(arm / "launch.json"), "B sealed launch SHA")
    eq(read(arm / "launch.json")["historical_control"], control_identity(data.control), "sealed B control")
    code = read(arm / "exit.json")["exit"]
    settled = settle_disk(arm, data, ELF_SHA, process_exit=code, witness_source=SOURCE)
    eq(settled["outcome"], sealed["outcome"], "B sealed outcome")
    eq(settled, read(arm / "settlement.json"), "B disk settlement")
    return dict(historical_A=replay, arms=[settled], verified_launches=1,
                isaac_launches=0, real_backend_calls=0)


def review_binding(data, token, regressions, fixtures):
    """Canonical payload independently checked and named in T3's admission."""
    return dict(runner_sha256=sha(SCRIPT), registration_sha256=REG_SHA, build_token=token,
                fixture_manifest_sha256=FIXTURE_MANIFEST_SHA,
                candidate_tree=C.git(data.repo, "rev-parse", "HEAD^{tree}").decode().strip(),
                independent_elf_sha256=ELF_SHA, launch_id=B_ID, per_arm=B_LIMITS, real_entry_cap=REAL_CAP,
                stage_wall_seconds=900, arm_wall_seconds=540,
                historical_control=control_identity(data.control), admission_regressions=regressions,
                cases=fixtures)


def check_entry_budget(elf, scratch):
    """Probe the wrapper cap through its no-forwarding self-test."""
    test = subprocess.run([elf], cwd=scratch, env={**N.ENV, "OTTER_ENTRY_SELFTEST": "1"},
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True, timeout=5)
    eq(test.stdout.strip(), b"47 wrapper probes, 45 charged, 2 over-cap, 0 forwarded", "native cap check")
    eq((scratch / "backend.jsonl").exists(), False, "cap check never opened a native capsule")
    entries = list(S.rows(scratch / "entry-selftest.jsonl"))
    eq([r["event"] for r in entries], ["wrapper_arrival", "forward_denied"] * 47,
       "all probes denied forwarding")
    eq([(r["attempt"], r["entries_total"], r["charged"]) for r in entries[::2]],
       [(i, min(i, REAL_CAP), i <= REAL_CAP) for i in range(1, REAL_CAP + 3)], "entry cap counters")
    return test.stdout.decode().strip()


def prepare_software(out, data, elf, token, scratch):
    """Keep zero-effect admission traces and recompute the 14 sealed fixture verdicts."""
    cap = check_entry_budget(elf, scratch)
    admission, cases = (out / "admission-regressions", out / "fixture-readback")
    admission.mkdir()
    cases.mkdir()
    regressions = regression(admission, data, ELF_SHA)
    fixtures = verify_fixtures(fixture_root(), data, cases)
    binding = review_binding(data, token, regressions, fixtures)
    save(out / "review-fields.json", binding)
    save(out / "software-checks.json", dict(cap=cap, cases=len(fixtures), admission_cases=len(regressions),
         formal_launches=0, formal_physics_completions=0, formal_real_calls=0, episodes=0, updates=0))
    print(f"0014-build-sha256:{token}\n0014-fixture-sha256:{FIXTURE_MANIFEST_SHA}\n"
          f"0014-review-sha256:{sha(out / 'review-fields.json')}", flush=True)


def reviewed_preparation(out, auth, token, data):
    """Require the independent admission and verify the prepared bytes it identifies."""
    prepared = preparation_dir()
    eq(token, auth["build_token"], "independently reviewed diagnostic build")
    eq(read_build(out, data), token, "live ELF and binding")
    eq(read(out / "build/asset-receipt.json"), data.asset_receipt, "live asset receipt readback")
    verify_asset_receipt(data.asset_receipt, data, auth["isolation"]["namespaces"]["net"])
    eq(auth["fixture_token"], FIXTURE_MANIFEST_SHA, "independently reviewed fixed manifest")
    eq(read_build(prepared, data), token, "prepared ELF and binding")
    prepared_assets = read(prepared / "build/asset-receipt.json")
    verify_asset_receipt(prepared_assets, data, prepared_assets["network_namespace"])
    check = prepared / "review-fields.json"
    O.checked_hash(check, auth["review_token"])
    regressions = read(check)["admission_regressions"]
    eq(sorted(regressions), ["clean", "missing_line", "wrong_count", "wrong_seal"], "admission regression set")
    for case, report in regressions.items():
        eq(report, read(prepared / "admission-regressions" / case / "report.json"), f"{case}/reviewed trace")
        eq([report[k] for k in ("predebits", "launches", "real_calls", "physics", "updates",
                               "predebit_sentinel_hits")], [0] * 5 + [int(case == "clean")],
           f"{case}/reviewed effect counts")
    fixtures = verify_fixtures(fixture_root(), data, None)
    binding = review_binding(data, token, regressions, fixtures)
    eq(binding, read(check), "independent review fields")
    save(out / "software-admission.json", dict(**binding, independent_review_sha256=auth["review_token"]))


def run_b(out, data, python, elf, record, end, result):
    """Create only the read-only audit helpers before the one charged B launch."""
    eq(len(F.KEYS), 532, "frozen prefix grid")
    reference = P.FIVE / "output/right/events.jsonl"
    references = [N.parse(row) for row in N.lines(reference, len(F.KEYS))]
    O.source_paths(data.repo)
    production = F.production_sources(data.repo)
    with O.rng_checker(python, F.RNG_CONTRACT) as rng:
        save(out / "torch-cpu-backend.json", rng.identity)
        O.host_receipt(out, python, data.source)
        assets, receipt = probe_assets(python)
        eq(assets, data.assets, "predebit runtime asset content")
        eq(receipt, data.asset_receipt, "predebit runtime asset receipt")
        save(out / "offline-assets.json", dict(**assets, **receipt))
        with (out / "rng-roundtrips.jsonl").open("xb") as log:
            rng.audit = log
            return launch(out, data, python, end, (elf, record, data.libs), production, rng, references, result)


def main():
    args = sys.argv[1:]
    check = args == ["--check"]
    verify = args in (["--verify"], ["--verify-fixtures"])
    need(check or verify or not args, "stage arguments")
    end = time.monotonic() + 890
    N.END = end
    os.environ["GIT_OPTIONAL_LOCKS"] = "0"
    repo = Path(os.environ["RL_REPO"]).resolve(strict=True)
    out = Path(os.environ["RL_OUT"]).resolve(strict=True)
    contract = Path(os.environ["RL_CONTRACT"]).resolve(strict=True)
    python = launch_python()
    eq(Path(os.environ["RL_STAGE"]).resolve(strict=True), STAGE, "stage directory")
    if check:
        need(out.is_relative_to(CAMP / "work") and out != CAMP / "work", "private preparation output directory")
    elif not verify:
        eq(out, STAGE / "output", "formal T3 output directory")
    result = initial_result()
    result.update(started_hkt=O.now(), historical_A=control_identity(CONTROL),
                  launch_id=B_ID, accepted_222=0, actual_222_physics_bounds=[0, 0], next_ledger=[0, 0, 0],
                  denominators=dict(requests=[0, 45], real_calls=[0, 45], commands=[0, 222],
                                    physics_reserved=[0, 224], physics_completed=[0, 224]))

    def timed_out(_sig, _frame):
        raise TimeoutError("stage elapsed deadline")

    try:
        if not (check or verify):
            signal.signal(signal.SIGALRM, timed_out)
            signal.signal(signal.SIGTERM, timed_out)
            P.arm_wall_timer(end)
        reg = registration(contract)
        auth = authority(reg, repo, out, contract) if not (check or verify) else None
        data = preflight(repo, contract, python)
        if verify:
            evidence = (verify_fixtures(fixture_root(), data, None) if args == ["--verify-fixtures"]
                        else verify_seals(out, data))
            print(json.dumps(evidence, ensure_ascii=False), flush=True)
            return 0
        check_kit_config(data, python, live=not check)
        with tempfile.TemporaryDirectory(prefix="otter0014-", dir="/tmp") as temporary:
            scratch = Path(temporary)
            build_dir = out / "build"
            build_dir.mkdir()
            elf, token, record = build(data, scratch, build_dir, python)
            if check:
                prepare_software(out, data, elf, token, scratch)
                return 0
            reviewed_preparation(out, auth, token, data)
            save(out / "owner-claim.json", dict(authority=auth, process=O.process_identity(os.getpid()),
                 max_launches=1, arms={ARMS[1]: B_LIMITS}, launch_id=B_ID, time_hkt=O.now()))
            save(out / "provenance.json", dict(registration_sha256=REG_SHA, candidate=BASE,
                 runner_sha256=sha(SCRIPT), diagnostic_elf_sha256=sha(elf), command=O.owner_argv(SCRIPT),
                 historian=dict(path=str(HISTORY), sha256=HISTORY_SHA), native_archive=str(data.archive),
                 native_registration_sha256=data.native_registration_sha256,
                 native_operation_sha256=data.native_operations, numerical_prior=data.numerical_prior,
                 original_elf_sha256=sha(data.cmake / "isaac_observed_nmpc"),
                 historical_control=control_identity(data.control), sealed_pre221=data.seals,
                 direct_inputs=data.reg["inputs"], runtime_assets=data.assets,
                 non_scoring=True, witness_source=SOURCE))
            state = run_b(out, data, python, elf, record, end, result)
        result["outcome"] = state["outcome"]
        result["first_difference"] = state["first_difference"]
        if state["outcome"] in (INCOMPLETE, D.CONTRADICTION, LEDGER_CONTRADICTION):
            result["software_exit"] = 1
    except Exception as exc:
        traceback.print_exc()
        if check or verify:
            if check:
                save(out / "first-failure.json", dict(detail=D.issue_detail(exc), traceback=traceback.format_exc()))
            return 1
        state = result["arms"][-1] if result["arms"] else {}
        result.update(outcome=state.get("outcome", "SOFTWARE_ERROR") if state else "ADMISSION_BLOCKED",
                      first_difference=state.get("first_difference") or D.issue_detail(exc), software_exit=1)
        save(out / "first-failure.json", dict(error_type=type(exc).__name__,
             detail=result["first_difference"], traceback=traceback.format_exc()))
    finally:
        if not (check or verify):
            signal.setitimer(signal.ITIMER_REAL, 0)
    state = result["arms"][-1] if result["arms"] else {}
    if state and state["spawned"]:
        counts = state.get("counts", {})
        backend = (state.get("backend") or {}).get("all", {})
        result.update(isaac_bootstrap_entries=int(state.get("isaac_bootstrap_entered", False)),
                      arm_launches={ARMS[1]: result["episodes"]}, accepted_222=state.get("accepted_222", 0),
                      actual_222_physics_bounds=state.get("actual_222_physics_bounds",
                                                          [0, int(state["spawned"])]),
                      next_ledger=state.get("next_ledger", [None, 0, None]),
                      denominators=dict(requests=[counts.get("requests_sent"), 45],
                                        real_calls=[backend.get("actual_calls"), 45],
                                        commands=[counts.get("commands_reserved"), 222],
                                        physics_reserved=[counts.get("physics_reserved"), 224],
                                        physics_completed=[counts.get("physics_completed"), 224]))
    else:
        result.update(isaac_bootstrap_entries=0, arm_launches={ARMS[1]: 0})
    result.update(restarts=0, reruns=0, ended_hkt=O.now())
    save(out / "result.json", result)
    return result.get("software_exit", 0)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        worker_entry(Path(sys.argv[2]), int(sys.argv[3]))
    else:
        sys.exit(main())
