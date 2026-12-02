#!/usr/bin/python3
"""Registered 0006 CPU paired diagnostic. --check only reads archives and builds."""
import collections
import datetime
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import select
import shlex
import signal
import subprocess
import sys
import tempfile
import time
import traceback

ROOT = Path("/home/wlsea1/.local/state/t3-rl-deployment")
CAMP = ROOT / "campaign"
STAGE = CAMP / "stages/0006"
PRIOR = CAMP / "stages/0005"
CAPTURE = ROOT / "ownership/contracts/capture-boundary-v1.json"
GOAL = "RL_MPC_COMMIT_WAIT_VALUE_V1"
KEY = "otter089-64210-t221-primal-only-pair-v1"
BASE = "4250bb60430cfa4bbdf9d1f030309cb7d3af995b"
REG_SHA = "05ba79272f42d5e09127a06563f3492dc7e97a2249bec1bff305ce7154654568"
WIRE_SHA = "0f61dfd239af8c5793c964546980ca61f77baf1af005474865a6f57d40fd58ff"
SOURCE_SHA = "262f1b2d82b2c9b01076f454231e7a637fa922cf5e9bf88ffc2936088b5e67a1"
MPC_FLAGS_SHA = "8133eafe9ae987ad320d428e1732c5710813ed07d206ab7f4a32280bb124f76b"
ARMS = ("0006-A-cold", "0006-B-shift")
TICKS = tuple(range(1, 222, 5))
SCRIPT = Path(__file__).resolve()
ENV = dict(PATH="/usr/bin:/bin", LANG="C.UTF-8", TMPDIR="/tmp", HOME="/tmp",
           OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", GIT_OPTIONAL_LOCKS="0")
END = 0.0


class BoundaryError(RuntimeError):
    """Keep the first mismatching value in machine-readable form."""

    def __init__(self, field, expected, observed):
        super().__init__(field)
        self.detail = dict(field=field, expected=expected, observed=observed)


def equal(actual, expected, field):
    """Find the first type, key, value or signed-zero difference."""
    if type(actual) is type(expected):
        if isinstance(actual, dict) and actual.keys() == expected.keys():
            for key in expected:
                equal(actual[key], expected[key], f"{field}/{key}")
            return
        if isinstance(actual, list) and len(actual) == len(expected):
            for index, value in enumerate(expected):
                equal(actual[index], value, f"{field}/{index}")
            return
        if actual == expected and (not isinstance(actual, float) or
                                   math.copysign(1, actual) == math.copysign(1, expected)):
            return
    raise BoundaryError(field, expected, actual)


def require(condition, field):
    if not condition:
        raise BoundaryError(field, True, False)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha(path):
    with Path(path).open("rb") as file:
        hasher = hashlib.sha256()
        for block in iter(lambda: file.read(1024 * 1024), b""):
            hasher.update(block)
        return hasher.hexdigest()


def parse(data):
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, f"duplicate JSON key {key}")
            result[key] = value
        return result

    def reject(value):
        raise ValueError(f"non-JSON literal {value}")

    return json.loads(data, object_pairs_hook=pairs, parse_constant=reject)


def read(path):
    return parse(path.read_bytes())


def write(path, data):
    """Create a durable receipt once."""
    with path.open("xb") as file:
        file.write(data)
        file.flush()
        os.fsync(file.fileno())


def save(path, value):
    write(path, json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False,
                           indent=2).encode() + b"\n")


def save_receipt(path, value):
    """Publish a complete recovery receipt even if a previous write was interrupted."""
    with tempfile.TemporaryDirectory(prefix=f".{path.stem}-",dir=path.parent) as folder:
        pending = Path(folder)/path.name
        save(pending,value)
        pending.replace(path)
        fd = os.open(path.parent,os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def append(path, data):
    with path.open("ab", buffering=0) as file:
        equal(file.write(data), len(data), f"short evidence write {path}")
        os.fsync(file.fileno())


def left():
    remaining = END - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("600 s stage limit")
    return remaining


def command(argv, cwd=None):
    return subprocess.run([str(arg) for arg in argv], cwd=cwd, env=ENV, check=True,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=left()).stdout


def lines(path, count):
    raw = path.read_bytes().splitlines(keepends=True)
    equal(len(raw), count, f"{path}/lines")
    require(all(row.endswith(b"\n") for row in raw), f"{path}/line termination")
    return raw


def manifest(reg, native):
    """Derive all 20 paths from the capture contract and check registered bytes."""
    tc = native.parent / "toolchain_recovery"
    build = tc / "matched-build"
    cmake = build / "cmake"
    target = cmake / "CMakeFiles/isaac_observed_nmpc.dir"
    archive = native / "terminal_diagnostic"
    libraries = [build / "generated/libacados_ocp_solver_terminal_landing.so",
                 *(tc / "deps/acados/lib" / f"lib{name}.so" for name in ("acados", "hpipm", "blasfeo"))]
    paths = [CAPTURE, PRIOR / "outputs.json",
             *(PRIOR / "output" / side / name for side in ("left", "right")
               for name in ("requests-wire.jsonl", "responses-wire.jsonl", "events.jsonl")),
             *(archive / name for name in ("responses.jsonl", "replay/prefix.jsonl",
                                            "arrived_packets.jsonl")),
             cmake / "isaac_observed_nmpc", cmake / "libmpc_089.a", *libraries,
             target / "flags.make", target / "link.txt", build / "generated/manifest.json"]
    equal(sorted(reg["inputs"]), sorted(map(str, paths)), "registration/inputs/paths")
    equal(sorted(reg["plan"]["inputs"]), sorted(map(str, paths)), "plan/inputs/paths")
    for path in paths:
        equal(sha(path), reg["inputs"][str(path)], str(path))
    return cmake, archive, libraries


def registration(path):
    equal(sha(path), REG_SHA, "registration sha256")
    reg = read(path)
    equal([reg["goal"], reg["base"]], [GOAL, BASE], "registration")
    plan = reg["plan"]
    for field, expected in dict(experimentKey=KEY, kind="numerical", maxEpisodes=0,
                                maxUpdates=0, paths=[], wallSeconds=600, trainEvidence=[]).items():
        equal(plan[field], expected, f"plan/{field}")
    native = Path(read(CAPTURE)["native"])
    require(native.is_absolute(), "capture contract native path")
    return reg, *manifest(reg, native)


def authority(reg, out, repo, contract):
    """Bind the script and exact candidate to the live, precharged T3 worker."""
    equal(Path(os.environ["RL_STAGE"]), STAGE, "RL_STAGE")
    equal(contract, STAGE / "registration.json", "RL_CONTRACT")
    equal(out, STAGE / "output", "RL_OUT")
    equal(repo, CAMP / "candidate", "RL_REPO")
    equal(Path.cwd(), out, "working directory")
    Path(os.environ["RL_ISAAC_PYTHON"])  # The numerical stage uses the matched C++ toolchain.
    equal([os.environ["RL_MAX_EPISODES"], os.environ["RL_MAX_UPDATES"]], ["0", "0"], "budget")
    owner_path = ROOT / "ownership/rl.json"
    owner = read(owner_path)
    equal([owner["authority"], owner["goal"], owner["simulationAuthorized"]],
          ["t3-research.service", GOAL, True], "ownership")
    admission_path = STAGE / "admission.json"
    started_path = STAGE / "started.json"
    charge_path = CAMP / "ledger" / f"{KEY}.json"
    admission, started, charge = map(read, (admission_path, started_path, charge_path))
    equal(admission["admit"], True, "independent admission")
    require(not (STAGE / "execution.json").exists(), "prior execution")
    attempt = started["attempt"]
    require(type(attempt) is int and 1 <= attempt <= 3, "started/attempt")
    require(type(started["pid"]) is int and started["pid"] > 1, "started/pid")
    equal(SCRIPT, STAGE / f"attempt-{attempt}/run.py", "frozen script path")
    bundle_path = SCRIPT.with_name("bundle.json")
    bundle = read(bundle_path)
    equal([bundle["ok"], bundle["dir"], bundle["changed"], bundle["script"]],
          [True, str(SCRIPT.parent), [], sha(SCRIPT)], "frozen bundle")
    equal(command(["git", "-C", repo, "rev-parse", "HEAD", "HEAD^{tree}"]).decode().splitlines(),
          [bundle["candidateCommit"], bundle["tree"]], "candidate")
    equal(command(["git", "-C", repo, "diff", "--name-only", BASE, "HEAD"]).decode(),
          "", "candidate diff")
    equal(command(["git", "-C", repo, "status", "--porcelain", "--untracked-files=all"]),
          b"", "clean candidate")
    unit = f"t3-rl-research-{STAGE.name}-{attempt}.service"
    for name, expected in dict(stage=STAGE.name, attempt=attempt, unit=unit, kind="numerical",
                               episodesReserved=0, updatesReserved=0, launchIdentity=None).items():
        equal(charge[name], expected, f"T3 reservation/{name}")
    require(datetime.datetime.fromisoformat(reg["registeredAt"]) <=
            datetime.datetime.fromisoformat(charge["reserved"]) <=
            datetime.datetime.fromisoformat(started["time"]), "registration/debit/start ordering")
    cgroup = Path("/proc/self/cgroup").read_text().strip()
    require(cgroup.startswith("0::/") and Path(cgroup[3:]).name == unit, "T3 worker cgroup")
    init = Path("/proc/1/cmdline").read_bytes().rstrip(b"\0").decode().split("\0")
    equal(init[:5], ["/usr/bin/bwrap", "--die-with-parent", "--new-session", "--unshare-net",
                     "--unshare-pid"], "sandbox init")
    equal(init[-4:], ["--", "/usr/bin/python3", "-B", str(SCRIPT)], "sandbox argv")
    namespaces = {name: os.readlink(f"/proc/self/ns/{name}") for name in ("pid", "net", "mnt")}
    for name, value in namespaces.items():
        equal(os.readlink(f"/proc/1/ns/{name}"), value, f"sandbox namespace {name}")
    mounts = [row.split(" - ", 1)[0].split() for row in
              Path("/proc/self/mountinfo").read_text().splitlines()]
    require(any(row[4] == str(out) and "rw" in row[5].split(",") for row in mounts),
            "T3 output bind")
    protected = [Path("/"), repo, owner_path, contract, SCRIPT, bundle_path,
                 admission_path, started_path, charge_path, *map(Path, reg["inputs"])]
    for path in protected:
        require(os.statvfs(path).f_flag & os.ST_RDONLY, f"read-only {path}")
    with (STAGE / "worker.lock").open("rb") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            pass
        else:
            raise BoundaryError("T3 worker lock", "held by worker", "unlocked")
    # The external review binds the deterministic ELF and every actual compiler dependency.
    match = re.findall(r"0006-build-sha256:([0-9a-f]{64})(?![0-9a-f])", admission["evidence"])
    require(len(match) == 1, "independent review build binding")
    save(out / "authority.json", dict(cgroup=cgroup, namespaces=namespaces, started=started,
         charge=charge, protected_sha256={str(p): sha(p) for p in protected if p.is_file()},
         launch_ids=ARMS, reviewed_build=match[0]))
    return match[0]


def seal_file(out, manifest_data, name):
    info = manifest_data[name]
    path = out / name
    require(path.resolve(strict=True).is_relative_to(out) and not path.is_symlink(), str(path))
    equal(path.stat().st_size, info["bytes"], f"0005/{name}/bytes")
    equal(sha(path), info["sha256"], f"0005/{name}/sha256")
    return path


def bind_request(request, ref, prefix, arrived, tick, field):
    """Check what the caller knew and what the previous interval actually used."""
    equal(request["op"], "observe", field + "/op")
    equal(request["observation"]["tick"], tick, field + "/tick")
    equal(request["observation"], ref["observation"], field + "/archive observation")
    equal(request["observation"], prefix["state"]["causal"], field + "/prefix causal")
    equal(request["observation"], arrived["arrived"], field + "/arrived")
    equal(arrived["record"]["tick"], tick, field + "/applied tick")
    equal(request["previous_control"], ref["prior_control"], field + "/prior_control")
    equal(request["previous_control"], arrived["record"]["applied_control"],
          field + "/applied_control")


def archives(cmake, archive, libraries):
    """Recover exact wire bytes from each sealed production arm."""
    responses = [parse(line) for line in lines(archive / "responses.jsonl", 45)]
    prefix = [parse(line) for line in lines(archive / "replay/prefix.jsonl", 222)]
    arrived = [parse(line) for line in lines(archive / "arrived_packets.jsonl", 221)]
    out = PRIOR / "output"
    index = read(PRIOR / "outputs.json")
    result = read(seal_file(out, index, "result.json"))
    equal(result["outcome"], "SAME_SAME_PREFIX_VERIFIED", "0005/outcome")
    equal(result["totals"]["requests_sent"], 88, "0005/sent")
    evidence = {}
    sessions = []
    for side in ("left", "right"):
        seal_path = seal_file(out, index, f"{side}-seal.json")
        seal = read(seal_path)
        equal([seal["arm"], seal["outcome"]], [side, "PRE_RESERVE_VERIFIED"], f"{side}/seal")
        needed = ("launch.json", "exit.json", "requests-wire.jsonl", "responses-wire.jsonl",
                  "events.jsonl", "solver-process.json", "parent-solver-process.json", "worker-stop.json")
        paths = {}
        for name in needed:
            key = f"{side}/{name}"
            equal(seal["files"][name], index[key], f"{side}/seal/{name}")
            paths[name] = seal_file(out, index, key)
        equal(seal["launch_sha256"], sha(paths["launch.json"]), f"{side}/launch")
        exit_record = read(paths["exit.json"])
        equal(exit_record["exit"], 0, f"{side}/exit")
        for counter in ("requests_sent", "solver_reserved", "solver_responses"):
            equal(exit_record["counts"][counter], 44, f"{side}/{counter}")
        reqs = lines(paths["requests-wire.jsonl"], 44)
        replies = lines(paths["responses-wire.jsonl"], 44)
        events = lines(paths["events.jsonl"], 532)
        last = parse(events[-1])
        equal(exit_record["last_parent_positive"],
              dict(event="pre_reserve", tick=221, raw_event_sha256=digest(events[-1].removesuffix(b"\n"))),
              f"{side}/last event receipt")
        equal([last["tick"], last["kind"]], [221, "pre_reserve"], f"{side}/last event")
        science = last["science"]
        equal([science[k] for k in ("requests_sent", "solver_reserved", "commands_reserved",
                                    "native_reserved", "native_completed")],
              [44, 44, 221, 223, 223], f"{side}/unsent reservation")
        pending = science["wire"].encode("utf-8")
        equal([len(pending), digest(pending)], [908, WIRE_SHA], f"{side}/221 wire")
        equal(parse(pending), science["message"], f"{side}/221 message")
        equal(science["last_solver_receipt"]["response"], parse(replies[-1]), f"{side}/216 receipt")
        stop = read(paths["worker-stop.json"])
        equal([stop["sent"],stop["solver_reserved"],stop["stop"]["status"]],
              [44,44,"GATED_STOP"],f"{side}/worker stop")
        transcript = hashlib.sha256()
        for offered,reply in zip(reqs,replies):
            transcript.update(json.dumps([parse(offered),parse(reply)],sort_keys=True,
                                         allow_nan=False,separators=(",",":")).encode()+b"\n")
        equal(stop["state"],dict(last_tick=216,failed=False,binary_sha256=sha(cmake/"isaac_observed_nmpc"),
              accepted_transcript_sha256=transcript.hexdigest()),f"{side}/accepted solver transcript")
        proc = read(paths["solver-process.json"])
        equal(proc["process"], read(paths["parent-solver-process.json"]), f"{side}/solver identity")
        orig = str(cmake / "isaac_observed_nmpc")
        equal([proc["process"]["executable"], proc["process"]["argv"]], [orig, [orig]],
              f"{side}/original executable")
        equal(proc["libraries"], {p.name: str(p) for p in libraries}, f"{side}/original libraries")
        equal(proc["sha256"], {p.name: sha(p) for p in libraries}, f"{side}/original library hashes")
        for path in libraries + [Path(orig)]:
            require(str(path) in mapped_paths(proc["raw_maps"]), f"{side}/archived maps: {path}")
        sessions.append(proc["process"])
        reqs.append(pending)
        for i, tick in enumerate(TICKS):
            bind_request(parse(reqs[i]), responses[i], prefix[tick], arrived[tick - 1],
                         tick, f"{side}/{tick}")
            equal(prefix[tick]["state"]["tick"], tick, f"{side}/{tick}/prefix tick")
            if i < 44:
                equal(parse(replies[i]), responses[i]["response"], f"{side}/{tick}/0005 response")
        for tick in range(217, 222):
            equal(arrived[tick-1]["record"]["applied_control"], responses[43]["validated_u0"],
                  f"{side}/{tick}/applied 216 u0")
        evidence[side] = (reqs, replies, seal_path)
    require(sessions[0] != sessions[1], "0005 independent solver sessions")
    equal(evidence["left"][0][-1], evidence["right"][0][-1], "221 shared wire bytes")
    return evidence, responses


def mapped_paths(raw):
    return {fields[5] for row in (raw.splitlines() if isinstance(raw, str) else raw)
            if len(fields := row.split(maxsplit=5)) == 6}


CPP = r'''
extern "C" {
#include "acados_solver_terminal_landing.h"
#include "terminal_landing_constraints/terminal_landing_constraints.h"
#include "acados/ocp_nlp/ocp_nlp_sqp.h"
#include "acados/ocp_nlp/ocp_nlp_constraints_bgh.h"
#include "acados/ocp_nlp/ocp_nlp_cost_nls.h"
#include "acados/ocp_nlp/ocp_nlp_reg_project.h"
#include "acados/ocp_qp/ocp_qp_hpipm.h"
#include "acados/ocp_qp/ocp_qp_partial_condensing.h"
#include "blasfeo_d_aux.h"
}
#include <dlfcn.h>
#include <fcntl.h>
#include <cstring>
#include <fstream>
#include <limits>

namespace stage {
using Capsule = terminal_landing_solver_capsule;
using Model = mpc::TerminalNominalModel;
using Request = mpc::TerminalSolveRequest;
using Candidate = mpc::TerminalNmpcCandidate;
using Init = mpc::TerminalBackendInitialization;
using Clock = std::chrono::steady_clock;
constexpr int N = 20;
std::string arm;
int log_fd = -1, tick = 0, sequence = 0, entries = 0, resets = 0;
Capsule *original = nullptr;
std::optional<Candidate> saved;
Json a_before, before, submitted, callback;
Json cold, shift, expected_p;
Clock::time_point start;
bool fixture = false;

long long ns(Clock::time_point time = Clock::now())
{
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
    time.time_since_epoch()).count();
}

void event(const char *kind, Json payload = Json::object())
{
  payload["event"] = kind;
  payload["arm"] = arm;
  payload["pid"] = getpid();
  payload["tick"] = tick;
  payload["sequence"] = sequence;
  payload["attempt"] = entries;
  payload["monotonic_ns"] = ns();
  const std::string row = payload.dump() + "\n";
  if (write(log_fd, row.data(), row.size()) != static_cast<ssize_t>(row.size()) ||
      fsync(log_fd) != 0) _exit(110);
}

void check(bool ok, const std::string &why)
{
  if (!ok) throw std::runtime_error(why);
}

bool within_deadline(Clock::time_point checkpoint)
{
  return checkpoint-start < std::chrono::seconds(1);
}

void exact(const Json &actual, const Json &expected, const std::string &path)
{
  if (actual.type() == expected.type() ||
      (actual.is_number_integer() && expected.is_number_integer())) {
    if (actual.is_object() && actual.size() == expected.size()) {
      for (auto it = expected.begin(); it != expected.end(); ++it) {
        if (!actual.contains(it.key())) break;
        exact(actual.at(it.key()), it.value(), path + "/" + it.key());
        if (std::next(it) == expected.end()) return;
      }
      if (actual.empty()) return;
    } else if (actual.is_array() && actual.size() == expected.size()) {
      for (size_t i = 0; i < actual.size(); ++i)
        exact(actual[i], expected[i], path + "/" + std::to_string(i));
      return;
    } else if (actual.dump() == expected.dump()) {
      return;
    }
  }
  event("difference", {{"field",path}, {"expected",expected}, {"observed",actual}});
  throw std::runtime_error(path);
}

template<class T> uintptr_t address(T *pointer) { return reinterpret_cast<uintptr_t>(pointer); }

// Preserve every finite binary64 value and the payload of every nonfinite value.
Json number(double x)
{
  if (std::isfinite(x)) return x;
  uint64_t bits;
  std::memcpy(&bits, &x, sizeof bits);
  char buffer[24];
  std::snprintf(buffer, sizeof buffer, "binary64:%016llx", static_cast<unsigned long long>(bits));
  return std::string(buffer);
}

Json values(const double *data, int size)
{
  Json result = Json::array();
  for (int i = 0; i < size; ++i) result.push_back(number(data[i]));
  return result;
}

template<class Rows> Json matrix(const Rows &rows)
{
  Json result = Json::array();
  for (const auto &row : rows) result.push_back(values(row.data(), row.size()));
  return result;
}

template<class T> Json eigen(const T &x) { return values(x.data(), x.size()); }

Eigen::Matrix<double,17,1> augmented(const mpc::TerminalAugmentedState &z)
{
  Eigen::Matrix<double,17,1> result;
  result.head<13>() = Model::pack_state(z.state);
  result.tail<4>() = Model::pack_control(z.previous_control);
  return result;
}

mpc::TerminalNominalState state(const std::vector<double> &z)
{
  return {Eigen::Vector3d(z[0],z[1],z[2]), Eigen::Vector3d(z[3],z[4],z[5]),
          Eigen::Quaterniond(z[6],z[7],z[8],z[9]), Eigen::Vector3d(z[10],z[11],z[12])};
}

mpc::TerminalNominalControl control(const std::vector<double> &u)
{
  return {u[0],Eigen::Vector3d(u[1],u[2],u[3])};
}

Json request_record(const Request &r)
{
  check(!r.fixed_terminal_time_s && !r.observed_clock_grid && r.initial_node_index == 0 &&
        r.variant == mpc::TerminalNmpcVariant::kFull, "original rolling request");
  Json nodes = Json::array();
  for (const auto &node : r.trajectory.nodes) nodes.push_back(eigen(Model::pack_deck_node(node)));
  return {{"x0_augmented",eigen(augmented({r.x0,r.previous_control}))},
          {"physical_parameters",eigen(Model::pack_parameters(r.parameters))},
          {"parameter_evidence",r.parameters.evidence},
          {"reference_nodes",nodes}, {"node_times_s",r.trajectory.node_times_s},
          {"epoch",r.expected_epoch}, {"sequence",r.request_sequence},
          {"request_time_s",r.request_time_s}, {"epoch_origin_s",r.trajectory.epoch_origin_s},
          {"source_time_s",r.trajectory.source_time_s}, {"evaluation_time_s",r.trajectory.evaluation_time_s},
          {"provenance",r.trajectory.provenance}, {"prediction_contract",r.trajectory.prediction_contract},
          {"variant",int(r.variant)}, {"initial_node_index",r.initial_node_index},
          {"fixed_terminal_time_s",nullptr}, {"observed_clock_grid",nullptr}};
}

Json rollout(const Request &r, bool shifted)
{
  auto x = r.x0;
  auto previous = r.previous_control;
  Json states = Json::array(), controls = Json::array();
  for (int k = 0; k <= N; ++k) {
    states.push_back(eigen(augmented({x,previous})));
    if (k == N) break;
    const auto u = shifted ? saved->u[std::min(k+1,N-1)] : r.previous_control;
    controls.push_back(eigen(Model::pack_control(u)));
    mpc::TerminalNominalState next;
    std::string why;
    const bool ok = Model::rk4_step(x,u,r.parameters,Model::kNominalDtS,&next,&why);
    check(ok, "initial RK4 interval " + std::to_string(k) + ": " + why);
    x = next;
    previous = u;
  }
  return {{"x",states},{"u",controls}};
}

Json recorded_init(const Init &data)
{
  return {{"x",matrix(data.z)}, {"u",matrix(data.u)}, {"pi",matrix(data.pi)},
          {"lam",matrix(data.lam)}, {"submitted_p",matrix(data.submitted_runtime_parameters)},
          {"N",data.active_steps}};
}

Json options(const Capsule *c)
{
  const auto *s = static_cast<const ocp_nlp_sqp_opts *>(c->nlp_opts);
  const auto *n = s->nlp_opts;
  const auto *q = static_cast<const ocp_qp_hpipm_opts *>(n->qp_solver_opts->qp_solver_opts)->hpipm_opts;
  const auto *p = static_cast<const ocp_qp_partial_condensing_opts *>(n->qp_solver_opts->xcond_opts);
  const auto *reg = static_cast<const ocp_nlp_reg_project_opts *>(n->regularize);
  check(n->globalization == MERIT_BACKTRACKING, "globalization");
  check(q->cond_pred_corr == 0 && p->N2 == 5, "matched QP options");
  return {
    {"max_iter",s->max_iter}, {"eval_residual_at_max_iter",s->eval_residual_at_max_iter},
    {"nlp_tol",{s->tol_stat,s->tol_eq,s->tol_ineq,s->tol_comp,s->tol_min_step_norm,s->tol_unbounded}},
    {"ext_qp_res",s->ext_qp_res}, {"warm_start_first_qp",s->warm_start_first_qp},
    {"qp_warm_start",s->qp_warm_start}, {"globalization",int(n->globalization)},
    {"step_length",n->step_length}, {"alpha_min",n->alpha_min}, {"alpha_reduction",n->alpha_reduction},
    {"full_step_dual",n->full_step_dual}, {"SOC",n->globalization_use_SOC},
    {"sufficient_descent",n->line_search_use_sufficient_descent},
    {"eps_sufficient_descent",n->eps_sufficient_descent}, {"LM",n->levenberg_marquardt},
    {"adaptive_LM",n->with_adaptive_levenberg_marquardt},
    {"adaptive_LM_values",{n->adaptive_levenberg_marquardt_lam,n->adaptive_levenberg_marquardt_mu_min,n->adaptive_levenberg_marquardt_mu0}},
    {"fixed_hess",n->fixed_hess}, {"print_level",n->print_level}, {"regularization_epsilon",reg->epsilon},
    {"cond_N",p->N2}, {"cond_ric_alg",p->ric_alg},
    {"hpipm_mode",int(q->mode)}, {"qp_iter_max",q->iter_max}, {"qp_warm",q->warm_start},
    {"qp_tol",{q->res_g_max,q->res_b_max,q->res_d_max,q->res_m_max}},
    {"qp_alpha_min",q->alpha_min}, {"qp_mu0",q->mu0}, {"qp_reg_prim",q->reg_prim},
    {"qp_pred_corr",q->pred_corr}, {"qp_cond_pred_corr",q->cond_pred_corr}, {"qp_ric_alg",q->square_root_alg}
  };
}

Json snapshot(Capsule *c)
{
  auto *d = c->nlp_dims;
  auto *plan = c->nlp_solver_plan;
  check(plan->N == N && d->N == N, "N20 capsule");
  check(plan->nlp_solver == SQP && plan->regularization == PROJECT &&
        plan->ocp_qp_solver_plan.qp_solver == PARTIAL_CONDENSING_HPIPM, "matched NLP plan");
  Json data;
  for (const char *key : {"x","u","pi","lam","sl","su","z","p","shape","bounds","cost","Ts"})
    data[key] = Json::array();
  for (int k = 0; k <= N; ++k) {
    const bool terminal = k == N;
    const bool first = k == 0;
    const auto *b = static_cast<const ocp_nlp_constraints_bgh_dims *>(d->constraints[k]);
    const auto *bm = static_cast<const ocp_nlp_constraints_bgh_model *>(c->nlp_in->constraints[k]);
    const auto *ny = static_cast<const ocp_nlp_cost_nls_dims *>(d->cost[k]);
    const auto *cm = static_cast<const ocp_nlp_cost_nls_model *>(c->nlp_in->cost[k]);
    const auto *co = static_cast<const ocp_nlp_cost_nls_opts *>(
      static_cast<const ocp_nlp_sqp_opts *>(c->nlp_opts)->nlp_opts->cost[k]);
    check(d->nx[k] == 17 && d->nu[k] == (terminal ? 0 : 4) && d->np[k] == 54 &&
          d->nz[k] == 0 && d->ns[k] == 0 && plan->nlp_cost[k] == NONLINEAR_LS &&
          plan->nlp_constraints[k] == BGH && (terminal || plan->nlp_dynamics[k] == DISCRETE_MODEL) &&
          b->nbx == (first ? 17 : 0) && b->nbxe == b->nbx && b->nbu == 0 && b->ng == 0 &&
          b->nh == (terminal ? 42 : 39) && b->nhe == 0 && b->nbue == 0 && b->nge == 0 &&
          ny->ny == (terminal ? 15 : 20), "node dimensions " + std::to_string(k));
    auto output = [&](const char *field, int size) {
      std::vector<double> buffer(size);
      if (size > 0) ocp_nlp_out_get(c->nlp_config,d,c->nlp_out,k,field,buffer.data());
      data[field].push_back(values(buffer.data(),size));
    };
    output("x",d->nx[k]);
    if (!terminal) {
      output("u",d->nu[k]);
      output("pi",d->nx[k+1]);
    }
    output("lam",2*d->ni[k]);
    output("sl",d->ns[k]);
    output("su",d->ns[k]);
    output("z",d->nz[k]);
    data["shape"].push_back({{"nx",d->nx[k]},{"nu",d->nu[k]},{"nz",d->nz[k]},
        {"ns",d->ns[k]},{"ni",d->ni[k]},{"pi",terminal ? 0 : d->nx[k+1]},
        {"nbx",b->nbx},{"nbxe",b->nbxe},{"nbu",b->nbu},{"nh",b->nh},{"ng",b->ng}});
    std::array<double,54> p{};
    ocp_nlp_in_get(c->nlp_config,d,c->nlp_in,k,"p",p.data());
    double *ptr = nullptr;
    ocp_nlp_in_get(c->nlp_config,d,c->nlp_in,k,"parameter_pointer",&ptr);
    auto verify_p = [&](const external_function_external_param_casadi &f) {
      check(f.param_mem_is_set && f.args[f.casadi_n_in()-1] == ptr,
            "external parameter binding at node " + std::to_string(k));
    };
    if (!terminal) {
      verify_p(c->discr_dyn_phi_fun[k]);
      verify_p(c->discr_dyn_phi_fun_jac_ut_xt[k]);
    }
    if (first) {
      verify_p(c->cost_y_0_fun); verify_p(c->cost_y_0_fun_jac_ut_xt); verify_p(c->cost_y_0_hess);
      verify_p(c->nl_constr_h_0_fun); verify_p(c->nl_constr_h_0_fun_jac);
    } else if (terminal) {
      verify_p(c->cost_y_e_fun); verify_p(c->cost_y_e_fun_jac_ut_xt); verify_p(c->cost_y_e_hess);
      verify_p(c->nl_constr_h_e_fun); verify_p(c->nl_constr_h_e_fun_jac);
    } else {
      verify_p(c->cost_y_fun[k-1]); verify_p(c->cost_y_fun_jac_ut_xt[k-1]); verify_p(c->cost_y_hess[k-1]);
      verify_p(c->nl_constr_h_fun[k-1]); verify_p(c->nl_constr_h_fun_jac[k-1]);
    }
    data["p"].push_back(values(p.data(),p.size()));
    if (!terminal) {
      double dt;
      ocp_nlp_in_get(c->nlp_config,d,c->nlp_in,k,"Ts",&dt);
      check(dt == Model::kNominalDtS, "nominal discretization");
      data["Ts"].push_back(dt);
    }
    Json row;
    for (const auto &[field,size] : {std::pair{"lbx",b->nbx}, {"ubx",b->nbx},
          {"lbu",b->nbu}, {"ubu",b->nbu}, {"lh",b->nh}, {"uh",b->nh}}) {
      std::vector<double> buffer(size);
      if (size > 0) ocp_nlp_constraints_model_get(c->nlp_config,d,c->nlp_in,k,field,buffer.data());
      row[field] = values(buffer.data(),size);
    }
    std::vector<int> indices(b->nbx), equality(b->nbxe);
    if (b->nbx > 0) {
      ocp_nlp_constraints_model_get(c->nlp_config,d,c->nlp_in,k,"idxbx",indices.data());
      std::copy_n(bm->idxe,b->nbxe,equality.begin());
    }
    row["idxbx"] = indices;
    row["idxbxe"] = equality;
    row["idxbu"] = Json::array();
    data["bounds"].push_back(row);
    std::vector<double> W(ny->ny*ny->ny), y(ny->ny);
    blasfeo_unpack_dmat(ny->ny,ny->ny,const_cast<blasfeo_dmat *>(&cm->W),0,0,W.data(),ny->ny);
    blasfeo_unpack_dvec(ny->ny,const_cast<blasfeo_dvec *>(&cm->y_ref),0,y.data(),1);
    data["cost"].push_back({{"W_column_major",values(W.data(),W.size())},
      {"yref",values(y.data(),y.size())}, {"scaling",number(cm->scaling)}, {"ny",ny->ny},
      {"gauss_newton_hess",co->gauss_newton_hess}, {"integrator_cost",co->integrator_cost}});
  }
  data["options"] = options(c);
  data["N"] = N;
  return data;
}

void open_log()
{
  const char *id = std::getenv("PAIR_ARM");
  check(id != nullptr, "missing launch number");
  arm = id;
  check(arm == "0006-A-cold" || arm == "0006-B-shift" || arm == "software-fixture", "launch number");
  fixture = arm == "software-fixture";
  log_fd = open("backend.jsonl",O_WRONLY|O_CREAT|O_EXCL|O_CLOEXEC,0600);
  check(log_fd >= 0, "ledger open");
}

void begin(const Request &r, int new_tick, const Json &wire)
{
  check(new_tick == (sequence == 0 ? 1 : tick+5) && sequence < 45, "stage sequence limit");
  tick = new_tick;
  ++sequence;
  entries = resets = 0;
  event("request_accepted",{{"request_sequence",r.request_sequence},{"request",wire}});
  if (tick != 221) return;
  check(!fixture && saved.has_value(), "own 216 candidate required");
  std::ifstream input("permit.json");
  Json permit;
  input >> permit;
  check(permit.at("arm") == arm && permit.at("pid") == getpid() &&
        permit.at("sequence") == sequence && permit.at("tick") == tick, "221 permit binding");
  if (arm == "0006-B-shift") a_before = permit.at("A_before");
  check(r.request_sequence == 222 && r.trajectory.nodes.size() == N+1,"221 request identity");
  // Start both arms after permit binding and before computing any request-dependent primals.
  start = Clock::now();
  event("221_deadline_start",{{"started_ns",ns(start)}});
  const auto model = request_record(r);
  expected_p = Json::array();
  for (auto row : model.at("reference_nodes")) {
    for (const auto &value : model.at("physical_parameters")) row.push_back(value);
    row.push_back(0.);
    row.push_back(0.);
    expected_p.push_back(row);
  }
  cold = rollout(r,false);
  shift = arm == "0006-B-shift" ? rollout(r,true) : cold;
  Json indices = Json::array();
  if (arm == "0006-B-shift") for (int k=0;k<N;++k) indices.push_back(std::min(k+1,N-1));
  event("221_plan",{{"request",model},{"cold",cold},{"expected",shift},
     {"source_indices_zero_based",indices},{"source_sequence",217},
     {"unforced_adjacent",r.request_sequence == 218},
     {"source_predicate","request.request_sequence == history_->request_sequence + 1"}});
  check(within_deadline(Clock::now()),"221 initialization deadline");
}

mpc::TerminalSolveResult solve(mpc::TerminalNmpcSolver &solver, const Request &r)
{
  if (tick != 221) return solver.solve(r);
  return solver.diagnose_once(r,mpc::TerminalDiagnosticInitialization::kResetCold,
      [](const Init &init) { callback = recorded_init(init); });
}

void isolation(Capsule *c)
{
  check(!fixture && sequence == 45 && resets == 1 && entries == 1,
        "221 single-entry reset gate");
  before = snapshot(c);
  event("221_before",{{"actual",before},{"callback_before",callback}});
  for (const char *key : {"x","u"}) exact(before.at(key),cold.at(key),std::string("original cold/")+key);
  for (const char *key : {"x","u","pi","lam"}) exact(before.at(key),callback.at(key),std::string("callback/")+key);
  exact(before.at("p"),callback.at("submitted_p"),"actual/submitted runtime parameters");
  exact(before.at("p"),expected_p,"runtime parameters from this request");
  const auto &bounds = before.at("bounds").at(0);
  const auto &z0 = cold.at("x").at(0);
  exact(bounds.at("lbx"),z0,"lbx0");
  exact(bounds.at("ubx"),z0,"ubx0");
  for (int k=0;k<17;++k)
    check(bounds.at("idxbx").at(k) == k && bounds.at("idxbxe").at(k) == k, "z0 equality indices");
  for (const char *key : {"pi","lam"})
    for (const auto &row : before.at(key))
      for (const auto &v : row) check(v.is_number() && v == 0.0, "reset dual must be zero");
  if (arm == "0006-B-shift") {
    exact(before,a_before,"cross-arm pre-overwrite");
    check(shift != cold,"shift must change a free initial value");
    exact(shift.at("x").at(0),z0,"shift preserves z0");
    for (int k=0;k<N;++k) {
      auto u = shift.at("u").at(k).get<std::array<double,4>>();
      ocp_nlp_out_set(c->nlp_config,c->nlp_dims,c->nlp_out,k,"u",u.data());
      auto x = shift.at("x").at(k+1).get<std::array<double,17>>();
      ocp_nlp_out_set(c->nlp_config,c->nlp_dims,c->nlp_out,k+1,"x",x.data());
    }
  }
  submitted = snapshot(c);
  event("221_submitted",{{"actual",submitted}});
  auto expected = before;
  expected["x"] = shift.at("x");
  expected["u"] = shift.at("u");
  exact(submitted,expected,"submitted initialization and unchanged readbacks");
  check(within_deadline(Clock::now()),"221 pre-forward development deadline");
}
}  // namespace stage

extern "C" {
using stage::Capsule;
Capsule *__real_terminal_landing_acados_create_capsule();
int __real_terminal_landing_acados_create(Capsule *);
int __real_terminal_landing_acados_free_capsule(Capsule *);
int __real_terminal_landing_acados_free(Capsule *);
int __real_terminal_landing_acados_create_with_discretization(Capsule *,int,double *);
int __real_terminal_landing_acados_reset(Capsule *,int);
int __real_terminal_landing_acados_solve(Capsule *);

Capsule *__wrap_terminal_landing_acados_create_capsule()
{
  stage::check(!stage::original && stage::sequence == 0,"second capsule forbidden");
  stage::original = __real_terminal_landing_acados_create_capsule();
  stage::event("capsule_create",{{"capsule",stage::address(stage::original)}});
  return stage::original;
}

int __wrap_terminal_landing_acados_create(Capsule *c)
{
  stage::check(c == stage::original && c != nullptr && stage::sequence == 0,"capsule creation");
  const int status = __real_terminal_landing_acados_create(c);
  stage::event("capsule_configured",{{"capsule",stage::address(c)},{"raw",status}});
  return status;
}

int __wrap_terminal_landing_acados_free(Capsule *c)
{
  stage::event("capsule_free",{{"capsule",stage::address(c)}});
  return __real_terminal_landing_acados_free(c);
}

int __wrap_terminal_landing_acados_free_capsule(Capsule *c)
{
  stage::event("capsule_free_pointer",{{"capsule",stage::address(c)}});
  return __real_terminal_landing_acados_free_capsule(c);
}

int __wrap_terminal_landing_acados_create_with_discretization(Capsule *,int,double *)
{
  stage::event("unexpected_recreate");
  throw std::runtime_error("fresh/resized capsule forbidden");
}

int __wrap_terminal_landing_acados_reset(Capsule *c,int reset_qp)
{
  using namespace stage;
  ++resets;
  event("reset_call",{{"capsule",address(c)},{"reset_qp",reset_qp}});
  check(c == original && reset_qp == 1 && (tick != 221 || resets == 1),"reset identity");
  const int status = __real_terminal_landing_acados_reset(c,reset_qp);
  event("reset_return",{{"capsule",address(c)},{"raw",status}});
  return status;
}

int __wrap_terminal_landing_acados_solve(Capsule *c)
{
  using namespace stage;
  ++entries;
  event("wrapper_arrival",{{"capsule",address(c)}});
  try {
    check(!fixture && c == original && sequence >= 1 && sequence <= 45 &&
          entries <= (tick == 221 ? 1 : 2),"backend entry limit or identity");
    if (tick == 221) isolation(c);
    event("forward_granted");
  } catch (const std::exception &error) {
    event("forward_denied",{{"reason",error.what()}});
    throw;
  }
  // A durable intent bounds calls on crash. A return proves that the real call occurred.
  event("real_call_intent");
  const auto called = Clock::now();
  if (tick == 221 && !within_deadline(called)) {
    event("real_not_called",{{"reason","development deadline during evidence write"},
          {"checked_ns",ns(called)}});
    throw std::runtime_error("221 forwarding deadline");
  }
  const long long called_ns = ns(called);
  const int status = __real_terminal_landing_acados_solve(c);
  const long long returned_ns = ns();
  event("real_return",{{"raw",status},{"called_ns",called_ns},{"returned_ns",returned_ns},
       {"elapsed_ns",returned_ns-called_ns}});
  if (tick == 221) {
    Json aux = Json::array();
    for (int k=0;k<=N;++k) {
      Json node{{"node",k}};
      for (const auto &[field,size] : {std::pair{"sl",c->nlp_dims->ns[k]},
            {"su",c->nlp_dims->ns[k]},{"z",c->nlp_dims->nz[k]}}) {
        std::vector<double> buffer(size);
        if (size > 0) ocp_nlp_out_get(c->nlp_config,c->nlp_dims,c->nlp_out,k,field,buffer.data());
        node[field] = values(buffer.data(),size);
      }
      aux.push_back(node);
    }
    event("221_output_aux",{{"actual",aux}});
  }
  return status;
}
}
'''

CPP += r'''
namespace stage {

Json validation(const mpc::TerminalSolveResult &r)
{
  return {{"status",mpc::TerminalNmpcSolver::status_string(r.semantic_status)},
    {"reason",r.failure_reason}, {"kkt",number(r.kkt_residual_max)},
    {"max_dynamics_defect",number(r.max_dynamics_defect)},
    {"minimum_path_margin",number(r.minimum_path_margin)},
    {"minimum_terminal_margin",number(r.minimum_terminal_margin)},
    {"quaternion_norm_error",number(r.quaternion_norm_error)},
    {"minimum_raw_gap_m",number(r.minimum_raw_gap_m)},
    {"negative_raw_gap_count",r.negative_raw_gap_count}};
}

Json attempt_record(const mpc::TerminalBackendAttempt &a)
{
  const auto index = [](int i) {return i < 0 ? Json(nullptr) : Json(i);};
  const std::string semantic = a.raw_status == 0 ? "BACKEND_SUCCESS" :
    mpc::TerminalNmpcSolver::status_string(mpc::TerminalNmpcSolver::classify_backend_failure(a.raw_status));
  return {{"initialization",a.initialization},{"reset_reason",a.reset_reason},{"N",a.active_steps},
    {"raw",a.raw_status},{"backend_semantics",semantic},
    {"sqp_iterations",a.sqp_iterations},{"qp_status",a.qp_status},
    {"qp_iter",a.qp_iterations},{"qp_iter_total_original",a.qp_iterations_total},
    {"cache",{{"res_stat",number(a.residuals[0])},{"res_eq",number(a.residuals[1])},
              {"res_ineq",number(a.residuals[2])},{"res_comp",number(a.residuals[3])}}},
    {"cache_iterate",index(a.cached_residual_iterate_index)},
    {"output_iterate",index(a.final_output_iterate_index)},
    {"iterate_provenance",a.residual_iterate_provenance},
    {"eval_residual_at_max_iter",a.eval_residual_at_max_iter},
    {"configured_max_iterations",a.configured_max_iterations},
    {"qp_cond_pred_corr",a.qp_conditional_prediction_correction},
    {"elapsed_s",a.elapsed_s},{"cumulative_elapsed_s",a.cumulative_request_elapsed_s},
    {"evaluated_cost",number(a.evaluated_cost)},{"final_iterate_finite",a.final_iterate_finite},
    {"curvature_guard_enabled",a.curvature_guard_enabled},{"curvature_guard_failed",a.curvature_guard_failed},
    {"statistics_columns",{"iterate","res_stat","res_eq","res_ineq","res_comp","qp_status","qp_iter","alpha"}},
    {"statistics_association","QP status, QP iterations and alpha of row i describe the step producing iterate i. Row 0 has no previous step."},
    {"statistics",matrix(a.statistics)},{"initial",recorded_init(a.initial)},
    {"final",recorded_init(a.final_iterate)}};
}

Json candidate_record(const Candidate &c)
{
  Json x = Json::array(), u = Json::array();
  for (int k=0;k<=N;++k) {
    x.push_back(eigen(augmented(c.z[k])));
    if (k<N) u.push_back(eigen(Model::pack_control(c.u[k])));
  }
  return {{"N",c.active_steps},{"x",x},{"u",u},{"cost",number(c.total_cost)}};
}

std::vector<double> numeric_row(const Json &row)
{
  std::vector<double> result;
  for (const auto &v : row) {
    if (v.is_number()) result.push_back(v.get<double>());
    else {
      uint64_t bits = std::stoull(v.get<std::string>().substr(9),nullptr,16);
      double value;
      std::memcpy(&value,&bits,sizeof value);
      result.push_back(value);
    }
  }
  return result;
}

template<class F, class W>
Json generated_margins(F fun, W work, const std::vector<double> &x,
                       const std::vector<double> &u, const std::vector<double> &p, int count)
{
  int na, nr, ni, nw;
  check(work(&na,&nr,&ni,&nw) == 0 && na >= 4 && nr >= 1,"generated constraint workspace");
  std::vector<const double *> arg(na,nullptr);
  std::vector<double *> res(nr,nullptr);
  std::vector<double> value(count), scratch(nw);
  std::vector<int> ints(ni);
  arg[0] = x.data(); arg[1] = u.empty() ? nullptr : u.data(); arg[3] = p.data();
  res[0] = value.data();
  check(fun(arg.data(),res.data(),ints.data(),scratch.data(),nullptr) == 0,"generated constraint evaluation");
  return values(value.data(),count);
}

// Evaluate copied iterates outside the request timer. These functions never read solver caches.
Json offline(const Request &r, const Json &iterate)
{
  Json rows = Json::array();
  for (int k=0;k<=N;++k) {
    const auto x = numeric_row(iterate.at("x").at(k));
    const bool terminal = k==N;
    const auto u = terminal ? std::vector<double>() : numeric_row(iterate.at("u").at(k));
    const auto p = numeric_row(before.at("p").at(k));
    const auto &bounds = before.at("bounds").at(k);
    Json row{{"node",k},{"quaternion_signed_norm_error",number(state(x).orientation_body_frd_to_ned.norm()-1.)}};
    try {
      if (k==0)
        row["h"] = generated_margins(terminal_landing_constr_h_0_fun,
          terminal_landing_constr_h_0_fun_work,x,u,p,39);
      else if (terminal)
        row["h"] = generated_margins(terminal_landing_constr_h_e_fun,
          terminal_landing_constr_h_e_fun_work,x,u,p,42);
      else
        row["h"] = generated_margins(terminal_landing_constr_h_fun,
          terminal_landing_constr_h_fun_work,x,u,p,39);
    } catch (const std::exception &e) {
      row["h_missing"] = e.what();
    }
    row["h_lower"] = bounds.at("lh");
    row["h_upper"] = bounds.at("uh");
    const auto contact = Model::contact_output(state(x), terminal ? control(
       std::vector<double>(x.begin()+13,x.end())) : control(u),r.trajectory.nodes[k],r.parameters,1.0);
    if (contact.valid) {
      row["support_gaps"] = Json::array();
      for (const auto &point : contact.output.support_points)
        row["support_gaps"].push_back(number(point.signed_gap_m));
    } else row["support_gap_missing"] = contact.failure_reason;
    if (!terminal) {
      mpc::TerminalNominalState next;
      std::string why;
      const auto following = numeric_row(iterate.at("x").at(k+1));
      if (Model::rk4_step(state(x),control(u),r.parameters,before.at("Ts").at(k).get<double>(),&next,&why)) {
        const auto predicted = Model::pack_state(next);
        std::array<double,13> defect;
        for (int j=0;j<13;++j) defect[j] = following[j] - predicted[j];
        row["rk4_defect"] = values(defect.data(),defect.size());
      } else row["rk4_missing"] = why;
      std::array<double,4> memory;
      for (int j=0;j<4;++j) memory[j] = following[13+j]-u[j];
      row["control_memory_defect"] = values(memory.data(),memory.size());
      row["control_value"] = values(u.data(),u.size());
      row["control_lower"] = {0.,-6.,-6.,-4.};
      row["control_upper"] = {1.9*p[19]*p[20],6.,6.,4.};
    }
    rows.push_back(row);
  }
  const auto z0 = numeric_row(iterate.at("x").at(0));
  const auto &bounds = before.at("bounds").at(0);
  return {{"z0",values(z0.data(),z0.size())},{"z0_lower",bounds.at("lbx")},
          {"z0_upper",bounds.at("ubx")},{"nodes",rows}};
}

void finish(const Request &req,const mpc::TerminalSolveResult &r,const Json &response)
{
  Json attempts = Json::array();
  for (const auto &a : r.attempts) attempts.push_back(attempt_record(a));
  Json c = r.candidate ? candidate_record(*r.candidate) : Json(nullptr);
  event("request_result",{{"N",r.active_steps},{"response",response},{"attempts",attempts},
        {"elapsed_s",r.elapsed_s},{"backend_elapsed_s",r.backend_elapsed_s},
        {"warm_accepted",r.warm_start_accepted},{"warm_reason",r.warm_start_reason},
        {"validation",validation(r)},{"candidate",c}});
  check(entries == static_cast<int>(r.attempts.size()) && r.solver_called && entries>0,
        "missing attempt or backend receipt");
  check(r.elapsed_s <= 1.0 && r.semantic_status != mpc::TerminalSolveStatus::kTimeout,
        "native development deadline");
  if (tick == 221)
    check(within_deadline(Clock::now()),"221 cumulative deadline after diagnosis");
  if (tick == 216 || (tick == 221 && r.candidate)) {
    check(r.candidate && r.raw_backend_status == 0 &&
          r.semantic_status == mpc::TerminalSolveStatus::kValidatedCandidate &&
          r.candidate->active_steps == N && std::isfinite(r.candidate->total_cost),
          "full validated candidate required");
    const auto replay = mpc::TerminalNmpcSolver::validate_candidate_evidence(
       req,*r.candidate,0,r.kkt_residual_max,r.elapsed_s);
    event("candidate_revalidated",{{"request",request_record(req)},{"original",validation(r)},
          {"revalidation",validation(replay)},{"candidate",c}});
    check(replay.semantic_status == mpc::TerminalSolveStatus::kValidatedCandidate &&
          !response.at("control").is_null(),"candidate verification");
    exact(c.at("u").at(0),response.at("control"),"public u0");
    if (tick == 216) saved = *r.candidate;
  }
  if (tick == 221) {
    check(r.attempts.size() == 1 && !r.warm_start_accepted &&
          r.attempts[0].initialization == "RESET_COLD" &&
          r.warm_start_reason == "diagnostic: identical cold primal after capsule reset","cold mode");
    exact(attempts.at(0).at("initial"),callback,"attempt.initial is pre-overwrite");
    const auto &final = attempts.at(0).at("final");
    exact(final.at("submitted_p"),before.at("p"),"post-return submitted p");
    const auto validated = Clock::now();
    check(within_deadline(validated),"221 cumulative deadline at acceptance");
    event("221_deadline_pass",{{"checked_ns",ns(validated)}});
    event("221_offline",{{"initial",offline(req,submitted)},{"final",offline(req,final)}});
  }
}

void ready()
{
  Dl_info info{};
  const auto pointer = reinterpret_cast<void *>(&__real_terminal_landing_acados_solve);
  check(dladdr(pointer,&info) && info.dli_sname && info.dli_fname,"real function origin");
  check(std::string(info.dli_sname) == "terminal_landing_acados_solve","real solve symbol");
  event("ready",{{"capsule",address(original)},{"solve_address",address(pointer)},
    {"solve_image",info.dli_fname},{"solve_symbol",info.dli_sname}});
}

void getter_fixture()
{
  // Exercise typed and public getters on an initialized capsule without calling solve.
  auto *c = original;
  auto *s = static_cast<ocp_nlp_sqp_opts *>(c->nlp_opts);
  int zero = 0;
  auto *config = c->nlp_config->qp_solver->qp_solver;
  config->opts_set(config,s->nlp_opts->qp_solver_opts->qp_solver_opts,"cond_pred_corr",&zero);
  check(__wrap_terminal_landing_acados_reset(c,1) == 0,"fixture reset");
  Request input;
  input.parameters = Model::synthetic_development_parameters();
  input.trajectory.nodes.resize(N+1);
  input.previous_control.collective_thrust_n = input.parameters.mass_kg*input.parameters.gravity_mps2;
  for (int k=0;k<=N;++k) {
    std::array<double,54> p{};
    Eigen::Map<Eigen::Matrix<double,19,1>>(p.data()) = Model::pack_deck_node(input.trajectory.nodes[k]);
    Eigen::Map<Eigen::Matrix<double,33,1>>(p.data()+19) = Model::pack_parameters(input.parameters);
    check(terminal_landing_acados_update_params(c,k,p.data(),p.size()) == 0,"fixture parameter update");
  }
  before = snapshot(c);
  const auto synthetic = offline(input,rollout(input,false));
  event("fixture_getters",{{"actual",before},{"synthetic_offline",synthetic}});

  // Exercise a shared budget with synthetic checkpoints and an actual shifted rollout.
  start = Clock::now();
  saved.emplace();
  for (auto &u : saved->u) u = input.previous_control;
  const auto shifted = rollout(input,true);
  const auto prepared = start + std::chrono::milliseconds(650);
  const auto forward_late = prepared + std::chrono::milliseconds(350);
  const auto accept_late = prepared + std::chrono::milliseconds(375);
  check(within_deadline(prepared) && !within_deadline(forward_late) &&
        !within_deadline(accept_late),"fixture cumulative development deadline");
  exact(shifted,rollout(input,false),"fixture shifted rollout");
  event("fixture_deadline",{{"preparation_ms",650},{"forward_ms",1000},{"acceptance_ms",1025}});
}
}
'''


def modify_once(source, old, new):
    equal(source.count(old), 1, "matched C++ source anchor: " + old)
    return source.replace(old, new, 1)


WRAPPED = ("solve", "reset", "create_capsule", "create", "create_with_discretization",
           "free", "free_capsule")


def build(cmake, libs, scratch, evidence):
    """Compile the matched protocol with narrowly placed diagnostic hooks."""
    target = cmake / "CMakeFiles/isaac_observed_nmpc.dir"
    cpp_flags_path = target / "flags.make"
    mpc_flags_path = cmake / "CMakeFiles/mpc_089.dir/flags.make"
    equal(sha(mpc_flags_path), MPC_FLAGS_SHA, "matched library flags")
    link = shlex.split((target / "link.txt").read_text())
    compiler = link[0]
    equal(compiler, "/usr/bin/c++", "matched compiler")

    def flags(path):
        return {key.strip(): shlex.split(value) for key, value in
                (row.split("=", 1) for row in path.read_text().splitlines()
                 if row.startswith("CXX_"))}

    protocol_flags, archive_flags = flags(cpp_flags_path), flags(mpc_flags_path)
    equal(protocol_flags["CXX_FLAGS"], ["-O3", "-DNDEBUG", "-std=gnu++17"], "compile flags")
    equal(archive_flags["CXX_FLAGS"], protocol_flags["CXX_FLAGS"], "archive compile flags")
    equal(protocol_flags["CXX_DEFINES"],
          ["-DJSON_DIAGNOSTICS=0", "-DJSON_USE_IMPLICIT_CONVERSIONS=1"], "JSON macros")
    mpc = Path(protocol_flags["CXX_INCLUDES"][0][2:]).parent
    src = mpc / "test/contact_window_interface_offline/isaac_observed_nmpc.cpp"
    nmpc = mpc / "src/terminal_nmpc_solver.cpp"
    gen = cmake.parent / "generated"
    acados = libs[1].parent.parent
    equal(sha(src), SOURCE_SHA, "matched observation protocol source")
    original = src.read_text()
    code = modify_once(original, "int main()\n", CPP + "\nint main()\n")
    code = modify_once(code, "  mpc::TerminalNmpcSolver solver;\n",
                       "  stage::open_log();\n  mpc::TerminalNmpcSolver solver;\n"
                       "  stage::ready();\n  if (stage::fixture) { stage::getter_fixture(); return 0; }\n")
    code = modify_once(code, "      const auto result = solver.solve(request);",
                       "      stage::begin(request,tick,j);\n"
                       "      const auto result = stage::solve(solver,request);")
    code = modify_once(code, "      last_tick = tick;", "      stage::finish(request,result,out);\n"
                       "      last_tick = tick;")
    source = scratch / "diagnostic.cpp"
    source.write_text(code)
    elf = scratch / "diagnostic"
    obj = scratch / "diagnostic.o"
    dep = scratch / "dependencies.d"
    linkmap = scratch / "link.map"
    comp_argv = [compiler, *protocol_flags["CXX_FLAGS"], *protocol_flags["CXX_DEFINES"],
                 *archive_flags["CXX_INCLUDES"], "-MD", "-MF", dep, "-c", source, "-o", obj]
    rpath = next(flag for flag in link if flag.startswith("-Wl,-rpath,"))
    link_argv = [compiler, "-O3", "-DNDEBUG", "-Wl,--disable-new-dtags", rpath,
                 f"-Wl,-Map,{linkmap},--cref",
                 *(f"-Wl,--wrap=terminal_landing_acados_{name}" for name in WRAPPED),
                 "-o", elf, obj, cmake/"libmpc_089.a", "-Wl,--no-as-needed", *libs, "-lm", "-ldl"]
    commands = [[str(arg) for arg in argv] for argv in (comp_argv, link_argv)]
    save(evidence / "argv.json", commands)
    write(evidence / "diagnostic.cpp", code.encode())
    for argv in commands:
        try:
            command(argv, cwd=scratch)
        except subprocess.CalledProcessError as exc:
            write(evidence / "build-error.log", exc.stdout + exc.stderr)
            raise RuntimeError(exc.stderr.decode(errors="replace")) from exc
    dependencies = shlex.split(dep.read_text().split(":", 1)[1].replace("\\\n", ""))
    headers = {str(Path(path)): sha(path) for path in dependencies if Path(path) != source}
    disassembly = command(["/usr/bin/objdump", "-drC", cmake/"libmpc_089.a"])
    symbol_names = ("terminal_landing_acados_solve", "terminal_landing_acados_reset",
                    "terminal_landing_acados_create_capsule",
                    "aruco_precision_landing_cpp::TerminalNmpcSolver::diagnose_once")
    references = b"\n".join(line for line in disassembly.splitlines()
                            if any(name.encode() in line for name in symbol_names))
    linked = command(["/usr/bin/objdump", "-dC", elf])
    calls = b"\n".join(line for line in linked.splitlines()
                       if b"call" in line and b"terminal_landing_acados_solve" in line)
    require(b"terminal_landing_acados_solve" in references and
            b"<__wrap_terminal_landing_acados_solve>" in calls and
            b"<terminal_landing_acados_solve@plt>" in calls, "archive/wrapper/real linkage")
    dynamic = command(["/usr/bin/readelf", "-dW", elf])
    for library in libs:
        require(f"[{library}]".encode() in dynamic or f"[{library.name}]".encode() in dynamic,
                f"direct NEEDED {library}")
    require(b"(RPATH)" in dynamic and b"(RUNPATH)" not in dynamic, "matched RPATH")
    write(evidence/"link.map",linkmap.read_bytes())
    write(evidence/"symbols.txt",references+b"\n"+calls+b"\n")
    write(evidence/"elf-dynamic.txt",dynamic)
    generated_source = gen/"acados_solver_terminal_landing.c"
    deps = [src, nmpc, generated_source, acados/"interfaces/acados_c/ocp_nlp_interface.c",
            acados/"acados/ocp_nlp/ocp_nlp_sqp.c", cpp_flags_path, mpc_flags_path,
            target/"link.txt", gen/"manifest.json",
            *(gen/"terminal_landing_constraints").glob("*_fun.c")]
    tools = {}
    for argv in ([compiler,"--version"], ["/usr/bin/ld","--version"],
                 ["/usr/bin/objdump","--version"], ["/usr/bin/readelf","--version"]):
        tools[argv[0]] = dict(version=command(argv).decode(),sha256=sha(argv[0]))
    build_record = dict(elf_sha256=sha(elf), source_sha256=digest(code.encode()), headers=headers,
                        frozen_sources={str(p):sha(p) for p in deps}, tools=tools,
                        libraries={str(p):sha(p) for p in libs},
                        archive_sha256=sha(cmake/"libmpc_089.a"), runner_sha256=sha(SCRIPT))
    token = digest(json.dumps(build_record,sort_keys=True,separators=(",",":")).encode())
    save(evidence/"build.json",dict(**build_record,review_binding=f"0006-build-sha256:{token}"))
    # Preserve source facts and generated constants independently of live readback.
    write(evidence/"solver-source.cpp",nmpc.read_bytes())
    write(evidence/"generated-reset-and-config.c",generated_source.read_bytes())
    write(evidence/"generated-manifest.json",(gen/"manifest.json").read_bytes())
    return elf, token, build_record


def proc_identity(pid):
    proc = Path("/proc") / str(pid)
    stat = (proc/"stat").read_text()
    fields = stat[stat.rindex(")") + 2:].split()
    return dict(pid=pid, start_ticks=int(fields[19]), executable=os.readlink(proc/"exe"))


def mapped_identity(pid, exe, build_record, libs, ready):
    """Verify mappings by path, device and inode, and locate the real function address."""
    proc = Path("/proc") / str(pid)
    identity = proc_identity(pid)
    equal(identity["executable"], str(exe), "diagnostic /proc/exe")
    equal(sha(proc/"exe"), build_record["elf_sha256"], "diagnostic executable hash")
    equal(Path(ready["solve_image"]).resolve(), libs[0].resolve(), "generated solve origin")
    equal(ready["solve_symbol"], "terminal_landing_acados_solve", "generated solve symbol")
    maps = (proc/"maps").read_text()
    proof = {}
    for path in [exe, *libs]:
        st = path.stat()
        expected = build_record["elf_sha256"] if path == exe else build_record["libraries"][str(path)]
        equal(sha(path), expected, f"loaded image {path}")
        matches = [row.split(maxsplit=5) for row in maps.splitlines()
                   if len(row.split(maxsplit=5)) == 6 and
                   row.split(maxsplit=5)[5] == str(path.resolve())]
        require(bool(matches), f"missing mapping {path}")
        for fields in matches:
            equal([int(value,16) for value in fields[3].split(":")],
                  [os.major(st.st_dev), os.minor(st.st_dev)], f"mapped device {path}")
            equal(int(fields[4]), st.st_ino, f"mapped inode {path}")
        proof[str(path)] = dict(sha256=expected, executable_ranges=[
            fields[0] for fields in matches if "x" in fields[1]])
        if path == libs[0]:
            spans = [tuple(int(v,16) for v in span.split("-"))
                     for span in proof[str(path)]["executable_ranges"]]
            require(any(lo <= ready["solve_address"] < hi for lo,hi in spans),
                    "actual solve address outside specified image")
    for path in mapped_paths(maps):
        name = Path(path.removesuffix(" (deleted)")).name
        if any(name.startswith(p.name) for p in libs):
            require(Path(path) in [p.resolve() for p in libs], f"unregistered solver image {path}")
    return dict(**identity, raw_maps=maps, libraries=proof, ready=ready)


def one(events, kind):
    matches = [event for event in events if event["event"] == kind]
    equal(len(matches), 1, f"event count {kind}")
    return matches[0]


def receipts(events, capsule, line, arm, pid, tick, sequence):
    """Check one request and all its attempts against the raw event stream."""
    bind = [arm, pid, tick, sequence]
    allowed = {"request_accepted", "reset_call", "reset_return", "wrapper_arrival",
               "forward_granted", "real_call_intent", "real_return", "request_result",
               "candidate_revalidated", "221_plan", "221_before", "221_submitted",
               "221_offline", "221_output_aux", "221_deadline_start", "221_deadline_pass"}
    require([e["monotonic_ns"] for e in events] == sorted(e["monotonic_ns"] for e in events),
            f"{arm}/{tick}/ledger time")
    for e in events:
        equal([e["arm"], e["pid"], e["tick"], e["sequence"]], bind, f"{arm}/{tick}/event identity")
        require(e["event"] in allowed, f"{arm}/{tick}/unexpected event {e['event']}")
        if "capsule" in e:
            equal(e["capsule"], capsule, f"{arm}/{tick}/capsule continuity")
    req = one(events, "request_accepted")
    equal(req["request"], parse(line), f"{arm}/{tick}/request offered")
    equal(req["request_sequence"], tick+1, f"{arm}/{tick}/request sequence")
    equal(events[0]["event"], "request_accepted", f"{arm}/{tick}/receipt start")
    result = one(events, "request_result")
    resets = [e for e in events if e["event"].startswith("reset_")]
    require(len(resets)%2 == 0, f"{arm}/{tick}/reset count")
    for call, ret in zip(resets[::2], resets[1::2]):
        equal([call["event"],call["reset_qp"],ret["event"],ret["raw"]],
              ["reset_call",1,"reset_return",0], f"{arm}/{tick}/reset")
        require(events.index(call) < events.index(ret), f"{arm}/{tick}/reset ordering")
    attempts = result["attempts"]
    require(1 <= len(attempts) <= (1 if tick == 221 else 2), f"{arm}/{tick}/attempt count")
    order = ["wrapper_arrival", "forward_granted", "real_call_intent", "real_return"]
    real = [e for e in events if e["event"] in order]
    equal([e["event"] for e in real], order*len(attempts), f"{arm}/{tick}/actual attempt sequence")
    for slot, attempt in enumerate(attempts, 1):
        group = real[4*(slot-1):4*slot]
        equal([e["attempt"] for e in group], [slot]*4, f"{arm}/{tick}/attempt ordinal")
        returning = group[-1]
        equal(returning["raw"], attempt["raw"], f"{arm}/{tick}/raw return")
        require(group[2]["monotonic_ns"] <= returning["called_ns"] <= returning["returned_ns"]
                <= returning["monotonic_ns"] <= result["monotonic_ns"], f"{arm}/{tick}/real call timing")
        equal(returning["returned_ns"]-returning["called_ns"], returning["elapsed_ns"],
              f"{arm}/{tick}/real elapsed")
        require(attempt["statistics"] and all(len(row) == 8 for row in attempt["statistics"]),
                f"{arm}/{tick}/v0.4.0 statistics")
    equal(result["response"]["solver_called"], True, f"{arm}/{tick}/solver_called")
    equal(result["response"]["raw_status"], attempts[-1]["raw"], f"{arm}/{tick}/response raw")
    cache = list(attempts[-1]["cache"].values())
    kkt = max(cache) if all(type(x) is float and math.isfinite(x) and x >= 0.0 for x in cache) else None
    equal(result["response"]["kkt_max"], kkt, f"{arm}/{tick}/cached KKT")
    equal(result["N"], 20, f"{arm}/{tick}/N")
    require(0 <= result["elapsed_s"] <= 1.0, f"{arm}/{tick}/development time")
    success = result["response"]["status"] == "VALIDATED_CANDIDATE"
    if success:
        require(result["candidate"] is not None and result["response"]["control"] is not None,
                f"{arm}/{tick}/validated candidate")
    else:
        equal([result["candidate"], result["response"]["control"]], [None,None],
              f"{arm}/{tick}/failed candidate")
    if tick == 221:
        equal(len(resets), 2, f"{arm}/221 single reset")
        plan = one(events,"221_plan")
        pre = one(events,"221_before")
        post = one(events,"221_submitted")
        offline = one(events,"221_offline")
        aux = one(events,"221_output_aux")
        timing = one(events,"221_deadline_start")
        deadline = one(events,"221_deadline_pass")
        start_ns = timing["started_ns"]
        require(req["monotonic_ns"] <= start_ns <= timing["monotonic_ns"] <= plan["monotonic_ns"]
                <= real[-1]["called_ns"] <= real[-1]["returned_ns"]
                <= deadline["checked_ns"] < start_ns + 1_000_000_000,
                f"{arm}/221 cumulative request deadline")
        equal(len(aux["actual"]),21,f"{arm}/221 final auxiliary dimensions")
        for row,shape in zip(aux["actual"],pre["actual"]["shape"]):
            equal([len(row[k]) for k in ("sl","su","z")],
                  [shape["ns"],shape["ns"],shape["nz"]],f"{arm}/221 auxiliary width")
        require(events.index(plan) < events.index(resets[0]) < events.index(resets[1])
                < events.index(real[0]) < events.index(pre) < events.index(post)
                < events.index(real[1]) < events.index(real[-1]) < events.index(aux)
                < events.index(result) < events.index(deadline) < events.index(offline),
                f"{arm}/221 isolation ordering")
        equal(plan["unforced_adjacent"],False,f"{arm}/221 normal adjacency")
        model = plan["request"]
        expected_p = [node+model["physical_parameters"]+[0.,0.] for node in model["reference_nodes"]]
        equal(pre["actual"]["p"],expected_p,f"{arm}/221 model and request linkage")
        equal(pre["actual"]["p"],attempts[0]["final"]["submitted_p"],f"{arm}/221 parameters")
        equal(plan["source_sequence"],217,f"{arm}/221 216 history identity")
        equal(attempts[0]["initialization"],"RESET_COLD",f"{arm}/221 initialization")
        equal(pre["callback_before"],attempts[0]["initial"],f"{arm}/221 callback")
        want = dict(pre["actual"], **plan["expected"])
        equal(post["actual"],want,f"{arm}/221 immediate submitted readbacks")
        if arm == ARMS[1]:
            equal(plan["source_indices_zero_based"],[min(k+1,19) for k in range(20)],
                  f"{arm}/221 shift indices")
            require(post["actual"] != pre["actual"], f"{arm}/221 actual primal change")
        else:
            equal(post["actual"],pre["actual"],f"{arm}/221 read-only")
    return result


class Arm:
    """Hold exactly one solver process and a transaction log for its wire."""

    def __init__(self, out, name):
        self.name = name
        self.path = out / name
        self.path.mkdir()
        self.proc = None
        self.identity = None
        self.offset = 0
        self.sent = 0

    def collect(self):
        file = self.path/"backend.jsonl"
        if not file.exists():
            return []
        with file.open("rb") as reading:
            reading.seek(self.offset)
            data = reading.read()
        end = data.rfind(b"\n") + 1
        self.offset += end
        return [parse(row) for row in data[:end].splitlines()]

    def launch(self, elf, build_record, libs):
        require(self.proc is None, f"{self.name}/duplicate launch")
        save(self.path/"launch-intent.json",dict(launch_id=self.name, argv=[str(elf)],
             elf_sha256=build_record["elf_sha256"], monotonic_ns=time.monotonic_ns()))
        with (self.path/"stderr.log").open("xb") as log:
            self.proc = subprocess.Popen([str(elf)], cwd=self.path,
                env=dict(ENV,PAIR_ARM=self.name,CUDA_VISIBLE_DEVICES=""),
                stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,bufsize=0)
        save(self.path/"spawned.json",dict(launch_id=self.name,pid=self.proc.pid,
             monotonic_ns=time.monotonic_ns()))
        startup = []
        while not any(e["event"] == "ready" for e in startup):
            startup.extend(self.collect())
            left()
            require(self.proc.poll() is None, f"{self.name}/early exit")
            if not any(e["event"] == "ready" for e in startup):
                time.sleep(0.01)
        equal([e["event"] for e in startup], ["capsule_create","capsule_configured","ready"],
              f"{self.name}/startup")
        ready = startup[-1]
        self.capsule = ready["capsule"]
        require(self.capsule > 0, f"{self.name}/capsule")
        for event in startup:
            equal([event["arm"],event["pid"],event["capsule"],event["tick"],event["sequence"]],
                  [self.name,self.proc.pid,self.capsule,0,0],f"{self.name}/startup identity")
        equal(startup[1]["raw"],0,f"{self.name}/capsule configured")
        self.identity = mapped_identity(self.proc.pid,elf,build_record,libs,ready)
        save(self.path/"loaded.json",self.identity)

    def permit(self, proof):
        save(self.path/"permit.json",dict(arm=self.name,pid=self.proc.pid,sequence=45,tick=221,**proof))

    def request(self, line, tick):
        """Write one pipe-atomic offer and persist the raw response before comparing it."""
        require(self.sent < 45 and tick == TICKS[self.sent], f"{self.name}/next request")
        equal(proc_identity(self.proc.pid), {k:self.identity[k] for k in
              ("pid","start_ticks","executable")}, f"{self.name}/{tick}/process lifetime")
        seq = self.sent + 1
        item = self.path/f"{seq:02d}"
        item.mkdir()
        write(item/"offered.bin",line)
        save(item/"request.json",dict(launch_id=self.name,pid=self.proc.pid,
             start_ticks=self.identity["start_ticks"], tick=tick, sequence=seq,
             bytes=len(line), sha256=digest(line), monotonic_ns=time.monotonic_ns()))
        fd = self.proc.stdin.fileno()
        require(len(line) <= os.fpathconf(fd,"PC_PIPE_BUF"), f"{self.name}/{tick}/pipe atomicity")
        os.set_blocking(fd,False)
        if not select.select([], [fd], [], left())[1]:
            raise TimeoutError("stdin deadline")
        count = os.write(fd,line)
        save(item/"write.json",dict(bytes=count, monotonic_ns=time.monotonic_ns()))
        equal(count,len(line),f"{self.name}/{tick}/short pipe write")
        self.sent = seq
        append(self.path/"requests-wire.jsonl",line)
        response = bytearray()
        deadline = min(END,time.monotonic()+8)
        fd = self.proc.stdout.fileno()
        while not response.endswith(b"\n"):
            if not select.select([fd], [], [], max(0,deadline-time.monotonic()))[0]:
                raise TimeoutError(f"{self.name}/{tick}/response deadline")
            chunk = os.read(fd,8192)
            require(bool(chunk),f"{self.name}/{tick}/premature EOF")
            append(item/"read.bin",chunk)
            response.extend(chunk)
            require(len(response) <= 65536 and response.count(b"\n") <= 1,
                    f"{self.name}/{tick}/protocol framing")
        raw = bytes(response)
        append(self.path/"responses-wire.jsonl",raw)
        save(item/"response.json",dict(launch_id=self.name,pid=self.proc.pid,tick=tick,
             sequence=seq,sha256=digest(raw),bytes=len(raw),monotonic_ns=time.monotonic_ns()))
        events = self.collect()
        # Preserve an original protocol exception alongside the raw backend ledger.
        reply = parse(raw)
        if "error" in reply:
            diffs = [row for row in events if row["event"] == "difference"]
            if diffs:
                event = diffs[0]
                raise BoundaryError(f"{self.name}/{tick}/{event['field']}",
                                    event["expected"],event["observed"])
            raise BoundaryError(f"{self.name}/{tick}/diagnostic", "completed request", reply)
        result = receipts(events,self.capsule,line,self.name,self.proc.pid,tick,seq)
        equal(reply,result["response"],f"{self.name}/{tick}/raw response binding")
        return reply,result,events

    def close(self, completed):
        """Close the session before any further command, retaining even a killed exit."""
        if self.proc is None:
            return
        self.proc.stdin.close()
        try:
            rc = self.proc.wait(timeout=max(.01,min(1,END-time.monotonic())))
        except subprocess.TimeoutExpired:
            self.proc.kill()
            rc = self.proc.wait(timeout=1)
        save(self.path/"exit.json",dict(pid=self.proc.pid, launch_id=self.name,
             returncode=rc, time_ns=time.monotonic_ns()))
        raw = self.proc.stdout.read()
        self.proc.stdout.close()
        if raw:
            write(self.path/"extra-stdout.bin",raw)
        if completed:
            equal(rc,0,f"{self.name}/exit")
            equal(raw,b"",f"{self.name}/unrequested response")
            events = self.collect()
            equal([e["event"] for e in events],["capsule_free","capsule_free_pointer"],
                  f"{self.name}/capsule teardown")
            for e in events:
                equal([e["capsule"],e["pid"],e["tick"],e["sequence"]],
                      [self.capsule,self.proc.pid,221,45],f"{self.name}/teardown identity")


def counters(path):
    """Rebuild lower/upper counts from durable intents and receipts after any exit."""
    incomplete = set()

    def raw(file):
        try:
            return file.read_bytes()
        except FileNotFoundError:
            return b""

    def records(file):
        rows = raw(file).split(b"\n")
        if rows[-1]:
            incomplete.add(str(file.relative_to(path)))
        return rows[:-1]

    def metadata(file):
        try:
            value = read(file)
            if isinstance(value,dict):
                return value
        except FileNotFoundError:
            return {}
        except (ValueError,BoundaryError):
            pass
        incomplete.add(str(file.relative_to(path)))
        return {}

    events = []
    for row in records(path/"backend.jsonl"):
        try:
            event = parse(row)
            seq = event["sequence"]
            if (not isinstance(event["event"],str) or type(seq) is not int or
                    not 0 <= seq <= len(TICKS) or event["tick"] != (TICKS[seq-1] if seq else 0)):
                raise ValueError("invalid ledger coordinates")
        except (ValueError,BoundaryError,KeyError,TypeError):
            incomplete.add("backend.jsonl")
            break
        events.append(event)
    hist = collections.Counter(row["event"] for row in events)
    terminal = collections.Counter(row["event"] for row in events if row["tick"] == 221)
    requests = records(path/"requests-wire.jsonl")
    responses = records(path/"responses-wire.jsonl")
    accepted = {e["sequence"] for e in events if e["event"] == "request_accepted"}
    sent_min = sent_max = intents = 0
    received = []
    for seq in range(1,len(TICKS)+1):
        item = path/f"{seq:02d}"
        intent_path = item/"request.json"
        intent = metadata(intent_path)
        receipt = metadata(item/"write.json")
        metadata(item/"response.json")  # Raw pipe bytes establish receipt even if this sidecar tore.
        offered = raw(item/"offered.bin")
        length = len(offered) if offered.count(b"\n") == 1 and offered.endswith(b"\n") else None
        if length is None and intent.get("sequence") == seq and type(intent.get("bytes")) is int:
            length = intent["bytes"]
        written = receipt.get("bytes")
        count_known = type(written) is int and written >= 0 and length is not None
        has_intent = intent_path.is_file()
        proof = []
        if len(responses) >= seq:
            proof.append("responses-wire.jsonl")
        if records(item/"read.bin"):
            proof.append(f"{seq:02d}/read.bin")
        if proof:
            received.append(dict(sequence=seq,sources=proof))
        proved = (seq in accepted or seq <= len(requests) or bool(proof) or
                  (count_known and written == length))
        intents += has_intent or proved
        sent_min += proved
        sent_max += proved or (has_intent and not count_known)

    def process_receipt(name):
        receipt = metadata(path/name)
        return receipt.get("launch_id") == path.name and type(receipt.get("pid")) is int

    exited = int(process_receipt("exit.json"))
    spawned = int(process_receipt("spawned.json") or exited or bool(events) or sent_min > 0)
    launch_intent = int((path/"launch-intent.json").is_file() or spawned)
    return dict(reserved=1, launch_intents=launch_intent, started=[spawned,launch_intent],
                exits=exited, send_intents=intents, sent=[sent_min,sent_max],
                exit_bounds=[exited,launch_intent],
                responses=len(received), response_bounds=[len(received),sent_max],
                response_receipts=received, incomplete_evidence=sorted(incomplete),
                wrapper_arrivals=hist["wrapper_arrival"], forward_granted=hist["forward_granted"],
                real_attempts=[hist["real_return"], hist["real_call_intent"]-hist["real_not_called"]],
                real_returns=hist["real_return"], tick_221_receipts=dict(terminal),
                tick_221_real=[terminal["real_return"],terminal["real_call_intent"]-terminal["real_not_called"]])


def inspect_216(result, events, reference):
    receipt = one(events,"candidate_revalidated")
    c = receipt["candidate"]
    equal(c,result["candidate"],"216/revalidated candidate identity")
    equal([len(c["x"]),len(c["u"]),c["N"]],[21,20,20],"216/candidate shape")
    for rows, columns in ((c["x"],17),(c["u"],4)):
        require(all(len(row)==columns and all(type(x) is float and math.isfinite(x) for x in row)
                    for row in rows),"216/finite trajectory")
    require(type(c["cost"]) is float and math.isfinite(c["cost"]),"216/finite cost")
    equal(receipt["revalidation"]["status"],"VALIDATED_CANDIDATE","216/original verifier")
    equal(c["u"][0],reference["validated_u0"],"216/archive u0")
    equal(result["response"]["kkt_max"],1.967731089180802e-09,"216/KKT")
    return {k:receipt[k] for k in ("candidate","request","original","revalidation")}


def maxima(data):
    """Reduce the original nodewise values, retaining missing coordinates and signed values."""
    groups = {}

    def add(name, node, index, value, lo, hi, reason=None):
        item = groups.setdefault(name,dict(maximum=None,first_missing=None))
        if reason or not (type(value) in (float,int) and math.isfinite(value)):
            if item["first_missing"] is None:
                item["first_missing"] = dict(node_or_interval=node,index=index,
                                             value=value,reason=reason or "nonfinite")
            return
        violation = max(0.,0. if lo is None else lo-value,0. if hi is None else value-hi)
        best = item["maximum"]
        if best is None or violation > best["violation"] or (
                name == "raw_support_gap" and violation == best["violation"] and value < best["value"]):
            item["maximum"] = dict(violation=violation,node_or_interval=node,index=index,
                                   value=value,lower=lo,upper=hi)

    def bounds(name, node, values_, lo, hi):
        for j, (v,l,h) in enumerate(zip(values_,lo,hi)):
            add(name,node,j,v,l,h)

    bounds("z0",0,data["z0"],data["z0_lower"],data["z0_upper"])
    for row in data["nodes"]:
        k = row["node"]
        h_kind = "terminal42" if k == 20 else "path39"
        if "h" in row:
            bounds(h_kind,k,row["h"],row["h_lower"],row["h_upper"])
        else:
            add(h_kind,k,None,None,None,None,row["h_missing"])
        add("quaternion_norm",k,0,row["quaternion_signed_norm_error"],0.,0.)
        if "support_gaps" in row:
            for j,value in enumerate(row["support_gaps"]):
                add("raw_support_gap",k,j,value,0.,None)
        else:
            add("raw_support_gap",k,None,None,0.,None,row["support_gap_missing"])
        if k < 20:
            for key, size in (("rk4_defect",13),("control_memory_defect",4)):
                if key in row:
                    bounds(key,k,row[key],[0.]*size,[0.]*size)
                else:
                    add(key,k,None,None,0.,0.,row["rk4_missing"])
            bounds("control_bounds",k,row["control_value"],row["control_lower"],row["control_upper"])
    return groups


def describe_221(reply, result, events):
    attempt = result["attempts"][0]
    replay = one(events,"221_offline")
    if reply["status"] == "VALIDATED_CANDIDATE":
        validation = one(events,"candidate_revalidated")
        equal(validation["revalidation"]["status"], "VALIDATED_CANDIDATE", "221 candidate replay")
        equal(validation["candidate"]["u"][0],reply["control"],"221 candidate actual u0")
        phase = None
    elif attempt["curvature_guard_failed"]:
        phase = "curvature_guard"
    elif attempt["raw"] != 0:
        phase = "generated_backend_non_success"
    else:
        phase = "original_candidate_validation"
    return dict(response=reply,first_observable_failure=phase,
                attempt={k:attempt[k] for k in ("raw","qp_status","qp_iter","sqp_iterations",
                    "cache","cache_iterate","output_iterate","iterate_provenance","elapsed_s")},
                validation=result["validation"], maxima={k:maxima(replay[k]) for k in ("initial","final")})


def scientific_pair(out, archive_data, reference, elf, build_record, libs):
    """Execute the single preregistered pair and close pipes before publishing verdicts."""
    arms = [Arm(out,name) for name in ARMS]
    evidence = [archive_data[side] for side in ("left","right")]
    complete = set()
    summaries = {}
    candidates = {}
    hist = {arm.name:collections.Counter() for arm in arms}
    try:
        for arm in arms:
            arm.launch(elf,build_record,libs)
        require(arms[0].proc.pid != arms[1].proc.pid,"independent PID addresses")
        for i,tick in enumerate(TICKS[:-1]):
            for arm,(requests,production_responses,_) in zip(arms,evidence):
                reply,result,events = arm.request(requests[i],tick)
                equal(reply,parse(production_responses[i]),f"{arm.name}/{tick}/0005 response")
                equal(reply,reference[i]["response"],f"{arm.name}/{tick}/capture response")
                hist[arm.name][reply["raw_status"]] += 1
                if tick == 216:
                    candidate = inspect_216(result,events,reference[i])
                    receipt = one(events,"candidate_revalidated")
                    save(arm.path/"216-validated.json",dict(**candidate,pid=arm.proc.pid,
                         sequence=receipt["sequence"],request_sha256=digest(requests[i]),
                         start_ticks=arm.identity["start_ticks"],receipt=receipt))
                    candidates[arm.name] = candidate
        for arm in arms:
            equal(dict(hist[arm.name]),{0:37,4:4,2:3},f"{arm.name}/prefix distribution")
        equal(candidates[ARMS[0]],candidates[ARMS[1]],"216 complete paired candidate and validation")
        barrier = {arm.name:dict(start_ticks=arm.identity["start_ticks"],pid=arm.proc.pid,
                                 candidate_receipt_sha256=sha(arm.path/"216-validated.json"))
                   for arm in arms}
        save(out/"216-barrier.json",dict(sessions=barrier,next_wire_sha256=WIRE_SHA))
        a_before = None
        for arm,(requests,_,_) in zip(arms,evidence):
            proof = dict(prefix_barrier_sha256=sha(out/"216-barrier.json"),wire_sha256=WIRE_SHA)
            if a_before is not None:
                proof.update(A_before=a_before,A_response_sha256=sha(arms[0].path/"45/read.bin"))
            arm.permit(proof)
            reply,result,events = arm.request(requests[-1],221)
            if arm.name == ARMS[0]:
                equal(reply,reference[44]["response"],"A/221 control reproduction")
                equal(result["candidate"],None,"A/221 candidate")
                a_before = one(events,"221_before")["actual"]
            else:
                equal(one(events,"221_before")["actual"],a_before,"B/221 pre-overwrite equality")
            detail = describe_221(reply,result,events)
            save(arm.path/"221-summary.json",detail)
            summaries[arm.name] = detail
            complete.add(arm.name)
    except BaseException as exc:
        preserve_first_failure(out,exc)
        raise
    finally:
        closing = []
        for arm in arms:
            try:
                arm.close(arm.name in complete)
            except BaseException as exc:
                closing.append(exc)
        if closing:
            if sys.exc_info()[0] is None:
                raise closing[0]
            print(f"Secondary close errors: {closing!r}",file=sys.stderr)
    inventory = {arm.name:counters(arm.path) for arm in arms}
    save_receipt(out/"denominators.json",inventory)
    for arm in arms:
        counts = inventory[arm.name]
        equal([counts["started"],counts["exits"],counts["sent"],counts["responses"],
               counts["tick_221_real"],counts["incomplete_evidence"]],
              [[1,1],1,[45,45],45,[1,1],[]],f"{arm.name}/final denominator")
        require(counts["real_attempts"][0] == counts["real_attempts"][1] ==
                counts["forward_granted"] == counts["wrapper_arrivals"],f"{arm.name}/attempt denominator")
    a,b = [summaries[name]["response"] for name in ARMS]
    outcome = ("SHIFT_VALIDATED_AT_221" if b["status"] == "VALIDATED_CANDIDATE"
               else "SHIFT_DID_NOT_RESCUE_221")
    delta = b["kkt_max"]-a["kkt_max"] if b["kkt_max"] is not None else None
    return dict(outcome=outcome,experiment_key=KEY,tick=221,
                episodes=0,updates=0,physical_steps=0,commands_applied=0,scored_episodes=0,
                legal_pairs=0,wait_value_samples=0,training_gate=False,requests=90,
                prefix_responses=88,tick_221_real_calls=2,
                kkt_shift_minus_cold=delta,prefix_raw_counts=hist,arms=summaries,
                denominators=inventory,elf_sha256=build_record["elf_sha256"])


def software_check(build_path, elf, evidence, refs):
    """Exercise getters and binding logic with synthetic or copied data and zero solves."""
    request = parse(evidence["left"][0][0])
    ref = refs[0]
    observation = request["observation"]
    tick = observation["tick"]
    previous = request["previous_control"]
    prefix = dict(state=dict(causal=observation))
    arrived = dict(arrived=observation, record=dict(tick=tick,applied_control=previous))
    fixtures = [(dict(request,previous_control=[-1.,0.,0.,0.]),prefix,arrived,tick),
                (request,prefix,dict(arrived,record=dict(arrived["record"],tick=tick+1)),tick),
                (request,dict(state=dict(causal=dict(observation,tick=3))),arrived,tick),
                (dict(request,observation=dict(observation,tick=True)),prefix,arrived,tick)]
    for wrong in fixtures:
        try:
            bind_request(wrong[0],ref,*wrong[1:],"fixture")
        except BoundaryError:
            pass
        else:
            raise RuntimeError("misbinding fixture accepted")
    sketch = build_path/"getter-fixture"
    sketch.mkdir()
    run = subprocess.run([elf],cwd=sketch,env=dict(ENV,PAIR_ARM="software-fixture"),
                         stdin=subprocess.DEVNULL,capture_output=True,check=True,timeout=left())
    equal([run.stdout,run.stderr],[b"",b""],"no-experiment fixture streams")
    events = [parse(row) for row in (sketch/"backend.jsonl").read_bytes().splitlines()]
    equal([e["event"] for e in events],["capsule_create","capsule_configured","ready",
        "reset_call","reset_return","fixture_getters","fixture_deadline",
        "capsule_free","capsule_free_pointer"],
        "fixture lifecycle with zero wrapper entries")
    fixture = one(events,"fixture_getters")
    equal(fixture["actual"]["N"],20,"fixture N")
    equal([len(node["h"]) for node in fixture["synthetic_offline"]["nodes"]],
          [39]*20+[42],"generated offline constraint dimensions")
    metrics = maxima(fixture["synthetic_offline"])
    require(all(metric["first_missing"] is None for metric in metrics.values()),
            "finite synthetic offline fixture")
    equal(metrics["rk4_defect"]["maximum"]["violation"],0.0,"synthetic rollout defect")
    crash = build_path/"crash-fixture"
    crash.mkdir()
    save(crash/"launch-intent.json",dict(launch_id=ARMS[0]))
    (crash/"45").mkdir()
    save(crash/"45/request.json",dict(bytes=908,sequence=45))
    write(crash/"backend.jsonl",b"".join(json.dumps(e).encode()+b"\n" for e in [
        dict(event="request_accepted",tick=221,sequence=45),
        dict(event="wrapper_arrival",tick=221,sequence=45),
        dict(event="forward_granted",tick=221,sequence=45),
        dict(event="real_call_intent",tick=221,sequence=45)]) + b'{"torn":')
    counts = counters(crash)
    equal([counts[k] for k in ("started","sent","tick_221_real","real_returns")],
          [[1,1],[1,1],[0,1],0],"torn-ledger denominator fixture")
    pipe = build_path/"pipe-fixture"
    item = pipe/"01"
    item.mkdir(parents=True)
    offer = b'{"fixture":true}\n'
    reply = b'{"fixture":"reply"}\n'
    write(item/"offered.bin",offer)
    save(item/"request.json",dict(sequence=1,bytes=len(offer)))
    save(item/"write.json",dict(bytes=len(offer)))
    write(item/"read.bin",reply[:-1])
    counts = counters(pipe)
    equal([counts["sent"],counts["response_bounds"]],[[1,1],[0,1]],"partial read bounds")
    append(item/"read.bin",reply[-1:])
    equal(counters(pipe)["responses"],1,"complete read before aggregate or metadata")
    write(pipe/"responses-wire.jsonl",reply)
    counts = counters(pipe)
    equal([counts["sent"],counts["response_bounds"]],[[1,1],[1,1]],"raw response counted once")
    for filename in ("request.json","write.json"):
        file = item/filename
        original = file.read_bytes()
        file.write_bytes(original[:4])
        counts = counters(pipe)
        equal([counts["sent"],counts["response_bounds"],counts["incomplete_evidence"]],
              [[1,1],[1,1],[f"01/{filename}"]],f"torn {filename} with raw response")
        file.write_bytes(original)
    (item/"read.bin").unlink()
    equal(counters(pipe)["responses"],1,"aggregate proves response without sidecar")
    (pipe/"responses-wire.jsonl").unlink()
    (item/"write.json").write_bytes(b'{"bytes":')
    counts = counters(pipe)
    equal([counts["sent"],counts["response_bounds"]],[[0,1],[0,1]],"unconfirmed pipe write bounds")
    for value in ("original failure","later failure"):
        try:
            raise BoundaryError("fixture",True,value)
        except BoundaryError as exc:
            preserve_first_failure(pipe,exc)
    save_receipt(pipe/"denominators.json",counters(pipe))
    equal(read(pipe/"first-failure.json")["detail"]["observed"],"original failure",
          "first failure preserved alongside recovered denominators")
    print("软件检查通过：20 个冻结输入、双臂封存管道与 45 个因果边界；"
          "4 个错绑拒绝、累计截止、原始管道与截断回执计数；"
          "无后端调用的 N20 重置、读口及 39/42 约束复算夹具。")


def serializable(value):
    """Represent raw byte differences losslessly in the failure receipt."""
    if isinstance(value,bytes):
        return dict(bytes=len(value),hex=value.hex())
    return value


def preserve_first_failure(out, exc):
    """Publish the first error independently of teardown and denominator recovery."""
    target = out/"first-failure.json"
    if target.exists():
        return
    detail = exc.detail if isinstance(exc,BoundaryError) else dict(error=str(exc))
    try:
        save_receipt(target,dict(detail={k:serializable(v) for k,v in detail.items()},
             error_type=type(exc).__name__,traceback=traceback.format_exc(),episodes=0,updates=0))
    except Exception as error:
        print(f"First failure receipt: {error!r}",file=sys.stderr)


def cancelled(_signum, _frame):
    raise TimeoutError("stage deadline or T3 termination")


def main():
    global END
    END = time.monotonic()+598
    check_only = sys.argv[1:] == ["--check"]
    require(check_only or len(sys.argv) == 1,"stage CLI")
    if check_only:
        reg,cmake,archive,libs = registration(STAGE/"registration.json")
        evidence,reference = archives(cmake,archive,libs)
        with tempfile.TemporaryDirectory(prefix="otter0006-",dir="/tmp") as folder:
            work = Path(folder)
            report = work/"build-evidence"
            report.mkdir()
            elf,token,_ = build(cmake,libs,work,report)
            software_check(work,elf,evidence,reference)
            print(f"0006-build-sha256:{token}")
        return 0

    out = Path(os.environ["RL_OUT"])
    equal(out,STAGE/"output","formal output")
    signal.signal(signal.SIGALRM,cancelled)
    signal.signal(signal.SIGTERM,cancelled)
    signal.setitimer(signal.ITIMER_REAL,left())
    try:
        contract = Path(os.environ["RL_CONTRACT"])
        reg,cmake,archive,libs = registration(contract)
        binding = authority(reg,out,Path(os.environ["RL_REPO"]),contract)
        save(out/"owner-claim.json",dict(experiment_key=KEY,launch_ids=ARMS,
             attempts_allowed_per_arm=1,max_requests_per_arm=45,max_221_per_arm=1,
             pid=os.getpid(),monotonic_ns=time.monotonic_ns()))
        evidence,reference = archives(cmake,archive,libs)
        provenance = out/"source-records"
        provenance.mkdir()
        write(provenance/"capture-responses.jsonl",(archive/"responses.jsonl").read_bytes())
        for side,(requests,replies,_) in evidence.items():
            write(provenance/f"{side}-production-requests.jsonl",b"".join(requests[:44]))
            write(provenance/f"{side}-production-responses.jsonl",b"".join(replies))
            write(provenance/f"{side}-production-pre-reserve.bin",requests[-1])
        save(out/"archive-binding.json",dict(inputs=reg["inputs"],archive=str(archive),
             rows=dict(responses=45,prefix=222,arrived=221),wire_221_bytes=908,
             wires_221={side:digest(arm[0][-1]) for side,arm in evidence.items()},
             seals={side:sha(arm[2]) for side,arm in evidence.items()},
             readback_scope={"parameters":"ocp_nlp_in_get p and external function pointer binding",
                 "callback_and_attempt_initial":"pre-overwrite sampled output and submitted parameter values",
                 "private_SQP_QP_memory":"no public readback; isolation supported by same lifecycle, "
                     "matched reset(capsule,1), ordered identical responses, and x/u-only interception"}))
        build_out = out/"build"
        build_out.mkdir()
        with tempfile.TemporaryDirectory(prefix="otter0006-",dir="/tmp") as folder:
            elf,token,build_record = build(cmake,libs,Path(folder),build_out)
            equal(token,binding,"independently reviewed build")
            result = scientific_pair(out,evidence,reference,elf,build_record,libs)
        left()
        save(out/"result.json",result)
        return 0
    except BaseException as exc:
        signal.setitimer(signal.ITIMER_REAL,0)
        preserve_first_failure(out,exc)
        try:
            if (out/"owner-claim.json").is_file() and not (out/"denominators.json").exists():
                save_receipt(out/"denominators.json",{name:counters(out/name) for name in ARMS})
        except Exception as error:
            print(f"Denominator recovery: {error!r}",file=sys.stderr)
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
