"""Shared local Isaac bootstrap and checked worker protocol for v2 command-line entrypoints."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

OTTER_PPO_ID = "landing-v2-otter-bounded-ppo-20261125-01"
OTTER_PPO_V2_ID = "landing-v2-otter-bounded-ppo-20261125-02"
OTTER_PPO_V3_ID = "landing-v2-otter-bounded-ppo-20261126-03"
OTTER_PPO_V4_ID = "landing-v2-otter-bounded-ppo-20261126-04"
OTTER_PPO_IDS = (OTTER_PPO_ID, OTTER_PPO_V2_ID, OTTER_PPO_V3_ID, OTTER_PPO_V4_ID)
OTTER_REGISTRATION = Path("/home/wlsea1/.devspace/worktrees/quadcopter_waypoint-3cc8ef01/.dual_ai_runtime/rl_campaign/otter069_owner_registration.json")
OTTER_V2_REGISTRATION = Path("/home/wlsea1/.devspace/worktrees/quadcopter_waypoint-3cc8ef01/.dual_ai_runtime/rl_campaign/otter079_owner_registration.json")
OTTER_V3_REGISTRATION = Path("/home/wlsea1/.devspace/worktrees/quadcopter_waypoint-3cc8ef01/.dual_ai_runtime/rl_campaign/otter091_owner_registration.json")
OTTER_V4_REGISTRATION = Path("/home/wlsea1/.devspace/worktrees/quadcopter_waypoint-3cc8ef01/.dual_ai_runtime/rl_campaign/otter095_owner_registration.json")
OTTER_OWNER_BUDGET = {
    "starts": 1, "num_envs": 16, "updates": 5, "transitions": 5120,
    "adam_steps": 25, "public_steps": 320, "native_solves": 1282,
    "environment_samples": 20512, "parent_forward_calls": 64,
    "parent_forward_rows": 131072, "worker_forward_calls": 960,
    "worker_forward_rows": 1966080, "natural_episode_completions_max": 5120,
    "evaluation": 0, "wall_seconds": 180, "retries": 0,
}
OTTER_V3_OWNER_BUDGET = {
    "starts": 1, "num_envs": 16, "updates": 20, "transitions": 20480,
    "adam_steps": 100, "public_steps": 1280, "native_solves": 5122,
    "environment_samples": 81952, "parent_forward_calls": 64,
    "parent_forward_rows": 131072, "worker_forward_calls": 3840,
    "worker_forward_rows": 7864320, "natural_episode_completions_max": 20480,
    "evaluation": 0, "wall_seconds": 600, "retries": 0,
}
OTTER_V4_OWNER_BUDGET = {
    "starts": 1, "num_envs": 16, "updates": 80, "transitions": 81920,
    "adam_steps": 400, "public_steps": 5120, "native_solves": 20482,
    "environment_samples": 327712, "parent_forward_calls": 64,
    "parent_forward_rows": 131072, "worker_forward_calls": 15360,
    "worker_forward_rows": 31457280, "natural_episode_completions_max": 81920,
    "evaluation": 0, "wall_seconds": 600, "retries": 0,
}


def otter_owner_budget(protocol_id):
    """Return the immutable owner budget for an exact registered protocol ID."""
    if protocol_id == OTTER_PPO_V3_ID:
        return OTTER_V3_OWNER_BUDGET
    if protocol_id == OTTER_PPO_V4_ID:
        return OTTER_V4_OWNER_BUDGET
    if protocol_id in (OTTER_PPO_ID, OTTER_PPO_V2_ID):
        return OTTER_OWNER_BUDGET
    raise ValueError("Unknown Otter protocol ID")


def otter_authority_paths(protocol_id):
    """Return the canonical config and registration paths for an exact Otter ID."""
    if protocol_id == OTTER_PPO_ID:
        return (ROOT / "configs/landing_v2/experiment_otter_bounded_ppo_v1.yaml",
                OTTER_REGISTRATION)
    if protocol_id == OTTER_PPO_V2_ID:
        return (ROOT / "configs/landing_v2/experiment_otter_bounded_ppo_v2.yaml",
                OTTER_V2_REGISTRATION)
    if protocol_id == OTTER_PPO_V3_ID:
        return (ROOT / "configs/landing_v2/experiment_otter_bounded_ppo_v3.yaml",
                OTTER_V3_REGISTRATION)
    if protocol_id == OTTER_PPO_V4_ID:
        return (ROOT / "configs/landing_v2/experiment_otter_bounded_ppo_v4.yaml",
                OTTER_V4_REGISTRATION)
    raise ValueError("Unknown Otter protocol ID")


class OtterOwnerDeadline:
    """Track a selected immutable Otter owner deadline using a monotonic clock."""

    def __init__(self, started_at, *, clock=time.monotonic, wall_seconds=None):
        """Create a deadline from a finite start and an optional frozen duration."""
        if (isinstance(started_at, bool) or not isinstance(started_at, (int, float))
                or not math.isfinite(started_at)):
            raise TypeError("Otter deadline start must be a finite number")
        duration = OTTER_OWNER_BUDGET["wall_seconds"] if wall_seconds is None else wall_seconds
        if type(duration) is not int or duration not in (180, 600):
            raise ValueError("Otter deadline duration differs from a frozen budget")
        self.deadline = started_at + duration
        self.clock = clock

    def remaining(self, reserve=0.0):
        """Return usable seconds after reserve, raising when the deadline is exhausted."""
        if (isinstance(reserve, bool) or not isinstance(reserve, (int, float))
                or not math.isfinite(reserve)):
            raise TypeError("Otter deadline reserve must be a finite number")
        if reserve < 0:
            raise ValueError("Otter deadline reserve cannot be negative")
        current = self.clock()
        if (isinstance(current, bool) or not isinstance(current, (int, float))
                or not math.isfinite(current)):
            raise TypeError("Otter deadline clock must return a finite number")
        remaining = self.deadline - current - reserve
        if remaining <= 0:
            raise TimeoutError("Otter owner deadline exhausted")
        return remaining


def run_otter_worker(argv, environment, deadline, *, run=subprocess.run):
    """Run one Otter worker with two seconds reserved for fail-closed settlement."""
    return run(argv, env=environment, timeout=deadline.remaining(2.0))


def validate_otter_registration(registration, *, candidate_sha, protocol_sha256,
                                archive_manifest_sha256, entrypoint, cwd, argv,
                                output_dir, dependency_receipt, protocol_id=None):
    """Return true when registration exactly matches the supplied authority facts.

    The keyword arguments are independently derived repository, content, invocation,
    path, and dependency identities. Invalid types or values fail closed.
    """
    facts = {
        "candidate_sha": candidate_sha, "protocol_sha256": protocol_sha256,
        "archive_manifest_sha256": archive_manifest_sha256, "entrypoint": entrypoint,
        "cwd": cwd, "argv": argv, "output_dir": output_dir,
        "dependency_receipt": dependency_receipt,
    }
    if type(registration) is not dict or set(registration) != {
            *facts, "budget", "admission"}:
        raise ValueError("Otter registration keys differ")
    if re.fullmatch(r"[0-9a-f]{40}", candidate_sha or "") is None:
        raise ValueError("Otter candidate SHA is invalid")
    for value in (protocol_sha256, archive_manifest_sha256):
        if type(value) is not str or re.fullmatch(r"[0-9a-f]{64}", value) is None:
            raise ValueError("Otter content digest is invalid")
    if any(type(value) is not str or not Path(value).is_absolute()
           for value in (entrypoint, cwd, output_dir)):
        raise ValueError("Otter authority paths must be absolute strings")
    if type(argv) is not list or any(type(value) is not str for value in argv):
        raise TypeError("Otter argv must be a list of strings")
    if (type(dependency_receipt) is not dict
            or set(dependency_receipt) != {"version", "modules"}
            or type(dependency_receipt.get("version")) is not str
            or type(dependency_receipt.get("modules")) is not dict
            or any(type(key) is not str or type(value) is not str
                   for key, value in dependency_receipt["modules"].items())):
        raise ValueError("Otter dependency receipt is invalid")
    expected_budget = otter_owner_budget(protocol_id) if protocol_id else OTTER_OWNER_BUDGET
    budget = registration.get("budget")
    if (type(budget) is not dict or set(budget) != set(expected_budget)
            or any(type(value) is not int for value in budget.values())):
        raise TypeError("Otter registration budget is not exact typed integers")
    expected = {**facts, "budget": expected_budget, "admission": "OWNER_APPROVED"}
    if registration != expected:
        raise ValueError("Otter registration differs from actual authority facts")
    return True


def claim_otter_receipt(path, payload):
    """Durably create payload at path and return true, rejecting every replay."""
    with Path(path).open("x") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    return True


def canonical_otter_output(protocol, output_dir):
    """Return the fixed absolute Otter output path after rejecting every alias."""
    if not isinstance(output_dir, Path) or not output_dir.is_absolute():
        raise TypeError("Otter output must be an absolute Path")
    output_root = protocol.get("output_root")
    if type(output_root) is not str:
        raise ValueError("Otter output root is invalid")
    fixed = ROOT / output_root / "fixed"
    # Both comparisons are required: lexical equality rejects '..' spellings,
    # while resolved equality rejects symlinked destinations or ancestors.
    if output_dir != fixed or output_dir.resolve() != fixed:
        raise ValueError("Otter output path is not canonical")
    return fixed


def _otter_authority_facts(protocol, args, dependency_preflight):
    """Return actual authority facts for protocol and args using dependency_preflight."""
    output = canonical_otter_output(protocol, args.output_dir)
    root = ROOT.resolve()
    if Path.cwd().resolve() != root:
        raise ValueError("Otter owner must run from the candidate root")
    status = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no"], cwd=root,
        check=True, capture_output=True, text=True).stdout
    if status:
        raise ValueError("Otter candidate tracked tree is dirty")
    candidate_sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, check=True,
        capture_output=True, text=True).stdout.strip()
    protocol_path, _ = otter_authority_paths(protocol.get("protocol_id"))
    protocol_path = protocol_path.resolve()
    if Path(args.experiment).resolve() != protocol_path:
        raise ValueError("Otter protocol path is not canonical")
    protocol_sha256 = hashlib.sha256(protocol_path.read_bytes()).hexdigest()
    vessel = protocol.get("vessel_motion")
    if type(vessel) is not dict:
        raise ValueError("Otter vessel-motion protocol is missing")
    manifest_path = Path(vessel["archive_repository"]).resolve() / vessel["manifest_path"]
    archive_manifest_sha256 = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    if archive_manifest_sha256 != vessel.get("manifest_sha256"):
        raise ValueError("Otter archive manifest differs from the frozen protocol")
    facts = {
        "candidate_sha": candidate_sha, "protocol_sha256": protocol_sha256,
        "archive_manifest_sha256": archive_manifest_sha256,
        "entrypoint": str((root / "scripts/landing/train.py").resolve()),
        "cwd": str(root), "argv": list(sys.argv[1:]),
        "output_dir": str(output),
        "dependency_receipt": dependency_preflight(),
    }
    if Path(sys.argv[0]).resolve() != Path(facts["entrypoint"]):
        raise ValueError("Otter entrypoint differs from train.py")
    return facts


def _otter_protocol_args(extra):
    """Load the optional protocol using only the pre-Kit argument surface."""
    if not extra:
        return None, None
    parser = common_parser(extra)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--device", default="cpu")
    checked, _ = parser.parse_known_args()
    if not checked.experiment:
        return checked, None
    from quadcopter_waypoint.landing_v2.learning_guard import load_protocol
    return checked, load_protocol(checked.experiment)


def validate_otter_ppo_worker(protocol, args, dependency_preflight):
    """Bind an Otter worker to the exclusive owner receipt before Kit construction."""
    protocol_id = protocol.get("protocol_id")
    if protocol_id not in OTTER_PPO_IDS:
        return False
    _, registration_path = otter_authority_paths(protocol_id)
    output = canonical_otter_output(protocol, args.output_dir)
    facts = _otter_authority_facts(protocol, args, dependency_preflight)
    registration_bytes = registration_path.read_bytes()
    registration = json.loads(registration_bytes)
    validate_otter_registration(registration, protocol_id=protocol_id, **facts)
    parent = output.parent
    owner = json.loads((parent / "otter_owner_start.json").read_text())
    expected = {**facts, "protocol_id": protocol_id, "owner_pid": os.getppid(),
                "registration_sha256": hashlib.sha256(registration_bytes).hexdigest()}
    if owner != expected:
        raise ValueError("Otter worker authority or parent PID differs")
    claim_otter_receipt(parent / "otter_worker_start.json",
                        {**facts, "protocol_id": protocol_id,
                         "owner_pid": os.getppid(), "worker_pid": os.getpid(),
                         "registration_sha256": expected["registration_sha256"]})
    return True


def admit_otter_ppo_owner(protocol, args, dependency_preflight):
    """Validate preregistered Otter authority and persist one exclusive spawn receipt."""
    protocol_id = protocol.get("protocol_id")
    if protocol_id not in OTTER_PPO_IDS:
        return False
    _, registration_path = otter_authority_paths(protocol_id)
    output = canonical_otter_output(protocol, args.output_dir)
    facts = _otter_authority_facts(protocol, args, dependency_preflight)
    registration_bytes = registration_path.read_bytes()
    registration = json.loads(registration_bytes)
    validate_otter_registration(registration, protocol_id=protocol_id, **facts)
    owner = output.parent / "otter_owner_start.json"
    worker = output.parent / "otter_worker_start.json"
    if (output.exists() or owner.exists() or worker.exists()
            or (output.parent / "budget.json").exists()):
        raise FileExistsError("Otter output, ledger, or exclusive receipt already exists")
    output.parent.mkdir(parents=True, exist_ok=True)
    if (output.exists() or owner.exists() or worker.exists()
            or (output.parent / "budget.json").exists()):
        raise FileExistsError("Otter output, ledger, or exclusive receipt already exists")
    claim_otter_receipt(owner, {**facts, "protocol_id": protocol_id,
                                "owner_pid": os.getpid(),
                                "registration_sha256": hashlib.sha256(
                                    registration_bytes).hexdigest()})
    return True


class OtterForwardHooks:
    """Guard stock policy forwards and persist charged return receipts."""

    def __init__(self, budget, base_type, expected_type, tensor_type, admit):
        """Store the ledger, exact runtime types, admission callback, and reservations."""
        self.budget = budget
        self.base_type = base_type
        self.expected_type = expected_type
        self.tensor_type = tensor_type
        self.admit = admit
        self.reservations = {}

    def reserve(self, module, inputs):
        """Charge a validated stock policy input before its model body executes."""
        if not isinstance(module, self.base_type):
            return
        if type(module) is not self.expected_type:
            raise TypeError("Unknown policy model type")
        key = id(module)
        if key in self.reservations:
            raise RuntimeError("Overlapping policy forward reservation")
        if type(inputs) is not tuple or len(inputs) != 1 or type(inputs[0]) is not dict:
            raise TypeError("Policy forward requires one positional input dictionary")
        observation = inputs[0].get("obs")
        if (type(observation) is not self.tensor_type or observation.ndim != 2
                or len(observation.shape) != 2 or type(observation.shape[0]) is not int
                or observation.shape[0] <= 0 or observation.shape[1] != 39):
            raise ValueError("Policy observation must be a positive batch of 39 columns")
        rows = observation.shape[0]
        self.budget.calls, self.budget.rows = self.admit(
            self.budget.calls, self.budget.rows, rows,
            self.budget.call_cap, self.budget.row_cap)
        # Install the reservation before persistence so an I/O failure cannot
        # permit a second forward or refund already charged counters.
        self.reservations[key] = rows
        self.budget._write("reserved", rows)

    def returned(self, module, _inputs, output):
        """Close one reservation as returned or failed without refunding its charge."""
        if type(module) is not self.expected_type:
            return
        key = id(module)
        if key not in self.reservations:
            return
        rows = self.reservations.pop(key)
        # This records only the module return, never downstream training success.
        self.budget._write("returned" if type(output) is dict else "failed", rows)


def install_otter_forward_budget(protocol, output_dir, role):
    """Install a type-filtered global pre/post hook before any Otter model is built."""
    if not protocol or protocol.get("protocol_id") not in OTTER_PPO_IDS:
        return None
    import torch
    from rl_games.algos_torch.models import BaseModelNetwork, ModelA2CContinuousLogStd
    from quadcopter_waypoint.landing_v2.cuda_learner_pilot_v1 import (
        OtterForwardBudget, admit_otter_forward)
    output = canonical_otter_output(protocol, output_dir)
    limits = protocol["forward_budget"]
    budget = OtterForwardBudget(output / "forward_receipts.jsonl", role,
                                limits[f"{role}_calls"], limits[f"{role}_rows"])
    hooks = OtterForwardHooks(budget, BaseModelNetwork,
                              ModelA2CContinuousLogStd.Network, torch.Tensor,
                              admit_otter_forward)
    budget.pre_handle = torch.nn.modules.module.register_module_forward_pre_hook(hooks.reserve)
    budget.post_handle = torch.nn.modules.module.register_module_forward_hook(
        hooks.returned, always_call=True)
    return budget


def validate_otter_settlement(*, summary, ledger, physics, solves, forwards,
                              optimizer, updates, checkpoints, artifact_hashes,
                              exit_code, owner_budget=None):
    """Reconcile raw Otter receipts in memory and return observed consumption.

    All arguments must be decoded production evidence. The function fails closed,
    while valid receipt prefixes remain observable as conservative consumption.
    """
    errors = []
    dose = OTTER_OWNER_BUDGET if owner_budget is None else owner_budget
    if dose not in (OTTER_OWNER_BUDGET, OTTER_V3_OWNER_BUDGET, OTTER_V4_OWNER_BUDGET):
        raise ValueError("Otter settlement budget is not frozen")
    update_limit = dose["updates"]
    transition_limit = dose["transitions"]
    optimizer_limit = dose["adam_steps"]
    public_limit = dose["public_steps"]
    native_limit = dose["native_solves"]

    def require(condition, message):
        """Record one settlement diagnostic when an invariant is false."""
        if not condition:
            errors.append(message)

    collections = (physics, solves, forwards, optimizer, updates, checkpoints)
    require(type(summary) is dict, "summary is not an object")
    require(type(ledger) is dict, "ledger is not an object")
    for name, rows in zip(("physics", "solves", "forwards", "optimizer",
                           "updates", "checkpoints"), collections):
        require(type(rows) is list and bool(rows), f"{name} receipts are missing")
    require(type(artifact_hashes) is dict, "artifact hashes are missing")
    physics_rows = physics if type(physics) is list else []
    valid_physics_counts = []
    valid_public_counts = []
    for row in physics_rows:
        if (type(row) is not dict
                or type(row.get("native_solves")) is not int
                or row["native_solves"] < 0
                or type(row.get("environment_samples")) is not int
                or row["environment_samples"] != row["native_solves"] * 16
                or type(row.get("public_step_calls")) is not int
                or row["public_step_calls"] < 0):
            break
        valid_physics_counts.append(row["native_solves"])
        valid_public_counts.append(row["public_step_calls"])
    physics_observed = max(valid_physics_counts, default=0)
    public_observed = max(valid_public_counts, default=0)

    if type(summary) is dict:
        require(summary.get("run_completed") is True, "worker did not complete")
        for key in ("runtime_error", "environment_close_error", "app_close_error",
                    "physics_finalize_error", "summary_error"):
            require(not summary.get(key), f"summary reports {key}")
        for key, expected in (("actual_transitions", transition_limit),
                              ("completed_updates", update_limit),
                              ("optimizer_steps", optimizer_limit)):
            require(type(summary.get(key)) is int and summary.get(key) == expected,
                    f"summary {key} differs")
    require(type(exit_code) is int and exit_code == 0, "worker exit is nonzero")

    arm = None
    evaluation = None
    if type(ledger) is dict:
        try:
            arm = ledger["arms"]["fixed"]
            evaluation = ledger["evaluation"]
        except (KeyError, TypeError):
            errors.append("ledger fixed arm or evaluation is missing")
    expected_arm = {
        "training_starts": 1, "update_attempts": update_limit,
        "reserved_transitions": transition_limit, "step_calls": public_limit,
        "actual_transitions": transition_limit, "completed_updates": update_limit,
        "optimized_transitions": transition_limit, "optimizer_steps": optimizer_limit,
        "optimizer_step_attempts": optimizer_limit, "last_guard_passed_update": update_limit,
    }
    if type(arm) is dict:
        for key, expected in expected_arm.items():
            require(type(arm.get(key)) is int and arm.get(key) == expected,
                    f"ledger {key} differs")
        require(arm.get("status") == "BUDGET_COMPLETE", "ledger arm is incomplete")
    else:
        require(False, "ledger fixed arm is invalid")
    if type(evaluation) is dict:
        for key in ("episode_attempts", "reserved_transitions", "step_calls",
                    "actual_transitions"):
            require(type(evaluation.get(key)) is int and evaluation.get(key) == 0,
                    f"evaluation {key} is nonzero")
        require(evaluation.get("panels") == {}, "evaluation panels are nonempty")
    else:
        require(False, "evaluation ledger is invalid")

    expected_physics = []
    expected_physics.extend([
        ("callback", 1, 0, 1, None, None),
        ("callback", 2, 0, 1, None, None),
        ("startup", 2, 0, 0, 0, 2),
    ])
    for step in range(1, public_limit + 1):
        expected_physics.extend(("callback", native, step, 1, None, None)
                                for native in range(3 + 4 * (step - 1), 3 + 4 * step))
        expected_physics.append(("step", 2 + 4 * step, step, 4, 4, 2 + 4 * step))
    expected_physics.append(("final", native_limit, public_limit, 0, 0, native_limit))
    require(len(physics_rows) == len(expected_physics), "physics sequence length differs")
    if len(physics_rows) == len(expected_physics):
        for row, expected in zip(physics_rows, expected_physics):
            if type(row) is not dict:
                errors.append("physics row is not an object")
                break
            actual = tuple(row.get(key) for key in
                           ("event", "native_solves", "public_step_calls",
                            "native_delta", "sdk_delta", "sdk_step_index"))
            numeric = ("native_solves", "environment_samples", "public_step_calls",
                       "native_delta")
            exact_types = all(type(row.get(key)) is int for key in numeric)
            exact_types = exact_types and (row.get("sdk_delta") is None
                                            or type(row.get("sdk_delta")) is int)
            exact_types = exact_types and (row.get("sdk_step_index") is None
                                            or type(row.get("sdk_step_index")) is int)
            if (not exact_types or actual != expected
                    or row.get("environment_samples") != expected[1] * 16
                    or row.get("returned") is not True or row.get("error") is not None):
                errors.append("physics sequence is corrupt")
                break

    solve_rows = solves if type(solves) is list else []
    require(len(solve_rows) == native_limit * 2, "solve receipt count differs")
    solves_reserved = 0
    solves_completed = 0
    reserved_dt = None
    for row in solve_rows:
        event = "reserve" if reserved_dt is None else "complete"
        n = solves_reserved + 1 if event == "reserve" else solves_reserved
        dt = row.get("dt") if type(row) is dict else None
        valid = (type(row) is dict and row.get("event") == event
                 and type(row.get("reserved")) is int and row["reserved"] == n
                 and type(row.get("completed")) is int
                 and row["completed"] == solves_completed + (event == "complete")
                 and type(row.get("limit")) is int and row["limit"] == native_limit
                 and type(dt) in (int, float) and math.isfinite(dt)
                 and abs(dt - 0.01) <= 1e-9 and not row.get("denied"))
        if event == "complete":
            valid = valid and dt == reserved_dt
        if not valid:
            errors.append("solve receipts are corrupt")
            break
        if event == "reserve":
            solves_reserved += 1
            reserved_dt = dt
        else:
            solves_completed += 1
            reserved_dt = None

    # Completion and reservation are separate evidence: an outstanding reserve
    # is charged, but it must never be reported as a completed physics solve.
    native_observed = max(solves_completed, physics_observed)
    environment_observed = native_observed * 16

    forward_rows = forwards if type(forwards) is list else []
    role_state = {"parent": [0, 0, None], "worker": [0, 0, None]}
    caps = {"parent": (dose["parent_forward_calls"], dose["parent_forward_rows"]),
            "worker": (dose["worker_forward_calls"], dose["worker_forward_rows"])}
    forwards_valid = bool(forward_rows)
    for row in forward_rows:
        if type(row) is not dict or row.get("role") not in role_state:
            forwards_valid = False
            break
        role = row["role"]
        calls, total_rows, pending = role_state[role]
        batch = row.get("batch_rows")
        if (row.get("event") == "reserved" and pending is None
                and type(batch) is int and batch > 0
                and type(row.get("calls")) is int and type(row.get("rows")) is int
                and type(row.get("call_cap")) is int and type(row.get("row_cap")) is int
                and row.get("calls") == calls + 1
                and row.get("rows") == total_rows + batch
                and row.get("call_cap") == caps[role][0]
                and row.get("row_cap") == caps[role][1]
                and calls + 1 <= caps[role][0]
                and total_rows + batch <= caps[role][1]):
            role_state[role] = [calls + 1, total_rows + batch, batch]
        elif (row.get("event") == "returned" and pending is not None
              and type(row.get("calls")) is int and type(row.get("rows")) is int
              and type(row.get("call_cap")) is int and type(row.get("row_cap")) is int
              and row.get("calls") == calls and row.get("rows") == total_rows
              and batch == pending and row.get("call_cap") == caps[role][0]
              and row.get("row_cap") == caps[role][1]):
            role_state[role][2] = None
        else:
            forwards_valid = False
            break
    require(forwards_valid and role_state["parent"][0] > 0
            and role_state["worker"][0] >= public_limit
            and all(state[2] is None for state in role_state.values()),
            "forward receipts are incomplete or corrupt")

    optimizer_rows = optimizer if type(optimizer) is list else []
    require(len(optimizer_rows) == optimizer_limit, "optimizer receipt count differs")
    if len(optimizer_rows) == optimizer_limit:
        require(all(type(row) is dict and type(row.get("epoch")) is int
                    and row.get("epoch") == index // 5 + 1
                    and type(row.get("step_in_update")) is int
                    and row.get("step_in_update") == index % 5 + 1
                    and row.get("lr") == [3e-5]
                    for index, row in enumerate(optimizer_rows)),
                "optimizer receipts are corrupt")

    update_rows = updates if type(updates) is list else []
    require(len(update_rows) == update_limit, "update receipt count differs")
    if len(update_rows) == update_limit:
        for index, row in enumerate(update_rows, 1):
            budget = row.get("budget") if type(row) is dict else None
            valid = (type(row) is dict and type(row.get("epoch")) is int
                     and row.get("epoch") == index
                     and type(row.get("transitions")) is int
                     and row.get("transitions") == index * 1024
                     and type(row.get("completed_updates")) is int
                     and row.get("completed_updates") == index
                     and row.get("profile") == "otter_source_batched_v1"
                     and row.get("guard") == "OK"
                     and row.get("model_device") == "cuda:0"
                     and row.get("optimizer_device") == "cuda:0"
                     and type(budget) is dict
                     and type(budget.get("completed_updates")) is int
                     and budget.get("completed_updates") == index
                     and type(budget.get("actual_transitions")) is int
                     and budget.get("actual_transitions") == index * 1024
                     and type(budget.get("optimizer_steps")) is int
                     and budget.get("optimizer_steps") == index * 5)
            if not valid:
                errors.append("update receipts are corrupt")
                break

    checkpoint_rows = checkpoints if type(checkpoints) is list else []
    require(len(checkpoint_rows) == update_limit + 1, "checkpoint receipt count differs")
    if len(checkpoint_rows) == update_limit + 1 and type(artifact_hashes) is dict:
        for index, row in enumerate(checkpoint_rows):
            name = f"u{index:03d}.pth"
            digest = artifact_hashes.get(name)
            model_digest = row.get("model") if type(row) is dict else None
            valid = (type(row) is dict and type(row.get("update")) is int
                     and row.get("update") == index
                     and row.get("checkpoint") == name
                     and type(digest) is str and re.fullmatch(r"[0-9a-f]{64}", digest)
                     and type(model_digest) is str
                     and re.fullmatch(r"[0-9a-f]{64}", model_digest)
                     and row.get("sha256") == digest)
            if index:
                valid = valid and row.get("technical_pass") is True and row.get("kl_pass") is True
            else:
                valid = valid and "technical_pass" not in row and "kl_pass" not in row
            if not valid:
                errors.append("checkpoint receipts are corrupt")
                break
        final_hash = artifact_hashes.get("final.pth")
        require(type(final_hash) is str
                and re.fullmatch(r"[0-9a-f]{64}", final_hash) is not None,
                "final checkpoint artifact is missing")

    return {
        "run_completed": not errors,
        "settlement_errors": errors,
        "native_solves_observed": native_observed,
        "native_solves_reserved": solves_reserved,
        "environment_physics_samples_observed": environment_observed,
        "public_step_calls": public_observed,
    }


def _read_otter_jsonl(path, diagnostics):
    """Decode every JSON object in a receipt file and report corrupt evidence."""
    rows = []
    try:
        lines = path.read_text().splitlines()
        for line_number, line in enumerate(lines, 1):
            row = json.loads(line)
            if type(row) is not dict:
                raise ValueError(f"line {line_number} is not an object")
            rows.append(row)
    except (OSError, ValueError, TypeError) as error:
        diagnostics.append(f"Missing or corrupt {path.name}: {error}")
    return rows


def settle_otter_worker_exit(output_dir, exit_code):
    """Load, validate, and atomically persist Otter worker settlement evidence."""
    output = Path(output_dir)
    summary_path = output / "summary.json"
    diagnostics = []
    try:
        saved = json.loads(summary_path.read_text())
        if type(saved) is not dict:
            raise ValueError("summary is not an object")
    except (OSError, ValueError, TypeError) as error:
        saved = {"run_completed": False,
                 "runtime_error": f"Missing or corrupt worker evidence: {error}"}
        diagnostics.append(f"Missing or corrupt summary.json: {error}")
    budget_path = output.parent / "budget.json"
    try:
        ledger = json.loads(budget_path.read_text())
        if type(ledger) is not dict:
            raise ValueError("budget is not an object")
    except (OSError, ValueError, TypeError) as error:
        ledger = {}
        diagnostics.append(f"Missing or corrupt budget.json: {error}")
    receipt_names = ("native_physics.jsonl", "solve_receipts.jsonl",
                     "forward_receipts.jsonl", "optimizer_steps.jsonl",
                     "updates.jsonl", "checkpoints.jsonl")
    receipts = [_read_otter_jsonl(output / name, diagnostics) for name in receipt_names]
    artifact_hashes = {}
    dose = (OTTER_V4_OWNER_BUDGET if output.parent.name == "otter_bounded_ppo_v4"
            else OTTER_V3_OWNER_BUDGET if output.parent.name == "otter_bounded_ppo_v3"
            else OTTER_OWNER_BUDGET)
    for name in [*(f"u{index:03d}.pth" for index in range(dose["updates"] + 1)),
                 "final.pth"]:
        try:
            artifact_hashes[name] = hashlib.sha256((output / name).read_bytes()).hexdigest()
        except OSError as error:
            diagnostics.append(f"Missing checkpoint artifact {name}: {error}")
    result = validate_otter_settlement(
        summary=saved, ledger=ledger, physics=receipts[0], solves=receipts[1],
        forwards=receipts[2], optimizer=receipts[3], updates=receipts[4],
        checkpoints=receipts[5], artifact_hashes=artifact_hashes, exit_code=exit_code,
        owner_budget=dose)
    diagnostics.extend(result["settlement_errors"])
    # Pure schema success is insufficient when any source file was unreadable or
    # had a corrupt tail: every durable evidence channel participates in the gate.
    result["run_completed"] = result["run_completed"] and not diagnostics
    saved.update(result, exit_code=exit_code, worker_settled=True,
                 final_method="FULL_PASS" if result["run_completed"] else "NOT_FULL_PASS")
    saved["settlement_errors"] = diagnostics
    if not result["run_completed"] and not saved.get("runtime_error"):
        saved["runtime_error"] = "Otter worker exit or durable evidence failed settlement"
    try:
        arm = ledger["arms"]["fixed"]
        for key in ("native_solves_observed", "native_solves_reserved",
                    "environment_physics_samples_observed", "public_step_calls"):
            prior = arm.get(key, 0)
            if type(prior) is not int or prior < 0:
                raise ValueError(f"invalid prior {key}")
            arm[key] = max(prior, result[key])
        temporary_budget = budget_path.with_suffix(".json.tmp")
        temporary_budget.write_text(json.dumps(ledger, indent=2, allow_nan=False))
        os.replace(temporary_budget, budget_path)
    except (OSError, ValueError, KeyError, TypeError) as error:
        saved["run_completed"] = False
        saved["final_method"] = "NOT_FULL_PASS"
        saved["settlement_errors"].append(f"Budget settlement failed: {error}")
        saved["runtime_error"] = saved.get("runtime_error") or "Otter budget settlement failed"
    temporary_summary = summary_path.with_suffix(".json.tmp")
    temporary_summary.write_text(json.dumps(saved, indent=2, allow_nan=False))
    os.replace(temporary_summary, summary_path)
    return saved

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "source/quadcopter_waypoint"))
sys.path.insert(0, str(ROOT / "scripts/rl_games"))


def settle_cuda_worker_exit(output_dir, exit_code):
    """Settle a reaped CUDA worker from durable business, physics, and budget evidence."""
    output = Path(output_dir)
    summary_path = output / "summary.json"
    diagnostics = []
    try:
        saved = json.loads(summary_path.read_text())
        if not isinstance(saved, dict):
            raise ValueError("worker business evidence is not a JSON object")
    except (OSError, ValueError) as error:
        saved = {"run_completed": False, "runtime_error": f"Missing or corrupt worker evidence: {error}"}
    rows = []
    history_corrupt = False
    try:
        lines = (output / "native_physics.jsonl").read_text().splitlines()
        for line_number, line in enumerate(lines, 1):
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("entry is not a JSON object")
                for key in ("native_solves", "environment_samples"):
                    if key in row and (type(row[key]) is not int or row[key] < 0):
                        raise ValueError(f"invalid {key}")
                rows.append(row)
            except (ValueError, TypeError) as error:
                history_corrupt = True
                diagnostics.append(f"Corrupt physics history line {line_number}: {error}")
    except OSError as error:
        history_corrupt = True
        diagnostics.append(f"Missing or corrupt physics history: {error}")
    physics = rows[-1] if rows else {}
    native_observed = max((row.get("native_solves", 0) for row in rows
                           if type(row.get("native_solves")) is int), default=0)
    environment_observed = native_observed * 16

    # A terminal total is insufficient: every returned public step must be backed by
    # the ordered startup and callback history that produced it.
    startup = [row for row in rows if row.get("event") == "startup"]
    steps = [row for row in rows if row.get("event") == "step"]
    monotonic = all(
        type(row.get("native_solves")) is int
        and row.get("environment_samples") == row["native_solves"] * 16
        and (index == 0 or row["native_solves"] >= rows[index - 1].get("native_solves", -1))
        for index, row in enumerate(rows)
    )
    valid_startup = (len(startup) == 1 and startup[0].get("native_solves") == 2
                     and startup[0].get("sdk_step_index") == 2
                     and startup[0].get("public_step_calls") == 0
                     and startup[0].get("returned") is True)
    valid_steps = len(steps) == 64 and all(
        row.get("public_step_calls") == index
        and row.get("native_solves") == 2 + 4 * index
        and row.get("sdk_step_index") == 2 + 4 * index
        and row.get("native_delta") == row.get("sdk_delta") == 4
        and row.get("returned") is True
        for index, row in enumerate(steps, 1)
    )
    valid_physics = bool(not history_corrupt and rows and monotonic and valid_startup and valid_steps
                         and native_observed == 258 and environment_observed == 4128)
    expected_business = {
        "actual_transitions": 1024,
        "completed_updates": 1,
        "optimizer_steps": 5,
    }
    valid_business = all(type(saved.get(key)) is int and saved.get(key) == value
                         for key, value in expected_business.items())
    budget_path = output.parent / "budget.json"
    budget = None
    arm = None
    try:
        budget = json.loads(budget_path.read_text())
        arm = budget["arms"]["fixed"]
        valid_business = valid_business and all(
            type(arm.get(key)) is int and arm.get(key) == value
            and arm.get(key) == saved.get(key)
            for key, value in expected_business.items())
    except (OSError, ValueError, KeyError, TypeError) as error:
        diagnostics.append(f"Budget reconciliation failed: {error}")
    close_error = any(saved.get(key) for key in
                      ("environment_close_error", "app_close_error", "physics_finalize_error"))
    complete = bool(saved.get("run_completed") and not saved.get("runtime_error")
                    and not close_error and exit_code == 0 and valid_physics and valid_business)
    saved.update(exit_code=exit_code, physics=physics or None, worker_settled=True,
                 run_completed=complete, native_solves_observed=native_observed,
                 environment_physics_samples_observed=environment_observed)
    if not valid_physics:
        diagnostics.append("CUDA physics history failed startup/step/callback validation")
    if not valid_business:
        diagnostics.append("CUDA business result failed typed count and ledger validation")
    if exit_code != 0:
        diagnostics.append(f"CUDA worker exited with code {exit_code}")
    if diagnostics:
        saved["settlement_errors"] = diagnostics
    if not complete and not saved.get("runtime_error"):
        saved["runtime_error"] = "CUDA worker exit or durable evidence failed settlement"

    try:
        if budget is None or arm is None:
            raise ValueError("budget evidence is unavailable")
        arm["native_solves_observed"] = max(arm.get("native_solves_observed", 0), native_observed)
        arm["environment_physics_samples_observed"] = max(
            arm.get("environment_physics_samples_observed", 0), environment_observed)
        temporary_budget = budget_path.with_suffix(".json.tmp")
        temporary_budget.write_text(json.dumps(budget, indent=2, allow_nan=False))
        os.replace(temporary_budget, budget_path)
    except (OSError, ValueError, KeyError, TypeError) as error:
        saved.setdefault("settlement_errors", []).append(f"Budget reconciliation failed: {error}")
        saved["run_completed"] = False
        if not saved.get("runtime_error"):
            saved["runtime_error"] = "CUDA worker budget evidence failed settlement"
    temporary = summary_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(saved, indent=2, allow_nan=False))
    os.replace(temporary, summary_path)
    return saved


def launch_worker(role, extra=None, *, dependency_preflight=None):
    """Admit recovery before spawning one Kit worker; require evidence because Kit may mask errors."""
    owner_started_at = time.monotonic()
    checked, early_protocol = _otter_protocol_args(extra)
    if os.environ.get("LANDING_V2_WORKER") == "1":
        if early_protocol and early_protocol.get("protocol_id") in OTTER_PPO_IDS:
            if dependency_preflight is None:
                raise ValueError("Otter dependency preflight is required")
            validate_otter_ppo_worker(early_protocol, checked, dependency_preflight)
            install_otter_forward_budget(early_protocol, checked.output_dir, "worker")
        return False
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--output-dir", type=Path, required=True)
    args, _ = parser.parse_known_args()
    ledger = None
    otter_deadline = None
    if extra:
        parser = common_parser(extra)
        parser.add_argument("--headless", action="store_true")
        parser.add_argument("--device", default="cpu")
        checked, _ = parser.parse_known_args()
        from quadcopter_waypoint.landing_v2.learning_guard import (
            load_protocol, is_bounded, is_cuda_pilot, validate_recovery_args, BudgetLedger,
            prepare_recovery, source_fingerprint,
        )

        protocol = early_protocol or {}
        if is_bounded(protocol):
            validate_recovery_args(checked, protocol, role)
            if protocol.get("protocol_id") in OTTER_PPO_IDS:
                if dependency_preflight is None:
                    raise ValueError("Otter dependency preflight is required")
                otter_deadline = OtterOwnerDeadline(
                    owner_started_at,
                    wall_seconds=otter_owner_budget(protocol["protocol_id"])["wall_seconds"])
                otter_deadline.remaining()
                admit_otter_ppo_owner(protocol, checked, dependency_preflight)
                install_otter_forward_budget(protocol, checked.output_dir, "parent")
            ledger = BudgetLedger(protocol)
            if (checked.output_dir / "summary.json").exists():
                raise FileExistsError("Recovery worker output already exists")
            try:
                if otter_deadline:
                    otter_deadline.remaining()
                prepare_recovery(protocol)
                if otter_deadline:
                    otter_deadline.remaining()
            except Exception as error:
                ledger.technical_stop(error)
                raise
            if role == "ppo":
                ledger.start_training(checked.arm, source_fingerprint())
            else:
                ledger.begin_panel(checked.panel, source_fingerprint())
        elif (getattr(checked, "arm", None) or getattr(checked, "panel", None)
              or getattr(checked, "ppo_warm_start", None)):
            raise ValueError("--arm/--panel are valid only for the frozen recovery protocol")
    summary = args.output_dir / "summary.json"
    if summary.exists():
        raise FileExistsError(f"Refusing overwrite: {summary}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment["LANDING_V2_WORKER"] = "1"
    worker_argv = [sys.executable, sys.argv[0], *sys.argv[1:]]
    try:
        if otter_deadline:
            otter_deadline.remaining(2.0)
            result = run_otter_worker(worker_argv, environment, otter_deadline)
        else:
            result = subprocess.run(worker_argv, env=environment, timeout=180)
    except Exception as error:
        if ledger and protocol.get("protocol_id") in OTTER_PPO_IDS:
            # subprocess.run has already killed and reaped a timed-out child. Once
            # owner admission occurred, durable partial work must still be charged.
            try:
                saved = settle_otter_worker_exit(args.output_dir, 75)
                saved["run_completed"] = False
                saved["final_method"] = "NOT_FULL_PASS"
                saved.setdefault("settlement_errors", []).append(
                    f"Otter worker supervision failed: {error}")
                saved["runtime_error"] = saved.get("runtime_error") or str(error)
                temporary = (args.output_dir / "summary.json").with_suffix(".json.tmp")
                temporary.write_text(json.dumps(saved, indent=2, allow_nan=False))
                os.replace(temporary, args.output_dir / "summary.json")
            except Exception as settlement_error:
                error = RuntimeError(
                    f"Otter worker supervision failed ({error}); settlement failed "
                    f"({settlement_error})")
        if ledger:
            ledger.technical_stop(error)
        if otter_deadline:
            raise SystemExit(1)
        raise
    if ledger and protocol.get("protocol_id") in OTTER_PPO_IDS:
        saved = None
        try:
            otter_deadline.remaining()
            saved = settle_otter_worker_exit(args.output_dir, result.returncode)
            otter_deadline.remaining()
        except Exception as error:
            if saved is not None:
                saved.update(run_completed=False, final_method="NOT_FULL_PASS",
                             runtime_error="Otter owner deadline exhausted during settlement")
                (args.output_dir / "summary.json").write_text(
                    json.dumps(saved, indent=2, allow_nan=False))
            ledger.technical_stop(error)
            raise
        if not saved.get("run_completed"):
            ledger.technical_stop(saved.get("runtime_error", "Otter worker failed settlement"))
        raise SystemExit(0 if saved.get("run_completed") else 1)
    if ledger and is_cuda_pilot(protocol):
        saved = settle_cuda_worker_exit(args.output_dir, result.returncode)
        if not saved.get("run_completed"):
            ledger.technical_stop(saved.get("runtime_error", "Worker failed or interrupted"))
        raise SystemExit(0 if saved.get("run_completed") else 1)
    if not summary.exists():
        summary.write_text(
            json.dumps(
                dict(
                    run_completed=False,
                    runtime_error="Worker exited before evidence",
                    exit_code=result.returncode,
                ),
                indent=2,
            )
        )
    saved = json.loads(summary.read_text())
    if ledger and (result.returncode != 0 or not saved.get("run_completed")):
        ledger.technical_stop(saved.get("runtime_error", "Worker failed or interrupted"))
    raise SystemExit(0 if result.returncode == 0 and saved.get("run_completed") else 1)


def common_parser(extra=None):
    """Build physics-independent shared options so recovery admission runs before importing Kit."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--profile", default="combined_warm")
    parser.add_argument(
        "--state-source",
        choices=("sensor_emulated", "ideal_state"),
        default="sensor_emulated",
    )
    parser.add_argument("--seed", type=int, default=2000)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--video", action="store_true")
    if extra:
        extra(parser)
    return parser


def bootstrap(extra=None, *, after_launch=None, pre_solve_guard=None, initial_profile=None,
              before_make=None):
    """Start Kit and construct the task, optionally with a safe initial profile."""
    from isaaclab.app import AppLauncher
    from _isaaclab_launcher import install_namespace_guard

    install_namespace_guard()
    parser = common_parser(extra)
    AppLauncher.add_app_launcher_args(parser)
    parser.set_defaults(device="cpu")
    args = parser.parse_args()
    if hasattr(args, "sim_device"):
        args.device = args.sim_device
    if args.video:
        args.enable_cameras = True
    app = AppLauncher(args).app
    if pre_solve_guard is not None:
        import omni.physx

        pre_solve_guard.install(omni.physx.get_physx_interface())
    if after_launch is not None:
        after_launch()
    os.environ["QUADCOPTER_TASK_SET"] = "landing_v2"
    import torch

    torch.set_num_threads(
        1
    )  # Small CPU batches otherwise spend time in thread-pool dispatch.
    import gymnasium as gym
    import quadcopter_waypoint.tasks
    from quadcopter_waypoint.tasks.direct.ship_landing_v2.env_cfg import (
        ShipLandingV2Cfg,
    )
    from quadcopter_waypoint.landing_v2.contracts import TASK_ID

    cfg = ShipLandingV2Cfg()
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = args.device
    cfg.seed = args.seed
    cfg.profile = initial_profile if initial_profile is not None else args.profile
    cfg.state_source = args.state_source
    cfg.log_mode = "eval"
    cfg.scenario_seeds = list(range(args.seed, args.seed + args.num_envs))
    cfg.viewer.eye = (2.5, 2.5, 1.8)
    cfg.viewer.lookat = (0.0, 0.0, 0.4)
    protocol = None
    if getattr(args, "experiment", None):
        from quadcopter_waypoint.landing_v2.learning_guard import load_protocol, is_bounded

        candidate = load_protocol(args.experiment)
        if is_bounded(candidate):
            protocol = candidate
            if cfg.episode_length_s != 10.0 or cfg.sim.dt * cfg.decimation != .04:
                raise ValueError("Recovery task deadline/policy_dt mismatch")
    if before_make is not None:
        before_make(cfg)
    env = gym.make(TASK_ID, cfg=cfg, render_mode="rgb_array" if args.video else None)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if protocol:
        resolved = dict(episode_length_s=env.unwrapped.cfg.episode_length_s,
                        policy_dt=env.unwrapped.step_dt, max_episode_steps=env.unwrapped.max_episode_length)
        if resolved != dict(episode_length_s=10.0, policy_dt=.04, max_episode_steps=250):
            raise ValueError("Resolved environment time limits mismatch")
        (args.output_dir / "runtime_contract.json").write_text(json.dumps(resolved, indent=2))
    return args, app, env
