"""Independent, hash-bound CUDA learner admission and native-physics accounting."""

from copy import deepcopy
import json
import math
from pathlib import Path

import torch

from .support_ppo import ParentProbe

PROTOCOL_ID = "landing-v2-cuda-learner-pilot-20261124-01"

FROZEN_PROTOCOL = {
    "version": "landing-v2-cuda-learner-pilot-v1",
    "protocol_id": PROTOCOL_ID,
    "qualification": "exploratory_CUDA_LEARNER_ONLY",
    "output_root": "outputs/landing_v2/cuda_learner_pilot_v1",
    "parent_checkpoint": "/home/wlsea1/quadcopter_waypoint/outputs/landing_v2/support_load_ppo_v1/fixed/u020.pth",
    "parent_sha256": "1dc03e8b91227b6ab3c5fe60fbe347363e39e8be18b053c881f815bcd8d34b56",
    "input_rms_sha256": "70cb20353f6f6d7762c0eda140ca14e027a83a20aa7cec73331f2ff4f3c7a1d7",
    "input_rms_mode": "frozen_parent",
    "control_version": "route-a-support-load-v3",
    "control_hash": "792fe148fad786f643c11066654fcb3b7683df769f6bf8982784deb204096827",
    "reward_hash": "cf1dd53e615edcbd0d72188a75e7c63a7e643b5806fa5c078a15d31dc9ff64a5",
    "reward_event_version": "terminal-failure-abort-deadline-v1",
    "reward_event_hash": "d3e1ad468d049d0f75adc25c08f03dc14160d53749f2a176c48cf2cff718ad5b",
    "probe_trace": "/home/wlsea1/quadcopter_waypoint/outputs/landing_v2/support_load_ppo_v1/evaluation/main_u020/combined_warm/trace.jsonl.gz",
    "probe_trace_sha256": "5fbdc57ebc111f95b0c2c54f97ca0d1170e21ffae080d7494d58a2b2f1a95b68",
    "profiles": ["combined_warm"], "training_seeds": [42], "num_envs": 16,
    "horizon": 64, "minibatch": 1024, "mini_epochs": 5, "max_updates_per_run": 1,
    "save_every": 1, "sim_device": "cpu", "learner_device": "cuda:0", "torch_threads": 1,
    "state_source": "sensor_emulated",
    "schedule": [{"start": 1, "end": 1, "profile": "combined_warm"}],
    "arms": {"fixed": {"learning_rate": 3e-5, "lr_schedule": None,
                         "schedule_type": "legacy", "gamma": .99, "tau": .95}},
    "guard": {"stop_flight_kl": .03, "stop_parent_kl": .15},
    "physics_budget": {"startup_solves": 2, "solves_per_step": 4, "public_step_calls": 64,
                       "native_solves": 258, "environment_samples": 4128},
    "budget": {"teacher_attempts": 0, "bc_epochs": 0, "training_starts": 1,
               "starts_per_arm": 1, "transitions_per_arm": 1024, "training_transitions": 1024,
               "updates_per_arm": 1, "update_attempts": 1, "optimizer_steps": 5,
               "evaluation_episodes": 0, "evaluation_transitions": 0,
               "total_reserved_transitions": 1024},
}

V2_PROTOCOL_ID = "landing-v2-cuda-learner-pilot-20261124-02"
FROZEN_PROTOCOL_V2 = deepcopy(FROZEN_PROTOCOL)
FROZEN_PROTOCOL_V2.update(version="landing-v2-cuda-learner-pilot-v2",
                          protocol_id=V2_PROTOCOL_ID,
                          output_root="outputs/landing_v2/cuda_learner_pilot_v2")
FROZEN_PROTOCOL_V2["guard"] = deepcopy(FROZEN_PROTOCOL["guard"])
FROZEN_PROTOCOL_V2["guard"]["first_minibatch_limits"] = {
    "mu_max_error": 1e-5, "sigma_max_error": 1e-6,
    "neglogp_max_error": 1e-5, "ratio_max_deviation": 1e-5,
}

V3_PROTOCOL_ID = "landing-v2-cuda-learner-pilot-20261124-03"
FROZEN_PROTOCOL_V3 = deepcopy(FROZEN_PROTOCOL_V2)
FROZEN_PROTOCOL_V3.update(version="landing-v2-cuda-learner-pilot-v3",
                          protocol_id=V3_PROTOCOL_ID,
                          output_root="outputs/landing_v2/cuda_learner_pilot_v3")

OTTER_PPO_ID = "landing-v2-otter-bounded-ppo-20261125-01"
FROZEN_OTTER_PPO = deepcopy(FROZEN_PROTOCOL_V3)
FROZEN_OTTER_PPO.update(version="landing-v2-otter-bounded-ppo-v1",
                        protocol_id=OTTER_PPO_ID,
                        qualification="exploratory_OTTER_PROXY_TRAINING_ONLY",
                        output_root="outputs/landing_v2/otter_bounded_ppo_v1",
                        max_updates_per_run=5)
FROZEN_OTTER_PPO["schedule"] = [
    {"start": 1, "end": 5, "profile": "otter_source_batched_v1"}]
FROZEN_OTTER_PPO["vessel_motion"] = {
    "profile": "otter_source_batched_v1",
    "manifest_path": "benchmarks/landing_v2/otter_learning_inputs_v1/train/manifest.json",
    "manifest_sha256": "9a2146a4a053be26c06767d44006f4ac52bef72cfb9fcd196f83fc8480ca20bd",
    "scenario_ids": [
        "w64100-i62100-d000", "w64100-i62100-d045", "w64100-i62100-d090",
        "w64100-i62101-d000", "w64100-i62101-d045", "w64100-i62101-d090",
        "w64101-i62100-d000", "w64101-i62100-d045", "w64101-i62100-d090",
        "w64101-i62101-d000", "w64101-i62101-d045", "w64101-i62101-d090",
        "w64102-i62100-d000", "w64102-i62100-d045", "w64102-i62100-d090",
        "w64102-i62101-d000"],
    "archive_repository": "/home/wlsea1/.devspace/worktrees/quadcopter_waypoint-3cc8ef01/.dual_ai_runtime/service/jobs/job-d06d3ac14e5480fbd25fa6ca95fb97a423a3e51fadc5fbcfbeae6664637991c8/candidate",
}
FROZEN_OTTER_PPO["physics_budget"] = {
    "startup_solves": 2, "solves_per_step": 4, "public_step_calls": 320,
    "native_solves": 1282, "environment_samples": 20512}
FROZEN_OTTER_PPO["forward_budget"] = {
    "parent_calls": 64, "worker_calls": 960,
    "parent_rows": 131072, "worker_rows": 1966080}
FROZEN_OTTER_PPO["episode_upper_bound"] = 5120
FROZEN_OTTER_PPO["budget"].update(
    transitions_per_arm=5120, training_transitions=5120, updates_per_arm=5,
    update_attempts=5, optimizer_steps=25, total_reserved_transitions=5120)

OTTER_PPO_V2_ID = "landing-v2-otter-bounded-ppo-20261125-02"
FROZEN_OTTER_PPO_V2 = deepcopy(FROZEN_OTTER_PPO)
FROZEN_OTTER_PPO_V2.update(
    version="landing-v2-otter-bounded-ppo-v2",
    protocol_id=OTTER_PPO_V2_ID,
    output_root="outputs/landing_v2/otter_bounded_ppo_v2")

OTTER_PPO_V3_ID = "landing-v2-otter-bounded-ppo-20261126-03"
OTTER_PPO_IDS = (OTTER_PPO_ID, OTTER_PPO_V2_ID)
OTTER_PPO_ALL_IDS = (*OTTER_PPO_IDS, OTTER_PPO_V3_ID)
FROZEN_OTTER_PPO_V3 = deepcopy(FROZEN_OTTER_PPO_V2)
FROZEN_OTTER_PPO_V3.update(
    version="landing-v2-otter-bounded-ppo-v3",
    protocol_id="landing-v2-otter-bounded-ppo-20261126-03",
    output_root="outputs/landing_v2/otter_bounded_ppo_v3",
    max_updates_per_run=20)
FROZEN_OTTER_PPO_V3["schedule"] = [
    {"start": 1, "end": 20, "profile": "otter_source_batched_v1"}]
FROZEN_OTTER_PPO_V3["physics_budget"] = {
    "startup_solves": 2, "solves_per_step": 4, "public_step_calls": 1280,
    "native_solves": 5122, "environment_samples": 81952}
FROZEN_OTTER_PPO_V3["forward_budget"] = {
    "parent_calls": 64, "worker_calls": 3840,
    "parent_rows": 131072, "worker_rows": 7864320}
FROZEN_OTTER_PPO_V3["episode_upper_bound"] = 20480
FROZEN_OTTER_PPO_V3["budget"].update(
    transitions_per_arm=20480, training_transitions=20480, updates_per_arm=20,
    update_attempts=20, optimizer_steps=100, total_reserved_transitions=20480)

OTTER_PPO_V4_ID = "landing-v2-otter-bounded-ppo-20261126-04"
OTTER_PPO_ALL_IDS = (*OTTER_PPO_ALL_IDS, "landing-v2-otter-bounded-ppo-20261126-04")
FROZEN_OTTER_PPO_V4 = deepcopy(FROZEN_OTTER_PPO_V3)
FROZEN_OTTER_PPO_V4.update(
    version="landing-v2-otter-bounded-ppo-v4",
    protocol_id="landing-v2-otter-bounded-ppo-20261126-04",
    output_root="outputs/landing_v2/otter_bounded_ppo_v4",
    max_updates_per_run=80)
FROZEN_OTTER_PPO_V4["schedule"] = [
    {"start": 1, "end": 80, "profile": "otter_source_batched_v1"}]
FROZEN_OTTER_PPO_V4["physics_budget"] = {
    "startup_solves": 2, "solves_per_step": 4, "public_step_calls": 5120,
    "native_solves": 20482, "environment_samples": 327712}
FROZEN_OTTER_PPO_V4["forward_budget"] = {
    "parent_calls": 64, "worker_calls": 15360,
    "parent_rows": 131072, "worker_rows": 31457280}
FROZEN_OTTER_PPO_V4["episode_upper_bound"] = 81920
FROZEN_OTTER_PPO_V4["budget"].update(
    transitions_per_arm=81920, training_transitions=81920, updates_per_arm=80,
    update_attempts=80, optimizer_steps=400, total_reserved_transitions=81920)


def _same_typed_value(actual, expected):
    """Return whether nested protocol values and their concrete types match exactly."""
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(
            _same_typed_value(actual[key], value) for key, value in expected.items())
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(
            _same_typed_value(left, right) for left, right in zip(actual, expected))
    return actual == expected


def validate_protocol(protocol):
    """Validate every frozen CUDA-pilot identity, budget, and stock-PPO parameter."""
    expected = {PROTOCOL_ID: FROZEN_PROTOCOL,
                V2_PROTOCOL_ID: FROZEN_PROTOCOL_V2,
                V3_PROTOCOL_ID: FROZEN_PROTOCOL_V3,
                OTTER_PPO_ID: FROZEN_OTTER_PPO,
                OTTER_PPO_V2_ID: FROZEN_OTTER_PPO_V2,
                "landing-v2-otter-bounded-ppo-20261126-03": FROZEN_OTTER_PPO_V3,
                "landing-v2-otter-bounded-ppo-20261126-04": FROZEN_OTTER_PPO_V4}.get(
                    protocol.get("protocol_id"))
    if expected is None:
        raise ValueError("Unknown CUDA pilot protocol ID")
    if not _same_typed_value(protocol, expected):
        raise ValueError("Frozen CUDA pilot protocol differs")
    return True


def validate_args(args, protocol, role):
    """Admit only the single fixed CPU-physics/CUDA-learner owner command."""
    from .learning_guard import ROOT, file_hash

    validate_protocol(protocol)
    parent = Path(protocol["parent_checkpoint"])
    expected_output = (ROOT / protocol["output_root"] / "fixed").resolve()
    expected_updates = protocol["max_updates_per_run"]
    valid = (role == "ppo" and args.device == args.sim_device == "cpu"
             and args.learner_device == "cuda:0" and args.num_envs == 16
             and args.updates == expected_updates
             and args.training_seeds == [42] and args.seed == 42 and args.profile == "combined_warm"
             and args.variant == "ppo_warm_start" and args.arm == "fixed"
             and args.state_source == "sensor_emulated" and not args.video and not args.resume
             and not args.restore_only and args.bc_init is None and args.ppo_warm_start is not None
             and args.ppo_warm_start.resolve() == parent.resolve()
             and args.output_dir.resolve() == expected_output)
    if not valid or not parent.is_file() or file_hash(parent) != protocol["parent_sha256"]:
        raise ValueError("CUDA pilot requires its sole frozen owner command and parent")
    return True


def warm_start(path, model, optimizer, expected, protocol):
    """Copy the full parent model/value RMS while retaining fresh Adam, RNG, and counters."""
    import random
    import numpy as np
    from .checkpoint import digest, validate_checkpoint
    from .learning_guard import file_hash

    validate_protocol(protocol)
    if file_hash(path) != protocol["parent_sha256"] or optimizer.state_dict()["state"]:
        raise ValueError("CUDA pilot parent hash differs or Adam is not fresh")
    state = torch.load(path, map_location="cpu", weights_only=False)
    actual = state.get("landing_v2", {})
    for key in ("control_version", "control_hash", "reward_hash", "reward_event_version", "reward_event_hash"):
        if actual.get(key) != protocol[key] or expected.get(key) != protocol[key]:
            raise ValueError(f"CUDA pilot current/parent contract mismatch: {key}")
    validate_checkpoint(state, expected)
    model.load_state_dict(state["model"], strict=True)
    if digest(model.running_mean_std.state_dict()) != protocol["input_rms_sha256"]:
        raise ValueError("CUDA pilot actor input RMS mismatch")
    random.seed(42); np.random.seed(42); torch.manual_seed(42); torch.cuda.manual_seed_all(42)
    return {"parent_sha256": protocol["parent_sha256"], "model": digest(model.state_dict()),
            "optimizer_empty": True, "fresh_counters": True, "numerical_admission_only": True}


class CudaParentProbe(ParentProbe):
    """Compare the frozen parent and CUDA model on archived raw 39D observations."""

    def __init__(self, protocol):
        """Reuse parent authority filtering and RNG preservation with the absolute archive."""
        validate_protocol(protocol)
        adapted = deepcopy(protocol)
        trace = Path(protocol["probe_trace"])
        adapted["baseline"] = {
            "root": str(trace.parents[1]),
            "artifacts": {"combined_warm": {trace.name: protocol["probe_trace_sha256"]}},
        }
        super().__init__(adapted)

    def verify_initialization(self, model, optimizer):
        """Require CUDA parameters, exact tensors/RMS, empty Adam, and bounded device drift."""
        from .checkpoint import digest
        from .learning_guard import policy_distribution

        devices = {str(p.device) for p in model.parameters()}
        mu, sigma = (x.cpu() for x in policy_distribution(model, self.observation.to("cuda:0")))
        errors = [float((mu - self.mu).abs().max()), float((sigma - self.sigma).abs().max())]
        if (devices != {"cuda:0"} or digest(model.state_dict()) != digest(self.reference_state)
                or optimizer.state_dict()["state"] or any(e > 1e-5 for e in errors)
                or not torch.allclose(mu, self.mu, atol=1e-5, rtol=1e-5)
                or not torch.allclose(sigma, self.sigma, atol=1e-5, rtol=1e-5)):
            raise ValueError("CUDA parent numerical admission failed")
        return {"parameter_device": "cuda:0", "optimizer_empty": True, "model_exact": True,
                "mu_max_error": errors[0], "sigma_max_error": errors[1], "probe_sha256": self.fingerprint}

    def measure(self, model):
        """Return parent KL and output drift for the existing stock learning guard."""
        from .learning_guard import policy_distribution, rms_summary

        mu, sigma = (x.cpu() for x in policy_distribution(model, self.observation.to("cuda:0")))
        kl = (torch.log(sigma / self.sigma) + (self.sigma.square() + (self.mu-mu).square()) /
              (2*sigma.square()) - .5).sum(-1)
        return {"samples": len(mu), "parent_kl": float(kl.mean()), "mu_mean": mu.mean(0).tolist(),
                "mu_mae_vs_parent": (mu-self.mu).abs().mean(0).tolist(),
                "action_mae_vs_parent": (mu.clamp(-1, 1)-self.mu.clamp(-1, 1)).abs().mean(0).tolist(),
                "sigma_mean": sigma.mean(0).tolist(), "sigma_max_abs_change": float((sigma-self.sigma).abs().max()),
                "rms": rms_summary(model, self.reference_state)}


def prepare(protocol):
    """Perform the owner-only real CUDA parent admission before the Kit worker starts."""
    import json
    from .checkpoint import digest
    from .learning_guard import ROOT, BudgetLedger, offline_agent, source_fingerprint

    validate_protocol(protocol)
    root, source = ROOT / protocol["output_root"], source_fingerprint()
    root.mkdir(parents=True, exist_ok=True)
    receipt = root / "preflight.json"
    if receipt.exists():
        saved = json.loads(receipt.read_text())
        if saved["source"] != source or saved["protocol_sha256"] != digest(protocol):
            raise ValueError("CUDA pilot preflight source/protocol changed")
        return saved
    probe = CudaParentProbe(protocol)
    agent, context = offline_agent(protocol, "fixed", root / "preflight/fixed", probe)
    saved = {"source": source, "protocol_sha256": digest(protocol),
             "parent_numerical_admission": context["initialization"],
             "physical_baseline_qualified": False, "physics_steps": 0, "optimizer_steps": 0}
    agent.writer.close()
    receipt.write_text(json.dumps(saved, indent=2))
    with BudgetLedger(protocol).transaction() as state:
        state["baseline"] = {"status": "PASS", "kind": "parent_numerical_admission_only"}
    return saved


def check_startup_physics(native_solves, sdk_step_index, sdk_time_s, task_step_counter):
    """Require exactly two observed 10 ms startup solves and no public task step."""
    if (type(native_solves) is not int or native_solves != 2 or type(sdk_step_index) is not int
            or sdk_step_index != 2 or not math.isclose(sdk_time_s, .02, abs_tol=1e-9)
            or type(task_step_counter) is not int or task_step_counter != 0):
        raise ValueError("CUDA pilot startup physics differs from 2/2/.02/0")
    return True


def admit_physics_step(native_solves, public_step_calls):
    """Reserve four remaining native solves and 64 environment samples before a public step."""
    if (type(native_solves) is not int or type(public_step_calls) is not int
            or native_solves != 2 + 4 * public_step_calls or not 0 <= public_step_calls < 64
            or native_solves + 4 > 258):
        raise ValueError("CUDA pilot native-physics reservation exhausted or inconsistent")
    return True


def admit_otter_physics_step(native_solves, public_step_calls, public_limit=320,
                             native_limit=1282):
    """Admit one OTTER step against the selected frozen protocol limits."""
    if (type(native_solves) is not int or type(public_step_calls) is not int
            or native_solves != 2 + 4 * public_step_calls
            or not 0 <= public_step_calls < public_limit or native_solves + 4 > native_limit):
        raise ValueError("OTTER native-physics reservation exhausted or inconsistent")
    return True


def admit_otter_forward(calls, rows, batch_rows, call_cap, row_cap):
    """Reserve one policy forward before execution and return its new typed counters."""
    values = (calls, rows, batch_rows, call_cap, row_cap)
    if (any(type(value) is not int for value in values) or calls < 0 or rows < 0
            or batch_rows <= 0 or call_cap < 0 or row_cap < 0
            or calls + 1 > call_cap or rows + batch_rows > row_cap):
        raise ValueError("OTTER policy-forward budget exhausted or invalid")
    return calls + 1, rows + batch_rows


class OtterForwardBudget:
    """Pre-admit actual stock policy forwards and durably retain consumed counters."""

    def __init__(self, path, role, call_cap, row_cap):
        """Create a monotonic role-specific forward budget receipt writer."""
        if role not in ("parent", "worker"):
            raise ValueError("OTTER forward role differs")
        self.path, self.role = Path(path), role
        self.call_cap, self.row_cap = call_cap, row_cap
        self.calls = self.rows = 0

    def install(self, model):
        """Attach only to the configured rl_games continuous-policy network type."""
        from rl_games.algos_torch.models import ModelA2CContinuousLogStd

        expected = ModelA2CContinuousLogStd.Network
        if type(model) is not expected:
            raise TypeError("Unknown top-level OTTER policy model type")

        def reserve(_module, inputs):
            """Charge the observation batch before the model forward can execute."""
            if not inputs:
                raise ValueError("OTTER policy forward has no inputs")
            payload = inputs[0]
            observation = payload.get("obs") if isinstance(payload, dict) else payload
            if not isinstance(observation, torch.Tensor) or observation.ndim < 1:
                raise TypeError("OTTER policy forward observation differs")
            self.calls, self.rows = admit_otter_forward(
                self.calls, self.rows, int(observation.shape[0]), self.call_cap, self.row_cap)
            self._write("reserved", int(observation.shape[0]))

        return model.register_forward_pre_hook(reserve)

    def _write(self, event, batch_rows):
        """Append a strict receipt without performing an extra reporting forward."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        row = {"event": event, "role": self.role, "calls": self.calls,
               "rows": self.rows, "batch_rows": batch_rows,
               "call_cap": self.call_cap, "row_cap": self.row_cap}
        with self.path.open("a") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")


class PhysicsJournal:
    """Observe completed native solves and persist spent increments, including failed public steps."""

    def __init__(self, path, otter_ppo=False, physics_budget=None):
        """Create a completion journal using the selected frozen physics budget."""
        self.path, self.native_solves, self.public_step_calls, self.subscription = Path(path), 0, 0, None
        self.otter_ppo = otter_ppo
        self.public_limit = (physics_budget or {}).get("public_step_calls", 320)
        self.native_limit = ((physics_budget or {}).get("native_solves", 1282)
                             if otter_ppo else 258)
        self.native_dt = []
        self._last_native = 0
        self._last_sdk = None

    def on_physics(self, dt):
        """Count and durably retain each callback, including callbacks during shutdown."""
        self.native_solves += 1
        self.native_dt.append(dt)
        self._write("callback", None, 1, None, True)

    def startup(self, task):
        """Record raw scene-construction evidence, then validate clocks and the flush boundary."""
        self._write("startup", task, 0, 0, True)
        counter = task._sim_step_counter
        check_startup_physics(self.native_solves, task.sim.current_time_step_index,
                              task.sim.current_time, counter)
        if (len(self.native_dt) != 2 or any(not math.isclose(dt, .01, abs_tol=1e-9)
                                            for dt in self.native_dt)
                or task.cold_start_sync["before"] != task.cold_start_sync["after"]):
            raise ValueError("CUDA pilot startup callback dt or cold-start flush boundary differs")

    def begin_step(self, task):
        """Reserve the next public call and return native/SDK snapshots."""
        if self.otter_ppo:
            admit_otter_physics_step(self.native_solves, self.public_step_calls,
                                     self.public_limit, self.native_limit)
        else:
            admit_physics_step(self.native_solves, self.public_step_calls)
        self.public_step_calls += 1
        return self.native_solves, task.sim.current_time_step_index

    def end_step(self, task, before, returned):
        """Persist actual increments after success or failure, then require exactly four."""
        native_before, sdk_before = before
        native_delta = self.native_solves - native_before
        sdk_delta = task.sim.current_time_step_index - sdk_before
        self._write("step", task, native_delta, sdk_delta, returned)
        if native_delta != 4 or sdk_delta != 4 or self.native_solves != task.sim.current_time_step_index:
            raise ValueError("CUDA pilot public step did not complete exactly four native solves")

    def finalize(self, task=None, error=None):
        """Append final observed consumption, retaining null SDK fields when no task exists."""
        sdk_delta = (task.sim.current_time_step_index - self._last_sdk
                     if task is not None and self._last_sdk is not None else 0)
        self._write("final", task, self.native_solves - self._last_native, sdk_delta,
                    error is None, error=error)
        if self.native_solves > self.native_limit:
            raise ValueError("CUDA pilot final native-physics consumption exceeded its budget")

    def _write(self, event, task, native_delta, sdk_delta, returned, error=None):
        """Append one durable strict-JSON physics receipt."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        row = {"event": event, "native_solves": self.native_solves,
               "sdk_step_index": task.sim.current_time_step_index if task is not None else None,
               "sdk_time_s": task.sim.current_time if task is not None else None,
               "public_step_calls": self.public_step_calls, "native_delta": native_delta,
               "sdk_delta": sdk_delta, "returned": returned,
               "environment_samples": self.native_solves * 16, "error": error}
        with self.path.open("a") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        self._last_native = self.native_solves
        self._last_sdk = task.sim.current_time_step_index if task is not None else None
