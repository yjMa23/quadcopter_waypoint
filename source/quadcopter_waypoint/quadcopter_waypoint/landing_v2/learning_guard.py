"""Recovery-only diagnostics and durable admission; never supplies a PPO loss or return."""

from contextlib import contextmanager
from copy import deepcopy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

import torch
import yaml

from .motion import CONFIG_ROOT

ROOT = CONFIG_ROOT.parents[1]
PROTOCOL_ID = "landing-v2-recovery-20261111-01"
RECOVERY_CONFIG = CONFIG_ROOT / "experiment_recovery_v1.yaml"


def file_hash(path):
    """Return SHA256 of file bytes; stream large teacher/checkpoint assets without copying them."""
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def source_fingerprint():
    """Return launch HEAD and tracked-source digest, distinguishing dirty code from a commit."""
    paths = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).split(b"\0")
    h = hashlib.sha256()
    for name in paths:
        if name and not name.startswith((b"benchmarks/", b"docs/")):
            h.update(name)
            h.update((ROOT / os.fsdecode(name)).read_bytes())
    return dict(commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                              text=True).strip(), source_sha256=h.hexdigest())


def load_protocol(path):
    """Load an experiment; recovery must match the frozen canonical YAML, including its root."""
    protocol = yaml.safe_load(Path(path).read_text())
    if protocol.get("protocol_id") == PROTOCOL_ID:
        if protocol != yaml.safe_load(RECOVERY_CONFIG.read_text()):
            raise ValueError("Recovery protocol differs from frozen canonical configuration")
    elif Path(path).resolve() == RECOVERY_CONFIG.resolve():
        raise ValueError("Recovery protocol ID mismatch")
    return protocol


def validate_recovery_args(args, protocol, role):
    """Reject CLI expansion before Kit starts; require the exact arm or evaluation panel path."""
    root = (ROOT / protocol["output_root"]).resolve()
    if args.device != "cpu" or args.state_source != "sensor_emulated" or args.video:
        raise ValueError("Recovery requires CPU sensor_emulated without video")
    if role == "ppo":
        if (args.arm not in protocol["arms"] or args.variant != "bc_init"
                or args.training_seeds != [42] or args.updates != 20 or args.resume
                or args.restore_only or args.num_envs != 16 or args.sim_device != "cpu"
                or args.learner_device != "cpu" or args.profile != "approach_static"
                or args.seed != 42):
            raise ValueError("Recovery requires one BC-init seed42 arm, 20 updates, N16 and static CPU")
        expected = root / args.arm
    else:
        if (args.panel not in protocol["evaluation"]["panels"] or args.num_envs != 1
                or args.episodes != 8 or args.seed != 2000 or args.policy != "checkpoint"
                or args.stage_mode != "learned" or args.profiles != protocol["profiles"]
                or args.compare_checkpoints or args.matrix or args.dev_easy or args.reward_check):
            raise ValueError("Recovery evaluation requires exactly one registered 4x8 N1 panel")
        expected = root / "evaluation" / args.panel
        ledger = BudgetLedger(protocol).read()
        if args.panel == "bc":
            checkpoint = ROOT / protocol["bc_checkpoint"]
        else:
            arms = ledger["arms"]
            if any(arms[a]["status"] not in ("COMPLETE", "LEARNING_GUARD_STOP") for a in arms):
                raise ValueError("Both training arms must finish before comparison")
            update = min(a["completed_updates"] for a in arms.values())
            if update == 0:
                raise ValueError("No common complete update")
            checkpoint = root / args.panel / f"u{update:03d}.pth"
        if args.checkpoint is None or args.checkpoint.resolve() != checkpoint.resolve():
            raise ValueError("Evaluation checkpoint is not the BC baseline or common update")
    if args.output_dir.resolve() != expected.resolve():
        raise ValueError("Recovery output path cannot reset or split the global ledger")
    if role == "ppo" and args.bc_init and args.bc_init.resolve() != (ROOT / protocol["bc_checkpoint"]).resolve():
        raise ValueError("Recovery must initialize from the frozen original BC")


def resolved_params(protocol, arm, output):
    """Resolve one arm into stock Runner parameters; only lr_schedule differs between arms."""
    from .checkpoint import AGENT_CFG

    params = yaml.safe_load(AGENT_CFG.read_text())
    params["params"]["seed"] = protocol["training_seeds"][0]
    params["params"]["config"].update(
        **protocol["arms"][arm], device="cpu", device_name="cpu",
        num_actors=protocol["num_envs"], max_epochs=protocol["max_updates_per_run"],
        horizon_length=protocol["horizon"], minibatch_size=protocol["minibatch"],
        mini_epochs=protocol["mini_epochs"], train_dir=str(output / "rl_games"),
        full_experiment_name="ppo", print_stats=False, save_frequency=0,
        save_best_after=protocol["max_updates_per_run"] + 1,
    )
    return params


def offline_agent(protocol, arm, output, probe):
    """Construct the real stock Runner/agent with spaces only; perform no environment or PPO steps."""
    from types import SimpleNamespace
    import gym
    import numpy as np
    from rl_games.torch_runner import Runner
    from .training import register_agent

    class ConfigView:
        """Expose the original BC environment metadata without importing Isaac."""

        def to_dict(self):
            """Return a detached environment configuration for normal checkpoint validation."""
            return deepcopy(probe.policy_payload["landing_v2"]["env_config"])

    params = resolved_params(protocol, arm, output)
    params_before = deepcopy(params["params"])
    params["params"]["config"]["env_info"] = dict(
        observation_space=gym.spaces.Box(-np.inf, np.inf, (39,), dtype=np.float32),
        action_space=gym.spaces.Box(-1., 1., (4,), dtype=np.float32), agents=1, value_size=1)
    output.mkdir(parents=True, exist_ok=True)
    context = dict(env=SimpleNamespace(unwrapped=SimpleNamespace(cfg=ConfigView())),
                   output=output, bc_init=ROOT / protocol["bc_checkpoint"], params_before=params_before,
                   recovery=protocol, arm=arm, probe=probe, launch_source=source_fingerprint())
    runner = Runner()
    register_agent(runner, context)
    runner.load(params)
    agent = runner.algo_factory.create(runner.algo_name, base_name="run", params=runner.params)
    return agent, context


def prepare_recovery(protocol):
    """Save both resolved arms and real no-step initialization evidence before the BC panel."""
    from .checkpoint import digest

    root = ROOT / protocol["output_root"]
    root.mkdir(parents=True, exist_ok=True)
    source = source_fingerprint()
    path = root / "preflight.json"
    if path.exists():
        saved = json.loads(path.read_text())
        if saved["source"] != source or saved["protocol_sha256"] != digest(protocol):
            raise ValueError("Preflight source/protocol changed; cannot mix recovery versions")
        return saved
    torch.set_num_threads(protocol["torch_threads"])
    probe = BCProbe(protocol)
    resolved = {arm: resolved_params(protocol, arm, root / arm) for arm in protocol["arms"]}
    left, right = (deepcopy(resolved[a]) for a in ("adaptive", "fixed"))
    differences = []

    def compare(a, b, prefix=""):
        """Collect exact leaf differences for the two resolved stock Runner configurations."""
        for key in a.keys() | b.keys():
            name = f"{prefix}.{key}" if prefix else key
            if isinstance(a.get(key), dict) and isinstance(b.get(key), dict):
                compare(a[key], b[key], name)
            elif a.get(key) != b.get(key):
                differences.append(dict(path=name, adaptive=a.get(key), fixed=b.get(key)))

    compare(left, right)
    if {d["path"] for d in differences} != {"params.config.lr_schedule", "params.config.train_dir"}:
        raise ValueError("Unexpected A/B resolved parameter difference")
    evidence = {}
    for arm in protocol["arms"]:
        (root / f"resolved_{arm}.yaml").write_text(yaml.safe_dump(resolved[arm], sort_keys=False))
        agent, context = offline_agent(protocol, arm, root / "preflight" / arm, probe)
        evidence[arm] = context["initialization"]
        agent.writer.close()
    (root / "resolved_diff.json").write_text(json.dumps(differences, indent=2))
    saved = dict(source=source, protocol_sha256=digest(protocol), bc_sha256=protocol["bc_sha256"],
                 teacher_sha256=file_hash(ROOT / protocol["teacher_dataset"]), baseline_mse_mu=probe.baseline,
                 probe_sha256=probe.fingerprint, samples=len(probe.observation), arms=evidence,
                 physical_steps=0, optimizer_steps=0)
    path.write_text(json.dumps(saved, indent=2))
    return saved


@contextmanager
def diagnostic_scope(model):
    """Run no-grad diagnostics and restore tensor state, every module mode, and all RNG on exit."""
    from .training import preserve_training_rng

    state = deepcopy(model.state_dict())
    flags = [(module, module.training) for module in model.modules()]
    with preserve_training_rng(), torch.no_grad():
        try:
            model.eval()
            yield
        finally:
            model.load_state_dict(state, strict=True)
            # Assign each flag directly: recursive train() would overwrite mixed child modes.
            for module, flag in flags:
                module.training = flag


def policy_distribution(model, observation):
    """Return cloned pre-clamp mu/sigma for raw observations, without changing training state."""
    device = next(model.parameters()).device
    with diagnostic_scope(model):
        result = model(dict(obs=observation.to(device), is_train=True,
                            prev_actions=torch.zeros(len(observation), 4, device=device),
                            rnn_states=None))
        mu, sigma = (result[k].detach().clone() for k in ("mus", "sigmas"))
        if not torch.isfinite(mu).all() or not torch.isfinite(sigma).all() or (sigma <= 0).any():
            raise ValueError("Non-finite policy distribution or nonpositive sigma")
        return mu, sigma


def update_metrics(result, last):
    """Aggregate all stock train_epoch result lists; label the final minibatch separately."""
    names = ("actor_loss", "critic_loss", "entropy", "kl")
    positions = (4, 5, 7, 8)
    return dict(mean={name: float(torch.stack([v.detach().float().mean() for v in result[pos]]).mean())
                      for name, pos in zip(names, positions)},
                last={name: float(last[i].detach().float().mean()) for i, name in enumerate(names)},
                bounds_loss_mean=float(torch.stack([v.detach().float().mean() for v in result[6]]).mean()),
                minibatches=len(result[4]), mini_epochs=len(result[8]))


class RolloutReference:
    """Immutable diagnostic copy of raw observations and the original rollout distribution."""

    def __init__(self, batch):
        """Clone stock batch fields before prepare_dataset can replace its rolling mu/sigma."""
        from .contracts import OBS_SCHEMA

        self.observation, self.mu, self.sigma = [batch[k].detach().clone() for k in ("obses", "mus", "sigmas")]
        public = self.observation[:, OBS_SCHEMA.slices["supervisor"]]
        self.flight = public[:, :2].sum(dim=-1) > .5

    def kl(self, mu, sigma):
        """Return Gaussian KL(old||new); empty public-authority flight subsets are explicitly N/A."""
        with torch.no_grad():
            kl = (torch.log(sigma / self.sigma)
                  + (self.sigma.square() + (self.mu - mu).square()) / (2 * sigma.square()) - .5).sum(-1)
            if not torch.isfinite(kl).all():
                raise ValueError("Non-finite fixed rollout KL")
            n = int(self.flight.sum())
            return dict(all_mean=float(kl.mean()), flight_mean=float(kl[self.flight].mean()) if n else "N/A",
                        samples=len(kl), flight_samples=n)


def rms_summary(model, reference=None):
    """Summarize input/value RMS and their maximum absolute change from a model-state reference."""
    rows = {}
    for key, value in model.state_dict().items():
        if "mean_std" in key:
            v = value.detach().double()
            rows[key] = dict(mean=float(v.mean()), min=float(v.min()), max=float(v.max()), elements=v.numel())
            if reference is not None:
                rows[key]["max_abs_change"] = float((v.cpu() - reference[key].double().cpu()).abs().max())
    return rows


class BCProbe:
    """Fixed original successful-validation flight selection; no data ever enters PPO loss."""

    def __init__(self, protocol):
        """Load the original teacher mask/labels and cache the BC reference distribution on CPU."""
        from .training import preserve_training_rng

        with preserve_training_rng(), torch.no_grad():
            self._load(protocol)

    def _load(self, protocol):
        """Build the cached probe inside the constructor's no-grad and RNG-preserving scope."""
        from .checkpoint import FrozenPolicy, digest

        if file_hash(ROOT / protocol["bc_checkpoint"]) != protocol["bc_sha256"]:
            raise ValueError("BC SHA256 mismatch")
        dataset = torch.load(ROOT / protocol["teacher_dataset"], map_location="cpu", weights_only=False)["episodes"]
        eligible = [d for d in dataset if d["success"] and d["split"] == "validation"]
        self.observation = torch.cat([d["observation"][d["flight"]] for d in eligible])
        self.labels = torch.cat([d["action"][d["flight"]] for d in eligible])
        if len(self.observation) != protocol["probe_samples"]:
            raise ValueError("Original validation flight selection changed")
        self.policy = FrozenPolicy(ROOT / protocol["bc_checkpoint"])
        self.policy_payload = torch.load(ROOT / protocol["bc_checkpoint"], map_location="cpu", weights_only=False)
        self.reference_state = deepcopy(self.policy.model.state_dict())
        self.mu, self.sigma = policy_distribution(self.policy.model, self.observation)
        self.baseline = float((self.mu - self.labels).square().mean())
        if abs(self.baseline - .01749604381620884) > 1e-8:
            raise ValueError("Original BC validation MSE not reproduced")
        self.fingerprint = digest(dict(observation=self.observation, labels=self.labels))

    def measure(self, model):
        """Return mu-label MSE, per-action clipped BC drift, sigma and RMS drift for a model."""
        mu, sigma = policy_distribution(model, self.observation)
        return dict(samples=len(mu), mse_mu=float((mu.cpu() - self.labels).square().mean()),
                    action_mae_vs_bc=(mu.cpu().clamp(-1, 1) - self.mu.clamp(-1, 1)).abs().mean(0).tolist(),
                    sigma_mean=sigma.mean(0).cpu().tolist(),
                    sigma_max_abs_change=float((sigma.cpu() - self.sigma).abs().max()),
                    rms=rms_summary(model, self.reference_state))

    def verify_initialization(self, model, optimizer):
        """Require bitwise BC/RMS tensors, an empty new optimizer, and <=1e-6 raw-probe difference."""
        from .checkpoint import digest

        exact = digest(model.state_dict()) == digest(self.reference_state)
        mu, sigma = policy_distribution(model, self.observation)
        error = float((mu.cpu() - self.mu).abs().max())
        if not exact or optimizer.state_dict()["state"] or error > 1e-6 or not torch.equal(sigma.cpu(), self.sigma):
            raise ValueError("BC initialization model/RMS/optimizer/output mismatch")
        return dict(model_exact=True, optimizer_empty=True, raw_mu_max_error=error,
                    baseline_mse_mu=self.baseline, samples=len(mu), probe_sha256=self.fingerprint)


def guard_status(mse, baseline, kl, limits):
    """Apply frozen per-update engineering thresholds; N/A flight KL has no numerical threshold."""
    flight = kl["flight_mean"] if kl["flight_samples"] else None
    if mse > limits["stop_mse_multiple"] * baseline or (flight is not None and flight > limits["stop_flight_kl"]):
        return "LEARNING_GUARD_STOP"
    if mse > limits["warning_mse_multiple"] * baseline or (flight is not None and flight > limits["warning_flight_kl"]):
        return "WARNING"
    return "OK"


class BudgetLedger:
    """Single global recovery ledger, locked and atomically replaced; reservations never refund."""

    def __init__(self, protocol, output=None):
        """Bind to the protocol root; reject alternate output roots before creating any ledger."""
        self.protocol = protocol
        self.root = (ROOT / protocol["output_root"]).resolve()
        if output is not None and Path(output).resolve() != self.root:
            raise ValueError("Alternate recovery budget root forbidden")
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / "budget.json"

    @contextmanager
    def transaction(self):
        """Lock, validate and atomically persist one ledger mutation, including on process reload."""
        from .checkpoint import digest

        with (self.root / "budget.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if self.path.exists():
                state = json.loads(self.path.read_text())
            else:
                state = dict(protocol_id=PROTOCOL_ID, protocol_sha256=digest(self.protocol), status="ACTIVE",
                             teacher_attempts=0, bc_epochs=0, source=None,
                             arms={a: dict(training_starts=0, update_attempts=0, reserved_transitions=0,
                                           step_calls=0, actual_transitions=0, completed_updates=0,
                                           optimized_transitions=0, optimizer_steps=0, status="NOT_RUN")
                                   for a in self.protocol["arms"]},
                             evaluation=dict(episode_attempts=0, reserved_transitions=0, step_calls=0,
                                             actual_transitions=0, panels={}))
            if state["protocol_id"] != PROTOCOL_ID or state["protocol_sha256"] != digest(self.protocol):
                raise ValueError("Global budget protocol mismatch")
            yield state
            fd, name = tempfile.mkstemp(dir=self.root, prefix=".budget-")
            try:
                with os.fdopen(fd, "w") as stream:
                    json.dump(state, stream, indent=2, allow_nan=False)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(name, self.path)
                directory = os.open(self.root, os.O_DIRECTORY)
                try:
                    os.fsync(directory)
                finally:
                    os.close(directory)
            finally:
                if os.path.exists(name):
                    os.unlink(name)

    def read(self):
        """Return a consistent detached snapshot of the current ledger."""
        with self.transaction() as state:
            return deepcopy(state)

    def require_active(self, state, source=None):
        """Reject work after a global stop or a different launch-source fingerprint."""
        if state["status"] != "ACTIVE":
            raise ValueError("Recovery globally stopped: " + state["status"])
        if source is not None:
            if state["source"] not in (None, source):
                raise ValueError("Recovery launch source changed")
            state["source"] = source

    def start_training(self, arm, source):
        """Consume one start before spawning Kit; failures cannot reuse an arm or bypass baseline."""
        with self.transaction() as state:
            self.require_active(state, source)
            baseline = state["evaluation"]["panels"].get("bc", {})
            if baseline.get("status") != "COMPLETE" or baseline.get("successes", 0) == 0:
                raise ValueError("BASELINE_NOT_READY")
            row = state["arms"][arm]
            if row["training_starts"] >= self.protocol["budget"]["starts_per_arm"]:
                raise ValueError("Arm training start exhausted")
            if arm == "fixed" and state["arms"]["adaptive"]["status"] not in ("COMPLETE", "LEARNING_GUARD_STOP"):
                raise ValueError("Adaptive arm must finish first")
            row.update(training_starts=row["training_starts"] + 1, status="RUNNING")

    def reserve_update(self, arm):
        """Charge an entire 384-transition rollout and update attempt before its first step."""
        with self.transaction() as state:
            self.require_active(state)
            row = state["arms"][arm]
            amount = self.protocol["num_envs"] * self.protocol["horizon"]
            budget = self.protocol["budget"]
            if (row["status"] != "RUNNING" or row["update_attempts"] >= budget["updates_per_arm"]
                    or row["reserved_transitions"] + amount > budget["transitions_per_arm"]
                    or sum(x["reserved_transitions"] for x in state["arms"].values()) + amount > budget["training_transitions"]
                    or sum(x["update_attempts"] for x in state["arms"].values()) >= budget["update_attempts"]):
                raise ValueError("Training reservation exhausted")
            row["update_attempts"] += 1
            row["reserved_transitions"] += amount

    def training_step(self, arm, returned):
        """Count invoked steps before env.step and returned interactions afterwards, each N16."""
        with self.transaction() as state:
            self.require_active(state)
            row = state["arms"][arm]
            if not returned:
                if (row["step_calls"] + 1) * 16 > row["reserved_transitions"]:
                    raise ValueError("Unreserved training step")
                row["step_calls"] += 1
            else:
                if row["actual_transitions"] + 16 > row["step_calls"] * 16:
                    raise ValueError("Training step return without invocation")
                row["actual_transitions"] += 16

    def optimizer_step(self, arm):
        """Count only optimizer post-hook completions, distinct from rollout reservations."""
        with self.transaction() as state:
            self.require_active(state)
            state["arms"][arm]["optimizer_steps"] += 1

    def complete_update(self, arm, status):
        """Record one fully returned stock update; guard stops affect this arm only."""
        with self.transaction() as state:
            self.require_active(state)
            row = state["arms"][arm]
            row["completed_updates"] += 1
            row["optimized_transitions"] += 384
            if status == "LEARNING_GUARD_STOP":
                row["status"] = status
            elif row["completed_updates"] == self.protocol["max_updates_per_run"]:
                row["status"] = "COMPLETE"

    def begin_panel(self, panel, source):
        """Register a single non-retryable evaluation panel before its worker starts."""
        with self.transaction() as state:
            self.require_active(state, source)
            panels = state["evaluation"]["panels"]
            if panel in panels or panel not in self.protocol["evaluation"]["panels"]:
                raise ValueError("Evaluation panel already attempted or unknown")
            if (any(a["status"] == "RUNNING" for a in state["arms"].values())
                    or any(p["status"] == "RUNNING" for p in panels.values())):
                raise ValueError("A recovery worker is already running")
            panels[panel] = dict(status="RUNNING", episodes={})

    def admit_episode(self, panel, profile, seed):
        """Reserve an episode and all 250 possible transitions before its first policy step."""
        with self.transaction() as state:
            self.require_active(state)
            evaluation = state["evaluation"]
            row = evaluation["panels"][panel]
            key = f"{profile}:{seed}"
            budget = self.protocol["budget"]
            if (row["status"] != "RUNNING" or key in row["episodes"]
                    or profile not in self.protocol["profiles"] or not 2000 <= seed <= 2007
                    or evaluation["episode_attempts"] >= budget["evaluation_episodes"]
                    or evaluation["reserved_transitions"] + 250 > budget["evaluation_transitions"]):
                raise ValueError("Evaluation episode admission exhausted or duplicate")
            row["episodes"][key] = dict(status="RUNNING", step_calls=0, actual_transitions=0)
            evaluation["episode_attempts"] += 1
            evaluation["reserved_transitions"] += 250

    def evaluation_step(self, panel, profile, seed, returned):
        """Admit each step of an active episode; done/auto-reset never grants a new reservation."""
        with self.transaction() as state:
            self.require_active(state)
            evaluation = state["evaluation"]
            row = evaluation["panels"][panel]["episodes"][f"{profile}:{seed}"]
            if row["status"] != "RUNNING":
                raise ValueError("Step after completed evaluation episode")
            if not returned:
                if row["step_calls"] >= 250 or evaluation["step_calls"] >= self.protocol["budget"]["evaluation_transitions"]:
                    raise ValueError("Evaluation transition admission exhausted")
                row["step_calls"] += 1
                evaluation["step_calls"] += 1
            else:
                if row["actual_transitions"] >= row["step_calls"]:
                    raise ValueError("Evaluation return without invocation")
                row["actual_transitions"] += 1
                evaluation["actual_transitions"] += 1

    def finish_episode(self, panel, profile, seed, success=False):
        """Close one done episode; its automatic reset remains initialization only."""
        with self.transaction() as state:
            row = state["evaluation"]["panels"][panel]["episodes"][f"{profile}:{seed}"]
            if row["status"] != "RUNNING" or row["actual_transitions"] == 0:
                raise ValueError("Evaluation episode has no returned step or is already closed")
            row.update(status="COMPLETE", success=bool(success))

    def finish_panel(self, panel, completed, successes):
        """Store panel readiness; incomplete/zero-success BC prevents all training starts."""
        with self.transaction() as state:
            row = state["evaluation"]["panels"][panel]
            actual = [e for e in row["episodes"].values() if e["status"] == "COMPLETE"]
            if completed != len(actual) or successes != sum(e["success"] for e in actual):
                raise ValueError("Panel summary differs from admitted completed episodes")
            row.update(status="COMPLETE" if completed == 32 else "INCOMPLETE", completed=completed, successes=successes)
            if panel == "bc" and (completed != 32 or successes == 0):
                state["status"] = "BASELINE_NOT_READY"

    def technical_stop(self, reason):
        """Latch a technical stop and label interrupted evaluations incomplete, without any refund."""
        with self.transaction() as state:
            state.update(status="TECHNICAL_STOP", reason=str(reason))
            for panel in state["evaluation"]["panels"].values():
                if panel["status"] == "RUNNING":
                    panel["status"] = "INCOMPLETE"
                for episode in panel["episodes"].values():
                    if episode["status"] == "RUNNING":
                        episode["status"] = "INCOMPLETE"
