"""Bounded PPO diagnostics and durable admission; never supplies a PPO loss or return."""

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
TARGET_ID = "landing-v2-target-progress-20261111-01"
TARGET_CONFIG = CONFIG_ROOT / "experiment_target_progress_v1.yaml"
SUPPORT_ID = "landing-v2-support-load-20261116-01"
SUPPORT_CONFIG = CONFIG_ROOT / "experiment_support_load_v1.yaml"
SUPPORT_PPO_ID = "landing-v2-support-load-ppo-20261117-01"
SUPPORT_PPO_CONFIG = CONFIG_ROOT / "experiment_support_load_ppo_v1.yaml"
CUDA_PILOT_ID = "landing-v2-cuda-learner-pilot-20261124-01"
CUDA_PILOT_CONFIG = CONFIG_ROOT / "experiment_cuda_learner_pilot_v1.yaml"
CUDA_PILOT_V2_ID = "landing-v2-cuda-learner-pilot-20261124-02"
CUDA_PILOT_V2_CONFIG = CONFIG_ROOT / "experiment_cuda_learner_pilot_v2.yaml"
CUDA_PILOT_V3_ID = "landing-v2-cuda-learner-pilot-20261124-03"
CUDA_PILOT_V3_CONFIG = CONFIG_ROOT / "experiment_cuda_learner_pilot_v3.yaml"
OTTER_PPO_ID = "landing-v2-otter-bounded-ppo-20261125-01"
OTTER_PPO_CONFIG = CONFIG_ROOT / "experiment_otter_bounded_ppo_v1.yaml"
OTTER_PPO_V2_ID = "landing-v2-otter-bounded-ppo-20261125-02"
OTTER_PPO_V2_CONFIG = CONFIG_ROOT / "experiment_otter_bounded_ppo_v2.yaml"
OTTER_PPO_V3_ID = "landing-v2-otter-bounded-ppo-20261126-03"
OTTER_PPO_V3_CONFIG = CONFIG_ROOT / "experiment_otter_bounded_ppo_v3.yaml"
OTTER_PPO_V4_ID = "landing-v2-otter-bounded-ppo-20261126-04"
OTTER_PPO_V4_CONFIG = CONFIG_ROOT / "experiment_otter_bounded_ppo_v4.yaml"


def is_cuda_pilot(protocol):
    """Identify the independent CUDA learner pilot without changing support-PPO identity."""
    return protocol.get("protocol_id") in (
        CUDA_PILOT_ID, CUDA_PILOT_V2_ID, CUDA_PILOT_V3_ID, OTTER_PPO_ID, OTTER_PPO_V2_ID,
        OTTER_PPO_V3_ID, OTTER_PPO_V4_ID)


def is_support_ppo(protocol):
    """Identify the independent parent-warm-start support PPO protocol explicitly."""
    return protocol.get("protocol_id") == SUPPORT_PPO_ID


def uses_frozen_rms(protocol):
    """Enable frozen RMS and actual-forward auditing for the two registered PPO protocols."""
    return is_target(protocol) or is_support_ppo(protocol) or is_cuda_pilot(protocol)


def is_target(protocol):
    """Identify the bounded target protocol; never infer it from an arm or output path."""
    return protocol.get("protocol_id") == TARGET_ID


def is_bounded(protocol):
    """Return whether an experiment requires persistent admission before Kit starts."""
    return protocol.get("protocol_id") in (PROTOCOL_ID, TARGET_ID, SUPPORT_ID, SUPPORT_PPO_ID,
                                           CUDA_PILOT_ID, CUDA_PILOT_V2_ID, CUDA_PILOT_V3_ID,
                                           OTTER_PPO_ID, OTTER_PPO_V2_ID, OTTER_PPO_V3_ID,
                                           OTTER_PPO_V4_ID)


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
    """Load pilot settings or require an exact canonical bounded protocol, including its root."""
    protocol = yaml.safe_load(Path(path).read_text())
    canonical = {PROTOCOL_ID: RECOVERY_CONFIG, TARGET_ID: TARGET_CONFIG, SUPPORT_ID: SUPPORT_CONFIG,
                 SUPPORT_PPO_ID: SUPPORT_PPO_CONFIG, CUDA_PILOT_ID: CUDA_PILOT_CONFIG,
                 CUDA_PILOT_V2_ID: CUDA_PILOT_V2_CONFIG,
                 CUDA_PILOT_V3_ID: CUDA_PILOT_V3_CONFIG,
                 OTTER_PPO_ID: OTTER_PPO_CONFIG,
                 OTTER_PPO_V2_ID: OTTER_PPO_V2_CONFIG,
                 OTTER_PPO_V3_ID: OTTER_PPO_V3_CONFIG,
                 OTTER_PPO_V4_ID: OTTER_PPO_V4_CONFIG}
    identifier = protocol.get("protocol_id")
    if identifier in canonical:
        if protocol != yaml.safe_load(canonical[identifier].read_text()):
            raise ValueError("Protocol differs from frozen canonical configuration")
    elif identifier is not None or Path(path).resolve() in {p.resolve() for p in canonical.values()}:
        raise ValueError("Unknown or mismatched protocol ID")
    return protocol


def validate_recovery_args(args, protocol, role):
    """Reject CLI expansion before Kit; support-load permits only its frozen evaluation panel."""
    if is_cuda_pilot(protocol):
        from .cuda_learner_pilot_v1 import validate_args
        return validate_args(args, protocol, role)
    if is_support_ppo(protocol):
        from .support_ppo import validate_args
        return validate_args(args, protocol, role)
    if protocol.get("protocol_id") == SUPPORT_ID:
        root = (ROOT / protocol["output_root"]).resolve()
        if (role != "evaluation" or args.device != "cpu" or args.state_source != "sensor_emulated"
                or args.video or args.panel != "candidate" or args.num_envs != 1
                or args.episodes != 8 or args.seed != 2000 or args.policy != "checkpoint"
                or args.stage_mode != "learned" or args.profiles != protocol["profiles"]
                or args.compare_checkpoints or args.matrix or args.dev_easy or args.reward_check
                or args.log_mode != "eval" or args.checkpoint is None
                or args.checkpoint.resolve() != (ROOT / protocol["checkpoint"]).resolve()
                or args.output_dir.resolve() != root / "evaluation/candidate"):
            raise ValueError("Support-load requires its sole frozen N1 CPU evaluation, with no training")
        return
    if is_target(protocol):
        return validate_target_args(args, protocol, role)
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
    """Resolve a registered arm into stock Runner parameters without replacing PPO calculations."""
    from .checkpoint import AGENT_CFG

    params = yaml.safe_load(AGENT_CFG.read_text())
    params["params"]["seed"] = protocol["training_seeds"][0]
    learner_device = protocol["learner_device"] if is_cuda_pilot(protocol) else "cpu"
    params["params"]["config"].update(
        **protocol["arms"][arm], device=learner_device, device_name=learner_device,
        num_actors=protocol["num_envs"], max_epochs=protocol["max_updates_per_run"],
        horizon_length=protocol["horizon"], minibatch_size=protocol["minibatch"],
        mini_epochs=protocol["mini_epochs"], train_dir=str(output / "rl_games"),
        full_experiment_name="ppo", print_stats=False, save_frequency=0,
        save_best_after=protocol["max_updates_per_run"] + 1,
    )
    return params


def offline_agent(protocol, arm, output, probe):
    """Construct the stock agent in the explicit Otter parent-probe context without environment steps."""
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
    warm_start = is_support_ppo(protocol) or is_cuda_pilot(protocol)
    parent = Path(protocol["parent_checkpoint"]) if warm_start else None
    if parent is not None and not parent.is_absolute():
        parent = ROOT / parent
    context = dict(env=SimpleNamespace(unwrapped=SimpleNamespace(cfg=ConfigView())),
                   output=output, bc_init=None if warm_start else ROOT / protocol["bc_checkpoint"],
                   ppo_warm_start=parent, params_before=params_before,
                   recovery=protocol, experiment=protocol, arm=arm, probe=probe, launch_source=source_fingerprint())
    if (protocol.get("protocol_id") == OTTER_PPO_ID
            or protocol.get("protocol_id") in (OTTER_PPO_V2_ID, OTTER_PPO_V3_ID,
                                                OTTER_PPO_V4_ID)):
        context["offline_parent_probe"] = True
    runner = Runner()
    register_agent(runner, context)
    runner.load(params)
    agent = runner.algo_factory.create(runner.algo_name, base_name="run", params=runner.params)
    return agent, context


def prepare_recovery(protocol):
    """Run offline preflight; reuse the fixed actor/baseline for the support-load control comparison."""
    from .checkpoint import digest

    if is_cuda_pilot(protocol):
        from .cuda_learner_pilot_v1 import prepare
        return prepare(protocol)
    if is_support_ppo(protocol):
        from .support_ppo import prepare
        return prepare(protocol)
    if protocol.get("protocol_id") == SUPPORT_ID:
        return prepare_support(protocol)
    if is_target(protocol):
        return prepare_target(protocol)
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


def prepare_support(protocol):
    """Verify exact actor/RMS and historical contracts without Kit, training or baseline reruns."""
    import csv
    from .checkpoint import digest, FrozenPolicy, metadata, validate_checkpoint

    root = ROOT / protocol["output_root"]
    root.mkdir(parents=True, exist_ok=True)
    source = source_fingerprint()
    path = root / "preflight.json"
    if path.exists():
        saved = json.loads(path.read_text())
        if saved["source"] != source or saved["protocol_sha256"] != digest(protocol):
            raise ValueError("Frozen support-load source/protocol changed")
        return saved
    checkpoint = ROOT / protocol["checkpoint"]
    if file_hash(checkpoint) != protocol["checkpoint_sha256"]:
        raise ValueError("Frozen u020 checksum mismatch")
    policy = FrozenPolicy(checkpoint, control_parent=protocol["control_parent"])
    rms = policy.model.running_mean_std.state_dict()
    if digest(rms) != protocol["input_rms_sha256"]:
        raise ValueError("Frozen input RMS mismatch")
    baseline = protocol["baseline"]
    paths = subprocess.check_output(["git", "ls-tree", "-r", "--name-only", baseline["starting_commit"],
                                     "source", "configs/landing_v2"], cwd=ROOT, text=True).splitlines()
    changes = []
    for name in paths:
        if subprocess.check_output(["git", "diff", baseline["run_commit"], baseline["starting_commit"],
                                    "--", name], cwd=ROOT):
            changes.append(name)
    # Only previously documented audit-error reporting changed after baseline execution.
    if changes != ["source/quadcopter_waypoint/quadcopter_waypoint/landing_v2/learning_guard.py"]:
        raise ValueError("Historical baseline control/physics/evaluation source changed")
    rows = [r for r in csv.DictReader((ROOT / baseline["episodes"]).open()) if r["panel"] == baseline["panel"]]
    keys = {(r["profile"], int(r["seed"])) for r in rows}
    if len(rows) != 32 or keys != {(p, s) for p in protocol["profiles"] for s in range(2000, 2008)}:
        raise ValueError("Historical baseline is incomplete")
    evidence = {}
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    for profile in protocol["profiles"]:
        directory = ROOT / baseline["root"] / profile
        manifest = json.loads((directory / "manifest.json").read_text())
        summary = json.loads((directory / "summary.json").read_text())
        cfg = manifest["config"]
        expected = metadata(cfg)
        expected.update(control_version=protocol["control_parent"]["parent_version"],
                        control_hash=protocol["control_parent"]["parent_hash"])
        validate_checkpoint(payload, expected)
        command = manifest["command"]
        if (manifest["source_commit"] != baseline["run_commit"] or manifest["physics"] != "cpu"
                or manifest["oracle_state"] or cfg["scene"]["num_envs"] != 1
                or cfg["episode_length_s"] != 10.0 or cfg["sim"]["dt"] != .01
                or cfg["decimation"] != 4 or cfg["sensor_latency_s"] != .02
                or summary["scenario_seeds"] != list(range(2000, 2008)) or not summary["run_completed"]
                or command[command.index("--checkpoint") + 1] != protocol["checkpoint"]
                or command[command.index("--stage-mode") + 1] != "learned"):
            raise ValueError("Historical baseline execution contract mismatch")
        evidence[profile] = {name: file_hash(directory / name) for name in
                             ("manifest.json", "summary.json", "episodes.json", "trace.jsonl.gz")}
    saved = dict(source=source, protocol_sha256=digest(protocol), checkpoint_sha256=file_hash(checkpoint),
                 input_rms_sha256=digest(rms), validation=policy.validation, baseline_reused=True,
                 baseline_sha256=file_hash(ROOT / baseline["episodes"]), baseline_artifacts=evidence,
                 historical_changed_files=changes, physical_steps=0, optimizer_steps=0)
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
    if ((not limits.get("mse_is_diagnostic") and mse > limits["stop_mse_multiple"] * baseline)
            or (flight is not None and flight > limits["stop_flight_kl"])):
        return "LEARNING_GUARD_STOP"
    if mse > limits["warning_mse_multiple"] * baseline or (flight is not None and flight > limits["warning_flight_kl"]):
        return "WARNING"
    return "OK"






def prepare_target(protocol):
    """Verify original assets and baseline contracts offline; reuse no additional physical episodes."""
    import csv
    from .checkpoint import digest, metadata, validate_checkpoint

    root = ROOT / protocol["output_root"]
    root.mkdir(parents=True, exist_ok=True)
    source = source_fingerprint()
    path = root / "preflight.json"
    if path.exists():
        saved = json.loads(path.read_text())
        if saved["source"] != source or saved["protocol_sha256"] != digest(protocol):
            raise ValueError("Target preflight source/protocol changed")
        return saved
    torch.set_num_threads(1)
    probe = BCProbe(protocol)
    baseline_path = ROOT / protocol["baseline"]["episodes"]
    rows = [r for r in csv.DictReader(baseline_path.open()) if r["panel"] == "bc"]
    keys = [(r["profile"], int(r["seed"])) for r in rows]
    expected = {(p, s) for p in protocol["profiles"] for s in range(2000, 2008)}
    success_keys = sorted(key for key, row in zip(keys, rows) if row["success"] == "True")
    if len(keys) != 32 or set(keys) != expected or len(success_keys) != 6:
        raise ValueError("Original 32-episode BC baseline missing or incompatible")
    contracts = {}
    for profile in protocol["profiles"]:
        directory = ROOT / protocol["baseline"]["root"] / profile
        manifest = json.loads((directory / "manifest.json").read_text())
        summary = json.loads((directory / "summary.json").read_text())
        actual_rows = json.loads((directory / "episodes.json").read_text())
        validate_checkpoint(probe.policy_payload, metadata(manifest["config"]))
        if (manifest["physics"] != "cpu" or manifest["config"]["state_source"] != "sensor_emulated"
                or summary["episodes"] != 8 or summary["scenario_seeds"] != list(range(2000, 2008))
                or {(profile, int(r["scenario_seed"])) for r in actual_rows if r["success"]}
                != {key for key in success_keys if key[0] == profile}):
            raise ValueError("Original BC baseline execution contract mismatch")
        # Training/ledger code may change, but the physical task and success implementation may not.
        unchanged = ["source/quadcopter_waypoint/quadcopter_waypoint/tasks/direct/ship_landing_v2/env.py",
                     "source/quadcopter_waypoint/quadcopter_waypoint/tasks/direct/ship_landing_v2/env_cfg.py"]
        unchanged += [f"source/quadcopter_waypoint/quadcopter_waypoint/landing_v2/{name}.py"
                      for name in ("contracts", "evaluator", "observation", "geometry", "motion", "reference", "supervisor", "reward", "runner", "backends/isaac")]
        unchanged.append("source/quadcopter_waypoint/quadcopter_waypoint/utils/physical_deck_attitude_math.py")
        for name in unchanged:
            current = ROOT / name
            original = subprocess.check_output(["git", "show", f'{manifest["source_commit"]}:{name}'], cwd=ROOT)
            if hashlib.sha256(original).hexdigest() != file_hash(current):
                raise ValueError("BC baseline task/control/evaluator source changed: " + name)
        contracts[profile] = dict(manifest_sha256=file_hash(directory / "manifest.json"),
                                  config_sha256=digest(manifest["config"]), contract=manifest["contract"])
    params = resolved_params(protocol, "fixed", root / "fixed")
    (root / "resolved_fixed.yaml").write_text(yaml.safe_dump(params, sort_keys=False))
    agent, context = offline_agent(protocol, "fixed", root / "preflight" / "fixed", probe)
    rollout_path = ROOT / protocol["baseline"]["rollout"]
    raw = torch.load(rollout_path, map_location="cpu", weights_only=False)["stock_rollout"]
    with diagnostic_scope(agent.model):
        output = agent.model(dict(obs=raw["obses"], prev_actions=raw["actions"], is_train=True))
        rollout_check = first_minibatch_evidence(dict(mu=raw["mus"], sigma=raw["sigmas"],
                                                     old_logp_actions=raw["neglogpacs"]), output)
    agent.assert_input_rms()
    agent.writer.close()
    baseline = dict(status="PASS", episodes_sha256=file_hash(baseline_path), success_keys=success_keys,
                    original_checkpoint_sha256=protocol["bc_sha256"], contracts=contracts)
    saved = dict(source=source, protocol_sha256=digest(protocol), bc_sha256=protocol["bc_sha256"],
                 teacher_sha256=file_hash(ROOT / protocol["teacher_dataset"]),
                 baseline_mse_mu=probe.baseline, probe_sha256=probe.fingerprint, samples=len(probe.observation),
                 initialization=context["initialization"], input_rms_sha256=agent.input_rms_fingerprint,
                 original_rollout_sha256=file_hash(rollout_path), original_rollout_forward=rollout_check,
                 baseline=baseline, physical_steps=0, optimizer_steps=0,
                 runtime_contract=dict(episode_length_s=10., policy_dt=.04, max_episode_steps=250))
    with BudgetLedger(protocol).transaction() as state:
        state["baseline"] = baseline
    path.write_text(json.dumps(saved, indent=2))
    return saved


def first_minibatch_evidence(batch, output, limits=None):
    """Check first-loss outputs using optional validated limits and return measured evidence."""
    with torch.no_grad():
        errors = {name: float((batch[old].detach() - output[new].detach()).abs().max())
                  for name, old, new in (("mu_max_error", "mu", "mus"),
                                         ("sigma_max_error", "sigma", "sigmas"),
                                         ("neglogp_max_error", "old_logp_actions", "prev_neglogp"))}
        ratio = torch.exp(batch["old_logp_actions"].detach() - output["prev_neglogp"].detach())
        errors["ratio_max_deviation"] = float((ratio - 1).abs().max())
        selected = (dict(mu_max_error=1e-6, sigma_max_error=1e-6,
                         neglogp_max_error=1e-5, ratio_max_deviation=1e-5)
                    if limits is None else dict(limits))
        if selected.keys() != errors.keys() or any(type(value) is not float for value in selected.values()):
            raise ValueError("Invalid first minibatch limits")
        if any(not __import__("math").isfinite(v) or v > selected[k] for k, v in errors.items()):
            raise ValueError("First real minibatch distribution mismatch: " + str(errors))
        return {**errors, "limits": selected}


class EpisodeProgress:
    """Keep copied pre-reset terminal rows and the last 64 naturally completed episodes."""

    def __init__(self, num_envs):
        """Assign local monotonic episode identities; active episodes remain explicitly unfinished."""
        from collections import deque

        self.active = {i: dict(episode_id=i + 1, env_id=i, status="UNFINISHED")
                       for i in range(num_envs)}
        self.next_id = num_envs + 1
        self.window = deque(maxlen=64)
        self.natural_completed = 0
        self.last_step = -1

    def consume(self, episodes, update, profile, step):
        """Copy and sort one returned step's evidence; repeated calls never count terminals twice."""
        if step == self.last_step:
            return []
        if step < self.last_step:
            raise ValueError("Non-monotonic training evidence step")
        self.last_step = step
        rows = sorted(deepcopy(episodes), key=lambda row: row["env_id"])
        if len({r["env_id"] for r in rows}) != len(rows):
            raise ValueError("Duplicate env_id in terminal evidence")
        for row in rows:
            i = row["env_id"]
            row.update(update=update, profile=profile, policy_step=step,
                       episode_id=self.active[i]["episode_id"])
            natural = row["terminated"] and not row["truncated"] and row["reason"] != "external_cut"
            row["completion"] = "NATURAL" if natural else "EXTERNAL_CUT"
            if natural:
                self.natural_completed += 1
                self.window.append(deepcopy(row))
            self.active[i] = dict(episode_id=self.next_id, env_id=i, status="UNFINISHED",
                                  initialized_after_step=step)
            self.next_id += 1
        return rows

    def no_progress(self):
        """Return true only after 64 natural terminals without true first contact or success."""
        return len(self.window) == 64 and not any(r["first_contact_seen"] or r["success"] for r in self.window)

    def snapshot(self):
        """Return detached progress and unfinished identities, without inventing failed episodes."""
        return deepcopy(dict(natural_completed=self.natural_completed, window=list(self.window),
                             unfinished=list(self.active.values()), last_policy_step=self.last_step))


def validate_target_args(args, protocol, role):
    """Reject any target CLI expansion before Kit; evaluation must match the frozen candidate plan."""
    root = (ROOT / protocol["output_root"]).resolve()
    if args.device != "cpu" or args.state_source != "sensor_emulated" or args.video:
        raise ValueError("Target protocol requires CPU sensor_emulated without video")
    if role == "ppo":
        if (args.arm != "fixed" or args.variant != "bc_init" or args.training_seeds != [42]
                or args.updates != 100 or args.resume or args.restore_only or args.num_envs != 16
                or args.sim_device != "cpu" or args.learner_device != "cpu"
                or args.profile != "combined_warm" or args.seed != 42):
            raise ValueError("Target requires one fixed BC-init seed42 N16 combined_warm 100-update run")
        expected = root / "fixed"
        if args.bc_init and args.bc_init.resolve() != (ROOT / protocol["bc_checkpoint"]).resolve():
            raise ValueError("Target must use original BC checkpoint")
    else:
        ledger = BudgetLedger(protocol)
        state = ledger.read()
        registered = ledger.target_panel(state, args.panel)
        first_seed = 2008 if args.panel.startswith("extended_") else 2000
        if (not registered or args.num_envs != 1 or args.episodes != 8 or args.seed != first_seed
                or args.policy != "checkpoint" or args.stage_mode != "learned"
                or args.profiles != protocol["profiles"] or args.compare_checkpoints
                or args.matrix or args.dev_easy or args.reward_check or args.log_mode != "eval"):
            raise ValueError("Target evaluation requires one registered deterministic N1 four-profile panel")
        plan = json.loads((root / "evaluation_plan.json").read_text())
        update = int(args.panel.rsplit("u", 1)[1])
        candidate = next(c for c in plan["candidates"] if c["update"] == update)
        checkpoint = root / "fixed" / candidate["checkpoint"]
        if (args.checkpoint is None or args.checkpoint.resolve() != checkpoint.resolve()
                or file_hash(checkpoint) != candidate["sha256"]):
            raise ValueError("Target checkpoint path/hash differs from evaluation plan")
        expected = root / "evaluation" / args.panel
    if args.output_dir.resolve() != expected:
        raise ValueError("Target output path cannot split the global ledger")


def panel_result(rows, protocol, bc_keys=(), extended=False):
    """Audit a complete 4x8 panel with predeclared gates and paired BC success changes."""
    seed_start = 2008 if extended else 2000
    expected = {(p, s) for p in protocol["profiles"] for s in range(seed_start, seed_start + 8)}
    keys = [(r["profile"], int(r["scenario_seed"])) for r in rows]
    complete = len(keys) == 32 and set(keys) == expected
    successes = {key for key, row in zip(keys, rows) if row["success"]}
    counts = {p: sum(key[0] == p for key in successes) for p in protocol["profiles"]}
    bc = {tuple(k) for k in bc_keys}
    premature = sum(r["reason"] == "premature_estimated_handover" for r in rows)
    fatal = sum(r["reason"] == "fatal" for r in rows)
    qualified = (complete and min(counts.values()) >= 4 and premature <= 8 and fatal == 0
                 and (extended or len(successes & bc) >= 4))
    return dict(status="COMPLETE" if complete else "INCOMPLETE", episodes=len(rows),
                qualified=qualified, success_by_profile=counts, total_success=len(successes),
                minimum_dynamic_success=min(counts[p] for p in protocol["profiles"][1:]),
                premature=premature, fatal=fatal, retained=len(successes & bc),
                retained_keys=sorted(successes & bc), lost_keys=sorted(bc - successes),
                new_keys=sorted(successes - bc))


def select_candidate(results):
    """Select the unique qualified main candidate using the frozen lexicographic ordering."""
    eligible = [r for r in results if r["qualified"] and r["status"] == "COMPLETE"]
    return min(eligible, key=lambda r: (-r["minimum_dynamic_success"], -r["total_success"],
                                       -r["retained"], r["premature"], r["update"])) if eligible else None


def freeze_evaluation_plan(protocol):
    """Write immutable existing nonzero technical/KL-passing candidates before any evaluation."""
    from .checkpoint import digest

    if is_support_ppo(protocol):
        from .support_ppo import freeze_plan
        return freeze_plan(protocol)
    ledger = BudgetLedger(protocol)
    state = ledger.read()
    ledger.require_active(state)
    arm = state["arms"]["fixed"]
    if arm["status"] not in ("BUDGET_COMPLETE", "NO_PROGRESS", "LEARNING_GUARD_STOP"):
        raise ValueError("Training must finish before freezing evaluation candidates")
    path = ledger.root / "evaluation_plan.json"
    if path.exists():
        plan = json.loads(path.read_text())
        if digest(plan) != state["evaluation"].get("plan_sha256"):
            raise ValueError("Evaluation plan changed")
        return plan
    index = ledger.root / "fixed" / "checkpoints.jsonl"
    records = [json.loads(line) for line in index.read_text().splitlines()] if index.exists() else []
    requested = {1, 20, arm.get("last_guard_passed_update", 0)} - {0}
    candidates = []
    for update in sorted(requested):
        match = [r for r in records if r["update"] == update]
        if len(match) != 1 or update > arm["completed_updates"]:
            continue
        row = match[0]
        checkpoint = ledger.root / "fixed" / row["checkpoint"]
        if (row.get("technical_pass") and row.get("kl_pass") and checkpoint.is_file()
                and file_hash(checkpoint) == row["sha256"]):
            candidates.append(dict(update=update, checkpoint=checkpoint.name, sha256=row["sha256"],
                                   panel=f"main_u{update:03d}"))
    plan = dict(protocol_id=TARGET_ID, protocol_sha256=digest(protocol), source=state["source"],
                candidates=candidates, bc_success_keys=state["baseline"]["success_keys"],
                selection_order=protocol["evaluation"]["selection_order"],
                main_seeds=[2000, 2007], extended_seeds=[2008, 2015],
                status="READY" if candidates else "NOT_RUN")
    # Exclusive creation prevents later model results from replacing the candidate set.
    with path.open("x") as stream:
        json.dump(plan, stream, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    with ledger.transaction() as saved:
        saved["evaluation"]["plan_sha256"] = digest(plan)
    return plan


class BudgetLedger:
    """Single global bounded-protocol ledger, locked and atomic; reservations never refund."""

    def __init__(self, protocol, output=None):
        """Bind to the protocol root; reject alternate output roots before creating any ledger."""
        self.protocol = protocol
        if is_target(protocol) and protocol != yaml.safe_load(TARGET_CONFIG.read_text()):
            raise ValueError("Target budget cannot change its canonical root or protocol")
        if protocol.get("protocol_id") == SUPPORT_ID and protocol != yaml.safe_load(SUPPORT_CONFIG.read_text()):
            raise ValueError("Support-load budget cannot change its canonical root or protocol")
        if is_support_ppo(protocol) and protocol != yaml.safe_load(SUPPORT_PPO_CONFIG.read_text()):
            raise ValueError("Support PPO budget cannot change its canonical root or protocol")
        if is_cuda_pilot(protocol):
            from .cuda_learner_pilot_v1 import validate_protocol
            validate_protocol(protocol)
            config = {CUDA_PILOT_ID: CUDA_PILOT_CONFIG,
                      CUDA_PILOT_V2_ID: CUDA_PILOT_V2_CONFIG,
                      CUDA_PILOT_V3_ID: CUDA_PILOT_V3_CONFIG,
                      OTTER_PPO_ID: OTTER_PPO_CONFIG,
                      OTTER_PPO_V2_ID: OTTER_PPO_V2_CONFIG,
                      OTTER_PPO_V3_ID: OTTER_PPO_V3_CONFIG,
                      OTTER_PPO_V4_ID: OTTER_PPO_V4_CONFIG}[protocol.get("protocol_id")]
            if protocol != yaml.safe_load(config.read_text()):
                raise ValueError("CUDA pilot budget cannot change its canonical root or protocol")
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
                state = dict(protocol_id=self.protocol["protocol_id"], protocol_sha256=digest(self.protocol), status="ACTIVE",
                             teacher_attempts=0, bc_epochs=0, source=None,
                             arms={a: dict(training_starts=0, update_attempts=0, reserved_transitions=0,
                                           step_calls=0, actual_transitions=0, completed_updates=0,
                                           optimized_transitions=0, optimizer_steps=0, status="NOT_RUN")
                                   for a in self.protocol["arms"]},
                             evaluation=dict(episode_attempts=0, reserved_transitions=0, step_calls=0,
                                             actual_transitions=0, panels={}))
            if state["protocol_id"] != self.protocol["protocol_id"] or state["protocol_sha256"] != digest(self.protocol):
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
            baseline = state.get("baseline", {}) if uses_frozen_rms(self.protocol) else state["evaluation"]["panels"].get("bc", {})
            ready = baseline.get("status") == "PASS" if uses_frozen_rms(self.protocol) else (
                baseline.get("status") == "COMPLETE" and baseline.get("successes", 0) > 0)
            if not ready:
                raise ValueError("BASELINE_NOT_READY")
            row = state["arms"][arm]
            if (row["training_starts"] >= self.protocol["budget"]["starts_per_arm"]
                    or sum(x["training_starts"] for x in state["arms"].values()) >= self.protocol["budget"]["training_starts"]):
                raise ValueError("Arm training start exhausted")
            if not uses_frozen_rms(self.protocol) and arm == "fixed" and state["arms"]["adaptive"]["status"] not in ("COMPLETE", "LEARNING_GUARD_STOP"):
                raise ValueError("Adaptive arm must finish first")
            row.update(training_starts=row["training_starts"] + 1, status="RUNNING",
                       command=__import__("sys").argv)

    def reserve_update(self, arm):
        """Charge the declared N×H rollout and update attempt before its first step."""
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
                if (row["step_calls"] + 1) * self.protocol["num_envs"] > row["reserved_transitions"]:
                    raise ValueError("Unreserved training step")
                row["step_calls"] += 1
            else:
                if row["actual_transitions"] + self.protocol["num_envs"] > row["step_calls"] * self.protocol["num_envs"]:
                    raise ValueError("Training step return without invocation")
                row["actual_transitions"] += self.protocol["num_envs"]

    def admit_optimizer_step(self, arm):
        """Reserve an actual Adam invocation before it runs; unknown failed invocations never refund."""
        with self.transaction() as state:
            self.require_active(state)
            row = state["arms"][arm]
            attempts = row.get("optimizer_step_attempts", 0)
            if (row["status"] != "RUNNING" or attempts >= self.protocol["budget"]["optimizer_steps"]
                    or attempts >= row["update_attempts"] * self.protocol["mini_epochs"]):
                raise ValueError("Optimizer step admission exhausted")
            row["optimizer_step_attempts"] = attempts + 1

    def target_panel(self, state, panel):
        """Validate the immutable plan and permit only a planned main or the selected extension."""
        from .checkpoint import digest

        if is_support_ppo(self.protocol):
            from .support_ppo import registered_candidate
            registered_candidate(self, state, panel)
            return True
        self.require_active(state)
        path = self.root / "evaluation_plan.json"
        if not path.exists():
            raise ValueError("Evaluation plan is required")
        plan = json.loads(path.read_text())
        if digest(plan) != state["evaluation"].get("plan_sha256"):
            raise ValueError("Evaluation plan fingerprint changed")
        if panel in {c["panel"] for c in plan["candidates"]}:
            return True
        selected = state["evaluation"].get("selection")
        if selected and panel == f'extended_u{selected["update"]:03d}':
            return True
        raise ValueError("Unknown or unselected target panel")

    def select_extension(self):
        """Persist one selection after every immutable main candidate finishes; never choose a fallback."""
        with self.transaction() as state:
            self.require_active(state)
            if is_support_ppo(self.protocol):
                from .support_ppo import select_confirmation
                return select_confirmation(self, state)
            evaluation = state["evaluation"]
            if "selection" in evaluation:
                return deepcopy(evaluation["selection"])
            plan = json.loads((self.root / "evaluation_plan.json").read_text())
            results = []
            for candidate in plan["candidates"]:
                panel = evaluation["panels"].get(candidate["panel"], {})
                if panel.get("status") != "COMPLETE":
                    raise ValueError("Incomplete main panels cannot select an extension")
                results.append(dict(panel["result"], update=candidate["update"]))
            evaluation["selection"] = select_candidate(results)
            return deepcopy(evaluation["selection"])

    def optimizer_step(self, arm):
        """Count only optimizer post-hook completions, distinct from rollout reservations."""
        with self.transaction() as state:
            self.require_active(state)
            row = state["arms"][arm]
            if uses_frozen_rms(self.protocol) and row["optimizer_steps"] >= row.get("optimizer_step_attempts", 0):
                raise ValueError("Optimizer return without admission")
            row["optimizer_steps"] += 1

    def complete_update(self, arm, status):
        """Record one complete stock update, its guard eligibility, and any declared arm stop."""
        with self.transaction() as state:
            self.require_active(state)
            row = state["arms"][arm]
            row["completed_updates"] += 1
            row["optimized_transitions"] += self.protocol["num_envs"] * self.protocol["horizon"]
            if uses_frozen_rms(self.protocol) and status != "LEARNING_GUARD_STOP":
                row["last_guard_passed_update"] = row["completed_updates"]
            if status in ("LEARNING_GUARD_STOP", "NO_PROGRESS"):
                row["status"] = status
            elif row["completed_updates"] == self.protocol["max_updates_per_run"]:
                row["status"] = "BUDGET_COMPLETE" if uses_frozen_rms(self.protocol) else "COMPLETE"

    def begin_panel(self, panel, source):
        """Register a single non-retryable evaluation panel before its worker starts."""
        with self.transaction() as state:
            self.require_active(state, source)
            panels = state["evaluation"]["panels"]
            registered = self.target_panel(state, panel) if uses_frozen_rms(self.protocol) else panel in self.protocol["evaluation"]["panels"]
            if panel in panels or not registered:
                raise ValueError("Evaluation panel already attempted or unknown")
            if (any(a["status"] == "RUNNING" for a in state["arms"].values())
                    or any(p["status"] == "RUNNING" for p in panels.values())):
                raise ValueError("A recovery worker is already running")
            panels[panel] = dict(status="RUNNING", episodes={}, command=__import__("sys").argv)

    def admit_episode(self, panel, profile, seed):
        """Reserve an episode and all 250 possible transitions before its first policy step."""
        with self.transaction() as state:
            self.require_active(state)
            evaluation = state["evaluation"]
            row = evaluation["panels"][panel]
            key = f"{profile}:{seed}"
            budget = self.protocol["budget"]
            if (row["status"] != "RUNNING" or key in row["episodes"]
                    or profile not in self.protocol["profiles"]
                    or not (2008 <= seed <= 2015 if (is_target(self.protocol) and panel.startswith("extended_")) or (is_support_ppo(self.protocol) and panel.startswith("confirm_")) else 2000 <= seed <= 2007)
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

    def finish_panel(self, panel, completed, successes, result=None):
        """Reconcile admitted episodes and target behavioral audit; preserve legacy BC readiness."""
        with self.transaction() as state:
            row = state["evaluation"]["panels"][panel]
            actual = [e for e in row["episodes"].values() if e["status"] == "COMPLETE"]
            if completed != len(actual) or successes != sum(e["success"] for e in actual):
                raise ValueError("Panel summary differs from admitted completed episodes")
            row.update(status="COMPLETE" if completed == 32 else "INCOMPLETE", completed=completed, successes=successes)
            if uses_frozen_rms(self.protocol):
                if result is None or result["episodes"] != completed or result["total_success"] != successes:
                    raise ValueError("Target panel requires audited behavioral results")
                row["result"] = deepcopy(result)
            if panel == "bc" and (completed != 32 or successes == 0):
                state["status"] = "BASELINE_NOT_READY"

    def technical_stop(self, reason):
        """Latch a technical stop and label interrupted evaluations incomplete, without any refund."""
        with self.transaction() as state:
            state.update(status="TECHNICAL_STOP", reason=str(reason))
            if uses_frozen_rms(self.protocol):
                for arm in state["arms"].values():
                    if arm["status"] == "RUNNING":
                        arm["status"] = "TECHNICAL_STOP"
            for panel in state["evaluation"]["panels"].values():
                if panel["status"] == "RUNNING":
                    panel["status"] = "INCOMPLETE"
                for episode in panel["episodes"].values():
                    if episode["status"] == "RUNNING":
                        episode["status"] = "INCOMPLETE"
