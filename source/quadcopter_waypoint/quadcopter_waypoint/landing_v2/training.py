"""Stock PPO integration helpers; no PPO algorithm or advantage estimator is reimplemented."""

from contextlib import contextmanager
import torch
import yaml
from .motion import CONFIG_ROOT


def profile_at_update(update, experiment=None):
    """Return the one-based update profile from the selected protocol; default remains pilot."""
    cfg = experiment or yaml.safe_load((CONFIG_ROOT / "experiment_pilot.yaml").read_text())
    for item in cfg["schedule"]:
        if item["start"] <= update <= item["end"]:
            return item["profile"]
    raise ValueError("Update exceeds declared pilot budget")


def bootstrap_value(terminated, truncated, next_value, terminal_next_value):
    """Select zero for intrinsic terminations and terminal-next value for external sampling cuts."""
    return torch.where(
        terminated,
        torch.zeros_like(next_value),
        torch.where(truncated, terminal_next_value, next_value),
    )


def optimizer_device_evidence(model, optimizer, expected_device):
    """Return and validate parameter and Adam-moment devices after an update.

    Args:
        model: Model whose trainable parameters must remain on ``expected_device``.
        optimizer: Initialized Adam optimizer containing first and second moments.
        expected_device: Required learner device name.
    Returns:
        Separate sorted device lists for parameters and Adam moment state.
    Raises:
        ValueError: If parameters or moments are absent or use another device.

    Scalar Adam step counters may legitimately stay on CPU and are deliberately
    excluded; only the ``exp_avg`` and ``exp_avg_sq`` tensors
    prove that optimizer work happened on the learner device.
    """
    required = str(torch.device(expected_device))
    parameter_devices = sorted({str(parameter.device) for parameter in model.parameters()})
    moment_devices = sorted({
        str(value.device)
        for state in optimizer.state.values()
        for name, value in state.items()
        if name in ("exp_avg", "exp_avg_sq") and torch.is_tensor(value)
    })
    if parameter_devices != [required]:
        raise ValueError(f"Model parameters are not exclusively on {required}: {parameter_devices}")
    if moment_devices != [required]:
        raise ValueError(f"Adam moments are not exclusively on {required}: {moment_devices}")
    return {"parameter_devices": parameter_devices, "optimizer_moment_devices": moment_devices}


@contextmanager
def preserve_training_rng():
    """Preserve Python/NumPy/Torch CPU/CUDA streams across seeded validation; restore even on failure."""
    import random
    import numpy as np

    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.set_rng_state(torch_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)


def configure_training_profile(context):
    """Validate live vessel binding or admit only the explicit Otter offline parent probe."""
    if "offline_parent_probe" in context:
        experiment = context.get("experiment", {})
        if (context["offline_parent_probe"] is not True
                or experiment.get("protocol_id") not in (
                    "landing-v2-otter-bounded-ppo-20261125-01",
                    "landing-v2-otter-bounded-ppo-20261125-02",
                    "landing-v2-otter-bounded-ppo-20261126-03",
                    "landing-v2-otter-bounded-ppo-20261126-04")
                or experiment.get("vessel_motion", {}).get("profile") != "otter_source_batched_v1"
                or context.get("recovery") is not experiment
                or context.get("probe") is None
                or context.get("wrapper") is not None
                or context.get("ledger") is not None
                or context.get("vessel_profile") is not None):
            raise ValueError("Invalid offline Otter parent-probe context")
        return
    spec = context.get("experiment", {}).get("vessel_motion")
    if spec is None:
        return
    from .vessel_training_v1 import VESSEL_PROFILE, VesselTrainingProfile

    prepared = context.get("vessel_profile")
    task = context["env"].unwrapped
    if (not isinstance(prepared, VesselTrainingProfile) or context.get("recovery") is None
            or spec.get("profile") != VESSEL_PROFILE
            or task.trajectory is not prepared.trajectory
            or task.cfg.profile != VESSEL_PROFILE
            or tuple(task.cfg.scenario_seeds) != prepared.scenario_seeds):
        raise ValueError("Main entry did not install the declared vessel profile")
    context["profile_installer"] = prepared.install
    context["vessel_binding"] = prepared.binding


def install_training_profile(context, profile):
    """Install an epoch profile through the prepared vessel binding or ordinary path."""
    if context.get("experiment", {}).get("vessel_motion") is None:
        context["env"].unwrapped.set_profile(profile, list(range(1000, 1128)))
        return
    installer = context.get("profile_installer")
    if installer is None:
        raise ValueError("Missing prepared vessel profile installer")
    installer(context["env"].unwrapped, profile)


def register_agent(runner, context):
    """Register a thin audit/checkpoint subclass around unmodified rl_games A2CAgent PPO."""
    configure_training_profile(context)
    import copy
    import json
    import random
    import time
    import numpy as np
    from rl_games.algos_torch.a2c_continuous import A2CAgent
    from .checkpoint import metadata, validate_checkpoint, digest, deterministic_action, ppo_warm_start
    from .contracts import OBS_SCHEMA
    from .runner import evaluate
    from .learning_guard import (
        BCProbe, RolloutReference, guard_status, update_metrics, policy_distribution,
        rms_summary, source_fingerprint, is_target, is_support_ppo, is_cuda_pilot,
        uses_frozen_rms, first_minibatch_evidence, EpisodeProgress, file_hash,
    )

    class LandingAgent(A2CAgent):
        """Stock PPO with declared curriculum, validation and complete semantic checkpoint state."""

        def __init__(self, base_name, params):
            """Initialize fresh stock state; BC/PPO warm starts copy models, while resume restores full state."""
            super().__init__(base_name, params)
            self.meta = metadata(
                context["env"].unwrapped.cfg.to_dict(),
                context.get("params_before", params),
            )
            self.meta["learner_device"] = str(self.ppo_device)
            self.recovery = context.get("recovery")
            self.support_ppo = is_support_ppo(self.recovery or {})
            self.cuda_pilot = is_cuda_pilot(self.recovery or {})
            self.target = uses_frozen_rms(self.recovery or {})
            self.input_rms_fingerprint = None
            self.first_minibatch = None
            self.policy_steps = 0
            self.episode_progress = EpisodeProgress(16) if self.target else None
            self.ledger = context.get("ledger")
            self.completed_updates = 0
            self.step_lrs = []
            self.launch_source = context.get("launch_source") or source_fingerprint()
            self.meta["launch_source"] = self.launch_source
            self.meta["parameter_devices"] = sorted({str(parameter.device)
                                                       for parameter in self.model.parameters()})
            if context.get("vessel_binding") is not None:
                self.meta["vessel_binding"] = copy.deepcopy(context["vessel_binding"])
                self.meta["construction_profile"] = context["vessel_binding"]["construction_profile"]
                self.meta["installed_profile"] = context["vessel_binding"]["profile"]
            if self.recovery:
                self.meta["recovery_protocol"] = copy.deepcopy(self.recovery)
            context["agent"] = self
            if "wrapper" in context:
                context["wrapper"].terminal_value = lambda observation: self.get_values(
                    {"obs": observation}
                )
            self.audit = context["output"] / "updates.jsonl"
            self.current_profile = None
            self.save(str(context["output"] / "initial"))
            if context.get("ppo_warm_start"):
                if not (self.support_ppo or self.cuda_pilot) or context.get("bc_init"):
                    raise ValueError("PPO warm start requires its registered protocol and excludes BC")
                if self.cuda_pilot:
                    from .cuda_learner_pilot_v1 import warm_start
                    self.meta["ppo_warm_start"] = warm_start(
                        context["ppo_warm_start"], self.model, self.optimizer, self.meta, self.recovery)
                else:
                    self.meta["ppo_warm_start"] = ppo_warm_start(
                        context["ppo_warm_start"], self.model, self.optimizer, self.meta, self.recovery)
                if self.recovery["input_rms_mode"] != "frozen_parent" or not self.normalize_input:
                    raise ValueError("Support PPO requires normalized input with frozen parent RMS")
                self.model.running_mean_std.eval()
                self.input_rms_fingerprint = digest(self.model.running_mean_std.state_dict())
                self.epoch_num = self.frame = 0
            if context.get("bc_init"):
                state = torch.load(
                    context["bc_init"], map_location=self.ppo_device, weights_only=False
                )
                validate_checkpoint(state, self.meta)
                self.model.load_state_dict(state["model"], strict=True)
                if self.target:
                    if self.recovery["input_rms_mode"] != "frozen_bc" or not self.normalize_input:
                        raise ValueError("Target requires normalize_input with frozen_bc RMS")
                    self.model.running_mean_std.eval()
                    self.input_rms_fingerprint = digest(self.model.running_mean_std.state_dict())
                self.save(str(context["output"] / "bc_initialized"))
            if self.recovery:
                if self.cuda_pilot:
                    from .cuda_learner_pilot_v1 import CudaParentProbe
                    self.probe = context.get("probe") or CudaParentProbe(self.recovery)
                elif self.support_ppo:
                    from .support_ppo import ParentProbe
                    self.probe = context.get("probe") or ParentProbe(self.recovery)
                else:
                    self.probe = context.get("probe") or BCProbe(self.recovery)
                context["initialization"] = self.probe.verify_initialization(self.model, self.optimizer)
                context["initialization"]["scheduler"] = type(self.scheduler).__name__
                if self.support_ppo or self.cuda_pilot:
                    context["initialization"].update(migration=self.meta["ppo_warm_start"], epoch=self.epoch_num,
                                                       frame=self.frame, completed_updates=self.completed_updates)
                expected = "IdentityScheduler" if context["arm"] == "fixed" else "AdaptiveScheduler"
                if type(self.scheduler).__name__ != expected:
                    raise ValueError("Installed stock scheduler mismatch")
                (context["output"] / "initialization.json").write_text(json.dumps(context["initialization"], indent=2))
                self.optimizer.register_step_pre_hook(self.before_optimizer_step)
                self.optimizer.register_step_post_hook(self.after_optimizer_step)
                self.save(str(context["output"] / "u000"))
                with (context["output"] / "checkpoints.jsonl").open("a") as index:
                    index.write(json.dumps(dict(update=0, checkpoint="u000.pth",
                                                sha256=file_hash(context["output"] / "u000.pth"),
                                                model=digest(self.model.state_dict()))) + "\n")

        def assert_input_rms(self):
            """Require every frozen input buffer to remain bitwise identical; return its digest."""
            if getattr(self, "input_rms_fingerprint", None) is not None:
                actual = digest(self.model.running_mean_std.state_dict())
                if actual != self.input_rms_fingerprint:
                    raise ValueError("Frozen input RMS fingerprint changed")
                return actual

        def set_train(self):
            """Use stock training modes, then freeze only input RMS for the declared target protocol."""
            super().set_train()
            if getattr(self, "target", False):
                self.model.running_mean_std.eval()
                self.assert_input_rms()

        def calc_gradients(self, input_dict):
            """Hook only the first actual loss forward per update; leave stock loss/backward untouched."""
            if not self.target or self.first_minibatch is not None:
                return super().calc_gradients(input_dict)
            self.assert_input_rms()

            def inspect_first(module, inputs, output):
                """Read detached actual outputs before stock loss construction without changing them."""
                limits = (context["experiment"]["guard"]["first_minibatch_limits"]
                          if context["experiment"].get("protocol_id") in (
                              "landing-v2-cuda-learner-pilot-20261124-02",
                              "landing-v2-cuda-learner-pilot-20261124-03",
                              "landing-v2-otter-bounded-ppo-20261125-01",
                              "landing-v2-otter-bounded-ppo-20261125-02",
                              "landing-v2-otter-bounded-ppo-20261126-03",
                              "landing-v2-otter-bounded-ppo-20261126-04") else None)
                self.first_minibatch = first_minibatch_evidence(input_dict, output, limits)
                self.first_minibatch["input_rms_sha256"] = self.assert_input_rms()

            hook = self.model.register_forward_hook(inspect_first)
            try:
                return super().calc_gradients(input_dict)
            finally:
                hook.remove()

        def save_progress(self, status):
            """Persist copied terminals and unfinished rollout state, including after an interrupted update."""
            if not self.target:
                return
            snapshot = self.episode_progress.snapshot()
            snapshot.update(status=status, completed_updates=self.completed_updates,
                            current_lengths=self.current_lengths.detach().cpu().tolist()
                            if hasattr(self, "current_lengths") else None,
                            current_rewards=self.current_rewards.detach().cpu().tolist()
                            if hasattr(self, "current_rewards") else None)
            (context["output"] / "training_progress.json").write_text(json.dumps(snapshot, indent=2))

        def before_optimizer_step(self, optimizer, args, kwargs):
            """Observe actual step LR and reject nonfinite gradients before delegating to stock Adam."""
            if self.target and self.ledger:
                # An invocation is spent even when validation rejects it before Adam mutates state.
                self.ledger.admit_optimizer_step(context["arm"])
            rates = [group["lr"] for group in optimizer.param_groups]
            expected_lr = self.recovery["arms"]["fixed"]["learning_rate"]
            if context["arm"] == "fixed" and any(lr != expected_lr for lr in rates):
                raise ValueError("Fixed arm optimizer LR changed")
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in self.model.parameters()):
                raise ValueError("Non-finite optimizer gradient")
            if self.target:
                self.assert_input_rms()
            self.step_lrs.append(rates)

        def after_optimizer_step(self, optimizer, args, kwargs):
            """Charge an actual optimizer step after Adam returns; diagnostics never call this hook."""
            if self.ledger:
                self.ledger.optimizer_step(context["arm"])
            with (context["output"] / "optimizer_steps.jsonl").open("a") as stream:
                stream.write(json.dumps(dict(epoch=self.epoch_num, step_in_update=len(self.step_lrs),
                                             lr=self.step_lrs[-1]), allow_nan=False) + "\n")

        def env_step(self, actions):
            """Admit every real training step, including partial rollouts; validate public action shape."""
            physics = context.get("physics_journal") if self.cuda_pilot else None
            if self.ledger:
                if actions.shape != (16, 4) or not torch.isfinite(actions).all():
                    raise ValueError("Invalid training action protocol")
                self.ledger.training_step(context["arm"], returned=False)
            before = physics.begin_step(context["env"].unwrapped) if physics else None
            returned = False
            try:
                result = super().env_step(actions)
                returned = True
                if self.ledger:
                    # Charge the returned transition before fallible physics diagnostics.
                    self.ledger.training_step(context["arm"], returned=True)
            finally:
                if physics:
                    physics.end_step(context["env"].unwrapped, before, returned)
            episodes = copy.deepcopy(result[3].get("episodes", []))
            if self.target:
                self.policy_steps += 1
                rows = self.episode_progress.consume(episodes, self.epoch_num, self.current_profile, self.policy_steps)
                if rows:
                    with (context["output"] / "training_episodes.jsonl").open("a") as stream:
                        for row in rows:
                            stream.write(json.dumps(row, allow_nan=False) + "\n")
            return result

        def play_steps(self):
            """Time the actual stock rollout separately for the CUDA pilot receipt."""
            started = time.monotonic()
            try:
                return super().play_steps()
            finally:
                if self.cuda_pilot:
                    self.rollout_seconds = time.monotonic() - started

        def train_actor_critic(self, input_dict):
            """Measure synchronized CUDA optimizer work while preserving the stock call order."""
            if not self.cuda_pilot:
                return super().train_actor_critic(input_dict)
            torch.cuda.synchronize(self.ppo_device)
            started = time.monotonic()
            try:
                return super().train_actor_critic(input_dict)
            finally:
                torch.cuda.synchronize(self.ppo_device)
                self.optimization_seconds = getattr(self, "optimization_seconds", 0.) + time.monotonic() - started

        def prepare_dataset(self, batch_dict):
            """Clone the fixed rollout reference, then use stock dataset/advantage normalization unchanged."""
            if self.recovery:
                self.rollout_reference = RolloutReference(batch_dict)
                raw = {k: v.detach().cpu().clone() for k, v in batch_dict.items() if isinstance(v, torch.Tensor)}
            super().prepare_dataset(batch_dict)
            if self.recovery:
                prepared = {k: v.detach().cpu().clone() for k, v in self.dataset.values_dict.items()
                            if isinstance(v, torch.Tensor)}
                buffer = {k: v.detach().cpu().clone() for k, v in self.experience_buffer.tensor_dict.items()
                          if isinstance(v, torch.Tensor)}
                # Stock exposes normalized advantages only at the prepared-dataset boundary.
                # Do not reconstruct a raw GAE field and label it an original rollout buffer.
                torch.save(dict(stock_rollout=raw, stock_experience_buffer=buffer, stock_prepared_dataset=prepared,
                                missing_rollout_fields=[k for k in ("advantages", "returns", "rewards", "values", "dones", "mus", "sigmas") if k not in raw and k not in buffer],
                                public_flight_mask=self.rollout_reference.flight.cpu(),
                                source=self.launch_source),
                           context["output"] / f"rollout_u{self.epoch_num:03d}.pth")

        def get_full_state_weights(self):
            """Add schema/configs/probe, RNG and scheduler state; simulator/sensor history is not resumed."""
            self.assert_input_rms()
            state = super().get_full_state_weights()
            if not hasattr(self, "meta"):
                return state
            probe = torch.linspace(-0.5, 0.5, OBS_SCHEMA.dim).repeat(3, 1)
            state.update(
                landing_v2=copy.deepcopy(self.meta),
                kind="ppo",
                probe=dict(
                    observation=probe,
                    action=deterministic_action(self.model, probe).cpu(),
                ),
                rng=dict(
                    torch=torch.get_rng_state(),
                    cuda=(
                        torch.cuda.get_rng_state_all()
                        if torch.cuda.is_available()
                        else []
                    ),
                    numpy=np.random.get_state(),
                    python=random.getstate(),
                ),
                scheduler=dict(last_lr=self.last_lr, entropy_coef=self.entropy_coef),
            )
            state["frame"] = self.epoch_num * self.batch_size
            if self.target:
                state["input_rms_sha256"] = self.assert_input_rms()
                state["training_progress"] = self.episode_progress.snapshot()
            if self.recovery:
                state["epoch"] = self.completed_updates
                state["frame"] = self.completed_updates * self.batch_size
                state["recovery"] = dict(completed_updates=self.completed_updates,
                                         launch_source=self.launch_source,
                                         protocol_sha256=digest(self.recovery),
                                         config_sha256=digest(self.meta["params"]),
                                         budget=self.ledger.read() if self.ledger else None)
            return state

        def save(self, fn):
            """Save exact standard optimizer/model/RMS state and a small reviewable hash sidecar."""
            state = self.get_full_state_weights()
            self.assert_input_rms()
            torch.save(state, fn + ".pth")
            if "landing_v2" in state:
                with open(fn + ".manifest.json", "w") as f:
                    json.dump(
                        dict(
                            epoch=state["epoch"],
                            frame=state["frame"],
                            model=digest(state["model"]),
                            optimizer=digest(state["optimizer"]),
                            metadata=self.meta,
                        ),
                        f,
                        indent=2,
                    )

        def restore(self, fn, set_epoch=True):
            """Restore optimizer/model/RMS/counters/RNG; explicitly start a fresh simulator episode."""
            state = torch.load(fn, map_location=self.ppo_device, weights_only=False)
            validate_checkpoint(state, self.meta, resume=True)
            self.set_full_state_weights(state, set_epoch=set_epoch)
            self.last_lr = state["scheduler"]["last_lr"]
            self.entropy_coef = state["scheduler"]["entropy_coef"]
            torch.set_rng_state(state["rng"]["torch"].cpu())
            np.random.set_state(state["rng"]["numpy"])
            random.setstate(state["rng"]["python"])
            if state["rng"]["cuda"]:
                torch.cuda.set_rng_state_all(state["rng"]["cuda"])
            assert digest(self.model.state_dict()) == digest(state["model"])
            assert digest(self.optimizer.state_dict()) == digest(state["optimizer"])
            context["restore_evidence"] = dict(
                model_exact=True,
                optimizer_exact=True,
                epoch=self.epoch_num,
                frame=self.frame,
                simulation_state_restored=False,
            )
            (context["output"] / "restore.json").write_text(
                json.dumps(context["restore_evidence"], indent=2)
            )

        def train_epoch(self):
            """Delegate stock PPO, aggregate full-update diagnostics, save then stop at frozen boundaries."""
            profile = profile_at_update(self.epoch_num, context.get("experiment"))
            if (context.get("experiment", {}).get("protocol_id")
                    in ("landing-v2-otter-bounded-ppo-20261125-01",
                        "landing-v2-otter-bounded-ppo-20261125-02",
                        "landing-v2-otter-bounded-ppo-20261126-03",
                        "landing-v2-otter-bounded-ppo-20261126-04")):
                if profile != "otter_source_batched_v1" or context.get("vessel_binding") is None:
                    raise ValueError("Otter rollout is not bound to its archived vessel profile")
            if profile != self.current_profile:
                install_training_profile(context, profile)
                self.obs = self.env_reset()
                self.current_profile = profile
            if self.ledger:
                self.ledger.reserve_update(context["arm"])
            self.step_lrs = []
            self.first_minibatch = None
            self.optimization_seconds = 0.
            self.assert_input_rms()
            started = time.monotonic()
            result = super().train_epoch()
            metrics = update_metrics(result, self.train_result)
            if not all(np.isfinite(v) for group in (metrics["mean"], metrics["last"]) for v in group.values()):
                raise ValueError("Non-finite stock update metric")
            if any(not torch.isfinite(p).all() for p in self.model.parameters()):
                raise ValueError("Non-finite policy parameter")
            self.assert_input_rms()
            if self.target and self.first_minibatch is None:
                raise ValueError("Missing first real minibatch check")
            if not self.recovery:
                self.completed_updates += 1
            record = dict(
                epoch=self.epoch_num,
                transitions=self.epoch_num * self.batch_size,
                profile=profile,
                reward_mean=float(self.experience_buffer.tensor_dict["rewards"].mean()),
                **metrics,
                update_seconds=time.monotonic() - started,
            )
            if context.get("vessel_binding") is not None:
                record["vessel_binding"] = copy.deepcopy(context["vessel_binding"])
            if self.recovery:
                mu, sigma = policy_distribution(self.model, self.rollout_reference.observation)
                kl = self.rollout_reference.kl(mu, sigma)
                probe = self.probe.measure(self.model)
                if self.support_ppo or self.cuda_pilot:
                    from .support_ppo import support_guard
                    status = support_guard(probe, kl, self.recovery)
                else:
                    status = guard_status(probe["mse_mu"], self.probe.baseline, kl, self.recovery["guard"])
                self.assert_input_rms()
                if is_target(self.recovery) and status != "LEARNING_GUARD_STOP" and self.episode_progress.no_progress():
                    status = "NO_PROGRESS"
                rates = [lr for step in self.step_lrs for lr in step]
                record.update(fixed_reference_kl=kl, guard=status,
                              lr=dict(steps=self.step_lrs, min=min(rates), max=max(rates), last=rates[-1]),
                              completed_updates=self.completed_updates + 1, sigma_mean=sigma.mean(0).cpu().tolist(),
                              rms=rms_summary(self.model), launch_source=self.launch_source)
                record["parent_probe" if (self.support_ppo or self.cuda_pilot) else "bc_probe"] = probe
                if self.cuda_pilot:
                    device_evidence = optimizer_device_evidence(
                        self.model, self.optimizer, self.ppo_device)
                    record.update(model_device=device_evidence["parameter_devices"][0],
                                  optimizer_device=device_evidence["optimizer_moment_devices"][0],
                                  **device_evidence,
                                  rollout_seconds=self.rollout_seconds,
                                  optimization_seconds=self.optimization_seconds,
                                  post_rollout_total_seconds=max(0., time.monotonic() - started - self.rollout_seconds))
                if self.support_ppo or self.cuda_pilot:
                    # Value targets are in stock scaled-return units; retain value RMS/head pairing.
                    record["critic_scale"] = {key: dict(mean=float(self.dataset.values_dict[key].mean()),
                                                        std=float(self.dataset.values_dict[key].std()),
                                                        max_abs=float(self.dataset.values_dict[key].abs().max()))
                                              for key in ("old_values", "returns") if key in self.dataset.values_dict}
                if self.target:
                    record.update(first_minibatch=self.first_minibatch, input_rms_sha256=self.assert_input_rms(),
                                  training_progress=self.episode_progress.snapshot())
                    if not (self.support_ppo or self.cuda_pilot):
                        record.update(probe_warning=probe["mse_mu"] > 2 * self.probe.baseline,
                                      probe_high_drift=probe["mse_mu"] > 4 * self.probe.baseline)
                self.completed_updates += 1
                self.ledger.complete_update(context["arm"], status)
                record["budget"] = self.ledger.read()["arms"][context["arm"]]
                if self.completed_updates % self.recovery["save_every"] == 0:
                    self.save(str(context["output"] / f"u{self.completed_updates:03d}"))
                with (context["output"] / "checkpoints.jsonl").open("a") as index:
                    index.write(json.dumps(dict(update=self.completed_updates,
                                                checkpoint=f"u{self.completed_updates:03d}.pth",
                                                model=digest(self.model.state_dict()),
                                                technical_pass=True, kl_pass=status != "LEARNING_GUARD_STOP",
                                                sha256=file_hash(context["output"] / f"u{self.completed_updates:03d}.pth"))) + "\n")
                if self.target:
                    self.save_progress(record["budget"]["status"])
                if status in ("LEARNING_GUARD_STOP", "NO_PROGRESS"):
                    self.max_epochs = self.epoch_num
            with self.audit.open("a") as f:
                f.write(json.dumps(record, allow_nan=False) + "\n")
            if not self.recovery and self.epoch_num % 100 == 0:
                model = self.model

                class View:
                    """Expose only public-observation inference for periodic validation."""

                    def action(self, observation):
                        """Use current frozen means without altering the PPO model's RMS or RNG."""
                        return deterministic_action(model, observation)

                with preserve_training_rng():
                    for p in (
                        "approach_static",
                        "moving_warm",
                        "rotating_warm",
                        "combined_warm",
                    ):
                        evaluate(
                            context["env"],
                            p,
                            View(),
                            32,
                            2000,
                            context["output"] / f"validation_{self.epoch_num}" / p,
                            log_mode="train",
                        )
                install_training_profile(context, profile)
                self.obs = self.env_reset()
                self.dones.zero_()
                self.current_rewards.zero_()
                self.current_lengths.zero_()
            return result

    runner.algo_factory.register_builder(
        "a2c_continuous", lambda **kwargs: LandingAgent(**kwargs)
    )


def create_rlgames_wrapper(env, device):
    """Wrap actual rl_games I/O and correct external cuts using terminal-next critic values."""
    from isaaclab_rl.rl_games import RlGamesVecEnvWrapper

    class LandingWrapper(RlGamesVecEnvWrapper):
        """Keep intrinsic termination at zero bootstrap; correct stock current-value timeout approximation."""

        def __init__(self):
            """Use the frozen linear 0.01 reward scale; actor/critic share the same public inputs."""
            super().__init__(
                env, rl_device=device, clip_obs=float("inf"), clip_actions=1.0
            )
            self.terminal_value = None
            self.gamma = 0.99
            self.reward_scale = 0.01

        def step(self, actions):
            """Return official wrapper data, adding only terminal-next bootstrap on explicit external cuts."""
            obs, reward, done, info = super().step(actions)
            cut = info.get("external_truncation")
            if cut is not None and cut.any():
                if self.terminal_value is None:
                    raise RuntimeError(
                        "External cut requires a terminal-next critic callback"
                    )
                terminal_value = self.terminal_value(
                    info["terminal_observation"].to(device)
                ).flatten()
                cut = cut.to(device)
                correction = bootstrap_value(
                    done & ~cut, cut, torch.zeros_like(terminal_value), terminal_value
                )
                # Stock PPO will apply the frozen linear reward scale once after env.step.
                # Pre-dividing here places gamma*V(terminal-next) in shaped-reward units.
                reward = reward + self.gamma * correction / self.reward_scale
                info["time_outs"] = torch.zeros_like(
                    done
                )  # Disable the stock V(current) approximation.
            return obs, reward, done, info

    return LandingWrapper()
