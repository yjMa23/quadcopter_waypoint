"""Audit and serialize the official rl_games PPO agent without changing its optimization algorithm."""

import copy
import json
import random
from pathlib import Path
import numpy as np
import torch
from rl_games.algos_torch import a2c_continuous, players, torch_ext
from quadcopter_waypoint.utils.reference_loop_checkpoint import (
    checkpoint_metadata,
    validate_checkpoint,
    tree_digest,
    deterministic_action,
)


class ReferenceLoopAgent(a2c_continuous.A2CAgent):
    """Thin audit/checkpoint extension for the bounded CPU ReferenceLoop PPO smoke."""

    def __init__(self, base_name, params):
        """Create the official 42D agent on explicit CPU devices and record untouched scratch state."""
        config = params["config"]
        if config["device"] != "cpu" or config["device_name"] != "cpu":
            raise ValueError(
                "ReferenceLoop learner device and device_name must explicitly be cpu"
            )
        super().__init__(base_name, params)
        self.reference_metadata = copy.deepcopy(config["reference_loop_metadata"])
        self.audit_dir = Path(config.get("reference_audit_dir") or self.nn_dir)
        self.audit_dir.mkdir(parents=True, exist_ok=True)
        self.audit_file = self.audit_dir / "updates.jsonl"
        if self.audit_file.exists():
            raise FileExistsError(
                f"refusing to overwrite training audit {self.audit_file}"
            )
        self._batch_audit = []
        self._current_input = None
        self.model.register_forward_hook(self._audit_forward)
        self.save(str(self.audit_dir / "constructed"))
        self._audit(
            dict(
                event="constructed",
                epoch=self.epoch_num,
                frame=self.frame,
                optimizer_sha256=tree_digest(self.optimizer.state_dict()),
                device=str(self.ppo_device),
            )
        )

    def _audit(self, row):
        """Append one finite JSON evidence event; append-only files prevent silent run replacement."""
        with self.audit_file.open("a") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")

    def _audit_forward(self, module, inputs, result):
        """Measure clipping from the actual optimization forward pass, without another RMS update."""
        if self._current_input is None or not inputs[0].get("is_train"):
            return
        ratio = torch.exp(
            self._current_input["old_logp_actions"] - result["prev_neglogp"].detach()
        )
        self._clip_fraction = float(((ratio - 1).abs() > self.e_clip).float().mean())
        if not torch.isfinite(ratio).all():
            raise FloatingPointError("nonfinite PPO ratio")

    def trancate_gradients_and_step(self):
        """Measure actual pre-clipping gradients, then delegate the entire optimizer step to rl_games."""
        self._gradient_norm = float(
            torch.sqrt(
                sum(
                    p.grad.detach().double().square().sum()
                    for p in self.model.parameters()
                    if p.grad is not None
                )
            )
        )
        if not np.isfinite(self._gradient_norm):
            raise FloatingPointError("nonfinite PPO gradient")
        return super().trancate_gradients_and_step()

    def calc_gradients(self, input_dict):
        """Validate real minibatches and record standard loss/KL/entropy/gradient diagnostics."""
        for key, value in input_dict.items():
            if (
                isinstance(value, torch.Tensor)
                and value.is_floating_point()
                and not torch.isfinite(value).all()
            ):
                raise FloatingPointError(f"nonfinite PPO input {key}")
        self._current_input = input_dict
        try:
            super().calc_gradients(input_dict)
        finally:
            self._current_input = None
        actor, critic, entropy, kl = self.train_result[:4]
        row = dict(
            actor_loss=float(actor.detach()),
            critic_loss=float(critic.detach()),
            entropy=float(entropy.detach()),
            kl=float(kl.detach()),
            gradient_norm=self._gradient_norm,
            clip_fraction=self._clip_fraction,
            advantage_mean=float(input_dict["advantages"].mean()),
            value_mean=float(input_dict["old_values"].mean()),
        )
        if not all(np.isfinite(value) for value in row.values()):
            raise FloatingPointError("nonfinite PPO statistics")
        self._batch_audit.append(row)

    def train_epoch(self):
        """Run the unmodified rollout/update and prove actor/value heads and parameters change finitely."""
        before = {
            key: value.detach().clone() for key, value in self.model.named_parameters()
        }
        self._batch_audit = []
        result = super().train_epoch()
        deltas = {
            key: float((value.detach() - before[key]).double().square().sum())
            for key, value in self.model.named_parameters()
        }
        actor_delta = (
            sum(value for key, value in deltas.items() if ".mu." in key) ** 0.5
        )
        critic_delta = (
            sum(value for key, value in deltas.items() if ".value." in key) ** 0.5
        )
        if not all(torch.isfinite(p).all() for p in self.model.parameters()):
            raise FloatingPointError("nonfinite updated parameters")
        if actor_delta <= 0 or critic_delta <= 0:
            raise AssertionError("actor/critic head parameters did not update")
        rewards = self.experience_buffer.tensor_dict["rewards"]
        if not torch.isfinite(rewards).all():
            raise FloatingPointError("nonfinite rollout rewards")
        self._audit(
            dict(
                event="update",
                epoch=self.epoch_num,
                frame_before=self.frame,
                rollout_shape=list(self.experience_buffer.tensor_dict["obses"].shape),
                reward_mean=float(rewards.mean()),
                actor_head_delta_l2=actor_delta,
                critic_head_delta_l2=critic_delta,
                minibatches=self._batch_audit,
            )
        )
        return result

    def get_full_state_weights(self):
        """Extend official model/optimizer/count/RMS state with versions, probe and random/scheduler state."""
        state = super().get_full_state_weights()
        state["reference_loop"] = copy.deepcopy(self.reference_metadata)
        fixed = torch.linspace(-0.5, 0.5, 42, device="cpu").repeat(3, 1)
        state["reference_probe"] = dict(
            observation=fixed, action=deterministic_action(self.model, fixed)
        )
        state["reference_rng"] = dict(
            torch=torch.get_rng_state(),
            numpy=np.random.get_state(),
            python=random.getstate(),
        )
        state["reference_scheduler"] = dict(
            last_lr=self.last_lr, entropy_coef=self.entropy_coef
        )
        return state

    def save(self, fn):
        """Write an official checkpoint plus a reviewable version/config/hash sidecar."""
        state = self.get_full_state_weights()
        torch_ext.save_checkpoint(fn, state)
        sidecar = dict(
            reference_loop=self.reference_metadata,
            epoch=state["epoch"],
            frame=state["frame"],
            model_sha256=tree_digest(state["model"]),
            optimizer_sha256=tree_digest(state["optimizer"]),
        )
        Path(fn + ".manifest.json").write_text(
            json.dumps(sidecar, indent=2, default=str) + "\n"
        )

    def restore(self, fn, set_epoch=True):
        """Restore and verify optimizer, counters, RMS and RNG before any resumed update."""
        state = torch_ext.load_checkpoint(fn)
        validate_checkpoint(state, self.reference_metadata)
        self.set_full_state_weights(state, set_epoch=set_epoch)
        self.last_lr = state["reference_scheduler"]["last_lr"]
        self.entropy_coef = state["reference_scheduler"]["entropy_coef"]
        torch.set_rng_state(state["reference_rng"]["torch"])
        np.random.set_state(state["reference_rng"]["numpy"])
        random.setstate(state["reference_rng"]["python"])
        assert torch.equal(torch.get_rng_state(), state["reference_rng"]["torch"])
        assert np.array_equal(
            np.random.get_state()[1], state["reference_rng"]["numpy"][1]
        )
        assert random.getstate() == state["reference_rng"]["python"]
        assert tree_digest(self.model.state_dict()) == tree_digest(state["model"])
        assert tree_digest(self.optimizer.state_dict()) == tree_digest(
            state["optimizer"]
        )
        assert self.epoch_num == state["epoch"] and self.frame == state["frame"]
        torch.testing.assert_close(
            deterministic_action(self.model, state["reference_probe"]["observation"]),
            state["reference_probe"]["action"],
            atol=0,
            rtol=0,
        )
        self._audit(
            dict(
                event="restored",
                epoch=self.epoch_num,
                frame=self.frame,
                optimizer_sha256=tree_digest(self.optimizer.state_dict()),
                model_sha256=tree_digest(self.model.state_dict()),
                rms_sha256=tree_digest(self.model.running_mean_std.state_dict()),
                rng_restored=True,
                fixed_action_max_error=0.0,
            )
        )


class ReferenceLoopPlayer(players.PpoPlayerContinuous):
    """Enforce the same semantic compatibility in the official play entrypoint."""

    def restore(self, fn):
        """Reject incompatible versions before delegating model/RMS loading to official player."""
        state = torch_ext.load_checkpoint(fn)
        validate_checkpoint(state, self.config["reference_loop_metadata"])
        return super().restore(fn)


def register_reference_loop_runner(runner, env, env_cfg, agent_cfg):
    """Register audited stock PPO only for the versioned reference task, leaving legacy algorithms intact."""
    from quadcopter_waypoint.utils.reference_loop_contract import TASK_ID

    if getattr(env.unwrapped, "contract", {}).get("task") != TASK_ID:
        return
    metadata = checkpoint_metadata(env_cfg.to_dict())
    metadata["env_config"] = env_cfg.to_dict()
    metadata["agent_config"] = copy.deepcopy(agent_cfg["params"])
    # Remove callable objects from serialized configuration while preserving qualified identity in fingerprints.
    metadata = json.loads(
        json.dumps(
            metadata,
            default=lambda obj: (
                f"{obj.__module__}:{obj.__qualname__}" if callable(obj) else str(obj)
            ),
        )
    )
    agent_cfg["params"]["config"]["reference_loop_metadata"] = metadata
    runner.algo_factory.register_builder(
        "a2c_continuous", lambda **kwargs: ReferenceLoopAgent(**kwargs)
    )
    runner.player_factory.register_builder(
        "a2c_continuous", lambda **kwargs: ReferenceLoopPlayer(**kwargs)
    )
