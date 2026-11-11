"""Stock PPO integration helpers; no PPO algorithm or advantage estimator is reimplemented."""

from contextlib import contextmanager
import torch
import yaml
from .motion import CONFIG_ROOT


def profile_at_update(update):
    """Return the preregistered curriculum profile for a one-based PPO update number."""
    cfg = yaml.safe_load((CONFIG_ROOT / "experiment_pilot.yaml").read_text())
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


def register_agent(runner, context):
    """Register a thin audit/checkpoint subclass around unmodified rl_games A2CAgent PPO."""
    import copy
    import json
    import random
    import time
    import numpy as np
    from rl_games.algos_torch.a2c_continuous import A2CAgent
    from .checkpoint import metadata, validate_checkpoint, digest, deterministic_action
    from .contracts import OBS_SCHEMA
    from .runner import evaluate

    class LandingAgent(A2CAgent):
        """Stock PPO with declared curriculum, validation and complete semantic checkpoint state."""

        def __init__(self, base_name, params):
            """Initialize official optimizer/RMS; BC initializes model only, resume restores full state."""
            super().__init__(base_name, params)
            self.meta = metadata(
                context["env"].unwrapped.cfg.to_dict(),
                context.get("params_before", params),
            )
            self.meta["learner_device"] = str(self.ppo_device)
            context["agent"] = self
            if "wrapper" in context:
                context["wrapper"].terminal_value = lambda observation: self.get_values(
                    {"obs": observation}
                )
            self.audit = context["output"] / "updates.jsonl"
            self.current_profile = None
            self.save(str(context["output"] / "initial"))
            if context.get("bc_init"):
                state = torch.load(
                    context["bc_init"], map_location=self.ppo_device, weights_only=False
                )
                validate_checkpoint(state, self.meta)
                self.model.load_state_dict(state["model"], strict=True)
                self.save(str(context["output"] / "bc_initialized"))

        def get_full_state_weights(self):
            """Add schema/configs/probe, RNG and scheduler state; simulator/sensor history is not resumed."""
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
            return state

        def save(self, fn):
            """Save exact standard optimizer/model/RMS state and a small reviewable hash sidecar."""
            state = self.get_full_state_weights()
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
            """Delegate one complete standard PPO update, then bounded evaluation every 100 updates."""
            profile = profile_at_update(self.epoch_num)
            if profile != self.current_profile:
                context["env"].unwrapped.set_profile(profile, list(range(1000, 1128)))
                self.obs = self.env_reset()
                self.current_profile = profile
            started = time.monotonic()
            result = super().train_epoch()
            values = self.train_result
            record = dict(
                epoch=self.epoch_num,
                transitions=self.epoch_num * self.batch_size,
                profile=profile,
                reward_mean=float(self.experience_buffer.tensor_dict["rewards"].mean()),
                actor_loss=float(values[0].detach()),
                critic_loss=float(values[1].detach()),
                entropy=float(values[2].detach()),
                kl=float(values[3].detach()),
                update_seconds=time.monotonic() - started,
            )
            with self.audit.open("a") as f:
                f.write(json.dumps(record) + "\n")
            if self.epoch_num % 100 == 0:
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
                context["env"].unwrapped.set_profile(profile, list(range(1000, 1128)))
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
