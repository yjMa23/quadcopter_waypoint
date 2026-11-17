"""Schema-sized standard rl_games models and semantic checkpoint validation."""

import copy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import torch
import yaml
from .contracts import OBS_SCHEMA, ACTION_VERSION, CONTROL_VERSION, TASK_ID
from .motion import CONFIG_ROOT
from .reference import ControlLimits
from .evaluator import REWARD_EVENT_VERSION, REWARD_EVENT_SEMANTICS

AGENT_CFG = (
    Path(__file__).resolve().parents[1]
    / "tasks/direct/ship_landing_v2/agents/rl_games_ppo_cfg.yaml"
)


def digest(value):
    """Hash nested configuration or tensor state with stable key order and exact tensor bytes."""
    h = hashlib.sha256()

    def visit(x):
        """Append one nested leaf/collection to the digest in deterministic serialization order."""
        if isinstance(x, torch.Tensor):
            x = x.detach().cpu().contiguous()
            h.update(str((x.dtype, tuple(x.shape))).encode())
            h.update(x.numpy().tobytes())
        elif isinstance(x, dict):
            for k in sorted(x, key=str):
                h.update(str(k).encode())
                visit(x[k])
        elif isinstance(x, (list, tuple)):
            for v in x:
                visit(v)
        else:
            h.update(str(x).encode())

    visit(value)
    return h.hexdigest()


def metadata(env_cfg=None, params=None):
    """Return config/semantic fingerprints, including event semantics separate from coefficients."""
    cfg = env_cfg or {}
    physics = {
        k: cfg[k]
        for k in (
            "robot",
            "deck",
            "ground_slab",
            "sim",
            "decimation",
            "episode_length_s",
            "is_finite_horizon",
        )
        if k in cfg
    }
    clean = lambda x: json.loads(
        json.dumps(
            x,
            default=lambda o: (
                f'{o.__module__}:{getattr(o, "__qualname__", type(o).__qualname__)}'
                if callable(o)
                else str(o)
            ),
        )
    )
    return dict(
        task=TASK_ID,
        obs_hash=OBS_SCHEMA.hash,
        obs_dim=OBS_SCHEMA.dim,
        action_version=ACTION_VERSION,
        control_version=CONTROL_VERSION,
        control_hash=digest(asdict(ControlLimits.from_config())),
        evaluator_hash=digest(
            yaml.safe_load((CONFIG_ROOT / "evaluator.yaml").read_text())
        ),
        state_hash=digest(
            dict(
                source=cfg.get("state_source", "sensor_emulated"),
                latency=cfg.get("sensor_latency_s", 0.02),
                contact_estimator="geometry-motion-imu-residual-v1",
            )
        ),
        reward_hash=digest(yaml.safe_load((CONFIG_ROOT / "reward.yaml").read_text())),
        reward_event_version=REWARD_EVENT_VERSION,
        reward_event_hash=digest(REWARD_EVENT_SEMANTICS),
        physics_hash=digest(clean(physics)) if physics else None,
        profile=cfg.get("profile"),
        learner_device="cpu",
        env_config=clean(cfg),
        params=clean(params or yaml.safe_load(AGENT_CFG.read_text())["params"]),
    )


def validate_checkpoint(payload, expected, resume=False):
    """Validate payload against expected metadata; strict resume also requires reward-event parity."""
    actual = payload.get("landing_v2", {})
    for key in (
        "task",
        "obs_hash",
        "action_version",
        "control_version",
        "control_hash",
        "evaluator_hash",
        "state_hash",
    ):
        if actual.get(key) != expected.get(key):
            raise ValueError(f"Incompatible checkpoint {key}")
    if (
        expected.get("physics_hash") is not None
        and actual.get("physics_hash") != expected["physics_hash"]
    ):
        raise ValueError("Incompatible physical model")
    if resume and (
        actual.get("reward_hash") != expected.get("reward_hash")
        or payload.get("kind") not in (None, "ppo")
    ):
        raise ValueError("Resume requires matching reward and PPO optimizer semantics")
    if resume:
        for key in ("reward_event_version", "reward_event_hash"):
            if not actual.get(key) or actual.get(key) != expected.get(key):
                raise ValueError(f"Incompatible PPO resume reward-event semantics: {key}")
        optimizer_keys = (
            "normalize_input",
            "normalize_value",
            "horizon_length",
            "minibatch_size",
            "mini_epochs",
            "gamma",
            "tau",
            "critic_coef",
            "bounds_loss_coef",
            "e_clip",
            "value_bootstrap",
            "learning_rate",
            "lr_schedule",
            "schedule_type",
        )
        for key in optimizer_keys:
            if actual["params"]["config"].get(key) != expected["params"]["config"].get(
                key
            ):
                raise ValueError(f"Incompatible PPO resume configuration: {key}")
    return dict(
        distribution_changed=actual.get("profile") != expected.get("profile"),
        device_migration=actual.get("learner_device") != expected.get("learner_device"),
    )


def build_model(params=None, device="cpu"):
    """Build the stock 64-64 shared actor/critic using schema dimensions and standard RMS."""
    from rl_games.algos_torch.model_builder import ModelBuilder

    params = params or yaml.safe_load(AGENT_CFG.read_text())["params"]
    cfg = params["config"]
    return (
        ModelBuilder()
        .load(params)
        .build(
            dict(
                actions_num=4,
                input_shape=(OBS_SCHEMA.dim,),
                num_seqs=1,
                value_size=1,
                normalize_input=cfg["normalize_input"],
                normalize_value=cfg["normalize_value"],
            )
        )
        .to(device)
    )


def deterministic_action(model, observation):
    """Return clamped means for raw observations, preserving all tensor/module/RNG state."""
    from .learning_guard import policy_distribution

    mu, _ = policy_distribution(model, observation)
    return mu.clamp(-1, 1)


def save_policy(path, model, meta=None, kind="bc", extra=None):
    """Save model/RMS plus a deterministic roundtrip probe; additional optimizer state is explicit."""
    meta = copy.deepcopy(meta or metadata())
    probe = torch.linspace(-0.5, 0.5, OBS_SCHEMA.dim).repeat(3, 1)
    payload = dict(
        landing_v2=meta,
        kind=kind,
        model=model.state_dict(),
        epoch=0,
        frame=0,
        probe=dict(observation=probe, action=deterministic_action(model, probe).cpu()),
    )
    payload.update(extra or {})
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    return payload


class FrozenPolicy:
    """Validated deterministic policy; CPU equality and explicit device-migration tolerance are distinct."""

    def __init__(self, path, expected=None, device="cpu", control_parent=None,
                 allow_gui_scene_queries=False):
        """Validate frozen inference; optional GUI queries leave all dynamics/resume checks strict."""
        payload = torch.load(path, map_location="cpu", weights_only=False)
        expected = copy.deepcopy(expected or metadata())
        gui_queries = None
        if allow_gui_scene_queries:
            cfg = copy.deepcopy(expected.get("env_config", {}))
            sim = cfg.get("sim", {})
            saved_sim = payload.get("landing_v2", {}).get("env_config", {}).get("sim", {})
            if (sim.get("enable_scene_query_support") is True
                    and saved_sim.get("enable_scene_query_support") is False):
                # Isaac Lab enables read-only queries for GUI picking. Recompute from
                # the runtime config with only that switch restored, so any dynamics
                # difference still fails the unchanged strict physical hash check.
                sim["enable_scene_query_support"] = False
                expected["physics_hash"] = metadata(cfg)["physics_hash"]
                gui_queries = dict(evaluation_only=True, checkpoint=False, runtime=True)
        migration = None
        if control_parent is not None:
            from .learning_guard import file_hash

            if (file_hash(path) != control_parent["checkpoint_sha256"]
                    or expected["control_version"] != control_parent["candidate_version"]
                    or expected["control_hash"] != control_parent["candidate_hash"]):
                raise ValueError("Control evaluation parent/hash mismatch")
            migration = dict(evaluation_only=True, **control_parent)
            # Keep the strict checker: only these two explicitly declared control fields change.
            expected["control_version"] = control_parent["parent_version"]
            expected["control_hash"] = control_parent["parent_hash"]
        comparison = validate_checkpoint(payload, expected)
        self.model = build_model(payload["landing_v2"]["params"], device)
        self.model.load_state_dict(payload["model"], strict=True)
        self.model.eval()
        actual = self.action(payload["probe"]["observation"]).cpu()
        tolerance = (
            1e-5
            if str(device) != "cpu"
            or str(payload["landing_v2"].get("learner_device", "cpu")) != "cpu"
            else 0
        )
        torch.testing.assert_close(
            actual, payload["probe"]["action"], atol=tolerance, rtol=tolerance
        )
        self.validation = dict(
            **comparison,
            fixed_action_max_error=float(
                (actual - payload["probe"]["action"]).abs().max()
            ),
            device=str(device),
            tolerance=tolerance,
            control_evaluation=migration,
            gui_scene_queries=gui_queries,
        )

    def action(self, observation):
        """Infer from public unnormalized observations, using model-owned normalization once."""
        return deterministic_action(self.model, observation)


def ppo_warm_start(path, model, optimizer, expected, protocol):
    """Copy a hash-bound parent model only; validate declared migrations and reset seed42 RNG.

    ``expected`` is the current environment contract. Optimizer/RNG/counters from
    the checkpoint are intentionally never loaded; value head and value RMS stay paired.
    """
    import random
    import numpy as np
    from .learning_guard import file_hash, SUPPORT_PPO_ID

    if protocol.get("protocol_id") != SUPPORT_PPO_ID or file_hash(path) != protocol["parent_sha256"]:
        raise ValueError("PPO warm-start parent SHA256/protocol mismatch")
    state = torch.load(path, map_location="cpu", weights_only=False)
    actual = state.get("landing_v2", {})
    migration = protocol["migration"]
    control = migration["control"]
    if (actual.get("control_version") != control["parent_version"]
            or actual.get("control_hash") != control["parent_hash"]
            or expected.get("control_version") != control["candidate_version"]
            or expected.get("control_hash") != control["candidate_hash"]
            or actual.get("reward_hash") != migration["reward_hash"]
            or expected.get("reward_hash") != migration["reward_hash"]
            or state.get("kind") != "ppo"):
        raise ValueError("PPO warm-start control/reward/model contract mismatch")
    for key in ("reward_event_version", "reward_event_hash"):
        if actual.get(key) != migration["parent_" + key] or expected.get(key) != migration[key]:
            raise ValueError("PPO warm-start undeclared reward-event migration")
    parent_expected = copy.deepcopy(expected)
    parent_expected.update(control_version=control["parent_version"], control_hash=control["parent_hash"])
    validate_checkpoint(state, parent_expected)
    if optimizer.state_dict()["state"]:
        raise ValueError("PPO warm-start requires a new empty Adam")
    model.load_state_dict(state["model"], strict=True)
    if digest(model.running_mean_std.state_dict()) != protocol["input_rms_sha256"]:
        raise ValueError("PPO warm-start input RMS mismatch")
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    return dict(evaluation_only=False, parent_sha256=protocol["parent_sha256"],
                control=copy.deepcopy(control),
                reward_event={key: dict(parent=actual.get(key), current=expected[key])
                              for key in ("reward_event_version", "reward_event_hash")},
                model_only=True, seed=42, optimizer_restored=False, rng_restored=False,
                counters_restored=False, critic_note="Parent critic has not adapted to new terminal-event returns")
