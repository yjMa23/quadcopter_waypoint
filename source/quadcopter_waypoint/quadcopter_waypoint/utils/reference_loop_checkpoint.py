"""Versioned checkpoint compatibility and frozen, single-normalization rl_games inference."""

import hashlib
import json
import torch
from quadcopter_waypoint.utils.reference_loop_contract import CONTRACT, check_contract


def checkpoint_metadata(env_config: dict) -> dict:
    """Fingerprint dynamics, geometry, thresholds and controller settings, independent of reset distribution."""
    selected = {
        key: value
        for key, value in env_config.items()
        if key.startswith(
            (
                "controller_",
                "safe_",
                "hard_",
                "reference_",
                "stage_",
                "tangential_",
                "ascent_",
                "max_descent",
                "settle_",
                "success_",
                "robot_landing_",
                "landing_success_",
                "contact_force_",
                "terminal_",
                "attitude_",
                "deck_edge_",
                "max_physical_",
            )
        )
    }
    selected.update(
        {
            key: env_config.get(key)
            for key in (
                "robot",
                "deck",
                "ground_slab",
                "decimation",
                "pad_thickness",
                "deck_size_x",
                "deck_size_y",
                "deck_motion_mode",
                "deck_contact_sensor",
                "ground_contact_sensor",
                "max_flight_height",
                "max_xy_distance",
                "min_crash_height",
                "episode_length_s",
                "is_finite_horizon",
            )
        }
    )
    sim = env_config.get("sim", {})
    selected["sim"] = {
        key: sim.get(key)
        for key in (
            "dt",
            "gravity",
            "physx",
            "physics_material",
            "device",
            "use_fabric",
        )
    }
    serialized = json.dumps(
        selected,
        sort_keys=True,
        default=lambda obj: (
            f"{obj.__module__}:{obj.__qualname__}" if callable(obj) else str(obj)
        ),
    )
    return dict(
        contract=CONTRACT.copy(),
        configuration_sha256=hashlib.sha256(serialized.encode()).hexdigest(),
        semantic_configuration=json.loads(serialized),
        env_config=env_config,
    )


def validate_checkpoint(checkpoint: dict, expected: dict) -> None:
    """Validate all version tags and physical configuration before loading any model or RMS tensors."""
    actual = checkpoint.get("reference_loop", {})
    check_contract(actual.get("contract", {}))
    # Full saved configuration is authoritative. Recompute with the current checker so early
    # project snapshots cannot bypass newly covered fields using an incomplete recorded digest.
    if "env_config" not in actual:
        raise ValueError(
            "incompatible checkpoint: full saved environment configuration required"
        )
    saved_fingerprint = checkpoint_metadata(actual["env_config"])[
        "configuration_sha256"
    ]
    if saved_fingerprint != expected["configuration_sha256"]:
        raise ValueError(
            "incompatible checkpoint physical/control/evaluator configuration"
        )


def tree_digest(value) -> str:
    """Hash nested tensor/optimizer/normalization state deterministically across processes."""
    digest = hashlib.sha256()

    def visit(item):
        """Append type, shape and exact contiguous data recursively to the running digest."""
        if isinstance(item, torch.Tensor):
            tensor = item.detach().cpu().contiguous()
            digest.update(str((tensor.dtype, tuple(tensor.shape))).encode())
            digest.update(tensor.numpy().tobytes())
        elif isinstance(item, dict):
            for key in sorted(item, key=str):
                digest.update(str(key).encode())
                visit(item[key])
        elif isinstance(item, (list, tuple)):
            for element in item:
                visit(element)
        else:
            digest.update(repr(item).encode())

    visit(value)
    return digest.hexdigest()


def deterministic_action(model, observation):
    """Infer clamped means once through model-owned RMS without changing flags, statistics or CPU RNG."""
    modes = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        with torch.inference_mode(), torch.random.fork_rng(devices=[]):
            return (
                model(
                    dict(
                        obs=observation,
                        is_train=False,
                        prev_actions=None,
                        rnn_states=None,
                    )
                )["mus"]
                .clamp(-1, 1)
                .clone()
            )
    finally:
        for module, mode in modes:
            module.training = mode


class FrozenReferencePolicy:
    """Load a compatible 42D rl_games model on CPU and verify deterministic checkpoint parity."""

    def __init__(self, path, expected):
        """Reject legacy metadata before building a network; compare saved fixed observations exactly."""
        from rl_games.algos_torch.model_builder import ModelBuilder

        payload = torch.load(path, map_location="cpu", weights_only=False)
        validate_checkpoint(payload, expected)
        params = payload["reference_loop"]["agent_config"]
        config = params["config"]
        self.model = (
            ModelBuilder()
            .load(params)
            .build(
                dict(
                    actions_num=4,
                    input_shape=(42,),
                    num_seqs=1,
                    value_size=1,
                    normalize_input=config["normalize_input"],
                    normalize_value=config["normalize_value"],
                )
            )
        )
        self.model.load_state_dict(payload["model"], strict=True)
        self.model.eval()
        rms_before = tree_digest(self.model.running_mean_std.state_dict())
        actual = self.action(payload["reference_probe"]["observation"])
        torch.testing.assert_close(
            actual, payload["reference_probe"]["action"], atol=0, rtol=0
        )
        assert tree_digest(self.model.running_mean_std.state_dict()) == rms_before
        self.validation = dict(
            status="PASS",
            fixed_action_max_error=0.0,
            normalization_frozen=True,
            epoch=payload["epoch"],
            frame=payload["frame"],
            device="cpu",
            configuration_sha256=expected["configuration_sha256"],
            stored_fingerprint_recomputed=payload["reference_loop"][
                "configuration_sha256"
            ]
            != expected["configuration_sha256"],
        )

    def action(self, observation):
        """Return deterministic N x 4 normalized actions from public, unnormalized N x 42 observations."""
        return deterministic_action(self.model, observation)
