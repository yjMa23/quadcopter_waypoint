"""GUI scene-query compatibility must not weaken physical or training contracts."""

from copy import deepcopy

import pytest
import torch

from quadcopter_waypoint.landing_v2.checkpoint import (
    FrozenPolicy, build_model, digest, metadata, save_policy, validate_checkpoint,
)


@pytest.fixture
def headless_checkpoint(tmp_path):
    """Save a stock PPO model with a small headless physical config; return path and payload."""
    cfg = dict(sim=dict(dt=.01, gravity=[0., 0., -9.81], enable_scene_query_support=False),
               decimation=4, episode_length_s=10., is_finite_horizon=True)
    path = tmp_path / "headless.pth"
    payload = save_policy(path, build_model(), metadata(cfg), kind="ppo")
    return path, payload


def test_gui_query_compatibility_preserves_model_outputs_and_strict_defaults(headless_checkpoint):
    """Only explicit GUI inference may accept the SDK's read-only query switch; tensors stay exact."""
    path, payload = headless_checkpoint
    cfg = deepcopy(payload["landing_v2"]["env_config"])
    cfg["sim"]["enable_scene_query_support"] = True
    expected = metadata(cfg)
    with pytest.raises(ValueError, match="Incompatible physical model"):
        FrozenPolicy(path, expected=expected)
    original = deepcopy(expected)
    gui = FrozenPolicy(path, expected=expected, allow_gui_scene_queries=True)
    assert expected == original
    assert digest(gui.model.state_dict()) == digest(payload["model"])
    assert gui.validation["gui_scene_queries"] == dict(evaluation_only=True, checkpoint=False, runtime=True)
    torch.testing.assert_close(gui.action(payload["probe"]["observation"]), payload["probe"]["action"], atol=0, rtol=0)
    # The evaluation adapter does not change the shared strict checker used by resume.
    with pytest.raises(ValueError, match="Incompatible physical model"):
        validate_checkpoint(payload, expected, resume=True)


@pytest.mark.parametrize("change", ["dt", "gravity", "decimation", "deadline"])
def test_gui_query_compatibility_still_rejects_physical_changes(headless_checkpoint, change):
    """A GUI query switch cannot hide changed integration, gravity, policy rate or task horizon."""
    path, payload = headless_checkpoint
    cfg = deepcopy(payload["landing_v2"]["env_config"])
    cfg["sim"]["enable_scene_query_support"] = True
    if change == "dt":
        cfg["sim"]["dt"] = .02
    elif change == "gravity":
        cfg["sim"]["gravity"][2] = -8.
    elif change == "decimation":
        cfg["decimation"] = 2
    else:
        cfg["episode_length_s"] = 20.
    with pytest.raises(ValueError, match="Incompatible physical model"):
        FrozenPolicy(path, expected=metadata(cfg), allow_gui_scene_queries=True)


def test_headless_inference_needs_no_gui_adapter(headless_checkpoint):
    """An ordinary headless checkpoint load must retain its existing strict behavior."""
    path, payload = headless_checkpoint
    policy = FrozenPolicy(path, expected=payload["landing_v2"])
    assert policy.validation["fixed_action_max_error"] == 0
