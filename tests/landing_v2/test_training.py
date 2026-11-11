"""Checkpoint semantic/device contracts and independent terminal bootstrap behavior."""

from copy import deepcopy
import pytest
import torch
from quadcopter_waypoint.landing_v2.checkpoint import (
    metadata,
    validate_checkpoint,
    build_model,
    save_policy,
    FrozenPolicy,
)
from quadcopter_waypoint.landing_v2.training import bootstrap_value, profile_at_update


def test_semantic_versions_reject_but_device_profile_changes_are_explicit(tmp_path):
    """Network semantics cannot be changed by a device move or hidden padding of legacy observations."""
    meta = metadata()
    payload = {"landing_v2": meta}
    for key in ("obs_hash", "action_version", "control_version"):
        bad = deepcopy(payload)
        bad["landing_v2"][key] = "wrong"
        with pytest.raises(ValueError):
            validate_checkpoint(bad, meta)
    changed = deepcopy(meta)
    changed["learner_device"] = "cuda:0"
    changed["profile"] = "combined_warm"
    assert validate_checkpoint(payload, changed)["distribution_changed"]
    bad = deepcopy(payload)
    bad["landing_v2"]["reward_hash"] = "changed"
    with pytest.raises(ValueError):
        validate_checkpoint(bad, meta, resume=True)
    model = build_model()
    path = tmp_path / "model.pth"
    save_policy(path, model, kind="bc")
    policy = FrozenPolicy(path)
    probe = torch.zeros(2, 39)
    torch.testing.assert_close(
        policy.action(probe), policy.action(probe), atol=0, rtol=0
    )
    assert policy.validation["fixed_action_max_error"] == 0


def test_intrinsic_horizon_zeroes_value_and_external_cut_uses_terminal_next_obs():
    """Never bootstrap a terminated task, or use a reset observation for an external cut."""
    v = bootstrap_value(
        torch.tensor([True, False]),
        torch.tensor([False, True]),
        torch.tensor([99.0, 99.0]),
        torch.tensor([3.0, 4.0]),
    )
    assert v.tolist() == [0.0, 4.0]
    assert [profile_at_update(i) for i in (1, 100, 101, 201, 301, 500)] == [
        "approach_static",
        "approach_static",
        "moving_warm",
        "rotating_warm",
        "combined_warm",
        "combined_warm",
    ]


def test_v1_audit_registration_does_not_capture_v2_contract():
    """The legacy registration hook must dispatch by task identity, not a shared attribute name."""
    from types import SimpleNamespace
    from quadcopter_waypoint.imitation.reference_loop_agent import (
        register_reference_loop_runner,
    )
    from quadcopter_waypoint.landing_v2.contracts import TASK_ID

    register_reference_loop_runner(
        SimpleNamespace(),
        SimpleNamespace(unwrapped=SimpleNamespace(contract={"task": TASK_ID})),
        SimpleNamespace(),
        {},
    )


def test_metadata_handles_runner_callable_configuration_objects():
    """rl_games turns reward_shaper into a callable instance before constructing the agent."""
    from rl_games.common.tr_helpers import DefaultRewardsShaper

    m = metadata(
        params={"config": {"reward_shaper": DefaultRewardsShaper(scale_value=0.01)}}
    )
    assert "DefaultRewardsShaper" in m["params"]["config"]["reward_shaper"]


def test_resume_rejects_incompatible_optimizer_and_rollout_configuration():
    """Resume cannot silently change the optimization objective or batch/return protocol."""
    actual = metadata()
    expected = deepcopy(actual)
    expected["params"]["config"]["gamma"] = 0.5
    with pytest.raises(ValueError):
        validate_checkpoint(
            {"landing_v2": actual, "kind": "ppo"}, expected, resume=True
        )


def test_completed_teacher_rows_cannot_start_more_descent_attempts():
    """Quota-complete rows must park through the public action interface while peers finish."""
    from quadcopter_waypoint.landing_v2.baselines import teacher_action_for_active_rows
    from quadcopter_waypoint.landing_v2.contracts import OBS_SCHEMA

    obs = torch.zeros(2, OBS_SCHEMA.dim)
    obs[:, OBS_SCHEMA.slices["e_d"]] = torch.tensor([0.0, 0.0, 0.5])
    action = teacher_action_for_active_rows(obs, torch.tensor([False, True]))
    assert action[0, 2] < 0 and action[0, 3] > 0
    assert action[1].tolist() == [0.0, 0.0, 0.0, -1.0]


def test_stage_ablation_changes_only_public_stage_action(tmp_path):
    """Fixed-stage evaluation must preserve all three neural velocity outputs exactly."""
    from quadcopter_waypoint.landing_v2.baselines import FixedStagePolicy
    from quadcopter_waypoint.landing_v2.contracts import OBS_SCHEMA

    model = build_model()
    path = tmp_path / "policy.pth"
    save_policy(path, model)
    base = FrozenPolicy(path)
    obs = torch.zeros(2, OBS_SCHEMA.dim)
    before = base.action(obs)
    after = FixedStagePolicy(base).action(obs)
    torch.testing.assert_close(before[:, :3], after[:, :3], atol=0, rtol=0)
    assert after[:, 3].tolist() == [1.0, 1.0]


def test_periodic_validation_cannot_reseed_the_training_random_stream():
    """Evaluation seed2000 must not overwrite Python/NumPy/Torch exploration RNG states."""
    import random
    import numpy as np
    from quadcopter_waypoint.landing_v2.training import preserve_training_rng

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    before = (random.getstate(), np.random.get_state(), torch.get_rng_state().clone())
    with preserve_training_rng():
        random.seed(2000)
        np.random.seed(2000)
        torch.manual_seed(2000)
        torch.rand(5)
    assert random.getstate() == before[0]
    assert np.array_equal(np.random.get_state()[1], before[1][1])
    assert torch.equal(torch.get_rng_state(), before[2])
