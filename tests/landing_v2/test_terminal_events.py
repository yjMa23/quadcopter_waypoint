"""No-Kit terminal resolution must agree with reward, bootstrap and checkpoint semantics."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from quadcopter_waypoint.landing_v2 import evaluator
from quadcopter_waypoint.landing_v2.checkpoint import metadata, validate_checkpoint
from quadcopter_waypoint.landing_v2.reward import RewardModel
from quadcopter_waypoint.landing_v2.training import bootstrap_value


def resolver(n=1):
    """Return the real per-row resolver, failing clearly while its interface is absent."""
    assert hasattr(evaluator, "TerminalEvents"), "Unified terminal event resolver is missing"
    return evaluator.TerminalEvents(n, "cpu")


def resolve(events, success=None, failure=None, failure_code=None, abort=None, deadline=None, cut=None):
    """Resolve literal row inputs; omitted flags are false and evaluator codes are zero."""
    n = events.reason_code.numel()
    return events.resolve(
        torch.tensor(success or [False] * n),
        torch.tensor(failure or [False] * n),
        torch.tensor(failure_code or [0] * n),
        torch.tensor(abort or [False] * n),
        torch.tensor(deadline or [False] * n),
        torch.tensor(cut or [False] * n),
    )


def event_reward(result):
    """Use frozen RewardModel coefficients and return only the actual terminal term."""
    n = result["terminated"].numel()
    z = torch.zeros(n)
    _, terms = RewardModel().transition(
        torch.zeros(n, 3), torch.zeros(n, 3), torch.zeros(n, 3), z, z,
        z.bool(), z.bool(), result["success_event"], result["failed_terminal_event"], 0.04,
    )
    return terms["terminal"]


@pytest.mark.parametrize("flags,reason", [({"abort": [True]}, "control_abort"),
                                        ({"deadline": [True]}, "deadline")])
def test_abort_and_deadline_each_pay_failure_once(flags, reason):
    """Missing abort/deadline edges or replayed edges must change the frozen -30 total."""
    events = resolver()
    first = resolve(events, **flags)
    second = resolve(events, **flags)
    assert event_reward(first).tolist() == [-30.0]
    assert event_reward(second).tolist() == [0.0]
    assert events.REASONS[int(events.reason_code[0])] == reason
    assert events.failure_event_count.tolist() == [1]
    assert events.success_event_count.tolist() == [0]


def test_success_exactly_at_deadline_wins_without_failure():
    """A legal success on the last sample earns +80 without a deadline penalty."""
    events = resolver()
    result = resolve(events, success=[True], deadline=[True])
    assert result["success"].tolist() == [True]
    assert result["terminated"].tolist() == [True]
    assert event_reward(result).tolist() == [80.0]
    assert events.failure_event_count.tolist() == [0]
    assert events.success_event_count.tolist() == [1]


def test_abort_suppresses_raw_success_and_multiple_failures_pay_once():
    """Abort suppresses raw success; physical failure outranks abort and deadline."""
    events = resolver(2)
    result = resolve(events, success=[True, True], failure=[False, True],
                     failure_code=[0, 2], abort=[True, True], deadline=[True, True])
    assert result["success"].tolist() == [False, False]
    assert event_reward(result).tolist() == [-30.0, -30.0]
    assert [events.REASONS[int(x)] for x in events.reason_code] == [
        "control_abort", "premature_estimated_handover"]


def test_latched_fatal_reason_survives_later_abort_and_partial_reset():
    """Historical fatal codes survive another consume; reset clears only selected event rows."""
    events = resolver(2)
    first = resolve(events, failure=[True, True], failure_code=[1, 4], abort=[True, True])
    assert event_reward(first).tolist() == [-30.0, -30.0]
    again = resolve(events, abort=[True, True], success=[True, True])
    assert event_reward(again).tolist() == [0.0, 0.0]
    assert events.REASONS[int(events.reason_code[0])] == "fatal"
    events.reset(torch.tensor([1]))
    result = resolve(events, success=[False, True], abort=[True, False])
    assert event_reward(result).tolist() == [0.0, 80.0]
    assert events.failure_event_count.tolist() == [1, 0]
    assert events.success_event_count.tolist() == [0, 1]


def test_external_cut_retains_terminal_next_bootstrap_and_no_penalty():
    """Sampling cuts bootstrap the final observation; genuine terminal rows always zero value."""
    events = resolver(3)
    result = resolve(events, abort=[False, True, False], cut=[True, True, False])
    assert result["truncated"].tolist() == [True, False, False]
    assert event_reward(result).tolist() == [0.0, -30.0, 0.0]
    values = bootstrap_value(result["terminated"], result["truncated"],
                             torch.tensor([99., 99., 99.]), torch.tensor([3., 4., 5.]))
    assert values.tolist() == [3.0, 0.0, 99.0]
    assert events.failure_event_count.tolist() == [0, 1, 0]


def test_evaluator_partial_reset_also_resets_event_rows():
    """Environment evaluator reset must reset its resolver without touching other rows."""
    e = evaluator.LandingEvaluator(2, "cpu")
    assert hasattr(e, "terminal_events"), "Evaluator reset must own terminal event state"
    resolve(e.terminal_events, abort=[True, True])
    e.reset(torch.tensor([1]), 0)
    assert e.terminal_events.failure_event_count.tolist() == [1, 0]


def test_resume_validates_event_semantics_but_legacy_evaluation_remains_allowed():
    """Missing or changed event semantics reject PPO resume while old evaluation still loads."""
    expected = metadata()
    assert expected.get("reward_event_version"), "Reward-event version is missing"
    assert expected.get("reward_event_hash"), "Reward-event semantic hash is missing"
    for key in ("reward_event_version", "reward_event_hash"):
        actual = deepcopy(expected)
        actual.pop(key)
        payload = {"landing_v2": actual, "kind": "ppo"}
        validate_checkpoint(payload, expected)
        with pytest.raises(ValueError, match="reward.event"):
            validate_checkpoint(payload, expected, resume=True)
        actual[key] = "changed"
        with pytest.raises(ValueError, match="reward.event"):
            validate_checkpoint(payload, expected, resume=True)


def terminal_task(success=False, failure_code=0, abort=False, deadline=False, cut=False):
    """Bind real terminal serialization to tensor state, replacing only native simulator access."""
    import ast
    from pathlib import Path

    path = Path("source/quadcopter_waypoint/quadcopter_waypoint/tasks/direct/ship_landing_v2/env.py")
    cls = next(node for node in ast.parse(path.read_text()).body if isinstance(node, ast.ClassDef))
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "_get_dones")
    scope = {"torch": torch}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), scope)
    e = evaluator.LandingEvaluator(1, "cpu")
    e.success[:] = success
    e.failure[:] = bool(failure_code)
    e.failure_code[:] = failure_code
    e.elapsed_s[:] = 10.0 if deadline else 1.0
    z = torch.zeros(1)
    task = SimpleNamespace(
        evaluator=e, supervisor=SimpleNamespace(aborted=torch.tensor([abort]), abort_reason=z,
                                               recoveries=z, authority=~torch.tensor([abort]), support_s=z),
        reward_model=RewardModel(), cfg=SimpleNamespace(episode_length_s=10.0),
        _sim_step_counter=4, _consume=lambda sample: None, render_mode=None,
        external_cut=torch.tensor([cut]), applied_terminal=torch.tensor([False]),
        applied_authority=torch.tensor([not abort]),
        extras={"episodes": [], "physics": [{"sample_id": 4, "reward": [0.0]}]},
        _get_observations=lambda: {"policy": torch.zeros(1, 39)},
        truth=SimpleNamespace(fatal=torch.tensor([False]), contact_state=SimpleNamespace(
            e_d=torch.zeros(1, 3), u_d=torch.zeros(1, 3)), angle_rad=z, angular_speed_rps=z),
    )
    for name in ("episode_return", "step_reward", "actor_return", "terminal_return", "raw_stage_min",
                 "raw_stage_max", "stage_decrease_events", "stage_increase_events", "first_estimated_contact_s",
                 "first_contact_time", "first_contact_angle", "first_contact_angular", "max_force",
                 "false_positive", "false_negative", "terminal_count", "sample_count", "saturation_count",
                 "stage_change", "scene_seed"):
        setattr(task, name, z.clone())
    task.contact_seen = torch.tensor([False])
    task.first_contact_error = torch.zeros(1, 3)
    task.first_contact_velocity = torch.zeros(1, 3)
    return task, scope["_get_dones"]


@pytest.mark.parametrize("flags,reason,reward", [
    ({"abort": True, "success": True}, "control_abort", -30.0),
    ({"deadline": True}, "deadline", -30.0),
    ({"deadline": True, "success": True}, "success", 80.0),
    ({"failure_code": 1, "abort": True}, "fatal", -30.0),
    ({"cut": True}, "external_cut", 0.0),
])
def test_environment_reward_reason_trace_and_counts_agree(flags, reason, reward):
    """Real terminal wiring must reconcile trace/return, reason priority and terminal masks."""
    task, get_dones = terminal_task(**flags)
    terminated, truncated = get_dones(task)
    row = task.extras["episodes"][0]
    assert row["reason"] == reason
    assert row["success"] == (reason == "success")
    assert task.step_reward.tolist() == [reward]
    assert row["return_"] == reward
    assert task.extras["physics"][-1]["reward"] == [reward]
    assert row["success_event_count"] == int(reward == 80.0)
    assert row["failure_event_count"] == int(reward == -30.0)
    assert row["terminated"] == terminated.item() == (reason != "external_cut")
    assert row["truncated"] == truncated.item() == (reason == "external_cut")


def test_terminal_settlement_preserves_dense_trace_precision():
    """Adding zero terminal reward must not downcast the existing physics trace samples."""
    task, get_dones = terminal_task(cut=True)
    task.extras["physics"][-1]["reward"] = [0.123456789123]
    get_dones(task)
    assert task.extras["physics"][-1]["reward"] == [0.123456789123]
