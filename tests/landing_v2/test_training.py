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


def recovery_protocol(tmp_path):
    """Return the frozen protocol with an isolated ledger location for non-physics tests."""
    import yaml
    from quadcopter_waypoint.landing_v2.motion import CONFIG_ROOT

    protocol = yaml.safe_load((CONFIG_ROOT / "experiment_recovery_v1.yaml").read_text())
    protocol["output_root"] = str(tmp_path / "recovery")
    return protocol


def complete_test_baseline(ledger):
    """Supply 32 admitted synthetic terminal episodes to test training admission without physics."""
    for profile in ledger.protocol["profiles"]:
        for seed in range(2000, 2008):
            ledger.admit_episode("bc", profile, seed)
            ledger.evaluation_step("bc", profile, seed, returned=False)
            ledger.evaluation_step("bc", profile, seed, returned=True)
            ledger.finish_episode("bc", profile, seed, success=profile == "approach_static" and seed == 2000)
    ledger.finish_panel("bc", completed=32, successes=1)


def test_update_metrics_use_all_stock_results_and_keep_last_separate():
    """A changing mini-epoch must not be reported as its last minibatch alone."""
    from quadcopter_waypoint.landing_v2.learning_guard import update_metrics

    values = [torch.tensor(float(x)) for x in (1, 3, 8)]
    result = (0, 0, 0, 0, values, values, values, values, values, 1e-4, 1)
    metrics = update_metrics(result, (values[-1],) * 4)
    assert metrics["mean"]["actor_loss"] == 4.0
    assert metrics["last"]["actor_loss"] == 8.0


def test_fixed_rollout_reference_is_cloned_and_empty_flight_is_not_a_number():
    """Rolling stock mu/sigma replacements must not move the diagnostic reference."""
    from quadcopter_waypoint.landing_v2.learning_guard import RolloutReference, guard_status
    from quadcopter_waypoint.landing_v2.contracts import OBS_SCHEMA

    obs = torch.zeros(3, 39)
    obs[:, OBS_SCHEMA.slices["supervisor"]] = torch.tensor([0., 0., 1., 0.])
    mu, sigma = torch.zeros(3, 4), torch.ones(3, 4)
    reference = RolloutReference(dict(obses=obs, mus=mu, sigmas=sigma))
    mu.add_(1)
    same = reference.kl(torch.zeros(3, 4), sigma)
    assert same == {"all_mean": 0.0, "flight_mean": "N/A", "samples": 3, "flight_samples": 0}
    shifted = reference.kl(mu, sigma)
    assert shifted["all_mean"] == 2.0
    assert guard_status(1.0, 1.0, same, {"warning_mse_multiple": 2, "stop_mse_multiple": 4,
                        "warning_flight_kl": .03, "stop_flight_kl": .1}) == "OK"


def test_diagnostic_restores_all_submodule_modes_state_and_rng_on_failure():
    """Mixed RMS/module flags and all random streams survive even a failing diagnostic."""
    import random
    import numpy as np
    from quadcopter_waypoint.landing_v2.learning_guard import diagnostic_scope, policy_distribution
    from quadcopter_waypoint.landing_v2.checkpoint import digest

    model = build_model()
    model.train()
    model.running_mean_std.eval()
    flags = [m.training for m in model.modules()]
    state = digest(model.state_dict())
    rng = (random.getstate(), deepcopy(np.random.get_state()), torch.get_rng_state().clone())
    policy_distribution(model, torch.zeros(5, 39))
    with pytest.raises(RuntimeError):
        with diagnostic_scope(model):
            next(model.parameters()).add_(3)
            model.train()
            random.random()
            np.random.rand()
            torch.rand(2)
            raise RuntimeError("diagnostic failure")
    assert digest(model.state_dict()) == state
    assert [m.training for m in model.modules()] == flags
    assert random.getstate() == rng[0]
    assert np.array_equal(np.random.get_state()[1], rng[1][1])
    assert torch.equal(torch.get_rng_state(), rng[2])


def test_recovery_cli_and_resolved_runner_parameters(tmp_path):
    """Recovery rejects expanded runs and connects the chosen scheduler and static curriculum."""
    from types import SimpleNamespace
    from quadcopter_waypoint.landing_v2.learning_guard import validate_recovery_args, resolved_params

    protocol = recovery_protocol(tmp_path)
    args = SimpleNamespace(arm="fixed", variant="bc_init", training_seeds=[42], updates=20,
                           resume=None, restore_only=False, num_envs=16, sim_device="cpu",
                           learner_device="cpu", device="cpu", profile="approach_static",
                           state_source="sensor_emulated", output_dir=__import__("pathlib").Path(protocol["output_root"]) / "fixed",
                           bc_init=None, seed=42, video=False)
    validate_recovery_args(args, protocol, "ppo")
    params = resolved_params(protocol, "fixed", args.output_dir)
    cfg = params["params"]["config"]
    assert cfg["lr_schedule"] is None
    assert (cfg["max_epochs"], cfg["mini_epochs"], cfg["horizon_length"], cfg["minibatch_size"]) == (20, 5, 24, 384)
    assert profile_at_update(20, protocol) == "approach_static"
    for key, value in (("variant", "all"), ("updates", 500), ("training_seeds", [43]),
                       ("resume", "old.pth"), ("output_dir", tmp_path / "elsewhere")):
        bad = deepcopy(args)
        setattr(bad, key, value)
        with pytest.raises(ValueError):
            validate_recovery_args(bad, protocol, "ppo")


def test_training_reservations_survive_failure_reload_and_output_change(tmp_path):
    """The final admitted rollout consumes its whole reservation even when it fails halfway."""
    from quadcopter_waypoint.landing_v2.learning_guard import BudgetLedger

    protocol = recovery_protocol(tmp_path)
    ledger = BudgetLedger(protocol)
    ledger.begin_panel("bc", "source")
    complete_test_baseline(ledger)
    ledger.start_training("adaptive", "source")
    for _ in range(20):
        ledger.reserve_update("adaptive")
    ledger.training_step("adaptive", returned=False)
    ledger.training_step("adaptive", returned=True)
    ledger = BudgetLedger(protocol)
    with pytest.raises(ValueError):
        ledger.reserve_update("adaptive")
    with pytest.raises(ValueError):
        ledger.start_training("adaptive", "source")
    with pytest.raises(ValueError):
        BudgetLedger(protocol, output=tmp_path / "new_budget")
    state = ledger.read()["arms"]["adaptive"]
    assert (state["reserved_transitions"], state["actual_transitions"], state["update_attempts"]) == (7680, 16, 20)


def test_evaluation_admission_enforces_done_autoreset_and_interruption(tmp_path):
    """Auto-reset cannot grant a free episode, and an interrupted attempt is never retried."""
    from quadcopter_waypoint.landing_v2.learning_guard import BudgetLedger

    protocol = recovery_protocol(tmp_path)
    ledger = BudgetLedger(protocol)
    ledger.begin_panel("bc", "source")
    for profile in protocol["profiles"]:
        for seed in range(2000, 2008):
            ledger.admit_episode("bc", profile, seed)
            ledger.evaluation_step("bc", profile, seed, returned=False)
            ledger.evaluation_step("bc", profile, seed, returned=True)
            if seed != 2007:
                ledger.finish_episode("bc", profile, seed)
    with pytest.raises(ValueError):
        ledger.admit_episode("bc", protocol["profiles"][-1], 2007)
    with pytest.raises(ValueError):
        ledger.evaluation_step("bc", protocol["profiles"][0], 2000, returned=False)
    assert ledger.read()["evaluation"]["episode_attempts"] == 32


def test_deterministic_action_preserves_mixed_rms_modes():
    """Checkpoint probes must not silently unfreeze an eval-only input RMS child."""
    from quadcopter_waypoint.landing_v2.checkpoint import deterministic_action

    model = build_model()
    model.train()
    model.running_mean_std.eval()
    flags = [m.training for m in model.modules()]
    deterministic_action(model, torch.zeros(2, 39))
    assert [m.training for m in model.modules()] == flags


def test_real_evaluator_never_steps_unadmitted_autoreset_episode(tmp_path):
    """A two-attempt ledger must stop a three-episode runner before its third env.step."""
    from types import SimpleNamespace
    from quadcopter_waypoint.landing_v2.learning_guard import BudgetLedger
    from quadcopter_waypoint.landing_v2.runner import evaluate

    class AutoResetEnv:
        """Minimal public evaluation environment whose every step completes and auto-resets."""

        def __init__(self):
            """Create one environment with an observable real step counter."""
            self.unwrapped = self
            self.num_envs = 1
            self.cfg = SimpleNamespace(log_mode="eval")
            self.steps = 0

        def set_profile(self, profile, seeds):
            """Record scenario order exactly as the public evaluator requests it."""
            self.seeds = seeds

        def reset(self, seed):
            """Initialize observations without performing or charging an environment step."""
            return {"policy": torch.zeros(1, 39)}, {}

        def step(self, action):
            """Return done and terminal evidence, then implicitly initialize the next scenario."""
            scenario = self.seeds[self.steps]
            self.steps += 1
            return ({"policy": torch.zeros(1, 39)}, torch.zeros(1), torch.tensor([True]),
                    torch.tensor([False]), {"episodes": [{"env_id": 0, "scenario_seed": scenario, "success": False}], "physics": {}})

    protocol = recovery_protocol(tmp_path)
    protocol["budget"]["evaluation_episodes"] = 2
    ledger = BudgetLedger(protocol)
    ledger.begin_panel("bc", "source")
    env = AutoResetEnv()
    with pytest.raises(ValueError, match="admission"):
        evaluate(env, "approach_static", "wait", 3, 2000, tmp_path / "panel", ledger=ledger, panel="bc")
    assert env.steps == 2
    assert ledger.read()["evaluation"]["actual_transitions"] == 2


def test_real_stock_runner_fixed_steps_and_raw_rollout_reference(tmp_path):
    """Exercise installed stock PPO on synthetic observations, without Isaac or physical interaction."""
    from pathlib import Path
    from quadcopter_waypoint.landing_v2.learning_guard import BCProbe, BudgetLedger, offline_agent
    from quadcopter_waypoint.landing_v2.checkpoint import digest
    from quadcopter_waypoint.landing_v2.contracts import OBS_SCHEMA

    protocol = recovery_protocol(tmp_path)
    if not Path(protocol["bc_checkpoint"]).is_file():
        pytest.skip("Original exploratory BC asset unavailable; never synthesize a replacement")
    torch.set_num_threads(1)
    probe = BCProbe(protocol)
    agent, context = offline_agent(protocol, "fixed", tmp_path / "agent", probe)
    assert context["initialization"]["model_exact"]
    assert context["initialization"]["raw_mu_max_error"] <= 1e-6
    ledger = BudgetLedger(protocol)
    ledger.begin_panel("bc", context["launch_source"])
    complete_test_baseline(ledger)
    with ledger.transaction() as state:
        state["arms"]["adaptive"]["status"] = "COMPLETE"
    ledger.start_training("fixed", context["launch_source"])
    agent.ledger = ledger
    agent.init_tensors()
    agent.epoch_num = 1
    # Use artificial PPO inputs: the original validation observations are diagnostic-only.
    obs = torch.zeros(16, OBS_SCHEMA.dim)
    obs[:, OBS_SCHEMA.slices["supervisor"].start] = 1

    class SyntheticVecEnv:
        """Supply repeated raw observations solely to exercise stock train_epoch boundaries."""

        def set_train_info(self, frame, agent):
            """Accept the stock vector-environment progress notification without side effects."""

        def get_env_state(self):
            """Return no resumable simulator state, matching the official Isaac vector wrapper."""
            return None

        def reset(self):
            """Return raw public input without simulator state or physics steps."""
            return obs.clone()

        def step(self, actions):
            """Return finite synthetic rewards and no terminations for a complete 24-step batch."""
            return obs.clone(), torch.zeros(16), torch.zeros(16, dtype=torch.bool), {}

    agent.vec_env = SyntheticVecEnv()
    agent.is_tensor_obses = True
    agent.obs = {"obs": obs.clone()}
    agent.current_profile = "approach_static"
    agent.last_mean_rewards = -100500
    agent.train_epoch()
    import json
    row = json.loads((context["output"] / "updates.jsonl").read_text())
    assert row["lr"]["steps"] == [[.0001]] * 5
    assert (row["budget"]["actual_transitions"], row["budget"]["optimizer_steps"]) == (384, 5)
    rollout = torch.load(context["output"] / "rollout_u001.pth", weights_only=False)
    assert "advantages" in rollout["missing_rollout_fields"]
    assert "advantages" in rollout["stock_prepared_dataset"]
    assert digest(rollout["stock_rollout"]["mus"]) == digest(agent.rollout_reference.mu)
    checkpoint = torch.load(context["output"] / "u001.pth", weights_only=False)
    assert (checkpoint["epoch"], checkpoint["frame"]) == (1, 384)
    agent.writer.close()


def test_incomplete_ledger_cannot_claim_a_complete_baseline(tmp_path):
    """A summary alone cannot grant training when no episode attempts exist in the ledger."""
    from quadcopter_waypoint.landing_v2.learning_guard import BudgetLedger

    ledger = BudgetLedger(recovery_protocol(tmp_path))
    ledger.begin_panel("bc", "source")
    with pytest.raises(ValueError):
        ledger.finish_panel("bc", completed=32, successes=1)


def test_constructing_bc_diagnostic_preserves_rng(tmp_path):
    """Caching the BC reference model must not consume the training initialization stream."""
    from pathlib import Path
    from quadcopter_waypoint.landing_v2.learning_guard import BCProbe

    protocol = recovery_protocol(tmp_path)
    if not Path(protocol["bc_checkpoint"]).is_file():
        pytest.skip("Original exploratory BC asset unavailable")
    before = torch.get_rng_state().clone()
    BCProbe(protocol)
    assert torch.equal(torch.get_rng_state(), before)


def test_technical_stop_marks_interrupted_evaluation_incomplete_without_refund(tmp_path):
    """A crashed admitted episode must be visibly incomplete and keep its full reservation."""
    from quadcopter_waypoint.landing_v2.learning_guard import BudgetLedger

    ledger = BudgetLedger(recovery_protocol(tmp_path))
    ledger.begin_panel("bc", "source")
    ledger.admit_episode("bc", "approach_static", 2000)
    ledger.evaluation_step("bc", "approach_static", 2000, returned=False)
    ledger.technical_stop("env.step failed")
    state = ledger.read()
    panel = state["evaluation"]["panels"]["bc"]
    assert panel["status"] == "INCOMPLETE"
    assert panel["episodes"]["approach_static:2000"]["status"] == "INCOMPLETE"
    assert state["status"] == "TECHNICAL_STOP"
    assert (state["evaluation"]["episode_attempts"], state["evaluation"]["reserved_transitions"],
            state["evaluation"]["step_calls"], state["evaluation"]["actual_transitions"]) == (1, 250, 1, 0)
    with pytest.raises(ValueError):
        BudgetLedger(ledger.protocol).admit_episode("bc", "approach_static", 2001)
