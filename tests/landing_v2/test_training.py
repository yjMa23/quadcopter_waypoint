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


@pytest.fixture
def legacy_control_contract(monkeypatch):
    """Use the archived contract for stock-only synthetic tests that never instantiate control."""
    from quadcopter_waypoint.landing_v2 import checkpoint

    original = checkpoint.metadata

    def historical_metadata(*args, **kwargs):
        """Preserve every strict semantic check while declaring this synthetic legacy fixture."""
        meta = original(*args, **kwargs)
        meta.update(control_version="route-a-velocity-acceleration-yaw-v2",
                    control_hash="1764976bfba4f1e84b01c7541e3382f1f07f9190ce609252f8dcb713ff83719f")
        return meta

    monkeypatch.setattr(checkpoint, "metadata", historical_metadata)


def test_real_stock_runner_fixed_steps_and_raw_rollout_reference(tmp_path, legacy_control_contract):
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


def test_constructing_bc_diagnostic_preserves_rng(tmp_path, legacy_control_contract):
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


def target_protocol(tmp_path, monkeypatch):
    """Bind the real target protocol to an isolated canonical root for nonphysical tests."""
    import yaml
    from quadcopter_waypoint.landing_v2 import learning_guard as guard

    protocol = yaml.safe_load((guard.CONFIG_ROOT / "experiment_target_progress_v1.yaml").read_text())
    protocol["output_root"] = str(tmp_path / "target")
    canonical = tmp_path / "target.yaml"
    canonical.write_text(yaml.safe_dump(protocol))
    monkeypatch.setattr(guard, "TARGET_CONFIG", canonical, raising=False)
    return protocol


def start_target_test_ledger(protocol):
    """Admit one synthetic baseline contract and consume the sole target training start."""
    from quadcopter_waypoint.landing_v2.learning_guard import BudgetLedger

    ledger = BudgetLedger(protocol)
    with ledger.transaction() as state:
        state["baseline"] = {"status": "PASS", "success_keys": []}
    ledger.start_training("fixed", "source")
    return ledger


def test_target_cli_routes_canonical_protocol_and_rejects_expansion(tmp_path, monkeypatch):
    """Catch target runs silently using the pilot route or accepting conflicting overrides."""
    from pathlib import Path
    from types import SimpleNamespace
    from quadcopter_waypoint.landing_v2.learning_guard import load_protocol, validate_recovery_args, resolved_params

    protocol = target_protocol(tmp_path, monkeypatch)
    path = tmp_path / "target.yaml"
    assert load_protocol(path)["protocol_id"] == "landing-v2-target-progress-20261111-01"
    args = SimpleNamespace(arm="fixed", variant="bc_init", training_seeds=[42], updates=100,
                           resume=None, restore_only=False, num_envs=16, sim_device="cpu",
                           learner_device="cpu", device="cpu", profile="combined_warm",
                           state_source="sensor_emulated", output_dir=Path(protocol["output_root"]) / "fixed",
                           bc_init=None, seed=42, video=False)
    validate_recovery_args(args, protocol, "ppo")
    cfg = resolved_params(protocol, "fixed", args.output_dir)["params"]["config"]
    assert (cfg["max_epochs"], cfg["lr_schedule"], cfg["normalize_input"]) == (100, None, True)
    assert profile_at_update(1, protocol) == profile_at_update(100, protocol) == "combined_warm"
    for key, value in (("arm", "adaptive"), ("variant", "all"), ("updates", 20),
                       ("training_seeds", [43]), ("seed", 43), ("resume", "old.pth"),
                       ("learner_device", "cuda:0"), ("sim_device", "cuda:0"),
                       ("profile", "approach_static"), ("output_dir", tmp_path / "alternate")):
        bad = deepcopy(args)
        setattr(bad, key, value)
        with pytest.raises(ValueError):
            validate_recovery_args(bad, protocol, "ppo")
    import yaml
    protocol["protocol_id"] = "unknown"
    path.write_text(yaml.safe_dump(protocol))
    with pytest.raises(ValueError):
        load_protocol(path)


def test_target_first_forward_checks_actual_detached_outputs_without_side_effects():
    """Catch normalization drift before backward without consuming RNG or touching gradients."""
    from quadcopter_waypoint.landing_v2.learning_guard import first_minibatch_evidence
    from quadcopter_waypoint.landing_v2.checkpoint import digest

    model = build_model()
    model.train()
    model.running_mean_std.eval()
    obs = torch.zeros(6, 39)
    actions = torch.ones(6, 4) * .1
    output = model(dict(obs=obs, prev_actions=actions, is_train=True))
    batch = dict(mu=output["mus"].detach().clone(), sigma=output["sigmas"].detach().clone(),
                 old_logp_actions=output["prev_neglogp"].detach().clone())
    state = digest(model.state_dict())
    flags = [m.training for m in model.modules()]
    rng = torch.get_rng_state().clone()
    evidence = first_minibatch_evidence(batch, output)
    assert evidence["ratio_max_deviation"] <= 1e-5
    assert digest(model.state_dict()) == state
    assert [m.training for m in model.modules()] == flags
    assert torch.equal(torch.get_rng_state(), rng)
    assert all(p.grad is None for p in model.parameters())
    for field in ("mus", "sigmas", "prev_neglogp"):
        bad = dict(output)
        bad[field] = output[field] + .001
        with pytest.raises(ValueError, match="minibatch"):
            first_minibatch_evidence(batch, bad)


def test_target_stock_forward_freezes_only_input_rms_and_checks_each_update(tmp_path, monkeypatch, legacy_control_contract):
    """Catch stock set_train unfreezing inputs, or collateral freezing of value RMS and sigma."""
    import json
    from quadcopter_waypoint.landing_v2.learning_guard import BCProbe, offline_agent
    from quadcopter_waypoint.landing_v2.checkpoint import digest
    from quadcopter_waypoint.landing_v2.contracts import OBS_SCHEMA

    protocol = target_protocol(tmp_path, monkeypatch)
    torch.set_num_threads(1)
    agent, context = offline_agent(protocol, "fixed", tmp_path / "agent", BCProbe(protocol))
    agent.ledger = start_target_test_ledger(protocol)
    agent.init_tensors()
    obs = torch.zeros(16, 39)
    obs[:, OBS_SCHEMA.slices["supervisor"].start] = 1

    class SyntheticVecEnv:
        """Exercise real stock PPO with artificial inputs and no physics."""
        steps = 0
        def set_train_info(self, frame, agent):
            """Accept stock progress notification without side effects."""
        def get_env_state(self):
            """Expose no resumable physical state."""
            return None
        def reset(self):
            """Return synthetic raw observations without an environment step."""
            return obs.clone()
        def step(self, actions):
            """Return artificial transitions; teacher probes never enter this loss."""
            self.steps += 1
            terminal = 25 <= self.steps <= 28
            rows = [dict(env_id=i, scenario_seed=1000 + i, success=False, reason="deadline",
                         terminated=True, truncated=False, first_contact_seen=False)
                    for i in range(16)] if terminal else []
            return obs.clone(), torch.ones(16) * .1, torch.full((16,), terminal), {"episodes": rows}

    agent.vec_env = SyntheticVecEnv()
    agent.is_tensor_obses = True
    agent.obs = {"obs": obs.clone()}
    agent.current_profile = "combined_warm"
    agent.last_mean_rewards = -100500
    initial = deepcopy(agent.model.state_dict())
    fingerprint = digest(agent.model.running_mean_std.state_dict())
    for update in (1, 2):
        agent.epoch_num = update
        agent.set_eval()
        agent.set_train()
        assert agent.model.training and agent.model.a2c_network.training
        assert not agent.model.running_mean_std.training
        agent.train_epoch()
        assert digest(agent.model.running_mean_std.state_dict()) == fingerprint
    records = [json.loads(x) for x in (context["output"] / "updates.jsonl").read_text().splitlines()]
    assert all(r["first_minibatch"]["ratio_max_deviation"] <= 1e-5 for r in records)
    assert all(r["lr"]["steps"] == [[.0001]] * 5 for r in records)
    assert agent.max_epochs == 2
    assert records[-1]["budget"]["status"] == "NO_PROGRESS"
    assert records[-1]["budget"]["last_guard_passed_update"] == 2
    assert (context["output"] / "u002.pth").is_file()
    assert agent.value_mean_std.count > initial["value_mean_std.count"]
    assert agent.optimizer.state_dict()["state"]
    assert agent.model.a2c_network.sigma.requires_grad
    assert not torch.equal(agent.model.a2c_network.sigma, initial["a2c_network.sigma"])
    assert (context["initialization"]["model_exact"], context["initialization"]["optimizer_empty"]) == (True, True)
    before = digest(agent.model.running_mean_std.state_dict())
    agent.probe.measure(agent.model)
    agent.save(str(context["output"] / "probe_checkpoint"))
    assert digest(agent.model.running_mean_std.state_dict()) == before
    agent.model.running_mean_std.count.add_(1)
    with pytest.raises(ValueError, match="RMS"):
        agent.save(str(context["output"] / "invalid"))
    agent.writer.close()


def test_target_episode_evidence_sorts_deduplicates_and_excludes_external_cuts():
    """Catch reset-state reconstruction, duplicate terminals, or cuts entering the 64-episode window."""
    from quadcopter_waypoint.landing_v2.learning_guard import EpisodeProgress

    progress = EpisodeProgress(16)
    row = dict(env_id=1, scenario_seed=1001, success=False, reason="deadline",
               first_contact_seen=False, terminated=True, truncated=False, return_=1.,
               authority_transferred_fraction=0., support_s=0., unload_s=0., retention_s=0.,
               error_m=[0., 0., 1.], velocity_mps=[0., 0., 0.], angle_rad=0.,
               stage_variation=.1)
    other = dict(row, env_id=0, reason="external_cut", terminated=False, truncated=True)
    result = progress.consume([row, other], 1, "combined_warm", 1)
    assert [r["env_id"] for r in result] == [0, 1]
    row["error_m"][2] = 99
    assert result[1]["error_m"][2] == 1
    assert progress.snapshot()["natural_completed"] == 1
    assert progress.consume([row, other], 1, "combined_warm", 1) == []
    for step in range(2, 64):
        progress.consume([dict(row, error_m=[0., 0., 1.])], 2, "combined_warm", step)
    assert not progress.no_progress()
    progress.consume([row], 2, "combined_warm", 64)
    assert progress.no_progress()
    progress.consume([dict(row, first_contact_seen=True)], 3, "combined_warm", 65)
    assert not progress.no_progress()
    assert len({r["episode_id"] for r in result}) == 2
    assert len(progress.snapshot()["unfinished"]) == 16


def test_target_ledger_persists_single_start_and_all_reservation_limits(tmp_path, monkeypatch):
    """Catch restart, alternate-root, optimizer, or rollout budget replenishment after reload."""
    from quadcopter_waypoint.landing_v2.learning_guard import BudgetLedger

    protocol = target_protocol(tmp_path, monkeypatch)
    ledger = start_target_test_ledger(protocol)
    for _ in range(100):
        ledger.reserve_update("fixed")
    for _ in range(500):
        ledger.admit_optimizer_step("fixed")
        ledger.optimizer_step("fixed")
    ledger.training_step("fixed", returned=False)
    ledger = BudgetLedger(protocol)
    with pytest.raises(ValueError):
        ledger.start_training("fixed", "source")
    with pytest.raises(ValueError):
        ledger.reserve_update("fixed")
    with pytest.raises(ValueError):
        ledger.admit_optimizer_step("fixed")
    with pytest.raises(ValueError):
        BudgetLedger(protocol, output=tmp_path / "different")
    changed = deepcopy(protocol)
    changed["output_root"] = str(tmp_path / "different")
    with pytest.raises(ValueError):
        BudgetLedger(changed)
    row = ledger.read()["arms"]["fixed"]
    assert (row["update_attempts"], row["reserved_transitions"], row["optimizer_steps"]) == (100, 38400, 500)
    assert (row["step_calls"], row["actual_transitions"]) == (1, 0)
    ledger.technical_stop("crash")
    with pytest.raises(ValueError):
        BudgetLedger(protocol).begin_panel("main_u001", "source")


def test_target_candidates_gates_ranking_unique_extension_and_evaluation_budget(tmp_path, monkeypatch):
    """Catch invented/repeated candidates, result-based selection changes, and extra extension panels."""
    import json
    from pathlib import Path
    from quadcopter_waypoint.landing_v2.learning_guard import (
        freeze_evaluation_plan, select_candidate, panel_result, BudgetLedger, file_hash,
    )

    protocol = target_protocol(tmp_path, monkeypatch)
    ledger = start_target_test_ledger(protocol)
    root = Path(protocol["output_root"])
    (root / "fixed").mkdir()
    indices = []
    for update in (1, 20, 30):
        path = root / "fixed" / f"u{update:03d}.pth"
        path.write_bytes(b"synthetic checkpoint")
        indices.append(dict(update=update, checkpoint=path.name, technical_pass=True, kl_pass=True,
                            sha256=file_hash(path)))
    (root / "fixed" / "checkpoints.jsonl").write_text("\n".join(json.dumps(x) for x in indices))
    with ledger.transaction() as state:
        state["arms"]["fixed"].update(status="NO_PROGRESS", completed_updates=30, last_guard_passed_update=30)
        state["baseline"]["success_keys"] = [[p, s] for p, s in (
            ("approach_static", 2000), ("moving_warm", 2000), ("moving_warm", 2001),
            ("rotating_warm", 2000), ("rotating_warm", 2001), ("combined_warm", 2000))]
    plan = freeze_evaluation_plan(protocol)
    assert [c["update"] for c in plan["candidates"]] == [1, 20, 30]
    assert freeze_evaluation_plan(protocol) == plan
    successes = {(p, s) for p in protocol["profiles"] for s in range(2000, 2004)}
    rows = [dict(profile=p, scenario_seed=s, success=(p, s) in successes, reason="success" if (p, s) in successes else "deadline")
            for p in protocol["profiles"] for s in range(2000, 2008)]
    result = panel_result(rows, protocol, plan["bc_success_keys"])
    assert result["qualified"] and result["retained"] == 6
    assert select_candidate([dict(result, update=20), dict(result, update=1)])["update"] == 1
    bad = deepcopy(rows)
    bad[0]["reason"] = "fatal"
    assert not panel_result(bad, protocol, plan["bc_success_keys"])["qualified"]
    # Complete both registered main panels, then the sole selected extension; reserve all 128 attempts.
    for panel in ("main_u001", "main_u020", "main_u030"):
        ledger.begin_panel(panel, "source")
        for row in rows:
            ledger.admit_episode(panel, row["profile"], row["scenario_seed"])
            ledger.evaluation_step(panel, row["profile"], row["scenario_seed"], returned=False)
            ledger.evaluation_step(panel, row["profile"], row["scenario_seed"], returned=True)
            ledger.finish_episode(panel, row["profile"], row["scenario_seed"], row["success"])
        ledger.finish_panel(panel, 32, 16, result=result)
    selection = ledger.select_extension()
    assert selection["update"] == 1
    with pytest.raises(ValueError):
        ledger.begin_panel("extended_u020", "source")
    ledger.begin_panel("extended_u001", "source")
    for p in protocol["profiles"]:
        for s in range(2008, 2016):
            ledger.admit_episode("extended_u001", p, s)
            ledger.evaluation_step("extended_u001", p, s, returned=False)
            ledger.evaluation_step("extended_u001", p, s, returned=True)
            ledger.finish_episode("extended_u001", p, s, False)
    with pytest.raises(ValueError):
        ledger.admit_episode("extended_u001", "approach_static", 2015)
    assert ledger.read()["evaluation"]["reserved_transitions"] == 32000
    assert ledger.read()["evaluation"]["episode_attempts"] == 128
    with pytest.raises(ValueError):
        ledger.begin_panel("main_u002", "source")


def test_target_candidate_dedup_and_missing_u20_never_get_replacements(tmp_path, monkeypatch):
    """Catch duplicate last/u1 candidates and arbitrary substitutions for a missing u20."""
    import json
    from pathlib import Path
    from quadcopter_waypoint.landing_v2.learning_guard import freeze_evaluation_plan, file_hash

    protocol = target_protocol(tmp_path, monkeypatch)
    ledger = start_target_test_ledger(protocol)
    directory = Path(protocol["output_root"]) / "fixed"
    directory.mkdir()
    path = directory / "u001.pth"
    path.write_bytes(b"synthetic")
    (directory / "checkpoints.jsonl").write_text(json.dumps(dict(
        update=1, checkpoint=path.name, technical_pass=True, kl_pass=True, sha256=file_hash(path))))
    with ledger.transaction() as state:
        state["arms"]["fixed"].update(status="NO_PROGRESS", completed_updates=1, last_guard_passed_update=1)
    assert [r["update"] for r in freeze_evaluation_plan(protocol)["candidates"]] == [1]


def test_evaluation_audit_failure_cannot_report_completed(tmp_path, monkeypatch):
    """Catch a post-evaluation audit exception retaining a successful worker completion flag."""
    import json
    import runpy
    import sys
    from types import ModuleType, SimpleNamespace
    from quadcopter_waypoint.landing_v2 import runner
    from quadcopter_waypoint.landing_v2.learning_guard import ROOT

    protocol = target_protocol(tmp_path, monkeypatch)
    ledger = start_target_test_ledger(protocol)
    with ledger.transaction() as state:
        state["arms"]["fixed"]["status"] = "BUDGET_COMPLETE"
        state["evaluation"]["panels"]["main_u001"] = dict(status="RUNNING", episodes={})
    output = tmp_path / "evaluation"
    output.mkdir()
    args = SimpleNamespace(panel="main_u001", experiment=tmp_path / "target.yaml",
                           policy="wait", stage_mode="learned", profiles=protocol["profiles"],
                           matrix=False, profile="combined_warm", compare_checkpoints=None,
                           episodes=8, seed=2000, output_dir=output, video=False,
                           log_mode="eval", dev_easy=False, reward_check=False)
    runtime = ModuleType("_runtime")
    runtime.launch_worker = lambda *unused: False
    runtime.bootstrap = lambda *unused: (args, SimpleNamespace(close=lambda: None),
                                        SimpleNamespace(close=lambda: None))
    monkeypatch.setitem(sys.modules, "_runtime", runtime)
    # Replace only physical collection; real CLI finalization reads absent evidence and must fail.
    monkeypatch.setattr(runner, "evaluate", lambda *unused, **kwargs: dict(episodes=8, agent_success=0))
    runpy.run_path(str(ROOT / "scripts/landing/run.py"))
    saved = json.loads((output / "summary.json").read_text())
    assert saved["run_completed"] is False
    assert "episodes.json" in saved["runtime_error"]
    state = ledger.read()
    assert state["status"] == "TECHNICAL_STOP"
    assert state["evaluation"]["panels"]["main_u001"]["status"] == "INCOMPLETE"
