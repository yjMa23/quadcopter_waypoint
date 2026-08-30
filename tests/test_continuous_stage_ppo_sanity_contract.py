from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
TASK_ID = "Isaac-Quadcopter-ShipLanding-Px4ContinuousStage-Direct-v0"
TASK_ROOT = ROOT / (
    "source/quadcopter_waypoint/quadcopter_waypoint/tasks/direct/"
    "quadrotor_ship_landing_px4_continuous_stage"
)
PPO = TASK_ROOT / "agents/rl_games_ppo_cfg.yaml"
TRAIN = ROOT / "scripts/rl_games/train.py"
EVAL = ROOT / "scripts/rl_games/eval_metrics.py"
EVAL_UTILS = ROOT / "scripts/rl_games/eval_metrics_utils.py"
CONTRACT = ROOT / "docs/continuous_stage_ppo_sanity_contract.md"


def test_s7_training_contract_is_frozen_before_runtime():
    text = CONTRACT.read_text()
    for required in (
        TASK_ID,
        "seed: `42`",
        "device: `cuda:0`",
        "num_envs: `64`",
        "max_epochs: `30`",
        "training: `scratch PPO`",
        "evaluation seed: `145`",
        "evaluation episodes: `256`",
        "epoch `0`",
        "epoch `10`",
        "epoch `20`",
        "epoch `30`",
        "S8",
        "STOP AT S7",
    ):
        assert required in text


def test_s7_does_not_mutate_candidate_training_defaults_or_enable_resume():
    config = yaml.safe_load(PPO.read_text())["params"]
    assert config["load_checkpoint"] is False
    assert config["load_path"] == ""
    assert config["config"]["max_epochs"] == 200
    assert config["config"]["save_frequency"] == 10
    assert config["seed"] == 42


def test_training_wrapper_can_capture_exact_pre_update_epoch0_checkpoint():
    source = TRAIN.read_text()
    assert "--save_initial_checkpoint" in source
    assert "create_with_initial_checkpoint" in source
    assert "agent.save(str(initial_path))" in source
    assert "args_cli.checkpoint is not None" in source


def test_continuous_stage_evaluator_has_explicit_4d_diagnostics_and_json_summary():
    evaluator = EVAL.read_text()
    utils = EVAL_UTILS.read_text()
    assert "CONTINUOUS_STAGE_SCALAR_LATCHES" in utils
    assert "has_continuous_stage_diagnostics" in utils
    assert "summarize_continuous_stage_sanity" in utils
    assert "continuous_stage =" in evaluator
    assert "action_stage_" in evaluator
    assert "--json" in evaluator
    assert "legacy_align_success" in evaluator
    assert '"align_success"' not in evaluator[evaluator.index("if continuous_stage:") : evaluator.index("if sea_state:")]


def test_s7_contract_forbids_candidate_or_low_level_scope_creep():
    text = CONTRACT.read_text().lower()
    for forbidden in (
        "256-env training",
        "100-200 epoch candidate training",
        "multi-seed candidate search",
        "px4 sitl",
        "ros2",
        "hil",
        "real vehicle",
        "reward coefficient tuning",
        "controller gain tuning",
        "success threshold tuning",
        "actor-preserving initialization",
    ):
        assert forbidden in text
