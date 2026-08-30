import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "scripts/analysis/analyze_continuous_stage_commitment.py"
RUNNER = ROOT / "scripts/rl_games/diagnose_continuous_stage_commitment.py"
TASK_ID = "Isaac-Quadcopter-ShipLanding-Px4ContinuousStage-Direct-v0"


def _source(path: Path) -> str:
    assert path.exists()
    return path.read_text()


def test_offline_analysis_uses_saved_s7_artifacts_only():
    source = _source(ANALYSIS)
    for required in (
        'f"epoch{epoch}_episodes.csv"',
        'f"epoch{epoch}_eval.json"',
        "EPOCHS = (0, 10, 20, 30)",
        "stage_max",
        "action_stage_mean",
        "action_stage_abs_max",
        "fraction_stage_max_ge_0p75",
        "fraction_stage_max_ge_0p90",
    ):
        assert required in source
    for forbidden in ("gym.make(", "Runner(", "train.py", "--checkpoint", "S8"):
        assert forbidden not in source


def test_diagnosis_runner_uses_production_4d_task_without_training_or_checkpoint():
    source = _source(RUNNER)
    assert f'TASK_ID = "{TASK_ID}"' in source
    assert "QuadcopterShipLandingPx4ContinuousStageEnvCfg" in source
    assert "torch.zeros(task.num_envs, 4" in source
    assert "task._pre_physics_step(action)" in source
    assert "task._apply_action()" in source
    for forbidden in (
        "Runner(",
        "PPO",
        "train.py",
        "--checkpoint",
        "load_checkpoint",
        "agent.restore",
        "Fixed-Stage",
        "S8",
        "task._landing_stage =",
        "task._landing_stage.copy_",
        "task._landing_stage.zero_",
    ):
        assert forbidden not in source


def test_diagnosis_runner_has_low_and_monotonic_stage_counterfactuals():
    source = _source(RUNNER)
    for required in (
        'case_name="low_stage_control"',
        'case_name="monotonic_stage_commitment"',
        'stage_action = -1.0',
        'stage_action = -1.0 + 2.0 * fraction',
        'stage_action = 1.0',
        '"raw_stage"',
        '"filtered_stage"',
        '"terminal_alpha"',
        '"first_contact"',
        '"settled_landing"',
        '"controller_saturation"',
        '"nan_or_inf"',
    ):
        assert required in source


def test_diagnosis_runner_keeps_frozen_parameters_read_only():
    source = _source(RUNNER)
    frozen_names = (
        "stage_filter_time_constant",
        "stage_rate_limit",
        "tangential_speed_approach",
        "tangential_speed_terminal",
        "max_descent_speed",
        "terminal_attitude_max_tilt_deg",
        "landing_success_radius",
        "safe_contact_normal_speed",
        "safe_contact_tangential_speed",
        "safe_contact_ang_vel",
        "settle_hold_steps",
    )
    for name in frozen_names:
        assert re.search(rf"(?:task\.)?cfg\.{name}\s*=", source) is None


def test_diagnosis_runner_does_not_reimplement_production_adapter_or_controller():
    source = _source(RUNNER)
    for forbidden in (
        "deck_contact_point_velocity(",
        "map_stage_conditioned_relative_velocity(",
        "limit_stage_conditioned_reference_slew(",
        "terminal_alignment_weight(",
        "VectorizedPx4LikeController(",
        "Px4ReferenceAdapter(",
    ):
        assert forbidden not in source
