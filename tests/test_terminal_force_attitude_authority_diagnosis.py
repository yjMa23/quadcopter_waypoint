import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "scripts/rl_games/diagnose_terminal_attitude_authority.py"
CONTRACT = ROOT / "docs/terminal_force_attitude_authority_diagnosis.md"
TASK_ID = "Isaac-Quadcopter-ShipLanding-Px4ContinuousStage-Direct-v0"


def _source(path: Path) -> str:
    assert path.exists()
    return path.read_text()


def test_contract_freezes_diagnosis_only_scope_and_outcome_taxonomy():
    source = _source(CONTRACT)
    for required in (
        "S7 = FAIL",
        "S8 = BLOCKED",
        "S7 retry allowed = NO",
        "production_full_blend",
        "velocity_attitude_only",
        "contact_triggered_alignment_oracle",
        "DIAGNOSTIC ORACLE ONLY",
        "T1",
        "T2",
        "T3",
        "T4",
        "force_direction_conflict_angle",
        "force_vector_mismatch_norm",
        "horizontal_force_mismatch_norm",
        "vertical_force_mismatch_abs",
    ):
        assert required in source


def test_runner_uses_frozen_4d_task_without_training_checkpoint_retry_or_s8():
    source = _source(RUNNER)
    assert f'TASK_ID = "{TASK_ID}"' in source
    assert "SEED = 145" in source
    assert "torch.zeros(task.num_envs, 4" in source
    assert "task._pre_physics_step(action)" in source
    for forbidden in (
        "Runner(",
        "train.py",
        "--checkpoint",
        "load_checkpoint",
        "agent.restore",
        "s7_retry",
        "S7 retry",
        "S8",
        "task._landing_stage =",
        "task._landing_stage.copy_",
        "task._landing_stage.zero_",
    ):
        assert forbidden not in source


def test_runner_contains_exact_three_counterfactual_cases_and_oracle_label():
    source = _source(RUNNER)
    for required in (
        '"production_full_blend"',
        '"velocity_attitude_only"',
        '"contact_triggered_alignment_oracle"',
        'DIAGNOSTIC_ORACLE_LABEL = "DIAGNOSTIC ORACLE ONLY"',
        "production_reference = task._attitude_reference_wxyz.clone()",
        "velocity_reference = task._velocity_attitude_reference_wxyz.clone()",
    ):
        assert required in source


def test_runner_only_substitutes_attitude_reference_for_counterfactuals():
    source = _source(RUNNER)
    assert "task._attitude_reference_wxyz.copy_(controller_reference)" in source
    for forbidden in (
        "VectorizedPx4LikeController(",
        "Px4ReferenceAdapter(",
        "deck_contact_point_velocity(",
        "map_stage_conditioned_relative_velocity(",
        "limit_stage_conditioned_reference_slew(",
        "terminal_alignment_weight(",
        "thrust_b =",
        "moment_b =",
    ):
        assert forbidden not in source


def test_runner_records_required_force_attitude_tracking_and_contact_metrics():
    source = _source(RUNNER)
    required = (
        "raw_stage",
        "filtered_stage",
        "terminal_alpha",
        "q_velocity",
        "q_production_blend",
        "q_controller_ref",
        "deck_attitude",
        "b3_velocity",
        "b3_controller_ref",
        "deck_normal",
        "velocity_deck_conflict_angle_rad",
        "velocity_controller_ref_conflict_angle_rad",
        "controller_ref_deck_angle_rad",
        "attitude_reference_rate_radps",
        "f_vel",
        "f_vel_norm",
        "f_ref",
        "force_direction_conflict_angle_rad",
        "force_vector_mismatch_norm",
        "horizontal_force_mismatch_norm",
        "vertical_force_mismatch_abs",
        "velocity_reference",
        "current_velocity",
        "velocity_tracking_error_mps",
        "horizontal_error_m",
        "surface_clearance_m",
        "normal_relative_speed_mps",
        "tangential_relative_speed_mps",
        "relative_angular_speed_radps",
        "body_deck_angle_rad",
        "contact_impulse_ns",
        "settled_landing",
        "hard_contact",
        "deck_miss",
        "ground_crash",
        "workspace_crash",
        "timeout",
        "acceleration_saturated",
        "tilt_saturated",
        "thrust_saturated",
        "body_rate_saturated",
        "moment_saturated",
        "nan_or_inf",
    )
    for name in required:
        assert name in source


def test_runner_keeps_frozen_parameters_read_only():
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
