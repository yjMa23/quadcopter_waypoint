import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "scripts/rl_games/diagnose_contact_retention_settle_semantics.py"
CONTRACT = ROOT / "docs/contact_retention_settle_semantics_diagnosis.md"
TASK_ID = "Isaac-Quadcopter-ShipLanding-Px4ContinuousStage-Direct-v0"


def _source(path: Path) -> str:
    assert path.exists()
    return path.read_text()


def test_contract_freezes_scope_history_and_v_taxonomy():
    source = _source(CONTRACT)
    for required in (
        "Starting commit: `763fdb0`",
        "S7 = FAIL",
        "S8 = BLOCKED",
        "S7-Diagnosis   = D4",
        "S7-Diagnosis-2 = T2",
        "S7-Diagnosis-3 = U4",
        "S7 retry allowed = NO",
        "DIAGNOSTIC ORACLE ONLY",
        "NON-DEPLOYABLE",
        "DIAGNOSTIC ONLY",
        "DOES NOT CHANGE PRODUCTION SUCCESS",
        "V1",
        "V2",
        "V3",
        "V4",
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
        "retry_s7(",
        "phase7_retry(",
        "S8 retry",
        "task._landing_stage =",
        "task._landing_stage.copy_",
        "task._landing_stage.zero_",
    ):
        assert forbidden not in source


def test_runner_keeps_frozen_task_and_physics_parameters_read_only():
    source = _source(RUNNER)
    frozen_names = (
        "progress_reward_scale",
        "horizontal_error_reward_scale",
        "height_tracking_reward_scale",
        "rel_vel_reward_scale",
        "tilt_reward_scale",
        "descent_vel_reward_scale",
        "stage_filter_time_constant",
        "stage_rate_limit",
        "tangential_speed_approach",
        "tangential_speed_terminal",
        "max_descent_speed",
        "landing_success_radius",
        "safe_contact_normal_speed",
        "safe_contact_tangential_speed",
        "safe_contact_ang_vel",
        "safe_contact_body_deck_angle",
        "settle_hold_steps",
        "success_max_penetration",
        "contact_force_threshold",
        "hard_contact_force_threshold",
        "hard_contact_normal_speed",
        "friction",
        "static_friction",
        "dynamic_friction",
        "restitution",
        "mass",
        "inertia",
        "contact_offset",
        "rest_offset",
        "solver_position_iteration_count",
        "solver_velocity_iteration_count",
    )
    for name in frozen_names:
        assert re.search(rf"(?:task\.)?cfg\.{name}\s*=", source) is None


def test_runner_contains_required_contact_geometry_and_sensor_instrumentation():
    source = _source(RUNNER)
    for required in (
        "force_matrix_w",
        "force_matrix_w_history",
        "net_forces_w",
        "net_forces_w_history",
        "contact_pos_w",
        "friction_forces_w",
        "current_contact_time",
        "last_contact_time",
        "filtered_contact_force_n",
        "contact_force_threshold_n",
        "robot_bottom_point_w",
        "bottom_point_deck",
        "surface_point_w",
        "surface_clearance_m",
        "penetration_proxy_m",
        "clearance_rate_fd_mps",
        "clearance_rate_consistency_error_mps",
        "normal_relative_speed_mps",
        "proxy_contact",
        "shadow_safe_contact",
    ):
        assert required in source


def test_runner_records_policy_boundary_deck_write_chronology():
    source = _source(RUNNER)
    for required in (
        "deck_pose_before_pre_physics_step",
        "deck_velocity_before_pre_physics_step",
        "previous_deck_command_pose",
        "previous_deck_command_velocity",
        "deck_pose_after_absolute_state_write",
        "deck_velocity_after_absolute_state_write",
        "deck_position_error_before_write_m",
        "deck_orientation_error_before_write_rad",
        "deck_linear_velocity_error_before_write_mps",
        "deck_angular_velocity_error_before_write_radps",
        "deck_position_jump_m",
        "deck_orientation_jump_rad",
        "deck_linear_velocity_jump_mps",
        "deck_angular_velocity_jump_radps",
        "lost_at_first_physics_step_after_policy_boundary",
        "aligned_with_write_absolute_deck_state",
    ):
        assert required in source


def test_runner_shadow_bookkeeping_cannot_modify_production_success_state():
    source = _source(RUNNER)
    for forbidden in (
        "task._landing_success[",
        "task._landing_success.copy_",
        "task._successful_settle[",
        "task._successful_settle.copy_",
        "task._settle_hold_steps[",
        "task._settle_hold_steps.copy_",
    ):
        assert forbidden not in source
    assert "shadow_safe_contact_steps" in source
    assert "shadow_settle_equivalent_reached" in source


def test_runner_writes_required_runtime_artifacts():
    source = _source(RUNNER)
    for required in (
        "held_angular_contact_retention.json",
        "held_angular_contact_retention_timeseries.csv",
        "policy_boundary_deck_update.json",
        "contact_sensor_geometry_summary.json",
        "settle_temporal_attribution.json",
        "contact_retention_diagnosis_summary.json",
        "no_absolute_deck_rewrite_oracle.json",
        "no_absolute_deck_rewrite_timeseries.csv",
    ):
        assert required in source
