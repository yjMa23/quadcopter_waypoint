import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "scripts/rl_games/diagnose_post_contact_angular_rate_settle.py"
CONTRACT = ROOT / "docs/post_contact_angular_rate_settle_diagnosis.md"
TASK_ID = "Isaac-Quadcopter-ShipLanding-Px4ContinuousStage-Direct-v0"


def _source(path: Path) -> str:
    assert path.exists()
    return path.read_text()


def test_contract_freezes_diagnosis_only_scope_and_taxonomy():
    source = _source(CONTRACT)
    for required in (
        "S7 = FAIL",
        "S8 = BLOCKED",
        "S7 retry allowed = NO",
        "baseline_contact_triggered_alignment",
        "one_shot_angular_velocity_match_oracle",
        "held_angular_velocity_match_oracle",
        "DIAGNOSTIC ORACLE ONLY",
        "NON-DEPLOYABLE",
        "U1",
        "U2",
        "U3",
        "U4",
        "safe-contact predicate decomposition",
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
        "phase7_retry",
        "task._landing_stage =",
        "task._landing_stage.copy_",
        "task._landing_stage.zero_",
    ):
        assert forbidden not in source


def test_runner_contains_exact_three_cases_and_oracle_labels():
    source = _source(RUNNER)
    case_match = re.search(r"CASES\s*=\s*\((.*?)\)\n", source, flags=re.S)
    assert case_match is not None
    cases = re.findall(r'"([a-z0-9_]+)"', case_match.group(1))
    assert cases == [
        "baseline_contact_triggered_alignment",
        "one_shot_angular_velocity_match_oracle",
        "held_angular_velocity_match_oracle",
    ]
    assert 'DIAGNOSTIC_ORACLE_LABEL = "DIAGNOSTIC ORACLE ONLY"' in source
    assert 'NON_DEPLOYABLE_LABEL = "NON-DEPLOYABLE"' in source


def test_pre_contact_controller_reference_is_velocity_attitude_for_all_cases():
    source = _source(RUNNER)
    assert "return velocity_reference if not contact_latched else production_reference" in source
    assert "production_reference = task._attitude_reference_wxyz.clone()" in source
    assert "velocity_reference = task._velocity_attitude_reference_wxyz.clone()" in source


def test_oracles_only_match_robot_angular_velocity_to_deck_angular_velocity():
    source = _source(RUNNER)
    assert "omega_robot_w_before" in source
    assert "omega_deck_w" in source
    assert "root_velocity[:, 3:] = omega_deck_w" in source
    assert "task._robot.write_root_velocity_to_sim(root_velocity)" in source
    for forbidden in (
        "write_root_pose_to_sim(pose" + ", env_ids",
        "task._robot.data.root_pos_w.copy_",
        "task._robot.data.root_lin_vel_w.copy_",
        "task._stage_raw.copy_",
        "task._relative_velocity_ref_d.copy_",
    ):
        assert forbidden not in source


def test_runner_records_safe_contact_predicates_angular_frames_settle_and_controller_metrics():
    source = _source(RUNNER)
    required = (
        "deck_contact",
        "not_ground_contact",
        "inside_effective_deck",
        "precision_ok",
        "not_hard_contact",
        "normal_speed_ok",
        "tangential_speed_ok",
        "body_deck_angle_ok",
        "relative_angular_speed_ok",
        "upright_ok",
        "penetration_ok",
        "safe_contact",
        "robot_angular_velocity_w",
        "deck_angular_velocity_w",
        "relative_angular_velocity_w",
        "relative_angular_velocity_deck",
        "relative_angular_velocity_body",
        "relative_roll_rate_component",
        "relative_pitch_rate_component",
        "relative_yaw_rate_component",
        "first_contact_seen",
        "contact_age_steps",
        "settle_hold_steps",
        "successful_settle",
        "contact_lost",
        "contact_regained",
        "contact_force_n",
        "contact_impulse_ns",
        "penetration_m",
        "maximum_penetration_m",
        "body_rate_reference",
        "requested_moment",
        "moment_saturated",
        "nan_or_inf",
        "first_contact_failed_predicates",
        "longest_consecutive_safe_contact_steps",
        "maximum_settle_hold_steps",
    )
    for name in required:
        assert name in source


def test_runner_keeps_all_frozen_parameters_read_only():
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
        "friction",
        "restitution",
        "mass",
        "inertia",
    )
    for name in frozen_names:
        assert re.search(rf"(?:task\.)?cfg\.{name}\s*=", source) is None


def test_runner_writes_required_runtime_artifacts():
    source = _source(RUNNER)
    for required in (
        "baseline_contact_triggered_alignment.json",
        "one_shot_angular_velocity_match_oracle.json",
        "held_angular_velocity_match_oracle.json",
        "baseline_timeseries.csv",
        "one_shot_angular_velocity_match_timeseries.csv",
        "held_angular_velocity_match_timeseries.csv",
        "safe_contact_predicate_summary.json",
        "post_contact_angular_rate_settle_summary.json",
    ):
        assert required in source
