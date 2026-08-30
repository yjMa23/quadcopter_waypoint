from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs/contact_point_compensation_benchmark_contract.md"
SCRIPT = ROOT / "scripts/rl_games/benchmark_contact_point_compensation.py"


def test_s6_contract_freezes_frames_methods_oracle_and_primary_metrics():
    source = DOC.read_text()
    for token in (
        "world frame = ENU",
        "deck frame = D",
        "PX4 frame  = NED",
        "v_ff_center = v_deck_center_w",
        "deck_contact_point_velocity(...)\n",
        "torch.cross(omega_w, r_world, dim=-1)",
        "center reconstruction error",
        "proposed reconstruction error",
        "mean center error",
        "max proposed error",
        "Landing success percentage is not an S6 primary gate.",
    ):
        assert token in source


def test_s6_contract_preregisters_required_deterministic_cases_and_yaw_rate_gate():
    source = DOC.read_text()
    for case_name in (
        "C0_zero_omega_offset",
        "C1_zero_offset_omega",
        "Y0_yaw_rx_10degps",
        "Y1_yaw_rx_20degps",
        "Y2_yaw_ry_minus20degps",
        "Y3_canonical_yaw",
        "R0_roll_yz_offset",
        "P0_pitch_xz_offset",
        "M0_combined",
    ):
        assert case_name in source
    assert "attitude reference component rate <= 1.5 rad/s" in source
    assert "seed   = 42" in source
    assert "device = cuda:0" in source


def test_s6_benchmark_script_is_deterministic_non_training_and_uses_production_contact_path():
    source = SCRIPT.read_text()
    assert 'TASK_ID = "Isaac-Quadcopter-ShipLanding-Px4ContinuousStage-Direct-v0"' in source
    assert "SEED = 42" in source
    assert "deck_contact_point_velocity(" in source
    assert "torch.cross(" in source
    assert "cuda:0" in source
    assert "PPO" not in source
    assert "checkpoint" not in source.lower()
    assert "from rl_games" not in source.lower()
    assert "import rl_games" not in source.lower()


def test_s6_benchmark_script_has_frozen_matrix_paired_closed_loop_and_required_json_fields():
    source = SCRIPT.read_text()
    for case_name in (
        "C0_zero_omega_offset",
        "C1_zero_offset_omega",
        "Y0_yaw_rx_10degps",
        "Y1_yaw_rx_20degps",
        "Y2_yaw_ry_minus20degps",
        "Y3_canonical_yaw",
        "R0_roll_yz_offset",
        "P0_pitch_xz_offset",
        "M0_combined",
    ):
        assert case_name in source
    for field in (
        '"center_reconstruction_error_mps"',
        '"proposed_reconstruction_error_mps"',
        '"relative_reduction"',
        '"mean_center_error_mps"',
        '"mean_proposed_error_mps"',
        '"max_center_error_mps"',
        '"max_proposed_error_mps"',
        '"closed_loop"',
        '"gates"',
        '"status"',
    ):
        assert field in source
    assert '"center"' in source
    assert '"contact_point"' in source
    assert "ground_crash" in source
    assert "controller_saturation" in source
    assert "attitude_reference_rate" in source
