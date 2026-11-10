"""Behavioral observation and semantic checkpoint compatibility tests without Kit."""

import copy
import pytest
import torch
from quadcopter_waypoint.utils.reference_loop_contract import (
    TASK_ID,
    CONTRACT,
    check_contract,
    build_observation,
)


def test_schema_preserves_legacy_and_publishes_si_state():
    """The append-only schema exposes signed deck errors, histories and lifecycle."""
    base = torch.arange(22.0).reshape(1, 22)
    obs = build_observation(
        base,
        torch.tensor([[0.1, -0.2, 0.25]]),
        torch.tensor([[1.0, 2.0, 3.0]]),
        torch.tensor([[4.0, 5.0, 6.0]]),
        torch.tensor([[2.0, 0.0, 0.0, 0.0]]),
        torch.tensor([2]),
        torch.tensor([0.12]),
        torch.tensor([0.0]),
        torch.tensor([0.5]),
    )
    assert obs.shape == (1, 42) and torch.isfinite(obs).all()
    torch.testing.assert_close(obs[:, :22], base)
    torch.testing.assert_close(obs[:, 22:25], torch.tensor([[0.1, -0.2, 0.25]]))
    torch.testing.assert_close(obs[:, 31:35], torch.tensor([[1.0, 0.0, 0.0, 0.0]]))
    assert obs[0, 35:39].tolist() == [0, 0, 1, 0]
    assert obs[0, 39:].tolist() == pytest.approx([0.12, 0, 0.5])


@pytest.mark.parametrize(
    "field", list(["task", "observation", "action", "physics", "evaluator", "control"])
)
def test_same_dimensions_do_not_imply_semantic_compatibility(field):
    """Every version tag is mandatory, including equal-sized interface changes."""
    wrong = copy.deepcopy(CONTRACT)
    wrong[field] = "old"
    with pytest.raises(ValueError, match="incompatible"):
        check_contract(wrong)
    with pytest.raises(ValueError, match="incompatible"):
        check_contract({})
    check_contract(copy.deepcopy(CONTRACT))
    assert TASK_ID.endswith("ReferenceLoop-Direct-v1")


def test_profile_reset_accepts_full_analytic_state_tuple():
    """Run the real reset override against a four-return deck trajectory boundary."""
    import ast
    from pathlib import Path
    from types import SimpleNamespace

    source = Path(
        "source/quadcopter_waypoint/quadcopter_waypoint/tasks/direct/quadrotor_ship_landing_px4_reference_loop/quadrotor_ship_landing_px4_reference_loop_env.py"
    )
    tree = ast.parse(source.read_text())
    node = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name.endswith("Env")
    )
    reset = next(
        n
        for n in node.body
        if isinstance(n, ast.FunctionDef) and n.name == "_reset_idx"
    )
    cls = ast.ClassDef(
        name="Reset",
        bases=[ast.Name(id="Parent", ctx=ast.Load())],
        keywords=[],
        body=[reset],
        decorator_list=[],
    )

    class Parent:
        """Stub unrelated simulator resets while executing the real profile initialization."""

        def _reset_idx(self, ids):
            """Leave the synthetic solved deck unchanged."""
            pass

    from quadcopter_waypoint.utils.physical_deck_attitude_math import (
        local_to_world_position,
    )

    ns = dict(
        Parent=Parent, torch=torch, local_to_world_position=local_to_world_position
    )
    exec(
        compile(
            ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])),
            str(source),
            "exec",
        ),
        ns,
    )
    task = ns["Reset"]()
    task.device = "cpu"
    task.cfg = SimpleNamespace(
        profile="static_easy", pad_thickness=0.04, robot_landing_surface_offset=0.025
    )
    task.episode_length_buf = torch.ones(1, dtype=torch.long)
    task._deck_xy_velocity_w = torch.zeros(1, 2)
    task._write_absolute_deck_state = lambda ids: None
    task._compute_absolute_deck_state = lambda ids: (
        torch.tensor([[0.0, 0.0, 0.3, 1.0, 0.0, 0.0, 0.0]]),
        torch.zeros(1, 6),
        torch.zeros(1),
        torch.zeros(1),
    )
    writes = []
    task._robot = SimpleNamespace(
        data=SimpleNamespace(default_root_state=torch.zeros(1, 13)),
        write_root_pose_to_sim=lambda pose, ids: writes.append(pose),
        write_root_velocity_to_sim=lambda vel, ids: None,
    )
    task._reset_continuous_reference_state = lambda ids: None
    task._compute_landing_terms = lambda: dict(
        horizontal_error=torch.zeros(1), height_error=torch.zeros(1)
    )
    task._previous_horizontal_error = torch.zeros(1)
    task._previous_height_error = torch.zeros(1)
    task._reset_idx(torch.tensor([0]))
    assert writes[0][0, 2] == pytest.approx(0.595)
    assert task.episode_length_buf.item() == 0


def test_checkpoint_checks_semantic_configuration_before_model_loading():
    """Equal network dimensions do not permit different dynamics or evaluation rules."""
    from quadcopter_waypoint.utils.reference_loop_checkpoint import (
        checkpoint_metadata,
        validate_checkpoint,
    )

    cfg = dict(
        sim=dict(dt=0.01, gravity=[0, 0, -9.81]),
        decimation=4,
        robot={"mass": 0.032},
        deck={"friction": 1.0},
        safe_contact_normal_speed=0.55,
        controller_velocity_gain=[2.0, 2.0, 2.5],
    )
    expected = checkpoint_metadata(cfg)
    validate_checkpoint({"reference_loop": expected}, expected)
    changed = copy.deepcopy(cfg)
    changed["robot"]["mass"] = 0.031
    with pytest.raises(ValueError, match="configuration"):
        validate_checkpoint({"reference_loop": checkpoint_metadata(changed)}, expected)
    with pytest.raises(ValueError, match="incompatible"):
        validate_checkpoint({"model": {"legacy_22d": torch.zeros(22)}}, expected)
    wrong = copy.deepcopy(expected)
    wrong["contract"]["control"] = "old"
    with pytest.raises(ValueError, match="incompatible"):
        validate_checkpoint({"reference_loop": wrong}, expected)


@pytest.mark.parametrize(
    "field,value",
    [
        ("contact_force_threshold", 0.03),
        ("terminal_attitude_max_tilt_deg", 34.0),
        ("terminal_reference_max_rate", [1.0, 1.0, 1.0]),
        ("max_flight_height", 4.0),
        ("max_xy_distance", 4.0),
        ("min_crash_height", 0.02),
        ("episode_length_s", 11.0),
        ("is_finite_horizon", True),
    ],
)
def test_checkpoint_rejects_changed_active_evaluator_and_control(field, value):
    """Active contact, attitude and failure-boundary settings must all invalidate compatibility."""
    from quadcopter_waypoint.utils.reference_loop_checkpoint import (
        checkpoint_metadata,
        validate_checkpoint,
    )

    original = dict(
        sim=dict(dt=0.01),
        contact_force_threshold=0.02,
        terminal_attitude_max_tilt_deg=35.0,
        terminal_reference_max_rate=[2.0, 2.0, 1.5],
        max_flight_height=3.0,
        max_xy_distance=3.0,
        min_crash_height=0.01,
        episode_length_s=10.0,
        is_finite_horizon=False,
    )
    changed = copy.deepcopy(original)
    changed[field] = value
    with pytest.raises(ValueError, match="configuration"):
        validate_checkpoint(
            {"reference_loop": checkpoint_metadata(original)},
            checkpoint_metadata(changed),
        )


def test_reference_configuration_defaults_to_cpu():
    """Execute the real configuration class against a CUDA parent default without starting Kit."""
    import ast
    from pathlib import Path
    from types import SimpleNamespace

    source = Path(
        "source/quadcopter_waypoint/quadcopter_waypoint/tasks/direct/quadrotor_ship_landing_px4_reference_loop/quadrotor_ship_landing_px4_reference_loop_env.py"
    )
    node = next(
        n
        for n in ast.parse(source.read_text()).body
        if isinstance(n, ast.ClassDef) and n.name.endswith("EnvCfg")
    )
    node.decorator_list = []

    class Parent:
        """Provide the inherited simulation config and post-init protocol for a pure CPU-default test."""

        def __init__(self):
            """Allocate an independent inherited simulation configuration."""
            self.sim = SimpleNamespace(device="cuda:0")

        def __post_init__(self):
            """Model configclass parent setup without changing the device."""
            pass

    namespace = dict(QuadcopterShipLandingPx4ContinuousStageEnvCfg=Parent)
    exec(
        compile(
            ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])),
            str(source),
            "exec",
        ),
        namespace,
    )
    cfg = namespace[node.name]()
    cfg.__post_init__()
    assert cfg.sim.device == "cpu"
    assert Parent().sim.device == "cuda:0"
