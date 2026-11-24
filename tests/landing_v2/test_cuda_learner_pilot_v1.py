"""Focused CPU-only contract tests for the independent CUDA learner pilot."""

from copy import deepcopy
from pathlib import Path

import pytest
import torch
import yaml

from quadcopter_waypoint.landing_v2 import cuda_learner_pilot_v1 as pilot


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/landing_v2/experiment_cuda_learner_pilot_v1.yaml"


def protocol():
    """Return a detached canonical pilot mapping."""
    return yaml.safe_load(CONFIG.read_text())


def test_optimizer_device_evidence_uses_adam_moments_not_step_counter():
    """Evidence non-scalar Adam moments separately while allowing a CPU scalar step."""
    from quadcopter_waypoint.landing_v2.training import optimizer_device_evidence

    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.Adam(model.parameters())
    model(torch.ones(1, 2)).sum().backward()
    optimizer.step()
    for state in optimizer.state.values():
        state["step"] = torch.tensor(float(state["step"]), device="cpu")
    assert optimizer_device_evidence(model, optimizer, "cpu") == {
        "parameter_devices": ["cpu"],
        "optimizer_moment_devices": ["cpu"],
    }


def test_optimizer_device_evidence_requires_initialized_moments():
    """Reject parameter-only evidence before Adam has created its moment tensors."""
    from quadcopter_waypoint.landing_v2.training import optimizer_device_evidence

    model = torch.nn.Linear(2, 1)
    with pytest.raises(ValueError, match="Adam moments"):
        optimizer_device_evidence(model, torch.optim.Adam(model.parameters()), "cpu")


def test_protocol_rejects_identity_and_budget_expansion():
    """Keep the new lane independent and bounded to one stock update."""
    assert pilot.validate_protocol(protocol())
    for path, value in (("learner_device", "cpu"), ("profiles", ["moving_warm"]),
                        ("max_updates_per_run", 2)):
        changed = protocol(); changed[path] = value
        with pytest.raises(ValueError):
            pilot.validate_protocol(changed)
    changed = protocol(); changed["budget"]["optimizer_steps"] = 6
    with pytest.raises(ValueError):
        pilot.validate_protocol(changed)
    for path in ("control_hash", "reward_hash", "reward_event_hash", "probe_trace_sha256",
                 "physics_budget", "guard", "save_every"):
        changed = protocol(); changed[path] = None
        with pytest.raises(ValueError):
            pilot.validate_protocol(changed)
    changed = protocol(); changed["unexpected"] = 1
    with pytest.raises(ValueError):
        pilot.validate_protocol(changed)


def test_failed_step_persists_consumption_and_still_requires_four(tmp_path):
    """Retain partial failure evidence before rejecting a non-four-solve public call."""
    class Sim:
        """Provide the SDK counters consumed by the journal."""
        current_time_step_index = 3
        current_time = .03

    class Task:
        """Provide the minimal task surface consumed by the journal."""
        sim = Sim()

    path = tmp_path / "physics.jsonl"
    journal = pilot.PhysicsJournal(path)
    journal.native_solves = 3
    journal.public_step_calls = 1
    with pytest.raises(ValueError):
        journal.end_step(Task(), (2, 2), False)
    assert '"native_delta": 1' in path.read_text()


def test_physics_admission_has_exact_start_and_final_reservation():
    """Reserve 2 startup plus 64 public calls of four completed native solves."""
    assert pilot.check_startup_physics(2, 2, .02, 0)
    assert pilot.admit_physics_step(2, 0)
    assert pilot.admit_physics_step(254, 63)
    for values in ((2, 1, .02, 0), (2, 2, .03, 0)):
        with pytest.raises(ValueError):
            pilot.check_startup_physics(*values)
    for values in ((258, 64), (3, 0), (2, True)):
        with pytest.raises(ValueError):
            pilot.admit_physics_step(*values)


def test_canonical_loader_rejects_modified_copy(tmp_path):
    """Prevent an alternate file from changing a registered CUDA budget."""
    from quadcopter_waypoint.landing_v2.learning_guard import load_protocol

    changed = deepcopy(protocol()); changed["horizon"] = 63
    path = tmp_path / "changed.yaml"
    path.write_text(yaml.safe_dump(changed))
    with pytest.raises(ValueError):
        load_protocol(path)
