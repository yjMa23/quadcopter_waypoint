"""Focused CPU-only contract tests for the independent CUDA learner pilot."""

import ast
import copy
import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

from quadcopter_waypoint.landing_v2 import cuda_learner_pilot_v1 as pilot


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/landing_v2/experiment_cuda_learner_pilot_v1.yaml"
V2_CONFIG = ROOT / "configs/landing_v2/experiment_cuda_learner_pilot_v2.yaml"
V3_CONFIG = ROOT / "configs/landing_v2/experiment_cuda_learner_pilot_v3.yaml"


def run_train_finalizer(runtime_error=False, env_error=False, app_error=False, late_callback=False,
                        sdk_unavailable=False, finalize_error=False):
    """Execute the real train entry finalizer with in-memory close behavior."""
    tree = ast.parse((ROOT / "scripts/landing/train.py").read_text())
    entries = [node for node in tree.body if isinstance(node, ast.Try)
               and any(isinstance(child, ast.Call)
                       and isinstance(child.func, ast.Name)
                       and child.func.id == "bootstrap" for child in ast.walk(node))]
    module = ast.fix_missing_locations(ast.Module(
        body=[copy.deepcopy(entries[0])], type_ignores=[]))
    calls = []

    class Output:
        """Capture the summary written by the real entry."""
        def __truediv__(self, key):
            """Keep the in-memory output target for child paths."""
            return self

        def mkdir(self, **kwargs):
            """Accept the production directory creation call."""

        def write_text(self, content):
            """Decode and retain the final summary."""
            self.saved = json.loads(content)

    class Journal:
        """Capture final receipt inputs and optionally reject finalization."""
        native_solves = 258

        def startup(self, task):
            """Accept the production startup call."""

        def finalize(self, task=None, error=None):
            """Record post-close state and emulate a receipt write failure."""
            calls.append("finalize")
            self.saved = task, self.native_solves, error
            if finalize_error:
                raise RuntimeError("finalize_injected")

    journal = Journal()

    class Env:
        """Provide an SDK task that can disappear during shutdown."""
        task = SimpleNamespace(sim=SimpleNamespace(
            current_time_step_index=258, current_time=2.58))

        @property
        def unwrapped(self):
            """Expose the SDK task unless shutdown invalidated it."""
            if sdk_unavailable and calls:
                raise RuntimeError("sdk_unavailable")
            return self.task

        def close(self):
            """Record environment close and optionally fail."""
            calls.append("env.close")
            if env_error:
                raise RuntimeError("env_close_injected")

    class App:
        """Provide an app close that can emit one last native callback."""
        def close(self):
            """Record app close, late callback, and optional failure."""
            calls.append("app.close")
            if late_callback:
                journal.native_solves += 1
            if app_error:
                raise RuntimeError("app_close_injected")

    args = SimpleNamespace(arm=None, output_dir=Output())

    def run_main():
        """Return success or inject the requested runtime failure."""
        if runtime_error:
            raise RuntimeError("runtime_injected")
        return {"run_completed": True}

    namespace = {
        "__builtins__": __builtins__, "args": None, "app": None, "env": None,
        "physics_journal": journal, "after_launch": None, "options": lambda *_: None,
        "bootstrap": lambda *args_, **kwargs: (args, App(), Env()),
        "main": run_main, "result": {"run_completed": False},
        "json": json, "traceback": SimpleNamespace(
            format_exc=lambda: "stub", print_exc=lambda: None),
        "print": lambda *args_, **kwargs: None,
    }
    exec(compile(module, "train_finalizer", "exec"), namespace)
    return calls, journal, namespace["result"]


def protocol():
    """Return a detached canonical pilot mapping."""
    return yaml.safe_load(CONFIG.read_text())


def test_v2_protocol_and_first_minibatch_limits_are_strict():
    """Admit only canonical v2 limits while preserving the legacy two-argument guard."""
    from quadcopter_waypoint.landing_v2.learning_guard import first_minibatch_evidence

    v2 = yaml.safe_load(V2_CONFIG.read_text())
    assert pilot.validate_protocol(v2)
    changed = deepcopy(v2); changed["guard"]["first_minibatch_limits"]["mu_max_error"] = 2e-5
    with pytest.raises(ValueError):
        pilot.validate_protocol(changed)
    batch = {"mu": torch.tensor([0.]), "sigma": torch.tensor([1.]),
             "old_logp_actions": torch.tensor([0.])}
    output = {"mus": torch.tensor([5e-6]), "sigmas": torch.tensor([1.]),
              "prev_neglogp": torch.tensor([0.])}
    with pytest.raises(ValueError):
        first_minibatch_evidence(batch, output)
    evidence = first_minibatch_evidence(batch, output, v2["guard"]["first_minibatch_limits"])
    assert evidence["limits"] == v2["guard"]["first_minibatch_limits"]


def test_v3_differs_from_v2_only_by_registered_identity_and_output():
    """Require v3 to preserve every typed v2 field outside its new identity."""
    v2 = yaml.safe_load(V2_CONFIG.read_text())
    v3 = yaml.safe_load(V3_CONFIG.read_text())
    assert pilot.validate_protocol(v3)
    for key in ("version", "protocol_id", "output_root"):
        v2.pop(key); v3.pop(key)
    assert v3 == v2
    changed = yaml.safe_load(V3_CONFIG.read_text()); changed["budget"]["optimizer_steps"] = 6
    with pytest.raises(ValueError):
        pilot.validate_protocol(changed)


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


def test_train_final_receipt_follows_both_successful_closes():
    """Finalize after both successful closes without changing success status."""
    calls, journal, result = run_train_finalizer()
    assert calls == ["env.close", "finalize", "app.close", "finalize"]
    assert journal.saved[2] is None
    assert result["run_completed"] is True


def test_train_final_receipt_retains_both_close_errors_and_late_callback():
    """Retain both close failures and an app-close callback in the receipt."""
    calls, journal, result = run_train_finalizer(
        runtime_error=True, env_error=True, app_error=True, late_callback=True)
    assert calls == ["env.close", "finalize", "app.close", "finalize"]
    assert journal.saved[1] == 259
    assert journal.saved[2] == {
        "runtime_error": "runtime_injected",
        "environment_close_error": "env_close_injected",
        "app_close_error": "app_close_injected",
    }
    assert result["run_completed"] is False


def test_train_final_receipt_uses_null_task_after_sdk_shutdown():
    """Use the null-SDK receipt path when the closed environment is inaccessible."""
    _, journal, result = run_train_finalizer(sdk_unavailable=True)
    assert journal.saved[0] is None
    assert result["run_completed"] is True


def test_train_finalize_error_marks_run_incomplete():
    """Preserve a finalization failure in the summary and completion status."""
    _, _, result = run_train_finalizer(finalize_error=True)
    assert result["physics_finalize_error"] == "finalize_injected"
    assert result["run_completed"] is False


def test_cuda_settlement_source_has_strict_business_and_partial_history_guards():
    """Keep settlement's object, exact-int, ledger, and corrupt-history gates explicit."""
    source = (ROOT / "scripts/landing/_runtime.py").read_text()
    tree = ast.parse(source)
    function = next(node for node in tree.body
                    if isinstance(node, ast.FunctionDef)
                    and node.name == "settle_cuda_worker_exit")
    compiled = compile(ast.Module(body=[copy.deepcopy(function)], type_ignores=[]),
                       "cuda_settlement", "exec")
    assert compiled
    assert "type(saved.get(key)) is int" in source
    assert "history_corrupt" in source
    assert "arm.get(key) == saved.get(key)" in source
