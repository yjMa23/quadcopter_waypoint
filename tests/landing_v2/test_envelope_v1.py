"""Envelope-v1 admission and early-stop behavior without launching physics."""

import importlib.util
import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


_SCRIPT = Path(__file__).resolve().parents[2] / "scripts/landing/envelope_v1.py"
_SPEC = importlib.util.spec_from_file_location("envelope_v1", _SCRIPT)
envelope = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(envelope)


def test_safety_terminal_is_saved_before_the_cell_stops():
    """A formal safety failure charges the call and preserves the terminal row."""
    extras = {"physics": [{"fatal": [False]}] * 4}
    task = SimpleNamespace(scene_seed=[4000], extras=extras)
    stream = io.StringIO()
    evidence = envelope.Evidence(stream, task)
    evidence.start(dict(label="v020", profile="v020", seeds=[4000, 4001], group="screen"))
    evidence.admit_episode("v020", "v020", 4000)
    evidence.evaluation_step("v020", "v020", 4000, returned=False)
    evidence.evaluation_step("v020", "v020", 4000, returned=True)
    extras["episodes"] = [dict(success=False, reason="retention_failed", control_abort=False,
                               success_event_count=0, failure_event_count=1)]
    with pytest.raises(envelope.SafetyStop, match="retention_failed"):
        evidence.finish_episode("v020", "v020", 4000, False)
    events = [json.loads(line) for line in stream.getvalue().splitlines()]
    assert [event["event"] for event in events] == ["cell_start", "admit", "invoke", "return", "terminal"]
    assert events[1]["reserved"] == 250
    assert events[-1]["row"]["transitions"] == 1


@pytest.mark.parametrize("failed, omitted", [("nominal0", {"original", "centered", "a1", "b1", "c1"}),
                                            ("a1", {"a2"})])
def test_predeclared_panel_gates_keep_unqualified_cases_not_run(monkeypatch, tmp_path, failed, omitted):
    """A nominal failure prevents screening, while a first-level failure only skips its own second level."""
    diagnostic = ["pair_original", "pair_centered", "high_speed", "slab_negative"]
    nominal = [f"nominal{i}" for i in range(4)]
    screen = ["original", "centered", "a1", "a2", "b1", "b2", "c1", "c2"]
    labels = diagnostic + nominal + screen
    plan = dict(rows=[dict(label=label, profile=label) for label in labels],
                axes=[["a1", "a2"], ["b1", "b2"], ["c1", "c2"]],
                gates=dict(nominal_successes=61, screen_successes=15))
    visited = []

    def mock_cell(env, policy, evidence, spec, output, threshold):
        """Return a registered verdict without any simulator calls."""
        label = spec["label"]
        visited.append(label)
        evidence.rows[label] = []
        return dict(passed=label != failed, safety=None)

    monkeypatch.setattr(envelope, "cell", mock_cell)
    monkeypatch.setattr(envelope, "verify_scene", lambda *args: dict(passed=True))
    monkeypatch.setattr(envelope, "compare_screen_baselines", lambda *args: dict(passed=True))
    result = envelope.run(SimpleNamespace(unwrapped=SimpleNamespace()),
                          SimpleNamespace(validation={}), plan, tmp_path)
    assert not (set(visited) & omitted)
    if failed == "a1":
        assert visited == [label for label in labels if label != "a2"]
        assert result["envelope_status"] == "COMPLETE"
    else:
        assert visited == diagnostic + nominal
        assert result["envelope_status"] == "NOMINAL_NOT_ACCEPTED"
