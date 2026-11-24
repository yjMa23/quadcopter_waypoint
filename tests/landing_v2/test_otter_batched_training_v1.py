"""Focused software-only tests for the source-bound Otter batch adapter."""

import ast
from pathlib import Path

import numpy as np
import pytest
import torch

from quadcopter_waypoint.landing_v2.vessel_deck_table import (
    BatchedVesselDeckTable,
    VesselDeckTable,
    batched_vessel_reset_pose,
    vessel_reset_pose,
)
from quadcopter_waypoint.landing_v2.vessel_training_v1 import prepare_vessel_training_profile


def _table(seed):
    """Build one deterministic N1 oracle table for adapter tests."""
    time_s = np.arange(1001) / 100
    pose = np.zeros((1001, 7))
    pose[:, 0] = time_s
    pose[:, 3] = 1
    twist = np.zeros((1001, 6))
    twist[:, 0] = 1
    return VesselDeckTable(
        time_s, pose, twist,
        {"easy": False, "target_xy_m": [0.04, -0.03], "initial_state_seed": seed,
         "scenario_id": f"test-{seed}"},
    )


def _template(offset):
    """Return a valid zero-twist relative reset template."""
    return dict(root_offset_d_m=offset, root_orientation_d_wxyz=[1, 0, 0, 0],
                root_twist_d=[0] * 6)


def test_n1_all_ticks_equal_and_clock_is_stateless():
    """Require exact N1 output for all 1001 legal ticks without clock mutation."""
    oracle = _table(62000)
    batch = BatchedVesselDeckTable([oracle], {"easy": False, "target_xy_m": [0.04, -0.03]})
    for tick in range(1001):
        clock = torch.tensor([tick / 100], dtype=torch.float64)
        expected = oracle.sample(clock)
        actual = batch.sample(clock)
        assert all(torch.equal(left, right) for left, right in zip(expected, actual))
        assert all(torch.equal(left, right) for left, right in zip(actual, batch.sample(clock)))
    with pytest.raises(ValueError):
        batch.sample(torch.tensor([10.01], dtype=torch.float64))


def test_real_ids_select_origins_seeds_and_templates_atomically():
    """Require nonsorted IDs to retain real-row seed, origin, and template linkage."""
    tables = [_table(62000 + row) for row in range(16)]
    batch = BatchedVesselDeckTable(tables, {"easy": False, "target_xy_m": [0.04, -0.03]})
    ids = torch.tensor([15, 1])
    origins = torch.tensor([[7.0, 3.5, 0.0], [3.5, 0.0, 0.0]], dtype=torch.float64)
    before = batch.origins.clone()
    with pytest.raises(ValueError):
        batch.reset(ids, [62001, 62015], origins)
    assert torch.equal(batch.origins, before)
    batch.reset(ids, [62015, 62001], origins)
    assert torch.equal(batch.origins[ids], origins)
    unselected = torch.tensor([row for row in range(16) if row not in (15, 1)])
    assert torch.equal(batch.origins[unselected], before[unselected])

    deck = torch.zeros((2, 7), dtype=torch.float64)
    deck[:, 3] = 1
    templates = tuple(_template([float(row), 0, 0]) for row in range(16))
    selected = batched_vessel_reset_pose(deck, templates, ids)
    assert torch.equal(selected[0:1], vessel_reset_pose(deck[0:1], templates[15]))
    assert torch.equal(selected[1:2], vessel_reset_pose(deck[1:2], templates[1]))


def test_absent_vessel_spec_is_an_exact_no_op():
    """Return None without consulting or mutating the task for ordinary experiments."""
    marker = object()
    assert prepare_vessel_training_profile(marker, {}, repository=Path("."), bounded=False) is None


@pytest.mark.parametrize("schedule", [None, []])
def test_missing_or_empty_vessel_schedule_fails_before_task_mutation(schedule):
    """Reject a missing or empty vessel schedule without consulting the task."""
    task = {"sentinel": object()}
    experiment = {"vessel_motion": {"profile": "otter_source_batched_v1"}}
    if schedule is not None:
        experiment["schedule"] = schedule
    before = dict(task)
    with pytest.raises(ValueError, match="bounded all-vessel schedule"):
        prepare_vessel_training_profile(task, experiment, repository=Path("."), bounded=True)
    assert task == before


def test_real_entry_wires_prepare_before_wrapper_and_same_context_object():
    """Statically pin pre-wrapper preparation and context identity without starting runtime code."""
    source = Path("scripts/landing/train.py").read_text()
    tree = ast.parse(source)
    main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main")
    calls = [node for node in ast.walk(main) if isinstance(node, ast.Call)]
    prepare = next(node for node in calls if getattr(node.func, "id", "") == "prepare_vessel_training_profile")
    wrapper = next(node for node in calls if getattr(node.func, "id", "") == "create_rlgames_wrapper")
    assert prepare.lineno < wrapper.lineno
    assert 'vessel_profile=vessel_profile' in source
