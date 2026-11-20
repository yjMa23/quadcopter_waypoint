"""Offline admission and accounting tests for the reset-contact continuation."""

import io
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/landing"))
import cold_start_recovery_v1 as recovery


def test_continuation_inherits_consumed_attempts_and_reserves_the_full_matrix():
    """A fresh execution path starts at the last archive's charges, including failed attempts."""
    charges, evidence = recovery.continuation_inputs()
    assert charges == dict(attempts=17, technical=12, anchor=1, historical=4, transitions=417, physical=1682)
    assert evidence["physics_by_phase"] == {"initialization": 14, "policy_step": 1668}
    assert evidence["returned"] == 416
    planned = recovery.schedule(recovery.inherited())
    with pytest.raises(ValueError, match="authorization"):
        recovery.authorized_budget(None, charges, planned)
    receipt = dict(budget=recovery.BUDGET, inherited_charges=charges, worktree=str(recovery.ROOT),
                   reference="offline test fixture")
    with pytest.raises(ValueError, match="Insufficient cross-round budget"):
        recovery.authorized_budget(receipt, charges, planned)
    receipt["budget"] = dict(recovery.BUDGET, attempts=86, technical=23, anchor=9)
    limits = recovery.authorized_budget(receipt, charges, planned)
    slots = [slot for worker in planned.values() for slot in worker]
    projected = recovery.reservation(charges, slots, len(planned), limits)
    assert (projected["attempts"], projected["transitions"], projected["physical"]) == (86, 14972, 59920)
    receipt["budget"] = dict(limits, physical=65000)
    with pytest.raises(ValueError, match="hard ceiling"):
        recovery.authorized_budget(receipt, charges, planned)


def test_worker_exec_failure_charges_one_attempt_on_replay(tmp_path, monkeypatch):
    """An exec error before any admission records a fault and no invented physical work."""
    def fail(*_args, **_kwargs):
        """Stand in for a child that cannot execute."""
        raise OSError("test exec failure")

    monkeypatch.setattr(recovery.subprocess, "run", fail)
    bench = tmp_path / "bench"
    bench.mkdir()
    manifest_path = bench / "manifest.json"
    manifest_path.write_text("{}")
    planned = recovery.schedule(recovery.inherited())["probe-01"]
    prior = {"attempts": 17, "technical": 12, "transitions": 417, "physical": 1682}
    limits = dict(recovery.BUDGET, attempts=86, technical=23, anchor=9)
    output = tmp_path / "probe-01"
    recovery.launch_worker("probe-01", output, prior, planned, bench=bench, budget=limits, contact_v2=True)
    assert "test exec failure" in recovery.read_json(output / "exit.json")["error"]
    for _ in range(2):
        counts, settled, _, result = recovery.evidence(
            "probe-01", output, planned, prior, {"budget": limits}, replay=True, manifest_path=manifest_path
        )
        assert counts == dict(prior, attempts=18, technical=13)
        assert not settled
        assert result["delta"] == {"attempts": 1, "technical": 1}


def test_v2_ledger_rejects_legacy_sample_rows():
    """Continuing under the new manifest must not silently admit the older contact schema."""
    audit = io.StringIO()
    journal = recovery.RecoveryLedger(io.StringIO(), audit, {}, {"budget": recovery.BUDGET,
                                                                 "contact_audit_version": 2})
    journal.active = {"slot": "test"}
    journal.invoked = journal.returned = 0
    with pytest.raises(ValueError, match="contact audit schema"):
        journal.audit({})


def test_v2_rejects_worker_without_the_canonical_parent_admission(tmp_path):
    """The child cannot use a hand-written launch record in another directory."""
    output = tmp_path / "probe-01"
    with pytest.raises(ValueError, match="canonical parent admission"):
        recovery.verify_worker_admission("probe-01", output, {}, {"worker_order": ["probe-01"]})


def test_v2_child_verifies_parent_and_refuses_to_reset_inherited_counts(tmp_path, monkeypatch):
    """A canonical first child can validate a complete simulated admission without importing Kit."""
    charges, _ = recovery.continuation_inputs()
    plans = recovery.schedule(recovery.inherited())
    limits = dict(recovery.BUDGET, attempts=86, technical=23, anchor=9)
    registration = dict(worker_order=list(plans), qualification_workers=plans, budget=limits,
                        inherited_charges=charges)
    bench, raw = tmp_path / "bench", tmp_path / "raw"
    bench.mkdir()
    recovery.save_json(bench / "manifest.json", registration)
    monkeypatch.setattr(recovery, "CONTACT_BENCH", bench)
    monkeypatch.setattr(recovery, "CONTACT_RAW", raw)
    argv = ["worker.py", "--recovery-worker", "probe-01", "--contact-v2"]
    monkeypatch.setattr(sys, "argv", argv)
    output = raw / "probe-01"
    launch = dict(parent_pid=recovery.os.getppid(), cwd=str(recovery.ROOT), command=[sys.executable, *argv],
                  manifest_sha256=recovery.sha256(bench / "manifest.json"), prior=charges, slots=plans["probe-01"])
    recovery.verify_worker_admission("probe-01", output, launch, registration)
    with pytest.raises(ValueError, match="inherited accounting"):
        recovery.verify_worker_admission("probe-01", output, dict(launch, prior=recovery.PRIOR), registration)


def test_empty_continuation_keeps_the_old_charges_but_earns_no_slots(tmp_path):
    """Archived fragments count as consumed resources and cannot qualify a new candidate."""
    charges, history = recovery.continuation_inputs()
    original = recovery.inherited()
    plan = recovery.schedule(original)
    manifest = dict(original, inherited_charges=charges, inherited_recovery=history,
                    worker_order=list(plan), qualification_workers=plan, contact_audit_version=2)
    prior, settled, previews, runs = recovery.collected(tmp_path, manifest, replay=True)
    assert prior == charges
    assert settled == previews == runs == {}
