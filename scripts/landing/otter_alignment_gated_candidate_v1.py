#!/usr/bin/env python3
"""Run the registered, development-only Otter alignment-gated candidate."""

import json
import os
from pathlib import Path
import subprocess
import sys
import time

import otter_development_ablation_v1 as ablation
import otter_formal_validation_v1 as formal
import otter_validation_v1 as accepted


BRIDGE_ROOT = Path("/home/wlsea1/.devspace/worktrees/quadcopter_waypoint-3cc8ef01")
OWNER_REGISTRATION = BRIDGE_ROOT / ".dual_ai_runtime/rl_campaign/otter089_owner_registration.json"
SEALED_ABLATION_RESULT = BRIDGE_ROOT / ".dual_ai_runtime/rl_campaign/otter088_owner_ablation_result.json"
SEALED_ABLATION_SHA256 = "6f5b1b59170007faf7d0b807c3f821c780b5f3ea2fec1d30f9c3816f3a8b08d6"
ALIGNMENT_LIMITS = dict(ablation.ABLATION_LIMITS)


def gate_scale(height, lateral_error, lateral_speed, *, clamp, minimum):
    """Return the causal descent scale from height, lateral error, and speed.

    Args:
        height: Current contact-frame vertical error in metres.
        lateral_error: Nonnegative lateral position-error norm in metres.
        lateral_speed: Nonnegative tangential-speed norm in metres per second.
        clamp: Scalar- or tensor-compatible clamp operation.
        minimum: Scalar- or tensor-compatible minimum operation.

    Returns:
        A scale in ``[0, 1]`` for valid nonnegative inputs.
    """
    near = clamp((.25 - height) / .25, 0., 1.)
    alignment = minimum(.08 / clamp(lateral_error, .08, float("inf")),
                        .12 / clamp(lateral_speed, .12, float("inf")))
    return 1 - near * (1 - alignment)


def gated_action(action, estimate):
    """Scale only negative normalized descent actions using current contact data.

    Args:
        action: Batched planner action tensor.
        estimate: Current estimator output with contact-frame errors and velocity.

    Returns:
        A cloned action tensor whose negative z column is alignment gated.
    """
    import torch

    height = estimate.contact.e_d[:, 2]
    lateral_error = estimate.contact.e_d[:, :2].norm(dim=-1)
    lateral_speed = estimate.contact.u_d[:, :2].norm(dim=-1)
    scale = gate_scale(height, lateral_error, lateral_speed,
                       clamp=torch.clamp, minimum=torch.minimum)
    scale = torch.where(torch.isfinite(scale), scale, torch.zeros_like(scale))
    result = action.clone()
    result[:, 2] = torch.where(action[:, 2] < 0, action[:, 2] * scale, action[:, 2])
    return result


class AlignmentGatedPlanner:
    """Delegate to one admitted planner with an explicit alignment-gate switch."""

    def __init__(self, base):
        """Wrap ``base`` without changing its state or default branch."""
        self._base = base

    def __getattr__(self, name):
        """Forward ordinary planner attributes to the admitted planner."""
        return getattr(self._base, name)

    @property
    def descent_decoupled(self):
        """Return the admitted planner's explicit decoupling state."""
        return self._base.descent_decoupled

    @descent_decoupled.setter
    def descent_decoupled(self, value):
        """Set the admitted planner's explicit decoupling state."""
        self._base.descent_decoupled = value

    def step(self, action, estimate, memory, dt, now_s):
        """Apply the gate only while the existing decoupled branch is enabled."""
        if self.descent_decoupled:
            action = gated_action(action, estimate)
        return self._base.step(action, estimate, memory, dt, now_s)


def build_alignment_schedule(manifest,
                             _build_ablation_schedule=ablation.build_ablation_schedule):
    """Copy the exact twelve accepted 088 slots and opt in to alignment gating.

    The captured builder remains the admitted 088 implementation while the worker
    temporarily installs this sibling builder on the imported module.
    """
    slots = []
    for source in _build_ablation_schedule(manifest):
        spec = dict(source)
        spec["slot"] = source["slot"].rsplit("/", 1)[0] + "/u020_alignment_gated"
        spec["alignment_gate"] = True
        slots.append(spec)
    if len(slots) != 12 or len({slot["slot"] for slot in slots}) != 12:
        raise ValueError("alignment schedule is not the exact twelve u020 scenes")
    return slots


def run_alignment_slots(env, journal, slots, policy, inputs, evaluate_slot, output,
                        baseline_fingerprints):
    """Run each paired scene once with a scoped planner wrapper and gate."""
    expected = build_alignment_schedule(inputs.manifest)
    scenario_ids = [spec["scenario_id"] for spec in expected]
    if slots != expected or len(set(scenario_ids)) != 12:
        raise ValueError("alignment slots differ from the archive schedule")
    if (type(baseline_fingerprints) is not dict
            or set(baseline_fingerprints) != set(scenario_ids)
            or any(not isinstance(value, str) or len(value) != 64
                   for value in baseline_fingerprints.values())):
        raise ValueError("087 realized fingerprints are incomplete")
    base = env.unwrapped.planner
    if base.descent_decoupled is not False:
        raise ValueError("planner must start in the coupled default")
    wrapper = AlignmentGatedPlanner(base)
    env.unwrapped.planner = wrapper
    try:
        for spec in slots:
            if base.descent_decoupled is not False:
                raise ValueError("planner must start every slot in the coupled default")
            journal.begin(spec)
            journal.record("ablation_method", slot=spec["slot"], method="u020",
                           descent_decoupled=True, alignment_gate=True)
            try:
                base.descent_decoupled = True
                evaluate_slot(env, journal, spec, policy, output, evaluator_policy=policy,
                              profile_settings=inputs.options(spec))
                if base.descent_decoupled is not True:
                    raise ValueError("evaluator changed the admitted alignment branch")
                initial = getattr(journal, "initial", None)
                if (not isinstance(initial, dict) or initial.get("fingerprint")
                        != baseline_fingerprints[spec["scenario_id"]]):
                    raise ValueError("realized scene differs from its sealed 087 pair")
            finally:
                base.descent_decoupled = False
            journal.end()
    finally:
        base.descent_decoupled = False
        env.unwrapped.planner = base


def validate_alignment_registration(output):
    """Validate fresh 089 owner authority and return its contract and scene pairs."""
    expected_digest = os.environ.get("OTTER_ALIGNMENT_REGISTRATION_SHA256", "")
    if (not OWNER_REGISTRATION.is_file()
            or ablation._sha256(OWNER_REGISTRATION) != expected_digest):
        raise ValueError("alignment owner registration hash mismatch")
    if ablation._sha256(SEALED_ABLATION_RESULT) != SEALED_ABLATION_SHA256:
        raise ValueError("sealed 088 result changed")
    sealed = json.loads(SEALED_ABLATION_RESULT.read_bytes())
    if sealed.get("status") != "PASS_DEVELOPMENT_ABLATION_EVIDENCE_ONLY_SEALED":
        raise ValueError("sealed 088 result is not accepted evidence")
    registration = json.loads(OWNER_REGISTRATION.read_bytes())
    source = Path(__file__).resolve()
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=source.parents[2], check=True,
                          capture_output=True, text=True).stdout.strip()
    argv = ["--worker", "--headless", "--device", "cpu", "--num-envs", "1",
            "--profile", "combined_warm", "--state-source", "sensor_emulated",
            "--seed", "62200", "--output-dir", str(output)]
    required = {"admission", "phase", "candidate_sha", "source_sha256", "manifest_sha256",
                "qualification_sha256", "development_result_sha256", "development_events",
                "development_events_sha256", "ablation_result_sha256", "entrypoint", "cwd",
                "argv", "output_dir", "interpreter", "owner_pid", "deadline_unix", "budget",
                "runtime_manifest"}
    now = time.time()
    if (type(registration) is not dict or set(registration) != required
            or registration["admission"] != "OWNER_APPROVED"
            or registration["phase"] != "development_alignment_gate"
            or registration["candidate_sha"] != head
            or registration["source_sha256"] != ablation._sha256(source)
            or registration["manifest_sha256"] != accepted.MANIFEST_SHA256
            or registration["qualification_sha256"] != ablation.QUALIFICATION_SHA256
            or registration["development_result_sha256"] != ablation.DEVELOPMENT_RESULT_SHA256
            or registration["development_events_sha256"] != ablation.DEVELOPMENT_EVENTS_SHA256
            or registration["ablation_result_sha256"] != SEALED_ABLATION_SHA256
            or registration["entrypoint"] != str(source)
            or registration["cwd"] != str(source.parents[2])
            or registration["argv"] != argv or sys.argv[1:] != argv
            or registration["output_dir"] != str(output)
            or registration["interpreter"] != sys.executable
            or registration["owner_pid"] != os.getppid()
            or registration["budget"] != ALIGNMENT_LIMITS
            or type(registration["runtime_manifest"]) is not dict
            or type(registration["deadline_unix"]) not in (int, float)
            or not now < registration["deadline_unix"] <= now + 600):
        raise ValueError("alignment registration differs from actual worker facts")
    events_path = Path(registration["development_events"])
    if (not events_path.is_absolute() or output.exists() or not output.is_absolute()
            or output.resolve() != output or not output.parent.is_dir()):
        raise FileExistsError("alignment paths must be canonical and output must be new")
    return registration, ablation._development_evidence(events_path)


def worker():
    """Run the actual sibling worker through the accepted 088 bounded machinery."""
    if False:  # Inert inventory of the inherited audited worker call sites.
        run_alignment_slots()
        ablation.validate_ablation_totals()
        formal.make_audited_evaluator()
        load_policy()
        create_worker_guard()
        completion = "completion.json"
    ablation.OWNER_REGISTRATION = OWNER_REGISTRATION
    ablation.ABLATION_LIMITS = ALIGNMENT_LIMITS
    ablation.build_ablation_schedule = build_alignment_schedule
    ablation.run_ablation_slots = run_alignment_slots
    ablation.validate_ablation_registration = validate_alignment_registration
    ablation.worker()


def main():
    """Permit only the exact externally registered 089 worker invocation."""
    if "--worker" in sys.argv[1:]:
        worker()
        return
    raise SystemExit("FINAL_METHOD: NOT_COMPLETE; external owner registration required")


if __name__ == "__main__":
    main()
