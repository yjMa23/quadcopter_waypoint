#!/usr/bin/env python3
"""Run the registered, development-only Otter lateral-recenter candidate."""

import json
import os
from pathlib import Path
import subprocess
import sys
import time

import otter_alignment_gated_candidate_v1 as alignment


BRIDGE_ROOT = Path("/home/wlsea1/.devspace/worktrees/quadcopter_waypoint-3cc8ef01")
OWNER_REGISTRATION = BRIDGE_ROOT / ".dual_ai_runtime/rl_campaign/otter090_owner_registration.json"
SEALED_ALIGNMENT_RESULT = BRIDGE_ROOT / ".dual_ai_runtime/rl_campaign/otter089_owner_alignment_result.json"
SEALED_ALIGNMENT_SHA256 = "47d2eece3c766c038c345c11b5ea756b6c3dcaa44223db78ee61083f08f095c5"
RECENTER_LIMITS = dict(alignment.ALIGNMENT_LIMITS)
_GATED_ACTION = alignment.gated_action
_BUILD_ALIGNMENT_SCHEDULE = alignment.build_alignment_schedule
_VALIDATE_ALIGNMENT_REGISTRATION = alignment.validate_alignment_registration


def recenter_weight(lateral_error, lateral_speed, *, clamp, minimum):
    """Return the bounded recenter share for lateral error and speed.

    Args:
        lateral_error: Lateral position-error norm in metres.
        lateral_speed: Tangential-speed norm in metres per second.
        clamp: Scalar- or tensor-compatible clamp operation.
        minimum: Scalar- or tensor-compatible minimum operation.

    Returns:
        The scalar or tensor blend weight using the frozen thresholds.
    """
    return 1 - minimum(.08 / clamp(lateral_error, .08, float("inf")),
                       .12 / clamp(lateral_speed, .12, float("inf")))


def recenter_component(actor, e, u, weight, *, clamp):
    """Blend one actor component with the frozen normalized rule controller.

    Args:
        actor: Original normalized actor component.
        e: Contact-frame position error for the component.
        u: Contact-frame velocity for the component.
        weight: Recenter blend weight.
        clamp: Scalar- or tensor-compatible clamp operation.

    Returns:
        A normalized blended component.
    """
    rule = clamp((-.8 * e - .3 * u) / .4, -1., 1.)
    return (1 - weight) * clamp(actor, -1., 1.) + weight * rule


def recentered_action(action, estimate):
    """Apply the 089 descent gate, then blend only valid lateral components.

    Args:
        action: Batched planner action tensor.
        estimate: Current estimator output containing contact-frame state.

    Returns:
        An owned action tensor with z and stage unchanged from the 089 result.
    """
    import torch

    gated = _GATED_ACTION(action, estimate)
    e = estimate.contact.e_d[:, :2]
    u = estimate.contact.u_d[:, :2]
    weight = recenter_weight(e.norm(dim=-1), u.norm(dim=-1),
                             clamp=torch.clamp, minimum=torch.minimum)
    valid = torch.isfinite(e).all(dim=-1) & torch.isfinite(u).all(dim=-1)
    valid = valid & torch.isfinite(weight)
    result = gated.clone()
    # Invalid estimator state retains both inherited lateral commands so that
    # the admitted planner remains responsible for its existing fallback.
    for component in range(2):
        blended = recenter_component(gated[:, component], e[:, component],
                                     u[:, component], weight, clamp=torch.clamp)
        result[:, component] = torch.where(valid, blended, gated[:, component])
    return result


def build_recenter_schedule(manifest,
                            _parent_builder=_BUILD_ALIGNMENT_SCHEDULE):
    """Copy the exact twelve 089 slots and opt in to lateral recentering."""
    slots = []
    for source in _parent_builder(manifest):
        spec = dict(source)
        spec["slot"] = source["slot"].rsplit("/", 1)[0] + "/u020_lateral_recenter"
        spec["lateral_recenter"] = True
        slots.append(spec)
    if len(slots) != 12 or len({slot["slot"] for slot in slots}) != 12:
        raise ValueError("recenter schedule is not the exact twelve u020 scenes")
    return slots


def validate_recenter_registration(output):
    """Validate fresh 090 owner authority and return its inherited evidence."""
    expected_digest = os.environ.get("OTTER_RECENTER_REGISTRATION_SHA256", "")
    sha256 = alignment.ablation._sha256
    if not OWNER_REGISTRATION.is_file() or sha256(OWNER_REGISTRATION) != expected_digest:
        raise ValueError("recenter owner registration hash mismatch")
    if sha256(SEALED_ALIGNMENT_RESULT) != SEALED_ALIGNMENT_SHA256:
        raise ValueError("sealed 089 result changed")
    sealed = json.loads(SEALED_ALIGNMENT_RESULT.read_bytes())
    if sealed.get("status") != "PASS_DEVELOPMENT_ALIGNMENT_EVIDENCE_ONLY_SEALED":
        raise ValueError("sealed 089 result is not accepted evidence")
    registration = json.loads(OWNER_REGISTRATION.read_bytes())
    source = Path(__file__).resolve()
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=source.parents[2], check=True,
                          capture_output=True, text=True).stdout.strip()
    argv = ["--worker", "--headless", "--device", "cpu", "--num-envs", "1",
            "--profile", "combined_warm", "--state-source", "sensor_emulated",
            "--seed", "62200", "--output-dir", str(output)]
    required = {"admission", "phase", "candidate_sha", "source_sha256", "manifest_sha256",
                "qualification_sha256", "development_result_sha256", "development_events",
                "development_events_sha256", "ablation_result_sha256",
                "alignment_result_sha256", "entrypoint", "cwd", "argv", "output_dir",
                "interpreter", "owner_pid", "deadline_unix", "budget", "runtime_manifest"}
    now = time.time()
    if (type(registration) is not dict or set(registration) != required
            or registration["admission"] != "OWNER_APPROVED"
            or registration["phase"] != "development_lateral_recenter"
            or registration["candidate_sha"] != head
            or registration["source_sha256"] != sha256(source)
            or registration["manifest_sha256"] != alignment.accepted.MANIFEST_SHA256
            or registration["qualification_sha256"] != alignment.ablation.QUALIFICATION_SHA256
            or registration["development_result_sha256"] != alignment.ablation.DEVELOPMENT_RESULT_SHA256
            or registration["development_events_sha256"] != alignment.ablation.DEVELOPMENT_EVENTS_SHA256
            or registration["ablation_result_sha256"] != alignment.SEALED_ABLATION_SHA256
            or registration["alignment_result_sha256"] != SEALED_ALIGNMENT_SHA256
            or registration["entrypoint"] != str(source)
            or registration["cwd"] != str(source.parents[2])
            or registration["argv"] != argv or sys.argv[1:] != argv
            or registration["output_dir"] != str(output)
            or registration["interpreter"] != sys.executable
            or registration["owner_pid"] != os.getppid()
            or registration["budget"] != RECENTER_LIMITS
            or type(registration["runtime_manifest"]) is not dict
            or type(registration["deadline_unix"]) not in (int, float)
            or not now < registration["deadline_unix"] <= now + 600):
        raise ValueError("recenter registration differs from actual worker facts")
    events_path = Path(registration["development_events"])
    if (not events_path.is_absolute() or output.exists() or not output.is_absolute()
            or output.resolve() != output or not output.parent.is_dir()):
        raise FileExistsError("recenter paths must be canonical and output must be new")
    return registration, alignment.ablation._development_evidence(events_path)


def worker():
    """Run the inherited bounded worker with three scoped 090 substitutions."""
    old_action = alignment.gated_action
    old_schedule = alignment.build_alignment_schedule
    old_registration = alignment.validate_alignment_registration
    alignment.gated_action = recentered_action
    alignment.build_alignment_schedule = build_recenter_schedule
    alignment.validate_alignment_registration = validate_recenter_registration
    try:
        alignment.worker()
    finally:
        alignment.gated_action = old_action
        alignment.build_alignment_schedule = old_schedule
        alignment.validate_alignment_registration = old_registration


def main():
    """Permit only the exact externally registered 090 worker invocation."""
    if "--worker" in sys.argv[1:]:
        worker()
        return
    raise SystemExit("FINAL_METHOD: NOT_COMPLETE; external owner registration required")


if __name__ == "__main__":
    main()
