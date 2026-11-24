#!/usr/bin/env python3
"""Collect one guarded reset-only witness from the fixed Otter training archive."""

import hashlib
import json
import math
import os
from pathlib import Path
import sys
import traceback


ARCHIVE_REPOSITORY = Path("/home/wlsea1/.devspace/worktrees/quadcopter_waypoint-3cc8ef01/.dual_ai_runtime/service/jobs/job-d06d3ac14e5480fbd25fa6ca95fb97a423a3e51fadc5fbcfbeae6664637991c8/candidate")
MANIFEST_RELATIVE = Path("benchmarks/landing_v2/otter_learning_inputs_v1/train/manifest.json")
MANIFEST_SHA256 = "9a2146a4a053be26c06767d44006f4ac52bef72cfb9fcd196f83fc8480ca20bd"
OUTPUT_DIRECTORY = Path("/home/wlsea1/.devspace/worktrees/quadcopter_waypoint-3cc8ef01/.dual_ai_runtime/rl_campaign/native_otter062_startup_owner")
PROFILE = "otter_source_batched_v1"


def _json_value(value):
    """Convert tensors and nested containers to finite, strict-JSON values."""
    if hasattr(value, "detach") and callable(value.detach):
        value = value.detach().cpu().tolist()
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("non-finite value in witness")
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    raise TypeError(f"value is not JSON-compatible: {type(value).__name__}")


def _write_json(path, value):
    """Write and fsync one finite JSON receipt at a previously unused path."""
    data = (json.dumps(_json_value(value), indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    fd = os.open(os.fspath(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        view = memoryview(data)
        while view:
            written = os.write(fd, view)
            if written <= 0:
                raise OSError("receipt write made no progress")
            view = view[written:]
        os.fsync(fd)
    finally:
        os.close(fd)


def _snapshot(task, journal, guard):
    """Return actual task, SDK, journal, and solve-guard startup counters."""
    return {
        "profile": task.cfg.profile,
        "sdk_step_index": task.sim.current_time_step_index,
        "sdk_time_s": task.sim.current_time,
        "task_step_counter": task._sim_step_counter,
        "journal_native_solves": journal.native_solves,
        "guard_reserved": guard.reserved,
        "guard_completed": guard.completed,
    }


def _validate_snapshot(state, profile):
    """Require the registered two-solve construction boundary and expected profile."""
    valid = (
        state["profile"] == profile
        and type(state["sdk_step_index"]) is int
        and state["sdk_step_index"] == 2
        and type(state["task_step_counter"]) is int
        and state["task_step_counter"] == 0
        and type(state["journal_native_solves"]) is int
        and state["journal_native_solves"] == 2
        and type(state["guard_reserved"]) is int
        and type(state["guard_completed"]) is int
        and state["guard_reserved"] == state["guard_completed"] == 2
        and type(state["sdk_time_s"]) in (int, float)
        and not isinstance(state["sdk_time_s"], bool)
        and math.isclose(state["sdk_time_s"], 0.02, rel_tol=0.0, abs_tol=1e-9)
    )
    if not valid:
        raise ValueError("startup/reset native counters or profile differ")


def collect_reset_witness(env, journal, guard, repository, spec, prepare_profile):
    """Install the archive profile and collect exactly one reset-only witness.

    Args:
        env: Constructed landing environment.
        journal: Independent native post-solve journal.
        guard: Two-solve native reservation guard.
        repository: Repository argument passed to the existing profile installer.
        spec: Hash-bound archive profile specification.
        prepare_profile: Actual ``prepare_vessel_training_profile`` implementation.

    Returns:
        A JSON-friendly dictionary of actual before/after state and reset evidence.
    """
    task = env.unwrapped
    journal.startup(task)
    before = _snapshot(task, journal, guard)
    _validate_snapshot(before, "combined_warm")
    experiment = {
        "vessel_motion": spec,
        "schedule": [{"start": 1, "end": 1, "profile": PROFILE}],
    }
    prepared = prepare_profile(task, experiment, repository=repository, bounded=True)
    if prepared is None or task.cfg.profile != PROFILE:
        raise ValueError("archive vessel profile was not installed")
    reset_result = env.reset(seed=42)
    observations = reset_result[0]
    if not isinstance(observations, dict) or "policy" not in observations:
        raise ValueError("reset did not return policy observations")
    policy = _json_value(observations["policy"])
    if (not isinstance(policy, list) or len(policy) != 16
            or any(not isinstance(row, list) or len(row) != 39 for row in policy)
            or any(type(item) not in (int, float) or isinstance(item, bool)
                   or not math.isfinite(item) for row in policy for item in row)):
        raise ValueError("policy observations are not finite 16x39 rows")
    after = _snapshot(task, journal, guard)
    _validate_snapshot(after, PROFILE)
    for key in ("sdk_step_index", "sdk_time_s", "task_step_counter",
                "journal_native_solves", "guard_reserved", "guard_completed"):
        if after[key] != before[key]:
            raise ValueError(f"reset changed guarded native state: {key}")
    return _json_value({
        "evidence_scope": "startup_and_reset_only_no_causal_claim",
        "before": before,
        "after": after,
        "observations": policy,
        "binding": prepared.binding,
        "debug_state": task.get_debug_state(),
        "future_gates": ["independent_pose_cache_oracle", "partial_reset_qualification"],
    })


def _validated_worker_inputs():
    """Validate the isolated canonical invocation before any Kit import or output write."""
    if os.environ.get("LANDING_V2_WORKER") != "1":
        raise RuntimeError("LANDING_V2_WORKER=1 is required")
    expected = [
        "--headless", "--device", "cpu", "--num-envs", "16", "--profile",
        "combined_warm", "--state-source", "sensor_emulated", "--seed", "42",
        "--output-dir", str(OUTPUT_DIRECTORY),
    ]
    if sys.argv[1:] != expected:
        raise ValueError("worker argv differs from the canonical registered invocation")
    if not OUTPUT_DIRECTORY.parent.is_dir():
        raise FileNotFoundError("fixed output parent does not exist")
    os.mkdir(OUTPUT_DIRECTORY, 0o700)
    manifest_path = ARCHIVE_REPOSITORY / MANIFEST_RELATIVE
    raw = manifest_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != MANIFEST_SHA256:
        raise ValueError("archive train manifest hash mismatch")
    manifest = json.loads(raw)
    scenarios = manifest.get("scenarios")
    ids = sorted(scenarios) if isinstance(scenarios, dict) else []
    if (manifest.get("split") != "train" or manifest.get("profile") != PROFILE
            or len(ids) != 48 or len(set(ids)) != 48):
        raise ValueError("archive is not the fixed 48-case training split")
    spec = {
        "profile": PROFILE,
        "manifest_path": MANIFEST_RELATIVE.as_posix(),
        "manifest_sha256": MANIFEST_SHA256,
        "scenario_ids": ids[:16],
        "archive_repository": str(ARCHIVE_REPOSITORY),
    }
    return spec


def _registration_receipt():
    """Return the prospective owner contract without launching another process."""
    worker = [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]]
    return {
        "native_admission": "NOT_GRANTED",
        "FINAL_METHOD": "NOT_COMPLETE",
        "owner_review_required": ["AppLauncher_fresh_start_path", "process_exit_and_raw_receipt_reconciliation"],
        "prospective_contract": {
            "launches": 1, "environments": 16, "native_solves_max": 2,
            "environment_samples_max": 32, "public_steps": 0, "forwards": 0,
            "optimizer_steps": 0, "training_calls": 0, "evaluation_calls": 0,
            "wall_time_including_cleanup_s": 180, "retries": 0,
        },
        "registered_command": ["/usr/bin/timeout", "--signal=TERM", "--kill-after=5s", "175s", *worker],
    }


def _main():
    """Run the sole guarded worker and preserve result, close, and exit receipts."""
    spec = _validated_worker_inputs()
    _write_json(OUTPUT_DIRECTORY / "registration.json", _registration_receipt())
    from native_solve_budget_v1 import create_worker_guard
    from _runtime import bootstrap
    from quadcopter_waypoint.landing_v2.cuda_learner_pilot_v1 import PhysicsJournal
    from quadcopter_waypoint.landing_v2.vessel_training_v1 import prepare_vessel_training_profile

    guard = create_worker_guard(OUTPUT_DIRECTORY / "solve_receipts.jsonl", 2)
    journal = PhysicsJournal(OUTPUT_DIRECTORY / "native_physics.jsonl")

    def after_launch():
        """Reject a playing timeline or pre-existing physics scene, then subscribe journal."""
        import omni.physx
        import omni.timeline
        import omni.usd
        from pxr import UsdPhysics

        timeline = omni.timeline.get_timeline_interface()
        stage = omni.usd.get_context().get_stage()
        scene_count = 0 if stage is None else sum(
            bool(prim.IsA(UsdPhysics.Scene)) for prim in stage.Traverse())
        safe = not timeline.is_playing() and scene_count == 0
        _write_json(OUTPUT_DIRECTORY / "preconstruction.json", {
            "timeline_playing": timeline.is_playing(), "stage_present": stage is not None,
            "usd_physics_scene_count": scene_count,
            "interpretation": "current_stage_only_not_prior_native_history",
            "safe_for_construction": safe,
        })
        if not safe:
            raise RuntimeError("unsafe preconstruction timeline or physics scene")
        journal.subscription = omni.physx.get_physx_interface().subscribe_physics_on_step_events(
            journal.on_physics, False, 0)

    app = env = None
    failure = None
    try:
        args, app, env = bootstrap(pre_solve_guard=guard, after_launch=after_launch)
        result = collect_reset_witness(
            env, journal, guard, ARCHIVE_REPOSITORY, spec, prepare_vessel_training_profile)
        _write_json(OUTPUT_DIRECTORY / "result.json", result)
    except BaseException as error:
        failure = error
        _write_json(OUTPUT_DIRECTORY / "error.json", {
            "type": type(error).__name__, "message": str(error), "traceback": traceback.format_exc()})
    close_error = None
    if env is not None:
        try:
            env.close()
            _write_json(OUTPUT_DIRECTORY / "environment_close.json", {"closed": True})
        except BaseException as error:
            close_error = error
            _write_json(OUTPUT_DIRECTORY / "environment_close.json", {
                "closed": False, "type": type(error).__name__, "message": str(error)})
    else:
        _write_json(OUTPUT_DIRECTORY / "environment_close.json", {"closed": False, "environment_created": False})
    app_error = None
    if app is not None:
        try:
            app.close()
        except BaseException as error:
            app_error = error
            _write_json(OUTPUT_DIRECTORY / "app_close_error.json", {
                "type": type(error).__name__, "message": str(error)})
    if failure is None and close_error is None and app_error is None and app is not None:
        _write_json(OUTPUT_DIRECTORY / "exit.json", {"clean_app_close": True, "success": True})
        return
    raise RuntimeError("guarded startup worker failed; inspect durable receipts") from (failure or close_error or app_error)


if __name__ == "__main__":
    _main()
