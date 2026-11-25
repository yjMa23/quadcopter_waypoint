#!/usr/bin/env python3
"""Collect one prospective native indexed-reset causal witness."""

from dataclasses import is_dataclass, replace
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import traceback
import types

from otter_guarded_archive_startup_v1 import (
    ARCHIVE_REPOSITORY,
    MANIFEST_RELATIVE,
    MANIFEST_SHA256,
    PROFILE,
    _json_value,
    _write_json,
    collect_reset_witness,
)


OUTPUT_DIRECTORY = Path(
    "/home/wlsea1/.devspace/worktrees/quadcopter_waypoint-3cc8ef01/.dual_ai_runtime/rl_campaign/"
    "native_otter063_indexed_owner"
)
SELECTED_ROWS = [15, 1]


def install_capture(provider, sink):
    """Wrap provider.update to tag and observe real installs, returning an exact restore callback.

    The original update is called once per invocation. Only packet metadata is replaced; tensor
    payloads, timestamps, validity, and sampling masks remain owned by the real provider path.
    """
    original = provider.update
    serial = 0

    def captured_update(_provider, packet, now, *, on_install=None):
        """Tag one ordinary packet and compose the observer with the caller's callback."""
        nonlocal serial
        if packet is not None:
            if packet.audit_source is not None:
                raise ValueError("ordinary N16 packet already has an audit source")
            serial += 1
            packet = replace(packet, audit_source=(-63, 0, serial, 0))

        def observe(installed, fresh):
            """Record the actual provider-owned installed packet before normal delegation."""
            sink(installed, fresh)
            if on_install is not None:
                on_install(installed, fresh)

        # A ``None`` input can still install an older packet whose arrival time has elapsed.
        return original(packet, now, on_install=observe)

    provider.update = types.MethodType(captured_update, provider)
    restored = False

    def restore():
        """Restore the exact bound update method captured at installation time."""
        nonlocal restored
        if not restored:
            provider.update = original
            restored = True

    return restore


def _policy_rows(observation):
    """Return and validate finite 16 by 39 policy rows without importing Torch."""
    value = observation.get("policy") if isinstance(observation, dict) else observation
    rows = _json_value(value)
    valid = (
        isinstance(rows, list) and len(rows) == 16
        and all(isinstance(row, list) and len(row) == 39 for row in rows)
        and all(type(item) in (int, float) and not isinstance(item, bool)
                and math.isfinite(item) for row in rows for item in row)
    )
    if not valid:
        raise ValueError("policy observations are not finite 16x39 rows")
    return rows


def _vector(value, name, *, boolean=False):
    """Validate one JSON-friendly 16-row result vector."""
    items = _json_value(value)
    if not isinstance(items, list) or len(items) != 16:
        raise ValueError(f"{name} is not a 16-row vector")
    if boolean:
        if any(type(item) is not bool for item in items):
            raise ValueError(f"{name} is not boolean")
    elif any(type(item) not in (int, float) or isinstance(item, bool)
             or not math.isfinite(item) for item in items):
        raise ValueError(f"{name} is not finite numeric data")
    return items


def _journal_error(error):
    """Return a strict-JSON journal error record, or ``None`` when no error occurred."""
    if error is None:
        return None
    return {"type": type(error).__name__, "message": str(error)}


def _counters(task, journal, guard):
    """Read the independently maintained SDK, task, journal, and guard counters."""
    return (task.sim.current_time_step_index, task._sim_step_counter,
            journal.native_solves, guard.reserved, guard.completed)


def _require_counters(task, journal, guard, expected):
    """Fail closed unless all actual solve counters equal the phase boundary."""
    if _counters(task, journal, guard) != expected:
        raise RuntimeError("native solve counters differ from registered sequence")


def _capture_and_write(phase, observation, capture, write_phase):
    """Validate observations and durably hand one phase receipt to the caller."""
    _policy_rows(observation)
    try:
        evidence = capture(phase, observation)
    except Exception:
        captured = capture.captured_evidence
        if captured is not None and captured[0] == phase:
            write_phase(phase, captured[1])
        raise
    write_phase(phase, evidence)


def execute_sequence(env, journal, guard, zero_actions, capture, write_phase):
    """Execute exactly step, unsorted indexed reset, step after an existing full reset.

    Args:
        env: Real or injected environment exposing ``step`` and ``reset``.
        journal: Independent native journal with begin/end step hooks.
        guard: Native solve reservation guard.
        zero_actions: One reusable 16 by 4 action object.
        capture: Callback receiving ``(phase, actual_observation)``.
        write_phase: Durable writer receiving ``(phase, evidence)``.

    Returns:
        The actual observation returned by the second public step.
    """
    task = env.unwrapped
    _require_counters(task, journal, guard, (2, 0, 2, 2, 2))
    _capture_and_write("full_reset", task._get_observations(), capture, write_phase)

    def public_step(expected):
        """Journal and validate one four-solve public environment step."""
        before = journal.begin_step(task)
        returned = env.step(zero_actions)
        if not isinstance(returned, (list, tuple)) or len(returned) != 5:
            raise ValueError("env.step did not return the Gym five-tuple")
        observation, reward, terminated, truncated, _info = returned
        journal.end_step(task, before, True)
        _policy_rows(observation)
        _vector(reward, "reward")
        term = _vector(terminated, "termination", boolean=True)
        trunc = _vector(truncated, "truncation", boolean=True)
        if any(term) or any(trunc):
            raise RuntimeError("unexpected termination or truncation")
        _require_counters(task, journal, guard, expected)
        return observation

    observation = public_step((6, 4, 6, 6, 6))
    _capture_and_write("step1", observation, capture, write_phase)
    reset_result = env.reset(options={"env_ids": [15, 1]})
    if not isinstance(reset_result, (list, tuple)) or len(reset_result) != 2:
        raise ValueError("indexed reset did not return observation and info")
    observation = reset_result[0]
    _require_counters(task, journal, guard, (6, 4, 6, 6, 6))
    _capture_and_write("indexed_reset", observation, capture, write_phase)
    observation = public_step((10, 8, 10, 10, 10))
    _capture_and_write("step2", observation, capture, write_phase)
    if journal.public_step_calls != 2:
        raise RuntimeError("public step count differs from two")
    return observation


def _native_value(value):
    """Convert actual tensors and diagnostic dataclasses into owned strict-JSON values."""
    if is_dataclass(value):
        value = vars(value)
    if hasattr(value, "detach") and callable(value.detach):
        value = value.detach().cpu().tolist()
    if isinstance(value, dict):
        return {str(key): _native_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_native_value(item) for item in value]
    return _json_value(value)


def _packet_value(packet):
    """Record an actual packet's timestamps, provenance, masks, and numeric payload."""
    return _native_value({
        "audit_source": packet.audit_source,
        "sample_time_s": packet.sample_time_s,
        "arrival_time_s": packet.arrival_time_s,
        "body": packet.body,
        "deck": packet.deck,
        "imu_acc_w": packet.imu_acc_w,
        "predicted_acc_w": packet.predicted_acc_w,
        "valid": packet.valid,
        "sampled": packet.sampled,
    })


def _row(value, index):
    """Extract one environment row recursively from a JSON-owned state tree."""
    if isinstance(value, dict):
        return {key: _row(item, index) for key, item in value.items()}
    if isinstance(value, list):
        return value[index]
    raise TypeError("indexed state is neither a mapping nor row sequence")


def _close_values(actual, expected, tolerance, name):
    """Require equal JSON trees, allowing a finite absolute numeric tolerance."""
    if isinstance(actual, dict) and isinstance(expected, dict) and actual.keys() == expected.keys():
        for key in actual:
            _close_values(actual[key], expected[key], tolerance, f"{name}.{key}")
        return
    if isinstance(actual, list) and isinstance(expected, list) and len(actual) == len(expected):
        for index, (left, right) in enumerate(zip(actual, expected)):
            _close_values(left, right, tolerance, f"{name}[{index}]")
        return
    numeric = (type(actual) in (int, float) and type(expected) in (int, float))
    if (numeric and math.isfinite(actual) and math.isfinite(expected)
            and abs(actual - expected) <= tolerance):
        return
    if not numeric and actual == expected:
        return
    raise RuntimeError(f"indexed reset changed {name}")


def _close_pose(actual, expected, tolerance, name):
    """Compare xyz and xyzw poses while treating opposite quaternion signs as identical."""
    if len(actual) != 7 or len(expected) != 7:
        raise RuntimeError(f"{name} is not a seven-component pose")
    _close_values(actual[:3], expected[:3], tolerance, f"{name}.position")
    direct = max(abs(actual[i] - expected[i]) for i in range(3, 7))
    negated = max(abs(actual[i] + expected[i]) for i in range(3, 7))
    if min(direct, negated) > tolerance:
        raise RuntimeError(f"indexed reset changed {name}.quaternion")


def _provider_pose_xyzw(state, index):
    """Convert one provider ENU pose from scalar-first q_w to PhysX xyzw ordering."""
    position = _row(state["p_w"], index)
    quaternion = _row(state["q_w"], index)
    return position + quaternion[1:] + quaternion[:1]


def _rotate_wxyz(quaternion, vector):
    """Rotate a three-vector by one scalar-first unit quaternion.

    Args:
        quaternion: Quaternion in provider ``wxyz`` ordering.
        vector: Three-vector expressed in the quaternion's local frame.

    Returns:
        The vector expressed in the world frame.
    """
    w, x, y, z = quaternion
    vx, vy, vz = vector
    # Expanded q*v*q^-1 avoids importing Torch while retaining the provider convention.
    tx, ty, tz = (2.0 * (y * vz - z * vy),
                  2.0 * (z * vx - x * vz),
                  2.0 * (x * vy - y * vx))
    return [vx + w * tx + y * tz - z * ty,
            vy + w * ty + z * tx - x * tz,
            vz + w * tz + x * ty - y * tx]


def _deck_sample_from_com(pose_xyzw, twist_w):
    """Convert a deck COM pose/twist to the provider's local +2 cm z sample point.

    Args:
        pose_xyzw: Raw PhysX COM position and quaternion in ``xyzw`` ordering.
        twist_w: Raw world linear and angular velocities.

    Returns:
        A ``(pose, twist)`` pair at the provider reference point.
    """
    quaternion_wxyz = pose_xyzw[6:7] + pose_xyzw[3:6]
    offset = _rotate_wxyz(quaternion_wxyz, [0.0, 0.0, 0.02])
    omega = twist_w[3:6]
    omega_cross_offset = [omega[1] * offset[2] - omega[2] * offset[1],
                          omega[2] * offset[0] - omega[0] * offset[2],
                          omega[0] * offset[1] - omega[1] * offset[0]]
    pose = [pose_xyzw[i] + offset[i] for i in range(3)] + pose_xyzw[3:]
    twist = [twist_w[i] + omega_cross_offset[i] for i in range(3)] + omega
    return pose, twist


def _validate_indexed_reset(before, after):
    """Fail closed unless an indexed reset changes only rows 15 and 1 as contracted."""
    untouched = [index for index in range(16) if index not in SELECTED_ROWS]
    exact_fields = ("driver_clock", "sample_count", "episode_length_buf", "memory")
    cache_fields = ("body", "deck", "stamp", "contact_flag", "load_reliable", "residual")
    for index in untouched:
        for field in exact_fields:
            _close_values(_row(after[field], index), _row(before[field], index), 0.0,
                          f"untouched[{index}].{field}")
        for field in cache_fields:
            _close_values(_row(after["provider"][field], index),
                          _row(before["provider"][field], index), 0.0,
                          f"untouched[{index}].provider.{field}")
        _close_values(_row(after["debug_state"]["episode_index"], index),
                      _row(before["debug_state"]["episode_index"], index), 0.0,
                      f"untouched[{index}].episode_index")
        _close_values(_row(after["raw_observation"], index),
                      _row(before["raw_observation"], index), 1e-5,
                      f"untouched[{index}].raw_observation")
        for field in ("body_pose_xyzw", "deck_pose_xyzw"):
            _close_pose(_row(after[field], index), _row(before[field], index), 1e-5,
                        f"untouched[{index}].{field}")
        for field in ("body_twist_w", "deck_twist_w"):
            _close_values(_row(after[field], index), _row(before[field], index), 2e-4,
                          f"untouched[{index}].{field}")

    for index in SELECTED_ROWS:
        if _row(after["driver_clock"], index) != 0:
            raise RuntimeError(f"selected row {index} clock was not reset")
        before_episode = _row(before["debug_state"]["episode_index"], index)
        after_episode = _row(after["debug_state"]["episode_index"], index)
        if after_episode != before_episode + 1:
            raise RuntimeError(f"selected row {index} episode index did not increment once")
        # The reset sensor packet must describe the native state actually written to PhysX.
        body = after["provider"]["body"]
        deck = after["provider"]["deck"]
        _close_pose(_row(after["body_pose_xyzw"], index),
                    _provider_pose_xyzw(body, index),
                    1e-5, f"selected[{index}].body_pose")
        _close_values(_row(after["body_twist_w"], index),
                      _row(body["v_w"], index) + _row(body["omega_w"], index), 2e-4,
                      f"selected[{index}].body_twist")
        deck_pose, deck_twist = _deck_sample_from_com(
            _row(after["deck_pose_xyzw"], index),
            _row(after["deck_twist_w"], index))
        _close_pose(deck_pose,
                    _provider_pose_xyzw(deck, index), 1e-5,
                    f"selected[{index}].deck_pose")
        _close_values(deck_twist,
                      _row(deck["v_w"], index) + _row(deck["omega_w"], index), 2e-4,
                      f"selected[{index}].deck_twist")


def _phase_capture(task, installed):
    """Create a no-simulation-advance capture callback over actual task/provider state."""
    provider = task.provider
    old_selected_tags = set()
    indexed_install_offset = None
    step1_state = None

    def capture(phase, observation):
        """Snapshot native bodies, provider cache/queue, clocks, memory, and raw observation."""
        nonlocal indexed_install_offset, step1_state
        # Clear the handoff first so failures while reading actual APIs cannot reuse an old receipt.
        capture.captured_evidence = None
        robot = task.robot.root_physx_view
        deck = task.deck.root_physx_view
        pending = [_packet_value(packet) for packet in provider.pending]
        evidence = _native_value({
            "phase": phase,
            "selected_rows_unsorted": SELECTED_ROWS,
            "debug_state": task.get_debug_state(),
            "terrain_origins": task.terrain.env_origins,
            "provider": {
                "body": provider.body, "deck": provider.deck,
                "stamp": provider.stamp, "contact_flag": provider.contact_flag,
                "load_reliable": provider.load_reliable, "residual": provider.residual,
                "pending": pending,
            },
            "estimate": task.estimate,
            "driver_clock": task.driver.clock,
            "sample_count": task.sample_count,
            "episode_length_buf": task.episode_length_buf,
            "memory": task.memory,
            "raw_observation": observation,
            "body_pose_xyzw": robot.get_root_transforms(),
            "body_twist_w": robot.get_root_velocities(),
            "deck_pose_xyzw": deck.get_transforms(),
            "deck_twist_w": deck.get_velocities(),
            "installed": list(installed),
        })
        # Validation can fail below, but this actual snapshot must remain durably auditable.
        capture.captured_evidence = (phase, evidence)
        if phase == "step1":
            for packet in pending:
                valid = packet["valid"]
                if valid[15] or valid[1]:
                    old_selected_tags.add(tuple(packet["audit_source"]))
            if not old_selected_tags:
                raise RuntimeError("no genuine delayed selected-row packet exists before reset")
            # This is the boundary immediately before the public indexed reset call.
            indexed_install_offset = len(installed)
            step1_state = evidence
        elif phase == "indexed_reset":
            if step1_state is None:
                raise RuntimeError("missing pre-indexed-reset state")
            fenced_tags = set()
            for packet in pending:
                tag = tuple(packet["audit_source"])
                if tag in old_selected_tags:
                    fenced_tags.add(tag)
                    if (packet["valid"][15] or packet["valid"][1]
                            or packet["sampled"][15] or packet["sampled"][1]):
                        raise RuntimeError("indexed reset did not fence an old selected packet")
            for event in installed[indexed_install_offset:]:
                packet = event["packet"]
                fresh = event["fresh"]
                tag = tuple(packet["audit_source"])
                if tag in old_selected_tags:
                    fenced_tags.add(tag)
                    if (packet["valid"][15] or packet["valid"][1]
                            or packet["sampled"][15] or packet["sampled"][1]
                            or fresh[15] or fresh[1]):
                        raise RuntimeError("reset callback retained an old selected mask")
            if fenced_tags != old_selected_tags:
                raise RuntimeError("indexed reset lost an original delayed packet")
            _validate_indexed_reset(step1_state, evidence)
        elif phase == "step2":
            if indexed_install_offset is None:
                raise RuntimeError("missing indexed-reset provenance boundary")
            arrived_tags = set()
            for event in installed[indexed_install_offset:]:
                packet = event["packet"]
                fresh = event["fresh"]
                tag = tuple(packet["audit_source"])
                if tag in old_selected_tags:
                    arrived_tags.add(tag)
                    if (packet["valid"][15] or packet["valid"][1]
                            or packet["sampled"][15] or packet["sampled"][1]
                            or fresh[15] or fresh[1]):
                        raise RuntimeError("an old selected packet crossed the reset fence")
            if arrived_tags != old_selected_tags:
                raise RuntimeError("not every delayed selected packet produced an old-tag callback")
        return evidence

    capture.captured_evidence = None
    return capture


def _validated_worker_inputs():
    """Validate canonical invocation and fixed archive before any Kit import or output write."""
    if os.environ.get("LANDING_V2_WORKER") != "1":
        raise RuntimeError("LANDING_V2_WORKER=1 is required")
    expected = [
        "--headless", "--device", "cpu", "--num-envs", "16", "--profile",
        "combined_warm", "--state-source", "sensor_emulated", "--seed", "42",
        "--output-dir", str(OUTPUT_DIRECTORY),
    ]
    if sys.argv[1:] != expected:
        raise ValueError("worker argv differs from canonical 062 arguments")
    if not OUTPUT_DIRECTORY.parent.is_dir():
        raise FileNotFoundError("fixed output parent does not exist")
    os.mkdir(OUTPUT_DIRECTORY, 0o700)
    raw = (ARCHIVE_REPOSITORY / MANIFEST_RELATIVE).read_bytes()
    if hashlib.sha256(raw).hexdigest() != MANIFEST_SHA256:
        raise ValueError("archive train manifest hash mismatch")
    manifest = json.loads(raw)
    scenarios = manifest.get("scenarios")
    ids = sorted(scenarios) if isinstance(scenarios, dict) else []
    if (manifest.get("split") != "train" or manifest.get("profile") != PROFILE
            or len(ids) != 48 or len(set(ids)) != 48):
        raise ValueError("archive is not the fixed training split")
    return {"profile": PROFILE, "manifest_path": MANIFEST_RELATIVE.as_posix(),
            "manifest_sha256": MANIFEST_SHA256, "scenario_ids": ids[:16],
            "archive_repository": str(ARCHIVE_REPOSITORY)}


def _registration_receipt():
    """Describe the prospective owner run without claiming native admission."""
    return {
        "native_admission": "NOT_GRANTED", "FINAL_METHOD": "NOT_COMPLETE",
        "prospective_contract": {"launches": 1, "environments": 16,
                                 "native_solves_max": 10, "environment_samples_max": 160,
                                 "public_steps": 2, "retries": 0,
                                 "wall_time_including_cleanup_s": 180,
                                 "forwards": 0, "optimizer_steps": 0,
                                 "training_calls": 0, "evaluation_calls": 0},
    }


def _main():
    """Run the single guarded witness and persist receipts before possibly non-returning close."""
    spec = _validated_worker_inputs()
    _write_json(OUTPUT_DIRECTORY / "registration.json", _registration_receipt())
    from native_solve_budget_v1 import create_worker_guard
    from _runtime import bootstrap
    from quadcopter_waypoint.landing_v2.cuda_learner_pilot_v1 import PhysicsJournal
    from quadcopter_waypoint.landing_v2.vessel_training_v1 import prepare_vessel_training_profile
    import torch

    guard = create_worker_guard(OUTPUT_DIRECTORY / "solve_receipts.jsonl", 10)
    journal = PhysicsJournal(OUTPUT_DIRECTORY / "native_physics.jsonl")

    def after_launch():
        """Require an empty stopped stage and independently subscribe the physics journal."""
        import omni.physx
        import omni.timeline
        import omni.usd
        from pxr import UsdPhysics
        timeline = omni.timeline.get_timeline_interface()
        stage = omni.usd.get_context().get_stage()
        scenes = 0 if stage is None else sum(bool(p.IsA(UsdPhysics.Scene)) for p in stage.Traverse())
        safe = not timeline.is_playing() and scenes == 0
        _write_json(OUTPUT_DIRECTORY / "preconstruction.json", {
            "timeline_playing": timeline.is_playing(), "usd_physics_scene_count": scenes,
            "safe_for_construction": safe})
        if not safe:
            raise RuntimeError("unsafe preconstruction state")
        journal.subscription = omni.physx.get_physx_interface().subscribe_physics_on_step_events(
            journal.on_physics, False, 0)

    app = env = restore = None
    failure = finalize_error = close_error = app_close_error = None
    installed = []
    try:
        _args, app, env = bootstrap(pre_solve_guard=guard, after_launch=after_launch)
        reset = collect_reset_witness(
            env, journal, guard, ARCHIVE_REPOSITORY, spec, prepare_vessel_training_profile)
        _write_json(OUTPUT_DIRECTORY / "reset_witness.json", reset)
        task = env.unwrapped

        def observe(packet, fresh):
            """Retain actual installed packet payload and fresh mask through the second step."""
            installed.append({"packet": _packet_value(packet), "fresh": _native_value(fresh)})

        restore = install_capture(task.provider, observe)
        capture = _phase_capture(task, installed)

        def write_phase(phase, evidence):
            """Persist each phase exclusively before the sequence may continue."""
            _write_json(OUTPUT_DIRECTORY / f"phase_{phase}.json", evidence)

        actions = torch.zeros((16, 4), device=task.device)
        execute_sequence(env, journal, guard, actions, capture, write_phase)
        _write_json(OUTPUT_DIRECTORY / "result.json", {
            "success": True, "native_admission": "NOT_GRANTED",
            "FINAL_METHOD": "NOT_COMPLETE", "final_counters": _counters(task, journal, guard)})
    except BaseException as error:
        failure = error
        _write_json(OUTPUT_DIRECTORY / "error.json", {
            "type": type(error).__name__, "message": str(error),
            "traceback": traceback.format_exc()})
    _write_json(OUTPUT_DIRECTORY / "close_intent.json", {
        "app_created": app is not None, "result_error": failure is not None,
        "journal_finalize_pending": True, "environment_close_pending": env is not None})
    try:
        task = env.unwrapped if env is not None else None
        journal.finalize(task, error=_journal_error(failure))
    except BaseException as error:
        finalize_error = error
        _write_json(OUTPUT_DIRECTORY / "journal_finalize_error.json", {
            "type": type(error).__name__, "message": str(error)})
    if env is not None:
        try:
            env.close()
            _write_json(OUTPUT_DIRECTORY / "environment_close.json", {"closed": True})
        except BaseException as error:
            close_error = error
            _write_json(OUTPUT_DIRECTORY / "environment_close.json", {
                "closed": False, "type": type(error).__name__, "message": str(error)})
    else:
        _write_json(OUTPUT_DIRECTORY / "environment_close.json", {
            "closed": False, "environment_created": False})
    if app is not None:
        try:
            app.close()
            _write_json(OUTPUT_DIRECTORY / "app_close_returned.json", {"returned": True})
        except BaseException as error:
            app_close_error = error
            _write_json(OUTPUT_DIRECTORY / "app_close_error.json", {
                "type": type(error).__name__, "message": str(error)})
    if restore is not None:
        restore()
    final_error = failure or finalize_error or close_error or app_close_error
    if final_error is not None:
        raise RuntimeError("indexed reset witness failed; inspect durable receipts") from final_error


if __name__ == "__main__":
    _main()
