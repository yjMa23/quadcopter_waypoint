#!/usr/bin/env python3
"""Define the prospectively registered Otter development-validation run."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback


BASE_COMMIT = "260ff571e0e432005d9315378414db48f4902358"
PLAN_SHA256 = "5f00099f2050baa1b43a499f06a2f922fb8ac19e725bf6fb4408e9505d6136a3"
CHECKER_SHA256 = "30f7c096cfdc475e5e69348434a928bd4c805c1a40d35566e9973ffb807d681a"
ARCHIVE_REPOSITORY = Path("/home/wlsea1/.devspace/worktrees/quadcopter_waypoint-3cc8ef01/.dual_ai_runtime/service/jobs/job-d06d3ac14e5480fbd25fa6ca95fb97a423a3e51fadc5fbcfbeae6664637991c8/candidate")
MANIFEST_RELATIVE = Path("benchmarks/landing_v2/otter_learning_inputs_v1/validation/manifest.json")
MANIFEST_SHA256 = "4897052a414bfd4d7e08dc94344680ebc38ffff39a181d4d1993cd32d590078e"
U020_PATH = Path("/home/wlsea1/quadcopter_waypoint/outputs/landing_v2/support_load_ppo_v1/fixed/u020.pth")
U020_SHA256 = "1dc03e8b91227b6ab3c5fe60fbe347363e39e8be18b053c881f815bcd8d34b56"
U005_PATH = Path("/home/wlsea1/.devspace/worktrees/quadcopter_waypoint-3cc8ef01/.dual_ai_runtime/service/jobs/job-6ab14b2bb39d6ab0aa7ca9915becb7004168bfc53ed8c831b7a08fb31b5fb752/candidate/outputs/landing_v2/otter_bounded_ppo_v2/fixed/u005.pth")
U005_SHA256 = "c60a0bbb6fe6fa70ec5b5b59f3a61c805a179ac841477b5c4e6f270f4776c70a"
ACTOR_RMS_SHA256 = "70cb20353f6f6d7762c0eda140ca14e027a83a20aa7cec73331f2ff4f3c7a1d7"
OWNER_079_SHA256 = "2e6290a02ce58fb099dbdf56387239ca2921601702d11151ed586d5aa4ad2702"
OWNER_REGISTRATION = Path("/home/wlsea1/.devspace/worktrees/quadcopter_waypoint-3cc8ef01/.dual_ai_runtime/rl_campaign/otter084_owner_registration.json")
U005_MODEL_SHA256 = "685e63c1a217f66133c7544b1b597448b23154554593db3e6151ef92a5dbc568"
METHODS = ("u020", "u005", "rules")
PHASE_LIMITS = {
    "qualification": {"launches": 1, "attempts": 2, "native_solves": 42, "public_calls": 10,
                      "policy_calls": 16, "policy_rows": 32, "outer_deadline_s": 180, "retries": 0},
    "formal": {"native_solves": 36002, "public_calls": 9000, "policy_calls": 6010, "policy_rows": 6050, "outer_deadline_s": 900},
}


def _sha256(path):
    """Return the SHA-256 digest of a file without altering it."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _require_sha256(path, expected):
    """Reject a missing or byte-different registered input and return its path."""
    if not path.is_file() or _sha256(path) != expected:
        raise ValueError(f"registered input hash mismatch: {path}")
    return path


def _error_detail(operation, error):
    """Return stable text identifying a failed operation and its exception."""
    return f"{operation}: {type(error).__name__}: {error!r}"


def build_validation_schedule(manifest):
    """Validate the development split and return its exact qualification/formal slots.

    Args:
        manifest: Parsed validation archive manifest.

    Returns:
        Two ordered slot lists keyed by ``qualification`` and ``formal``.

    Raises:
        TypeError: If the manifest or scenario collection has the wrong type.
        ValueError: If split identity, scenario identities, or fingerprints differ.
    """
    if not isinstance(manifest, dict) or not isinstance(manifest.get("scenarios"), dict):
        raise TypeError("validation manifest and scenarios must be mappings")
    scenarios = manifest["scenarios"]
    expected = {
        f"w{wave}-i{initial}-d{direction:03d}": (wave, initial, direction)
        for wave in (64200, 64201)
        for initial in (62200, 62201)
        for direction in (0, 45, 90)
    }
    if manifest.get("split") != "validation" or set(scenarios) != set(expected):
        raise ValueError("manifest is not the exact development validation split")
    fingerprints = []
    for scenario_id, identity in expected.items():
        scenario = scenarios[scenario_id]
        if not isinstance(scenario, dict):
            raise TypeError("scenario metadata must be a mapping")
        actual = (scenario.get("wave_seed"), scenario.get("initial_state_seed"), scenario.get("direction_deg"))
        fingerprint = scenario.get("scene_fingerprint")
        if actual != identity or not isinstance(fingerprint, str) or len(fingerprint) != 64:
            raise ValueError(f"invalid scenario identity: {scenario_id}")
        try:
            bytes.fromhex(fingerprint)
        except ValueError as error:
            raise ValueError(f"invalid scene fingerprint: {scenario_id}") from error
        fingerprints.append(fingerprint)
    if len(set(fingerprints)) != len(fingerprints):
        raise ValueError("scene fingerprints must be unique")

    formal = []
    for scenario_id, scenario in sorted(scenarios.items()):
        profile = f'vessel_motion_w{scenario["wave_seed"]}_dir{scenario["direction_deg"]:03d}'
        seed = scenario["initial_state_seed"]
        common = dict(scenario_id=scenario_id, profile=profile, seed=seed,
                      scene_fingerprint=scenario["scene_fingerprint"],
                      wave_seed=scenario["wave_seed"], initial_state_seed=seed,
                      direction_deg=scenario["direction_deg"])
        for method in METHODS:
            formal.append(dict(kind="formal", method=method, **common,
                               slot=f"formal/{profile}/{seed}/{method}", max_transitions=250))
    qualification = []
    source = formal[1]
    for startup in ("cold", "warm"):
        slot = dict(source, kind="technical", max_transitions=5, startup=startup)
        slot["slot"] = f'technical/{startup}/{source["profile"]}/{source["seed"]}/u005'
        qualification.append(slot)
    return {"qualification": qualification, "formal": formal}


def archive_bindings(manifest):
    """Validate and return the archive's canonical validation file bindings.

    Args:
        manifest: Parsed validation archive manifest.

    Returns:
        The original canonical-relative-path to SHA-256 mapping.

    Raises:
        TypeError: If the binding schema or a digest has the wrong type.
        ValueError: If a path escapes the validation archive or references conflict.
    """
    if not isinstance(manifest, dict) or not isinstance(manifest.get("bindings"), dict):
        raise TypeError("validation manifest bindings must be a mapping")
    bindings = manifest["bindings"]
    if not bindings:
        raise ValueError("validation manifest bindings are empty")
    for relative, digest in bindings.items():
        if not isinstance(relative, str) or not isinstance(digest, str):
            raise TypeError("archive paths and digests must be strings")
        path = Path(relative)
        if (path.is_absolute() or not path.parts or ".." in path.parts
                or path.as_posix() != relative or len(digest) != 64):
            raise ValueError(f"non-canonical archive binding: {relative}")
        try:
            bytes.fromhex(digest)
        except ValueError as error:
            raise ValueError(f"invalid archive digest: {relative}") from error
        if "validation" not in path.parts:
            raise ValueError(f"binding is outside the validation split: {relative}")

    scenarios = manifest.get("scenarios")
    if not isinstance(scenarios, dict):
        raise TypeError("validation scenarios must be a mapping")
    for scenario in scenarios.values():
        if not isinstance(scenario, dict):
            raise TypeError("scenario metadata must be a mapping")
        for name in ("trajectory", "wave"):
            reference = scenario.get(name)
            if not isinstance(reference, dict) or set(reference) < {"path", "sha256"}:
                raise ValueError(f"malformed scenario {name} binding")
            relative, digest = reference["path"], reference["sha256"]
            if bindings.get(relative) != digest:
                raise ValueError(f"conflicting scenario {name} binding: {relative}")
    for filename in ("source_manifest.json", "numerical_validation.json"):
        if not any(Path(relative).name == filename for relative in bindings):
            raise ValueError(f"missing required archive binding: {filename}")
    return bindings


def validate_archive_inputs():
    """Hash-check qualification inputs before any runtime construction."""
    manifest_path = _require_sha256(ARCHIVE_REPOSITORY / MANIFEST_RELATIVE, MANIFEST_SHA256)
    manifest = json.loads(manifest_path.read_bytes())
    build_validation_schedule(manifest)
    for relative, digest in archive_bindings(manifest).items():
        _require_sha256(ARCHIVE_REPOSITORY / relative, digest)
    _require_sha256(U005_PATH, U005_SHA256)
    return manifest


def validate_owner_registration(output):
    """Validate prospective qualification authority before importing runtime dependencies.

    Args:
        output: Canonical output directory supplied on the worker command line.

    Returns:
        The exact registered runtime contract.

    Raises:
        ValueError: If authority, source identity, invocation, or limits differ.
    """
    registration = json.loads(_require_sha256(
        OWNER_REGISTRATION, os.environ.get("OTTER_QUALIFICATION_REGISTRATION_SHA256", "")).read_bytes())
    source = Path(__file__).resolve()
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=source.parents[2], check=True,
                          capture_output=True, text=True).stdout.strip()
    expected_argv = ["--worker", "--headless", "--device", "cpu", "--num-envs", "1",
                     "--profile", "combined_warm", "--state-source", "sensor_emulated",
                     "--seed", "62200", "--output-dir", str(output)]
    required = {"admission", "candidate_sha", "source_sha256", "manifest_sha256", "owner079_path",
                "owner079_sha256",
                "entrypoint", "cwd", "argv", "output_dir", "interpreter", "phase", "budget",
                "runtime_manifest", "u005_value_rms_sha256", "deadline_unix", "owner_pid"}
    if (type(registration) is not dict or set(registration) != required
            or registration["admission"] != "OWNER_APPROVED"
            or registration["candidate_sha"] != head
            or registration["source_sha256"] != _sha256(source)
            or registration["manifest_sha256"] != MANIFEST_SHA256
            or registration["owner079_sha256"] != OWNER_079_SHA256
            or not Path(registration["owner079_path"]).is_absolute()
            or _sha256(Path(registration["owner079_path"])) != OWNER_079_SHA256
            or registration["entrypoint"] != str(source)
            or registration["cwd"] != str(source.parents[2])
            or registration["argv"] != expected_argv or sys.argv[1:] != expected_argv
            or registration["output_dir"] != str(output)
            or registration["interpreter"] != sys.executable
            or registration["phase"] != "qualification"
            or registration["budget"] != PHASE_LIMITS["qualification"]
            or type(registration["runtime_manifest"]) is not dict
            or type(registration["u005_value_rms_sha256"]) is not str
            or len(registration["u005_value_rms_sha256"]) != 64
            or type(registration["owner_pid"]) is not int
            or registration["owner_pid"] != os.getppid()
            or type(registration["deadline_unix"]) not in (int, float)
            or not time.time() < registration["deadline_unix"] <= time.time() + 180):
        raise ValueError("qualification owner registration differs from actual worker facts")
    try:
        bytes.fromhex(registration["u005_value_rms_sha256"])
    except ValueError as error:
        raise ValueError("qualification value RMS digest is invalid") from error
    if output.exists() or not output.parent.is_dir():
        raise FileExistsError("qualification output must be a new child of an existing directory")
    return registration


def qualification_manifest(manifest, runtime_manifest, slots):
    """Combine frozen runtime facts with archive-bound N1 inputs for existing adapters."""
    combined = dict(runtime_manifest)
    combined.update(manifest)
    combined["schedule"] = {"qualification": slots, "formal": []}
    combined["budget"] = {"attempts": 2, "technical": 2, "transitions": 10, "physical": 42,
                          "formal": 0}
    combined.setdefault("contact_audit_version", 2)
    combined["scenarios"] = json.loads(json.dumps(manifest["scenarios"]))
    for scenario in combined["scenarios"].values():
        scenario["trajectory"]["path"] = str(
            (ARCHIVE_REPOSITORY / scenario["trajectory"]["path"]).resolve())
    return combined


def run_qualification_slots(env, journal, slots, policy, inputs, probe):
    """Run the registered cold then warm five-step qualification probes.

    Args:
        env: The admitted runtime environment.
        journal: Evidence ledger retaining partial consumption on failure.
        slots: The exact qualification slot sequence.
        policy: The single strictly loaded u005 policy.
        inputs: Archive-bound vessel input adapter.
        probe: Existing startup probe callable.

    Returns:
        None after both slots complete.
    """
    if [slot.get("startup") for slot in slots] != ["cold", "warm"]:
        raise ValueError("qualification slots must be ordered cold then warm")
    for spec in slots:
        if spec.get("method") != "u005" or spec.get("max_transitions") != 5:
            raise ValueError("qualification slot differs from the bounded u005 probe")
        journal.begin(spec)
        try:
            probe(env, journal, spec, policy, profile_settings=inputs.options(spec))
        except BaseException:
            raise
        else:
            journal.end()


def get_runtime_components():
    """Defer all established runtime imports until an admitted worker is running."""
    import torch
    from rl_games.algos_torch.models import BaseModelNetwork, ModelA2CContinuousLogStd
    from _runtime import bootstrap, OtterForwardHooks
    from cold_start_recovery_v1 import evaluate_slot, probe, verify_sync
    from native_solve_budget_v1 import create_worker_guard
    from method_value_v1 import load_policy, policy_identity
    from sea_deck_gap_v1 import get_runtime
    from vessel_motion_source_v1 import VesselInputs, VesselLedger, check_vessel_sample
    from quadcopter_waypoint.landing_v2.vessel_deck_table import VesselDeckTable
    from quadcopter_waypoint.landing_v2.cuda_learner_pilot_v1 import (
        OtterForwardBudget, admit_otter_forward)

    return {"bootstrap": bootstrap, "OtterForwardHooks": OtterForwardHooks,
            "evaluate_slot": evaluate_slot, "probe": probe,
            "verify_sync": verify_sync, "create_worker_guard": create_worker_guard,
            "get_runtime": get_runtime, "load_policy": load_policy,
            "VesselInputs": VesselInputs, "VesselLedger": VesselLedger,
            "check_vessel_sample": check_vessel_sample, "VesselDeckTable": VesselDeckTable,
            "policy_identity": policy_identity, "OtterForwardBudget": OtterForwardBudget,
            "admit_otter_forward": admit_otter_forward, "BaseModelNetwork": BaseModelNetwork,
            "ExpectedNetwork": ModelA2CContinuousLogStd.Network, "Tensor": torch.Tensor,
            "torch": torch}


def worker():
    """Run the one externally admitted, guarded N1 qualification and seal its evidence."""
    if os.environ.get("LANDING_V2_WORKER") != "1":
        raise RuntimeError("LANDING_V2_WORKER=1 is required")
    manifest = validate_archive_inputs()
    slots = build_validation_schedule(manifest)["qualification"]
    try:
        output = Path(sys.argv[sys.argv.index("--output-dir") + 1])
    except (ValueError, IndexError) as error:
        raise ValueError("canonical qualification output argument is required") from error
    if not output.is_absolute():
        raise ValueError("qualification output must be absolute")
    registration = validate_owner_registration(output)
    components = get_runtime_components()
    os.mkdir(output, 0o700)
    guard = components["create_worker_guard"](output / "solve_receipts.jsonl", 42)
    app = env = forward_budget = stream = audit_stream = journal = None
    installed_handles = []
    errors = []
    try:
        # The global typed hook is installed before bootstrap can construct a policy model.
        forward_budget = components["OtterForwardBudget"](
            output / "forward_receipts.jsonl", "worker", 16, 32)
        hooks = components["OtterForwardHooks"](
            forward_budget, components["BaseModelNetwork"], components["ExpectedNetwork"],
            components["Tensor"], components["admit_otter_forward"])
        modules = components["torch"].nn.modules.module
        forward_budget.pre_handle = modules.register_module_forward_pre_hook(hooks.reserve)
        installed_handles.append(("pre_hook_remove", forward_budget.pre_handle))
        forward_budget.post_handle = modules.register_module_forward_hook(
            hooks.returned, always_call=True)
        installed_handles.append(("post_hook_remove", forward_budget.post_handle))
        runtime_manifest = qualification_manifest(
            manifest, registration["runtime_manifest"], slots)
        inputs = components["VesselInputs"](runtime_manifest)
        stream = (output / "events.jsonl").open("x", buffering=1)
        audit_stream = (output / "samples.jsonl").open("x", buffering=1)
        journal = components["VesselLedger"](
            stream, audit_stream, {}, runtime_manifest, sample_check=inputs.check)

        def subscribe():
            """Observe completed solves from scene construction through shutdown."""
            from omni.physx import get_physx_interface

            journal.subscription = get_physx_interface().subscribe_physics_on_step_events(
                journal.on_physics, False, 0)

        def add_worker_argument(parser):
            """Add the worker admission flag to the shared runtime parser."""
            parser.add_argument("--worker", action="store_true")

        args, app, env = components["bootstrap"](
            extra=add_worker_argument, pre_solve_guard=guard, after_launch=subscribe)
        task = journal.task = env.unwrapped
        components["verify_sync"](task.cold_start_sync, task.sim.current_time,
                                  task.sim.current_time_step_index, journal.native_ticks)
        journal.record("initialization", sync=task.cold_start_sync,
                       physical_samples=journal.native_ticks,
                       sdk_steps=task.sim.current_time_step_index,
                       sdk_time_s=task.sim.current_time)
        expected, runtime = components["get_runtime"](args, task, runtime_manifest)
        policy_spec = {"path": str(U005_PATH), "sha256": U005_SHA256,
                       "model_and_rms_sha256": U005_MODEL_SHA256,
                       "value_rms_sha256": registration["u005_value_rms_sha256"]}
        load_calls = forward_budget.calls
        load_rows = forward_budget.rows
        policy, identity = components["load_policy"](policy_spec, expected, ACTOR_RMS_SHA256)
        loaded_calls = forward_budget.calls
        loaded_rows = forward_budget.rows
        # SDK configuration can contain historical Path-like values; numeric
        # accounting remains unmodified and is checked separately below.
        normalized_runtime = json.loads(json.dumps(runtime, default=str))
        journal.record("runtime", **normalized_runtime)
        journal.record("policy", method="u005", **identity)
        task.cold_start_audit = journal.audit
        task.envelope_diagnostics = True
        run_qualification_slots(env, journal, slots, policy, inputs, components["probe"])
        if (components["policy_identity"](policy) != identity
                or task.sim.current_time_step_index != journal.native_ticks):
            raise ValueError("policy identity or native solve accounting changed")
        if (journal.counts["attempts"] != 2 or journal.counts["technical"] != 2
                or journal.counts["transitions"] != 10 or journal.counts["physical"] != 42
                or guard.completed != 42 or guard.reserved != 42
                or loaded_calls - load_calls != 1 or loaded_rows - load_rows != 3
                or forward_budget.calls - loaded_calls != 10
                or forward_budget.rows - loaded_rows != 10
                or forward_budget.calls != 11 or forward_budget.rows != 13
                or hooks.reservations):
            raise ValueError("qualification consumption differs from registered limits")
        journal.phase = "shutdown"
        journal.record("qualification_result", status="NOT_PASS", attempts=2,
                       formal="NOT_RUN", counts=dict(journal.counts))
        stream.flush()
        os.fsync(stream.fileno())
        audit_stream.flush()
        os.fsync(audit_stream.fileno())
    except BaseException as error:
        errors.append(("qualification", error, traceback.format_exc()))
    finally:
        if env is not None:
            before_close = journal.native_ticks if journal is not None else None
            try:
                env.close()
            except BaseException as error:
                errors.append(("environment_close", error, traceback.format_exc()))
            else:
                if journal is not None and (journal.native_ticks != before_close
                                            or journal.reset_error):
                    errors.append(("environment_close_accounting", ValueError(
                        "unexpected native solve during environment shutdown"), ""))
        if journal is not None:
            try:
                journal.subscription = None
            except BaseException as error:
                errors.append(("subscription_cleanup", error, traceback.format_exc()))
        for operation, handle in installed_handles:
            try:
                handle.remove()
            except BaseException as error:
                errors.append((operation, error, traceback.format_exc()))
        if journal is not None:
            try:
                journal.record("session_end", status="PENDING_OWNER", attempts=2,
                               formal="NOT_RUN", counts=dict(journal.counts),
                               errors=[_error_detail(operation, error)
                                       for operation, error, _ in errors])
            except BaseException as error:
                errors.append(("session_end_write", error, traceback.format_exc()))
        for stream_name, opened in (("samples", audit_stream), ("events", stream)):
            if opened is not None:
                operations = ((f"{stream_name}_flush", opened.flush),
                              (f"{stream_name}_fsync",
                               lambda opened=opened: os.fsync(opened.fileno())),
                              (f"{stream_name}_close", opened.close))
                for operation_name, operation in operations:
                    try:
                        operation()
                    except BaseException as error:
                        errors.append((operation_name, error, traceback.format_exc()))
    if not errors:
        receipt = {
            "status": "CLOSED_AWAITING_SDK_EXIT", "formal": "NOT_RUN",
            "counts": dict(journal.counts), "native_solves": guard.completed,
            "forward_calls": forward_budget.calls, "forward_rows": forward_budget.rows,
        }
        completion = None
        try:
            completion = (output / "completion.json").open("x")
        except BaseException as error:
            errors.append(("completion_open", error, traceback.format_exc()))
        if completion is not None:
            operations = (("completion_write",
                           lambda: completion.write(json.dumps(receipt, sort_keys=True) + "\n")),
                          ("completion_flush", completion.flush),
                          ("completion_fsync", lambda: os.fsync(completion.fileno())),
                          ("completion_close", completion.close))
            for operation_name, operation in operations:
                try:
                    operation()
                except BaseException as error:
                    errors.append((operation_name, error, traceback.format_exc()))
    if not errors:
        try:
            app.close()
        except BaseException as error:
            errors.append(("app_close", error, traceback.format_exc()))
    if errors:
        details = "; ".join(_error_detail(operation, error)
                            for operation, error, _ in errors)
        raise RuntimeError(
            f"qualification failed; durable evidence retains actual spend; {details}") from errors[0][1]


def main():
    """Reject owner-side execution because registration and launch are external duties."""
    if "--worker" in sys.argv[1:]:
        worker()
        return
    raise SystemExit("FINAL_METHOD: NOT_COMPLETE; external owner registration required")


if __name__ == "__main__":
    main()
