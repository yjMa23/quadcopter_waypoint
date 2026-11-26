#!/usr/bin/env python3
"""Run the registered, development-only Otter V4 paired validation."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import otter_formal_validation_v1 as formal
import otter_validation_v1 as accepted


DEVELOPMENT_CANDIDATE_SHA = "075c629a3eedad0fecfe22857f4a0bdb1c5ef66a"
TRAINING_CANDIDATE_SHA = "4cd0a892bff520961aab56f9ec2bfc575e1bcc51"
BRIDGE_ROOT = Path("/home/wlsea1/.devspace/worktrees/quadcopter_waypoint-3cc8ef01")
QUALIFICATION_RESULT = BRIDGE_ROOT / ".dual_ai_runtime/rl_campaign/otter085_owner_qualification_result.json"
QUALIFICATION_SHA256 = "0ccf001650d651eefb7f76703719534ac8b433f34d59ab1f5f37916fc2b2925f"
DEVELOPMENT_RESULT = BRIDGE_ROOT / ".dual_ai_runtime/rl_campaign/otter087_owner_development_result.json"
DEVELOPMENT_RESULT_SHA256 = "3bc4a1fa0eb71db53cfd7c9127b66e2364b2b02b3bda7daf25f10455ed204a1c"
DEVELOPMENT_EVENTS_SHA256 = "6c67a7c7eb6d2c2e09eaadcbafff10f47efd839f41bcbbd13e3201a97f187416"
TRAINING_RESULT = BRIDGE_ROOT / ".dual_ai_runtime/rl_campaign/otter095_owner_training_result.json"
TRAINING_RESULT_SHA256 = "1f1b1eac91fb91d728c5534a3c18b2b2e3cf9d36671b1d7d69d2547c97e86704"
OWNER_REGISTRATION = BRIDGE_ROOT / ".dual_ai_runtime/rl_campaign/otter096_owner_registration.json"
V4_PATH = Path("/home/wlsea1/.devspace/worktrees/quadcopter_waypoint-3cc8ef01/.dual_ai_runtime/service/jobs/job-1b0491caa61dc9104543c4fb75192a4914b5f6d8f1889507ac4fb4b495337060/candidate/outputs/landing_v2/otter_bounded_ppo_v4/fixed/u080.pth")
V4_SHA256 = "0773f06319ec9732e7c80e0c962c5221bea81526ff068334b15b139b9ae2035d"
U080_MODEL_SHA256 = "839c57b4a42939cc2290863313278f2a8714d261501819337a0b342ee0104ed2"
U080_VALUE_RMS_SHA256 = "9194bf5b937b8e2578250a2271361d904b285ff568eb5b19ea040c1dc1a43ef2"
V4_LIMITS = {"launches": 1, "attempts": 12, "native_solves": 12002,
                   "public_calls": 3000, "policy_calls": 3001, "policy_rows": 3003,
                   "outer_deadline_s": 600, "retries": 0}


def _sha256(path):
    """Return the SHA-256 digest for ``path``."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_v4_schedule(manifest):
    """Return exact paired development slots with the coupled default unchanged.

    Args:
        manifest: The validated development manifest.

    Returns:
        Twelve copied u020 specifications with unique diagnostic slot names.
    """
    slots = []
    for source in accepted.build_validation_schedule(manifest)["formal"]:
        if source["method"] != "u020":
            continue
        spec = dict(source)
        spec["slot"] = source["slot"].rsplit("/", 1)[0] + "/v4_u080"
        spec["method"] = "v4_u080"
        slots.append(spec)
    if len(slots) != 12 or len({slot["slot"] for slot in slots}) != 12:
        raise ValueError("V4 development validation schedule is not the exact twelve u020 scenes")
    return slots


def run_v4_slots(env, journal, slots, policy, inputs, evaluate_slot, output,
                       baseline_fingerprints):
    """Evaluate each paired scene once while preserving coupled descent.

    Args:
        env: Admitted single-environment runtime.
        journal: Active evidence ledger.
        slots: Exact V4 development validation schedule.
        policy: Frozen V4 u080 policy used as both parent and evaluator policy.
        inputs: Archive-bound input adapter.
        evaluate_slot: Audited slot evaluator.
        output: Exclusive evidence directory.
        baseline_fingerprints: Scenario-to-realized-fingerprint mapping from run 087.
    """
    expected = build_v4_schedule(inputs.manifest)
    scenario_ids = [spec["scenario_id"] for spec in expected]
    if slots != expected or len(set(scenario_ids)) != 12:
        raise ValueError("V4 development validation slots differ from the archive schedule")
    if (type(baseline_fingerprints) is not dict
            or set(baseline_fingerprints) != set(scenario_ids)
            or any(not isinstance(value, str) or len(value) != 64
                   for value in baseline_fingerprints.values())):
        raise ValueError("087 realized fingerprints are incomplete")
    planner = env.unwrapped.planner
    for spec in slots:
        if planner.descent_decoupled is not False:
            raise ValueError("planner must start every slot in the coupled default")
        journal.begin(spec)
        journal.record("v4_method", slot=spec["slot"], method=spec["method"],
                       descent_decoupled=False)
        try:
            # V4 is paired against the sealed scenes without changing the coupled default.
            evaluate_slot(env, journal, spec, policy, output, evaluator_policy=policy,
                          profile_settings=inputs.options(spec))
            if planner.descent_decoupled is not False:
                raise ValueError("evaluator changed the admitted V4 development validation branch")
            initial = getattr(journal, "initial", None)
            if (not isinstance(initial, dict)
                    or initial.get("fingerprint") != baseline_fingerprints[spec["scenario_id"]]):
                raise ValueError("realized scene differs from its sealed 087 pair")
        except BaseException:
            raise
        journal.end()


def validate_v4_totals(journal, guard, forward_budget, hooks, records, slots):
    """Reject incomplete, reordered, or over-budget V4 development validation evidence.

    Args:
        journal: Completed evidence ledger.
        guard: Native-solve reservation guard.
        forward_budget: Model call and row counter.
        hooks: Forward-hook state holder.
        records: Per-slot audited evaluator records.
        slots: Exact ordered V4 development validation schedule.
    """
    if len(records) != 12 or len(slots) != 12 or hooks.reservations:
        raise ValueError("V4 development validation evidence is incomplete")
    seen = set()
    transitions = 0
    for record, spec in zip(records, slots):
        count = record.get("transitions")
        if (record.get("slot") != spec["slot"] or record.get("method") != "v4_u080"
                or spec.get("method") != "v4_u080" or record["slot"] in seen
                or type(count) is not int or not 1 <= count <= spec["max_transitions"]
                or record.get("forward_calls") != count
                or record.get("forward_rows") != count):
            raise ValueError("V4 development validation record differs from its scheduled slot")
        seen.add(record["slot"])
        transitions += count
    physical = 2 + 4 * transitions
    counts = journal.counts
    if (counts["attempts"] != 12 or counts["formal"] != 12 or counts["technical"] != 0
            or counts["transitions"] != transitions or counts["physical"] != physical
            or transitions > V4_LIMITS["public_calls"]
            or physical > V4_LIMITS["native_solves"]
            or guard.reserved != physical or guard.completed != physical
            or (hasattr(journal, "native_ticks") and journal.native_ticks != physical)
            or forward_budget.calls != 1 + transitions
            or forward_budget.rows != 3 + transitions
            or forward_budget.calls > V4_LIMITS["policy_calls"]
            or forward_budget.rows > V4_LIMITS["policy_rows"]):
        raise ValueError("V4 development validation aggregate accounting is inconsistent")


def _development_evidence(events_path):
    """Validate sealed 087 evidence and extract its twelve realized u020 scenes."""
    if (_sha256(DEVELOPMENT_RESULT) != DEVELOPMENT_RESULT_SHA256
            or _sha256(QUALIFICATION_RESULT) != QUALIFICATION_SHA256
            or not events_path.is_file() or _sha256(events_path) != DEVELOPMENT_EVENTS_SHA256):
        raise ValueError("sealed prerequisite evidence changed")
    result = json.loads(DEVELOPMENT_RESULT.read_bytes())
    if (result.get("status") != "PASS_DEVELOPMENT_EVIDENCE_ONLY_SEALED"
            or result.get("candidate_sha") != DEVELOPMENT_CANDIDATE_SHA
            or result.get("actual", {}).get("attempts") != 36
            or result.get("actual", {}).get("training") != 0
            or result.get("actual", {}).get("adam") != 0
            or result.get("actual", {}).get("heldout") != 0
            or result.get("independent", {}).get("raw_sha256", {}).get("events.jsonl")
            != DEVELOPMENT_EVENTS_SHA256):
        raise ValueError("087 result is not the sealed development evidence")
    pairs = {}
    for line in events_path.read_text().splitlines():
        event = json.loads(line)
        if event.get("event") != "initial":
            continue
        slot = event.get("slot", "")
        if slot.rsplit("/", 1)[-1] != "u020":
            continue
        scenario = event.get("scenario_id")
        fingerprint = event.get("fingerprint")
        if scenario in pairs or not isinstance(scenario, str) or not isinstance(fingerprint, str):
            raise ValueError("087 u020 initial evidence is ambiguous")
        pairs[scenario] = fingerprint
    if len(pairs) != 12:
        raise ValueError("087 events do not contain twelve u020 initial scenes")
    return pairs


def _training_evidence():
    """Validate the sealed 095 result and its exact V4 checkpoint binding."""
    if (not TRAINING_RESULT.is_file() or _sha256(TRAINING_RESULT) != TRAINING_RESULT_SHA256
            or not V4_PATH.is_file() or _sha256(V4_PATH) != V4_SHA256):
        raise ValueError("sealed 095 training evidence changed")
    result = json.loads(TRAINING_RESULT.read_bytes())
    actual = result.get("actual", {})
    checkpoint = result.get("candidate_checkpoint", {})
    if (result.get("status") != "SEALED_PASS_OTTER_V4_80_UPDATE_TECHNICAL_ONLY"
            or result.get("candidate_sha") != TRAINING_CANDIDATE_SHA
            or actual.get("starts") != 1 or actual.get("updates") != 80
            or actual.get("training_episodes") != 326
            or actual.get("success") != 37 or actual.get("deadline") != 273
            or actual.get("fatal") != 16 or actual.get("evaluation") != 0
            or actual.get("heldout") != 0
            or checkpoint.get("relative")
            != "outputs/landing_v2/otter_bounded_ppo_v4/fixed/u080.pth"
            or checkpoint.get("sha256") != V4_SHA256
            or checkpoint.get("model_sha256") != U080_MODEL_SHA256
            or result.get("research_promotion") is not False
            or result.get("formal") != "NOT_RUN"):
        raise ValueError("095 result is not the sealed V4 technical training evidence")


def validate_v4_registration(output):
    """Validate fresh external authority and return its runtime contract and pairs."""
    expected_digest = os.environ.get("OTTER_V4_DEVELOPMENT_REGISTRATION_SHA256", "")
    if not OWNER_REGISTRATION.is_file() or _sha256(OWNER_REGISTRATION) != expected_digest:
        raise ValueError("V4 development validation owner registration hash mismatch")
    registration = json.loads(OWNER_REGISTRATION.read_bytes())
    source = Path(__file__).resolve()
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=source.parents[2], check=True,
                          capture_output=True, text=True).stdout.strip()
    argv = ["--worker", "--headless", "--device", "cpu", "--num-envs", "1",
            "--profile", "combined_warm", "--state-source", "sensor_emulated",
            "--seed", "62200", "--output-dir", str(output)]
    required = {"admission", "phase", "candidate_sha", "source_sha256", "manifest_sha256",
                "qualification_sha256", "development_result_sha256", "development_events",
                "development_events_sha256", "entrypoint", "cwd", "argv", "output_dir",
                "training_result_sha256", "v4_checkpoint_sha256", "v4_model_sha256",
                "v4_value_rms_sha256", "interpreter", "owner_pid", "deadline_unix", "budget",
                "runtime_manifest"}
    now = time.time()
    if (type(registration) is not dict or set(registration) != required
            or registration["admission"] != "OWNER_APPROVED"
            or registration["phase"] != "v4_development_validation"
            or registration["candidate_sha"] != head
            or registration["source_sha256"] != _sha256(source)
            or registration["manifest_sha256"] != accepted.MANIFEST_SHA256
            or registration["qualification_sha256"] != QUALIFICATION_SHA256
            or registration["development_result_sha256"] != DEVELOPMENT_RESULT_SHA256
            or registration["development_events_sha256"] != DEVELOPMENT_EVENTS_SHA256
            or registration["training_result_sha256"] != TRAINING_RESULT_SHA256
            or registration["v4_checkpoint_sha256"] != V4_SHA256
            or registration["v4_model_sha256"] != U080_MODEL_SHA256
            or registration["v4_value_rms_sha256"] != U080_VALUE_RMS_SHA256
            or registration["entrypoint"] != str(source)
            or registration["cwd"] != str(source.parents[2])
            or registration["argv"] != argv or sys.argv[1:] != argv
            or registration["output_dir"] != str(output)
            or registration["interpreter"] != sys.executable
            or registration["owner_pid"] != os.getppid()
            or registration["budget"] != V4_LIMITS
            or type(registration["runtime_manifest"]) is not dict
            or type(registration["deadline_unix"]) not in (int, float)
            or not now < registration["deadline_unix"] <= now + 600):
        raise ValueError("V4 development validation registration differs from actual worker facts")
    events_path = Path(registration["development_events"])
    if (not events_path.is_absolute() or output.exists() or not output.is_absolute()
            or output.resolve() != output or not output.parent.is_dir()):
        raise FileExistsError("V4 development validation paths must be canonical and output must be new")
    # Bind the owner request to the sealed training result and checkpoint before importing runtime.
    _training_evidence()
    return registration, _development_evidence(events_path)


def _v4_manifest(manifest, runtime_manifest, slots):
    """Adapt frozen development inputs to the exact V4 development validation ledger budget."""
    combined = accepted.qualification_manifest(manifest, runtime_manifest, [])
    combined["schedule"] = {"qualification": [], "formal": slots}
    combined["budget"] = {"attempts": 12, "formal": 12, "technical": 0,
                          "transitions": 3000, "physical": 12002}
    return combined


def worker():
    """Run one admitted V4 development validation and durably retain provisional evidence."""
    if os.environ.get("LANDING_V2_WORKER") != "1":
        raise RuntimeError("LANDING_V2_WORKER=1 is required")
    manifest = accepted.validate_archive_inputs()
    slots = build_v4_schedule(manifest)
    try:
        output = Path(sys.argv[sys.argv.index("--output-dir") + 1])
    except (ValueError, IndexError) as error:
        raise ValueError("canonical V4 development validation output argument is required") from error
    registration, baseline_fingerprints = validate_v4_registration(output)
    components = accepted.get_runtime_components()
    os.mkdir(output, 0o700)
    guard = components["create_worker_guard"](output / "solve_receipts.jsonl", 12002)
    app = env = stream = audit_stream = journal = forward_budget = hooks = None
    handles = []
    errors = []
    try:
        forward_budget = components["OtterForwardBudget"](
            output / "forward_receipts.jsonl", "worker", 3001, 3003)
        hooks = components["OtterForwardHooks"](
            forward_budget, components["BaseModelNetwork"], components["ExpectedNetwork"],
            components["Tensor"], components["admit_otter_forward"])
        modules = components["torch"].nn.modules.module
        forward_budget.pre_handle = modules.register_module_forward_pre_hook(hooks.reserve)
        handles.append(("pre_hook_remove", forward_budget.pre_handle))
        forward_budget.post_handle = modules.register_module_forward_hook(hooks.returned, always_call=True)
        handles.append(("post_hook_remove", forward_budget.post_handle))
        runtime_manifest = _v4_manifest(manifest, registration["runtime_manifest"], slots)
        inputs = components["VesselInputs"](runtime_manifest)
        stream = (output / "events.jsonl").open("x", buffering=1)
        audit_stream = (output / "samples.jsonl").open("x", buffering=1)
        journal = components["VesselLedger"](stream, audit_stream, {}, runtime_manifest,
                                             sample_check=inputs.check)

        def subscribe():
            """Subscribe evidence accounting before the first native solve."""
            from omni.physx import get_physx_interface
            journal.subscription = get_physx_interface().subscribe_physics_on_step_events(
                journal.on_physics, False, 0)

        def add_worker_argument(parser):
            """Add the externally registered worker flag."""
            parser.add_argument("--worker", action="store_true")

        args, app, env = components["bootstrap"](
            extra=add_worker_argument, pre_solve_guard=guard, after_launch=subscribe)
        task = journal.task = env.unwrapped
        components["verify_sync"](task.cold_start_sync, task.sim.current_time,
                                  task.sim.current_time_step_index, journal.native_ticks)
        expected, runtime = components["get_runtime"](args, task, runtime_manifest)
        before = (forward_budget.calls, forward_budget.rows)
        policy, identity = components["load_policy"](
            {"path": str(V4_PATH), "sha256": V4_SHA256,
             "model_and_rms_sha256": U080_MODEL_SHA256,
             "value_rms_sha256": U080_VALUE_RMS_SHA256},
            expected, accepted.ACTOR_RMS_SHA256)
        if (forward_budget.calls - before[0], forward_budget.rows - before[1]) != (1, 3):
            raise ValueError("strict u020 loader consumption changed")
        journal.record("policy", method="v4_u080", **identity)
        journal.record("runtime", **json.loads(json.dumps(runtime, default=str)))
        task.cold_start_audit = journal.audit
        task.envelope_diagnostics = True
        records = []
        audited = formal.make_audited_evaluator(
            components["evaluate_slot"], {"v4_u080": policy}, {"v4_u080": identity},
            forward_budget, hooks, components["policy_identity"], records)
        run_v4_slots(env, journal, slots, policy, inputs, audited, output,
                           baseline_fingerprints)
        validate_v4_totals(journal, guard, forward_budget, hooks, records, slots)
        if (components["policy_identity"](policy) != identity or hooks.reservations
                or task.planner.descent_decoupled is not False
                or task.sim.current_time_step_index != journal.native_ticks):
            raise ValueError("V4 development validation consumption differs from registered limits")
        journal.phase = "shutdown"
        journal.record("V4 development validation_result", status="NOT_PASS", counts=dict(journal.counts))
        for opened in (stream, audit_stream):
            opened.flush(); os.fsync(opened.fileno())
    except BaseException as error:
        errors.append(("V4 development validation", error, traceback.format_exc()))
    finally:
        if env is not None:
            before_close = journal.native_ticks if journal is not None else None
            try:
                env.close()
            except BaseException as error:
                errors.append(("environment_close", error, traceback.format_exc()))
            else:
                if journal is not None and (journal.native_ticks != before_close or journal.reset_error):
                    errors.append(("environment_close_accounting", ValueError(
                        "unexpected native solve during environment shutdown"), ""))
        if journal is not None:
            try:
                journal.subscription = None
            except BaseException as error:
                errors.append(("subscription_cleanup", error, traceback.format_exc()))
        for operation, handle in handles:
            try:
                handle.remove()
            except BaseException as error:
                errors.append((operation, error, traceback.format_exc()))
        if journal is not None:
            try:
                journal.record("session_end", status="PENDING_OWNER", counts=dict(journal.counts),
                               errors=[accepted._error_detail(op, err) for op, err, _ in errors])
            except BaseException as error:
                errors.append(("session_end_write", error, traceback.format_exc()))
        for name, opened in (("samples", audit_stream), ("events", stream)):
            if opened is not None:
                for operation, action in ((f"{name}_flush", opened.flush),
                                          (f"{name}_fsync", lambda opened=opened: os.fsync(opened.fileno())),
                                          (f"{name}_close", opened.close)):
                    try:
                        action()
                    except BaseException as error:
                        errors.append((operation, error, traceback.format_exc()))
    if not errors:
        receipt = {"status": "CLOSED_AWAITING_SDK_EXIT", "V4 development validation": "NOT_PASS",
                   "counts": dict(journal.counts), "native_solves": guard.completed,
                   "forward_calls": forward_budget.calls, "forward_rows": forward_budget.rows}
        try:
            completion = (output / "completion.json").open("x")
            completion.write(json.dumps(receipt, sort_keys=True) + "\n")
            completion.flush(); os.fsync(completion.fileno()); completion.close()
        except BaseException as error:
            errors.append(("completion", error, traceback.format_exc()))
    if not errors:
        try:
            app.close()
        except BaseException as error:
            errors.append(("app_close", error, traceback.format_exc()))
    if errors:
        detail = "; ".join(accepted._error_detail(op, err) for op, err, _ in errors)
        raise RuntimeError(f"V4 development validation failed; durable evidence retains actual spend; {detail}") from errors[0][1]


def main():
    """Permit only the exact externally registered worker invocation."""
    if "--worker" in sys.argv[1:]:
        worker()
        return
    raise SystemExit("FINAL_METHOD: NOT_COMPLETE; external owner registration required")


if __name__ == "__main__":
    main()
