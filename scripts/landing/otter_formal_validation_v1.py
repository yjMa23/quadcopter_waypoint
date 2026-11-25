#!/usr/bin/env python3
"""Run the prospectively registered Otter formal validation worker."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import otter_validation_v1 as accepted


BASE_COMMIT = "fea13785a78f89f92d14ffa8a1c2b93701b7c30a"
PLAN_SHA256 = "cf42015519fa88bd76803a56595cab9560625d098ee8660d9af40739eea9cb1c"
CHECKER_SHA256 = "779c8b89510ccd6485c2657812e3bfe0021118530120c0b338cdd73800d1363e"
QUALIFICATION_SHA256 = "0ccf001650d651eefb7f76703719534ac8b433f34d59ab1f5f37916fc2b2925f"
QUALIFICATION_ENTRY_SHA256 = "bfbe06cd15b13d0944341bb69ee51e3709ca5231164265f671397e928498aa06"
BRIDGE_ROOT = Path("/home/wlsea1/.devspace/worktrees/quadcopter_waypoint-3cc8ef01")
QUALIFICATION_RESULT = BRIDGE_ROOT / ".dual_ai_runtime/rl_campaign/otter085_owner_qualification_result.json"
OWNER_REGISTRATION = BRIDGE_ROOT / ".dual_ai_runtime/rl_campaign/otter086_formal_owner_registration.json"
FORMAL_LIMITS = {"launches": 1, "attempts": 36, "native_solves": 36002,
                 "public_calls": 9000, "policy_calls": 6010, "policy_rows": 6050,
                 "outer_deadline_s": 900, "retries": 0}
U020_MODEL_SHA256 = "b8b1bcd8deac42d72d64605e184316ed3fdb570e497ccca1ce2768df95c9fe77"
U020_VALUE_RMS_SHA256 = "7adab13832579e0e07a1ef9b813acd084b436c8e9a1dca604c64717efeddf640"
U005_VALUE_RMS_SHA256 = "71778e7bfe13d9001fdc01b93c969e0b6882a76a2b4bcdd9d43d8c24cf465d53"


def _sha256(path):
    """Return a file's SHA-256 digest."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _qualification_evidence():
    """Validate and return the sealed 085 native qualification evidence."""
    if _sha256(Path(accepted.__file__).resolve()) != QUALIFICATION_ENTRY_SHA256:
        raise ValueError("accepted qualification entry changed")
    if not QUALIFICATION_RESULT.is_file() or _sha256(QUALIFICATION_RESULT) != QUALIFICATION_SHA256:
        raise ValueError("accepted qualification result changed")
    result = json.loads(QUALIFICATION_RESULT.read_bytes())
    expected_actual = {"physical": 42, "technical": 2, "attempts": 2, "transitions": 10}
    required_receipts = {"events.jsonl", "samples.jsonl", "solve_receipts.jsonl",
                         "forward_receipts.jsonl", "completion.json"}
    if (result.get("status") != "PASS_NATIVE_QUALIFICATION_ONLY"
            or result.get("candidate_sha") != BASE_COMMIT
            or result.get("actual") != expected_actual
            or result.get("launches") != 1 or result.get("remaining_launches") != 0
            or result.get("formal") != "NOT_RUN" or result.get("training") != 0
            or result.get("adam") != 0 or result.get("heldout") != 0
            or result.get("policy_calls") != 11 or result.get("policy_rows") != 13
            or set(result.get("raw_sha256", {})) != required_receipts
            or not all(isinstance(v, str) and len(v) == 64
                       for v in result.get("raw_sha256", {}).values())):
        raise ValueError("085 qualification evidence is incomplete")
    return result


def validate_formal_registration(output):
    """Validate external formal authority against the actual worker invocation."""
    qualification = _qualification_evidence()
    expected_digest = os.environ.get("OTTER_FORMAL_REGISTRATION_SHA256", "")
    if not OWNER_REGISTRATION.is_file() or _sha256(OWNER_REGISTRATION) != expected_digest:
        raise ValueError("formal owner registration hash mismatch")
    registration = json.loads(OWNER_REGISTRATION.read_bytes())
    source = Path(__file__).resolve()
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=source.parents[2], check=True,
                          capture_output=True, text=True).stdout.strip()
    argv = ["--worker", "--headless", "--device", "cpu", "--num-envs", "1",
            "--profile", "combined_warm", "--state-source", "sensor_emulated",
            "--seed", "62200", "--output-dir", str(output)]
    required = {"admission", "phase", "candidate_sha", "source_sha256", "manifest_sha256",
                "qualification_sha256", "entrypoint", "cwd", "argv", "output_dir",
                "interpreter", "owner_pid", "deadline_unix", "budget", "runtime_manifest"}
    now = time.time()
    if (type(registration) is not dict or set(registration) != required
            or registration["admission"] != "OWNER_APPROVED" or registration["phase"] != "formal"
            or registration["candidate_sha"] != head or head != BASE_COMMIT
            or registration["source_sha256"] != _sha256(source)
            or registration["manifest_sha256"] != accepted.MANIFEST_SHA256
            or registration["qualification_sha256"] != QUALIFICATION_SHA256
            or qualification["candidate_sha"] != head
            or registration["entrypoint"] != str(source)
            or registration["cwd"] != str(source.parents[2])
            or registration["argv"] != argv or sys.argv[1:] != argv
            or registration["output_dir"] != str(output)
            or registration["interpreter"] != sys.executable
            or type(registration["owner_pid"]) is not int
            or registration["owner_pid"] != os.getppid()
            or type(registration["deadline_unix"]) not in (int, float)
            or not now < registration["deadline_unix"] <= now + FORMAL_LIMITS["outer_deadline_s"]
            or registration["budget"] != FORMAL_LIMITS
            or type(registration["runtime_manifest"]) is not dict):
        raise ValueError("formal owner registration differs from actual worker facts")
    if (output.exists() or not output.is_absolute() or not output.parent.is_dir()
            or output.resolve() != output or output.parent.resolve() != output.parent):
        raise FileExistsError("formal output must be a new canonical child")
    return registration


def formal_manifest(manifest, runtime_manifest, slots):
    """Adapt accepted archive facts to the exact formal ledger budget."""
    combined = accepted.qualification_manifest(manifest, runtime_manifest, [])
    combined["schedule"] = {"qualification": [], "formal": slots}
    combined["budget"] = {"attempts": 36, "formal": 36, "technical": 0,
                          "transitions": 9000, "physical": 36002}
    return combined


def run_formal_slots(env, journal, slots, policies, inputs, evaluate_slot, output):
    """Run the exact formal schedule with explicit evaluator-policy dispatch."""
    expected = accepted.build_validation_schedule(inputs.manifest)["formal"]
    if slots != expected or len(slots) != 36:
        raise ValueError("formal slots differ from the archive schedule")
    if set(policies) != {"u020", "u005", "rules"} or policies["rules"] != "rules":
        raise ValueError("formal policies differ from the registered methods")
    task = env.unwrapped
    if task.planner.descent_decoupled is not False:
        raise ValueError("formal planner must retain coupled descent")
    for spec in slots:
        if task.planner.descent_decoupled is not False:
            raise ValueError("formal planner changed before a slot")
        journal.begin(spec)
        try:
            evaluate_slot(env, journal, spec, policies["u020"], output,
                          evaluator_policy=policies[spec["method"]],
                          profile_settings=inputs.options(spec))
        except BaseException:
            raise
        else:
            if task.planner.descent_decoupled is not False:
                raise ValueError("formal planner changed during a slot")
            journal.end()


def worker():
    """Run one externally admitted formal evaluation and seal provisional evidence."""
    if os.environ.get("LANDING_V2_WORKER") != "1":
        raise RuntimeError("LANDING_V2_WORKER=1 is required")
    manifest = accepted.validate_archive_inputs()
    slots = accepted.build_validation_schedule(manifest)["formal"]
    try:
        output = Path(sys.argv[sys.argv.index("--output-dir") + 1])
    except (ValueError, IndexError) as error:
        raise ValueError("canonical formal output argument is required") from error
    registration = validate_formal_registration(output)
    components = accepted.get_runtime_components()
    os.mkdir(output, 0o700)
    guard = components["create_worker_guard"](output / "solve_receipts.jsonl", 36002)
    app = env = stream = audit_stream = journal = forward_budget = hooks = None
    installed_handles = []
    errors = []
    try:
        forward_budget = components["OtterForwardBudget"](
            output / "forward_receipts.jsonl", "worker", 6010, 6050)
        hooks = components["OtterForwardHooks"](
            forward_budget, components["BaseModelNetwork"], components["ExpectedNetwork"],
            components["Tensor"], components["admit_otter_forward"])
        modules = components["torch"].nn.modules.module
        forward_budget.pre_handle = modules.register_module_forward_pre_hook(hooks.reserve)
        installed_handles.append(("pre_hook_remove", forward_budget.pre_handle))
        forward_budget.post_handle = modules.register_module_forward_hook(hooks.returned, always_call=True)
        installed_handles.append(("post_hook_remove", forward_budget.post_handle))
        runtime_manifest = formal_manifest(manifest, registration["runtime_manifest"], slots)
        inputs = components["VesselInputs"](runtime_manifest)
        stream = (output / "events.jsonl").open("x", buffering=1)
        audit_stream = (output / "samples.jsonl").open("x", buffering=1)
        journal = components["VesselLedger"](
            stream, audit_stream, {}, runtime_manifest, sample_check=inputs.check)

        def subscribe():
            """Subscribe the ledger before any native solve can occur."""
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
        specs = {
            "u020": {"path": str(accepted.U020_PATH), "sha256": accepted.U020_SHA256,
                     "model_and_rms_sha256": U020_MODEL_SHA256,
                     "value_rms_sha256": U020_VALUE_RMS_SHA256},
            "u005": {"path": str(accepted.U005_PATH), "sha256": accepted.U005_SHA256,
                     "model_and_rms_sha256": accepted.U005_MODEL_SHA256,
                     "value_rms_sha256": U005_VALUE_RMS_SHA256},
        }
        policies = {"rules": "rules"}
        identities = {}
        for method in ("u020", "u005"):
            before = (forward_budget.calls, forward_budget.rows)
            policies[method], identities[method] = components["load_policy"](
                specs[method], expected, accepted.ACTOR_RMS_SHA256)
            if (forward_budget.calls - before[0], forward_budget.rows - before[1]) != (1, 3):
                raise ValueError("strict policy loader consumption changed")
            journal.record("policy", method=method, **identities[method])
        journal.record("runtime", **json.loads(json.dumps(runtime, default=str)))
        task.cold_start_audit = journal.audit
        task.envelope_diagnostics = True
        run_formal_slots(env, journal, slots, policies, inputs, components["evaluate_slot"], output)
        if (any(components["policy_identity"](policies[m]) != identities[m]
                for m in ("u020", "u005")) or hooks.reservations
                or task.planner.descent_decoupled is not False
                or task.sim.current_time_step_index != journal.native_ticks
                or journal.counts["attempts"] != 36 or journal.counts["formal"] != 36
                or journal.counts["technical"] != 0 or journal.counts["transitions"] != 9000
                or journal.counts["physical"] != 36002
                or guard.completed != 36002 or guard.reserved != 36002
                or forward_budget.calls != 6002 or forward_budget.rows != 6006):
            raise ValueError("formal consumption differs from registered limits")
        journal.phase = "shutdown"
        journal.record("formal_result", status="NOT_PASS", counts=dict(journal.counts))
        for opened in (stream, audit_stream):
            opened.flush(); os.fsync(opened.fileno())
    except BaseException as error:
        errors.append(("formal", error, traceback.format_exc()))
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
        for operation, handle in installed_handles:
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
        receipt = {"status": "CLOSED_AWAITING_SDK_EXIT", "formal": "NOT_PASS",
                   "counts": dict(journal.counts), "native_solves": guard.completed,
                   "forward_calls": forward_budget.calls, "forward_rows": forward_budget.rows}
        completion = None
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
        raise RuntimeError(f"formal evaluation failed; durable evidence retains actual spend; {detail}") from errors[0][1]


def main():
    """Run only the exact registered worker invocation."""
    if "--worker" in sys.argv[1:]:
        worker()
        return
    raise SystemExit("FINAL_METHOD: NOT_COMPLETE; external owner registration required")


if __name__ == "__main__":
    main()
