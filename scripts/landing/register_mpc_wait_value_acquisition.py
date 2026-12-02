#!/usr/bin/env python3
"""Register and supervise the first bounded non-scoring Otter acquisition."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[2]
SCENE = "w64210-i62210-d090"
INPUT_SHA256 = "bb21e1e4fc456e3095dfc1add133e201a7f0fe2317dc0a48be8ea0c4179900f6"
MODEL_SHA256 = "5382b6acfd291212b8e075e86caf9f07c9b5f513bc8960ef17805771ee2e82bc"
BUDGET = {"native_solves": 998, "command_steps": 996, "solver_calls": 199,
          "batch_native_solves": 998, "batch_command_steps": 996,
          "batch_solver_calls": 199, "batch_starts": 1}
DESCRIPTION = {"scene": SCENE, "budget": BUDGET, "max_wall_seconds": 540,
               "ab_branches": 0, "training_updates": 0, "scoring": False,
               "mode": "APPROACH_ACQUISITION_V1"}
MODE = "APPROACH_ACQUISITION_V1"
TERMINAL_MODE = "TERMINAL_CONTROLLER_DIAGNOSTIC_V1"
TERMINAL_APPROVAL = "APPROVE_TERMINAL_CONTROLLER_DIAGNOSTIC_64210"
TERMINAL_BUDGET = {"native_solves": 1002, "command_steps": 1000, "solver_calls": 200,
                   "batch_native_solves": 1002, "batch_command_steps": 1000,
                   "batch_solver_calls": 200, "batch_starts": 1}
RUN_SPECS = {
    64211: {"role": "CALIBRATION", "scene": "w64211-i62210-d090",
            "relative_trajectory": "calibration/trajectory_64211_dir090.npz",
            "approval": "APPROVE_APPROACH_HOLD_CALIBRATION"},
    64212: {"role": "INDEPENDENT_VALIDATION", "scene": "w64212-i62210-d090",
            "relative_trajectory": "independent_validation/trajectory_64212_dir090.npz",
            "approval": "APPROVE_APPROACH_HOLD_VALIDATION"},
    64213: {"role": "INDEPENDENT_VALIDATION", "scene": "w64213-i62210-d090",
            "relative_trajectory": "independent_validation/trajectory_64213_dir090.npz",
            "approval": "APPROVE_APPROACH_HOLD_VALIDATION"},
}
RUNTIME_FILES = (
    "scripts/landing/_runtime.py",
    "scripts/landing/mpc_wait_value_qualification_owner.py",
    "scripts/landing/mpc_wait_value_approach.py",
    "scripts/landing/native_solve_budget_v1.py",
    "scripts/landing/mpc_wait_value_adapter.py",
    "scripts/landing/otter_validation_v1.py",
    "scripts/rl_games/_isaaclab_launcher.py",
    "docs/landing_v2/mpc_wait_value_m1/adapter/model_profile.json",
    "source/quadcopter_waypoint/quadcopter_waypoint/landing_v2/mpc_wait_value/isaac_bridge.py",
)
NATIVE_SONAMES = (
    "libacados_ocp_solver_terminal_landing.so",
    "libacados.so",
    "libhpipm.so",
    "libblasfeo.so",
)


def digest(path: Path) -> str:
    """Return the SHA-256 identity of an existing file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_exclusive(path: Path, value: dict) -> None:
    """Create and fsync one JSON authority or outcome record without replacement."""
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def canonical_existing(path: Path, *, directory: bool) -> Path:
    """Require an absolute, canonical, existing file or directory path."""
    if not path.is_absolute() or path.resolve(strict=True) != path:
        raise ValueError(f"path is not absolute and canonical: {path}")
    if directory != path.is_dir():
        raise ValueError(f"path has the wrong type: {path}")
    return path


def native_libraries(solver: Path) -> list[Path]:
    """Return the four exact, distinct native solver libraries reported by ldd."""
    output = subprocess.check_output(["ldd", str(solver)], text=True)
    if "not found" in output:
        raise ValueError("solver has unresolved native libraries")
    libraries = {}
    for line in output.splitlines():
        if "=>" not in line:
            continue
        soname = line.split("=>", 1)[0].strip()
        if not any(name in soname for name in ("libacados", "libhpipm", "libblasfeo")):
            continue
        if soname not in NATIVE_SONAMES or soname in libraries:
            raise ValueError(f"unexpected or duplicate native solver library: {soname}")
        path = Path(line.split("=>", 1)[1].split()[0])
        libraries[soname] = canonical_existing(path, directory=False)
    if set(libraries) != set(NATIVE_SONAMES):
        raise ValueError("solver did not load the exact four native solver libraries")
    return [libraries[name] for name in NATIVE_SONAMES]


def candidate_job_id() -> str:
    """Return the source job identity encoded by the verified candidate root path."""
    if ROOT.name != "candidate" or re.fullmatch(r"job-[0-9a-f]{64}", ROOT.parent.name) is None:
        raise ValueError("candidate root does not identify a source job")
    return ROOT.parent.name


def preflight(campaign: Path, interpreter: str, wave: int = 64210) -> dict:
    """Validate all immutable inputs and return facts without creating run data."""
    campaign = canonical_existing(campaign, directory=True)
    python = Path(interpreter)
    if not python.is_absolute() or not python.exists() or interpreter != sys.executable:
        raise ValueError("Isaac interpreter must be the invoking sys.executable string")
    if Path.cwd().resolve() != ROOT.resolve():
        raise ValueError("supervisor must run from the candidate root")
    status = subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, text=True)
    if status:
        raise ValueError("candidate tracked tree is dirty")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if re.fullmatch(r"[0-9a-f]{40}", head) is None:
        raise ValueError("candidate HEAD is invalid")

    inputs = canonical_existing(campaign / "observed_acquisition_inputs_20261202", directory=True)
    manifest_path = canonical_existing(inputs / "manifest.json", directory=False)
    if digest(manifest_path) != INPUT_SHA256:
        raise ValueError("observed input manifest hash differs")
    manifest = json.loads(manifest_path.read_bytes())
    if len(manifest.get("files_sha256", {})) != 9:
        raise ValueError("observed input manifest must bind exactly nine files")
    files = {str(manifest_path): INPUT_SHA256}
    for relative, expected in manifest["files_sha256"].items():
        artifact = canonical_existing(inputs / relative, directory=False)
        if digest(artifact) != expected:
            raise ValueError(f"observed input hash differs: {relative}")
        files[str(artifact)] = expected
    source_manifest = canonical_existing(
        ROOT / manifest["source"]["manifest_path"], directory=False)
    if digest(source_manifest) != manifest["source"]["manifest_sha256"]:
        raise ValueError("frozen source identity differs")

    prior_path = canonical_existing(campaign / "native_feedback_02/registration.json", directory=False)
    prior = json.loads(prior_path.read_bytes())
    solver = canonical_existing(
        campaign / "toolchain_recovery/matched-build/cmake/isaac_observed_nmpc",
        directory=False)
    libraries = native_libraries(solver)
    for artifact in (solver, *libraries):
        expected = prior.get("files", {}).get(str(artifact))
        if expected is None or digest(artifact) != expected:
            raise ValueError(f"native toolchain identity differs: {artifact}")
        files[str(artifact)] = expected
    for relative in RUNTIME_FILES:
        artifact = canonical_existing(ROOT / relative, directory=False)
        files[str(artifact)] = digest(artifact)
    files[str(source_manifest)] = digest(source_manifest)
    model = canonical_existing(ROOT / "docs/landing_v2/mpc_wait_value_m1/adapter/model_profile.json",
                               directory=False)
    if digest(model) != MODEL_SHA256:
        raise ValueError("frozen model identity differs")
    relative_trajectory = ("calibration/trajectory_64210_dir090.npz" if wave == 64210
                           else RUN_SPECS[wave]["relative_trajectory"])
    trajectory = canonical_existing(inputs / relative_trajectory,
                                    directory=False)
    template = canonical_existing(inputs / "initial_template_62210.json", directory=False)
    return {"campaign": campaign, "candidate_sha": head, "files": files,
            "input_manifest": manifest_path, "source_manifest": source_manifest,
            "model": model, "solver": solver, "libraries": libraries,
            "trajectory": trajectory, "template": template, "wave": wave}


def registration(facts: dict, owner: Path, interpreter: str) -> dict:
    """Build the sole calibration registration from independently verified facts."""
    registration_path = owner / "registration.json"
    output = owner / "run"
    argv = ["--registration", str(registration_path), "--output-dir", str(output),
            "--headless", "--device", "cpu", "--num-envs", "1", "--profile",
            "otter_source_v1", "--state-source", "sensor_emulated", "--seed", "62210",
            "--video"]
    trajectory = str(facts["trajectory"])
    from mpc_wait_value_approach import SETTINGS
    approach_file = str((ROOT / "scripts/landing/mpc_wait_value_approach.py").resolve())
    wave = facts.get("wave", 64210)
    spec = ({"role": "FIRST_ACQUISITION", "scene": SCENE,
             "approval": "APPROVE_OBSERVED_ACQUISITION"} if wave == 64210 else RUN_SPECS[wave])
    scene = spec["scene"]
    value = {
        "approval": spec["approval"], "scene": scene,
        "scenario_id": scene, "run_id": owner.name, "job_id": candidate_job_id(),
        "scoring": False, "argv": argv,
        "owner_pid": os.getpid(), "interpreter": interpreter,
        "deadline_unix": time.time() + 540, "output_dir": str(output),
        "trajectory": trajectory, "initial_template": str(facts["template"]),
        "model": str(facts["model"]), "executable": str(facts["solver"]),
        "source_manifest": str(facts["source_manifest"]),
        "input_manifest": str(facts["input_manifest"]),
        "libraries": [str(path) for path in facts["libraries"]],
        "mode": MODE, "approach_file": approach_file,
        "approach_settings": dict(SETTINGS),
        "files": facts["files"], "budget": dict(BUDGET),
        "table_config": {"easy": False, "scenario_id": scene,
                         "target_xy_m": [0.04, -0.03],
                         "initial_state_seed": 62210,
                         "registered_table": {"path": trajectory,
                                              "sha256": facts["files"][trajectory]}},
        "batch_id": ("otter089-model-approach-acquisition-v1" if wave == 64210
                     else f"otter089-model-approach-{wave}-v1"),
        "registration_id": f"{scene}-approach-v1",
        "batch_ledger": str(owner / "batch_ledger.jsonl"),
        "candidate_sha": facts["candidate_sha"], "controller_sha256": digest(Path(__file__)),
        "input_manifest_sha256": INPUT_SHA256, "max_wall_seconds": 540,
        "ab_branches": 0, "training_updates": 0,
    }
    # The already sealed 64210 registration has a legacy schema; role is a new-wave field.
    if wave != 64210:
        value["acquisition_role"] = spec["role"]
    return value


def terminal_registration(facts: dict, owner: Path, interpreter: str) -> dict:
    """Build the distinct prospective 64210-only non-scoring diagnostic authority."""
    if facts.get("wave") != 64210:
        raise ValueError("terminal diagnostic is restricted to calibration wave 64210")
    value = registration(facts, owner, interpreter)
    value["files"] = dict(value["files"])
    identities = {
        "diagnostic_file": "scripts/landing/mpc_wait_value_terminal_diagnostic.py",
        "supervisor_file": "source/quadcopter_waypoint/quadcopter_waypoint/landing_v2/supervisor.py",
        "evaluator_file": "source/quadcopter_waypoint/quadcopter_waypoint/landing_v2/evaluator.py",
    }
    for field, relative in identities.items():
        artifact = canonical_existing(ROOT / relative, directory=False)
        value["files"][str(artifact)] = digest(artifact)
        value[field] = str(artifact)
    value.update(
        approval=TERMINAL_APPROVAL, mode=TERMINAL_MODE,
        run_id="native_terminal_diagnostic_64210_01",
        registration_id=f"{SCENE}-terminal-diagnostic-v1",
        batch_id="otter089-terminal-controller-diagnostic-64210-v1",
        budget=dict(TERMINAL_BUDGET), native_admission=False,
        output_dir=str(owner / "terminal_diagnostic"),
        batch_ledger=str(owner / "terminal_diagnostic_batch_ledger.jsonl"))
    value["argv"][value["argv"].index(str(owner / "registration.json"))] = str(
        owner / "terminal_diagnostic_registration.json")
    value["argv"][value["argv"].index(str(owner / "run"))] = value["output_dir"]
    return value


def terminal_owner_command(facts: dict, owner: Path, interpreter: str) -> dict:
    """Return the authorized supervisor command without writing or launching anything."""
    value = terminal_registration(facts, owner, interpreter)
    registration_path = owner / "terminal_diagnostic_registration.json"
    command = [interpreter, "-B", str(Path(__file__).resolve()),
               "--campaign", str(facts["campaign"]), "--isaac-python", interpreter,
               "--wave", "64210", "--terminal-diagnostic-run", "--owner-authorized",
               "--run-approval", TERMINAL_APPROVAL]
    return {"registration_path": str(registration_path), "registration": value,
            "command": command, "read_only": True, "native_started": False}


def successful(owner: Path, returncode: int, registration_value: dict) -> bool:
    """Require consistent exit, exact raw counts, and validated video evidence."""
    run = Path(registration_value["output_dir"])
    completion_path, video_path = run / "completion.json", run / "video_manifest.json"
    if returncode != 0 or not completion_path.is_file() or not video_path.is_file():
        return False
    completion = json.loads(completion_path.read_bytes())
    video = json.loads(video_path.read_bytes())
    if registration_value.get("mode") == TERMINAL_MODE:
        exact = (completion.get("status") in {"DEADLINE", "PROXY_EVALUATOR_SUCCESS"}
                 and completion.get("native_completed", 0) <= TERMINAL_BUDGET["native_solves"]
                 and completion.get("command_completed", 0) <= TERMINAL_BUDGET["command_steps"]
                 and completion.get("solver_completed", 0) <= TERMINAL_BUDGET["solver_calls"]
                 and completion.get("handoff_tick") is not None
                 and completion.get("qualification") is False
                 and completion.get("scoring") is False)
    else:
        exact = (completion.get("status") == "ACQUISITION_COMPLETE"
                 and completion.get("native_completed") == BUDGET["native_solves"]
                 and completion.get("command_completed") == BUDGET["command_steps"]
                 and completion.get("solver_completed") == 0
                 and completion.get("solver_reserved") == 0
                 and completion.get("approach_calls") == BUDGET["solver_calls"])
    media = (video.get("scenario_id") == registration_value["scene"]
             and video.get("transfer_status") == "LOCAL_MP4_PENDING_TRANSFER"
             and video.get("codec") == "H.264" and video.get("fps") == 20
             and video.get("resolution") == "1280x720"
             and isinstance(video.get("sha256"), str) and video.get("byte_size", 0) > 0)
    if registration_value.get("mode") == TERMINAL_MODE:
        media &= video.get("recording_or_replay_type") == "native_terminal_controller_diagnostic"
    mp4 = Path(video.get("original_mp4_path", ""))
    return bool(exact and media and mp4.is_file() and digest(mp4) == video["sha256"])


def supervise(facts: dict, interpreter: str, *, terminal: bool = False) -> int:
    """Create one exclusive run root, launch once, and durably settle its outcome."""
    wave = facts.get("wave", 64210)
    owner_name = ("native_terminal_diagnostic_64210_01" if terminal else
                  "observed_model_approach_acquisition_01" if wave == 64210 else
                  f"observed_approach_hold_{wave}_01")
    owner = facts["campaign"] / owner_name
    owner.mkdir(mode=0o700)
    value = (terminal_registration(facts, owner, interpreter) if terminal
             else registration(facts, owner, interpreter))
    registration_path = owner / ("terminal_diagnostic_registration.json" if terminal
                                 else "registration.json")
    write_exclusive(registration_path, value)
    # Reserve the only start before Popen so a crash cannot make a second launch admissible.
    write_exclusive(owner / "launch_ledger.json",
                    {"batch_starts": 1, "scene": value.get("scene", SCENE)})
    environment = dict(os.environ, LANDING_V2_WORKER="1", PYTHONDONTWRITEBYTECODE="1",
                       PYTHONUNBUFFERED="1",
                       MPC089_ACQUISITION_REGISTRATION_SHA256=digest(registration_path))
    command = [interpreter, "-B", str(ROOT / "scripts/landing/mpc_wait_value_qualification_owner.py"),
               *value["argv"]]
    started = time.time()
    timed_out = False
    with (owner / "stdout.log").open("xb") as stdout, (owner / "stderr.log").open("xb") as stderr:
        worker = subprocess.Popen(command, cwd=ROOT, env=environment, start_new_session=True,
                                  stdout=stdout, stderr=stderr)
        try:
            returncode = worker.wait(timeout=max(0.0, value["deadline_unix"] - time.time()))
        except subprocess.TimeoutExpired:
            timed_out = True
            os.killpg(worker.pid, signal.SIGTERM)
            try:
                returncode = worker.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(worker.pid, signal.SIGKILL)
                returncode = worker.wait()
    settlement_error = None
    try:
        ok = successful(owner, returncode, value)
    except Exception as error:
        ok = False
        settlement_error = f"{type(error).__name__}: {error}"
    outcome = {"started_unix": started, "ended_unix": time.time(), "pid": worker.pid,
               "returncode": returncode, "timed_out": timed_out,
               "registration_sha256": digest(registration_path),
               "acquisition_success": ok}
    if terminal:
        outcome["terminal_diagnostic_success"] = ok
    if settlement_error is not None:
        outcome["settlement_error"] = settlement_error
    write_exclusive(owner / "owner_exit.json",
                    outcome)
    return 0 if ok else 1


def main() -> int:
    """Describe the dormant contract or execute it only with explicit authorization."""
    if sys.argv[1:] == ["--describe"]:
        print(json.dumps(DESCRIPTION, sort_keys=True))
        return 0
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path)
    parser.add_argument("--isaac-python")
    parser.add_argument("--wave", type=int, choices=(64210, *RUN_SPECS), default=64210)
    parser.add_argument("--describe-run", type=int, choices=RUN_SPECS)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--owner-authorized", action="store_true")
    parser.add_argument("--run-approval")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--terminal-diagnostic-preflight", action="store_true")
    parser.add_argument("--terminal-diagnostic-run", action="store_true")
    args = parser.parse_args()
    if args.describe_run is not None:
        spec = RUN_SPECS[args.describe_run]
        print(json.dumps({"wave": args.describe_run, "seed": 62210, "scoring": False,
                          "native_admission": False, "one_start": True, **spec}, sort_keys=True))
        return 0
    if args.campaign is None or args.isaac_python is None:
        raise SystemExit("--campaign and --isaac-python are required")
    if args.terminal_diagnostic_run:
        if (not args.owner_authorized or args.run_approval != TERMINAL_APPROVAL):
            raise SystemExit("the distinct terminal diagnostic approval is required")
    elif (not args.preflight and not args.terminal_diagnostic_preflight
          and (not args.owner_authorized or not args.run)):
        raise SystemExit("both --owner-authorized and --run are required")
    facts = preflight(args.campaign, args.isaac_python, args.wave)
    if args.terminal_diagnostic_preflight:
        if args.wave != 64210:
            raise SystemExit("terminal diagnostic refuses scored or held-out waves")
        owner = facts["campaign"] / "native_terminal_diagnostic_64210_01"
        print(json.dumps(terminal_owner_command(facts, owner, args.isaac_python),
                         sort_keys=True))
        return 0
    if args.preflight:
        scene = SCENE if args.wave == 64210 else RUN_SPECS[args.wave]["scene"]
        run_id = ("observed_model_approach_acquisition_01" if args.wave == 64210
                  else f"observed_approach_hold_{args.wave}_01")
        print(json.dumps({"wave": args.wave, "scene": scene, "run_id": run_id,
                          "candidate_sha": facts["candidate_sha"],
                          "input_manifest_sha256": INPUT_SHA256,
                          "trajectory_sha256": facts["files"][str(facts["trajectory"])],
                          "read_only": True}, sort_keys=True))
        return 0
    if args.terminal_diagnostic_run:
        if args.wave != 64210:
            raise SystemExit("terminal diagnostic refuses scored or held-out waves")
        return supervise(facts, args.isaac_python, terminal=True)
    if args.wave != 64210 and args.run_approval != RUN_SPECS[args.wave]["approval"]:
        raise SystemExit("the separately preregistered run approval is required")
    return supervise(facts, args.isaac_python)


if __name__ == "__main__":
    raise SystemExit(main())
