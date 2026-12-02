#!/usr/bin/env python3
"""Direct owner entry for source-bound, non-scoring observed-data acquisition."""
from __future__ import annotations

import argparse
import fcntl
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
SCENES = tuple(f"w{seed}-i62210-d090" for seed in (64210, 64211, 64212, 64213))
DESCRIPTION = {"schema": "MPC_WAIT_OBSERVED_ACQUISITION_V1", "scenes": list(SCENES),
               "physics_dt_s": 0.01, "decision_period_s": 0.05, "deadline_s": 10.0,
               "dwell_s": 1.0, "training_updates": 0, "ab_branches": 0,
               "scoring": False, "native_admission": False}
REQUIRED_FILE_FIELDS = ("trajectory", "initial_template", "model", "executable",
                        "source_manifest", "input_manifest")
APPROACH_MODE = "APPROACH_ACQUISITION_V1"
TERMINAL_MODE = "TERMINAL_CONTROLLER_DIAGNOSTIC_V1"
TERMINAL_APPROVAL = "APPROVE_TERMINAL_CONTROLLER_DIAGNOSTIC_64210"
TERMINAL_BUDGET = {"native_solves": 1002, "command_steps": 1000, "solver_calls": 200,
                   "batch_native_solves": 1002, "batch_command_steps": 1000,
                   "batch_solver_calls": 200, "batch_starts": 1}


def _approach_module(registration: dict):
    """Return the registered approach module only when path and bytes match exactly."""
    import mpc_wait_value_approach as module
    files = registration.get("files")
    registered = registration.get("approach_file")
    actual = Path(module.__file__).resolve()
    if (not isinstance(files, dict) or not isinstance(registered, str)
            or str(actual) != registered or registered not in files
            or _digest(actual) != files[registered]):
        raise ValueError("imported approach controller identity differs")
    return module


def _control(response: dict):
    """Return a finite four-value response control, preserving a null stop."""
    control = response.get("control")
    if control is None:
        return None
    if (not isinstance(control, (list, tuple)) or len(control) != 4
            or any(isinstance(value, bool) or not isinstance(value, (int, float))
                   or not math.isfinite(value) for value in control)):
        raise ValueError("solver control must contain four finite numbers")
    return [float(value) for value in control]


def run_observed_periods(plant, session, prior_control, periods, reserve_command,
                         reserve_solver, on_tick, on_solve, check_deadline, approach=None):
    """Prime once and return false if a null response stops the five-tick grid.

    Reservations occur immediately before their corresponding external operation;
    callbacks receive only observations acquired after the real operation.
    """
    prior = [float(value) for value in prior_control]

    if plant.tick + 1 > 1000:
        raise TimeoutError("simulated acquisition deadline")

    def advance(control, phase):
        """Reserve and perform exactly one command tick, retaining fatal evidence."""
        check_deadline()
        reserve_command(plant.tick)
        record = plant.advance({"control": control, "control_phase": phase,
                                "applied_scale": 1.0, "applied_terminal": False})
        record = dict(record, applied_control=list(control), control_phase=phase)
        on_tick(record, plant.observe())
        if record.get("fatal"):
            raise RuntimeError("independent fatal observation")

    advance(prior, "OBSERVED_HOVER_PRIME")
    for _ in range(periods):
        check_deadline()
        if plant.tick + 5 > 1000:
            raise TimeoutError("simulated acquisition deadline")
        observation = plant.observe()
        if approach is None:
            reserve_solver(plant.tick)
            response = session.observe(observation, prior)
        else:
            response = approach.observe(observation, prior)
        on_solve(observation, prior, response)
        control = _control(response)
        if control is None:
            return False
        for _ in range(5):
            advance(control, ("OBSERVED_NUMERICAL_RESPONSE" if approach is None
                              else "OBSERVED_MODEL_APPROACH"))
        prior = control
    return True


class DurableLedger:
    """Exclusively persist pre-reservations without probing one past the cap."""

    def __init__(self, path: Path, limit: int, operation: str):
        """Open one operation-specific durable ledger with an exact positive cap."""
        if type(limit) is not int or limit <= 0:
            raise ValueError("ledger limit must be a positive integer")
        self.limit, self.operation, self.count = limit, operation, 0
        self.fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)

    def reserve(self, tick: int) -> None:
        """Charge one operation before execution and fsync its receipt."""
        if self.count >= self.limit:
            raise RuntimeError(f"{self.operation} cap exhausted")
        self.count += 1
        row = json.dumps({"event": "reserve", "operation": self.operation,
                          "tick": tick, "count": self.count, "limit": self.limit},
                         sort_keys=True, separators=(",", ":")).encode() + b"\n"
        os.write(self.fd, row)
        os.fsync(self.fd)

    def close(self) -> None:
        """Close the durable ledger."""
        os.close(self.fd)


def _digest(path: Path) -> str:
    """Return one prospective source, input, library, or executable identity."""
    return sha256(path.read_bytes()).hexdigest()


def _configuration_digest(value) -> str:
    """Hash an original reset template with the project's stable scalar traversal."""
    digest = sha256()
    def visit(item):
        """Append one nested collection or scalar in deterministic order."""
        if isinstance(item, dict):
            for key in sorted(item, key=str):
                digest.update(str(key).encode())
                visit(item[key])
        elif isinstance(item, (list, tuple)):
            for child in item:
                visit(child)
        else:
            digest.update(str(item).encode())
    visit(value)
    return digest.hexdigest()


def approve(path: Path, argv: list[str]) -> dict:
    """Validate exact authority and every input before creating output or Isaac startup."""
    if _digest(path) != os.environ.get("MPC089_ACQUISITION_REGISTRATION_SHA256"):
        raise ValueError("unbound registration")
    registration = json.loads(path.read_bytes())
    output = Path(registration["output_dir"])
    approvals = {"APPROVE_OBSERVED_ACQUISITION", "APPROVE_APPROACH_HOLD_CALIBRATION",
                 "APPROVE_APPROACH_HOLD_VALIDATION", TERMINAL_APPROVAL}
    expected_approval = {
        SCENES[0]: "APPROVE_OBSERVED_ACQUISITION",
        SCENES[1]: "APPROVE_APPROACH_HOLD_CALIBRATION",
        SCENES[2]: "APPROVE_APPROACH_HOLD_VALIDATION",
        SCENES[3]: "APPROVE_APPROACH_HOLD_VALIDATION",
    }
    if registration.get("mode") == TERMINAL_MODE:
        expected_approval = {SCENES[0]: TERMINAL_APPROVAL}
    if (registration.get("approval") not in approvals
            or registration.get("approval") != expected_approval.get(registration.get("scene"))
            or registration.get("argv") != argv or registration.get("owner_pid") != os.getppid()
            or registration.get("interpreter") != sys.executable
            or registration.get("scene") not in SCENES
            or not 0 < registration.get("deadline_unix", 0) - time.time() <= 600
            or not output.is_absolute() or output.resolve() != output or output.exists()):
        raise ValueError("invalid prospective acquisition authority")
    files = registration.get("files")
    if not isinstance(files, dict):
        raise ValueError("missing registered file identities")
    required_paths = []
    for field in REQUIRED_FILE_FIELDS:
        value = registration.get(field)
        if not isinstance(value, str):
            raise ValueError(f"missing required registered path: {field}")
        candidate = Path(value)
        if not candidate.is_absolute() or candidate.resolve() != candidate:
            raise ValueError(f"registered path must be absolute and canonical: {field}")
        required_paths.append(value)
    libraries = registration.get("libraries")
    if (not isinstance(libraries, list) or not libraries
            or any(not isinstance(value, str) for value in libraries)):
        raise ValueError("missing registered native libraries")
    required_paths.extend(libraries)
    if any(value not in files for value in required_paths):
        raise ValueError("required source, input, executable, or library identity is unbound")
    for name, expected in files.items():
        candidate = Path(name)
        if (not candidate.is_absolute() or candidate.resolve() != candidate
                or not isinstance(expected, str) or len(expected) != 64):
            raise ValueError(f"invalid registered file identity: {name}")
        if not candidate.is_file() or _digest(candidate) != expected:
            raise ValueError(f"registered file identity differs: {name}")
    mode = registration.get("mode", "LEGACY_NUMERICAL_DIAGNOSTIC")
    if mode not in ("LEGACY_NUMERICAL_DIAGNOSTIC", APPROACH_MODE, TERMINAL_MODE):
        raise ValueError("unknown acquisition mode")
    if mode in (APPROACH_MODE, TERMINAL_MODE):
        module = _approach_module(registration)
        approach_file = registration.get("approach_file")
        if (not isinstance(approach_file, str) or approach_file not in files
                or registration.get("approach_settings") != module.SETTINGS):
            raise ValueError("unbound approach controller or immutable settings")
    if mode == TERMINAL_MODE:
        expected_identities = {
            "diagnostic_file": ROOT / "scripts/landing/mpc_wait_value_terminal_diagnostic.py",
            "supervisor_file": ROOT / "source/quadcopter_waypoint/quadcopter_waypoint/landing_v2/supervisor.py",
            "evaluator_file": ROOT / "source/quadcopter_waypoint/quadcopter_waypoint/landing_v2/evaluator.py",
        }
        if (registration.get("scene") != SCENES[0]
                or registration.get("scoring") is not False
                or registration.get("native_admission", False) is not False
                or registration.get("training_updates") != 0
                or registration.get("ab_branches") != 0
                or registration.get("budget") != TERMINAL_BUDGET
                or registration.get("registration_id") in {
                    f"{scene}-approach-v1" for scene in SCENES}
                or "terminal_diagnostic" not in str(output)
                or any(registration.get(field) != str(expected.resolve())
                       or registration.get(field) not in files
                       for field, expected in expected_identities.items())):
            raise ValueError("invalid exclusive terminal diagnostic registration")
    table_config = registration.get("table_config")
    expected_table = {"path": registration["trajectory"],
                      "sha256": files[registration["trajectory"]]}
    if not isinstance(table_config, dict) or table_config.get("registered_table") != expected_table:
        raise ValueError("registered table differs from the actual trajectory")
    template = json.loads(Path(registration["initial_template"]).read_bytes())
    template_digest = template.get("sha256") if isinstance(template, dict) else None
    if (template.get("initial_state_seed") != 62210
            or _configuration_digest({key: value for key, value in template.items()
                                      if key != "sha256"}) != template_digest):
        raise ValueError("registered initial template is not the original seed template")
    budget = registration.get("budget", {})
    required = ("native_solves", "command_steps", "solver_calls", "batch_native_solves",
                "batch_command_steps", "batch_solver_calls", "batch_starts")
    if any(type(budget.get(key)) is not int or budget[key] <= 0 for key in required):
        raise ValueError("missing explicit per-scene or batch budget")
    if (budget["native_solves"] > budget["batch_native_solves"]
            or budget["command_steps"] > budget["batch_command_steps"]
            or budget["solver_calls"] > budget["batch_solver_calls"]):
        raise ValueError("per-scene budget exceeds batch budget")
    ledger = registration.get("batch_ledger")
    if (not isinstance(ledger, str) or not Path(ledger).is_absolute()
            or Path(ledger).resolve() != Path(ledger)
            or not isinstance(registration.get("batch_id"), str)
            or not registration["batch_id"]
            or not isinstance(registration.get("registration_id"), str)
            or not registration["registration_id"]):
        raise ValueError("missing canonical batch accounting identity")
    return registration


def reserve_batch(registration: dict) -> None:
    """Atomically and durably charge one scene allocation against shared batch caps."""
    path = Path(registration["batch_ledger"])
    path.parent.mkdir(parents=False, exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        rows = os.read(fd, os.fstat(fd).st_size).decode().splitlines()
        entries = [json.loads(row) for row in rows if row]
        batch_id = registration["batch_id"]
        entries = [entry for entry in entries if entry.get("batch_id") == batch_id]
        if any(entry.get("registration_id") == registration["registration_id"]
               for entry in entries):
            raise RuntimeError("registration already charged; restart is forbidden")
        budget = registration["budget"]
        charges = {"starts": 1, "native_solves": budget["native_solves"],
                   "command_steps": budget["command_steps"],
                   "solver_calls": (0 if registration.get("mode") == APPROACH_MODE
                                    else budget["solver_calls"])}
        caps = {"starts": budget["batch_starts"],
                "native_solves": budget["batch_native_solves"],
                "command_steps": budget["batch_command_steps"],
                "solver_calls": budget["batch_solver_calls"]}
        if any(entry.get("caps") != caps for entry in entries):
            raise RuntimeError("batch caps differ from the durable batch identity")
        if any(entry.get("scene") == registration["scene"] for entry in entries):
            raise RuntimeError("scene already charged under another registration")
        for key, charge in charges.items():
            if sum(entry["charges"][key] for entry in entries) + charge > caps[key]:
                raise RuntimeError(f"batch {key} cap exhausted")
        receipt = {"batch_id": batch_id, "registration_id": registration["registration_id"],
                   "scene": registration["scene"], "charges": charges, "caps": caps}
        os.lseek(fd, 0, os.SEEK_END)
        os.write(fd, (json.dumps(receipt, sort_keys=True, separators=(",", ":")) + "\n").encode())
        os.fsync(fd)
    finally:
        os.close(fd)


def _json_file(path: Path, value) -> None:
    """Exclusively persist one finite JSON evidence document."""
    with path.open("x") as stream:
        json.dump(value, stream, allow_nan=False, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def run_native(registration: dict, bootstrap, create_worker_guard, session_type,
               np_module, *, step_type=None, table_type=None) -> dict:
    """Execute the real bootstrap/task/session boundary for one approved scene."""
    def check_wall_deadline() -> None:
        """Reject work prospectively once the registered absolute deadline expires."""
        if time.time() >= registration["deadline_unix"]:
            raise TimeoutError("registered wall deadline")

    check_wall_deadline()
    mode = registration.get("mode", "LEGACY_NUMERICAL_DIAGNOSTIC")
    approach_module = (_approach_module(registration)
                       if mode in (APPROACH_MODE, TERMINAL_MODE) else None)
    output = Path(registration["output_dir"])
    output.mkdir(mode=0o700)
    _json_file(output / "started.json", {"registration": registration,
                                         "qualification": False, "scoring": False})
    budget = registration["budget"]
    guard = create_worker_guard(output / "native_solves.jsonl", budget["native_solves"])
    commands = DurableLedger(output / "commands.jsonl", budget["command_steps"], "command")
    solvers = DurableLedger(output / "solvers.jsonl", budget["solver_calls"], "solver")
    app = env = session = stderr = ticks = solves = None
    frame_times = []
    result = {"status": "INTERRUPTED", "physics_ticks": 0, "solver_calls": 0,
              "approach_calls": 0,
              "commit_legal": None, "wait_legal": None, "collision_manifold": "missing",
              "qualification": False, "scoring": False}
    pending_error = None
    cleanup_faults = []
    try:
        def options(parser):
            """Add only the argv fields already admitted by the registration."""
            parser.add_argument("--registration")
        args, app, env = bootstrap(options, pre_solve_guard=guard)
        if table_type is None or step_type is None:
            # Kit-dependent modules are deliberately unavailable until bootstrap owns the app.
            from quadcopter_waypoint.landing_v2.vessel_deck_table import VesselDeckTable
            from quadcopter_waypoint.landing_v2.mpc_wait_value.isaac_bridge import IsaacMpcStep
            table_type = VesselDeckTable
            step_type = IsaacMpcStep
        task = env.unwrapped
        with np_module.load(registration["trajectory"], allow_pickle=False) as data:
            table = table_type(data["time_s"], data["com_pose"], data["com_twist"],
                               registration["table_config"])
        template = json.loads(Path(registration["initial_template"]).read_bytes())
        task.set_profile("otter_source_v1", [62210], vessel_trajectory=table,
                         vessel_initial_template=template)
        check_wall_deadline()
        env.reset(seed=62210)
        profile = json.loads(Path(registration["model"]).read_bytes())
        plant = step_type(task, profile, diagnostic_terminal=True) if mode == TERMINAL_MODE else step_type(task, profile)
        approach = None
        if mode == APPROACH_MODE:
            approach = approach_module.ObservedApproach(
                profile, registration["approach_settings"])
            plant.prefix(approach, output / "replay")
        else:
            stderr = (output / "solver.stderr").open("x")
            session = session_type(registration["executable"], stderr)
            session.__enter__()
            plant.prefix(session, output / "replay")
            if mode == TERMINAL_MODE:
                approach = approach_module.ObservedApproach(
                    profile, registration["approach_settings"])

        def capture_frame(tick: int) -> None:
            """Persist one actual RGB frame and its scene timestamp without advancing physics."""
            from PIL import Image
            rgb = None
            before = guard.completed
            for _ in range(12):
                task.sim.render()
                rgb = task.render(recompute=True)
                if rgb is not None and rgb.shape == (720, 1280, 3) and rgb.any():
                    break
            if (guard.completed != before or rgb is None or rgb.shape != (720, 1280, 3)
                    or not rgb.any() or str(rgb.dtype) != "uint8"):
                raise RuntimeError("no time-aligned Isaac RGB data")
            name = f"frame-{tick:04d}.png"
            Image.fromarray(rgb).save(output / name)
            frame_times.append({"tick": tick, "simulation_time_s": tick * .01, "path": name})

        def deadline():
            """Enforce the registered wall deadline; simulated time is plant-owned."""
            check_wall_deadline()

        ticks = (output / "arrived_packets.jsonl").open("x", buffering=1)
        solves = (output / "responses.jsonl").open("x", buffering=1)
        capture_frame(0)
        def on_tick(record, observed):
            """Persist actual post-advance evidence before fallible presentation work."""
            packet = {"record": record, "arrived": observed,
                      "source_time_s": observed.get("source_time_s"),
                      "arrival_time_s": record.get("time_s"),
                      "sensor_age_s": observed.get("sensor_age_s"),
                      "collision_manifold": record.get("contact_points", "missing")}
            ticks.write(json.dumps(packet, allow_nan=False, sort_keys=True) + "\n")
            result["physics_ticks"] = plant.tick
            result["command_completed"] = plant.tick
            result["native_completed"] = guard.completed
            plant.prefix(approach if mode == APPROACH_MODE else session, output / "replay")
            if plant.tick % 5 == 0:
                capture_frame(plant.tick)
        def on_solve(observation, prior, response):
            """Persist the actual causal request, prior command, and solver response."""
            solves.write(json.dumps({"observation": observation, "prior_control": prior,
                                     "response": response}, allow_nan=False, sort_keys=True) + "\n")
            if response.get("solver_called") is False:
                result["approach_calls"] += 1
            else:
                result["solver_calls"] += 1
        prior = [float(task.mass) * 9.81, 0.0, 0.0, 0.0]
        if mode == TERMINAL_MODE:
            from mpc_wait_value_terminal_diagnostic import run_terminal_diagnostic
            limits = {"max_thrust_n": float(task.mass) * 9.81 * profile["max_thrust_weight_ratio"],
                      "max_body_rate_radps": profile["max_body_rate_radps"]}
            def diagnostic_solve(observation, previous, response, control, ownership):
                """Persist one real diagnostic solve without inventing a candidate identity."""
                solves.write(json.dumps({"observation": observation, "prior_control": previous,
                                         "response": response, "validated_u0": control,
                                         "ownership_before": ownership},
                                        allow_nan=False, sort_keys=True) + "\n")
                result["solver_calls"] += 1
            result.update(run_terminal_diagnostic(
                plant, session, approach, prior, limits,
                {"reserve_command": commands.reserve, "reserve_solver": solvers.reserve,
                 "on_tick": on_tick, "on_solve": diagnostic_solve},
                check_deadline=deadline))
        else:
            completed = run_observed_periods(
                plant, session, prior, budget["solver_calls"], commands.reserve,
                solvers.reserve, on_tick, on_solve, deadline, approach=approach)
            result["status"] = ("ACQUISITION_COMPLETE" if completed
                                else "STOPPED_NO_VALIDATED_CONTROL")
            if not completed:
                result["error"] = "solver returned no validated control"
    except BaseException as exc:
        result.update(status="ERROR", error=f"{type(exc).__name__}: {exc}")
        pending_error = exc
    finally:
        result.update(native_reserved=guard.reserved, native_completed=guard.completed,
                      command_reserved=commands.count,
                      command_completed=result["physics_ticks"],
                      solver_reserved=solvers.count,
                      solver_completed=result["solver_calls"])
        def settle(operation, *, cleanup=False) -> bool:
            """Attempt one settlement operation, retain the earliest failure, and report success."""
            nonlocal pending_error
            try:
                operation()
                return True
            except BaseException as exc:
                if cleanup:
                    cleanup_faults.append(f"{type(exc).__name__}: {exc}")
                    return False
                if pending_error is None:
                    pending_error = exc
                result.update(status="ERROR", error=f"{type(pending_error).__name__}: {pending_error}")
                return False

        if session is not None:
            settle(lambda: session.__exit__(type(pending_error), pending_error,
                                            pending_error.__traceback__ if pending_error else None))
            session = None
        for stream in (ticks, solves, stderr):
            if stream is not None:
                settle(stream.close)
        settle(commands.close)
        settle(solvers.close)

        video_path = output / ("terminal_diagnostic.mp4" if mode == TERMINAL_MODE
                               else "observed_acquisition.mp4")
        video_valid = False
        if frame_times:
            encoded = settle(lambda: subprocess.run(
                ["ffmpeg", "-nostdin", "-v", "error", "-n", "-framerate", "20",
                 "-pattern_type", "glob", "-i", str(output / "frame-*.png"),
                 "-threads", "2", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                 "-movflags", "+faststart", str(video_path)],
                check=True, timeout=12))
            if encoded and video_path.is_file():
                probe = None
                def probe_video() -> None:
                    """Require the encoded file to expose the registered video stream."""
                    nonlocal probe
                    completed_probe = subprocess.run(
                        ["ffprobe", "-v", "error", "-select_streams", "v:0",
                         "-show_entries", "stream=codec_name,pix_fmt,width,height,r_frame_rate",
                         "-of", "json", str(video_path)], check=True, capture_output=True,
                        text=True, timeout=12)
                    probe = json.loads(completed_probe.stdout)["streams"][0]
                    if (probe.get("codec_name") != "h264" or probe.get("pix_fmt") != "yuv420p"
                            or probe.get("width") != 1280 or probe.get("height") != 720
                            or probe.get("r_frame_rate") not in ("20/1", "20")):
                        raise RuntimeError("encoded video metadata differs")
                probed = settle(probe_video)
                if probed:
                    decoded = settle(lambda: subprocess.run(
                        ["ffmpeg", "-nostdin", "-v", "error", "-i", str(video_path),
                         "-f", "null", "-"], check=True, timeout=12))
                    video_valid = decoded

        video_exists = video_path.is_file()
        video = {"run_id": registration.get("run_id"), "job_id": registration.get("job_id"),
                 "scenario_id": registration["scene"], "branch_A_or_B": None,
                 "controller_and_source_sha": registration.get("files", {}),
                 "wave_and_initial_seed": [registration["scene"].split("-")[0], 62210],
                 "recording_or_replay_type": ("native_terminal_controller_diagnostic"
                                               if mode == TERMINAL_MODE
                                               else "native_observed_acquisition"),
                 "sim_start_s": 0.0, "sim_end_s": result["physics_ticks"] * .01,
                 "frames": frame_times,
                 "original_mp4_path": str(video_path) if video_exists else None,
                 "byte_size": video_path.stat().st_size if video_exists else None,
                 "sha256": _digest(video_path) if video_exists else None,
                 "codec": "H.264" if video_valid else None,
                 "fps": 20 if video_valid else None,
                 "resolution": "1280x720" if video_valid else None,
                 "evaluator_outcome": (result.get("status") if mode == TERMINAL_MODE
                                       else "NOT_SCORED_ACQUISITION"),
                 "transfer_status": ("LOCAL_MP4_PENDING_TRANSFER" if video_valid
                                     else "INVALID_OR_MISSING_MP4"),
                 "chat_preview_path_or_library_file_id": None}
        settle(lambda: _json_file(output / "video_manifest.json", video))
        settle(lambda: _json_file(output / "completion.json", result))
        completion_status_before_cleanup = result.get("status")

        # Completion is durable before SDK shutdown; both closes are attempted on every outcome.
        if env is not None:
            settle(env.close, cleanup=True)
        if app is not None:
            settle(app.close, cleanup=True)
        if cleanup_faults:
            # Cleanup evidence is separate because completion/video were already immutable.
            try:
                _json_file(output / "cleanup_faults.json", {
                    "completion_status_before_cleanup": completion_status_before_cleanup,
                    "faults": cleanup_faults})
            except BaseException as exc:
                cleanup_faults.append(f"cleanup evidence: {type(exc).__name__}: {exc}")
    if pending_error is not None:
        raise pending_error
    return result


def _parse_launch(argv: list[str]):
    """Validate the exact production CLI shape before approval or native imports."""
    if argv == ["--describe"]:
        return None
    valued = ("--registration", "--output-dir", "--device", "--num-envs", "--profile",
              "--state-source", "--seed")
    flags = ("--headless", "--video")
    if any(argv.count(option) != 1 for option in (*valued, *flags)):
        raise ValueError("required launch fields must occur exactly once")
    parser = argparse.ArgumentParser()
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--device", required=True)
    parser.add_argument("--num-envs", type=int, required=True)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--state-source", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--video", action="store_true")
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        raise ValueError("invalid production launch arguments") from exc
    if (args.device != "cpu" or args.num_envs != 1 or args.profile != "otter_source_v1"
            or args.state_source != "sensor_emulated" or args.seed != 62210
            or not args.headless or not args.video):
        raise ValueError("production launch arguments differ from the frozen acquisition")
    return args


def main() -> int:
    """Describe the dormant entry or run one separately approved acquisition."""
    argv = sys.argv[1:]
    if argv == ["--describe"]:
        print(json.dumps(DESCRIPTION, sort_keys=True))
        return 0
    try:
        args = _parse_launch(argv)
        registration = approve(args.registration, argv)
        if Path(registration["output_dir"]) != args.output_dir:
            raise ValueError("approved output differs from the actual launch")
        reserve_batch(registration)
    except BaseException as exc:
        print(json.dumps({"status": "BLOCKED_INVALID_APPROVAL", "native_started": False,
                          "error": str(exc)}, sort_keys=True))
        return 2
    sys.path[:0] = [str(ROOT / "scripts/landing"), str(ROOT / "source/quadcopter_waypoint")]
    try:
        import _runtime
        from native_solve_budget_v1 import create_worker_guard
        import numpy as np
        if registration.get("mode", "LEGACY_NUMERICAL_DIAGNOSTIC") == APPROACH_MODE:
            NumericalSession = None
        else:
            from mpc_wait_value_adapter import NumericalSession
        def bootstrap_with_installed_profile(*args, **kwargs):
            """Start from a real profile before the verified Otter table is installed."""
            return _runtime.bootstrap(*args, initial_profile="combined_warm", **kwargs)

        result = run_native(
            registration, bootstrap_with_installed_profile,
            create_worker_guard, NumericalSession, np)
        accepted = ({"DEADLINE", "PROXY_EVALUATOR_SUCCESS"}
                    if registration.get("mode") == TERMINAL_MODE
                    else {"ACQUISITION_COMPLETE"})
        return 0 if result.get("status") in accepted else 1
    except BaseException as exc:
        print(json.dumps({"status": "ERROR", "error": f"{type(exc).__name__}: {exc}"}, sort_keys=True))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
