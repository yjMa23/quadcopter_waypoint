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
                         reserve_solver, on_tick, on_solve, check_deadline):
    """Prime once and return false if a null response stops the five-tick grid.

    Reservations occur immediately before their corresponding external operation;
    callbacks receive only observations acquired after the real operation.
    """
    prior = [float(value) for value in prior_control]

    def advance(control, phase):
        """Reserve and perform exactly one command tick, retaining fatal evidence."""
        check_deadline()
        reserve_command(plant.tick)
        record = plant.advance({"control": control, "control_phase": phase,
                                "applied_scale": 1.0, "applied_terminal": False})
        on_tick(record, plant.observe())
        if record.get("fatal"):
            raise RuntimeError("independent fatal observation")

    advance(prior, "OBSERVED_HOVER_PRIME")
    for _ in range(periods):
        check_deadline()
        reserve_solver(plant.tick)
        observation = plant.observe()
        response = session.observe(observation, prior)
        on_solve(observation, prior, response)
        control = _control(response)
        if control is None:
            return False
        for _ in range(5):
            advance(control, "OBSERVED_NUMERICAL_RESPONSE")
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
    if (registration.get("approval") != "APPROVE_OBSERVED_ACQUISITION"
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
                   "solver_calls": budget["solver_calls"]}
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
              "commit_legal": None, "wait_legal": None, "collision_manifold": "missing",
              "qualification": False, "scoring": False}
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
        plant = step_type(task, json.loads(Path(registration["model"]).read_bytes()))
        stderr = (output / "solver.stderr").open("x")
        session = session_type(registration["executable"], stderr)
        session.__enter__()
        plant.prefix(session, output / "replay")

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
            """Persist the post-advance arrived packet and current replay prefix."""
            plant.prefix(session, output / "replay")
            packet = {"record": record, "arrived": observed,
                      "source_time_s": observed.get("source_time_s"),
                      "arrival_time_s": record.get("time_s"),
                      "sensor_age_s": observed.get("sensor_age_s"),
                      "collision_manifold": record.get("contact_points", "missing")}
            ticks.write(json.dumps(packet, allow_nan=False, sort_keys=True) + "\n")
            result["physics_ticks"] += 1
            if plant.tick % 5 == 0:
                capture_frame(plant.tick)
        def on_solve(observation, prior, response):
            """Persist the actual causal request, prior command, and solver response."""
            solves.write(json.dumps({"observation": observation, "prior_control": prior,
                                     "response": response}, allow_nan=False, sort_keys=True) + "\n")
            result["solver_calls"] += 1
        prior = [float(task.mass) * 9.81, 0.0, 0.0, 0.0]
        completed = run_observed_periods(
            plant, session, prior, budget["solver_calls"], commands.reserve,
            solvers.reserve, on_tick, on_solve, deadline)
        result["status"] = ("ACQUISITION_COMPLETE" if completed
                            else "STOPPED_NO_VALIDATED_CONTROL")
        if not completed:
            result["error"] = "solver returned no validated control"
        return result
    except BaseException as exc:
        result.update(status="ERROR", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        result.update(native_reserved=guard.reserved, native_completed=guard.completed,
                      command_reserved=commands.count,
                      command_completed=result["physics_ticks"],
                      solver_reserved=solvers.count,
                      solver_completed=result["solver_calls"])
        active_error = sys.exc_info()[0] is not None
        video_error = None
        try:
            if session is not None:
                session.__exit__(*sys.exc_info())
                session = None
            for stream in (ticks, solves, stderr):
                if stream is not None:
                    stream.close()
            video_path = output / "observed_acquisition.mp4"
            if frame_times:
                try:
                    subprocess.run(
                        ["ffmpeg", "-nostdin", "-v", "error", "-n", "-framerate", "20",
                         "-pattern_type", "glob", "-i", str(output / "frame-*.png"),
                         "-threads", "2", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                         "-movflags", "+faststart", str(video_path)],
                        check=True, timeout=12)
                except (OSError, subprocess.SubprocessError) as exc:
                    video_error = exc
                    result["video_error"] = f"{type(exc).__name__}: {exc}"
            video_exists = video_path.is_file()
            video = {"run_id": registration.get("run_id"), "job_id": registration.get("job_id"),
                     "scenario_id": registration["scene"], "branch_A_or_B": None,
                     "controller_and_source_sha": registration.get("files", {}),
                     "wave_and_initial_seed": [registration["scene"].split("-")[0], 62210],
                     "recording_or_replay_type": "native_observed_acquisition",
                     "sim_start_s": 0.0,
                     "sim_end_s": result["physics_ticks"] * .01,
                     "frames": frame_times,
                     "original_mp4_path": str(video_path) if video_exists else None,
                     "byte_size": video_path.stat().st_size if video_exists else None,
                     "sha256": _digest(video_path) if video_exists else None,
                     "codec": "H.264" if video_exists else None, "fps": 20,
                     "resolution": "1280x720",
                     "evaluator_outcome": "NOT_SCORED_ACQUISITION",
                     "transfer_status": "LOCAL_MP4_PENDING_TRANSFER" if video_exists else "NO_MP4",
                     "chat_preview_path_or_library_file_id": None}
            _json_file(output / "video_manifest.json", video)
            _json_file(output / "completion.json", result)
        finally:
            commands.close(); solvers.close()
            # Kit may call os._exit(0), so never invoke it while an error is unwinding.
            if not active_error and result["status"] == "ACQUISITION_COMPLETE":
                if video_error is not None:
                    raise video_error
                if env is not None:
                    env.close()
                if app is not None:
                    app.close()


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
        from mpc_wait_value_adapter import NumericalSession
        import numpy as np
        result = run_native(
            registration, _runtime.bootstrap, create_worker_guard, NumericalSession, np)
        return 0 if result.get("status") == "ACQUISITION_COMPLETE" else 1
    except BaseException as exc:
        print(json.dumps({"status": "ERROR", "error": f"{type(exc).__name__}: {exc}"}, sort_keys=True))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
