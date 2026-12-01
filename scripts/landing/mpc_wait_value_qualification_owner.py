#!/usr/bin/env python3
"""Direct owner entry for source-bound, non-scoring observed-data acquisition."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
SCENES = tuple(f"w{seed}-i62210-d090" for seed in (64210, 64211, 64212, 64213))
DESCRIPTION = {"schema": "MPC_WAIT_OBSERVED_ACQUISITION_V1", "scenes": list(SCENES),
               "physics_dt_s": 0.01, "decision_period_s": 0.05, "deadline_s": 10.0,
               "dwell_s": 1.0, "training_updates": 0, "ab_branches": 0,
               "scoring": False, "native_admission": False}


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
    """Prime once, then apply five physical ticks per arrived solver response.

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
            return
        for _ in range(5):
            advance(control, "OBSERVED_NUMERICAL_RESPONSE")
        prior = control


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
    for name, expected in registration.get("files", {}).items():
        candidate = Path(name)
        if not candidate.is_file() or _digest(candidate) != expected:
            raise ValueError(f"registered file identity differs: {name}")
    budget = registration.get("budget", {})
    required = ("native_solves", "command_steps", "solver_calls", "batch_native_solves",
                "batch_command_steps", "batch_solver_calls", "batch_starts")
    if any(type(budget.get(key)) is not int or budget[key] <= 0 for key in required):
        raise ValueError("missing explicit per-scene or batch budget")
    return registration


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
            """Enforce the original prospective ten-second wall deadline."""
            if time.time() >= registration["deadline_unix"]:
                raise TimeoutError("registered wall deadline")

        ticks = (output / "arrived_packets.jsonl").open("x", buffering=1)
        solves = (output / "responses.jsonl").open("x", buffering=1)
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
        run_observed_periods(plant, session, prior, budget["solver_calls"], commands.reserve,
                             solvers.reserve, on_tick, on_solve, deadline)
        result["status"] = "ACQUISITION_COMPLETE"
        return result
    except BaseException as exc:
        result.update(status="ERROR", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        result.update(native_reserved=guard.reserved, native_completed=guard.completed,
                      command_reserved=commands.count, solver_reserved=solvers.count)
        try:
            if session is not None:
                session.__exit__(*sys.exc_info())
                session = None
            for stream in (ticks, solves, stderr):
                if stream is not None:
                    stream.close()
            video = {"run_id": registration.get("run_id"), "job_id": registration.get("job_id"),
                     "scenario_id": registration["scene"], "branch_A_or_B": None,
                     "controller_and_source_sha": registration.get("files", {}),
                     "wave_and_initial_seed": [registration["scene"].split("-")[0], 62210],
                     "recording_or_replay_type": "native_observed_acquisition_frames",
                     "sim_start_s": 0.0,
                     "sim_end_s": result["physics_ticks"] * .01,
                     "frames": frame_times, "original_mp4_path": None, "byte_size": None,
                     "sha256": None, "codec": None, "fps": 20, "resolution": "1280x720",
                     "evaluator_outcome": "NOT_SCORED_ACQUISITION",
                     "transfer_status": "NO_MP4_RAW_FRAMES_ONLY",
                     "chat_preview_path_or_library_file_id": None}
            _json_file(output / "video_manifest.json", video)
            _json_file(output / "completion.json", result)
        finally:
            commands.close(); solvers.close()
            if env is not None:
                env.close()
            if app is not None:
                app.close()


def main() -> int:
    """Describe the dormant entry or run one separately approved acquisition."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--describe", action="store_true")
    parser.add_argument("--registration", type=Path)
    args = parser.parse_args()
    if args.describe:
        print(json.dumps(DESCRIPTION, sort_keys=True))
        return 0
    if args.registration is None:
        print(json.dumps({"status": "BLOCKED_PENDING_OWNER_REGISTRATION", "native_started": False}))
        return 2
    try:
        registration = approve(args.registration, sys.argv[1:])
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
        run_native(registration, _runtime.bootstrap, create_worker_guard, NumericalSession, np)
        return 0
    except BaseException as exc:
        print(json.dumps({"status": "ERROR", "error": f"{type(exc).__name__}: {exc}"}, sort_keys=True))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
