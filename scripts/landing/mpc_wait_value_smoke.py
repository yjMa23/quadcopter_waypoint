#!/usr/bin/env python3
"""Run one independently registered Otter engineering fixture for one or two planning periods."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from mpc_wait_value_adapter import NumericalSession

ROOT = Path(__file__).resolve().parents[2]
SCENE = "w64200-i62200-d090"
SCENARIO_ARGS = ["--headless", "--device", "cpu", "--num-envs", "1", "--profile", "combined_warm",
                 "--state-source", "sensor_emulated", "--seed", "62200", "--video"]
BUDGET = dict(launches=1, native_solves=8, initialization_pulses=1, solver_calls=1,
              command_ticks=5, ab_branches=0, training_updates=0)
MODEL = ROOT / "docs/landing_v2/mpc_wait_value_m1/adapter/model_profile.json"
ARCHIVE_SHA = "4897052a414bfd4d7e08dc94344680ebc38ffff39a181d4d1993cd32d590078e"
MANIFEST_REL = Path("benchmarks/landing_v2/otter_learning_inputs_v1/validation/manifest.json")


def experiment(two_periods):
    """Return the separately identified single- or two-period engineering contract."""
    if two_periods:
        return dict(scope="OTTER089_TWO_PERIOD_NUMERICAL_FEEDBACK_ONLY", scene=SCENE,
                    budget=dict(BUDGET, native_solves=13, solver_calls=2, command_ticks=10))
    return dict(scope="OTTER089_NUMERICAL_COUPLING_ONLY", scene=SCENE, budget=dict(BUDGET))


def digest(path):
    """Return a file's SHA-256 for independent admission and telemetry provenance."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_registration(path):
    """Validate the owner-issued manifest before opening outputs or importing any native runtime."""
    from otter_validation_v1 import ARCHIVE_REPOSITORY
    reg = json.loads(path.read_bytes())
    if digest(path) != os.environ.get("MPC089_SMOKE_REGISTRATION_SHA256"):
        raise ValueError("unbound registration")
    out = Path(reg["output_dir"])
    mode = ["--two-periods"] if "--two-periods" in sys.argv[1:] else []
    contract = experiment(bool(mode))
    required_argv = ["--registration", str(path), *mode, *SCENARIO_ARGS, "--output-dir", str(out)]
    if (reg["scope"] != contract["scope"] or reg["budget"] != contract["budget"]
            or reg["scenario"] != SCENE or not 0 < reg["deadline_unix"] - time.time() <= 600
            or reg["owner_pid"] != os.getppid() or reg["interpreter"] != sys.executable
            or Path.cwd() != ROOT or out.resolve() != out or out.exists()
            or sys.argv[1:] != required_argv or reg["argv"] != required_argv):
        raise ValueError("invalid prospective engineering smoke authority")
    manifest_path = ARCHIVE_REPOSITORY / MANIFEST_REL
    if digest(manifest_path) != ARCHIVE_SHA:
        raise ValueError("Otter motion manifest changed")
    manifest = json.loads(manifest_path.read_bytes())
    scene = manifest["scenarios"][SCENE]
    archive = ARCHIVE_REPOSITORY / scene["trajectory"]["path"]
    if digest(archive) != scene["trajectory"]["sha256"]:
        raise ValueError("Otter motion table changed")
    executable = Path(reg["solver"])
    observed_dependencies = subprocess.check_output(["ldd", str(executable)], text=True).splitlines()
    libs = [Path(line.split("=>")[1].split()[0]) for line in observed_dependencies
            if "=>" in line and any(n in line.split("=>")[0] for n in
                ("libacados", "libhpipm", "libblasfeo"))]
    required = {Path(__file__).resolve(), MODEL, executable, *libs,
                ROOT/"scripts/landing/_runtime.py", ROOT/"scripts/landing/native_solve_budget_v1.py",
                ROOT/"scripts/landing/mpc_wait_value_adapter.py", ROOT/"scripts/rl_games/_isaaclab_launcher.py",
                ROOT/"source/quadcopter_waypoint/quadcopter_waypoint/landing_v2/mpc_wait_value/isaac_bridge.py"}
    if len(libs) != 4 or not required.issubset({Path(k) for k in reg["files"]}):
        raise ValueError("missing measured executable or source identity")
    if any(digest(k) != v for k, v in reg["files"].items()):
        raise ValueError("engineering executable, libraries or sources changed")
    return reg, manifest, archive


def json_file(path, obj):
    """Persist a single new finite JSON document in the fresh engineering output."""
    with path.open("x") as f:
        json.dump(obj, f, allow_nan=False, indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def finish_run(out, guard, result, env, app):
    """Durably settle pre-shutdown work; preserve an active error if Kit would exit zero."""
    prior_error = sys.exc_info()[0] is not None
    video_error = None
    try:
        if any(out.glob("tick-*.png")):
            # Each frame corresponds to a measured tick on the 20 Hz display grid.
            subprocess.run(["ffmpeg", "-v", "error", "-n", "-framerate", "20", "-pattern_type", "glob",
                            "-i", str(out/"tick-*.png"), "-threads", "2", "-c:v", "libx264",
                            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out/"engineering.mp4")],
                           check=True, timeout=12)
    except (OSError, subprocess.SubprocessError) as exc:
        video_error = exc
        result["video_error"] = str(exc)
    result.update(native_reserved=guard.reserved, native_completed=guard.completed,
                  settlement_point="before_sdk_shutdown")
    try:
        json_file(out/"completion.json", result)
    except OSError as exc:
        if not prior_error:
            raise
        print(f"Cannot persist completion receipt: {exc}", file=sys.stderr)
    # Kit can call os._exit(0); on an error the isolated worker must unwind with its true status.
    if prior_error:
        return
    if video_error:
        raise video_error
    if env is not None:
        env.close()
    if app is not None:
        app.close()


def run(reg, manifest, archive):
    """Execute the one declared prime on the 20 mm engineering fixture, then up to five validated ticks."""
    sys.path[:0] = [str(ROOT / "source/quadcopter_waypoint"), str(ROOT / "scripts/rl_games")]
    from _runtime import bootstrap
    from native_solve_budget_v1 import create_worker_guard
    out = Path(reg["output_dir"])
    out.mkdir(mode=0o700)
    json_file(out/"started.json", dict(registration=reg, fixture_proxy_gap_m=.020))
    guard = create_worker_guard(out/"native_solves.jsonl", reg["budget"]["native_solves"])
    app = env = None
    result = dict(scope=reg["scope"], physics_ticks=0, solver_calls=0, ab_branches=0,
                  training_updates=0, commit_legal=None, wait_legal=None, status="INTERRUPTED")
    try:
        def options(parser):
            """Add the registration argument to the ordinary CPU Isaac launcher."""
            parser.add_argument("--registration")
            parser.add_argument("--two-periods", action="store_true")
        args, app, env = bootstrap(options, pre_solve_guard=guard)
        import numpy as np
        from quadcopter_waypoint.landing_v2.vessel_deck_table import VesselDeckTable
        from quadcopter_waypoint.landing_v2.mpc_wait_value.isaac_bridge import IsaacMpcStep

        task = env.unwrapped
        scene = manifest["scenarios"][SCENE]
        cfg = dict(easy=False, target_xy_m=manifest["installation"]["target_xy_m"],
                   initial_state_seed=scene["initial_state_seed"], registered_table=scene["trajectory"])
        with np.load(archive, allow_pickle=False) as data:
            table = VesselDeckTable(data["time_s"], data["com_pose"], data["com_twist"], cfg)
        # Engineering fixture replaces the aircraft reset only. Deck endpoints are the original 089 data.
        template = dict(manifest["initial_templates"]["62200"], root_offset_d_m=[.04,-.03,.055])
        task.set_profile("otter_source_v1", [62200], vessel_trajectory=table, vessel_initial_template=template)
        env.reset(seed=62200)
        if guard.completed > 2:
            raise RuntimeError("initial setup exceeded two native solves")
        plant = IsaacMpcStep(task, json.loads(MODEL.read_bytes()))
        def frame(tick):
            """Save one real 720p RGB frame at the specified solved tick with no extra physics."""
            from PIL import Image
            before = guard.completed
            rgb = None
            for _ in range(12):
                task.sim.render()
                rgb = task.render(recompute=True)
                if rgb is not None and rgb.shape == (720, 1280, 3) and rgb.any():
                    break
            if (guard.completed != before or rgb is None or rgb.shape != (720, 1280, 3)
                    or not rgb.any() or str(rgb.dtype) != "uint8"):
                raise RuntimeError("no time-aligned Isaac RGB data")
            Image.fromarray(rgb).save(out/f"tick-{tick:04d}.png")
        initial = plant.observe()
        json_file(out/"reset_observation.json", initial)
        task.sim.set_camera_view(eye=(1.1, 1.15, .95), target=(0., 0., .36))
        frame(0)
        # The prime supplies an actual prior applied input to the solver's slew constraints.
        prior = [float(task.mass)*9.81, 0., 0., 0.]
        with (out/"ticks.jsonl").open("x", buffering=1) as f, (out/"solver.stderr").open("x") as log, \
                NumericalSession(reg["solver"], log) as session:
            plant.prefix(session, out/"replay")
            def apply(control, phase):
                """Apply a genuine input and flush the post-solve state and causal packet immediately."""
                if time.time() >= reg["deadline_unix"]:
                    raise RuntimeError("registered wall deadline")
                record = plant.advance(dict(control=control, control_phase=phase,
                                             applied_scale=1., applied_terminal=False))
                result["physics_ticks"] += 1
                plant.prefix(session, out/"replay")
                f.write(json.dumps(dict(record=record, observed=plant.observe()), allow_nan=False)+"\n")
                if plant.tick % 5 == 0:
                    frame(plant.tick)
                if record["fatal"]:
                    raise RuntimeError("independent fatal observation")
            apply(prior, "ENGINEERING_HOVER_PRIME")
            for period in range(reg["budget"]["solver_calls"]):
                if time.time() >= reg["deadline_unix"] or plant.tick != 1 + period*5:
                    raise RuntimeError("invalid planning boundary or wall deadline")
                observation = plant.observe()
                result["solver_calls"] += 1
                response = session.observe(observation, prior)
                filename = "solve.json" if period == 0 else "solve-2.json"
                json_file(out/filename, dict(observation=observation, previous_control=prior, result=response))
                if response["control"] is None:
                    result["status"] = "STOPPED_NO_VALIDATED_CONTROL"
                    return
                for _ in range(5):
                    apply(response["control"], "NUMERICAL_NMPC")
                prior = response["control"]
            result["status"] = "TEN_COMMAND_TICKS" if args.two_periods else "FIVE_COMMAND_TICKS"
    except BaseException as exc:
        result.update(status="ERROR", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        finish_run(out, guard, result, env, app)


if __name__ == "__main__":
    if sys.argv[1:] in (["--describe"], ["--describe", "--two-periods"]):
        print(json.dumps(experiment("--two-periods" in sys.argv)))
    elif len(sys.argv) > 2 and sys.argv[1] == "--registration":
        run(*check_registration(Path(sys.argv[2])))
    else:
        raise SystemExit("expected --describe or an independently issued --registration")
