"""Register and supervise the one requested zero-branch Isaac/NMPC coupling check."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time


def sha(path):
    """Hash a reviewed source, solver, or shared object by its complete contents."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, obj):
    """Create an exclusive fsynced owner record before moving to the next action."""
    with path.open("x") as out:
        json.dump(obj, out, indent=2)
        out.write("\n")
        out.flush()
        os.fsync(out.fileno())


def main():
    """Pin the executable inputs and enforce one launch and a six-minute wall cap."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--two-periods", action="store_true", help="Verify the repaired persistent feedback session")
    parser.add_argument("--campaign", required=True, type=Path, help="Existing frozen RL campaign directory")
    parser.add_argument("--isaac-python", required=True, help="Absolute path to the original Isaac Python entry")
    args = parser.parse_args()
    repeat = args.two_periods
    mode = ["--two-periods"] if repeat else []
    campaign = args.campaign.resolve(strict=True)
    candidate = Path(__file__).resolve().parents[2]
    python = args.isaac_python
    probe = candidate / "scripts/landing/mpc_wait_value_smoke.py"
    solver = campaign / "toolchain_recovery/matched-build/cmake/isaac_observed_nmpc"
    description = json.loads(subprocess.check_output([python, "-B", str(probe), "--describe", *mode], cwd=candidate))
    budget = dict(launches=1, native_solves=8, initialization_pulses=1, solver_calls=1,
                  command_ticks=5, ab_branches=0, training_updates=0)
    scope = "OTTER089_NUMERICAL_COUPLING_ONLY"
    if repeat:
        # This software regression exercises the second live decision that a fresh process rejected.
        # Both engineering scopes have zero research branches and separate immutable reservations.
        budget.update(native_solves=13, solver_calls=2, command_ticks=10)
        scope = "OTTER089_TWO_PERIOD_NUMERICAL_FEEDBACK_ONLY"
        first_evidence = json.loads((campaign/"native_coupling_01/independent_coupling_check.json").read_text())
        if first_evidence["fresh_process_rejection"]["returncode"] != 2:
            raise ValueError("Missing registered clock-lifecycle regression")
    if description["budget"] != budget or description["scope"] != scope:
        raise ValueError("Changed engineering limits")
    dependencies = subprocess.check_output(["ldd",str(solver)],text=True)
    if "not found" in dependencies:
        raise ValueError("Unresolved native dependencies")
    libs = [Path(line.split("=>")[1].split()[0]) for line in dependencies.splitlines()
            if "=>" in line and any(n in line.split("=>")[0] for n in ("libacados","libhpipm","libblasfeo"))]
    scripts = ["scripts/landing/_runtime.py", "scripts/landing/native_solve_budget_v1.py",
               "scripts/landing/mpc_wait_value_adapter.py","scripts/landing/otter_validation_v1.py",
               "scripts/rl_games/_isaaclab_launcher.py","docs/landing_v2/mpc_wait_value_m1/adapter/model_profile.json",
               "source/quadcopter_waypoint/quadcopter_waypoint/landing_v2/mpc_wait_value/isaac_bridge.py"]
    files = {str(p):sha(p) for p in [solver,probe,*libs,*(candidate/s for s in scripts)]}
    owner = campaign / ("native_feedback_02" if repeat else "native_coupling_01")
    owner.mkdir(mode=0o700)
    registration = owner / "registration.json"
    out = owner / "run"
    args = ["--registration", str(registration), *mode, "--headless","--device","cpu","--num-envs","1",
            "--profile","combined_warm","--state-source","sensor_emulated","--seed","62200",
            "--video","--output-dir",str(out)]
    deadline = time.time()+360
    # Archive the bytes that define this run; owner reviews can reproduce its exact source after fixes.
    import shutil
    frozen = owner / "source"
    for path in [probe, *(candidate/s for s in scripts)]:
        archive_path = frozen/path.relative_to(candidate)
        archive_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, archive_path)
    write(registration,dict(scope=description["scope"],scenario=description["scene"],budget=budget,
          argv=args,owner_pid=os.getpid(),interpreter=python,deadline_unix=deadline,files=files,
          solver=str(solver),output_dir=str(out),candidate_base=subprocess.check_output(
          ["git","-C",str(candidate),"rev-parse","HEAD"],text=True).strip(),
          purpose="Engineering-only 20 mm near-deck fixture and one actual hover input. Count all native work independently; no scientific branch."))
    env = dict(os.environ,LANDING_V2_WORKER="1",PYTHONDONTWRITEBYTECODE="1",PYTHONUNBUFFERED="1",
               MPC089_SMOKE_REGISTRATION_SHA256=sha(registration))
    started = time.time()
    with (owner/"stdout.log").open("xb") as stdout, (owner/"stderr.log").open("xb") as stderr:
        worker = subprocess.Popen([python,"-B",str(probe),*args],cwd=candidate,env=env,
                                  start_new_session=True,stdout=stdout,stderr=stderr)
        try:
            rc=worker.wait(timeout=deadline-time.time())
        except subprocess.TimeoutExpired:
            os.killpg(worker.pid, signal.SIGTERM)
            try:
                rc=worker.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(worker.pid,signal.SIGKILL)
                rc=worker.wait()
    write(owner/"owner_exit.json",dict(started_unix=started,ended_unix=time.time(),pid=worker.pid,
          returncode=rc,registration_sha256=sha(registration)))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
