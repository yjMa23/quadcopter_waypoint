"""Execute the frozen method-value evaluation through the ordinary public runner."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import traceback

from _runtime import ROOT, bootstrap, launch_worker

BENCH = ROOT / "benchmarks/landing_v2/method_value_v1"
ENVELOPE = ROOT / "benchmarks/landing_v2/envelope_v1/plan.json"


def sha256(path):
    """Return the SHA-256 of a local artifact at path."""
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate_cells(manifest, envelope):
    """Require the original eight candidate cells and exactly the registered controls."""
    screens = [row for row in envelope["rows"] if row["group"] == "screen"]
    compared = {"combined_centered_" + name for name in ("v015", "v025", "h090", "tilt5")}
    expected = [
        dict(method=method, profile=row["profile"], seeds=list(range(4000, 4016)))
        for method in ("candidate", "rules", "fixed-stage", "parent")
        for row in screens if method == "candidate" or row["profile"] in compared
    ]
    if (manifest["cells"] != expected or len(expected) != 20
            or any(row["seeds"] != list(range(4000, 4016)) for row in screens)
            or manifest["budget"]["smoke_planned"] != 0):
        raise ValueError("Method-value cell registration mismatch")


class Journal:
    """Append admission, call, return and terminal records before advancing the runner."""

    def __init__(self, stream, task, attempts_cap=320):
        """Bind the journal, single-row task evidence and session admission limit."""
        self.stream = stream
        self.task = task
        self.attempts_cap = attempts_cap
        self.active = None
        self.invoked = self.returned = 0
        self.attempts = set()

    def record(self, event, **fields):
        """Write one strict JSON event to the exclusive journal."""
        self.stream.write(json.dumps(dict(event=event, **fields), allow_nan=False) + "\n")

    def start(self, spec):
        """Select the registered cell and reset its expected slot index."""
        if self.active is not None:
            raise ValueError("Previous episode still active")
        self.spec = spec
        self.label = f'{spec["method"]}/{spec["profile"]}'
        self.index = 0
        self.record("cell_start", label=self.label, **spec)

    def admit_episode(self, panel, profile, seed):
        """Reserve the next slot within the session cap and fingerprint its realized scene."""
        from quadcopter_waypoint.landing_v2.checkpoint import digest

        key = panel, profile, seed
        if (self.active is not None or key in self.attempts or len(self.attempts) >= self.attempts_cap
                or panel != self.label or profile != self.spec["profile"]
                or seed != self.spec["seeds"][self.index] or seed != int(self.task.scene_seed[0])):
            raise ValueError("Unexpected method-value admission")
        self.active = key
        self.attempts.add(key)
        self.invoked = self.returned = 0
        self.record("admit", label=panel, seed=seed, reserved=250)

        # These fields are sampled after reset and kept outside both policy interfaces.
        state = self.task.get_debug_state()
        initial = {name: state[name][0].tolist() for name in
                   ("robot_pose", "robot_twist", "deck_pose", "deck_twist", "clock")}
        trajectory = {name: getattr(self.task.trajectory, name)[0].tolist() for name in
                      ("origin", "velocity", "amplitude", "omega", "phase")}
        trajectory["profile"] = self.task.trajectory.cfg
        observation = self.task._get_observations()["policy"][0].tolist()
        sensor = dict(mode=self.task.cfg.state_source, latency_s=self.task.cfg.sensor_latency_s,
                      reset_age_s=self.task.estimate.age_s[0].item(), explicit_noise="none")
        if initial["clock"] or any(initial["robot_twist"]) or sensor["reset_age_s"]:
            raise ValueError("Reset/first-packet qualification mismatch")
        fingerprint = digest(dict(initial=initial, trajectory=trajectory, sensor=sensor,
                                  observation=observation))
        self.record("initial", label=panel, seed=seed, initial=initial, trajectory=trajectory,
                    observation=observation, sensor=sensor, fingerprint=fingerprint)

    def evaluation_step(self, panel, profile, seed, returned):
        """Count the public call before invocation and its four solved samples on return."""
        if (panel, profile, seed) != self.active:
            raise ValueError("Transition without active admission")
        if returned:
            if self.invoked != self.returned + 1:
                raise ValueError("Transition return without outstanding call")
            self.returned += 1
        else:
            if self.invoked != self.returned or self.invoked >= 250:
                raise ValueError("Transition cap or outstanding call")
            self.invoked += 1
        self.record("return" if returned else "invoke", label=panel, seed=seed, step=self.invoked)
        if returned and len(self.task.extras["physics"]) != 4:
            raise ValueError("Expected four solved physics samples per public step")

    def finish_episode(self, panel, profile, seed, success):
        """Keep the task's original terminal row, including every strategy failure."""
        row, = self.task.extras["episodes"]
        if ((panel, profile, seed) != self.active or row["success"] != success
                or self.invoked != self.returned):
            raise ValueError("Method-value terminal evidence mismatch")
        self.record("terminal", label=panel, seed=seed, row=row, transitions=self.returned)
        self.active = None
        self.index += 1


def verify_runtime(args, task, manifest, manifest_path=BENCH / "manifest.json"):
    """Return runtime evidence after checking the CPU backend and frozen manifest/source."""
    import isaaclab

    installed = Path(isaaclab.__file__).resolve().parent
    sdk = ["git", "-C", str(installed)]
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    sdk_commit = subprocess.check_output([*sdk, "rev-parse", "HEAD"], text=True).strip()
    if (sdk_commit != manifest["isaaclab_commit"]
            or subprocess.check_output([*sdk, "status", "--porcelain"])
            or not args.headless or args.video or task.sim.has_gui()
            or args.device != "cpu" or task.device != "cpu" or task.num_envs != 1
            or args.seed != manifest.get("launch_seed", 4000)
            or args.profile != manifest.get("launch_profile", "combined_warm")
            or args.output_dir != Path(manifest["output"])
            or sys.executable != manifest["interpreter"]
            or task.cfg.state_source != "sensor_emulated"
            or task.cfg.sensor_latency_s != manifest["pairing"]["sensor_latency_s"]
            or task.cfg.observation_noise_model is not None or task.cfg.action_noise_model is not None
            or (task.physics_dt, task.step_dt, task.cfg.episode_length_s, task.max_episode_length,
                task.evaluator.durations) != (.01, .04, 10., 250, (.12, .40, 1.))):
        raise ValueError("Method-value runtime does not match frozen reset/physics qualification")
    subprocess.run(["git", "diff", "--quiet", manifest["qualified_source"], "--",
                    "source", "configs", "scripts/landing/_runtime.py"], check=True, cwd=ROOT)
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--",
                    "scripts/landing/method_value_v1.py", str(manifest_path)],
                   check=True, cwd=ROOT)
    for path, expected in {**manifest["config_sha256"], **manifest["evidence_sha256"]}.items():
        if sha256(ROOT / path) != expected:
            raise ValueError(f"Frozen evidence/config mismatch: {path}")
    return dict(source_commit=head, isaaclab_commit=sdk_commit, isaaclab=str(installed),
                interpreter=sys.executable, interpreter_version=sys.version,
                manifest_sha256=sha256(manifest_path),
                argv=sys.argv, config=task.cfg.to_dict())


def policy_identity(policy):
    """Hash the exact model, actor input RMS and separate value RMS with the archive algorithm."""
    from quadcopter_waypoint.landing_v2.checkpoint import digest

    return dict(model_and_rms_sha256=digest(policy.model.state_dict()),
                actor_input_rms_sha256=digest(policy.model.running_mean_std.state_dict()),
                value_rms_sha256=digest(policy.model.value_mean_std.state_dict()),
                strict_loader=policy.validation)


def load_policy(spec, expected, actor_rms):
    """Strict-load a verified frozen checkpoint without either compatibility override."""
    from quadcopter_waypoint.landing_v2.checkpoint import FrozenPolicy

    if sha256(spec["path"]) != spec["sha256"]:
        raise ValueError(f'Frozen checkpoint changed: {spec["path"]}')
    policy = FrozenPolicy(spec["path"], expected=expected)
    identity = policy_identity(policy)
    if (identity["actor_input_rms_sha256"] != actor_rms
            or any(identity[key] != spec[key] for key in ("model_and_rms_sha256", "value_rms_sha256"))):
        raise ValueError(f'Frozen model or RMS mismatch: {spec["path"]}')
    return policy, identity


def run(env, args, manifest, journal):
    """Execute each preregistered cell once with the original env and public policy interfaces."""
    from quadcopter_waypoint.landing_v2.baselines import FixedStagePolicy
    from quadcopter_waypoint.landing_v2.checkpoint import metadata
    from quadcopter_waypoint.landing_v2.runner import evaluate

    task = env.unwrapped
    registered = manifest["policies"]
    expected = metadata(task.cfg.to_dict())
    candidate, candidate_id = load_policy(registered["candidate"], expected,
                                          registered["actor_input_rms_sha256"])
    journal.record("policy", method="candidate", **candidate_id)
    parent = None
    parent_issue = None
    try:
        parent, parent_id = load_policy(registered["parent"], expected,
                                        registered["actor_input_rms_sha256"])
        journal.record("policy", method="parent", **parent_id)
    except Exception as error:
        parent = None
        parent_issue = repr(error)
        journal.record("parent_blocked", error=parent_issue, traceback=traceback.format_exc())
    policies = {"candidate": candidate, "rules": "rules",
                "fixed-stage": FixedStagePolicy(candidate), "parent": parent}
    task.envelope_diagnostics = True
    for spec in manifest["cells"]:
        method, profile, seeds = (spec[k] for k in ("method", "profile", "seeds"))
        if policies[method] is None:
            continue
        journal.start(spec)
        destination = args.output_dir / journal.label
        if destination.exists():
            raise FileExistsError(destination)
        evaluate(env, profile, policies[method], len(seeds), seeds[0], destination,
                 ledger=journal, panel=journal.label)
        journal.record("cell_end", label=journal.label)
    if policy_identity(candidate) != candidate_id or (parent and policy_identity(parent) != parent_id):
        raise ValueError("Frozen model or RMS changed during evaluation")
    journal.record("session_end", attempts=len(journal.attempts), parent_issue=parent_issue)
    return dict(run_completed=True, attempts=len(journal.attempts), parent_issue=parent_issue)


def main():
    """Launch one Kit worker and persist its completion independently of process exit."""
    launch_worker("evaluation")
    args, app, env = bootstrap()
    result = dict(run_completed=False)
    try:
        manifest = json.loads((BENCH / "manifest.json").read_text())
        with (args.output_dir / "events.jsonl").open("x", buffering=1) as stream:
            journal = Journal(stream, env.unwrapped)
            try:
                validate_cells(manifest, json.loads(ENVELOPE.read_text()))
                runtime = verify_runtime(args, env.unwrapped, manifest)
                journal.record("runtime", **json.loads(json.dumps(runtime, default=str)))
                result = run(env, args, manifest, journal)
            except Exception as error:
                journal.record("technical_error", error=repr(error), traceback=traceback.format_exc())
                raise
    except Exception as error:
        result["error"] = repr(error)
        traceback.print_exc()
    finally:
        (args.output_dir / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
        env.close()
        app.close()


if __name__ == "__main__":
    main()
