"""Run the preregistered stage confirmation on the qualified public-step evaluation path."""

import json
import subprocess
import traceback

from _runtime import ROOT, bootstrap, launch_worker
from method_value_v1 import Journal, load_policy, policy_identity, verify_runtime

BENCH = ROOT / "benchmarks/landing_v2/stage_confirmation_v1"
MANIFEST = BENCH / "manifest.json"
PROFILES = ("combined_centered_h090", "combined_centered_tilt5")
METHODS = ("candidate", "fixed-stage", "rules")


def validate_registration(manifest):
    """Reject any change in the frozen scope, run order, disjoint seeds or resource caps."""
    cells = [
        dict(method=method, profile=profile, seeds=list(range(first, first + 32)))
        for profile, first in zip(PROFILES, (60000, 60032)) for method in METHODS
    ]
    budget = dict(formal=192, smoke_planned=0, technical_cap=4, attempts_cap=196,
                  steps_per_attempt=250, transition_cap=49000, training=0, teacher=0, bc=0)
    if (manifest["cells"] != cells or manifest["budget"] != budget
            or manifest["launch_seed"] != 60000 or manifest["launch_profile"] != PROFILES[0]):
        raise ValueError("Stage-confirmation registration mismatch")


class PairedJournal(Journal):
    """Keep old admission accounting and reject a changed exogenous scenario before env.step."""

    def __init__(self, stream, task, profiles):
        """Bind the primary session, expected profiles and first realizations of each seed."""
        super().__init__(stream, task, attempts_cap=192)
        self.profiles = profiles
        self.scenes = {}

    def record(self, event, **fields):
        """Record evidence first, then verify each reset realization against its paired seed."""
        super().record(event, **fields)
        if event == "initial":
            _, profile = fields["label"].split("/")
            if fields["trajectory"]["profile"] != self.profiles[profile]:
                raise ValueError(f"Resolved profile differs from the frozen registration: {profile}")
            fingerprint = fields["fingerprint"]
            paired = self.scenes.setdefault((profile, fields["seed"]), fingerprint)
            if paired != fingerprint:
                raise ValueError(f'Paired scene fingerprint mismatch: {profile}/{fields["seed"]}')


def run(env, args, manifest, journal):
    """Evaluate the six frozen batches without altering dynamics, agent or causal sensing."""
    from quadcopter_waypoint.landing_v2.baselines import FixedStagePolicy
    from quadcopter_waypoint.landing_v2.checkpoint import metadata
    from quadcopter_waypoint.landing_v2.runner import evaluate

    task = env.unwrapped
    runtime = verify_runtime(args, task, manifest, MANIFEST)
    expected = metadata(task.cfg.to_dict())
    hashes = {key: expected[key] for key in manifest["runtime_hashes"]}
    model = dict(mass_kg=float(task.mass), gravity_mps2=list(task.cfg.sim.gravity))
    if hashes != manifest["runtime_hashes"] or model != manifest["model"]:
        raise ValueError("Resolved control, physics or vehicle model differs from the manifest")
    journal.record("runtime", **json.loads(json.dumps(runtime, default=str)),
                   runtime_hashes=hashes, model=model)

    spec = manifest["policies"]
    candidate, identity = load_policy(spec["candidate"], expected, spec["actor_input_rms_sha256"])
    journal.record("policy", method="candidate", **identity)
    policies = {"candidate": candidate, "fixed-stage": FixedStagePolicy(candidate), "rules": "rules"}
    task.envelope_diagnostics = True

    for cell in manifest["cells"]:
        method, profile, seeds = (cell[key] for key in ("method", "profile", "seeds"))
        journal.start(cell)
        destination = args.output_dir / journal.label
        if destination.exists():
            raise FileExistsError(destination)
        evaluate(env, profile, policies[method], len(seeds), seeds[0], destination,
                 ledger=journal, panel=journal.label)
        journal.record("cell_end", label=journal.label)
    if policy_identity(candidate) != identity or len(journal.attempts) != manifest["budget"]["formal"]:
        raise ValueError("Frozen weights changed or the planned admissions are incomplete")
    journal.record("session_end", attempts=len(journal.attempts))
    return dict(run_completed=True, attempts=len(journal.attempts))


def main():
    """Start one protected Kit worker and retain exclusive admission and completion evidence."""
    launch_worker("evaluation")
    args, app, env = bootstrap()
    result = dict(run_completed=False)
    try:
        manifest = json.loads(MANIFEST.read_text())
        with (args.output_dir / "events.jsonl").open("x", buffering=1) as stream:
            journal = PairedJournal(stream, env.unwrapped, manifest["profiles"])
            try:
                validate_registration(manifest)
                subprocess.run(["git", "diff", "--quiet", "HEAD", "--",
                                "scripts/landing/stage_confirmation_v1.py", str(BENCH)],
                               check=True, cwd=ROOT)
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
