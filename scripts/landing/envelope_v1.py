"""Run only the preregistered envelope-v1 cells through the public evaluation runner."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics

from quadcopter_waypoint.landing_v2.runner import evaluate

ROOT = Path("outputs/landing_v2/envelope_v1")
PLAN = Path("benchmarks/landing_v2/envelope_v1/plan.json")
CHECKPOINT_SHA = "1dc03e8b91227b6ab3c5fe60fbe347363e39e8be18b053c881f815bcd8d34b56"
FATAL_FLAGS = ("ground_slab_contact", "hard_deck_contact", "missed_deck_footprint",
               "world_height_low", "world_height_high", "world_radius_exceeded")


def verify(args, task):
    """Return the preregistration after checking frozen CPU, policy, config, and budget settings."""
    plan = json.loads(PLAN.read_text())
    if (Path(args.output_dir) != ROOT / "evaluation" or args.policy != "checkpoint"
            or args.checkpoint is None or args.checkpoint.resolve() != Path(plan["checkpoint"])
            or args.stage_mode != "learned" or args.log_mode != "eval" or not args.headless
            or args.device != "cpu" or task.device != "cpu" or task.num_envs != 1
            or task.cfg.state_source != "sensor_emulated" or args.profile != "combined_warm"
            or args.seed != plan["rows"][0]["seeds"][0] or args.episodes != 32
            or any((args.profiles, args.compare_checkpoints, args.matrix, args.video, args.dev_easy,
                    args.reward_check, args.experiment, args.panel))
            or (task.physics_dt, task.step_dt, task.cfg.episode_length_s, task.max_episode_length)
            != (.01, .04, 10., 250) or task.evaluator.durations != (.12, .40, 1.0)):
        raise ValueError("Envelope-v1 runtime arguments or resolved contract mismatch")
    if hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() != CHECKPOINT_SHA:
        raise ValueError("Envelope-v1 checkpoint SHA256 mismatch")
    for name, sha in plan["config_sha256"].items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != sha:
            raise ValueError(f"Envelope-v1 configuration changed: {name}")
    counts = Counter()
    for row in plan["rows"]:
        counts[row["group"]] += len(row["seeds"])
    if counts != {"diagnostic": 4, "nominal": 256, "screen": 128}:
        raise ValueError("Envelope-v1 registration count mismatch")
    return plan


class SafetyStop(Exception):
    """End the current cell after journaling an unexpected physical safety outcome."""


class PublicAction:
    """Play one registered constant normalized action for the slab-exterior negative only."""

    def __init__(self, values):
        """Keep the registered four action components for public inference."""
        self.values = values

    def action(self, observation):
        """Return the fixed action with the public observation's shape convention and device."""
        return observation.new_tensor([self.values])


class Evidence:
    """Write an append-only single-run journal using evaluate's episode and step hooks."""

    def __init__(self, stream, task):
        """Bind one line-buffered stream and the single CPU environment for read-only evidence."""
        self.stream = stream
        self.task = task
        self.active = None
        self.rows = {}
        self.initial = {}
        self.fatal = None

    def record(self, event, **fields):
        """Append an event and its evidence to the exclusive execution journal."""
        self.stream.write(json.dumps(dict(event=event, **fields), allow_nan=False) + "\n")

    def start(self, spec):
        """Set the registered cell before reset and record its requested scenes."""
        self.spec = spec
        self.rows[spec["label"]] = []
        self.record("cell_start", **spec)

    def admit_episode(self, panel, profile, seed):
        """Reserve 250 transitions before public inference for the next exact registered seed."""
        expected = len(self.rows[panel])
        if (self.active is not None or panel != self.spec["label"] or profile != self.spec["profile"]
                or seed != self.spec["seeds"][expected] or seed != int(self.task.scene_seed[0])):
            raise ValueError("Envelope-v1 unexpected episode admission")
        self.active = (panel, profile, seed)
        self.invoked = self.returned = 0
        self.fatal = None
        self.record("admit", label=panel, seed=seed, reserved=250)
        if self.spec["group"] == "diagnostic":
            state = self.task.get_debug_state()
            estimate = self.task.estimate
            self.initial[panel] = dict(
                **{name: state[name][0].tolist()
                   for name in ("robot_pose", "robot_twist", "deck_pose", "deck_twist")},
                relative_error_m=estimate.contact.e_d[0].tolist(),
                relative_velocity_mps=estimate.contact.u_d[0].tolist(),
                observation=self.task._get_observations()["policy"][0].tolist(),
            )
            self.record("initial", label=panel, **self.initial[panel])

    def evaluation_step(self, panel, profile, seed, returned):
        """Journal a policy call or return and read its first solved fatal predicate, if any."""
        if (panel, profile, seed) != self.active:
            raise ValueError("Envelope-v1 step without matching admission")
        if returned:
            self.returned += 1
        else:
            if self.invoked != self.returned or self.invoked >= 250:
                raise ValueError("Envelope-v1 transition cap or outstanding call")
            self.invoked += 1
        self.record("return" if returned else "invoke", label=panel, seed=seed, step=self.invoked)
        if returned:
            samples = self.task.extras["physics"]
            if len(samples) != 4:
                raise ValueError("Envelope-v1 expected four solved samples per public step")
            if self.fatal is None:
                for sample in samples:
                    if sample["fatal"][0]:
                        self.fatal = {name: sample[name][0] for name in FATAL_FLAGS + (
                            "robot_xy_from_origin_m", "robot_z_m", "world_radius_m",
                            "ground_slab_force_n", "contact", "force", "error"
                        )}
                        self.fatal["physics_sample"] = (self.returned - 1) * 4 + samples.index(sample) + 1
                        break

    def finish_episode(self, panel, profile, seed, success):
        """Persist the terminal row before making safety and strict success-chain decisions."""
        row, = self.task.extras["episodes"]
        if self.active != (panel, profile, seed) or row["success"] != success:
            raise ValueError("Envelope-v1 terminal evidence mismatch")
        saved = dict(row, transitions=self.returned, first_fatal=self.fatal)
        self.rows[panel].append(saved)
        self.record("terminal", label=panel, seed=seed, row=saved)
        self.active = None
        if (row["reason"] not in {"deadline", "success", "fatal", "premature_estimated_handover",
                                 "contact_lost_during_unload", "retention_failed", "control_abort"}
                or row["success_event_count"] != int(success)
                or row["failure_event_count"] != int(not success)
                or (success and (row["support_s"] < .12 - 1e-9 or row["unload_s"] < .40 - 1e-9
                                 or row["retention_s"] < 1. - 1e-9))):
            raise ValueError("Envelope-v1 inconsistent original terminal or success-chain evidence")
        if (self.spec["group"] != "diagnostic"
                and (row["reason"] not in {"success", "deadline"} or row["control_abort"])):
            raise SafetyStop(row["reason"])


def cell(env, policy, evidence, spec, output, threshold):
    """Run one registered profile/seed cell in a fresh directory and return its gate decision."""
    label, profile, seeds = (spec[k] for k in ("label", "profile", "seeds"))
    destination = output / label
    if destination.exists():
        raise FileExistsError(f"Refusing to reuse evaluation result directory: {destination}")
    evidence.start(spec)
    if "public_action" in spec:
        policy = PublicAction(spec["public_action"])
    safety = None
    try:
        evaluate(env, profile, policy, len(seeds), seeds[0], destination,
                 ledger=evidence, panel=label)
    except SafetyStop as exc:
        safety = str(exc)
    rows = evidence.rows[label]
    successes = sum(row["success"] for row in rows)
    passed = safety is None and len(rows) == len(seeds) and successes >= threshold
    result = dict(label=label, attempts=len(rows), successes=successes, safety=safety,
                  passed=passed)
    evidence.record("cell_end", **result)
    print(json.dumps(result), flush=True)
    return result


def verify_scene(evidence, policy, gates):
    """Check centered initial-state equivalence and the actual outside-slab miss evidence."""
    import torch

    left, right = (evidence.initial[key] for key in ("pair_original", "pair_centered"))
    def difference(a, b):
        """Return maximum absolute component difference between same-shaped vectors."""
        return float((torch.as_tensor(a, dtype=torch.float64)
                      - torch.as_tensor(b, dtype=torch.float64)).abs().max())

    relative_errors = {key: difference(left[key], right[key]) for key in (
        "relative_error_m", "relative_velocity_mps", "robot_twist", "deck_twist"
    )}
    for key in ("robot_pose", "deck_pose"):
        relative_errors[key + "_z_and_rotation"] = difference(left[key][2:], right[key][2:])
    relative_errors["robot_minus_deck_pose_xy"] = difference(
        [a - b for a, b in zip(left["robot_pose"][:2], left["deck_pose"][:2])],
        [a - b for a, b in zip(right["robot_pose"][:2], right["deck_pose"][:2])],
    )
    obs_a, obs_b = (torch.tensor([row["observation"]]) for row in (left, right))
    action_a, action_b = (policy.action(obs)[0].tolist() for obs in (obs_a, obs_b))
    obs_error = difference(obs_a, obs_b)
    action_error = difference(action_a, action_b)
    pair = [evidence.rows[key][0] for key in ("pair_original", "pair_centered")]
    high = evidence.rows["high_speed"][0]
    negative = evidence.rows["slab_negative"][0]
    miss = negative["first_fatal"]
    checks = dict(
        relative=max(relative_errors.values()) <= gates["pair_initial_relative_atol"],
        zero_robot_twist=not any(left["robot_twist"] + right["robot_twist"]),
        observed_39d=obs_a.shape == obs_b.shape == (1, 39)
        and obs_error <= gates["pair_initial_observation_atol"],
        deterministic_4d=len(action_a) == len(action_b) == 4
        and action_error <= gates["pair_initial_action_atol"],
        pair_safe=all(row["reason"] in {"success", "deadline"} and not row["control_abort"]
                      for row in pair),
        pair_same_outcome=pair[0]["success"] == pair[1]["success"],
        pair_time=abs(pair[0]["elapsed_s"] - pair[1]["elapsed_s"]) <= gates["pair_max_time_delta_s"],
        high_safety=high["reason"] in {"success", "deadline"} and not high["control_abort"],
        outside_slab_miss=bool(
            negative["reason"] == "fatal" and not negative["first_contact_seen"] and miss
            and [flag for flag in FATAL_FLAGS if miss[flag]] == ["missed_deck_footprint"]
            and max(map(abs, miss["robot_xy_from_origin_m"])) > 1.12
            and miss["world_radius_m"] < 2.5
        ),
    )
    return dict(passed=all(checks.values()), checks=checks, relative_errors=relative_errors,
                observation_max_abs_delta=obs_error, action_max_abs_delta=action_error,
                observed_actions=[action_a, action_b], negative_fatal=miss)


def compare_screen_baselines(original, centered, gates):
    """Return same-seed outcome, completion time, and first-contact equivalence for the two cells."""
    if len(original) != 16 or len(centered) != 16:
        return dict(passed=False, reason="incomplete_baseline_cell")
    deltas = []
    contact_deltas = []
    changes = []
    for a, b in zip(original, centered, strict=True):
        if a["scenario_seed"] != b["scenario_seed"]:
            raise ValueError("Centering comparison must pair identical scenario seeds")
        if a["reason"] != b["reason"] or a["first_contact_seen"] != b["first_contact_seen"]:
            changes.append(a["scenario_seed"])
        ta, tb = (row["elapsed_s"] if row["success"] else 10. for row in (a, b))
        deltas.append(tb - ta)
        if a["first_contact_seen"] and b["first_contact_seen"]:
            contact_deltas.append(b["first_contact_s"] - a["first_contact_s"])
    mean = statistics.mean(deltas)
    largest = max(map(abs, deltas))
    contact_max = max(map(abs, contact_deltas), default=0.)
    passed = (not changes and abs(mean) <= gates["pair_abs_mean_time_delta_s"]
              and largest <= gates["pair_max_time_delta_s"]
              and contact_max <= gates["pair_max_contact_delta_s"])
    return dict(passed=passed, mean_time_delta_s=mean, max_abs_time_delta_s=largest,
                max_abs_first_contact_delta_s=contact_max, changed_seeds=changes,
                paired_time_deltas_s=deltas, paired_contact_deltas_s=contact_deltas)


def run(env, policy, plan, output):
    """Execute four diagnostics, nominal acceptance, then screen cells in disjoint directories."""
    env.unwrapped.envelope_diagnostics = True
    gates = plan["gates"]
    specs = plan["rows"]
    status = "COMPLETE"
    with (output / "events.jsonl").open("x", buffering=1) as stream:
        evidence = Evidence(stream, env.unwrapped)
        evidence.record("frozen_policy", validation=policy.validation)
        for spec in specs[:4]:
            cell(env, policy, evidence, spec, output, 1)
        scene = verify_scene(evidence, policy, gates)
        evidence.record("scene_validation", **scene)
        print(json.dumps(dict(scene_validation=scene), ensure_ascii=False), flush=True)
        nominal = []
        for spec in specs[4:8]:
            nominal.append(cell(env, policy, evidence, spec, output, gates["nominal_successes"]))
            if nominal[-1]["safety"]:
                break
        if len(nominal) != 4 or not all(result["passed"] for result in nominal):
            status = "NOMINAL_NOT_ACCEPTED"
        elif not scene["passed"]:
            status = "SCENE_VALIDATION_BLOCKED"
        else:
            # The screen also contains combined_warm. Keep its journal key and artifacts distinct.
            baseline, translated, *variants = [dict(spec, label="screen_" + spec["label"])
                                               for spec in specs[8:]]
            original = cell(env, policy, evidence, baseline, output, gates["screen_successes"])
            centered = None
            if not original["safety"]:
                centered = cell(env, policy, evidence, translated, output, gates["screen_successes"])
            pairing = compare_screen_baselines(evidence.rows[baseline["label"]],
                                               evidence.rows.get(translated["label"], []), gates)
            evidence.record("screen_pairing", **pairing)
            if not pairing["passed"] or original["safety"] or centered is None or centered["safety"]:
                status = "SCENE_VALIDATION_BLOCKED"
            else:
                screen = {spec["profile"]: spec for spec in variants}
                for first, second in plan["axes"]:
                    if cell(env, policy, evidence, screen[first], output, gates["screen_successes"])["passed"]:
                        cell(env, policy, evidence, screen[second], output, gates["screen_successes"])
        evidence.record("session_end", status=status)
    return dict(run_completed=True, envelope_status=status)
