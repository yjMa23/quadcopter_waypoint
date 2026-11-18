"""Run the registered reset probes or the gated, finite CPU evaluation using the original runner."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import traceback

BENCH = Path(__file__).resolve().parent
ROOT = BENCH.parents[2]
OUT = ROOT / "outputs/landing_v2/reset_consistency_v1"
MANIFEST = json.loads((BENCH / "manifest.json").read_text())
sys.path.insert(0, str(ROOT / "scripts/landing"))
from _runtime import bootstrap, launch_worker


def options(parser):
    """Restrict the worker to one named registered session."""
    parser.add_argument("--session", choices=("before_n1", "before_n16", "after_n1",
                                              "after_n16", "nominal"), required=True)


class Journal:
    """Track actual vector advances and every task reset, including automatic and failed calls."""

    def __init__(self, task, session, output):
        """Install passive reset/step accounting, enforcing cumulative reservation before each call."""
        self.task = task
        self.session = session
        self.stream = (output / "ledger.jsonl").open("x", buffering=1)
        self.totals = Counter()
        self.attempts = 0
        self.active = None
        self.chunk = None
        self.rows = []
        self.probe = None
        self.physics_calls = self.physics_returns = 0
        for path in OUT.glob("*/ledger.jsonl"):
            if path.parent == output:
                continue
            for line in path.read_text().splitlines():
                event = json.loads(line)
                if event["event"] == "step_invoke":
                    self.totals["all"] += event["envs"]
                    if path.parent.name != "nominal":
                        self.totals["diagnostic"] += event["envs"]
                if event["event"] == "attempt":
                    self.attempts += 1
        step, reset, physics = task.step, task._reset_idx, task.sim.step

        def solve(*args, **kwargs):
            """Count SDK solves inside the normal public step, including partial exceptions."""
            self.physics_calls += 1
            result = physics(*args, **kwargs)
            self.physics_returns += 1
            return result

        def advance(action):
            """Reserve vector rows before stepping and persist actual completed solves afterward."""
            n = task.num_envs
            limits = MANIFEST["budget"]
            if self.totals["all"] + n > limits["total_transitions"]:
                raise RuntimeError("Total transition cap")
            if session == "nominal":
                if self.active is None or self.active["transitions"] >= task.max_episode_length:
                    raise RuntimeError("Nominal step without available attempt budget")
                self.active["transitions"] += n
            else:
                if self.totals["diagnostic"] + n > limits["diagnostic_transitions"]:
                    raise RuntimeError("Diagnostic transition cap")
                self.totals["diagnostic"] += n
            self.totals["all"] += n
            self.physics_calls = self.physics_returns = 0
            self.record("step_invoke", envs=n, attempt=self.attempt_key(), **self.clock())
            returned = False
            try:
                result = step(action)
                returned = True
                return result
            finally:
                self.record("step_exit", envs=n, returned=returned, attempt=self.attempt_key(),
                            physics_calls=self.physics_calls, physics_returns=self.physics_returns,
                            **self.clock())

        def reset_indexed(ids):
            """Record actual selected row order and elapsed simulator time across the reset."""
            ids = task.robot._ALL_INDICES if ids is None else ids
            values = ids.tolist()
            before = self.clock()
            self.record("reset_invoke", ids=values, attempt=self.attempt_key(), **before)
            returned = False
            try:
                result = reset(ids) if self.probe is None else self.probe.on_reset(reset, ids)
                returned = True
                return result
            finally:
                self.record("reset_exit", ids=values, returned=returned, attempt=self.attempt_key(),
                            **self.clock())
                if returned and self.clock() != before:
                    raise ValueError("Reset advanced physics time")

        task.step, task._reset_idx, task.sim.step = advance, reset_indexed, solve
        self.record("start", runtime_version=session, **self.clock())

    def record(self, event, **fields):
        """Append JSON evidence immediately to preserve interrupted calls."""
        self.stream.write(json.dumps(dict(event=event, **fields), allow_nan=False) + "\n")

    def clock(self):
        """Return independent task solve counter and simulation time."""
        return dict(physics_counter=self.task._sim_step_counter, sim_time_s=self.task.sim.current_time)

    def attempt_key(self):
        """Identify the active nominal profile/seed for reset and transition evidence."""
        return None if self.active is None else [self.active["profile"], self.active["scenario_seed"]]

    def start_attempt(self, panel, profile, seed):
        """Reserve a registered nominal attempt once, before the first call that can fail."""
        if self.attempts >= MANIFEST["budget"]["nominal_attempts"]:
            raise RuntimeError("Nominal attempt cap")
        self.active = dict(panel=panel, profile=profile, scenario_seed=seed, transitions=0,
                           first_fatal=None, admitted=False)
        self.attempts += 1
        self.record("attempt", **self.active)

    def admit_episode(self, panel, profile, seed):
        """Verify the formal runner reached the next registered seed before policy inference."""
        expected = self.chunk[len(self.rows)]
        if seed != expected or seed != int(self.task.scene_seed[0]):
            raise ValueError("Nominal seed order or live scene mismatch")
        if self.active is None:
            self.start_attempt(panel, profile, seed)
        if self.attempt_key() != [profile, seed] or self.active["admitted"]:
            raise ValueError("Duplicate or mismatched nominal admission")
        self.active["admitted"] = True
        self.record("admit", panel=panel, profile=profile, scenario_seed=seed)

    def evaluation_step(self, panel, profile, seed, returned):
        """Read solved rows from the original runner hook and record the first fatal sample."""
        from envelope_v1 import FATAL_FLAGS

        if self.attempt_key() != [profile, seed] or self.active["panel"] != panel:
            raise ValueError("Step outside admitted episode")
        if not returned:
            return
        samples = self.task.extras["physics"]
        if len(samples) != MANIFEST["runtime"]["decimation"]:
            raise ValueError("Solved sample count mismatch")
        if self.active["first_fatal"] is None:
            for sample in samples:
                if sample["fatal"][0]:
                    self.active["first_fatal"] = {key: sample[key][0] for key in FATAL_FLAGS}
                    break

    def finish_episode(self, panel, profile, seed, success):
        """Save the original terminal row before releasing the current attempt."""
        row, = self.task.extras["episodes"]
        if self.attempt_key() != [profile, seed] or self.active["panel"] != panel or row["success"] != success:
            raise ValueError("Mismatched nominal terminal row")
        saved = dict(row, transitions=self.active["transitions"], first_fatal=self.active["first_fatal"])
        self.rows.append(saved)
        self.record("terminal", panel=panel, profile=profile, row=saved)
        self.active = None


def max_delta(left, right):
    """Return a finite maximum absolute component difference or fail on malformed samples."""
    if left.shape != right.shape:
        raise ValueError("Mismatched evidence shape")
    delta = (left.double() - right.double()).abs()
    if not delta.isfinite().all():
        raise ValueError("Nonfinite comparison evidence")
    return float(delta.max())


def nested_values(prefix, obj, n):
    """Yield row-shaped control or timer tensors for exact indexed isolation checks."""
    import torch

    return {f"{prefix}.{key}": value.clone() for key, value in vars(obj).items()
            if isinstance(value, torch.Tensor) and value.ndim and len(value) == n}


class ResetProbe:
    """Capture the actual reset packet and the returned observation used for u020 inference."""

    def __init__(self, env, policy, journal):
        """Hook reset sensor packets without refreshing, rebuilding, or changing observations."""
        self.env, self.task, self.policy = env, env.unwrapped, policy
        self.journal = journal
        journal.probe = self
        self.records = []
        self.label = None
        self.packet = None
        self.isolation = {}
        self.history = {}
        self.config = MANIFEST["diagnosis"]
        self.tol = MANIFEST["tolerances"]
        sensor_packet = self.task._sensor_packet

        def record_packet(now, latency=0.0, ids=None):
            """Copy public/native state only after the real reset packet has sampled it."""
            packet = sensor_packet(now, latency=latency, ids=ids)
            if ids is not None:
                if self.packet is not None:
                    raise ValueError("Multiple reset packets in a single probe")
                task = self.task
                self.packet = dict(
                    ids=ids.clone(), packet=packet,
                    robot_pose=task.robot.root_physx_view.get_root_transforms().clone(),
                    robot_twist=task.robot.root_physx_view.get_root_velocities().clone(),
                    deck_pose=task.deck.root_physx_view.get_transforms().clone(),
                    deck_twist=task.deck.root_physx_view.get_velocities().clone(),
                    root_link_twist=task.robot.data.root_link_vel_w.clone(),
                )
            return packet

        self.task._sensor_packet = record_packet

    def snapshot(self):
        """Clone native state, reset-sensitive buffers, controller memory and clocks for isolation."""
        task, n = self.task, self.task.num_envs
        data = task.get_debug_state()
        data["root_link_twist"] = task.robot.data.root_link_vel_w.clone()
        data["joints"] = task.robot.root_physx_view.get_dof_positions().clone()
        data["joint_twist"] = task.robot.root_physx_view.get_dof_velocities().clone()
        for name in ("memory", "driver", "trajectory", "supervisor", "evaluator", "executor", "provider"):
            data.update(nested_values(name, getattr(task, name), n))
        data.update(nested_values("env", task, n))
        return data

    def isolate(self, before, ids, scope):
        """Compare every captured unselected row across the requested reset scope."""
        import torch

        keep = torch.ones(self.task.num_envs, dtype=torch.bool)
        keep[ids] = False
        after = self.snapshot()
        deltas = {key: max_delta(value[keep], after[key][keep])
                  for key, value in before.items() if key in after}
        self.isolation[scope] = dict(unselected=int(keep.sum()), deltas=deltas,
                                     changed=[key for key, delta in deltas.items() if delta])

    def on_reset(self, reset, ids):
        """Bracket actual partial reset, including inside the SDK's automatic step path."""
        partial = len(ids) < self.task.num_envs
        before = self.snapshot() if partial else None
        result = reset(ids)
        if partial:
            self.isolate(before, ids, "task_reset")
        return result

    def seed_history(self, name):
        """Set distinct public link twists and read the live cache before the target reset."""
        import torch

        state = torch.tensor(self.config["history_" + name]) if name else torch.zeros(6)
        ids = torch.arange(self.task.num_envs)
        desired = state * (1 + ids[:, None] / 32)
        self.task.robot.write_root_link_velocity_to_sim(desired, ids)
        link = self.task.robot.data.root_link_vel_w.clone()
        native = self.task.robot.root_physx_view.get_root_velocities().clone()
        if max_delta(link, desired) > self.tol["twist"]:
            raise ValueError("Failed to prime the public root link cache")
        self.history = dict(label=name or "zero", link=link.tolist(), native=native.tolist())

    def expected(self, ids, profile):
        """Compute the nominal absolute CPU pose independently of the sampled body/deck cache."""
        import torch
        from quadcopter_waypoint.landing_v2.motion import DeckTrajectory
        sys.path.insert(0, str(BENCH.parent / "envelope_v1"))
        from prepare import initial_root

        seeds = [self.config["seeds"][i] for i in ids.tolist()]
        trajectory = DeckTrajectory(len(ids), "cpu", profile)
        trajectory.reset(torch.arange(len(ids)), seeds, self.task.terrain.env_origins[ids])
        deck, _ = trajectory.sample(torch.zeros(len(ids), dtype=torch.float64))
        robot = torch.cat((initial_root(trajectory, seeds), deck.new_tensor([0, 0, 0, 1]).repeat(len(ids), 1)), -1)
        return seeds, robot, deck[:, [0, 1, 2, 4, 5, 6, 3]]

    def capture(self, label, history, order, run, auto=False):
        """Use the real reset/step return for inference and archive packet, state and checks."""
        import torch

        self.packet = None
        self.isolation = {}
        task = self.task
        before = self.journal.clock()
        ids = torch.as_tensor(order)
        outside = self.snapshot() if not auto and len(order) < task.num_envs else None
        obs = run()
        if outside is not None:
            self.isolate(outside, ids, "public_reset_and_forward")
        after = self.journal.clock()
        sampled = self.packet
        packet, actual_ids = sampled["packet"], sampled["ids"]
        action = self.policy.action(obs)
        seeds, robot, deck = self.expected(ids, task.cfg.profile)
        packet_fields = dict(
            **{key + "_" + field: value[ids].tolist()
               for key in ("body", "deck") for field, value in vars(getattr(packet, key)).items()},
            imu_acc_w=packet.imu_acc_w[ids].tolist(), predicted_acc_w=packet.predicted_acc_w[ids].tolist(),
            valid=packet.valid.tolist(), sampled=packet.sampled.tolist(),
            sample_time_s=packet.sample_time_s, arrival_time_s=packet.arrival_time_s,
        )
        comparisons = {
            "robot_pose": max_delta(sampled["robot_pose"][ids], robot),
            "deck_pose": max_delta(sampled["deck_pose"][ids], deck),
        }
        twists = {key: max_delta(sampled[key][ids], torch.zeros(len(ids), 6))
                  for key in ("robot_twist", "deck_twist", "root_link_twist")}
        for name in ("body", "deck"):
            state = getattr(packet, name)
            twists[f"packet_{name}"] = max_delta(torch.cat((state.v_w[ids], state.omega_w[ids]), 1),
                                                  torch.zeros(len(ids), 6))
        reset_time = task._sim_step_counter * task.physics_dt
        packet_body = torch.cat((packet.body.p_w[ids], packet.body.q_w[ids][:, [1, 2, 3, 0]]), 1)
        packet_checks = dict(
            body_pose=max_delta(packet_body, sampled["robot_pose"][ids]) <= self.tol["pose"],
            masks=packet.valid.nonzero().flatten().tolist() == sorted(order)
            and torch.equal(packet.valid, packet.sampled),
            stamps=packet.sample_time_s == packet.arrival_time_s == reset_time,
            imu_zero=not bool(packet.imu_acc_w[ids].any()),
        )
        public_robot_twist = task.robot.root_physx_view.get_root_velocities()[ids].clone()
        public_deck_twist = task.deck.root_physx_view.get_velocities()[ids].clone()
        public_twists = dict(robot=max_delta(public_robot_twist, torch.zeros(len(ids), 6)),
                             deck=max_delta(public_deck_twist, torch.zeros(len(ids), 6)))
        row = dict(
            label=label, history=history, primed_history=self.history, profile=task.cfg.profile,
            ids=actual_ids.tolist(), seeds=task.scene_seed[ids].tolist(), expected_robot_pose=robot.tolist(),
            expected_deck_pose=deck.tolist(), clock_before=before, clock_after=after,
            **{key: value[ids].tolist() for key, value in sampled.items() if key not in ("ids", "packet")},
            public_robot_twist=public_robot_twist.tolist(), public_deck_twist=public_deck_twist.tolist(),
            packet=packet_fields, observation=obs[ids].tolist(), action=action[ids].tolist(),
            relative_error_m=task.estimate.contact.e_d[ids].tolist(),
            relative_velocity_mps=task.estimate.contact.u_d[ids].tolist(),
            isolation=self.isolation, pose_max_abs_error=comparisons, twist_max_abs_error=twists,
            public_twist_max_abs_error=public_twists, packet_checks=packet_checks,
            checks=dict(
                expected_pose=max(comparisons.values()) <= self.tol["pose"],
                zero_twist=max([*twists.values(), *public_twists.values()]) <= self.tol["twist"],
                ordered_rows=actual_ids.tolist() == order and task.scene_seed[ids].tolist() == seeds,
                packet=all(packet_checks.values()),
                actor=obs.shape == (task.num_envs, 39) and action.shape == (task.num_envs, 4)
                and bool(obs.isfinite().all() and action.isfinite().all()),
                isolation=all(not check["changed"] for check in self.isolation.values()),
                clock=after["physics_counter"] - before["physics_counter"] == (4 if auto else 0)
                and (auto or before == after),
                reset_episode_progress=not bool(task.episode_length_buf[ids].any())
                and not bool(task.evaluator.elapsed_s[ids].any()),
            ),
        )
        self.records.append(row)
        self.journal.record("probe", **row)
        self.history = {}
        return obs

    def compare(self, label, left, right, right_rows=None, centered=False):
        """Compare the same rows; remove only the registered world translation for seed 4100."""
        import torch

        def tensor(row, key, packet=False):
            """Read recorded fields, selecting reference rows in requested index order."""
            data = torch.tensor((row["packet"] if packet else row)[key], dtype=torch.float64)
            return data[right_rows] if row is right and right_rows is not None else data

        shift = tensor(left, "deck_pose")[:, :3] - tensor(right, "deck_pose")[:, :3]
        packet = {}
        for key in ("body_p_w", "body_q_w", "body_v_w", "body_omega_w", "deck_p_w", "deck_q_w",
                    "deck_v_w", "deck_omega_w", "imu_acc_w", "predicted_acc_w"):
            first, second = tensor(left, key, True), tensor(right, key, True)
            if centered and key in ("body_p_w", "deck_p_w"):
                second[:, :2] += shift[:, :2]
            packet[key] = max_delta(first, second)
        errors = {key: max_delta(tensor(left, key), tensor(right, key))
                  for key in ("observation", "action", "relative_error_m", "relative_velocity_mps")}
        checks = [errors["observation"] <= self.tol["obs"], errors["action"] <= self.tol["action"],
                  max(packet.values()) <= self.tol["packet"],
                  max(errors["relative_error_m"], errors["relative_velocity_mps"]) <= self.tol["packet"]]
        result = dict(label=label, left=left["history"], right=right["history"],
                      world_deck_shift_m=shift.tolist(), packet=packet, **errors, passed=all(checks))
        self.journal.record("comparison", **result)
        return result

    def run(self):
        """Exercise one registered N=1 or N=16 matrix through public entry points."""
        import torch

        task, env = self.task, self.env
        all_ids = list(range(task.num_envs))
        seeded = self.config["seeds"][:task.num_envs]

        def full():
            """Return the unmodified policy observation from ordinary gym reset."""
            return env.reset(seed=seeded[0])[0]["policy"]

        task.set_profile(self.config["profile"], seeded)
        label = f"full_n{task.num_envs}"
        self.capture(label, "clean", all_ids, full)
        clean = self.records[-1]
        comparisons = []
        for history in ("a", "b"):
            self.seed_history(history)
            last_obs = self.capture(label, history, all_ids, full)
            comparisons.append(self.compare(label, self.records[-1], clean))
        comparisons.append(self.compare(label, self.records[-1], self.records[-2]))

        if task.num_envs == 1:
            original_b = self.records[-1]
            task.set_profile(self.config["centered_profile"], seeded)
            for history in ("a", "b"):
                self.seed_history(history)
                self.capture("pair_4100", history, all_ids, full)
                comparisons.append(self.compare("pair_4100_vs_clean", self.records[-1], clean, centered=True))
            comparisons.append(self.compare("pair_4100_matched_history_b", self.records[-1],
                                            original_b, centered=True))
            comparisons.append(self.compare("pair_4100_cross_history", self.records[-1], self.records[-2]))
        else:
            order = self.config["indexed_ids"]
            # Advance real controller state, timers and progress before testing isolation.
            env.step(self.policy.action(last_obs))

            def indexed():
                """Return the public indexed reset observation using the registered unsorted order."""
                return env.reset(seed=seeded[0], options={"env_ids": order})[0]["policy"]

            for history in ("a", "b"):
                self.seed_history(history)
                self.capture("indexed_n16", history, order, indexed)
                comparisons.append(self.compare("indexed_n16", self.records[-1], clean, order))
            comparisons.append(self.compare("indexed_n16", self.records[-1], self.records[-2]))

            order = sorted(order)
            indices = torch.tensor(order)
            for history in (None, "a", "b"):
                # This reset is a recorded preparation call, with zero link cache before stepping.
                self.seed_history(None)
                setup = self.capture("auto_setup", "zero", all_ids, full)
                self.seed_history(history)

                def step_and_reset():
                    """Use a normal step, requesting only the selected public truncations."""
                    task.request_external_truncation(indices)
                    obs, _, terminated, truncated, extras = env.step(self.policy.action(setup))
                    if (bool(terminated.any()) or truncated.nonzero().flatten().tolist() != order
                            or any(row["reason"] != "external_cut" for row in extras["episodes"])
                            or [row["env_id"] for row in extras["episodes"]] != order
                            or not bool((task.episode_length_buf[~truncated] == 1).all())):
                        raise ValueError("Automatic reset did not follow the registered normal step")
                    return obs["policy"]

                self.capture("auto_indexed_n16", history or "zero", order, step_and_reset, auto=True)
                comparisons.append(self.compare("auto_indexed_n16", self.records[-1], clean, order))
            automatic = [row for row in self.records if row["label"] == "auto_indexed_n16"]
            comparisons.append(self.compare("auto_indexed_n16_histories", automatic[-1], automatic[-2]))
        return dict(passed=all(all(row["checks"].values()) for row in self.records)
                    and all(row["passed"] for row in comparisons), checks=len(self.records),
                    failed_samples=[dict(label=row["label"], history=row["history"],
                                         checks=[k for k, value in row["checks"].items() if not value])
                                    for row in self.records if not all(row["checks"].values())],
                    failed_comparisons=[row["label"] for row in comparisons if not row["passed"]])


def validate_runtime(args, task):
    """Confirm the exact installed SDK, model/config hashes, and resolved budget contract."""
    import isaaclab

    installed = Path(isaaclab.__file__).resolve()
    sdk_head = subprocess.check_output(["git", "-C", str(installed.parent), "rev-parse", "HEAD"],
                                       text=True).strip()
    sdk_status = subprocess.check_output(["git", "-C", str(installed.parent), "status", "--porcelain"],
                                         text=True).strip()
    rt = MANIFEST["runtime"]
    n = 16 if args.session.endswith("n16") else 1
    if (sdk_head != MANIFEST["isaaclab"] or sdk_status or task.num_envs != n
            or args.seed != MANIFEST["diagnosis"]["seeds"][0] or not args.headless or args.video
            or args.output_dir.resolve() != OUT / args.session
            or args.profile != MANIFEST["diagnosis"]["profile"] or task.sim.has_gui()
            or task.device != rt["device"] or task.cfg.state_source != rt["state_source"]
            or (task.physics_dt, task.step_dt, task.cfg.decimation, task.cfg.episode_length_s,
                task.max_episode_length, list(task.evaluator.durations))
            != (rt["physics_dt"], rt["policy_dt"], rt["decimation"], rt["deadline_s"],
                rt["max_episode_steps"], rt["durations_s"])):
        raise ValueError(f"Unexpected runtime: {installed} {sdk_head} {sdk_status}")
    for path, expected in {**MANIFEST["config_sha256"],
                           MANIFEST["checkpoint"]: MANIFEST["checkpoint_sha256"]}.items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Frozen file changed: {path}")
    source = Path("source/quadcopter_waypoint/quadcopter_waypoint/tasks/direct/ship_landing_v2/env.py")
    return dict(isaaclab=str(installed), sdk_commit=sdk_head, num_envs=n, **rt,
                source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                env_sha256=hashlib.sha256(source.read_bytes()).hexdigest())


def policy_evidence(policy):
    """Digest loaded model and RMS and infer using the checkpoint's fixed probe input."""
    import torch
    from quadcopter_waypoint.landing_v2.checkpoint import digest

    probe = torch.load(MANIFEST["checkpoint"], map_location="cpu", weights_only=False)["probe"]
    model = policy.model.state_dict()
    rms = {key.removeprefix("running_mean_std."): value for key, value in model.items()
           if key.startswith("running_mean_std.")}
    return dict(model_and_rms_sha256=digest(model), input_rms_sha256=digest(rms),
                probe_observation=probe["observation"].tolist(),
                probe_action=policy.action(probe["observation"]).tolist(), validation=policy.validation)


def run_nominal(env, policy, journal, output):
    """Evaluate each registered contiguous seed block once with unchanged formal policy and judge."""
    from quadcopter_waypoint.landing_v2.runner import evaluate

    expected = [json.loads((OUT / phase / "summary.json").read_text())
                for phase in ("before_n1", "before_n16", "after_n1", "after_n16")]
    if (not all(row["run_completed"] for row in expected)
            or any(row["passed"] for row in expected[:2])
            or not all(row["passed"] for row in expected[2:])
            or any(row["frozen_after"] != row["frozen_before"] for row in expected)
            or len({json.dumps(row["frozen_before"], sort_keys=True) for row in expected}) != 1):
        raise ValueError("Physical consistency gate has not passed")
    env.unwrapped.envelope_diagnostics = True
    for group in MANIFEST["nominal"]:
        profile = group["profile"]
        for cohort in ("original", "fresh"):
            panel = f"{profile}_{cohort}"
            seeds = group[cohort]
            if seeds != list(range(seeds[0], seeds[0] + len(seeds))):
                raise ValueError("Formal runner requires a contiguous registered seed block")
            journal.chunk, journal.rows = seeds, []
            journal.start_attempt(panel, profile, seeds[0])
            evaluate(env, profile, policy, len(seeds), seeds[0], output / panel,
                     ledger=journal, panel=panel)
    return dict(attempts=journal.attempts)


def main():
    """Launch one app and persist pass/fail independently from Kit's process exit status."""
    launch_worker("evaluation")
    args, app, env = bootstrap(options)
    result = dict(run_completed=False)
    journal = None
    try:
        journal = Journal(env.unwrapped, args.session, args.output_dir)
        result["runtime"] = validate_runtime(args, env.unwrapped)
        from quadcopter_waypoint.landing_v2.checkpoint import FrozenPolicy, metadata

        policy = FrozenPolicy(MANIFEST["checkpoint"], expected=metadata(env.unwrapped.cfg.to_dict()))
        result["frozen_before"] = policy_evidence(policy)
        if args.session == "nominal":
            result.update(run_nominal(env, policy, journal, args.output_dir))
        else:
            result.update(ResetProbe(env, policy, journal).run())
        result["frozen_after"] = policy_evidence(policy)
        if result["frozen_before"] != result["frozen_after"]:
            raise ValueError("Frozen model, normalizer, or action probe changed")
        result["run_completed"] = True
    except Exception as exc:
        result["error"] = repr(exc)
        traceback.print_exc()
        if journal:
            journal.record("technical_error", attempt=journal.attempt_key(), error=repr(exc))
    finally:
        (args.output_dir / "summary.json").write_text(json.dumps(result, indent=2))
        if journal:
            journal.stream.close()
        env.close()
        app.close()


if __name__ == "__main__":
    main()
