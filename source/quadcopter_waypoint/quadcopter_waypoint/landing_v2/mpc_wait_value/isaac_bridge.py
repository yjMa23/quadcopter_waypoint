"""One externally commanded 100 Hz Isaac plant for the moving-deck simulation."""
from dataclasses import fields, is_dataclass
from hashlib import sha256
from pathlib import Path
import base64
import copy
import random
import json
import math


def check_tick(deck_before, deck_after, sdk_before, sdk_after):
    """Require the deck and native SDK to advance by exactly one 10 ms interval."""
    if sdk_after != sdk_before + 1 or not math.isclose(deck_after - deck_before, .01, abs_tol=1e-12):
        raise RuntimeError("MPC owner deck/native clock mismatch")


def point_speed(position, body, deck, normal):
    """Return signed normal and unsigned tangent speed at one world-space contact point."""
    import numpy as np
    p, n = np.asarray(position), np.asarray(normal)
    if not math.isclose(float(n @ n), 1., abs_tol=1e-5):
        raise ValueError("contact projection requires a unit normal")
    relative = (np.asarray(body["v"]) + np.cross(body["w"], p - body["p"])
                - deck["v"] - np.cross(deck["w"], p - deck["p"]))
    vn = float(relative @ n)
    return vn, float(np.linalg.norm(relative - vn * n))


def serial(value):
    """Convert tensors and frozen sensor packets to finite JSON-compatible evidence."""
    if is_dataclass(value):
        return {field.name: serial(getattr(value, field.name)) for field in fields(value)}
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, dict):
        return {k: serial(v) for k,v in value.items()}
    if isinstance(value, (tuple, list)):
        return [serial(item) for item in value]
    return value


def state_record(state):
    """Return ENU origin position, twist and active wxyz orientation for a single row."""
    return dict(p=state.p_w[0].tolist(), v=state.v_w[0].tolist(),
                w=state.omega_w[0].tolist(), q=state.q_w[0].tolist())


def packed(value):
    """Serialize finite replay evidence with a fixed key order and unchanged float precision."""
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def rng_state():
    """Capture the complete Python, NumPy and Torch CPU global generator states without draws."""
    import numpy as np
    import torch
    name, keys, position, has_gauss, gauss = np.random.get_state()
    return dict(python=serial(random.getstate()),
                numpy=dict(name=name, keys=keys.tolist(), position=position, has_gauss=has_gauss, gauss=gauss),
                torch_cpu=base64.b64encode(torch.get_rng_state().numpy().tobytes()).decode("ascii"))


class PrefixHistory:
    """Track one canonical pre-decision observation per contiguous native tick from reset."""

    def __init__(self):
        """Start a new list of digests with no observed tick."""
        self.tick = -1
        self.last = None
        self.chain = sha256()

    def append(self, tick, state):
        """Return the cumulative digest; identical repeated reads leave the chain untouched."""
        digest = sha256(packed(state)).digest()
        if type(tick) is not int or (tick == self.tick and digest != self.last):
            raise ValueError("inconsistent same-tick prefix")
        if tick != self.tick:
            if tick != self.tick + 1:
                raise ValueError("skipped or regressed prefix tick")
            self.chain.update(tick.to_bytes(8, "big") + digest)
            self.tick, self.last = tick, digest
        return dict(tick=tick, sha256=self.chain.hexdigest())


class IsaacMpcStep:
    """Own the single simulated robot wrench, one deck target and one PhysX solve per tick."""

    def __init__(self, env, profile, diagnostic_terminal=False):
        """Bind one reset CPU environment and optionally enable diagnostic terminal consumption."""
        from omni.physx import get_physx_simulation_interface

        self.env = env
        self.tick = 0
        self.points = []
        self.first_touch_seen = False
        self.diagnostic_terminal = bool(diagnostic_terminal)
        self._diagnostic_sample = 0
        self._frozen_force = None
        self._frozen_torque = None
        self.history = PrefixHistory()
        self.profile_sha256 = sha256(packed(profile)).hexdigest()
        self.report = get_physx_simulation_interface().subscribe_contact_report_events(self._contacts)
        if (env.num_envs != 1 or str(env.device) != "cpu" or env.physics_dt != .01
                or env.cfg.state_source != "sensor_emulated" or env.cfg.sensor_latency_s != .02
                or float(env.driver.clock[0]) != 0. or env.cfg.action_noise_model is not None
                or env.cfg.observation_noise_model is not None):
            raise ValueError("requires the reset deterministic 089 sensor/scene configuration")
        cfg = env.executor.controller.config
        import numpy as np
        # PhysX inertia and COM are local SI quantities used by the 089 rate servo.
        com = env.robot.root_physx_view.get_coms()[0, env.body_ids[0], :3].tolist()
        for actual, expected in ((float(env.mass), profile["mass_kg"]),
                                 (env.executor.inertia[0].tolist(), profile["inertia_kg_m2"]),
                                 (com, profile["root_link_to_com_m"]),
                                 (env.vehicle.r_bf_m, profile["proxy_contact_flu_m"]),
                                 (env.vehicle.r_dc_m, profile["target_offset_deck_m"]),
                                 (env.cfg.deck.spawn.size[:2], profile["deck_size_m"]),
                                 (cfg.max_body_rate, profile["max_body_rate_radps"]),
                                 (cfg.max_moment, profile["max_moment_nm"]),
                                 (cfg.rate_gain, profile["rate_gain_per_s"]),
                                 (cfg.max_thrust, profile["max_thrust_weight_ratio"]),
                                 (cfg.min_thrust, 0.), (env.cfg.sim.gravity, [0, 0, -9.81])):
            if not np.allclose(actual, expected, rtol=1e-7, atol=1e-10):
                raise RuntimeError(f"Isaac plant does not match frozen model: {actual} vs {expected}")

    def _contacts(self, headers, data):
        """Capture only native body/deck pair manifold points from the current solve."""
        from pxr import PhysicsSchemaTools
        for header in headers:
            actors = [str(PhysicsSchemaTools.intToSdfPath(getattr(header, f"actor{i}"))) for i in (0, 1)]
            if set(actors) != {"/World/envs/env_0/Robot/body", "/World/envs/env_0/Deck"}:
                continue
            i = actors.index("/World/envs/env_0/Robot/body")
            collider = str(PhysicsSchemaTools.intToSdfPath(getattr(header, f"collider{i}")))
            deck_collider = str(PhysicsSchemaTools.intToSdfPath(getattr(header, f"collider{1-i}")))
            for index in range(header.contact_data_offset, header.contact_data_offset + header.num_contact_data):
                point = data[index]
                self.points.append(dict(collider=collider, deck_collider=deck_collider,
                                        face_index=int(getattr(point, f"face_index{i}")),
                                        position=list(point.position), normal=list(point.normal),
                                        separation=float(point.separation), impulse=list(point.impulse)))

    def observe(self):
        """Read one arrived causal packet with source and arrival times from scene reset."""
        env = self.env
        estimate = env.estimate
        if not bool(estimate.valid[0]):
            raise RuntimeError("stale or invalid MPC observation")
        arrival_time = self.tick * .01
        sensor_age = float(estimate.age_s[0])
        return dict(tick=self.tick, source_time_s=arrival_time - sensor_age,
                    arrival_time_s=arrival_time, sensor_age_s=sensor_age,
                    body=state_record(estimate.body), deck=state_record(estimate.deck),
                    contact=bool(estimate.contact_estimate[0]),
                    support=bool(estimate.qualified_support[0]),
                    target_offset_deck_m=list(env.vehicle.r_dc_m))

    def prefix(self, solver, evidence_dir):
        """Persist pre-decision RNG states and one cumulative plant/estimator/solver receipt per tick."""
        dest = Path(evidence_dir)
        cfg = self.env.driver.trajectory.cfg
        trajectory_hash = cfg["registered_table"]["sha256"]
        sample_index = round(float(self.env.driver.clock[0]) / .01)
        if self.tick != sample_index or len(trajectory_hash) != 64:
            raise RuntimeError("unbound absolute vessel/noise index")
        streams = rng_state()
        for name, target in (("gym_env", self.env), ("gym_action", self.env.action_space),
                             ("gym_observation", self.env.observation_space)):
            # Access the owned generator without the Gym property that seeds itself on first read.
            generator = getattr(target, "_np_random", None)
            streams[name] = None if generator is None else serial(generator.bit_generator.state)
        rng = packed(streams)
        rng_hash = sha256(rng).hexdigest()
        rng_dir = dest/"rng"
        rng_dir.mkdir(parents=True, exist_ok=True)
        rng_path = rng_dir/(rng_hash+".json")
        if not rng_path.exists():
            with rng_path.open("xb") as f:
                f.write(rng)
        elif rng_path.read_bytes() != rng:
            raise RuntimeError("corrupt persisted RNG state")
        solver_state = solver.state_receipt()
        env, p = self.env, self.env.provider
        payload = dict(tick=self.tick, causal=self.observe(), solver_state=solver_state,
                       raw=env._cold_start_boundary(), previous_velocity=serial(env.previous_velocity),
                       queued=serial(list(p.pending)), provider_residual=serial(p.residual),
                       load_reliable=serial(p.load_reliable), contact_flag=serial(p.contact_flag),
                       driver_pose=serial(env.driver.pose), driver_twist=serial(env.driver.twist),
                       driver_clock=serial(env.driver.clock), target=serial(env.driver.targets),
                       force=serial(env.force), torque=serial(env.torque),
                       scene_seed=serial(env.scene_seed), environment_seed=env.cfg.seed,
                       rng_state_sha256=rng_hash, trajectory_sha256=trajectory_hash, absolute_motion_tick=sample_index,
                       model_sha256=self.profile_sha256,
                       provider_stamp=serial(p.stamp), first_touch_seen=self.first_touch_seen,
                       received_contacts=copy.deepcopy(self.points))
        new_tick = self.history.tick != self.tick
        receipt = self.history.append(self.tick, payload)
        if new_tick:
            with (dest/"prefix.jsonl").open("x" if self.tick == 0 else "a") as f:
                f.write(packed(dict(receipt=receipt, state=payload)).decode()+"\n")
        return receipt

    def advance(self, command):
        """Apply one wrench and report the solved interval and next capture ownership."""
        import torch
        from ..backends.isaac import read_body_state, read_truth
        from quadcopter_waypoint.utils.physical_deck_attitude_math import quat_apply, quat_apply_inverse

        env = self.env
        if self.tick >= 1000:
            raise RuntimeError("ten-second episode deadline exhausted")
        cfg = env.executor.controller.config
        thrust, *rates = command["control"]
        if (len(rates) != 3 or not math.isfinite(thrust)
                or not 0 <= thrust <= cfg.max_thrust * float(env.mass) * 9.81 + 1e-9
                or any(not math.isfinite(r) or abs(r) > m+1e-9 for r, m in zip(rates, cfg.max_body_rate))):
            raise ValueError("unsupported MPC command")
        scale = float(command["applied_scale"])
        if not 0 <= scale <= 1 or type(command["applied_terminal"]) is not bool:
            raise ValueError("invalid terminal wrench scale")
        body, deck = read_body_state(env.robot), env.driver.read_state()
        before_body, before_deck = state_record(body), state_record(deck)
        # Use the same delayed angular-rate feedback and bounded inertia/gyro rate law as 089.
        measured = quat_apply_inverse(env.estimate.body.q_w, env.estimate.body.omega_w)
        desired = measured.new_tensor([[rates[0], -rates[1], -rates[2]]])
        inertia = env.executor.inertia
        alpha = (desired - measured) * measured.new_tensor(cfg.rate_gain)
        moment = (inertia @ alpha[..., None]).squeeze(-1) + torch.cross(
            measured, (inertia @ measured[..., None]).squeeze(-1), dim=-1)
        limit = measured.new_tensor(cfg.max_moment)
        env.force.zero_()
        env.torque.zero_()
        terminal = (self.diagnostic_terminal
                    and int(env.supervisor.state[0]) >= env.supervisor.UNLOADING)
        if terminal:
            # Match ContactWindowTask._consume: unload the wrench captured on the
            # entered edge; recomputing torque would change the physical command.
            scale = float(env.supervisor.scale[0])
            env.force.copy_(self._frozen_force * scale)
            env.torque.copy_(self._frozen_torque * scale)
        else:
            env.force[:, 0, 2] = thrust * scale
            env.torque[:, 0] = moment.clamp(-limit, limit) * scale
        env.robot.permanent_wrench_composer.set_forces_and_torques(
            body_ids=env.body_ids, forces=env.force, torques=env.torque)
        sdk, clock = env.sim.current_time_step_index, float(env.driver.clock[0])
        self.points.clear()
        env._sim_step_counter += 1
        env.driver.advance(.01)
        env.scene.write_data_to_sim()
        env.sim.step(render=False)
        env.scene.update(dt=.01)
        check_tick(clock, float(env.driver.clock[0]), sdk, env.sim.current_time_step_index)
        self.tick += 1
        packet = env._update_sensor(env._sim_step_counter, env.cfg.sensor_latency_s)
        env.previous_velocity.copy_(packet.body.v_w)
        diag = {}
        truth = read_truth(env.robot, env.driver, env.deck_sensor, env.ground_sensor, env.vehicle,
                           env.terrain.env_origins, env.eval_cfg, .01, diagnostics=diag)
        evaluator_result = None
        if self.diagnostic_terminal:
            entered = env.supervisor.step(env.estimate, .01)
            if bool(entered[0]):
                self._frozen_force = env.force.clone()
                self._frozen_torque = env.torque.clone()
            self._diagnostic_sample += 1
            # Evaluation consumes what was physically applied during this solved
            # interval; an entered edge affects only the following interval.
            applied_terminal = terminal
            applied_scale = scale
            evaluator_result = env.evaluator.consume(
                self._diagnostic_sample, .01, truth,
                entered.new_tensor([applied_terminal]),
                env.supervisor.scale.new_tensor([applied_scale]))
        normal = quat_apply(deck.q_w, deck.p_w.new_tensor([[0., 0., 1.]]))[0].tolist()
        first = bool(truth.contact[0]) and not self.first_touch_seen
        self.first_touch_seen |= bool(truth.contact[0])
        # A mesh or simultaneous manifold cannot identify a unique physical first foot.
        # The actual point is post-solve geometry; pre-solve relative velocities are
        # reported separately as endpoint estimates, never exact impact velocities.
        points = [dict(pt, pre_solve_endpoint_speed=point_speed(pt["position"], before_body,
                                                                before_deck, normal)) for pt in self.points]
        return dict(tick=self.tick, time_s=self.tick / 100, contact=bool(truth.contact[0]),
                    safe=bool(truth.safe[0]), fatal=bool(truth.fatal[0]),
                    footprint_inside=diag["footprint_inside"][0],
                    robot_xy_from_origin_m=diag["robot_xy_from_origin_m"][0],
                    robot_z_m=diag["robot_z_m"][0],
                    body_up_world_z=float(quat_apply(packet.body.q_w, packet.body.p_w.new_tensor([[0., 0., 1.]]))[0, 2]),
                    ground_contact=diag["ground_slab_contact"][0],
                    deck_force_n=float(truth.force_n[0]), ground_force_n=diag["ground_slab_force_n"][0],
                    proxy_error_deck_m=truth.contact_state.e_d[0].tolist(),
                    proxy_velocity_deck_mps=truth.contact_state.u_d[0].tolist(),
                    body_deck_angle_rad=float(truth.angle_rad[0]),
                    body_angular_speed_radps=float(truth.angular_speed_rps[0]),
                    force_flu_n=env.force[0, 0].tolist(), torque_flu_nm=env.torque[0, 0].tolist(),
                    # Once capture owns the wrench, the transport command is only
                    # a schema placeholder and must not be represented as applied
                    # thrust/rates.  The force/torque fields above are authoritative.
                    applied_control=(None if terminal else
                                     [float(value) for value in command["control"]]),
                    transport_placeholder_control=([float(value) for value in command["control"]]
                                                   if terminal else None),
                    capture_owned=(terminal if self.diagnostic_terminal else False),
                    # The estimate-side entry edge owns the next interval immediately.
                    capture_owned_next=(self.diagnostic_terminal
                                        and int(env.supervisor.state[0]) >= env.supervisor.UNLOADING),
                    applied_terminal=(applied_terminal if self.diagnostic_terminal
                                      else command["applied_terminal"]),
                    applied_scale=(applied_scale if self.diagnostic_terminal else scale),
                    supervisor_state=(int(env.supervisor.state[0])
                                      if self.diagnostic_terminal else None),
                    supervisor_aborted=(bool(env.supervisor.aborted[0])
                                        if self.diagnostic_terminal else False),
                    evaluator_failure=(bool(evaluator_result["failure"][0])
                                       if evaluator_result is not None else False),
                    evaluator_success=(bool(evaluator_result["success"][0])
                                       if evaluator_result is not None else False),
                    control_abort=(bool(env.supervisor.aborted[0])
                                   if self.diagnostic_terminal else False),
                    control_phase=command["control_phase"], pre_body=before_body, pre_deck=before_deck,
                    post_body=state_record(packet.body), post_deck=state_record(packet.deck),
                    contact_points=points, first_touch=first, qualified_first_contact=None,
                    first_foot_identity=None, first_foot_normal_velocity_mps=None,
                    first_foot_tangential_speed_mps=None)
