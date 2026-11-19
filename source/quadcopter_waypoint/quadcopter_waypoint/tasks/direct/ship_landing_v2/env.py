# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Composition-based hierarchical landing; ordinary DirectRLEnv owns every physics solve."""

import numpy as np
import torch
import yaml
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, RigidObject
from isaaclab.envs import DirectRLEnv
from isaaclab.sensors import ContactSensor
from .env_cfg import ShipLandingV2Cfg
from quadcopter_waypoint.landing_v2.contracts import (
    VehicleModel,
    SensorPacket,
    TASK_ID,
    OBS_SCHEMA,
)
from quadcopter_waypoint.landing_v2.motion import CONFIG_ROOT
from quadcopter_waypoint.landing_v2.sea_deck_motion import make_trajectory
from quadcopter_waypoint.landing_v2.observation import (
    ObservationProvider,
    ObservationEncoder,
    ControlMemory,
)
from quadcopter_waypoint.landing_v2.supervisor import Supervisor
from quadcopter_waypoint.landing_v2.evaluator import LandingEvaluator
from quadcopter_waypoint.landing_v2.reward import RewardModel
from quadcopter_waypoint.landing_v2.reference import ReferencePlanner, ControlLimits
from quadcopter_waypoint.landing_v2.backends.isaac import (
    DeckDriver,
    VelocitySurrogate,
    read_body_state,
    read_truth,
)
from quadcopter_waypoint.utils.physical_deck_attitude_math import quat_apply


class ShipLandingV2(DirectRLEnv):
    """RL commands only foot-relative velocity and stage; control and truth are separate components."""

    cfg: ShipLandingV2Cfg

    def __init__(self, cfg, render_mode=None, **kwargs):
        """Bind v2 motion and control components to a CPU scene using the supplied task config."""
        if cfg.state_source not in ("sensor_emulated", "ideal_state"):
            raise ValueError("Unknown state source")
        if cfg.sim.device != "cpu":
            raise ValueError(
                "v2 physics is currently CPU-qualified only; learner device is independent"
            )
        super().__init__(cfg, render_mode, **kwargs)
        self.trajectory = make_trajectory(
            self.num_envs, self.device, cfg.profile, sea_waves=cfg.sea_waves, sea_config=cfg.sea_config
        )
        xy = self.trajectory.cfg.get("target_xy_m", [0.0, 0.0])
        self.vehicle = VehicleModel(r_dc_m=(*xy, 0.0))
        self.driver = DeckDriver(self.deck, self.trajectory)
        self.provider = ObservationProvider(self.vehicle)
        self.encoder = ObservationEncoder(self.vehicle)
        self.memory = ControlMemory.zeros(self.num_envs, self.device)
        self.eval_cfg = yaml.safe_load((CONFIG_ROOT / "evaluator.yaml").read_text())
        self.supervisor = Supervisor(
            self.num_envs,
            self.device,
            self.eval_cfg["support_s"],
            self.eval_cfg["unload_s"],
        )
        self.evaluator = LandingEvaluator(
            self.num_envs,
            self.device,
            *[self.eval_cfg[x] for x in ("support_s", "unload_s", "retention_s")]
        )
        self.limits = ControlLimits.from_config()
        self.planner = ReferencePlanner(self.vehicle, self.limits)
        self.body_ids = self.robot.find_bodies("body")[0]
        self.mass = self.robot.root_physx_view.get_masses()[0].sum()
        self.provider.mass_kg = self.planner.mass_kg = float(self.mass)
        inertia = self.robot.root_physx_view.get_inertias()[
            :, self.body_ids, :
        ].reshape(self.num_envs, len(self.body_ids), 3, 3)[:, 0]
        self.executor = VelocitySurrogate(self.mass, inertia, self.limits)
        self.action = torch.zeros(self.num_envs, 4, device=self.device)
        self.force = torch.zeros(self.num_envs, 1, 3, device=self.device)
        self.torque = torch.zeros_like(self.force)
        self.unload_force = torch.zeros_like(self.force)
        self.unload_torque = torch.zeros_like(self.force)
        self.applied_terminal = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.bool
        )
        self.applied_authority = torch.ones_like(self.applied_terminal)
        self.applied_scale = torch.ones(self.num_envs, device=self.device)
        self.previous_velocity = torch.zeros(self.num_envs, 3, device=self.device)
        self.last_consumed = self._sim_step_counter
        self.scene_seed = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.long
        )
        self.episode_index = torch.zeros_like(self.scene_seed)
        self.sample_count = torch.zeros_like(self.scene_seed)
        self.terminal_count = torch.zeros_like(self.scene_seed)
        self.false_positive = torch.zeros_like(self.scene_seed)
        self.false_negative = torch.zeros_like(self.scene_seed)
        self.max_force = torch.zeros(self.num_envs, device=self.device)
        self.saturation_count = torch.zeros_like(self.scene_seed)
        self.stage_change = torch.zeros(self.num_envs, device=self.device)
        self.episode_return = torch.zeros(self.num_envs, device=self.device)
        self.actor_return = torch.zeros_like(self.episode_return)
        self.terminal_return = torch.zeros_like(self.episode_return)
        self.raw_stage_min = torch.ones_like(self.episode_return)
        self.raw_stage_max = torch.zeros_like(self.episode_return)
        self.previous_raw_stage = torch.zeros_like(self.episode_return)
        self.stage_decrease_events = torch.zeros_like(self.scene_seed)
        self.stage_increase_events = torch.zeros_like(self.scene_seed)
        self.first_estimated_contact_s = torch.full_like(self.episode_return, -1.0)
        self.step_reward = torch.zeros_like(self.episode_return)
        self.contract = dict(
            task=TASK_ID,
            obs_hash=OBS_SCHEMA.hash,
            action="foot-relative-physical-velocity-stage-v2",
        )
        self.contact_seen = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.bool
        )
        self.first_contact_error = torch.zeros(self.num_envs, 3, device=self.device)
        self.first_contact_velocity = torch.zeros_like(self.first_contact_error)
        self.first_contact_angle = torch.zeros(self.num_envs, device=self.device)
        self.first_contact_angular = torch.zeros_like(self.first_contact_angle)
        self.first_contact_time = torch.zeros_like(self.first_contact_angle)
        self.external_cut = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.bool
        )
        self.reference = None
        self.reward_model = RewardModel()
        self.previous_error = torch.zeros(self.num_envs, 3, device=self.device)

    def _setup_scene(self):
        """Author baseline-equivalent collisions and filtered sensors, without historical task instances."""
        self.robot = Articulation(self.cfg.robot)
        self.deck = RigidObject(self.cfg.deck)
        self.ground = RigidObject(self.cfg.ground_slab)
        self.deck_sensor = ContactSensor(self.cfg.deck_contact_sensor)
        self.ground_sensor = ContactSensor(self.cfg.ground_contact_sensor)
        self.scene.articulations["robot"] = self.robot
        self.scene.rigid_objects.update(deck=self.deck, ground=self.ground)
        self.scene.sensors.update(deck=self.deck_sensor, ground=self.ground_sensor)
        self.cfg.terrain.num_envs = self.num_envs
        self.cfg.terrain.env_spacing = self.scene.cfg.env_spacing
        self.terrain = self.cfg.terrain.class_type(self.cfg.terrain)
        self.scene.clone_environments(copy_from_source=False)
        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=[self.cfg.terrain.prim_path])
        light = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light.func("/World/Light", light)

    def _sensor_packet(self, now, latency=0.0, ids=None):
        """Sample pose/twist/IMU at now with latency; optional reset ids leave other rows untouched."""
        body = read_body_state(self.robot)
        imu = (body.v_w - self.previous_velocity) / self.physics_dt
        thrust_world = quat_apply(body.q_w, self.force[:, 0]) / self.mass
        predicted = thrust_world + thrust_world.new_tensor([0.0, 0.0, -9.81])
        valid = torch.ones(self.num_envs, device=self.device, dtype=torch.bool)
        if ids is not None:
            valid[:] = False
            valid[ids] = True
            imu[ids] = 0
        return SensorPacket(
            now, now + latency, body, self.driver.read_state(), imu, predicted, valid,
            valid.clone() if ids is not None else None,
        )

    def _consume(self, sample_id):
        """Consume one solved sample ID and append optional diagnostics outside the control inputs."""
        if sample_id <= self.last_consumed:
            return
        if sample_id != self.last_consumed + 1:
            raise RuntimeError("Missing physics sample")
        diagnostics = {} if getattr(self, "envelope_diagnostics", False) else None
        truth = read_truth(
            self.robot,
            self.driver,
            self.deck_sensor,
            self.ground_sensor,
            self.vehicle,
            self.terrain.env_origins,
            self.eval_cfg,
            self.physics_dt,
            diagnostics=diagnostics,
        )
        now = sample_id * self.physics_dt
        delay = (
            self.cfg.sensor_latency_s
            if self.cfg.state_source == "sensor_emulated"
            else 0.0
        )
        packet = self._sensor_packet(now, delay)
        self.estimate = self.provider.update(packet, now)
        self.previous_velocity.copy_(packet.body.v_w)
        previous_recoveries = self.supervisor.recoveries.clone()
        entered = self.supervisor.step(self.estimate, self.physics_dt)
        # The fourth solved sample is consumed in _get_dones: synchronize here so its
        # returned observation and BC mask describe the authority of the NEXT action.
        self.memory.supervisor.copy_(
            torch.nn.functional.one_hot(self.supervisor.state, 4).float()
        )
        self.unload_force[entered] = self.force[entered]
        self.unload_torque[entered] = self.torque[entered]
        self.evaluator.consume(
            sample_id, self.physics_dt, truth, self.applied_terminal, self.applied_scale
        )
        saturated = (
            torch.zeros_like(self.applied_terminal)
            if self.reference is None
            else self.reference.saturated & ~self.applied_terminal
        )
        reward, _ = self.reward_model.transition(
            self.previous_error,
            truth.contact_state.e_d,
            truth.contact_state.u_d,
            truth.angle_rad,
            truth.angular_speed_rps,
            saturated,
            self.supervisor.recoveries > previous_recoveries,
            torch.zeros_like(self.evaluator.success),
            torch.zeros_like(self.evaluator.failure),
            self.physics_dt,
        )
        self.step_reward += reward
        self.actor_return += reward * (~self.applied_terminal).float()
        self.terminal_return += reward * self.applied_terminal.float()
        first_estimate = self.estimate.contact_estimate & (
            self.first_estimated_contact_s < 0
        )
        self.first_estimated_contact_s[first_estimate] = self.evaluator.elapsed_s[
            first_estimate
        ].float()
        self.previous_error.copy_(truth.contact_state.e_d)
        self.sample_count += 1
        self.terminal_count += self.applied_terminal.long()
        self.false_positive += (self.estimate.contact_estimate & ~truth.contact).long()
        self.false_negative += (~self.estimate.contact_estimate & truth.contact).long()
        self.max_force = torch.maximum(self.max_force, truth.force_n)
        first = truth.contact & ~self.contact_seen
        self.contact_seen |= truth.contact
        self.first_contact_error[first] = truth.contact_state.e_d[first]
        self.first_contact_velocity[first] = truth.contact_state.u_d[first]
        self.first_contact_angle[first] = truth.angle_rad[first]
        self.first_contact_angular[first] = truth.angular_speed_rps[first]
        self.first_contact_time[first] = self.evaluator.elapsed_s[first].float()
        self.truth = truth
        self.last_consumed = sample_id
        if self.cfg.log_mode != "train":
            self.extras["physics"].append(
                dict(
                    sample_id=sample_id,
                    error=truth.contact_state.e_d.tolist(),
                    velocity=truth.contact_state.u_d.tolist(),
                    contact=truth.contact.tolist(),
                    estimated_contact=self.estimate.contact_estimate.tolist(),
                    safe=truth.safe.tolist(),
                    force=truth.force_n.tolist(),
                    angle=truth.angle_rad.tolist(),
                    angular_speed=truth.angular_speed_rps.tolist(),
                    stage=self.memory.stage.tolist(),
                    authority=self.supervisor.authority.tolist(),
                    actual_authority=self.applied_authority.tolist(),
                    next_authority=self.supervisor.authority.tolist(),
                    aborted=self.supervisor.aborted.tolist(),
                    abort_reason=self.supervisor.abort_reason.tolist(),
                    qualified_support=self.estimate.qualified_support.tolist(),
                    estimated_dwell_s=self.supervisor.support_s.tolist(),
                    recoveries=self.supervisor.recoveries.tolist(),
                    loss_s=self.supervisor.loss_s.tolist(),
                    residual_mps2=self.estimate.residual_mps2.tolist(),
                    load_proxy_n=self.estimate.load_proxy_n.tolist(),
                    load_lower_n=self.estimate.load_lower_n.tolist(),
                    load_valid=self.estimate.load_valid.tolist(),
                    true_support_s=self.evaluator.support_s.tolist(),
                    actual_unload_s=self.evaluator.unload_s.tolist(),
                    zero_output_retention_s=self.evaluator.retention_s.tolist(),
                    estimate_sample_time_s=self.estimate.sample_time_s.tolist(),
                    estimate_age_s=self.estimate.age_s.tolist(),
                    raw_a_z=self.action[:, 2].tolist(),
                    stage_action=self.action[:, 3].tolist(),
                    applied_force_b_n=self.force[:, 0].tolist(),
                    applied_torque_b_nm=self.torque[:, 0].tolist(),
                    loading_mps2=(None if self.reference is None else self.reference.loading_mps2.tolist()),
                    scale=self.applied_scale.tolist(),
                    reward=reward.tolist(),
                    success_event=[False] * self.num_envs,
                    failed_terminal_event=[False] * self.num_envs,
                    applied_terminal=self.applied_terminal.tolist(),
                    raw_reference=(
                        None
                        if self.reference is None
                        else self.reference.raw_velocity.tolist()
                    ),
                    applied_reference=self.memory.velocity.tolist(),
                    acceleration=(
                        None
                        if self.reference is None
                        else self.reference.final_acceleration.tolist()
                    ),
                    acceleration_ff=(None if self.reference is None else self.reference.command.a_ff_enu_mps2.tolist()),
                    attitude_wxyz=(None if self.reference is None else self.reference.attitude_wxyz.tolist()),
                    attitude_residual=(
                        None
                        if self.reference is None
                        else self.reference.attitude_residual_rad.tolist()
                    ),
                )
            )
            if diagnostics is not None:
                self.extras["physics"][-1].update(
                    diagnostics,
                    reference_limited=(self.reference.saturated & self.applied_authority).tolist(),
                )

    def _pre_physics_step(self, actions):
        """Hold public policy actions for four physics samples; ignored actions are zeroed after authority transfer."""
        if actions.shape != (self.num_envs, 4) or not torch.isfinite(actions).all():
            raise ValueError("Finite N×4 action required")
        self.action.copy_(actions.clamp(-1, 1))
        active = self.supervisor.authority
        raw_stage = (self.action[:, 3] + 1) * 0.5
        self.raw_stage_min[active] = torch.minimum(
            self.raw_stage_min[active], raw_stage[active]
        )
        self.raw_stage_max[active] = torch.maximum(
            self.raw_stage_max[active], raw_stage[active]
        )
        self.stage_decrease_events += (
            (raw_stage < self.previous_raw_stage - 0.01) & active
        ).long()
        self.stage_increase_events += (
            (raw_stage > self.previous_raw_stage + 0.01) & active
        ).long()
        self.previous_raw_stage[active] = raw_stage[active]
        self.step_reward.zero_()
        self.extras["episodes"] = []
        self.extras["physics"] = []
        self.extras.pop("terminal_frame", None)
        self.extras.pop("terminal_observation", None)
        self.extras.pop("external_truncation", None)

    def _apply_action(self):
        """Apply estimate-only Route A commands; abort disposal is distinct from normal unloading."""
        self._consume(self._sim_step_counter - 1)
        authority = self.supervisor.authority
        prior = self.memory.stage.clone()
        active_action = torch.where(
            authority[:, None], self.action, torch.zeros_like(self.action)
        )
        # The planner only sees control estimates; restore histories after takeover so invalid actions
        # cannot affect reward or subsequent reference memory.
        saved = [
            x.clone()
            for x in (self.memory.velocity, self.memory.acceleration, self.memory.stage,
                      self.memory.final_acceleration)
        ]
        reference = self.planner.step(
            active_action,
            self.estimate,
            self.memory,
            self.physics_dt,
            self._sim_step_counter * self.physics_dt,
        )
        for x, old in zip(
            (self.memory.velocity, self.memory.acceleration, self.memory.stage,
             self.memory.final_acceleration), saved
        ):
            x[~authority] = old[~authority]
        self.stage_change += (self.memory.stage - prior).abs()
        self.saturation_count += (reference.saturated & authority).long()
        force, torque, _ = self.executor.compute(reference, self.estimate.body)
        self.force[:, 0] = force
        self.torque[:, 0] = torque
        self.applied_authority.copy_(authority)
        self.applied_terminal.copy_((self.supervisor.state >= self.supervisor.UNLOADING)
                                    & ~self.supervisor.aborted)
        self.applied_scale.copy_(self.supervisor.scale.float())
        terminal = ~authority
        self.force[terminal] = (self.unload_force * self.applied_scale[:, None, None])[
            terminal
        ]
        self.torque[terminal] = (
            self.unload_torque * self.applied_scale[:, None, None]
        )[terminal]
        self.force[self.supervisor.aborted] = 0
        self.torque[self.supervisor.aborted] = 0
        self.reference = reference
        self.robot.permanent_wrench_composer.set_forces_and_torques(
            body_ids=self.body_ids, forces=self.force, torques=self.torque
        )
        self.driver.advance(self.physics_dt)

    def _get_dones(self):
        """Resolve policy-step outcomes once, returning termination/cut masks and aligned reward logs."""
        self._consume(self._sim_step_counter)
        e = self.evaluator
        events = e.terminal_events
        result = events.resolve(
            e.success, e.failure, e.failure_code, self.supervisor.aborted,
            e.elapsed_s >= self.cfg.episode_length_s - 1e-9, self.external_cut,
        )
        terminated, cut = result["terminated"], result["truncated"]
        # Settle only after all solved intervals: abort/failure must veto raw success
        # within this policy step without changing the physical evaluator or dense terms.
        terminal_reward = (
            self.reward_model.cfg["success"] * result["success_event"].float()
            + self.reward_model.cfg["failure"] * result["failed_terminal_event"].float()
        )
        self.step_reward += terminal_reward
        self.actor_return += terminal_reward * (~self.applied_terminal).float()
        self.terminal_return += terminal_reward * self.applied_terminal.float()
        physics = self.extras.get("physics")
        if physics:
            # Attribute the policy-boundary event to its final solved sample so trace
            # reward sums reconcile with the public step/episode reward.
            last = physics[-1]
            last["reward"] = [dense + event for dense, event in zip(last["reward"], terminal_reward.tolist())]
            last["success_event"] = result["success_event"].tolist()
            last["failed_terminal_event"] = result["failed_terminal_event"].tolist()
        self.episode_return += self.step_reward
        ids = (terminated | cut).nonzero().flatten()
        obs = self._get_observations()["policy"]
        if cut.any():
            self.extras["external_truncation"] = cut.clone()
            self.extras["terminal_observation"] = obs.clone()
        for i in ids.tolist():
            e = self.evaluator
            self.extras["episodes"].append(
                dict(
                    env_id=i,
                    scenario_seed=int(self.scene_seed[i]),
                    success=bool(result["success"][i]),
                    reason="external_cut" if cut[i] else events.REASONS[int(events.reason_code[i])],
                    success_event_count=int(events.success_event_count[i]),
                    failure_event_count=int(events.failure_event_count[i]),
                    elapsed_s=float(e.elapsed_s[i]),
                    return_=float(self.episode_return[i]),
                    return_before_handover=float(self.actor_return[i]),
                    return_after_handover=float(self.terminal_return[i]),
                    policy_stage_min=float(self.raw_stage_min[i]),
                    policy_stage_max=float(self.raw_stage_max[i]),
                    policy_stage_decreases=int(self.stage_decrease_events[i]),
                    policy_stage_increases=int(self.stage_increase_events[i]),
                    first_estimated_contact_s=float(self.first_estimated_contact_s[i]),
                    estimated_contact_delay_s=(
                        float(
                            self.first_estimated_contact_s[i]
                            - self.first_contact_time[i]
                        )
                        if self.contact_seen[i]
                        and self.first_estimated_contact_s[i] >= 0
                        else None
                    ),
                    support_s=float(e.support_s[i]),
                    unload_s=float(e.unload_s[i]),
                    retention_s=float(e.retention_s[i]),
                    error_m=self.truth.contact_state.e_d[i].tolist(),
                    velocity_mps=self.truth.contact_state.u_d[i].tolist(),
                    first_contact_seen=bool(self.contact_seen[i]),
                    first_contact_s=float(self.first_contact_time[i]),
                    first_contact_error_m=self.first_contact_error[i].tolist(),
                    first_contact_velocity_mps=self.first_contact_velocity[i].tolist(),
                    first_contact_angle_rad=float(self.first_contact_angle[i]),
                    first_contact_angular_rps=float(self.first_contact_angular[i]),
                    angle_rad=float(self.truth.angle_rad[i]),
                    angular_speed_rps=float(self.truth.angular_speed_rps[i]),
                    max_force_n=float(self.max_force[i]),
                    false_contact_samples=int(self.false_positive[i]),
                    missed_contact_samples=int(self.false_negative[i]),
                    authority_transferred_fraction=float(
                        self.terminal_count[i] / self.sample_count[i].clamp_min(1)
                    ),
                    saturation_fraction=float(
                        self.saturation_count[i] / self.sample_count[i].clamp_min(1)
                    ),
                    stage_variation=float(self.stage_change[i]),
                    recoveries=int(self.supervisor.recoveries[i]),
                    control_abort=bool(self.supervisor.aborted[i]),
                    abort_reason=int(self.supervisor.abort_reason[i]),
                    actual_authority=bool(self.applied_authority[i]),
                    next_authority=bool(self.supervisor.authority[i]),
                    estimated_dwell_s=float(self.supervisor.support_s[i]),
                    terminal_observation=obs[i].tolist(),
                    terminated=bool(terminated[i]),
                    truncated=bool(cut[i]),
                    bootstrap=0.0 if terminated[i] else None,
                )
            )
        if ids.numel() and self.render_mode == "rgb_array":
            self.sim.render()
            self.extras["terminal_frame"] = self.render()
        return terminated, cut

    def _get_rewards(self):
        """Return dense physical-sample rewards plus the unified policy-step terminal event."""
        return self.step_reward.clone()

    def _get_observations(self):
        """Encode deployment state only, with physical remaining task time."""
        remaining = (
            (self.cfg.episode_length_s - self.evaluator.elapsed_s).clamp_min(0).float()
        )
        return {"policy": self.encoder.encode(self.estimate, self.memory, remaining)}

    def _reset_idx(self, env_ids):
        """Reset selected physics, sensor queue and control/evaluation histories with no global step."""
        ids = self.robot._ALL_INDICES if env_ids is None else env_ids
        super()._reset_idx(ids)
        base_seeds = self.cfg.scenario_seeds or [
            int(self.cfg.seed or 0) + i for i in range(self.num_envs)
        ]
        seeds = [
            base_seeds[
                (int(i) + int(self.episode_index[i]) * self.num_envs) % len(base_seeds)
            ]
            for i in ids.tolist()
        ]
        self.scene_seed[ids] = torch.tensor(seeds, device=self.device)
        self.trajectory.reset(ids, seeds, self.terrain.env_origins[ids])
        self.driver.reset(ids)
        self.provider.reset(ids)
        self.memory.reset(ids)
        self.supervisor.reset(ids)
        self.evaluator.reset(ids, self._sim_step_counter)
        for x in (
            self.force,
            self.torque,
            self.unload_force,
            self.unload_torque,
            self.previous_velocity,
            self.sample_count,
            self.terminal_count,
            self.false_positive,
            self.false_negative,
            self.max_force,
            self.saturation_count,
            self.stage_change,
            self.episode_return,
            self.actor_return,
            self.terminal_return,
            self.raw_stage_max,
            self.previous_raw_stage,
            self.stage_decrease_events,
            self.stage_increase_events,
            self.external_cut,
            self.contact_seen,
            self.first_contact_error,
            self.first_contact_velocity,
            self.first_contact_angle,
            self.first_contact_angular,
            self.first_contact_time,
        ):
            x[ids] = 0
        self.raw_stage_min[ids] = 1
        self.first_estimated_contact_s[ids] = -1
        self.applied_terminal[ids] = False
        self.applied_authority[ids] = True
        self.applied_scale[ids] = 1
        deck = self.driver.read_state()
        state = self.robot.data.default_root_state[ids].clone()
        for k, (i, seed) in enumerate(zip(ids.tolist(), seeds)):
            rng = np.random.default_rng(seed + 901)
            easy = self.trajectory.cfg["easy"]
            radius = rng.uniform(0, 0.02 if easy else 0.30)
            theta = rng.uniform(-np.pi, np.pi)
            clearance = 0.25 if easy else rng.uniform(0.4, 1.0)
            offset = state.new_tensor(
                [
                    radius * np.cos(theta) + self.vehicle.r_dc_m[0],
                    radius * np.sin(theta) + self.vehicle.r_dc_m[1],
                    clearance + 0.035,
                ]
            )
            state[k, :3] = (
                deck.p_w[i] + quat_apply(deck.q_w[i : i + 1], offset[None])[0]
            )
            state[k, 3:7] = state.new_tensor([1, 0, 0, 0])
            state[k, 7:] = 0
        self.robot.write_root_pose_to_sim(state[:, :7], ids)
        # Keep the six zero twist components in sync with the reset packet's root-link cache.
        self.robot.write_root_link_velocity_to_sim(state[:, 7:], ids)
        self.robot.write_joint_state_to_sim(
            self.robot.data.default_joint_pos[ids],
            self.robot.data.default_joint_vel[ids],
            None,
            ids,
        )
        self.estimate = self.provider.update(
            self._sensor_packet(self._sim_step_counter * self.physics_dt, ids=ids),
            self._sim_step_counter * self.physics_dt,
        )
        self.previous_error[ids] = self.estimate.contact.e_d[ids]
        self.episode_index[ids] += 1
        # DirectRLEnv will consume only samples newer than this cursor after reset.
        self.last_consumed = self._sim_step_counter

    def reset(self, seed=None, options=None):
        """Expose indexed resets through the public API while retaining ordinary SDK full reset."""
        if options is None or "env_ids" not in options:
            if seed is not None:
                self.episode_index.zero_()
            return super().reset(seed=seed, options=options)
        ids = torch.as_tensor(options["env_ids"], device=self.device, dtype=torch.long)
        if (
            ids.ndim != 1
            or ids.unique().numel() != len(ids)
            or torch.any((ids < 0) | (ids >= self.num_envs))
        ):
            raise ValueError("Invalid reset indices")
        if seed is not None:
            self.episode_index[ids] = 0
        self._reset_idx(ids)
        self.scene.write_data_to_sim()
        self.sim.forward()
        return self._get_observations(), self.extras

    def request_external_truncation(self, env_ids):
        """Request a sampling interruption after the next public step, without declaring task failure."""
        self.external_cut[env_ids] = True

    def set_profile(self, profile, scenario_seeds, *, sea_waves=None, sea_config=None):
        """Install a profile and optional frozen wave records; the caller must reset before stepping."""
        self.trajectory = make_trajectory(
            self.num_envs, self.device, profile, sea_waves=sea_waves, sea_config=sea_config
        )
        self.cfg.profile = profile
        self.cfg.scenario_seeds = list(scenario_seeds)
        self.cfg.sea_waves = sea_waves
        self.cfg.sea_config = sea_config
        self.driver.trajectory = self.trajectory
        xy = self.trajectory.cfg.get("target_xy_m", [0.0, 0.0])
        self.vehicle = VehicleModel(r_dc_m=(*xy, 0.0))
        self.provider.model = self.encoder.model = self.planner.model = self.vehicle

    def get_debug_state(self):
        """Return cloned acceptance-only state; formal actors must use policy observations."""
        return dict(
            deck_pose=self.deck.root_physx_view.get_transforms().clone(),
            deck_twist=self.deck.root_physx_view.get_velocities().clone(),
            robot_pose=self.robot.root_physx_view.get_root_transforms().clone(),
            robot_twist=self.robot.root_physx_view.get_root_velocities().clone(),
            authority=self.supervisor.authority.clone(),
            episode_index=self.episode_index.clone(),
            clock=self.driver.clock.clone(),
            targets=self.driver.targets.clone(),
            velocity=self.memory.velocity.clone(),
            stage=self.memory.stage.clone(),
            sensor_stamp=self.provider.stamp.clone(),
            support=self.supervisor.support_s.clone(),
            evaluation=self.evaluator.elapsed_s.clone(),
            sim_time=torch.full((self.num_envs,), self.sim.current_time),
            samples=self.sample_count.clone(),
        )
