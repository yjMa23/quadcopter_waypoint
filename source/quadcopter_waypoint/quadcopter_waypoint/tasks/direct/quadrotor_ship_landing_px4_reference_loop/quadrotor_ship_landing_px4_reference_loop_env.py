"""CPU reference loop: public 42D policy interface and physical-time terminal handover."""

import torch
from isaaclab.utils import configclass
from quadcopter_waypoint.tasks.direct.quadrotor_ship_landing_px4_continuous_stage.quadrotor_ship_landing_px4_continuous_stage_env import (
    QuadcopterShipLandingPx4ContinuousStageEnv,
    QuadcopterShipLandingPx4ContinuousStageEnvCfg,
)
from quadcopter_waypoint.utils.landing_lifecycle import (
    LandingLifecycle,
    LandingLifecycleCfg,
)
from quadcopter_waypoint.utils.reference_loop_contract import (
    CONTRACT,
    build_observation,
)
from quadcopter_waypoint.utils.physical_deck_attitude_math import (
    quat_apply_inverse,
    local_to_world_position,
)


@configclass
class QuadcopterShipLandingPx4ReferenceLoopEnvCfg(
    QuadcopterShipLandingPx4ContinuousStageEnvCfg
):
    """Frozen CPU task configuration; easy profiles only specialize initial/motion distributions."""

    observation_space = 42
    deck_motion_mode = "physics_rate_kinematic_v1"
    profile = "static_easy"

    def __post_init__(self):
        """Default this CPU-qualified task to CPU while leaving inherited legacy defaults unchanged."""
        super().__post_init__()
        self.sim.device = "cpu"


class QuadcopterShipLandingPx4ReferenceLoopEnv(
    QuadcopterShipLandingPx4ContinuousStageEnv
):
    """Use normal velocity attitude until support, then unload the actual wrench and observe retention."""

    cfg: QuadcopterShipLandingPx4ReferenceLoopEnvCfg

    def __init__(self, cfg, render_mode=None, **kwargs):
        """Build the qualified CPU task, freezing physical/control parameters inherited from legacy."""
        if cfg.profile not in (
            "static_easy",
            "translation_easy",
            "heave_easy",
            "mixed_nominal",
        ):
            raise ValueError(f"Unknown reference-loop profile: {cfg.profile}")
        if (
            cfg.deck_motion_mode != "physics_rate_kinematic_v1"
            or str(cfg.sim.device) != "cpu"
        ):
            raise ValueError(
                "ReferenceLoop v1 requires physics_rate_kinematic_v1 on CPU"
            )
        if cfg.profile != "mixed_nominal":
            cfg.pad_velocity_xy_range = 0.0
            cfg.deck_roll_amplitude_min_deg = cfg.deck_roll_amplitude_max_deg = 0.0
            cfg.deck_pitch_amplitude_min_deg = cfg.deck_pitch_amplitude_max_deg = 0.0
            cfg.pad_heave_amplitude_min = cfg.pad_heave_amplitude_max = (
                0.03 if cfg.profile == "heave_easy" else 0.0
            )
            cfg.pad_heave_frequency_min = cfg.pad_heave_frequency_max = 0.20
        super().__init__(cfg, render_mode, **kwargs)
        self.lifecycle = LandingLifecycle(
            self.num_envs, self.device, LandingLifecycleCfg()
        )
        self._unload_thrust = torch.zeros_like(self._thrust)
        self._unload_moment = torch.zeros_like(self._moment)
        self._ignored_samples = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.long
        )
        self._last_consumed = self._sim_step_counter
        self.contract = CONTRACT.copy()

    def _reference_alignment_weight(self, kinematics):
        """Select executable velocity-control attitude, without early deck-normal blending."""
        return torch.zeros_like(kinematics["surface_clearance"])

    def _consume_physics_sample(self, sample_id):
        """Evaluate solved samples once, including the last decimation interval before automatic reset."""
        if sample_id <= self._last_consumed:
            return
        if sample_id != self._last_consumed + 1:
            raise RuntimeError("reference-loop physics sample missing")
        terms = self._compute_landing_terms()
        previous = self.lifecycle.stage.clone()
        self.lifecycle.update(
            sample_id,
            self.physics_dt,
            terms["deck_contact"],
            terms["safe_contact"],
            terms["crash"],
        )
        entered = (previous < self.lifecycle.UNLOADING) & (
            self.lifecycle.stage == self.lifecycle.UNLOADING
        )
        self._unload_thrust[entered] = self._thrust[entered]
        self._unload_moment[entered] = self._moment[entered]
        self.extras.setdefault("reference_loop_physics", []).append(
            dict(
                sample_id=sample_id,
                contact=terms["deck_contact"].tolist(),
                safe_contact=terms["safe_contact"].tolist(),
                fatal=terms["crash"].tolist(),
                force_N=terms["deck_force"].tolist(),
                clearance_m=terms["landing_surface_clearance"].tolist(),
                stage=self.lifecycle.stage.tolist(),
                support_s=self.lifecycle.support_s.tolist(),
                retention_s=self.lifecycle.retention_s.tolist(),
                unload_fraction=self.lifecycle.unload_fraction.tolist(),
            )
        )
        self._last_consumed = sample_id
        self._deck_contact.copy_(terms["deck_contact"])
        self._safe_contact.copy_(terms["safe_contact"])
        self._ground_contact.copy_(terms["ground_contact"])
        self._hard_contact |= terms["hard_contact"]
        self._deck_miss |= terms["deck_miss"]
        self._ground_crash |= terms["ground_crash"]
        self._successful_settle.copy_(self.lifecycle.support_s >= 0.12)

    def _pre_physics_step(self, actions):
        """Begin one policy interval and retain solved-sample diagnostics separately from policy input."""
        self.extras["reference_loop_physics"] = []
        self.extras.pop("reference_loop_terminal_frame", None)
        super()._pre_physics_step(actions)

    def _apply_action(self):
        """Consume the preceding interval, run unchanged PID, then apply explicit terminal wrench scaling."""
        self._consume_physics_sample(self._sim_step_counter - 1)
        super()._apply_action()
        terminal = self.lifecycle.stage >= self.lifecycle.UNLOADING
        # Smoothstep starts at the last actually applied wrench and ends at zero; physics stays unchanged.
        u = self.lifecycle.unload_fraction.to(self._thrust.dtype)
        scale = (1 - u * u * (3 - 2 * u))[:, None, None]
        self._thrust[terminal] = (self._unload_thrust * scale)[terminal]
        self._moment[terminal] = (self._unload_moment * scale)[terminal]
        self._ignored_samples += terminal.long()
        self._robot.permanent_wrench_composer.set_forces_and_torques(
            body_ids=self._body_id, forces=self._thrust, torques=self._moment
        )

    def _get_dones(self):
        """Latch terminal snapshots before DirectRLEnv resets; failures are terminated, limits truncated."""
        self._consume_physics_sample(self._sim_step_counter)
        self._landing_success.copy_(self.lifecycle.success)
        self._crash.copy_(self.lifecycle.failure)
        terminated = self._landing_success | self._crash
        truncated = (self.episode_length_buf >= self.max_episode_length) & ~terminated
        ids = torch.nonzero(terminated | truncated, as_tuple=False).flatten()
        records = []
        if ids.numel():
            snapshots = self.lifecycle.snapshot(ids)
            terms = self._compute_landing_terms()
            obs = self._get_observations()["policy"]
            for index, env_id in enumerate(ids.tolist()):
                row = {name: value[index].tolist() for name, value in snapshots.items()}
                row.update(
                    env_id=env_id,
                    terminated=bool(terminated[env_id]),
                    truncated=bool(truncated[env_id]),
                    reason=(
                        LandingLifecycle.FAILURE_REASONS[row["failure_code"]]
                        if row["failure"]
                        else "success" if row["success"] else "timeout"
                    ),
                    terminal_observation=obs[env_id].tolist(),
                    robot_state=self._robot.data.root_state_w[env_id].tolist(),
                    deck_pose=self._deck_reference_state()[0][env_id].tolist(),
                    deck_twist=self._deck_reference_state()[1][env_id].tolist(),
                    applied_thrust=self._thrust[env_id].tolist(),
                    applied_moment=self._moment[env_id].tolist(),
                    horizontal_error=float(terms["horizontal_error"][env_id]),
                    ignored_action_fraction=float(
                        self._ignored_samples[env_id] / max(row["samples"], 1)
                    ),
                )
                records.append(row)
        if ids.numel() and self.render_mode == "rgb_array":
            # Capture the true final solved state before automatic reset changes the visible scene.
            self.sim.render()
            self.extras["reference_loop_terminal_frame"] = self.render()
        self.extras["reference_loop_episodes"] = records
        return terminated, truncated

    def _get_observations(self):
        """Append deck-frame bottom-point errors, applied reference history and lifecycle to legacy 22D."""
        base = super()._get_observations()["policy"]
        k = self._contact_kinematics()
        error = k["bottom_point_deck"].clone()
        error[:, 2] -= 0.5 * self.cfg.pad_thickness
        velocity = quat_apply_inverse(k["deck_quat_w"], k["relative_velocity_w"])
        life = self.lifecycle
        return {
            "policy": build_observation(
                base,
                error,
                velocity,
                self._relative_velocity_ref_d,
                self._attitude_reference_wxyz,
                life.stage,
                life.support_s,
                life.retention_s,
                life.unload_fraction,
            )
        }

    def _reset_idx(self, env_ids):
        """Reset selected rows with existing native reset; easy initial state belongs to task profiles."""
        ids = self._robot._ALL_INDICES if env_ids is None else env_ids
        super()._reset_idx(env_ids)
        self.episode_length_buf[ids] = (
            0  # Full episodes have a physical horizon, without legacy randomized ages.
        )
        if hasattr(self, "lifecycle"):
            self.lifecycle.reset(ids, self._sim_step_counter)
            self._unload_thrust[ids] = 0
            self._unload_moment[ids] = 0
            self._ignored_samples[ids] = 0
        if self.cfg.profile != "mixed_nominal":
            self._deck_xy_velocity_w[ids] = 0
            if self.cfg.profile == "translation_easy":
                self._deck_xy_velocity_w[ids, 0] = 0.10
            self._write_absolute_deck_state(ids)
            pose, velocity, _, _ = self._compute_absolute_deck_state(ids)
            state = self._robot.data.default_root_state[ids].clone()
            offset = torch.zeros(len(ids), 3, device=self.device)
            offset[:, :2].uniform_(-0.02, 0.02)
            offset[:, 2] = (
                0.5 * self.cfg.pad_thickness
                + self.cfg.robot_landing_surface_offset
                + 0.25
            )
            state[:, :3] = local_to_world_position(pose[:, :3], pose[:, 3:7], offset)
            state[:, 3:7] = pose[:, 3:7]
            state[:, 7:10] = velocity[:, :3]
            state[:, 10:13] = 0
            self._robot.write_root_pose_to_sim(state[:, :7], ids)
            self._robot.write_root_velocity_to_sim(state[:, 7:], ids)
            self._reset_continuous_reference_state(ids)
        terms = self._compute_landing_terms()
        self._previous_horizontal_error[ids] = terms["horizontal_error"][ids]
        self._previous_height_error[ids] = terms["height_error"][ids]

    def reset(self, seed=None, options=None):
        """Support explicit selected-row resets through the public API without advancing physics."""
        if options is None or "env_ids" not in options:
            return super().reset(seed=seed, options=options)
        ids = torch.as_tensor(options["env_ids"], device=self.device, dtype=torch.long)
        if (
            ids.ndim != 1
            or ids.unique().numel() != ids.numel()
            or torch.any((ids < 0) | (ids >= self.num_envs))
        ):
            raise ValueError("env_ids must be unique valid environment indices")
        if seed is not None:
            self.seed(seed)
        self._reset_idx(ids)
        self.scene.write_data_to_sim()
        self.sim.forward()
        return self._get_observations(), self.extras

    def integration_state(self):
        """Expose cloned raw reset/cursor state for integration assertions; never a policy input."""
        state = dict(
            deck_pose=self._deck.root_physx_view.get_transforms().clone(),
            deck_twist=self._deck.root_physx_view.get_velocities().clone(),
            robot_pose=self._robot.root_physx_view.get_root_transforms().clone(),
            robot_twist=self._robot.root_physx_view.get_root_velocities().clone(),
            clock=self._deck_motion_time.clone(),
            targets=self._deck_targets_xyzw.clone(),
            reference=self._velocity_reference_w.clone(),
            attitude=self._attitude_reference_wxyz.clone(),
            sim_time=torch.full((self.num_envs,), self.sim.current_time),
            ignored=self._ignored_samples.clone(),
        )
        state.update(self.lifecycle.snapshot(self._robot._ALL_INDICES))
        return state
