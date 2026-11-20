"""Qualified CPU target/reset and raw-state boundaries; importable without Kit."""

import torch
from ..contracts import KinematicState
from quadcopter_waypoint.utils.deck_kinematic_motion import (
    reset_kinematic_native_state,
    submit_pose_target,
)
from quadcopter_waypoint.utils.physical_deck_attitude_math import (
    quat_apply,
    world_angular_velocity_from_quat_delta,
)


class DeckDriver:
    """Drive native kinematic targets at physics rate, preserving indexed reset isolation."""

    def __init__(self, asset, trajectory):
        """Allocate a persistent full-view target buffer on the native body's device."""
        self.asset, self.trajectory = asset, trajectory
        self.view = asset.root_physx_view
        self.targets = self.view.get_transforms().clone()
        self.clock = torch.zeros(
            self.view.count, device=self.targets.device, dtype=torch.float64
        )
        self.pose = torch.cat(
            (self.targets[:, :3], self.targets[:, 6:], self.targets[:, 3:6]), -1
        ).clone()
        self.twist = torch.zeros(self.view.count, 6, device=self.targets.device)
        self.ids = torch.arange(self.view.count, device=self.targets.device)

    def reset(self, ids):
        """Reset selected native twist/pose/targets without a global solve; retain other rows."""
        self.clock[ids] = 0
        pose, _ = self.trajectory.sample(self.clock)
        reset_kinematic_native_state(self.view, ids)
        self.asset.write_root_pose_to_sim(pose[ids].float(), ids)
        submit_pose_target(self.view, self.targets, pose[ids].float(), ids)
        self.pose[ids] = pose[ids].float()
        self.twist[ids] = 0

    def advance(self, dt):
        """Submit the upcoming endpoint, recording interval twist rather than endpoint derivative."""
        previous = self.pose.clone()
        self.clock += dt
        pose, _ = self.trajectory.sample(self.clock)
        self.pose.copy_(pose.float())
        submit_pose_target(self.view, self.targets, self.pose, self.ids)
        self.twist[:, :3] = (self.pose[:, :3] - previous[:, :3]) / dt
        self.twist[:, 3:] = world_angular_velocity_from_quat_delta(
            previous[:, 3:], self.pose[:, 3:], dt
        )

    def read_state(self):
        """Read solved native state and shift COM to the top-centre deck frame (metres)."""
        raw = self.view.get_transforms().clone()
        q = torch.cat((raw[:, 6:], raw[:, 3:6]), -1)
        twist = self.view.get_velocities().clone()
        offset = quat_apply(q, raw.new_tensor([0, 0, 0.02]).expand(len(raw), 3))
        return KinematicState(
            raw[:, :3] + offset,
            q,
            twist[:, :3] + torch.cross(twist[:, 3:], offset, dim=-1),
            twist[:, 3:],
        )


class VelocitySurrogate:
    """100 Hz SIM_MODEL_ONLY Route A executor, reusing the established attitude/rate response."""

    def __init__(self, mass, inertia, limits):
        """Bind simulator-read mass/inertia and matching velocity/tilt limits."""
        from quadcopter_waypoint.utils.vectorized_px4_like_controller import (
            VectorizedPx4LikeController,
            VectorizedPx4LikeControllerConfig,
        )

        self.mass, self.inertia, self.limits = mass, inertia, limits
        self.controller = VectorizedPx4LikeController(
            VectorizedPx4LikeControllerConfig(
                max_acceleration=limits.max_acceleration,
                max_tilt_rad=limits.max_tilt_rad,
            )
        )

    def compute(self, reference, body):
        """Produce body-FLU simulation wrench from the final, coherent acceleration/attitude pair."""
        from quadcopter_waypoint.utils.physical_deck_attitude_math import (
            quat_apply_inverse,
        )

        # The existing controller has no FF argument. Equivalent velocity error reproduces the
        # final acceleration exactly, preserving its proven thrust and attitude/rate response.
        equivalent_v = body.v_w + reference.final_acceleration / body.v_w.new_tensor(
            self.limits.velocity_gain
        )
        return self.controller.compute(
            equivalent_v,
            body.v_w,
            body.q_w,
            quat_apply_inverse(body.q_w, body.omega_w),
            self.mass,
            self.inertia,
            9.81,
            attitude_reference_wxyz=reference.attitude_wxyz,
        )


def read_body_state(robot):
    """Read solved root-link ENU pose/twist; legacy root_lin_vel_w belongs to COM, a different point."""
    return KinematicState(
        robot.data.root_link_pos_w.clone(),
        robot.data.root_link_quat_w.clone(),
        robot.data.root_link_lin_vel_w.clone(),
        robot.data.root_link_ang_vel_w.clone(),
    )


def snapshot_contact_audit(deck_sensor, ground_sensor, source, *, threshold, reset=False, last_solved=None):
    """Copy contact forces in N from one reset or a solve already read by the truth consumer."""
    # The public .data getter can refresh cache storage from an older PhysX solve.
    # Read the same storage inspected by read_truth or cleared by the SDK reset.
    caches = (deck_sensor._data, ground_sensor._data)
    if reset:
        cache_n = [[float(cache.force_matrix_w[0].norm(dim=-1).sum()),
                    float(cache.force_matrix_w_history[0].norm(dim=-1).amax())]
                   for cache in caches]
        prior = None if last_solved is None else dict(last_solved, force_n=last_solved["force_n"].copy())
        return dict(contact_audit_version=2, contact=None, ground_contact=None, raw_contact_force_n=None,
                    contact_cache_n=cache_n, contact_readback=prior, contact_readback_fresh=False)

    deck_force, ground_force = (cache.force_matrix_w[0].norm(dim=-1).sum() for cache in caches)
    # Compare at the sensor dtype, matching read_truth at the exact force threshold.
    return dict(contact_audit_version=2, contact=bool(deck_force > threshold),
                ground_contact=bool(ground_force > threshold), raw_contact_force_n=float(deck_force),
                contact_cache_n=None, contact_readback=dict(source, force_n=[float(deck_force), float(ground_force)]),
                contact_readback_fresh=True)


def read_truth(robot, driver, deck_sensor, ground_sensor, model, origins, cfg, dt, *, diagnostics=None):
    """Return solved truth at dt seconds, optionally recording fatal, footprint and ENU tracking evidence."""
    from ..contracts import TruthSnapshot
    from ..geometry import contact_state
    from quadcopter_waypoint.utils.physical_deck_attitude_math import quat_apply_inverse

    body, deck = read_body_state(robot), driver.read_state()
    c = contact_state(body, deck, model)
    normal = quat_apply(
        deck.q_w, deck.p_w.new_tensor([0.0, 0.0, 1.0]).expand_as(deck.p_w)
    )
    body_up = quat_apply(body.q_w, normal.new_tensor([0.0, 0.0, 1.0]).expand_as(normal))
    angle = torch.acos((body_up * normal).sum(-1).clamp(-1, 1))
    angular = body.omega_w.norm(dim=-1)
    forces = []
    for sensor in (deck_sensor, ground_sensor):
        matrix = sensor.data.force_matrix_w
        forces.append(matrix.reshape(len(body.p_w), -1, 3).norm(dim=-1).sum(dim=-1))
    force, ground_force = forces
    contact = force > cfg["contact_force_n"]
    ground = ground_force > cfg["contact_force_n"]
    # Collision footprint is relative to deck centre; target accuracy uses eccentric c separately.
    footprint = quat_apply_inverse(deck.q_w, c.p_f_w - deck.p_w)
    inside = (footprint[:, :2].abs() < (0.25 - cfg["edge_margin_m"])).all(-1)
    penetration = (-c.e_d[:, 2]).clamp_min(0)
    hard = contact & (
        (force > cfg["hard_force_n"])
        | (force * dt > cfg["hard_impulse_ns"])
        | (c.u_d[:, 2].abs() > cfg["hard_normal_speed_mps"])
        | (penetration > cfg["fatal_penetration_m"])
    )
    safe = (
        contact
        & ~ground
        & inside
        & (c.e_d[:, :2].norm(dim=-1) < cfg["success_radius_m"])
        & ~hard
        & (c.u_d[:, 2].abs() < cfg["safe_normal_speed_mps"])
        & (c.u_d[:, :2].norm(dim=-1) < cfg["safe_tangent_speed_mps"])
        & (angular < cfg["safe_angular_speed_rps"])
        & (angle < cfg["safe_body_deck_angle_deg"] * torch.pi / 180)
        & (body_up[:, 2] > cfg["safe_world_up"])
        & (penetration <= cfg["success_penetration_m"])
    )
    relative_xy = body.p_w[:, :2] - origins[:, :2]
    radius = relative_xy.norm(dim=-1)
    missed = (~inside) & (c.e_d[:, 2] < 0)
    low = body.p_w[:, 2] < cfg["min_crash_height_m"]
    high = body.p_w[:, 2] > cfg["max_flight_height_m"]
    outside = radius > cfg["max_xy_distance_m"]
    fatal = ground | hard | missed | low | high | outside
    if diagnostics is not None:
        diagnostics.update(
            robot_xy_from_origin_m=relative_xy.tolist(),
            robot_z_m=body.p_w[:, 2].tolist(),
            body_linear_velocity_w_mps=body.v_w.tolist(),
            footprint_inside=inside.tolist(),
            world_radius_m=radius.tolist(),
            fatal=fatal.tolist(),
            ground_slab_force_n=ground_force.tolist(),
            ground_slab_contact=ground.tolist(),
            hard_deck_contact=hard.tolist(),
            missed_deck_footprint=missed.tolist(),
            world_height_low=low.tolist(),
            world_height_high=high.tolist(),
            world_radius_exceeded=outside.tolist(),
        )
    return TruthSnapshot(contact, safe, fatal, c, force, angle, angular)
