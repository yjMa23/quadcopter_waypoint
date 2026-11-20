"""Foot-relative action mapping and bounded Route A acceleration/thrust coordination."""

from dataclasses import dataclass
import math
import torch
from .contracts import ReferenceCommand
from .geometry import relative_action_to_body_reference
from quadcopter_waypoint.utils.physical_deck_attitude_math import (
    quat_apply,
    quat_from_rotation_matrix,
)
from quadcopter_waypoint.utils.vectorized_px4_like_controller import (
    _desired_rotation_from_thrust_and_heading,
)


@dataclass(frozen=True)
class ControlLimits:
    """Pilot SI limits; terminal acceleration slack bounds deviation from velocity tracking."""

    max_speed: float = 0.8
    max_reference_acceleration: float = 2.0
    max_reference_jerk: float = 8.0
    max_acceleration: float = 5.0
    max_tilt_rad: float = math.radians(35)
    terminal_slack: float = 0.35
    stage_rate: float = 1.5
    response_time_s: float = 0.25
    velocity_gain: tuple = (2.0, 2.0, 2.5)
    load_target_n: float = 0.060
    max_loading_mps2: float = 2.0

    @classmethod
    def from_config(cls):
        """Load the central frozen SI control configuration used by runtime and fingerprints."""
        import yaml
        from .motion import CONFIG_ROOT

        c = yaml.safe_load((CONFIG_ROOT / "control.yaml").read_text())
        return cls(
            max_speed=c["max_speed_mps"],
            max_reference_acceleration=c["max_reference_acceleration_mps2"],
            max_reference_jerk=c["max_reference_jerk_mps3"],
            max_acceleration=c["max_acceleration_mps2"],
            max_tilt_rad=math.radians(c["max_tilt_deg"]),
            terminal_slack=c["terminal_acceleration_slack_mps2"],
            stage_rate=c["stage_rate_per_s"],
            response_time_s=c["reference_response_time_s"],
            velocity_gain=tuple(c["velocity_gain"]),
            load_target_n=c["load_target_n"],
            max_loading_mps2=c["max_loading_mps2"],
        )


@dataclass(frozen=True)
class AppliedReference:
    """Executable Route A command plus final acceleration and traceable projection diagnostics."""

    command: ReferenceCommand
    raw_velocity: torch.Tensor
    final_acceleration: torch.Tensor
    attitude_wxyz: torch.Tensor
    saturated: torch.Tensor
    attitude_residual_rad: torch.Tensor
    loading_mps2: torch.Tensor


def limit_norm(vector, maximum):
    """Project N×3 vectors into a Euclidean ball; maximum may be N×1 or scalar."""
    return vector * torch.clamp(
        torch.as_tensor(maximum, device=vector.device, dtype=vector.dtype)
        / vector.norm(dim=-1, keepdim=True).clamp_min(1e-9),
        max=1.0,
    )


def check_feasibility(acceleration, requested_normal, tolerance_rad=0.05):
    """Return whether the requested thrust direction is compatible with the specified ENU acceleration."""
    force = acceleration + acceleration.new_tensor([0, 0, 9.81])
    normal = force / force.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    return torch.acos((normal * requested_normal).sum(-1).clamp(-1, 1)) <= tolerance_rad


class TerminalCoordinator:
    """Project attitude improvement into a small velocity-loop acceleration slack set."""

    def __init__(self, limits):
        """Bind deterministic acceleration/tilt constraints; no independent attitude input is sent."""
        self.limits = limits

    def coordinate(self, base_acceleration, deck_normal, weight, velocity_error,
                   previous_acceleration=None, dt=0.01):
        """Project ENU acceleration/normal using stage weight; optional prior/dt bound final jerk."""
        limits = self.limits
        base = limit_norm(base_acceleration, limits.max_acceleration)
        gravity = base.new_tensor([0.0, 0.0, 9.81])
        # Preserve vertical tracking while approaching deck normal only within declared lateral slack.
        wanted = (base[:, 2:3] + 9.81).clamp_min(0.1) * deck_normal / deck_normal[
            :, 2:3
        ].clamp_min(0.3) - gravity
        slack = limits.terminal_slack * weight * (1 - velocity_error / 0.4).clamp(0, 1)
        delta = limit_norm(wanted - base, slack[:, None])
        acceleration = limit_norm(base + delta, limits.max_acceleration)
        heading = base.new_tensor([1.0, 0.0, 0.0]).expand_as(base)
        rotation, force, tilt_sat = _desired_rotation_from_thrust_and_heading(
            acceleration + gravity, heading, limits.max_tilt_rad
        )
        # Acceleration and attitude are derived from the SAME projected specific force.
        acceleration = force - gravity
        if previous_acceleration is not None:
            # A segment between feasible forces stays inside the acceleration ball/tilt cone.
            # Apply the final jerk bound to loading and velocity feedback together, including exit.
            acceleration = previous_acceleration + limit_norm(
                acceleration - previous_acceleration, limits.max_reference_jerk * dt)
            rotation, force, tilt_sat = _desired_rotation_from_thrust_and_heading(
                acceleration + gravity, heading, limits.max_tilt_rad)
            acceleration = force - gravity
        residual = torch.acos((rotation[:, :, 2] * deck_normal).sum(-1).clamp(-1, 1))
        return (
            acceleration,
            quat_from_rotation_matrix(rotation),
            dict(attitude_residual_rad=residual, tilt_saturated=tilt_sat),
        )


class ReferencePlanner:
    """Decode normalized relative velocity/stage and constrain the complete world reference."""

    def __init__(self, model, limits=ControlLimits(), mass_kg=0.0282000024, *,
                 descent_decoupled=False):
        """Bind geometry, SI limits and mass, with an opt-in experiment for negative deck-z actions."""
        self.model, self.limits = model, limits
        self.mass_kg = mass_kg
        self.descent_decoupled = descent_decoupled
        self.coordinator = TerminalCoordinator(limits)

    def step(self, action, estimate, memory, dt, now_s):
        """Advance causal reference memory at 100 Hz; return executable command and diagnostics."""
        a = action.clamp(-1, 1)
        target = (a[:, 3] + 1) * 0.5
        memory.stage.add_(
            (target - memory.stage).clamp(
                -self.limits.stage_rate * dt, self.limits.stage_rate * dt
            )
        )
        relative = a[:, :3] * a.new_tensor([0.4, 0.4, 0.3])
        # The experiment isolates stage's effect on descent velocity. The same filtered
        # stage still drives the observation, loading and attitude coordination.
        if not self.descent_decoupled:
            relative[:, 2] = torch.where(
                relative[:, 2] < 0,
                relative[:, 2] * (0.1 + 0.9 * memory.stage),
                relative[:, 2],
            )
        raw = relative_action_to_body_reference(
            estimate.body, estimate.deck, self.model, relative
        )
        raw = torch.where(estimate.valid[:, None], raw, torch.zeros_like(raw))
        target_v = limit_norm(raw, self.limits.max_speed)
        # A finite response time brakes before the target; dividing by dt creates a jerk-limited
        # bang-bang overshoot and injects spurious acceleration feedforward into the attitude loop.
        desired_a = limit_norm(
            (target_v - memory.velocity) / self.limits.response_time_s,
            self.limits.max_reference_acceleration,
        )
        reference_a = memory.acceleration + limit_norm(
            desired_a - memory.acceleration, self.limits.max_reference_jerk * dt
        )
        applied_v = limit_norm(
            memory.velocity + reference_a * dt, self.limits.max_speed
        )
        reference_a = (applied_v - memory.velocity) / dt
        error = applied_v - estimate.body.v_w
        ff = reference_a
        base = error * error.new_tensor(self.limits.velocity_gain) + ff
        normal = quat_apply(
            estimate.deck.q_w, raw.new_tensor([0.0, 0.0, 1.0]).expand_as(raw)
        )
        near = (1 - estimate.contact.e_d[:, 2].clamp_min(0) / 0.25).clamp(0, 1)
        from quadcopter_waypoint.utils.physical_deck_attitude_math import quat_apply_inverse

        footprint = quat_apply_inverse(estimate.deck.q_w, estimate.contact.p_f_w - estimate.deck.p_w)
        # Load only slow, in-footprint, near-contact descent. This is not an alternate actor:
        # its velocity intent and continuous stage set both permission and the force target.
        eligible = (estimate.valid & (estimate.load_valid if estimate.load_valid is not None else False)
                    & (estimate.age_s <= 0.03 + 1e-9)
                    & (estimate.contact.e_d[:, 2].abs() < 0.025)
                    & (estimate.contact.e_d[:, :2].norm(dim=-1) < 0.12)
                    & (footprint[:, :2].abs() < 0.225).all(-1)
                    & (estimate.contact.u_d[:, 2].abs() < 0.25)
                    & (estimate.contact.u_d[:, :2].norm(dim=-1) < 0.25)
                    & (estimate.body.omega_w.norm(dim=-1) < 1.5)
                    & (a[:, 2] < 0))
        target_normal_a = -self.limits.load_target_n / self.mass_kg * memory.stage
        loading = ((base * normal).sum(-1) - target_normal_a).clamp_min(0)
        loading = torch.minimum(loading, self.limits.max_loading_mps2 * memory.stage)
        loading = torch.where(eligible, loading, torch.zeros_like(loading))
        loaded_base = base - normal * loading[:, None]
        acceleration, q, diag = self.coordinator.coordinate(
            loaded_base, normal, memory.stage * near, error.norm(dim=-1),
            memory.final_acceleration, dt,
        )
        # Encode only the extra acceleration required beyond the same velocity feedback term.
        executable_ff = acceleration - error * error.new_tensor(
            self.limits.velocity_gain
        )
        command = ReferenceCommand(
            now_s,
            now_s + 0.08,
            "velocity",
            applied_v.clone(),
            executable_ff,
            torch.zeros_like(target),
            torch.zeros_like(target),
        )
        memory.velocity.copy_(applied_v)
        memory.acceleration.copy_(reference_a)
        memory.final_acceleration.copy_(acceleration)
        saturated = ((raw - applied_v).norm(dim=-1) > 1e-5) | (
            (base - acceleration).norm(dim=-1) > 1e-5
        )
        return AppliedReference(
            command, raw, acceleration, q, saturated, diag["attitude_residual_rad"], loading
        )
