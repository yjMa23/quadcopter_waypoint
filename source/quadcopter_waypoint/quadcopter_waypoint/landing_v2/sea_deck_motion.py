"""Frozen v2 diagnostic trajectories using the historical engineering sea-state surrogate."""

import math

import torch
import yaml

from .motion import CONFIG_ROOT, DeckTrajectory
from quadcopter_waypoint.utils.physical_deck_attitude_math import (
    conservative_minimum_deck_bottom_height,
    quat_apply,
    quat_from_euler_xyz,
    world_angular_velocity_from_quat_delta,
    world_angular_velocity_from_xyz_rates,
)
from quadcopter_waypoint.utils.sea_state_motion import (
    SurrogateResponseConfig,
    angular_frequency_grid,
    conservative_component_bound,
    sample_jonswap_components,
    scale_components_to_bound,
    surrogate_vessel_response_components,
    synthesize_components,
)
from quadcopter_waypoint.utils.sea_state_profiles import load_sea_state_profiles


SEA_DECK_PROFILES = {angle: f"sea_deck_gap_dir{angle:03d}" for angle in (0, 45, 90)}
DOFS = ("heave", "roll", "pitch")
SEA_STATE_PROFILE_PATH = CONFIG_ROOT.parents[1] / "benchmarks/sea_state/profiles.yaml"

# Geometry follows ShipLandingV2Cfg and DeckDriver: a 50 × 50 × 4 cm deck over the 1 cm slab top.
BASE_HEIGHT_M = 0.30
HALF_XY_M = 0.25
HALF_THICKNESS_M = 0.02
GROUND_TOP_M = 0.01


def nominal_sea_state_config():
    """Expand the historical profile and its task defaults into a JSON-ready model configuration."""
    profile = "nominal_stochastic"
    defaults = SurrogateResponseConfig()
    env = {
        # These task defaults are cross-checked against the legacy config in the directed test.
        "sea_state_num_components": 24,
        "sea_state_frequency_min_hz": 0.05,
        "sea_state_frequency_max_hz": 0.80,
        "sea_state_max_heave_m": 0.12,
        "sea_state_max_roll_deg": 8.0,
        "sea_state_max_pitch_deg": 8.0,
        "sea_state_heave_damping_ratio": defaults.heave_damping_ratio,
        "sea_state_roll_damping_ratio": defaults.roll_damping_ratio,
        "sea_state_pitch_damping_ratio": defaults.pitch_damping_ratio,
    }
    env.update(load_sea_state_profiles(SEA_STATE_PROFILE_PATH)[profile]["env"])
    return {"source_profile": profile, "env": env}


def _frequency_grid(env, device):
    """Return the historical midpoint angular-frequency grid in rad/s at v2 trajectory precision."""
    return angular_frequency_grid(
        env["sea_state_num_components"],
        env["sea_state_frequency_min_hz"],
        env["sea_state_frequency_max_hz"],
        device=device,
        dtype=torch.float64,
    )


def make_wave(seed, config):
    """Generate one CPU-seeded JSON wave with SI components and no direction-dependent RNG."""
    env = config["env"]
    omega, delta_omega = _frequency_grid(env, "cpu")
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    parameters = []
    for name, unit in (("hs", "_m"), ("tp", "_s"), ("gamma", "")):
        parameters.append(
            torch.empty(1, dtype=torch.float64).uniform_(
                env[f"sea_state_{name}_min{unit}"],
                env[f"sea_state_{name}_max{unit}"],
                generator=generator,
            )
        )
    _, amplitudes, phases = sample_jonswap_components(
        *parameters, omega, delta_omega, generator=generator
    )
    hs, tp, gamma = (float(value) for value in parameters)
    return dict(
        seed=int(seed), hs_m=hs, tp_s=tp, gamma=gamma,
        omega_rad_s=omega.tolist(),
        amplitudes_m=amplitudes[0].tolist(),
        phases_rad=phases[0].tolist(),
    )


def make_trajectory(n, device, profile, *, sea_waves=None, sea_config=None):
    """Select the v2 stochastic trajectory only for the three named profiles."""
    if profile in SEA_DECK_PROFILES.values():
        return SeaDeckTrajectory(n, device, profile, sea_waves, sea_config)
    return DeckTrajectory(n, device, profile)


class SeaDeckTrajectory:
    """Sample the deck COM surrogate in world ENU, plus its analytic SI twist."""

    def __init__(self, n, device, profile, waves, config):
        """Bind frozen waves keyed by seed, profile placement and model parameters for N rows."""
        if not waves or config is None:
            raise ValueError("A frozen wave set and expanded configuration are required")
        self.profile = profile
        self.cfg = yaml.safe_load((CONFIG_ROOT / "profiles.yaml").read_text())[profile]
        self.waves = {int(seed): wave for seed, wave in waves.items()}
        env = config["env"]
        self.omega, _ = _frequency_grid(env, device)
        self.response = SurrogateResponseConfig(
            heave_gain=env["sea_state_heave_gain"],
            heave_natural_frequency_hz=env["sea_state_heave_natural_frequency_hz"],
            heave_damping_ratio=env["sea_state_heave_damping_ratio"],
            roll_gain_rad_per_m=math.radians(env["sea_state_roll_gain_deg_per_m"]),
            roll_natural_frequency_hz=env["sea_state_roll_natural_frequency_hz"],
            roll_damping_ratio=env["sea_state_roll_damping_ratio"],
            pitch_gain_rad_per_m=math.radians(env["sea_state_pitch_gain_deg_per_m"]),
            pitch_natural_frequency_hz=env["sea_state_pitch_natural_frequency_hz"],
            pitch_damping_ratio=env["sea_state_pitch_damping_ratio"],
        )
        self.envelopes = (
            env["sea_state_max_heave_m"],
            math.radians(env["sea_state_max_roll_deg"]),
            math.radians(env["sea_state_max_pitch_deg"]),
        )
        # The direction is a propagation angle from body +x toward +y. It only weights the
        # roll/pitch responses: the temporal wave series uses the intrinsic frequency unchanged.
        self.direction = math.radians(self.cfg["relative_wave_direction_deg"])
        self.yaw = math.radians(self.cfg["mean_yaw_deg"])
        self.origin = self.omega.new_zeros(n, 3)
        self.translation = self.origin.new_tensor([*self.cfg["mean_velocity_xy_mps"], 0.0])
        self.unscaled = self.omega.new_zeros(n, len(DOFS), len(self.omega))
        self.scaled = torch.zeros_like(self.unscaled)
        self.phase = torch.zeros_like(self.unscaled)
        self.scales = self.omega.new_ones(n, len(DOFS))

    def reset(self, ids, seeds, origins):
        """Install frozen waves and terrain origins for selected rows without any time advance."""
        wave_amplitudes, wave_phases = [], []
        for seed in seeds:
            wave = self.waves.get(int(seed))
            if wave is None or wave["seed"] != seed:
                raise ValueError(f"Missing or mismatched frozen wave for seed {seed}")
            omega = self.omega.new_tensor(wave["omega_rad_s"])
            amplitude = self.omega.new_tensor(wave["amplitudes_m"])
            phase = self.omega.new_tensor(wave["phases_rad"])
            if (
                not torch.equal(omega, self.omega)
                or amplitude.shape != self.omega.shape
                or phase.shape != self.omega.shape
                or not (torch.isfinite(phase) & torch.isfinite(amplitude) & (amplitude >= 0)).all()
            ):
                raise ValueError(f"Invalid frozen wave components for seed {seed}")
            wave_amplitudes.append(amplitude)
            wave_phases.append(phase)

        if not wave_amplitudes:
            return
        response = surrogate_vessel_response_components(
            torch.stack(wave_amplitudes),
            torch.stack(wave_phases),
            self.omega,
            self.omega.new_full((len(seeds),), self.direction),
            self.response,
        )
        self.origin[ids] = origins.to(self.origin)
        self.origin[ids, 2] += BASE_HEIGHT_M
        for column, (name, bound) in enumerate(zip(DOFS, self.envelopes)):
            amplitudes, phases = response[name]
            scaled, scales = scale_components_to_bound(amplitudes, bound)
            self.unscaled[ids, column] = amplitudes
            self.scaled[ids, column] = scaled
            self.phase[ids, column] = phases
            self.scales[ids, column] = scales

    def _dofs(self, time_s, amplitudes, phase):
        """Return heave (m), roll/pitch (rad), and derivatives at each requested row time (s)."""
        value, rate = synthesize_components(
            time_s.repeat_interleave(len(DOFS)),
            self.omega,
            amplitudes.flatten(0, 1),
            phase.flatten(0, 1),
        )
        return value.reshape(-1, len(DOFS)), rate.reshape(-1, len(DOFS))

    def _pose_twist(self, time_s, origin, values, rates):
        """Map one response batch to COM pose (xyz/wxyz) and twist in world coordinates."""
        heave, roll, pitch = values.unbind(-1)
        heave_rate, roll_rate, pitch_rate = rates.unbind(-1)
        yaw = torch.full_like(roll, self.yaw)
        # Align with the existing centered v2 moving profiles and keep ground/collision placement.
        p = origin + (time_s[:, None] - self.cfg["center_translation_s"]) * self.translation
        p[:, 2] += heave
        q = quat_from_euler_xyz(roll, pitch, yaw)
        v = self.translation.expand_as(p).clone()
        v[:, 2] = heave_rate
        omega = world_angular_velocity_from_xyz_rates(
            roll, pitch, yaw, roll_rate, pitch_rate, torch.zeros_like(yaw)
        )
        return torch.cat((p, q), dim=-1), torch.cat((v, omega), dim=-1)

    def sample(self, time_s):
        """Return one COM pose and analytic world twist per supplied time in seconds since reset."""
        time_s = time_s.to(self.omega)
        values, rates = self._dofs(time_s, self.scaled, self.phase)
        return self._pose_twist(time_s, self.origin, values, rates)

    def statistics(self, row=0):
        """Report one initialized row's scales and 100 Hz motion statistics over the full 10 s path."""
        dt = 0.01
        time_s = self.omega.new_tensor(range(1001)) * dt
        phases = self.phase[row].expand(len(time_s), -1, -1)
        dofs = {}
        for label, amplitudes in (("unscaled", self.unscaled), ("scaled", self.scaled)):
            values, rates = self._dofs(time_s, amplitudes[row].expand(len(time_s), -1, -1), phases)
            for i, name in enumerate(DOFS):
                response = dofs.setdefault(name, {
                    "scale_factor": float(self.scales[row, i]), "envelope": self.envelopes[i],
                })
                response[label] = dict(
                    component_bound=float(conservative_component_bound(amplitudes[row, i])),
                    rms_value=float(values[:, i].square().mean().sqrt()),
                    max_abs_value=float(values[:, i].abs().max()),
                    rms_rate=float(rates[:, i].square().mean().sqrt()),
                    max_abs_rate=float(rates[:, i].abs().max()),
                )
        # The scaled response is last. The analytic bound covers all phases between samples too.
        pose, twist = self._pose_twist(time_s, self.origin[row], values, rates)
        q = pose[:, 3:]
        ground = float(self.origin[row, 2] - BASE_HEIGHT_M + GROUND_TOP_M)
        corners = self.omega.new_tensor([
            (x, y, -HALF_THICKNESS_M)
            for x in (-HALF_XY_M, HALF_XY_M)
            for y in (-HALF_XY_M, HALF_XY_M)
        ])
        bottom_z = pose[:, 2:3] + quat_apply(
            q[:, None, :].expand(-1, len(corners), -1),
            corners.expand(len(q), -1, -1),
        )[:, :, 2]
        lower_bound = conservative_minimum_deck_bottom_height(
            float(self.origin[row, 2]), self.envelopes[0], HALF_XY_M, HALF_XY_M, HALF_THICKNESS_M,
            self.envelopes[1], self.envelopes[2],
        ) - ground
        target_offset = quat_apply(
            q, q.new_tensor([*self.cfg["target_xy_m"], HALF_THICKNESS_M]).expand(len(q), 3)
        )
        linear = twist[:, :3]
        target_velocity = linear + torch.linalg.cross(twist[:, 3:], target_offset)
        return dict(
            dofs=dofs, sample_dt_s=dt, sample_window_s=[0.0, 10.0],
            ground_clearance_min_m=float(bottom_z.min()) - ground,
            clearance_lower_bound_m=lower_bound,
            max_sampled_com_step_m=float(pose[:, :3].diff(dim=0).norm(dim=-1).max()),
            max_sampled_angle_step_rad=float(world_angular_velocity_from_quat_delta(
                q[:-1], q[1:], 1.0
            ).norm(dim=-1).max()),
            max_speed_mps=float(linear.norm(dim=-1).max()),
            max_acceleration_mps2=float(linear.diff(dim=0).norm(dim=-1).max()) / dt,
            max_angular_speed_rps=float(twist[:, 3:].norm(dim=-1).max()),
            target_max_speed_mps=float(target_velocity.norm(dim=-1).max()),
        )
