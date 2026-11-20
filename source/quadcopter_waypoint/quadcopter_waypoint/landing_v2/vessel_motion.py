"""Zero-speed MSS Otter motion RAOs and the virtual landing deck in ENU."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
from scipy.integrate import cumulative_trapezoid, quad
from scipy.interpolate import RegularGridInterpolator
from scipy.io import loadmat
import torch

from quadcopter_waypoint.utils.physical_deck_attitude_math import (
    quat_apply,
    quat_from_euler_xyz,
    world_angular_velocity_from_xyz_rates,
)

SOURCE_MAT = (
    Path(__file__).resolve().parents[4]
    / "benchmarks/landing_v2/vessel_motion_source_v1/source/otter_80kg.mat"
)
SOURCE_SHA256 = "778e7e7a9965c8f6e832fd2aa34b34d862bcf6ccd7d3ab5ca9c748d0a4c7833a"
DOFS = ("surge", "sway", "heave", "roll", "pitch", "yaw")
MEAN_YAW_DEG = 0.0
DECK_SIZE_M = (0.50, 0.50, 0.04)
TARGET_XY_M = (0.04, -0.03)
TOP_HEIGHT_FROM_CG_M = 0.30
POINT_ARMS_FLU_M = {
    "cg": (0.0, 0.0, 0.0),
    "top": (0.0, 0.0, TOP_HEIGHT_FROM_CG_M),
    "com": (0.0, 0.0, TOP_HEIGHT_FROM_CG_M - DECK_SIZE_M[2] / 2),
    "target": (*TARGET_XY_M, TOP_HEIGHT_FROM_CG_M),
}
HS_M = 0.20
OMEGA_P_RAD_S = 3.0
GAMMA = 3.3
INTERVAL_COUNT = 100


class OtterRao:
    """Interpolate pinned frequency-by-direction motion RAOs in MSS coordinates."""

    def __init__(self, frequencies, headings, amplitude, phase):
        """Close the periodic heading grid and keep all six complex responses together."""
        self.frequency_rad_s = frequencies
        self.headings_rad = headings
        table = amplitude * np.exp(1j * phase)
        closed_table = np.concatenate((table, table[:, :1]), axis=1)
        self._grid = RegularGridInterpolator(
            (frequencies, np.r_[headings, 2 * np.pi]), closed_table, bounds_error=True
        )

    def interpolate(self, omega_rad_s, source_direction_rad):
        """Return (..., 6) complex RAOs at broadcast frequency and propagation direction."""
        omega, direction = np.broadcast_arrays(omega_rad_s, source_direction_rad)
        if not (np.isfinite(omega).all() and np.isfinite(direction).all()):
            raise ValueError("RAO frequencies and directions must be finite")
        # Linear interpolation of a complex number equals separate real/imaginary interpolation.
        query = np.stack((omega, direction % (2 * np.pi)), axis=-1)
        return self._grid(query.reshape(-1, 2)).reshape(*query.shape[:-1], len(DOFS))


def load_otter(source=SOURCE_MAT):
    """Verify and parse the original MAT bytes at the specified archive path."""
    data = Path(source).read_bytes()
    observed = sha256(data).hexdigest()
    if observed != SOURCE_SHA256:
        raise ValueError(f"Unexpected Otter MAT SHA-256: {observed}")
    vessel = loadmat(BytesIO(data), simplify_cells=True)["vessel"]
    # The sole zero-speed dimension is squeezed by simplify_cells, giving w × heading tables.
    motion = vessel["motionRAO"]
    amplitude = np.stack(motion["amp"].tolist(), axis=-1)
    phase = np.stack(motion["phase"].tolist(), axis=-1)
    return OtterRao(motion["w"], vessel["headings"], amplitude, phase)


def source_direction_rad(direction_deg):
    """Convert project FLU propagation degrees to source FSD relative propagation radians."""
    return np.deg2rad((-direction_deg) % 360.0)


def _jonswap_density(omega):
    """Evaluate the pinned MSS DNV height-based JONSWAP formula at positive rad/s."""
    sigma = np.where(omega < OMEGA_P_RAD_S, 0.07, 0.09)
    ratio = omega / OMEGA_P_RAD_S
    gain = GAMMA ** np.exp(-0.5 * ((ratio - 1) / sigma) ** 2)
    prefactor = (1 - 0.287 * np.log(GAMMA)) * (5 / 16) * HS_M**2 / OMEGA_P_RAD_S
    return prefactor * ratio**-5 * np.exp(-1.25 * ratio**-4) * gain


def make_wave(seed, rao=None):
    """Generate a single-direction, JSON-ready wave with 100 frequencies and seed-only phases."""
    rao = load_otter() if rao is None else rao
    # Use the MSS energy band rule, with fixed midpoints for deterministic project quadrature.
    grid = np.geomspace(OMEGA_P_RAD_S / 100, 100 * OMEGA_P_RAD_S, 16385)
    cdf = cumulative_trapezoid(_jonswap_density(grid), grid, initial=0)
    quantiles = np.interp([0.005, 0.995], cdf / cdf[-1], grid)
    lower = max(rao.frequency_rad_s[0], quantiles[0])
    upper = min(rao.frequency_rad_s[-1], quantiles[1])
    edges = np.linspace(lower, upper, INTERVAL_COUNT + 1)
    width = (upper - lower) / INTERVAL_COUNT
    omega = (edges[:-1] + edges[1:]) / 2
    density = _jonswap_density(omega)
    phases = np.random.default_rng(int(seed)).uniform(0, 2 * np.pi, INTERVAL_COUNT)

    # Integrate the full target spectrum and both omitted tails without in-band normalization.
    low_tail = quad(_jonswap_density, 0, lower, epsabs=1e-13)[0]
    band = quad(_jonswap_density, lower, upper, points=[OMEGA_P_RAD_S], epsabs=1e-13)[0]
    high_tail = quad(_jonswap_density, upper, np.inf, epsabs=1e-13)[0]
    total = low_tail + band + high_tail
    discrete = float(density.sum() * width)
    return {
        "seed": int(seed),
        "omega_rad_s": omega.tolist(),
        "amplitudes_m": np.sqrt(2 * density * width).tolist(),
        "phases_rad": phases.tolist(),
        "spectrum": {
            "type": "MSS waveSpectrum(7) JONSWAP with DNV conversion factor",
            "hs_m": HS_M,
            "omega_p_rad_s": OMEGA_P_RAD_S,
            "tp_s": 2 * np.pi / OMEGA_P_RAD_S,
            "gamma": GAMMA,
            "forward_speed_mps": 0.0,
            "spreading": False,
            "band_rule": "MSS 0.5%–99.5% spectral energy quantiles intersect RAO support",
            "quantile_grid_bounds_rad_s": [float(grid[0]), float(grid[-1])],
            "quantile_grid_points": len(grid),
            "unclipped_quantiles_rad_s": quantiles.tolist(),
            "quadrature": "100 equispaced midpoint intervals, no finite-band normalization",
            "band_edges_rad_s": edges.tolist(),
            "nominal_variance_hs_over_4_squared_m2": (HS_M / 4) ** 2,
            "continuous_total_variance_m2": total,
            "continuous_band_variance_m2": band,
            "continuous_below_band_variance_m2": low_tail,
            "continuous_above_band_variance_m2": high_tail,
            "continuous_out_of_band_variance_m2": low_tail + high_tail,
            "continuous_retained_energy_fraction": band / total,
            "discrete_variance_m2": discrete,
            "discrete_equivalent_hs_m": 4 * np.sqrt(discrete),
            "density_m2_per_rad_s": density.tolist(),
            "phase_rng": "NumPy Generator(PCG64), uniform [0, 2*pi)",
        },
    }


def response(omega_rad_s, amplitudes_m, phases_rad, raos, time_s):
    """Return FSD displacement/Euler values and rates for broadcast sample times in seconds."""
    time = torch.atleast_1d(torch.as_tensor(time_s, dtype=torch.float64))
    data = {"device": time.device, "dtype": time.dtype}
    omega = torch.as_tensor(omega_rad_s, **data)
    amplitude = torch.as_tensor(amplitudes_m, **data)
    phase = torch.as_tensor(phases_rad, **data)
    rao = torch.as_tensor(raos, dtype=torch.complex128, device=time.device)
    # Keep one incident phase per frequency for all six motions. U=0 fixes encounter rate to omega.
    incident = amplitude * torch.exp(1j * (omega * time[..., None] + phase))
    motion = incident[..., None] * rao
    return motion.real.sum(dim=-2), -(omega[..., None] * motion.imag).sum(dim=-2)


class VesselDeckTrajectory:
    """Prescribe COM motion and any declared deck point from the same rigid-body state."""

    def __init__(self, n, device, direction_deg, waves, *, source=SOURCE_MAT):
        """Bind a project propagation angle and archived component sets keyed by wave seed."""
        rao = load_otter(source)
        self.origin = torch.zeros((n, 3), device=device, dtype=torch.float64)
        self.waves = {}
        self.omega = self.origin.new_zeros((n, INTERVAL_COUNT))
        self.amplitude = torch.zeros_like(self.omega)
        self.phase = torch.zeros_like(self.omega)
        self.rao = torch.zeros((n, INTERVAL_COUNT, len(DOFS)), device=device, dtype=torch.complex128)
        for key, wave in waves.items():
            seed = int(key)
            omega = self.origin.new_tensor(wave["omega_rad_s"])
            amplitude = self.origin.new_tensor(wave["amplitudes_m"])
            phase = self.origin.new_tensor(wave["phases_rad"])
            if (
                wave["seed"] != seed
                or omega.shape != (INTERVAL_COUNT,)
                or amplitude.shape != omega.shape
                or phase.shape != omega.shape
                or not (torch.isfinite(phase) & torch.isfinite(amplitude) & (amplitude >= 0)).all()
            ):
                raise ValueError(f"Invalid frozen Otter wave for seed {seed}")
            interpolated = rao.interpolate(omega.cpu().numpy(), source_direction_rad(direction_deg))
            self.waves[seed] = (
                omega, amplitude, phase, torch.as_tensor(interpolated, device=device)
            )

    def reset(self, ids, seeds, origins):
        """Select one frozen wave and world CG datum per indexed row without advancing time."""
        if len(ids) != len(seeds) or origins.shape != (len(ids), 3):
            raise ValueError("Otter reset requires one wave seed and CG xyz datum per row")
        if len(ids) == 0:
            return
        waves = [self.waves[int(seed)] for seed in seeds]
        self.omega[ids], self.amplitude[ids], self.phase[ids], self.rao[ids] = (
            torch.stack(values) for values in zip(*waves)
        )
        self.origin[ids] = origins.to(self.origin)

    def sample_source(self, time_s):
        """Return six FSD motion values and derivatives, one time per row or a single-row grid."""
        time = torch.as_tensor(time_s, dtype=self.origin.dtype, device=self.origin.device)
        return response(self.omega, self.amplitude, self.phase, self.rao, time)

    def _cg(self, time_s):
        """Convert the MSS mean frame to CG world pose and twist at the supplied sample times."""
        values, rates = self.sample_source(time_s)
        # Zero mean yaw points east. A pi rotation about forward converts S/D to L/U.
        # Conjugating Rz Ry Rx by this basis map preserves roll and reverses pitch and yaw.
        signs = self.origin.new_tensor([1, -1, -1, 1, -1, -1])
        values = values * signs
        rates = rates * signs
        attitude = values[:, 3:].unbind(-1)
        q = quat_from_euler_xyz(*attitude)
        angular_velocity = world_angular_velocity_from_xyz_rates(*attitude, *rates[:, 3:].unbind(-1))
        return self.origin + values[:, :3], q, rates[:, :3], angular_velocity

    def _point(self, cg, name):
        """Translate CG kinematics to a declared body point, returning world pose and twist."""
        p, q, v, omega = cg
        arm = q.new_tensor(POINT_ARMS_FLU_M[name]).expand_as(p)
        offset = quat_apply(q, arm)
        # Each fixed body point carries the lever-arm velocity of the moving frame.
        velocity = v + torch.cross(omega, offset, dim=-1)
        return torch.cat((p + offset, q), dim=-1), torch.cat((velocity, omega), dim=-1)

    def sample(self, time_s):
        """Return native cuboid COM position/quaternion and analytic linear/angular world twist."""
        return self._point(self._cg(time_s), "com")

    def sample_points(self, time_s):
        """Return analytic pose and twist at CG, top centre, cuboid COM and landing target."""
        cg = self._cg(time_s)
        return {name: self._point(cg, name) for name in POINT_ARMS_FLU_M}
