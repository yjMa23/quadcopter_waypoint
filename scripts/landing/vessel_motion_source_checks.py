"""Validate the pinned MSS Otter motion numerically and plot the pre-registered waves."""

import argparse
from bisect import bisect_right
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.io import loadmat
from scipy.spatial.transform import Rotation
import torch

from quadcopter_waypoint.landing_v2 import vessel_motion as motion
from quadcopter_waypoint.landing_v2.contracts import KinematicState, VehicleModel
from quadcopter_waypoint.landing_v2.geometry import contact_state


ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "benchmarks/landing_v2/vessel_motion_source_v1"
SOURCE = ARCHIVE / "source/otter_80kg.mat"
SOURCE_SHA = "778e7e7a9965c8f6e832fd2aa34b34d862bcf6ccd7d3ab5ca9c748d0a4c7833a"
SEEDS = (64000, 64001)
DIRECTIONS = (0, 45, 90)
DOFS = ("surge", "sway", "heave", "roll", "pitch", "yaw")
ARMS = {
    "cg": (0., 0., 0.),
    "top": (0., 0., 0.30),
    "com": (0., 0., 0.28),
    "target": (0.04, -0.03, 0.30),
}


def _scalar_rao(table, headings, channel, omega, direction):
    """Return one scalar complex response by explicitly blending the four MAT corners."""
    frequencies = table["w"]
    if not frequencies[0] <= omega <= frequencies[-1]:
        raise ValueError(f"Unsupported reference frequency {omega} rad/s")
    direction %= math.tau
    i = min(bisect_right(frequencies, omega) - 1, len(frequencies) - 2)
    j = bisect_right(headings, direction) - 1
    j_next = (j + 1) % len(headings)
    upper = headings[j_next] if j_next else math.tau
    wf = float((omega - frequencies[i]) / (frequencies[i + 1] - frequencies[i]))
    wd = float((direction - headings[j]) / (upper - headings[j]))
    corners = []
    for row, col in ((i, j), (i + 1, j), (i, j_next), (i + 1, j_next)):
        amp = float(table["amp"][channel][row, col])
        phase = float(table["phase"][channel][row, col])
        corners.append(complex(amp * math.cos(phase), amp * math.sin(phase)))
    a, b, c, d = corners
    return (1 - wd) * ((1 - wf) * a + wf * b) + wd * ((1 - wf) * c + wf * d)


def _scalar_motion(raos, frequencies, amplitudes, phases, time_s):
    """Sum MSS's amplitude/phase cosine formula and its time derivative at each second."""
    value, rate = [], []
    for t in time_s:
        y, derivative = [], []
        for dof in range(6):
            angles = [
                w * t + a + math.atan2(r.imag, r.real)
                for w, a, r in zip(frequencies, phases, raos[:, dof])
            ]
            magnitudes = [a * abs(r) for a, r in zip(amplitudes, raos[:, dof])]
            y.append(math.fsum(m * math.cos(a) for m, a in zip(magnitudes, angles)))
            derivative.append(
                math.fsum(-w * m * math.sin(a) for w, m, a in zip(frequencies, magnitudes, angles))
            )
        value.append(y)
        rate.append(derivative)
    return np.array(value), np.array(rate)


def _error(actual, expected, atol):
    """Record the componentwise maximum error and the fixed absolute gate tolerance."""
    err = np.max(np.abs(np.asarray(actual) - np.asarray(expected)), axis=0)
    return dict(max_abs=err.tolist(), atol=atol, passed=bool(np.all(err <= atol)))


def _single_frequency(rao, raw, headings):
    """Compare all six source responses at a node, an interior point and both sides of the seam."""
    f = raw["w"]
    specifications = [
        ("MSS FSD table node", f[12], headings[3]),
        ("frequency and heading between nodes", f[12] + 0.37 * (f[13] - f[12]), math.radians(33.5)),
        ("periodic seam final cell", 3.16, math.radians(355)),
        ("periodic seam negative representation", 3.16, math.radians(-5)),
        ("periodic seam zero", 3.16, 0.),
        ("periodic seam 2pi representation", 3.16, math.tau),
    ]
    records, queried = {}, {}
    for name, omega, direction in specifications:
        raw_corners = [[_scalar_rao(raw, headings, j, omega, direction) for j in range(6)]]
        reference = np.array(raw_corners)
        queried[name] = actual = rao.interpolate(np.array([omega]), direction)
        amplitude, phase, t = 0.075, 0.83, np.array([0., 0.19, 1.17])
        reference_pose, reference_rate = _scalar_motion(reference, [omega], [amplitude], [phase], t)
        actual_pose, actual_rate = motion.response([omega], [amplitude], [phase], actual, t)
        records[name] = dict(
            omega_rad_s=float(omega), direction_rad=float(direction), amplitude_m=amplitude,
            phase_rad=phase, time_s=t.tolist(), dofs=list(DOFS),
            rao_real=_error(actual.real, reference.real, 2e-13),
            rao_imag=_error(actual.imag, reference.imag, 2e-13),
            position=dict(**_error(actual_pose, reference_pose, 2e-13), reference=reference_pose.tolist()),
            rates=dict(**_error(actual_rate, reference_rate, 2e-13), reference=reference_rate.tolist()),
        )
    alias = _error(queried[specifications[2][0]], queried[specifications[3][0]], 2e-13)
    boundary = _error(queried[specifications[4][0]], queried[specifications[5][0]], 2e-13)
    for value in (math.nextafter(float(f[0]), 0.), math.nextafter(float(f[-1]), math.inf)):
        try:
            rao.interpolate(np.array([value]), 0.)
        except ValueError:
            continue
        return records, dict(periodic_alias=alias, periodic_boundary=boundary, out_of_band_rejected=False)
    return records, dict(periodic_alias=alias, periodic_boundary=boundary, out_of_band_rejected=True)


def _rotation(q_wxyz):
    """Read production quaternion orientation using SciPy's independent matrix conversion."""
    return Rotation.from_quat(np.asarray(q_wxyz)[:, [1, 2, 3, 0]]).as_matrix()


def _reference_frames(raw, headings, wave, time_s, translation, direction_deg):
    """Compute pose and physical twists for fixed FLU arms from scalar MSS wave equations."""
    frequencies = wave["omega_rad_s"]
    phases = wave["phases_rad"]
    amplitudes = wave["amplitudes_m"]
    # ENU yaw zero points east. A positive FLU angle points port, hence negative MSS angle.
    beta = math.radians(-direction_deg)
    complex_rao = np.array([
        [_scalar_rao(raw, headings, j, frequency, beta) for j in range(6)]
        for frequency in frequencies
    ])
    source, rates = _scalar_motion(complex_rao, frequencies, amplitudes, phases, time_s)
    fsd_to_flu = np.diag([1., -1., -1.])
    rotations_fsd = Rotation.from_euler("ZYX", source[:, [5, 4, 3]]).as_matrix()
    orientation = fsd_to_flu @ rotations_fsd @ fsd_to_flu
    # Physical world angular velocity sums the three moving Euler axes in Z-Y-X order.
    roll_axes = rotations_fsd[:, :, 0]
    pitch_axes = np.column_stack((-np.sin(source[:, 5]), np.cos(source[:, 5]), np.zeros(len(time_s))))
    yaw_axis = np.array([0., 0., 1.])
    omega = (
        rates[:, 3:4] * roll_axes
        + rates[:, 4:5] * pitch_axes
        + rates[:, 5:6] * yaw_axis
    ) @ fsd_to_flu
    cg_p = source[:, :3] @ fsd_to_flu + translation
    cg_v = rates[:, :3] @ fsd_to_flu
    points = {}
    for name, arm in ARMS.items():
        radial = orientation @ np.array(arm)
        points[name] = (cg_p + radial, cg_v + np.cross(omega, radial))
    return orientation, omega, points


def _trajectory(source, wave, direction, translation):
    """Create a single CPU trajectory with explicitly assigned ENU terrain origin in metres."""
    seed = wave["seed"]
    trajectory = motion.VesselDeckTrajectory(1, "cpu", direction, {seed: wave}, source=source)
    trajectory.reset(torch.tensor([0]), [seed], torch.tensor([translation], dtype=torch.float64))
    return trajectory


def _frame_checks(source, raw, headings, wave, z_translation):
    """Check source/world pose and rigid-point velocities plus independent centered derivatives."""
    time = np.array([0.23, 1.17, 3.45, 7.89])
    h = 1e-4
    # Exercise nonzero horizontal origins independently of the formal scene placement.
    translation = (0.31, -0.27, z_translation)
    trajectory = _trajectory(source, wave, 45, translation)
    times = torch.from_numpy(time)
    actual = trajectory.sample_points(times)
    before, after = trajectory.sample_points(times - h), trajectory.sample_points(times + h)
    before2, after2 = trajectory.sample_points(times - 2 * h), trajectory.sample_points(times + 2 * h)
    rotation, omega, reference = _reference_frames(raw, headings, wave, time, translation, 45)

    def orientations(samples):
        """Extract the CG orientation matrix for each requested time."""
        return _rotation(samples["cg"][0][:, 3:])

    def derivative(minus2, minus, plus, plus2):
        """Evaluate a five-point centered derivative without production velocity helpers."""
        return (minus2 - 8 * minus + 8 * plus - plus2) / (12 * h)

    rdot = derivative(*(orientations(samples) for samples in (before2, before, after, after2)))
    omega_skew = rdot @ np.swapaxes(orientations(actual), -2, -1)
    omega_fd = 0.5 * np.column_stack((
        omega_skew[:, 2, 1] - omega_skew[:, 1, 2],
        omega_skew[:, 0, 2] - omega_skew[:, 2, 0],
        omega_skew[:, 1, 0] - omega_skew[:, 0, 1],
    ))
    point_checks = {}
    for name, (pose, twist) in actual.items():
        expected_p, expected_v = reference[name]
        v_fd = derivative(*(samples[name][0][:, :3] for samples in (before2, before, after, after2)))
        point_checks[name] = dict(
            position=_error(pose[:, :3], expected_p, 2e-12),
            rotation_matrix=_error(_rotation(pose[:, 3:]), rotation, 2e-12),
            physical_linear_velocity=_error(twist[:, :3], expected_v, 2e-12),
            analytic_angular_velocity=_error(twist[:, 3:], omega, 2e-12),
            finite_difference_linear_velocity=_error(twist[:, :3], v_fd, 2e-8),
            finite_difference_angular_velocity=_error(twist[:, 3:], omega_fd, 2e-8),
            reference_p_enu_m=expected_p.tolist(), reference_v_enu_mps=expected_v.tolist(),
        )

    # This independent reference foot translates in ENU; target motion comes from its fixed FLU arm.
    v_foot = np.array([0.02, -0.03, 0.01])
    foot = np.array([-0.28, -0.12, 0.64 + z_translation]) + time[:, None] * v_foot
    body = KinematicState(
        torch.tensor(foot + [0., 0., 0.035]),
        torch.tensor([[1., 0., 0., 0.]], dtype=torch.float64).expand(len(time), -1),
        torch.from_numpy(v_foot).expand(len(time), -1), torch.zeros((len(time), 3), dtype=torch.float64),
    )
    p_top, v_top = actual["top"]
    deck = KinematicState(p_top[:, :3], p_top[:, 3:], v_top[:, :3], v_top[:, 3:])
    model = VehicleModel(r_dc_m=(0.04, -0.03, 0.))
    contact = contact_state(body, deck, model)
    r_inv = np.swapaxes(rotation, -2, -1)
    target_p, target_v = reference["target"]
    e = np.einsum("ijk,ik->ij", r_inv, foot - target_p)
    u = np.einsum("ijk,ik->ij", r_inv, v_foot - target_v)
    omega_deck = np.einsum("ijk,ik->ij", r_inv, omega)
    correction = np.cross(omega_deck, e)

    def relative_position(samples, delta):
        """Compute rotating relative foot position directly from sampled orientation and target."""
        return np.einsum(
            "ijk,ik->ij", np.swapaxes(orientations(samples), -2, -1),
            foot + delta * v_foot - np.asarray(samples["target"][0][:, :3]),
        )

    edot_fd = derivative(*(relative_position(sample, multiple * h) for sample, multiple in (
        (before2, -2), (before, -1), (after, 1), (after2, 2),
    )))
    contact_checks = dict(
        relative_position=_error(contact.e_d, e, 2e-12),
        physical_relative_velocity=_error(contact.u_d, u, 2e-12),
        rotating_position_derivative=_error(contact.e_dot_d, u - correction, 2e-12),
        finite_difference_rotating_position=_error(contact.e_dot_d, edot_fd, 2e-8),
    )
    max_omega_err = max(max(rec["finite_difference_angular_velocity"]["max_abs"]) for rec in point_checks.values())
    max_v_err = max(max(rec["finite_difference_linear_velocity"]["max_abs"]) for rec in point_checks.values())
    rotating_correction = float(np.max(np.linalg.norm(correction, axis=-1)))
    pose_checks = [v["passed"] for point in point_checks.values() for v in point.values() if isinstance(v, dict)]
    return dict(
        time_s=time.tolist(), wave_seed=wave["seed"], project_direction_deg=45, delta_s=h,
        enu_origin_m=list(translation), arms_flu_m=ARMS, point_checks=point_checks, contact_checks=contact_checks,
        max_error=dict(angular_velocity=max_omega_err, linear_velocity=max_v_err),
        max_abs_rotating_frame_correction_mps=rotating_correction,
        passed=all(pose_checks) and all(v["passed"] for v in contact_checks.values()) and rotating_correction > 0.01,
    )


def _spectrum(omega):
    """Evaluate scalar MSS case-7 DNV JONSWAP in m²/(rad/s) for the frozen parameters."""
    if omega <= 0.:
        return 0.
    hs, peak, gamma = 0.20, 3.0, 3.3
    sigma = 0.07 if omega < peak else 0.09
    exponent = math.exp(-0.5 * ((omega - peak) / (sigma * peak)) ** 2)
    return (
        (1. - 0.287 * math.log(gamma)) * (5 / 16) * (hs / omega) ** 2
        * (peak / omega) ** 4 * omega * math.exp(-1.25 * (peak / omega) ** 4) * gamma ** exponent
    )


def _spectrum_checks(wave, supported):
    """Integrate independent scalar energy, and verify midpoint components have no rescaling."""
    frequencies = np.asarray(wave["omega_rad_s"])
    amplitudes = np.asarray(wave["amplitudes_m"])
    width = frequencies[1] - frequencies[0]
    lo, hi = float(frequencies[0] - width / 2), float(frequencies[-1] + width / 2)
    expected_amplitude = np.array([math.sqrt(2 * width * _spectrum(w)) for w in frequencies])
    left = quad(_spectrum, 0., lo, epsabs=1e-13)[0]
    covered = quad(_spectrum, lo, 3., epsabs=1e-13)[0] + quad(_spectrum, 3., hi, epsabs=1e-13)[0]
    right = quad(_spectrum, hi, np.inf, epsabs=1e-13)[0]
    total = left + covered + right
    amplitude_check = _error(amplitudes, expected_amplitude, 2e-13)
    midpoint_check = _error(np.diff(frequencies), width, 2e-13)
    band_matches = (
        supported[0] <= lo < hi <= supported[1]
        and (abs(lo - supported[0]) < 1e-12 or abs(left / total - .005) < 5e-6)
        and (abs(hi - supported[1]) < 1e-12 or abs(right / total - .005) < 5e-6)
    )
    return dict(
        target_variance_hs_squared_over_16_m2=0.0025,
        scalar_integrated_full_spectrum_m2=total, scalar_integrated_covered_band_m2=covered,
        scalar_integrated_out_of_band_m2={"low": left, "high": right},
        scalar_retained_fraction=covered / total,
        realised_discrete_variance_m2=float(sum(amplitudes ** 2) / 2),
        frequency_band_rad_s=[lo, hi], amplitude=amplitude_check, midpoint_spacing=midpoint_check,
        band_matches=bool(band_matches),
        passed=bool(band_matches and amplitude_check["passed"] and midpoint_check["passed"] and len(frequencies) == 100),
    )


def _digest_wave(wave):
    """Hash the complete, canonically expressed JSON wave configuration and draws."""
    return sha256(json.dumps(wave, separators=(",", ":"), sort_keys=True, allow_nan=False).encode()).hexdigest()


def _artifact(source, wave, direction, static_z):
    """Return all 100 Hz source and point states and a hash over a canonical SI float64 matrix."""
    trajectory = _trajectory(source, wave, direction, (0., 0., static_z))
    time = torch.from_numpy(np.arange(1001, dtype=np.float64) / 100.)
    six_dof, rates = trajectory.sample_source(time)
    points = trajectory.sample_points(time)
    columns = [time[:, None], six_dof, rates]
    for key in ARMS:
        columns.extend(points[key])
    artifact = np.ascontiguousarray(torch.cat(columns, dim=1).numpy(), dtype="<f8")
    return sha256(artifact.tobytes()).hexdigest(), (time.numpy(), six_dof.numpy(), points["target"][0][:, :3].numpy())


def _check_archived_inputs(input_dir, repeatability):
    """Independently hash NPZ contents and wave JSON against the regenerated histories."""
    wave_matches, motion_matches = {}, {}
    for seed, expected in repeatability["wave_sha256"].items():
        wave = json.loads((input_dir / f"wave_{seed}.json").read_text())
        wave_matches[seed] = _digest_wave(wave) == expected
    for key, expected in repeatability["trajectory_sha256"].items():
        seed, direction = key.split("/")
        with np.load(input_dir / f"trajectory_{seed}_dir{direction}.npz") as arrays:
            columns = [arrays["time_s"][:, None], arrays["source_values_fsd"], arrays["source_rates_fsd"]]
            for name in ARMS:
                columns.extend((arrays[f"{name}_pose"], arrays[f"{name}_twist"]))
            artifact = np.ascontiguousarray(np.column_stack(columns), dtype="<f8")
            motion_matches[key] = sha256(artifact.tobytes()).hexdigest() == expected
    return dict(wave_contents_match=wave_matches, trajectory_arrays_match=motion_matches,
                passed=all(wave_matches.values()) and all(motion_matches.values()))


def validate(source, static_z):
    """Run all independent pinned-data checks and return evidence plus point curves for plotting."""
    digest = sha256(source.read_bytes()).hexdigest()
    if digest != SOURCE_SHA:
        raise ValueError(f"Unexpected MSS Otter source identity: {digest}")
    vessel = loadmat(source, simplify_cells=True)["vessel"]
    raw, headings = vessel["motionRAO"], vessel["headings"]
    rao = motion.load_otter(source)
    single, interpolation = _single_frequency(rao, raw, headings)
    waves = {seed: motion.make_wave(seed, rao) for seed in SEEDS}
    duplicate_waves = {seed: motion.make_wave(seed, rao) for seed in SEEDS}
    wave_digests = {seed: _digest_wave(waves[seed]) for seed in SEEDS}
    same_wave = all(wave_digests[seed] == _digest_wave(duplicate_waves[seed]) for seed in SEEDS)
    motion_digests, curves = {}, {}
    same_motion = True
    for seed, wave in waves.items():
        for direction in DIRECTIONS:
            key = f"{seed}/{direction:03d}"
            motion_digests[key], curves[(seed, direction)] = _artifact(source, wave, direction, static_z)
            regenerated, _ = _artifact(source, duplicate_waves[seed], direction, static_z)
            same_motion &= regenerated == motion_digests[key]
    frames = _frame_checks(source, raw, headings, waves[SEEDS[0]], static_z)
    spectra = {seed: _spectrum_checks(wave, raw["w"][[0, -1]]) for seed, wave in waves.items()}
    actual_angles = [math.degrees(motion.source_direction_rad(a)) for a in DIRECTIONS]
    angles = _error(actual_angles, np.array([0., 315., 270.]), 2e-13)
    single_pass = all(
        case[quantity]["passed"] for case in single.values()
        for quantity in ("rao_real", "rao_imag", "position", "rates")
    )
    passed = (
        single_pass and all(interpolation[k]["passed"] for k in ("periodic_alias", "periodic_boundary"))
        and interpolation["out_of_band_rejected"] and frames["passed"] and angles["passed"]
        and same_wave and same_motion and all(v["passed"] for v in spectra.values())
    )
    return dict(
        status="PASS" if passed else "FAIL",
        reference_method=(
            "Independent scalar evaluation of the pinned MAT table and the numerical formula in "
            "waveInitialization.m, waveMotionRAO.m, waveEncounterPhase.m and waveSpectrum.m. "
            "SciPy rotation matrices and independent five-point pose differentiation. "
            "MATLAB/Octave execution was unavailable."
        ),
        source_mat_sha256=digest, single_frequency=single, periodic_interpolation=interpolation,
        propagation=dict(project_angles_deg=DIRECTIONS, source_angles_deg=actual_angles, **angles),
        frame_and_derivatives=frames, independent_spectrum=spectra,
        repeatability=dict(
            wave_sha256=wave_digests, trajectory_sha256=motion_digests, wave_unchanged=same_wave,
            trajectory_unchanged=same_motion, static_translation_enu_m=[0., 0., static_z],
            trajectory_layout="Float64 little-endian rows in time order, 0–10 s inclusive at 100 Hz. "
            "Columns time_s, six source DOF values, six source DOF rates, "
            "then CG/top/COM/target xyz+wxyz pose and ENU v+omega twist.",
        ),
    ), curves


def plot_motion(curves, static_z, path):
    """Plot CG six-DOF response and deck-target ENU motion for every registered wave/direction."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    colors = {0: "#226998", 45: "#b25c26", 90: "#237857"}
    styles = {64000: "-", 64001: "--"}
    fig, axes = plt.subplots(3, 3, figsize=(12, 8.3), sharex=True)
    for (seed, direction), (times, source, target) in curves.items():
        for i, ax in enumerate(axes.flat):
            values = source[:, i] if i < 6 else target[:, i - 6]
            if 3 <= i < 6:
                values = np.degrees(values)
            ax.plot(times, values, color=colors[direction], linestyle=styles[seed], lw=0.95)
    labels = (
        "Surge · m", "Sway · m", "Heave down · m",
        "Roll · °", "Pitch · °", "Yaw · °",
        "Target east · m", "Target north · m", "Target up · m",
    )
    for i, (ax, label) in enumerate(zip(axes.flat, labels)):
        ax.set_title(label, fontsize=10, loc="left")
        ax.grid(axis="y", color="#dbe3e8", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
        ax.set_xlim(0., 10.)
        if i >= 6:
            ax.set_xlabel("Time (s)", fontsize=9)
    handles = [
        Line2D([0], [0], color=colors[d], label=f"{d}° propagation") for d in DIRECTIONS
    ] + [
        Line2D([0], [0], color="#25343e", ls=styles[seed], label=f"Seed {seed}") for seed in SEEDS
    ]
    fig.suptitle("Otter 80 kg  |  CG response and deck target", x=.076, y=.98, ha="left", fontsize=18)
    fig.text(.077, .937, f"CG axes FSD · Target axes ENU · Scene elevation shift {static_z:+.3f} m",
             fontsize=10, color="#405762")
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .893), ncol=5, frameon=False)
    fig.subplots_adjust(top=.80, bottom=.08, left=.077, right=.98, wspace=.29, hspace=.31)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    """Write deterministic CPU evidence and return an unsuccessful exit code if a gate fails."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output-dir", type=Path, default=ARCHIVE)
    parser.add_argument("--input-dir", type=Path, default=ARCHIVE / "inputs")
    parser.add_argument("--static-translation-z-m", type=float, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    # Match the registration's CPU reduction order for byte-for-byte comparisons.
    torch.set_num_threads(1)
    report, curves = validate(args.source, args.static_translation_z_m)
    report["archive_check"] = _check_archived_inputs(args.input_dir, report["repeatability"])
    if not report["archive_check"]["passed"]:
        report["status"] = "FAIL"
    (args.output_dir / "numerical_validation.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    plot_motion(curves, args.static_translation_z_m, args.output_dir / "vessel_motion.png")
    print(f"SOURCE_NUMERICAL_VALIDATION {report['status']}")
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
