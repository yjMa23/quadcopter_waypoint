"""Check fixed source identity, interpolation limits, and spectral budgets."""

import numpy as np
import pytest


def test_source_rejects_modified_mat(tmp_path):
    """Fail before reading an edited copy of the pinned hydrodynamic dataset."""
    from quadcopter_waypoint.landing_v2.vessel_motion import SOURCE_MAT, load_otter

    save = tmp_path / SOURCE_MAT.name
    save.write_bytes(SOURCE_MAT.read_bytes() + b"x")
    with pytest.raises(ValueError, match="SHA-256"):
        load_otter(save)


@pytest.mark.parametrize("frequency", [0.199, 9.501, float("nan")])
def test_interpolation_rejects_unsupported_frequency(frequency):
    """Do not extrapolate or fill response outside the finite source grid."""
    from quadcopter_waypoint.landing_v2.vessel_motion import load_otter

    with pytest.raises(ValueError):
        load_otter().interpolate(frequency, 0.0)


def test_wave_preserves_band_energy():
    """Seed phases reproducibly without rescaling missing spectral energy into the band."""
    from quadcopter_waypoint.landing_v2.vessel_motion import make_wave

    wave = make_wave(64000)
    other = make_wave(64001)
    assert make_wave(64000) == wave
    assert wave["omega_rad_s"] == other["omega_rad_s"]
    assert wave["phases_rad"] != other["phases_rad"]
    assert len(wave["phases_rad"]) == 100
    band = wave["spectrum"]
    assert 0.2 <= band["band_edges_rad_s"][0] < 3.0 < band["band_edges_rad_s"][-1] <= 9.5
    assert band["continuous_total_variance_m2"] == pytest.approx(0.0025, abs=1e-5)
    assert band["continuous_out_of_band_variance_m2"] > 0
    realized = np.sum(np.square(wave["amplitudes_m"])) / 2
    assert realized == pytest.approx(band["discrete_variance_m2"], abs=1e-15)
    assert realized == pytest.approx(band["continuous_band_variance_m2"], abs=1e-6)
    assert realized < band["continuous_total_variance_m2"]
