"""Exercise the independent Otter validation gate with no physics imports."""

import importlib.util
from pathlib import Path


def test_pinned_otter_scalar_reference_and_motion_gate():
    """Require all six checks, including paired waveform repeatability, to pass."""
    script = Path(__file__).resolve().parents[2] / "scripts/landing/vessel_motion_source_checks.py"
    spec = importlib.util.spec_from_file_location("vessel_motion_source_checks", script)
    checks = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(checks)
    report, curves = checks.validate(checks.SOURCE, 0.6)
    assert report["status"] == "PASS"
    assert len(report["single_frequency"]["MSS FSD table node"]["position"]["reference"][0]) == 6
    assert report["frame_and_derivatives"]["max_error"]["angular_velocity"] < 2e-8
    assert report["frame_and_derivatives"]["max_abs_rotating_frame_correction_mps"] > 0.01
    assert len(report["repeatability"]["trajectory_sha256"]) == len(curves) == 6
