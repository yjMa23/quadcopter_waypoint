"""Check Route A contracts and bounded local dependencies; never arm an autopilot."""

import argparse
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "source/quadcopter_waypoint")
)


def main():
    """Write dependency and message evidence; SITL PASS requires actual closed-loop logs."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("contract", "sitl"), default="contract")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    root = Path(args.output_dir)
    root.mkdir(parents=True, exist_ok=True)
    report = dict(
        mode=args.mode,
        deployment_gate="NOT_RUN",
        vehicle="SIM_MODEL_ONLY",
        ros_setup=Path("/opt/ros/humble/setup.bash").exists(),
        tools={
            x: shutil.which(x)
            for x in ("ros2", "gz", "MicroXRCEAgent", "px4", "docker")
        },
        modules={
            x: importlib.util.find_spec(x) is not None for x in ("rclpy", "px4_msgs")
        },
        firmware_version=None,
        endpoint=None,
        reason="No identified local PX4 SITL process/firmware/messages/agent; no connection attempted.",
        SOFTWARE_TRANSPORT="NOT_RUN",
        NATIVE_TRANSPORT="NOT_RUN",
        SITL_FLYING_LOOP="NOT_RUN",
        TERMINAL_HANDOVER="NOT_RUN",
        PX4_CLOSED_LOOP="NOT_RUN",
    )
    # Run the real contract tests with the Isaac interpreter if system Python lacks torch.
    py = Path(
        "/home/wlsea1/aa-workspace/active-adaptation/venv/isaac51/.venv/bin/python"
    )
    environment = os.environ.copy()
    repository = Path(__file__).resolve().parents[2]
    environment["PYTHONPATH"] = (
        str(repository / ".deps/physics-rate/site-packages")
        + os.pathsep
        + str(repository / "source/quadcopter_waypoint")
    )
    environment["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    environment["PYTHONNOUSERSITE"] = "1"
    run = subprocess.run(
        [str(py), "-B", "-m", "pytest", "-p", "no:cacheprovider", "-q",
         "tests/landing_v2/test_px4_transport.py", "tests/landing_v2/test_px4_contract.py"],
        cwd=Path(__file__).resolve().parents[2],
        env=environment,
        capture_output=True,
        text=True,
    )
    (root / "contract_tests.txt").write_text(run.stdout + run.stderr)
    report["message_contract"] = "PASS" if run.returncode == 0 else "FAIL"
    report["SOFTWARE_TRANSPORT"] = report["message_contract"]
    (root / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    # Pure tests never qualify native transport or a flying closed loop.
    return run.returncode if args.mode == "contract" else 2


if __name__ == "__main__":
    raise SystemExit(main())
