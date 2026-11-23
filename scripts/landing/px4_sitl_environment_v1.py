#!/usr/bin/env python3
"""Read-only source and dependency preflight for a future PX4 SITL run."""

import argparse
import json
import os
import platform
import shutil
import subprocess
from pathlib import Path


PINNED_REVISIONS = {
    "px4": "6ea3539157ca358c70a515878b77077af7d4611d",
    "px4_msgs": "392e831c1f659429ca83902e66820d7094591410",
    "agent": "73622810d984349b80bbac0ef55fc0b694d62222",
}


def evaluate_sources(observed: dict) -> dict:
    """Classify observed source identities against the required full Git SHAs.

    Args:
        observed: Component names mapped to observed identities or missing values.

    Returns:
        Per-component and aggregate status together with the required revisions.
    """
    components = {}
    for name, expected in PINNED_REVISIONS.items():
        identity = observed.get(name)
        if identity is None or identity == "":
            components[name] = "MISSING"
        elif isinstance(identity, str) and identity == expected:
            components[name] = "VERIFIED"
        else:
            components[name] = "MISMATCH"

    labels = set(components.values())
    if "MISMATCH" in labels:
        aggregate = "MISMATCH"
    elif labels == {"VERIFIED"}:
        aggregate = "VERIFIED"
    else:
        aggregate = "MISSING"
    return {
        "source_identity_status": aggregate,
        "source_components": components,
        "pinned_revisions": dict(PINNED_REVISIONS),
    }


def _git_head(directory: object) -> str | None:
    """Return the full HEAD of an explicit local Git directory, or None.

    Args:
        directory: Caller-provided filesystem path for one source component.

    Returns:
        A lowercase 40-character commit identity when Git verifies HEAD.
    """
    try:
        path = Path(os.fspath(directory))
    except (TypeError, ValueError):
        return None
    if not path.is_dir():
        return None
    try:
        result = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "--verify", "HEAD"],
            check=False,
            capture_output=True,
            text=True,
            timeout=3,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    head = result.stdout.strip().lower()
    if result.returncode == 0 and len(head) == 40 and all(c in "0123456789abcdef" for c in head):
        return head
    return None


def _os_observation() -> dict:
    """Collect a small, read-only description of the current operating system.

    Returns:
        OS release fields and the running kernel description.
    """
    release = {}
    try:
        for line in Path("/etc/os-release").read_text(encoding="utf-8").splitlines():
            if "=" in line:
                key, value = line.split("=", 1)
                release[key] = value.strip().strip('"')
    except OSError:
        pass
    return {
        "id": release.get("ID"),
        "version_id": release.get("VERSION_ID"),
        "pretty_name": release.get("PRETTY_NAME"),
        "kernel": platform.release(),
    }


def inspect_environment(source_dirs: dict | None = None) -> dict:
    """Inspect local PX4 prerequisites without starting or changing anything.

    Args:
        source_dirs: Optional component-to-directory mapping. Only these explicit
            directories are queried for a real Git HEAD; no checkout is searched.

    Returns:
        A JSON-safe preflight snapshot whose execution gates remain NOT_RUN.
    """
    explicit_dirs = source_dirs if isinstance(source_dirs, dict) else {}
    observed = {name: _git_head(explicit_dirs[name]) if name in explicit_dirs else None
                for name in PINNED_REVISIONS}
    source_result = evaluate_sources(observed)
    ros_setup = Path("/opt/ros/humble/setup.bash")
    executable_names = ("ros2", "px4", "MicroXRCEAgent", "gz")
    executables = {name: shutil.which(name) for name in executable_names}

    unmet = []
    if source_result["source_identity_status"] != "VERIFIED":
        unmet.append("Pinned local PX4, px4_msgs, and Agent source checkouts are not all verified.")
    if not ros_setup.is_file():
        unmet.append("ROS 2 Humble setup file is absent at /opt/ros/humble/setup.bash.")
    for name in executable_names:
        if executables[name] is None:
            unmet.append(f"{name} is absent from the current PATH.")
    unmet.extend([
        "No native build was performed by this preflight.",
        "DDS transport, genuine PX4 telemetry, SITL flight, and terminal handover were not run.",
    ])

    return {
        "schema_version": 1,
        "goal": "PX4_SITL_ENVIRONMENT_QUALIFICATION_V1",
        **source_result,
        "observations": {
            "os": _os_observation(),
            "ros_humble_setup": {
                "path": str(ros_setup),
                "present": ros_setup.is_file(),
                "environment_distro": os.environ.get("ROS_DISTRO"),
            },
            "executables": executables,
            "source_heads": observed,
            "source_dirs_explicit": sorted(name for name in PINNED_REVISIONS if name in explicit_dirs),
        },
        "unmet_prerequisites": unmet,
        "native_build": "NOT_RUN",
        "native_transport": "NOT_RUN",
        "sitl_flight": "NOT_RUN",
        "terminal_handover": "NOT_RUN",
        "airframe_scope": "TRANSPORT_TEST_AIRFRAME_ONLY",
        "final_method": "NOT_COMPLETE",
        "experiments": {
            "policy_inference": 0,
            "rl_attempts": 0,
            "physics_samples": 0,
            "training": 0,
        },
    }


def main() -> None:
    """Print a strict JSON snapshot and optionally write that same snapshot."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="explicit report destination")
    args = parser.parse_args()
    report = inspect_environment()
    rendered = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.output is not None:
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
