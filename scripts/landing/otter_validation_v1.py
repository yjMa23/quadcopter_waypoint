#!/usr/bin/env python3
"""Define the prospectively registered Otter development-validation run."""

import hashlib
import json
import os
from pathlib import Path
import sys


BASE_COMMIT = "260ff571e0e432005d9315378414db48f4902358"
PLAN_SHA256 = "5f00099f2050baa1b43a499f06a2f922fb8ac19e725bf6fb4408e9505d6136a3"
CHECKER_SHA256 = "30f7c096cfdc475e5e69348434a928bd4c805c1a40d35566e9973ffb807d681a"
ARCHIVE_REPOSITORY = Path("/home/wlsea1/.devspace/worktrees/quadcopter_waypoint-3cc8ef01/.dual_ai_runtime/service/jobs/job-d06d3ac14e5480fbd25fa6ca95fb97a423a3e51fadc5fbcfbeae6664637991c8/candidate")
MANIFEST_RELATIVE = Path("benchmarks/landing_v2/otter_learning_inputs_v1/validation/manifest.json")
MANIFEST_SHA256 = "4897052a414bfd4d7e08dc94344680ebc38ffff39a181d4d1993cd32d590078e"
U020_PATH = Path("/home/wlsea1/quadcopter_waypoint/outputs/landing_v2/support_load_ppo_v1/fixed/u020.pth")
U020_SHA256 = "1dc03e8b91227b6ab3c5fe60fbe347363e39e8be18b053c881f815bcd8d34b56"
U005_PATH = Path("/home/wlsea1/.devspace/worktrees/quadcopter_waypoint-3cc8ef01/.dual_ai_runtime/service/jobs/job-6ab14b2bb39d6ab0aa7ca9915becb7004168bfc53ed8c831b7a08fb31b5fb752/candidate/outputs/landing_v2/otter_bounded_ppo_v2/fixed/u005.pth")
U005_SHA256 = "c60a0bbb6fe6fa70ec5b5b59f3a61c805a179ac841477b5c4e6f270f4776c70a"
ACTOR_RMS_SHA256 = "70cb20353f6f6d7762c0eda140ca14e027a83a20aa7cec73331f2ff4f3c7a1d7"
OWNER_079_SHA256 = "2e6290a02ce58fb099dbdf56387239ca2921601702d11151ed586d5aa4ad2702"
METHODS = ("u020", "u005", "rules")
PHASE_LIMITS = {
    "qualification": {"native_solves": 42, "public_calls": 10, "policy_calls": 16, "policy_rows": 32, "outer_deadline_s": 180},
    "formal": {"native_solves": 36002, "public_calls": 9000, "policy_calls": 6010, "policy_rows": 6050, "outer_deadline_s": 900},
}


def _sha256(path):
    """Return the SHA-256 digest of a file without altering it."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _require_sha256(path, expected):
    """Reject a missing or byte-different registered input and return its path."""
    if not path.is_file() or _sha256(path) != expected:
        raise ValueError(f"registered input hash mismatch: {path}")
    return path


def build_validation_schedule(manifest):
    """Validate the development split and return its exact qualification/formal slots.

    Args:
        manifest: Parsed validation archive manifest.

    Returns:
        Two ordered slot lists keyed by ``qualification`` and ``formal``.

    Raises:
        TypeError: If the manifest or scenario collection has the wrong type.
        ValueError: If split identity, scenario identities, or fingerprints differ.
    """
    if not isinstance(manifest, dict) or not isinstance(manifest.get("scenarios"), dict):
        raise TypeError("validation manifest and scenarios must be mappings")
    scenarios = manifest["scenarios"]
    expected = {
        f"w{wave}-i{initial}-d{direction:03d}": (wave, initial, direction)
        for wave in (64200, 64201)
        for initial in (62200, 62201)
        for direction in (0, 45, 90)
    }
    if manifest.get("split") != "validation" or set(scenarios) != set(expected):
        raise ValueError("manifest is not the exact development validation split")
    fingerprints = []
    for scenario_id, identity in expected.items():
        scenario = scenarios[scenario_id]
        if not isinstance(scenario, dict):
            raise TypeError("scenario metadata must be a mapping")
        actual = (scenario.get("wave_seed"), scenario.get("initial_state_seed"), scenario.get("direction_deg"))
        fingerprint = scenario.get("scene_fingerprint")
        if actual != identity or not isinstance(fingerprint, str) or len(fingerprint) != 64:
            raise ValueError(f"invalid scenario identity: {scenario_id}")
        try:
            bytes.fromhex(fingerprint)
        except ValueError as error:
            raise ValueError(f"invalid scene fingerprint: {scenario_id}") from error
        fingerprints.append(fingerprint)
    if len(set(fingerprints)) != len(fingerprints):
        raise ValueError("scene fingerprints must be unique")

    formal = []
    for scenario_id, scenario in sorted(scenarios.items()):
        profile = f'vessel_motion_w{scenario["wave_seed"]}_dir{scenario["direction_deg"]:03d}'
        seed = scenario["initial_state_seed"]
        common = dict(scenario_id=scenario_id, profile=profile, seed=seed,
                      scene_fingerprint=scenario["scene_fingerprint"],
                      wave_seed=scenario["wave_seed"], initial_state_seed=seed,
                      direction_deg=scenario["direction_deg"])
        for method in METHODS:
            formal.append(dict(kind="formal", method=method, **common,
                               slot=f"formal/{profile}/{seed}/{method}", max_transitions=250))
    qualification = []
    source = formal[1]
    for startup in ("cold", "warm"):
        slot = dict(source, kind="technical", max_transitions=5, startup=startup)
        slot["slot"] = f'technical/{startup}/{source["profile"]}/{source["seed"]}/u005'
        qualification.append(slot)
    return {"qualification": qualification, "formal": formal}


def archive_bindings(manifest):
    """Validate and return the archive's canonical validation file bindings.

    Args:
        manifest: Parsed validation archive manifest.

    Returns:
        The original canonical-relative-path to SHA-256 mapping.

    Raises:
        TypeError: If the binding schema or a digest has the wrong type.
        ValueError: If a path escapes the validation archive or references conflict.
    """
    if not isinstance(manifest, dict) or not isinstance(manifest.get("bindings"), dict):
        raise TypeError("validation manifest bindings must be a mapping")
    bindings = manifest["bindings"]
    if not bindings:
        raise ValueError("validation manifest bindings are empty")
    for relative, digest in bindings.items():
        if not isinstance(relative, str) or not isinstance(digest, str):
            raise TypeError("archive paths and digests must be strings")
        path = Path(relative)
        if (path.is_absolute() or not path.parts or ".." in path.parts
                or path.as_posix() != relative or len(digest) != 64):
            raise ValueError(f"non-canonical archive binding: {relative}")
        try:
            bytes.fromhex(digest)
        except ValueError as error:
            raise ValueError(f"invalid archive digest: {relative}") from error
        if "validation" not in path.parts:
            raise ValueError(f"binding is outside the validation split: {relative}")

    scenarios = manifest.get("scenarios")
    if not isinstance(scenarios, dict):
        raise TypeError("validation scenarios must be a mapping")
    for scenario in scenarios.values():
        if not isinstance(scenario, dict):
            raise TypeError("scenario metadata must be a mapping")
        for name in ("trajectory", "wave"):
            reference = scenario.get(name)
            if not isinstance(reference, dict) or set(reference) < {"path", "sha256"}:
                raise ValueError(f"malformed scenario {name} binding")
            relative, digest = reference["path"], reference["sha256"]
            if bindings.get(relative) != digest:
                raise ValueError(f"conflicting scenario {name} binding: {relative}")
    for filename in ("source_manifest.json", "numerical_validation.json"):
        if not any(Path(relative).name == filename for relative in bindings):
            raise ValueError(f"missing required archive binding: {filename}")
    return bindings


def validate_archive_inputs():
    """Hash-check qualification inputs before any runtime construction."""
    manifest_path = _require_sha256(ARCHIVE_REPOSITORY / MANIFEST_RELATIVE, MANIFEST_SHA256)
    manifest = json.loads(manifest_path.read_bytes())
    build_validation_schedule(manifest)
    for relative, digest in archive_bindings(manifest).items():
        _require_sha256(ARCHIVE_REPOSITORY / relative, digest)
    _require_sha256(U005_PATH, U005_SHA256)
    return manifest


def run_qualification_slots(env, journal, slots, policy, inputs, probe):
    """Run the registered cold then warm five-step qualification probes.

    Args:
        env: The admitted runtime environment.
        journal: Evidence ledger retaining partial consumption on failure.
        slots: The exact qualification slot sequence.
        policy: The single strictly loaded u005 policy.
        inputs: Archive-bound vessel input adapter.
        probe: Existing startup probe callable.

    Returns:
        None after both slots complete.
    """
    if [slot.get("startup") for slot in slots] != ["cold", "warm"]:
        raise ValueError("qualification slots must be ordered cold then warm")
    for spec in slots:
        if spec.get("method") != "u005" or spec.get("max_transitions") != 5:
            raise ValueError("qualification slot differs from the bounded u005 probe")
        journal.begin(spec)
        probe(env, journal, spec, policy, profile_settings=inputs.options(spec))
        journal.end()


def get_runtime_components():
    """Defer all established runtime imports until an admitted worker is running."""
    from _runtime import bootstrap
    from cold_start_recovery_v1 import evaluate_slot, probe, verify_sync
    from native_solve_budget_v1 import create_worker_guard
    from sea_deck_gap_v1 import get_runtime, load_policy
    from vessel_motion_source_v1 import VesselInputs, VesselLedger, check_vessel_sample
    from quadcopter_waypoint.landing_v2.vessel_deck_table import VesselDeckTable

    return {"bootstrap": bootstrap, "evaluate_slot": evaluate_slot, "probe": probe,
            "verify_sync": verify_sync, "create_worker_guard": create_worker_guard,
            "get_runtime": get_runtime, "load_policy": load_policy,
            "VesselInputs": VesselInputs, "VesselLedger": VesselLedger,
            "check_vessel_sample": check_vessel_sample, "VesselDeckTable": VesselDeckTable}


def worker():
    """Enter an externally admitted qualification worker without launching formal work."""
    if os.environ.get("LANDING_V2_WORKER") != "1":
        raise RuntimeError("LANDING_V2_WORKER=1 is required")
    manifest = validate_archive_inputs()
    slots = build_validation_schedule(manifest)["qualification"]
    # Owner admission must provide these objects after installing solve/forward guards;
    # this entry never constructs Kit, a model, or an output before that admission.
    admitted = os.environ.get("OTTER_QUALIFICATION_ADMITTED")
    if admitted != "1":
        raise RuntimeError("prospective owner qualification admission is required")
    components = get_runtime_components()
    args, app, env = components["bootstrap"]()
    del args, app
    policy, inputs, journal = components["get_runtime"](env, manifest)
    run_qualification_slots(env, journal, slots, policy, inputs, components["probe"])


def main():
    """Reject owner-side execution because registration and launch are external duties."""
    if "--worker" in sys.argv[1:]:
        worker()
    raise SystemExit("FINAL_METHOD: NOT_COMPLETE; external owner registration required")


if __name__ == "__main__":
    main()
