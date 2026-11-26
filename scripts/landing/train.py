"""Run the preregistered scratch and BC-init stock-PPO pilot within its exact interaction budget."""

import json
import argparse
import hashlib
import os
import re
import subprocess
import sys
import traceback
import importlib
import importlib.metadata
from pathlib import Path
from _runtime import launch_worker, bootstrap

OTTER_OUTPUT = "/home/wlsea1/.devspace/worktrees/quadcopter_waypoint-3cc8ef01/.dual_ai_runtime/rl_campaign/native_otter067_training_entry_owner"
OTTER_REGISTRATION = "/home/wlsea1/.devspace/worktrees/quadcopter_waypoint-3cc8ef01/.dual_ai_runtime/rl_campaign/otter067_owner_registration.json"
OTTER_ARCHIVE = "/home/wlsea1/.devspace/worktrees/quadcopter_waypoint-3cc8ef01/.dual_ai_runtime/service/jobs/job-d06d3ac14e5480fbd25fa6ca95fb97a423a3e51fadc5fbcfbeae6664637991c8/candidate"
OTTER_MANIFEST = "benchmarks/landing_v2/otter_learning_inputs_v1/train/manifest.json"
OTTER_MANIFEST_SHA = "9a2146a4a053be26c06767d44006f4ac52bef72cfb9fcd196f83fc8480ca20bd"
OTTER_ARGV = ["--headless", "--sim-device", "cpu", "--learner-device", "cuda:0",
               "--num-envs", "16", "--profile", "combined_warm", "--state-source",
               "sensor_emulated", "--seed", "42", "--output-dir",
               "/home/wlsea1/.devspace/worktrees/quadcopter_waypoint-3cc8ef01/.dual_ai_runtime/rl_campaign/native_otter067_training_entry_owner",
               "--qualify-otter-entry"]
OTTER_BUDGET = {"launches": 1, "num_envs": 16, "native_solves_max": 14,
                "environment_samples_max": 224, "public_steps_max": 3,
                "natural_episode_completions_max": 48, "policy_forwards": 0,
                "optimizer_steps": 0, "training_transitions": 0,
                "evaluation_episodes": 0, "wall_seconds": 180, "retries": 0}
OTTER_068_DEPENDENCY_ROOT = "/home/wlsea1/quadcopter_waypoint/.deps/physics-rate/site-packages"
OTTER_068_OUTPUT = "/home/wlsea1/.devspace/worktrees/quadcopter_waypoint-3cc8ef01/.dual_ai_runtime/rl_campaign/native_otter068_wrapper_causal_owner"
OTTER_068_REGISTRATION = "/home/wlsea1/.devspace/worktrees/quadcopter_waypoint-3cc8ef01/.dual_ai_runtime/rl_campaign/otter068_owner_registration.json"
OTTER_068_MODULES = {
    "rl_games/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "rl_games/common/algo_observer.py": "674e7c31a5daf2ad72688737152c9c1ced6c81d5c24ee437ef8f152fb5f32f4b",
    "rl_games/common/env_configurations.py": "5baa8be309d790352ab26d721e37ce9c9395b394a19eccd71b1357a614983a03",
    "rl_games/common/vecenv.py": "f064291b730afc1e13eb85d03e6fb09cfb109560828c062f83c700d1ee3d586d",
    "rl_games/torch_runner.py": "661afc378758a8913b0e6b42fc66cf5b97de89e786c8f707f5915036da0b94c0",
}
OTTER_068_ARGV = ["--headless", "--sim-device", "cpu", "--learner-device", "cuda:0",
                   "--num-envs", "16", "--profile", "combined_warm", "--state-source",
                   "sensor_emulated", "--seed", "42", "--output-dir", OTTER_068_OUTPUT,
                   "--qualify-otter-wrapper-causal"]
OTTER_068_BUDGET = dict(OTTER_BUDGET)
OTTER_069_REGISTRATION = "/home/wlsea1/.devspace/worktrees/quadcopter_waypoint-3cc8ef01/.dual_ai_runtime/rl_campaign/otter069_owner_registration.json"


def validate_otter_dependency_receipt(receipt):
    """Validate the exact rl_games 1.6.1 file identity receipt."""
    expected = {"version": "1.6.1", "modules": OTTER_068_MODULES}
    if (type(receipt) is not dict or receipt != expected
            or set(receipt) != {"version", "modules"}
            or type(receipt.get("version")) is not str
            or type(receipt.get("modules")) is not dict
            or any(type(key) is not str or type(value) is not str
                   for key, value in receipt.get("modules", {}).items())):
        raise ValueError("068 dependency receipt differs")
    return True


def _otter_dependency_preflight():
    """Import and hash the owner-pinned rl_games installation before Kit or output creation."""
    repository = str(Path(__file__).resolve().parents[2] / "source/quadcopter_waypoint")
    expected_env = {
        "PYTHONPATH": f"{OTTER_068_DEPENDENCY_ROOT}:{repository}",
        "ISAACLAB_ROOT": "/home/wlsea1/aa-workspace/IsaacLab",
        "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1",
        "CUDA_VISIBLE_DEVICES": "0",
    }
    if any(os.environ.get(key) != value for key, value in expected_env.items()):
        raise ValueError("068 dependency environment differs")
    modules = {
        "rl_games/__init__.py": importlib.import_module("rl_games"),
        "rl_games/common/algo_observer.py": importlib.import_module("rl_games.common.algo_observer"),
        "rl_games/common/env_configurations.py": importlib.import_module("rl_games.common.env_configurations"),
        "rl_games/common/vecenv.py": importlib.import_module("rl_games.common.vecenv"),
        "rl_games/torch_runner.py": importlib.import_module("rl_games.torch_runner"),
    }
    from rl_games.common.algo_observer import IsaacAlgoObserver
    from rl_games.torch_runner import Runner
    if not isinstance(IsaacAlgoObserver, type) or not isinstance(Runner, type):
        raise TypeError("068 required rl_games APIs are not classes")
    root = Path(OTTER_068_DEPENDENCY_ROOT).resolve()
    hashes = {}
    for relative, module in modules.items():
        resolved = Path(module.__file__).resolve()
        if resolved != root / relative or not resolved.is_file():
            raise ValueError("068 dependency module path differs")
        hashes[relative] = hashlib.sha256(resolved.read_bytes()).hexdigest()
    receipt = {"version": importlib.metadata.version("rl-games"), "modules": hashes}
    validate_otter_dependency_receipt(receipt)
    return receipt


def validate_otter_entry_contract(argv, worker, registration, candidate_sha, manifest_sha):
    """Validate the exact owner-approved 067 invocation and immutable registration."""
    if (argv != OTTER_ARGV or worker != "1"
            or not isinstance(candidate_sha, str)
            or re.fullmatch(r"[0-9a-f]{40}", candidate_sha) is None
            or manifest_sha != OTTER_MANIFEST_SHA):
        raise ValueError("067 invocation, worker, candidate, or manifest differs")
    expected = {"scope": "OTTER_ACTUAL_TRAINING_ENTRY_V1",
                "candidate_sha": candidate_sha, "output_directory": OTTER_OUTPUT,
                "archive_manifest_sha256": OTTER_MANIFEST_SHA,
                "budget": OTTER_BUDGET, "admission": "OWNER_APPROVED"}
    if (type(registration) is not dict or registration != expected
            or set(registration) != set(expected)
            or type(registration.get("budget")) is not dict
            or any(type(value) is not int for value in registration["budget"].values())):
        raise ValueError("067 owner registration differs")
    return True

def options(parser):
    """Expose historical pilot options and registered bounded-protocol training arms."""
    parser.add_argument("--sim-device", default="cpu")
    parser.add_argument("--learner-device", default="cpu")
    parser.add_argument(
        "--experiment",
        type=Path,
        default=Path("configs/landing_v2/experiment_pilot.yaml"),
    )
    parser.add_argument("--bc-init", type=Path)
    parser.add_argument("--ppo-warm-start", type=Path)
    parser.add_argument(
        "--variant", choices=("scratch", "bc_init", "ppo_warm_start", "all"), default="all"
    )
    parser.add_argument("--updates", type=int, default=500)
    parser.add_argument("--training-seeds", type=int, nargs="+", default=[42, 43])
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--restore-only", action="store_true")
    parser.add_argument("--arm", choices=("adaptive", "fixed"))
    parser.add_argument("--qualify-otter-entry", action="store_true")
    parser.add_argument("--qualify-otter-wrapper-causal", action="store_true")


if not any(flag in sys.argv[1:] for flag in
           ("--qualify-otter-entry", "--qualify-otter-wrapper-causal")):
    launch_worker("ppo", options, dependency_preflight=_otter_dependency_preflight)


def _admit_otter_entry():
    """Read and validate owner authority and archive, then exclusively reserve output."""
    registration_path = Path(OTTER_REGISTRATION)
    registration = json.loads(registration_path.read_text())
    repository = Path(__file__).resolve().parents[2]
    candidate_sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repository, check=True,
        capture_output=True, text=True).stdout.strip()
    manifest_path = Path(OTTER_ARCHIVE) / OTTER_MANIFEST
    raw = manifest_path.read_bytes()
    manifest_sha = hashlib.sha256(raw).hexdigest()
    validate_otter_entry_contract(
        sys.argv[1:], os.environ.get("LANDING_V2_WORKER"), registration,
        candidate_sha, manifest_sha)
    manifest = json.loads(raw)
    scenarios = manifest.get("scenarios")
    scenario_ids = sorted(scenarios) if isinstance(scenarios, dict) else []
    if (manifest.get("split") != "train" or len(scenario_ids) != 48
            or len(set(scenario_ids)) != 48):
        raise ValueError("067 archive is not the frozen train split")
    output = Path(OTTER_OUTPUT)
    if not output.parent.is_dir():
        raise FileNotFoundError("067 output parent does not exist")
    os.mkdir(output, 0o700)
    spec = {"profile": "otter_source_batched_v1", "manifest_path": OTTER_MANIFEST,
            "manifest_sha256": OTTER_MANIFEST_SHA, "scenario_ids": scenario_ids[:16],
            "archive_repository": OTTER_ARCHIVE}
    return registration, spec, output


def _admit_otter_wrapper_causal(receipt):
    """Validate the separate 068 authority and exclusively reserve its output."""
    registration = json.loads(Path(OTTER_068_REGISTRATION).read_text())
    repository = Path(__file__).resolve().parents[2]
    candidate_sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repository, check=True,
        capture_output=True, text=True).stdout.strip()
    manifest_path = Path(OTTER_ARCHIVE) / OTTER_MANIFEST
    raw = manifest_path.read_bytes()
    manifest = json.loads(raw)
    scenario_ids = sorted(manifest.get("scenarios", {}))
    expected = {"scope": "OTTER_WRAPPER_DRIVEN_CAUSAL_ENTRY_V1",
                "candidate_sha": candidate_sha, "output_directory": OTTER_068_OUTPUT,
                "archive_manifest_sha256": OTTER_MANIFEST_SHA,
                "budget": OTTER_068_BUDGET, "admission": "OWNER_APPROVED"}
    if (sys.argv[1:] != OTTER_068_ARGV or os.environ.get("LANDING_V2_WORKER") != "1"
            or hashlib.sha256(raw).hexdigest() != OTTER_MANIFEST_SHA
            or manifest.get("split") != "train" or len(scenario_ids) != 48
            or type(registration) is not dict or registration != expected
            or type(registration.get("budget")) is not dict
            or any(type(value) is not int for value in registration["budget"].values())):
        raise ValueError("068 owner contract differs")
    output = Path(OTTER_068_OUTPUT)
    if not output.parent.is_dir():
        raise FileNotFoundError("068 output parent does not exist")
    os.mkdir(output, 0o700)
    _write = output / "dependency_receipt.json"
    _write.write_text(json.dumps(receipt, indent=2))
    spec = {"profile": "otter_source_batched_v1", "manifest_path": OTTER_MANIFEST,
            "manifest_sha256": OTTER_MANIFEST_SHA, "scenario_ids": scenario_ids[:16],
            "archive_repository": OTTER_ARCHIVE}
    return registration, spec, output


otter_registration = otter_spec = otter_output = otter_guard = None
otter_wrapper_causal = "--qualify-otter-wrapper-causal" in sys.argv[1:]
if "--qualify-otter-entry" in sys.argv[1:] or otter_wrapper_causal:
    if otter_wrapper_causal:
        otter_dependency_receipt = _otter_dependency_preflight()
        otter_registration, otter_spec, otter_output = _admit_otter_wrapper_causal(
            otter_dependency_receipt)
    else:
        otter_registration, otter_spec, otter_output = _admit_otter_entry()
    from native_solve_budget_v1 import create_worker_guard
    from quadcopter_waypoint.landing_v2.cuda_learner_pilot_v1 import PhysicsJournal
    from otter_guarded_archive_startup_v1 import _write_json
    otter_guard = create_worker_guard(otter_output / "solve_receipts.jsonl", 14)
    physics_journal = PhysicsJournal(otter_output / "native_physics.jsonl")

    def otter_after_launch():
        """Require the stopped empty stage before construction and subscribe the journal."""
        import omni.physx
        import omni.timeline
        import omni.usd
        from pxr import UsdPhysics
        timeline = omni.timeline.get_timeline_interface()
        stage = omni.usd.get_context().get_stage()
        scenes = 0 if stage is None else sum(
            bool(prim.IsA(UsdPhysics.Scene)) for prim in stage.Traverse())
        safe = not timeline.is_playing() and scenes == 0
        _write_json(otter_output / "preconstruction.json", {
            "timeline_playing": timeline.is_playing(), "usd_physics_scene_count": scenes,
            "safe_for_construction": safe})
        _write_json(otter_output / "registration.json", otter_registration)
        if not safe:
            message = ("unsafe 068 preconstruction state" if otter_wrapper_causal
                       else "unsafe 067 preconstruction state")
            raise RuntimeError(message)
        physics_journal.subscription = omni.physx.get_physx_interface().subscribe_physics_on_step_events(
            physics_journal.on_physics, False, 0)

    after_launch = otter_after_launch


def cuda_physics_hook():
    """Create the native observer and verify safe Otter task construction state."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--experiment", type=Path)
    parser.add_argument("--output-dir", type=Path)
    checked, _ = parser.parse_known_args()
    if checked.experiment is None:
        return None, None, None
    from quadcopter_waypoint.landing_v2.learning_guard import (
        OTTER_PPO_ID, OTTER_PPO_V2_ID, OTTER_PPO_V3_ID, OTTER_PPO_V4_ID,
        load_protocol, is_cuda_pilot,
    )
    protocol = load_protocol(checked.experiment)
    if not is_cuda_pilot(protocol):
        return None, None, None
    if checked.output_dir is None:
        raise ValueError("CUDA pilot requires --output-dir")
    from quadcopter_waypoint.landing_v2.cuda_learner_pilot_v1 import PhysicsJournal
    is_otter_ppo = protocol["protocol_id"] in (
        OTTER_PPO_ID, OTTER_PPO_V2_ID, OTTER_PPO_V3_ID, OTTER_PPO_V4_ID)
    journal = PhysicsJournal(checked.output_dir / "native_physics.jsonl", is_otter_ppo,
                             protocol.get("physics_budget"))
    guard = None
    if is_otter_ppo:
        from native_solve_budget_v1 import create_worker_guard
        solve_limit = (protocol["physics_budget"]["native_solves"]
                       if protocol["protocol_id"] in (OTTER_PPO_V3_ID, OTTER_PPO_V4_ID)
                       else 1282)
        guard = create_worker_guard(checked.output_dir / "solve_receipts.jsonl", solve_limit)

    def subscribe():
        """Verify Otter construction state and hold the PhysX subscription."""
        if is_otter_ppo:
            import omni.timeline
            import omni.usd
            from pxr import UsdPhysics
            from otter_guarded_archive_startup_v1 import _write_json
            timeline = omni.timeline.get_timeline_interface()
            stage = omni.usd.get_context().get_stage()
            timeline_playing = timeline.is_playing()
            scenes = 0 if stage is None else sum(
                bool(prim.IsA(UsdPhysics.Scene)) for prim in stage.Traverse())
            safe = not timeline_playing and scenes == 0
            _write_json(checked.output_dir / "preconstruction.json", {
                "timeline_playing": timeline_playing,
                "usd_physics_scene_count": scenes,
                "safe_for_construction": safe,
            })
            if not safe:
                raise RuntimeError("unsafe 069 preconstruction state")
        from omni.physx import get_physx_interface
        journal.subscription = get_physx_interface().subscribe_physics_on_step_events(
            journal.on_physics, False, 0)

    return journal, subscribe, guard


if otter_guard is None:
    physics_journal, after_launch, otter_guard = cuda_physics_hook()
args = app = env = None


def qualify_otter_entry(env, wrapper, vessel_profile, experiment, physics_journal, guard, output):
    """Exercise the real prepared task and official wrapper within the 14-solve budget."""
    import torch
    from otter_guarded_archive_startup_v1 import _write_json
    from otter_native_indexed_reset_v1 import (
        install_capture, _phase_capture, execute_sequence, _require_counters,
        _policy_rows, _vector, _native_value, _journal_error,
    )
    from quadcopter_waypoint.landing_v2.training import (
        configure_training_profile, install_training_profile,
    )
    task = env.unwrapped
    physics_journal.startup(task)
    context = {"env": env, "wrapper": wrapper, "output": output,
               "experiment": experiment, "recovery": experiment,
               "physics_journal": physics_journal, "vessel_profile": vessel_profile}
    configure_training_profile(context)
    if context.get("vessel_binding") is not vessel_profile.binding:
        raise ValueError("067 prepared profile identity was not retained")
    install_training_profile(context, "otter_source_batched_v1")
    reset = env.reset(seed=42)
    reset_observation = reset[0] if isinstance(reset, (tuple, list)) else reset
    _policy_rows(reset_observation)
    _require_counters(task, physics_journal, guard, (2, 0, 2, 2, 2))
    _write_json(output / "startup.json", {"observations": reset_observation,
                "binding": vessel_profile.binding,
                "construction_profile": vessel_profile.binding.get("construction_profile")})
    installed = []

    def observe(packet, fresh):
        """Retain provider-owned install evidence for the existing provenance oracle."""
        installed.append({"packet": _native_value(packet), "fresh": _native_value(fresh)})

    restore = install_capture(task.provider, observe)
    capture = _phase_capture(task, installed)

    def write_phase(phase, evidence):
        """Persist one existing-helper phase snapshot exclusively."""
        _write_json(output / f"phase_{phase}.json", evidence)

    failure = None
    try:
        actions = torch.zeros((16, 4), device=task.device)
        execute_sequence(env, physics_journal, guard, actions, capture, write_phase)
        _require_counters(task, physics_journal, guard, (10, 8, 10, 10, 10))
        wrapper_reset = wrapper.reset()
        reset_policy = wrapper_reset.get("obs", wrapper_reset.get("policy")) \
            if isinstance(wrapper_reset, dict) else wrapper_reset
        _policy_rows(reset_policy)
        _require_counters(task, physics_journal, guard, (10, 8, 10, 10, 10))
        before = physics_journal.begin_step(task)
        step_failure = None
        try:
            returned = wrapper.step(torch.zeros((16, 4), device="cuda:0"))
        except BaseException as error:
            step_failure = error
            raise
        finally:
            try:
                # A failed public call still needs its native solve and SDK delta receipt.
                physics_journal.end_step(task, before, step_failure is None)
            except Exception:
                if step_failure is None:
                    raise
                # Preserve the wrapper failure when receipt persistence also fails.
                pass
        if not isinstance(returned, (tuple, list)) or len(returned) != 4:
            raise ValueError("official wrapper did not return four values")
        wrapper_obs, reward, done, info = returned
        policy = wrapper_obs.get("obs", wrapper_obs.get("policy")) \
            if isinstance(wrapper_obs, dict) else wrapper_obs
        rows = _policy_rows(policy)
        rewards = _vector(reward, "wrapper reward")
        dones = _vector(done, "wrapper done", boolean=True)
        if any(dones) or (isinstance(info, dict)
                          and any(key in info for key in ("external_cut", "critic"))):
            raise RuntimeError("wrapper reported termination or external policy data")
        if str(policy.device) != "cuda:0":
            raise RuntimeError("wrapper observation is not on cuda:0")
        cached = task._get_observations()
        cached_policy = cached.get("policy") if isinstance(cached, dict) else cached
        if not torch.allclose(policy, cached_policy.to(policy.device), atol=1e-5, rtol=0.0):
            raise RuntimeError("wrapper observation differs from cached encoder output")
        _require_counters(task, physics_journal, guard, (14, 12, 14, 14, 14))
        if physics_journal.public_step_calls != 3:
            raise RuntimeError("067 public call count differs from three")
        _write_json(output / "wrapper.json", {
            "reset": reset_policy, "reset_device": str(reset_policy.device),
            "step": rows, "device": str(policy.device),
            "reward": rewards, "done": dones, "binding": vessel_profile.binding,
            "counters": [task.sim.current_time_step_index, task._sim_step_counter,
                         physics_journal.native_solves, guard.reserved, guard.completed]})
        return {"run_completed": True, "FINAL_METHOD": "NOT_COMPLETE",
                "scope": "environment/training I/O qualification"}
    except BaseException as error:
        failure = error
        _write_json(output / "qualification_error.json", {
            "error": _journal_error(error), "traceback": traceback.format_exc()})
        raise
    finally:
        restore()
        _write_json(output / "qualification_close_intent.json", {
            "error": _journal_error(failure), "environment_close_pending": True})


def qualify_otter_wrapper_causal(env, wrapper, vessel_profile, experiment,
                                  physics_journal, guard, output):
    """Qualify three official wrapper actions across indexed and full resets.

    Args:
        env: Actual CPU simulation environment.
        wrapper: Official CUDA rl_games wrapper.
        vessel_profile: Prepared immutable vessel profile.
        experiment: Frozen qualification protocol.
        physics_journal: Native solve journal.
        guard: Native solve reservation guard.
        output: Exclusively reserved receipt directory.

    Returns:
        A qualification summary after all causal evidence is persisted.
    """
    import torch
    from otter_guarded_archive_startup_v1 import _write_json
    from otter_native_indexed_reset_v1 import (
        install_capture, _phase_capture, _capture_and_write, _require_counters,
        _validate_indexed_reset, _policy_rows, _vector, _native_value,
        _packet_value, _journal_error,
    )
    from quadcopter_waypoint.landing_v2.training import (
        configure_training_profile, install_training_profile,
    )
    task = env.unwrapped
    physics_journal.startup(task)
    context = {"env": env, "wrapper": wrapper, "output": output,
               "experiment": experiment, "recovery": experiment,
               "physics_journal": physics_journal, "vessel_profile": vessel_profile}
    configure_training_profile(context)
    if context.get("vessel_binding") is not vessel_profile.binding:
        raise ValueError("068 prepared profile identity was not retained")
    install_training_profile(context, "otter_source_batched_v1")
    installed = []

    def observe(packet, fresh):
        """Retain actual packet bytes and freshness from the provider install callback."""
        installed.append({"packet": _packet_value(packet), "fresh": _native_value(fresh)})

    restore = install_capture(task.provider, observe)
    capture = _phase_capture(task, installed)

    def write_phase(phase, evidence):
        """Persist one phase produced by the existing native capture oracle."""
        _write_json(output / f"phase_{phase}.json", evidence)

    def policy_value(observation):
        """Extract the policy tensor from wrapper or raw observation mappings."""
        if isinstance(observation, dict):
            return observation.get("obs", observation.get("policy"))
        return observation

    def compare_cached(policy):
        """Require official wrapper output to equal the task's cached encoder output."""
        cached = policy_value(task._get_observations())
        if not torch.allclose(policy, cached.to(policy.device), atol=1e-5, rtol=0.0):
            raise RuntimeError("wrapper observation differs from cached encoder output")
        return True

    def public_step(name, expected):
        """Run one journaled wrapper step and persist its strict four-tuple evidence."""
        before = physics_journal.begin_step(task)
        failure = None
        try:
            returned = wrapper.step(torch.zeros((16, 4), device="cuda:0"))
        except BaseException as error:
            failure = error
            raise
        finally:
            physics_journal.end_step(task, before, failure is None)
        if not isinstance(returned, (tuple, list)) or len(returned) != 4:
            raise ValueError("official wrapper did not return four values")
        observation, reward, done, info = returned
        policy = policy_value(observation)
        rows = _policy_rows(policy)
        rewards = _vector(reward, "wrapper reward")
        dones = _vector(done, "wrapper done", boolean=True)
        privileged = isinstance(observation, dict) and any(
            key in observation for key in ("states", "critic"))
        if (any(dones) or str(policy.device) != "cuda:0"
                or not bool(torch.isfinite(policy).all())
                or not isinstance(info, dict) or privileged):
            raise RuntimeError("wrapper returned invalid policy data")
        cut = info.get("external_truncation")
        if cut is not None and any(_vector(cut, "external truncation", boolean=True)):
            raise RuntimeError("wrapper reported an external truncation")
        if "external_cut" in info or "critic" in info or "states" in info:
            raise RuntimeError("wrapper exposed external or privileged policy data")
        compare_cached(policy)
        _require_counters(task, physics_journal, guard, expected)
        _write_json(output / f"wrapper_{name}.json", {
            "original_rows": rows, "device": str(policy.device), "reward": rewards,
            "done": dones, "info_keys": sorted(str(key) for key in info),
            "cached_encoder_equal": True, "counters": list(expected)})
        return task._get_observations()

    failure = None
    try:
        initial = wrapper.reset()
        initial_policy = policy_value(initial)
        initial_rows = _policy_rows(initial_policy)
        if str(initial_policy.device) != "cuda:0" or not torch.isfinite(initial_policy).all():
            raise RuntimeError("initial wrapper observation is not finite cuda:0 data")
        if isinstance(initial, dict) and any(key in initial for key in ("states", "critic")):
            raise RuntimeError("initial wrapper observation contains privileged state")
        compare_cached(initial_policy)
        _require_counters(task, physics_journal, guard, (2, 0, 2, 2, 2))
        _capture_and_write("full_reset", task._get_observations(), capture, write_phase)
        _write_json(output / "wrapper_initial_reset.json", {
            "original_rows": initial_rows, "device": str(initial_policy.device),
            "cached_encoder_equal": True, "counters": [2, 0, 2, 2, 2]})

        step1 = public_step("step1", (6, 4, 6, 6, 6))
        _capture_and_write("step1", step1, capture, write_phase)
        indexed_before = capture.captured_evidence[1]
        reset = env.reset(options={"env_ids": [15, 1]})
        if not isinstance(reset, (tuple, list)) or len(reset) != 2:
            raise ValueError("indexed reset did not return observation and info")
        _require_counters(task, physics_journal, guard, (6, 4, 6, 6, 6))
        _capture_and_write("indexed_reset", reset[0], capture, write_phase)
        _validate_indexed_reset(indexed_before, capture.captured_evidence[1])

        step2 = public_step("step2", (10, 8, 10, 10, 10))
        _capture_and_write("step2", step2, capture, write_phase)
        full = wrapper.reset()
        full_policy = policy_value(full)
        full_rows = _policy_rows(full_policy)
        if str(full_policy.device) != "cuda:0" or not torch.isfinite(full_policy).all():
            raise RuntimeError("full wrapper observation is not finite cuda:0 data")
        if isinstance(full, dict) and any(key in full for key in ("states", "critic")):
            raise RuntimeError("full wrapper observation contains privileged state")
        compare_cached(full_policy)
        _require_counters(task, physics_journal, guard, (10, 8, 10, 10, 10))
        clocks = _native_value(task.driver.clock)
        if any(value != 0 for value in clocks):
            raise RuntimeError("full wrapper reset did not clear driver clocks")
        _write_json(output / "wrapper_full_reset.json", {
            "original_rows": full_rows, "device": str(full_policy.device),
            "driver_clock": clocks, "cached_encoder_equal": True,
            "counters": [10, 8, 10, 10, 10]})

        step3 = public_step("step3", (14, 12, 14, 14, 14))
        _capture_and_write("step3", step3, capture, write_phase)
        if physics_journal.public_step_calls != 3:
            raise RuntimeError("068 public call count differs from three")
        return {"run_completed": True, "FINAL_METHOD": "NOT_COMPLETE",
                "scope": "wrapper I/O and causal reset qualification"}
    except BaseException as error:
        failure = error
        _write_json(output / "qualification_error.json", {
            "error": _journal_error(error), "traceback": traceback.format_exc()})
        raise
    finally:
        restore()
        _write_json(output / "qualification_close_intent.json", {
            "error": _journal_error(failure), "environment_close_pending": True})


def main():
    """Use official wrappers/Runner and stock PPO; record each run's real frames and checkpoint."""
    import torch
    from rl_games.common import env_configurations, vecenv
    from quadcopter_waypoint.landing_v2.training import (
        register_agent,
        create_rlgames_wrapper,
    )
    from quadcopter_waypoint.landing_v2.vessel_training_v1 import prepare_vessel_training_profile
    from quadcopter_waypoint.landing_v2.learning_guard import (
        load_protocol, is_bounded, is_cuda_pilot, BudgetLedger, resolved_params, source_fingerprint,
    )

    torch.set_num_threads(1)
    assert (
        args.num_envs == 16
        and 0 < args.updates <= 500
        and args.sim_device == args.device == "cpu"
    )
    assert all(s in (42, 43) for s in args.training_seeds)
    qualification = bool(args.qualify_otter_entry or args.qualify_otter_wrapper_causal)
    experiment = ({"vessel_motion": otter_spec,
                   "schedule": [{"start": 1, "end": 1,
                                 "profile": "otter_source_batched_v1"}]}
                  if qualification else load_protocol(args.experiment))
    recovery = True if qualification else is_bounded(experiment)
    ledger = BudgetLedger(experiment) if recovery and not qualification else None
    if not qualification and args.bc_init is None and experiment.get("bc_checkpoint"):
        args.bc_init = Path(experiment["bc_checkpoint"])
    if not qualification and args.variant in ("all", "bc_init") and (
        args.bc_init is None or not args.bc_init.is_file()
    ):
        raise ValueError("The declared BC checkpoint must exist before BC-init PPO")
    runs = []
    variants = (() if qualification else
                (("scratch", "bc_init") if args.variant == "all" else (args.variant,)))
    vessel_profile = prepare_vessel_training_profile(
        env.unwrapped,
        experiment,
        repository=Path(__file__).resolve().parents[2],
        bounded=recovery,
    )
    wrapper = create_rlgames_wrapper(env, args.learner_device)
    if args.qualify_otter_wrapper_causal:
        return qualify_otter_wrapper_causal(
            env, wrapper, vessel_profile, experiment, physics_journal, otter_guard,
            otter_output)
    if qualification:
        return qualify_otter_entry(
            env, wrapper, vessel_profile, experiment, physics_journal, otter_guard,
            otter_output)
    import copy
    import yaml
    from isaaclab_rl.rl_games import RlGamesGpuEnv
    from rl_games.common.algo_observer import IsaacAlgoObserver
    from rl_games.torch_runner import Runner
    from quadcopter_waypoint.landing_v2.checkpoint import AGENT_CFG, FrozenPolicy
    vecenv.register(
        "IsaacRlgWrapper",
        lambda config_name, num_actors, **kwargs: RlGamesGpuEnv(
            config_name, num_actors, **kwargs
        ),
    )
    env_configurations.register(
        "rlgpu",
        {"vecenv_type": "IsaacRlgWrapper", "env_creator": lambda **kwargs: wrapper},
    )
    for variant in variants:
        for seed in args.training_seeds:
            output = args.output_dir if recovery else args.output_dir / f"{variant}_{seed}"
            output.mkdir(parents=True, exist_ok=True)
            if (output / "updates.jsonl").exists():
                raise FileExistsError(
                    "Use a new output directory; retries count against budget"
                )
            params = resolved_params(experiment, args.arm, output) if recovery else yaml.safe_load(AGENT_CFG.read_text())
            params["params"]["seed"] = seed
            cfg = params["params"]["config"]
            cfg.update(
                device=args.learner_device,
                device_name=args.learner_device,
                num_actors=16,
                max_epochs=args.updates,
                train_dir=str(output / "rl_games"),
                full_experiment_name="ppo",
                print_stats=False,
            )
            context = dict(
                env=env,
                wrapper=wrapper,
                output=output,
                bc_init=args.bc_init if variant == "bc_init" else None,
                ppo_warm_start=args.ppo_warm_start if variant == "ppo_warm_start" else None,
                params_before=copy.deepcopy(params["params"]),
                experiment=experiment,
                physics_journal=physics_journal,
                vessel_profile=vessel_profile,
            )
            if recovery:
                context.update(recovery=experiment, ledger=ledger, arm=args.arm,
                               launch_source=source_fingerprint())
            env.unwrapped.cfg.log_mode = "train"
            runner = Runner(IsaacAlgoObserver())
            register_agent(runner, context)
            runner.load(params)
            runner.reset()
            if args.restore_only:
                if args.resume is None:
                    raise ValueError("--restore-only requires --resume")
                agent = runner.algo_factory.create(
                    runner.algo_name, base_name="run", params=runner.params
                )
                agent.restore(str(args.resume))
                return dict(
                    run_completed=True,
                    restore=context["restore_evidence"],
                    new_transitions=0,
                )
            try:
                runner.run(
                    dict(
                        train=True,
                        play=False,
                        sigma=None,
                        **({"checkpoint": str(args.resume)} if args.resume else {}),
                    )
                )
            finally:
                if recovery and "agent" in context:
                    status = ledger.read()["arms"][args.arm]["status"]
                    context["agent"].save_progress("INTERRUPTED" if status == "RUNNING" else status)
            agent = context["agent"]
            agent.save(str(output / "final"))
            policy = FrozenPolicy(output / "final.pth")
            record = dict(
                variant=variant,
                training_seed=seed,
                updates=agent.epoch_num,
                transitions=agent.frame,
                checkpoint=str(output / "final.pth"),
                roundtrip=policy.validation,
            )
            if recovery:
                record.update(arm=args.arm, status=ledger.read()["arms"][args.arm]["status"],
                              completed_updates=agent.completed_updates, launch_source=agent.launch_source)
            (output / "summary.json").write_text(json.dumps(record, indent=2))
            runs.append(record)
    result = dict(
        run_completed=True,
        runs=runs,
        ppo_transitions=sum(x["transitions"] for x in runs),
        teacher_cost_separate=True,
        validation_interactions_separate=True,
        experiment=experiment,
    )
    assert result["ppo_transitions"] <= 768000
    if is_cuda_pilot(experiment):
        arm = ledger.read()["arms"][args.arm]
        actual = {
            "actual_transitions": sum(run["transitions"] for run in runs),
            "completed_updates": sum(run["completed_updates"] for run in runs),
            "optimizer_steps": arm["optimizer_steps"],
        }
        if any(type(arm.get(key)) is not int or arm[key] != value
               for key, value in actual.items()):
            raise ValueError("CUDA run counts disagree with the durable budget ledger")
        result.update(actual)
    return result


result = dict(run_completed=False)
try:
    if otter_guard is None:
        args, app, env = bootstrap(options, after_launch=after_launch)
    else:
        args, app, env = bootstrap(options, after_launch=after_launch,
                                   pre_solve_guard=otter_guard)
    if physics_journal and not (args.qualify_otter_entry
                                or args.qualify_otter_wrapper_causal):
        physics_journal.startup(env.unwrapped)
    result = main()
except Exception as error:
    result.update(runtime_error=str(error), traceback=traceback.format_exc())
    if args is not None and args.arm:
        from quadcopter_waypoint.landing_v2.learning_guard import BudgetLedger, load_protocol

        BudgetLedger(load_protocol(args.experiment)).technical_stop(error)
    traceback.print_exc()
finally:
    final_errors = {}
    try:
        if env is not None:
            env.close()
    except Exception as error:
        final_errors["environment_close_error"] = str(error)
    if args is not None and (args.qualify_otter_entry
                             or args.qualify_otter_wrapper_causal):
        try:
            _write_json(otter_output / "environment_close.json", {
                "close_returned": "environment_close_error" not in final_errors,
                "error": final_errors.get("environment_close_error")})
        except Exception as error:
            final_errors["environment_close_receipt_error"] = str(error)
    try:
        if physics_journal:
            try:
                final_task = env.unwrapped if env is not None else None
            except Exception:
                final_task = None
            receipt_errors = {key: value for key, value in (
                ("runtime_error", result.get("runtime_error")),
                ("environment_close_error", final_errors.get("environment_close_error")),
            ) if value is not None}
            physics_journal.finalize(final_task, receipt_errors or None)
    except Exception as error:
        final_errors["physics_finalize_error"] = str(error)
    if args is not None and (args.qualify_otter_entry
                             or args.qualify_otter_wrapper_causal):
        try:
            _write_json(otter_output / "journal_finalize.json", {
                "finalize_returned": "physics_finalize_error" not in final_errors,
                "error": final_errors.get("physics_finalize_error")})
        except Exception as error:
            final_errors["journal_finalize_receipt_error"] = str(error)
    if final_errors:
        result["run_completed"] = False
    result.update(final_errors)
    if args is not None and (args.qualify_otter_entry
                             or args.qualify_otter_wrapper_causal):
        try:
            _write_json(otter_output / "summary.json", result)
        except Exception as error:
            result["summary_error"] = str(error)
    if (args is not None and args.output_dir is not None
            and not (args.qualify_otter_entry or args.qualify_otter_wrapper_causal)):
        try:
            args.output_dir.mkdir(parents=True, exist_ok=True)
            (args.output_dir / "summary.json").write_text(json.dumps(result, indent=2))
        except Exception as error:
            result["summary_error"] = str(error)
    try:
        if app is not None:
            app.close()
    except Exception as error:
        final_errors["app_close_error"] = str(error)
    try:
        if (physics_journal and not physics_journal.otter_ppo
                and not (args is not None and (
                    args.qualify_otter_entry or args.qualify_otter_wrapper_causal))):
            try:
                final_task = env.unwrapped if env is not None else None
            except Exception:
                final_task = None
            receipt_errors = {key: value for key, value in (
                ("runtime_error", result.get("runtime_error")),
                ("environment_close_error", final_errors.get("environment_close_error")),
                ("app_close_error", final_errors.get("app_close_error")),
            ) if value is not None}
            physics_journal.finalize(final_task, receipt_errors or None)
    except Exception as error:
        final_errors["physics_finalize_error"] = str(error)
    if final_errors:
        result["run_completed"] = False
    result.update(final_errors)
    if (args is not None and args.output_dir is not None
            and not (args.qualify_otter_entry or args.qualify_otter_wrapper_causal)):
        try:
            if physics_journal:
                args.output_dir.mkdir(parents=True, exist_ok=True)
            (args.output_dir / "summary.json").write_text(json.dumps(result, indent=2))
        except Exception as error:
            result["summary_error"] = str(error)
    print(json.dumps(result), flush=True)
