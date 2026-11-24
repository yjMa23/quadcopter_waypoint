"""Source-bound installation of archived Otter vessel motion for batched training."""

from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from .vessel_deck_table import BatchedVesselDeckTable, VesselDeckTable


VESSEL_PROFILE = "otter_source_batched_v1"
TRAINING_ARCHIVE_MANIFEST = "benchmarks/landing_v2/otter_learning_inputs_v1/train/manifest.json"
TRAINING_ARCHIVE_SHA256 = "9a2146a4a053be26c06767d44006f4ac52bef72cfb9fcd196f83fc8480ca20bd"


def _digest(path):
    """Return the SHA256 digest of one archived file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _inside(repository, relative):
    """Resolve a repository-relative file while rejecting traversal and absolute paths."""
    relative = Path(relative)
    if relative.is_absolute():
        raise ValueError("Archive paths must be repository-relative")
    path = (repository / relative).resolve()
    try:
        path.relative_to(repository)
    except ValueError as error:
        raise ValueError("Archive path escapes repository") from error
    if not path.is_file():
        raise ValueError(f"Missing archived file: {relative}")
    return path


def _configuration_digest(value):
    """Hash nested JSON configuration with the archive's stable leaf ordering."""
    digest = hashlib.sha256()

    def visit(item):
        """Append one JSON collection or scalar to the stable digest."""
        if isinstance(item, dict):
            for key in sorted(item, key=str):
                digest.update(str(key).encode())
                visit(item[key])
        elif isinstance(item, (list, tuple)):
            for child in item:
                visit(child)
        else:
            digest.update(str(item).encode())

    visit(value)
    return digest.hexdigest()


def resolve_training_archive(repository, spec):
    """Resolve a declared read-only training archive and return its sanitized spec.

    Legacy specifications keep the original repository behavior. Explicit archives
    must name the single registered training manifest and an existing canonical
    absolute directory; the returned copy omits ``archive_repository``.
    """
    repository = Path(repository).resolve()
    if not isinstance(spec, dict) or "archive_repository" not in spec:
        return repository, spec
    archive_value = spec.get("archive_repository")
    if (set(spec) != {"profile", "manifest_path", "manifest_sha256", "scenario_ids",
                      "archive_repository"}
            or spec.get("profile") != VESSEL_PROFILE
            or not isinstance(archive_value, str) or not archive_value
            or spec.get("manifest_path") != TRAINING_ARCHIVE_MANIFEST
            or spec.get("manifest_sha256") != TRAINING_ARCHIVE_SHA256):
        raise ValueError("Invalid external vessel training archive specification")
    archive_path = Path(archive_value)
    archive_root = archive_path.resolve()
    if (not archive_path.is_absolute() or archive_path != archive_root
            or not archive_root.is_dir()):
        raise ValueError("Training archive repository must be a canonical directory")
    manifest_path = _inside(archive_root, TRAINING_ARCHIVE_MANIFEST)
    if _digest(manifest_path) != TRAINING_ARCHIVE_SHA256:
        raise ValueError("Training archive manifest hash mismatch")
    manifest = json.loads(manifest_path.read_text())
    scenario_ids = spec.get("scenario_ids")
    scenarios = manifest.get("scenarios")
    if (manifest.get("split") != "train" or manifest.get("profile") != VESSEL_PROFILE
            or not isinstance(scenarios, dict)
            or not isinstance(scenario_ids, list) or not scenario_ids
            or any(not isinstance(item, str) or item not in scenarios
                   for item in scenario_ids)):
        raise ValueError("Invalid training archive manifest or scenario selection")
    return archive_root, {key: value for key, value in spec.items()
                          if key != "archive_repository"}


class VesselTrainingProfile:
    """Own a validated ordered source binding and its N16 trajectory adapter."""

    def __init__(self, trajectory, templates, scenario_seeds, binding):
        """Store already validated trajectory, template, seed, and provenance objects."""
        self.trajectory = trajectory
        self.templates = tuple(templates)
        self.scenario_seeds = tuple(scenario_seeds)
        self.binding = binding

    @classmethod
    def from_spec(cls, repository, spec, *, num_envs):
        """Validate an archive specification and construct its ordered per-slot tables."""
        repository = Path(repository).resolve()
        if (not repository.is_dir() or not isinstance(spec, dict)
                or set(spec) != {"profile", "manifest_path", "manifest_sha256", "scenario_ids"}
                or spec.get("profile") != VESSEL_PROFILE
                or not isinstance(num_envs, int) or num_envs <= 0
                or not isinstance(spec.get("scenario_ids"), list)
                or len(spec["scenario_ids"]) != num_envs):
            raise ValueError("Invalid vessel motion specification")
        manifest_path = _inside(repository, spec["manifest_path"])
        if _digest(manifest_path) != spec["manifest_sha256"]:
            raise ValueError("Vessel manifest hash mismatch")
        manifest = json.loads(manifest_path.read_text())
        bindings = manifest.get("bindings", {})
        archive_root = Path(spec["manifest_path"]).parent
        source_relative = archive_root / "source_manifest.json"
        numerical_relative = archive_root / "numerical_validation.json"
        expected_source = bindings.get(source_relative.as_posix())
        expected_numerical = bindings.get(numerical_relative.as_posix())
        source_path = _inside(repository, source_relative)
        numerical_path = _inside(repository, numerical_relative)
        if (_digest(source_path) != expected_source
                or _digest(numerical_path) != expected_numerical):
            raise ValueError("Bound source or numerical report hash mismatch")
        source = json.loads(source_path.read_text())
        numerical = json.loads(numerical_path.read_text())
        if numerical.get("status") != "PASS":
            raise ValueError("Vessel numerical validation did not pass")
        for item in source.get("immutable_files", []):
            path = _inside(repository, archive_root / item["archive_path"])
            if _digest(path) != item["sha256"]:
                raise ValueError("Archived hydrodynamic source hash mismatch")

        tables = []
        templates = []
        seeds = []
        rows = []
        scenarios = manifest.get("scenarios", {})
        initial_templates = manifest.get("initial_templates", {})
        for env_id, scenario_id in enumerate(spec["scenario_ids"]):
            scenario = scenarios.get(scenario_id)
            if not isinstance(scenario, dict):
                raise ValueError("Unknown vessel scenario")
            trajectory_info = scenario.get("trajectory", {})
            wave_info = scenario.get("wave", {})
            trajectory_path = _inside(repository, trajectory_info.get("path", ""))
            wave_path = _inside(repository, wave_info.get("path", ""))
            if (_digest(trajectory_path) != trajectory_info.get("sha256")
                    or _digest(wave_path) != wave_info.get("sha256")
                    or wave_info.get("sha256") != scenario.get("wave_sha256")):
                raise ValueError("Vessel trajectory or wave hash mismatch")
            if json.loads(wave_path.read_text()).get("seed") != scenario.get("wave_seed"):
                raise ValueError("Vessel scenario/wave linkage mismatch")
            seed = scenario.get("initial_state_seed")
            template = initial_templates.get(str(seed))
            if (not isinstance(template, dict) or template.get("initial_state_seed") != seed
                    or template.get("sha256") != scenario.get("initial_template_sha256")
                    or _configuration_digest({key: value for key, value in template.items()
                                              if key != "sha256"}) != template.get("sha256")):
                raise ValueError("Vessel scenario/template linkage mismatch")
            with np.load(trajectory_path, allow_pickle=False) as arrays:
                required = {"time_s", "com_pose", "com_twist", "top_pose", "top_twist"}
                if not required <= set(arrays.files):
                    raise ValueError("Incomplete vessel trajectory archive")
                cfg = dict(easy=False, target_xy_m=[0.04, -0.03],
                           initial_state_seed=int(seed), scenario_id=scenario_id)
                table = VesselDeckTable(arrays["time_s"], arrays["com_pose"],
                                        arrays["com_twist"], cfg)
                if (arrays["top_pose"].shape != (1001, 7)
                        or arrays["top_twist"].shape != (1001, 6)
                        or not np.isfinite(arrays["top_pose"]).all()
                        or not np.isfinite(arrays["top_twist"]).all()):
                    raise ValueError("Invalid vessel top trajectory")
            tables.append(table)
            templates.append(dict(template))
            seeds.append(int(seed))
            rows.append(dict(env_id=env_id, scenario_id=scenario_id,
                             scene_fingerprint=scenario.get("scene_fingerprint"),
                             wave_seed=scenario.get("wave_seed"), initial_state_seed=seed,
                             direction_deg=scenario.get("direction_deg"),
                             trajectory_path=trajectory_info["path"],
                             trajectory_sha256=trajectory_info["sha256"],
                             template_sha256=scenario["initial_template_sha256"]))
        cfg = dict(easy=False, target_xy_m=[0.04, -0.03])
        trajectory = BatchedVesselDeckTable(tables, cfg)
        binding = dict(source_commit=source.get("commit"),
                       manifest_path=spec["manifest_path"],
                       manifest_sha256=spec["manifest_sha256"],
                       source_manifest_sha256=expected_source,
                       numerical_sha256=expected_numerical, profile=VESSEL_PROFILE,
                       rows=rows,
                       multiplicities=dict(
                           scenario=dict(Counter(spec["scenario_ids"])),
                           trajectory=dict(Counter(row["trajectory_sha256"] for row in rows)),
                           wave=dict(Counter(row["wave_seed"] for row in rows)),
                           template=dict(Counter(row["template_sha256"] for row in rows))))
        return cls(trajectory, templates, seeds, binding)

    def install(self, task, profile):
        """Install this exact binding without resetting, stepping, or changing devices."""
        if (profile != VESSEL_PROFILE or task.num_envs != self.trajectory.num_envs
                or str(task.device) != "cpu"
                or getattr(task.planner, "descent_decoupled", False)):
            raise ValueError("Task does not satisfy the vessel training contract")
        self.binding.setdefault("construction_profile", task.cfg.profile)
        task.set_profile(profile, list(self.scenario_seeds),
                         vessel_trajectory=self.trajectory,
                         vessel_initial_template=self.templates)


def prepare_vessel_training_profile(task, experiment, *, repository, bounded):
    """Prepare and install a declared all-vessel schedule before wrapper construction."""
    spec = experiment.get("vessel_motion")
    if spec is None:
        return None
    schedule = experiment.get("schedule")
    if (not bounded or not isinstance(schedule, list) or not schedule
            or any(not isinstance(item, dict) or item.get("profile") != VESSEL_PROFILE
                   for item in schedule)):
        raise ValueError("Vessel motion requires a bounded all-vessel schedule")
    archive_repository, sanitized_spec = resolve_training_archive(repository, spec)
    prepared = VesselTrainingProfile.from_spec(
        archive_repository, sanitized_spec, num_envs=task.num_envs)
    prepared.binding["construction_profile"] = task.cfg.profile
    if "archive_repository" in spec:
        prepared.binding["archive_repository"] = str(archive_repository)
    prepared.install(task, VESSEL_PROFILE)
    return prepared
