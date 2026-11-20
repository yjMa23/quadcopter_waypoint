"""Run or rebuild the versioned CPU cold-start continuation of the frozen sea-deck diagnostic."""

import argparse
import ast
from collections import Counter, deque
import fcntl
import gzip
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import traceback
import zlib

from _cold_start_checks import check_sample, compare_startup, vector_error
from _sea_deck_gap_analysis import episode_metrics, plot_cells, summarize_cells
from sea_deck_gap_v1 import (
    BENCH as OLD_BENCH,
    Ledger,
    anchor_errors,
    ROOT,
    bootstrap,
    get_runtime,
    git,
    initial_state,
    load_policy,
    policy_identity,
    profile_options,
    save_json,
    sha256,
    slot_of,
    source_hashes,
    totals,
)

BENCH = ROOT / "benchmarks/landing_v2/cold_start_recovery_v1"
RAW = ROOT / "outputs/landing_v2/cold_start_recovery_v1"
CONTACT_BENCH = BENCH.with_name("cold_start_recovery_v2")
CONTACT_RAW = RAW.with_name("cold_start_recovery_v2")
FORMAL_RESUME = "formal-resume"
EXPORT_RECEIPT = "formal_export_resume.json"
V1_MANIFEST_SHA = "886feed1995475ba27b03bbc68fc9b8070b9bf878b50657d3b5137f7b3e0b057"
V1_SUMMARY_SHA = "87cb5cf2f03ee2a835bf03c95ded46b4675760323543163a968ed0e3a0a57421"
BASE = "b92495af5043b8877c34146a829432dc54a715cd"
OLD_MANIFEST_SHA = "20be3613e2390e9c27374f7a3b6a5c572a9d5b41f399a5a9e6e06a0c47dd831a"
OLD_LEDGER_SHA = "60b5a5387e68b034f0f1aa06e08ed80c9147a77dc4785e7b7001e8e80a5bfe1d"
CHECKPOINT_SHA = "1dc03e8b91227b6ab3c5fe60fbe347363e39e8be18b053c881f815bcd8d34b56"
BUDGET = dict(attempts=74, transitions=15000, physical=64000, technical=12, anchor=8, repeat=2, formal=48)
STARTUP_SOLVES = 2
STARTUP_STEPS = 5
PRIOR = dict(attempts=4, transitions=183, physical=734, historical=4)
H090 = "combined_centered_h090"
TILT = "combined_centered_tilt5"


def read_json(path):
    """Read strict JSON evidence from a local path."""
    return json.loads(path.read_text())


def lines(path):
    """Yield JSON ledger rows from the uncompressed worker stream or archived gzip."""
    if path.suffix == ".gz":
        stream = gzip.open(path, "rt")
    elif path.exists():
        stream = path.open()
    else:
        stream = gzip.open(path.with_suffix(".jsonl.gz"), "rt")
    with stream:
        for line in stream:
            yield json.loads(line)


def inherited():
    """Verify immutable historical inputs and independently reconcile the inherited charges."""
    manifest_path = OLD_BENCH / "manifest.json"
    ledger_path = OLD_BENCH / "recorded/qualification/events.jsonl.gz"
    if sha256(manifest_path) != OLD_MANIFEST_SHA or sha256(ledger_path) != OLD_LEDGER_SHA:
        raise ValueError("Frozen historical manifest or ledger identity changed")
    spent = totals(lines(ledger_path))
    if any(spent[k] != PRIOR[k] for k in ("attempts", "transitions", "physical")):
        raise ValueError("Frozen historical ledger charges differ")
    return read_json(manifest_path)


def schedule(old, recovered=False):
    """Return five bounded crossover workers, anchors, independent repeats and the original formal order."""
    order = [(old["profiles"][str(angle)], 62000) for angle in (0, 45, 90)]
    order += [(H090, 60000), (TILT, 60039)]
    planned = {}
    for index, (cold, warm) in enumerate(zip(order, order[1:] + order[:1], strict=True)):
        roles = [("cold", cold), ("warm", warm)]
        if index == len(order) - 1:
            roles.append(("same_profile_warm", warm))
        planned[f"probe-{index + 1:02}"] = [
            dict(slot_of("technical", profile, seed, "u020"), max_transitions=STARTUP_STEPS,
                 slot=f"technical/{profile}/{seed}/{role}", role=role)
            for role, (profile, seed) in roles
        ]
    if recovered:
        # Reuse the verified 0-degree cold fragment and replace only the missing 45-degree warm fragment.
        planned["probe-05"].append(planned.pop("probe-01")[1])
    planned["anchors"] = old["anchor_slots"]
    planned["repeat-h090"] = [slot_of("repeat", H090, 60000, "u020")]
    planned["repeat-tilt5"] = [slot_of("repeat", TILT, 60039, "u020")]
    planned["formal"] = old["formal_slots"]
    return planned


def identity(manifest):
    """Strictly reload the original checkpoint offline and verify actor, model, schema and RMS."""
    from quadcopter_waypoint.landing_v2.checkpoint import metadata

    spec = manifest["checkpoint"]
    if spec["candidate"]["sha256"] != CHECKPOINT_SHA or sha256(spec["candidate"]["path"]) != CHECKPOINT_SHA:
        raise ValueError("Original checkpoint SHA-256 differs")
    expected = metadata()
    expected["physics_hash"] = manifest["runtime_hashes"]["physics_hash"]
    if any(expected[k] != v for k, v in manifest["runtime_hashes"].items()):
        raise ValueError("Offline schema or control identity differs")
    _, got = load_policy(spec["candidate"], expected, spec["actor_input_rms_sha256"])
    if got != manifest["checkpoint_identity"]:
        raise ValueError("Strict offline policy identity differs")
    return got


def continuation_inputs():
    """Recount both historical rounds and bind their closed, immutable accounting evidence."""
    manifest_path, summary_path = BENCH / "manifest.json", BENCH / "summary.json"
    if sha256(manifest_path) != V1_MANIFEST_SHA or sha256(summary_path) != V1_SUMMARY_SHA:
        raise ValueError("Archived v1 registration or summary changed")
    previous = {**inherited(), **read_json(manifest_path)}
    archive = BENCH / "recorded"
    counts, _, _, runs = collected(archive, previous, replay=True)
    summary = read_json(summary_path)
    historical_events = OLD_BENCH / "recorded/qualification/events.jsonl.gz"
    events = list(lines(historical_events))
    phases = Counter(row["phase"] for row in events if row["event"] == "physical")
    returned = sum(row["event"] == "return" for row in events)
    for name, run in runs.items():
        directory = archive / ("superseded/probe-01" if name == "superseded-probe-01" else name)
        returned += sum(row["event"] == "return" for row in lines(directory / "events.jsonl"))
        phases.update(run["physical_by_phase"])
    if (runs != summary["runs"] or dict(phases) != summary["physics_by_phase"]
            or any(counts[key] != value for key, value in summary["cross_round"].items())):
        raise ValueError("Archived v1 ledgers disagree with the frozen cumulative accounting")
    return dict(counts), dict(manifest_sha256=V1_MANIFEST_SHA, summary_sha256=V1_SUMMARY_SHA,
                              budget=previous["budget"], physics_by_phase=dict(phases), returned=returned)


def authorized_budget(receipt, prior, planned):
    """Validate explicit cumulative limits against the consumed archive and all required slots."""
    if (not receipt or not isinstance(receipt.get("reference"), str) or not receipt["reference"].strip()
            or receipt.get("worktree") != str(ROOT) or receipt.get("inherited_charges") != prior):
        raise ValueError("Explicit budget authorization for this worktree and inherited ledger is required")
    approved = receipt.get("budget")
    variable = {"attempts", "technical", "anchor"}
    if (not isinstance(approved, dict) or approved.keys() != BUDGET.keys()
            or any(type(value) is not int or value < BUDGET[key] for key, value in approved.items())
            or any(approved[k] != BUDGET[k] for k in BUDGET.keys() - variable)):
        raise ValueError("Authorization must retain the frozen call, solve, repeat, and formal hard ceiling")
    reservation(prior, [slot for group in planned.values() for slot in group], len(planned), approved)
    return approved


def freeze(test_record, restart, *, contact_v2=False, authorization=None):
    """Freeze committed execution source, the offline test record and the original registered wave bytes."""
    from quadcopter_waypoint.landing_v2.checkpoint import digest

    prior = inherited()
    bench = CONTACT_BENCH if contact_v2 else BENCH
    budget, charges, extra = BUDGET, PRIOR, {}
    if authorization is not None and not contact_v2:
        raise ValueError("An additive budget applies only to the versioned contact continuation")
    if contact_v2:
        if restart or authorization is None:
            raise ValueError("Contact v2 needs explicit budget authorization and a fresh full schedule")
        charges, history = continuation_inputs()
        budget = authorized_budget(read_json(authorization), charges, schedule(prior))
        extra = dict(contact_audit_version=2, inherited_recovery=history,
                     authorization=dict(path=str(authorization.relative_to(ROOT)), sha256=sha256(authorization)))
    execution_hashes = source_hashes()
    directed = read_json(test_record)
    if directed["exit_code"] or directed["source_sha256"] != execution_hashes:
        raise ValueError("Directed verification does not identify the candidate")
    if git("status", "--porcelain", "--", "source", "configs", "scripts/landing", "scripts/rl_games", "tests"):
        raise ValueError("Commit the candidate execution source before freezing")
    identity(prior)
    bench.mkdir(parents=True, exist_ok=True)
    manifest_path = bench / "manifest.json"
    source = git("rev-parse", "HEAD").decode().strip()
    candidate = physics_candidate(source, execution_hashes, {**prior, **extra})
    superseded = archive_failed_first(manifest_path, candidate) if restart else None
    planned = schedule(prior, recovered=superseded is not None)
    if manifest_path.exists() and superseded is None:
        raise FileExistsError(manifest_path)
    save_json(manifest_path, dict(
        protocol=bench.name, baseline=BASE,
        source_commit=source, source_sha256=execution_hashes, physics_candidate_sha256=candidate,
        inherited_manifest_sha256=OLD_MANIFEST_SHA, inherited_ledger_sha256=OLD_LEDGER_SHA,
        inherited_attempt_cap=BUDGET["attempts"] if contact_v2 else 60,
        inherited_charges=charges, budget=budget, superseded=superseded,
        wave_sha256=digest(prior["waves"]), wave_registration_sha256=digest({
            k: prior[k] for k in ("profiles", "seeds", "waves", "sea_state")
        }),
        runtime_hashes=prior["runtime_hashes"], checkpoint_identity=prior["checkpoint_identity"],
        directed=dict(path=str(test_record.relative_to(ROOT)), sha256=sha256(test_record)),
        tolerance=prior["tolerance"], qualification_workers=planned, worker_order=list(planned),
        initialization=dict(raw_solves_per_worker=STARTUP_SOLVES, flush_added_solves=0,
                            public_reset_solves=0, dt_s=.01, policy_dt_s=.04, deadline_s=10.),
        comparisons=dict(
            native_pose="COM component error in metres and sign-equivalent shortest rotation angle in radians",
            native_twist="COM m/s and world rad/s vs adjacent solved native pose, episode-local",
            observation="componentwise absolute in encoded schema and causal source state",
            event_s="presence and elapsed episode seconds within the registered 0.01 s",
            pose="legacy reset point and sign-equivalent quaternion component error",
            twist="legacy native reset velocity in m/s and rad/s, t=0 boundary",
            reset_s="reset clock and packet timestamp tolerance, seconds",
            public_end_steps="legacy transition count difference",
        ),
        training=prior["training"], **extra,
    ))


def physics_candidate(commit, hashes, manifest):
    """Hash the physics, checker and config including worker code through its last solve."""
    from quadcopter_waypoint.landing_v2.checkpoint import digest

    runner_path = Path(__file__).relative_to(ROOT).as_posix()
    module = ast.parse(git("show", f"{commit}:{runner_path}"))
    runtime_names = {"verify_sync", "RecoveryLedger", "probe", "evaluate_slot", "worker_options", "worker"}
    if set(node.name for node in module.body if getattr(node, "name", None) in runtime_names) != runtime_names:
        raise ValueError("Candidate runtime definition is incomplete")
    executable = {}
    for node in module.body:
        if getattr(node, "name", None) in runtime_names:
            if node.name == "worker":
                # Kit's final application shutdown is outside physics and policy execution.
                scope, = [stmt for stmt in node.body if isinstance(stmt, ast.With)]
                guarded, = [stmt for stmt in scope.body if isinstance(stmt, ast.Try)]
                guarded.finalbody.clear()
            executable[node.name] = ast.dump(node)
    config = {k: manifest[k] for k in (
        "profiles", "seeds", "waves", "sea_state", "tolerance", "runtime_hashes", "checkpoint_identity"
    )}
    if "contact_audit_version" in manifest:
        config["contact_audit_version"] = manifest["contact_audit_version"]
    return digest(dict(
        runtime_files={key: sha for key, sha in hashes.items() if key != runner_path},
        runner_core=executable,
        registered_inputs=config,
    ))


def verify_truncated_first(output, previous, prior):
    """Reconstruct the fully recorded cold 0-degree slot from a torn final gzip member."""
    launch = read_json(output / "launch.json")
    planned = previous["qualification_workers"]["probe-01"]
    cold = planned[0]["slot"]
    events = list(lines(output / "events.jsonl"))
    spent = Counter(totals(events))
    counts = Counter(prior) + spent
    completion = read_json(output / "completion.json")
    initial, = [row for row in events if row["event"] == "initial" and row["slot"] == cold]
    end, = [row for row in events if row["event"] == "technical_end" and row["slot"] == cold]
    marker, = [row for row in events if row["event"] == "initialization"]
    native = [row for row in events if row["event"] == "physical"]
    if (not completion["run_completed"] or completion["source"] != previous["source_commit"]
            or completion["counts"] != dict(counts) or launch["prior"] != dict(prior)
            or launch["slots"] != planned or spent != {"attempts": 2, "technical": 2, "transitions": 10, "physical": 42}
            or [row["slot"] for row in events if row["event"] == "admit"] != [spec["slot"] for spec in planned]
            or [row["ordinal"] for row in native] != list(range(1, 43))
            or any(row["slot"] != cold for row in native[2:22])
            or [row["identity"] for row in events if row["event"] == "policy"] != [previous["checkpoint_identity"]]
            or read_json(output / "exit.json")["returncode"] != 0):
        raise ValueError("Truncated worker has no independently reconcilable cold fragment")
    verify_sync(marker["sync"], marker["sdk_time_s"], marker["sdk_steps"], marker["physical_samples"])
    decompressor = zlib.decompressobj(wbits=31)
    payload = decompressor.decompress((output / "samples.jsonl.gz").read_bytes())
    if decompressor.eof:
        raise ValueError("Expected a truncated audit member")
    rows = []
    for line in payload.splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            break
        if row["slot"] == cold:
            rows.append(row)
    if (len(rows) != 21 or [row["global_sample_id"] for row in rows] != list(range(2, 23))
            or end["physical_samples"] != 20 or end["transitions"] != 5):
        raise ValueError("Complete samples for the cold fragment are unavailable")
    residuals = {}
    for k, row in enumerate(rows):
        for key, value in check_sample(row, rows[k - 1] if k else None, previous["tolerance"],
                                       source=rows[max(0, k - 2)] if k else None).items():
            residuals[key] = max(residuals.get(key, 0.), value)
    if residuals != end["residuals"]:
        raise ValueError("Cold fragment competes with the saved live diagnostics")
    public = [row for row in events if row["event"] == "public" and row["slot"] == cold]
    if len(public) != 5 or any(
        vector_error(item["observation"], rows[k * 4]["observation"]) > previous["tolerance"]["observation"]
        or vector_error(item["returned_observation"], rows[(k + 1) * 4]["observation"]) > previous["tolerance"]["observation"]
        or vector_error(item["action"], rows[k * 4 + 1]["action"]) > previous["tolerance"]["observation"]
        for k, item in enumerate(public)
    ):
        raise ValueError("Cold fragment public actor evidence differs")
    record = dict(
        worker="probe-01", delta=dict(spent), physical_by_phase=dict(initialization=2, policy_step=40),
        completion=completion, errors=[], invalid_slots=[planned[1]["slot"]],
        artifact_sha256={file.name: sha256(file) for file in output.iterdir()
                         if file.is_file() and file.suffix != ".log"},
        initialization={k: marker[k] for k in ("sync", "sdk_time_s", "sdk_steps", "physical_samples")},
        artifact_failure="Kit terminated Python before finalizing the gzip write; warm 45-degree rows are incomplete",
    )
    return counts, {cold: dict(initial=initial, technical_end=end)}, {cold: rows}, record


def archive_failed_first(manifest_path, candidate):
    """Archive the torn first-worker audit before continuing on the same frozen physics candidate."""
    raw = RAW / "probe-01"
    if ((RAW / "superseded").exists() or not raw.is_dir()
            or any(p.is_dir() and p != raw for p in RAW.iterdir())):
        raise ValueError("The correction is available only before any follow-on launch")
    previous = read_json(manifest_path)
    inherited_manifest = inherited()
    if physics_candidate(previous["source_commit"], previous["source_sha256"], inherited_manifest) != candidate:
        raise ValueError("The truncated cold fragment belongs to a different physics candidate")
    launch = read_json(raw / "launch.json")
    if launch["manifest_sha256"] != sha256(manifest_path):
        raise ValueError("The first worker did not use the previous manifest")
    _, _, _, record = verify_truncated_first(raw, previous, Counter(PRIOR))
    archive = RAW / "superseded"
    archive.mkdir()
    (archive / "manifest.json").write_bytes(manifest_path.read_bytes())
    raw.rename(archive / "probe-01")
    return dict(attempt=record, manifest_sha256=sha256(archive / "manifest.json"))


def manifest_for_run(bench=BENCH, *, resume_export=False):
    """Combine immutable historical inputs with the recovery gate after checking candidate identity."""
    from quadcopter_waypoint.landing_v2.checkpoint import digest

    contact_v2 = bench == CONTACT_BENCH
    manifest_path = bench / "manifest.json"
    if contact_v2 and not manifest_path.is_file():
        raise ValueError("Contact v2 has no frozen registration with explicit budget authorization")
    registration = read_json(manifest_path)
    receipt = read_json(bench / EXPORT_RECEIPT) if resume_export else None
    execution = receipt if receipt is not None else registration
    prior = inherited()
    if (execution["source_sha256"] != source_hashes()
            or sha256(ROOT / execution["directed"]["path"]) != execution["directed"]["sha256"]
            or git("status", "--porcelain", "--", "source", "configs", "scripts/landing", "scripts/rl_games", "tests")):
        raise ValueError("Execution source or directed evidence changed after freeze")
    planned = schedule(prior, recovered=bool(registration["superseded"]))
    budget, charges = BUDGET, PRIOR
    if contact_v2:
        charges, history = continuation_inputs()
        authorization = ROOT / registration["authorization"]["path"]
        if (registration.get("contact_audit_version") != 2 or registration["superseded"]
                or registration["inherited_recovery"] != history
                or sha256(authorization) != registration["authorization"]["sha256"]):
            raise ValueError("Contact v2 authorization, archive, or schema changed")
        budget = authorized_budget(read_json(authorization), charges, planned)
    if (registration["protocol"] != bench.name or registration["qualification_workers"] != planned
            or registration["worker_order"] != list(planned)
            or registration["physics_candidate_sha256"] != physics_candidate(
                registration["source_commit"], registration["source_sha256"], {**prior, **registration}
            )
            or registration["wave_sha256"] != digest(prior["waves"])
            or registration["wave_registration_sha256"] != digest({
                k: prior[k] for k in ("profiles", "seeds", "waves", "sea_state")
            })
            or any(registration[key] != prior[key] for key in ("tolerance", "runtime_hashes", "checkpoint_identity"))
            or registration["budget"] != budget or registration["inherited_charges"] != charges):
        raise ValueError("Frozen recovery schedule differs")
    identity(prior)
    manifest = {**prior, **registration}
    if receipt is not None:
        from _formal_export_equivalence import verify_export_only

        verified = verify_export_only(ROOT, registration["source_commit"], receipt["source_commit"],
                                      registration["source_sha256"], receipt["source_sha256"])
        if receipt["manifest_sha256"] != sha256(manifest_path) or receipt["equivalence"] != verified:
            raise ValueError("Formal export continuation source or registration changed")
        manifest = with_formal_resume(manifest, receipt)
    return manifest


def with_formal_resume(manifest, receipt):
    """Retain the first worker and admit only the untouched suffix of the frozen formal slots."""
    workers = manifest["qualification_workers"]
    expected = workers["formal"]
    if (manifest.get("contact_audit_version") != 2 or FORMAL_RESUME in workers
            or receipt["first_slot"]["slot"] != expected[0]["slot"]
            or receipt["remaining_slots"] != expected[1:]):
        raise ValueError("Formal export continuation must reserve exactly the unadmitted suffix")
    return dict(manifest, worker_order=[*manifest["worker_order"], FORMAL_RESUME],
                qualification_workers={**workers, FORMAL_RESUME: expected[1:]},
                formal_export_resume=receipt)


def prepare_formal_resume(test_record):
    """Verify the completed official slot and freeze an export-only continuation without replaying it live."""
    from _formal_export_equivalence import verify_export_only
    from _formal_export_recovery import recover_export_failure

    manifest_path = CONTACT_BENCH / "manifest.json"
    destination = CONTACT_BENCH / EXPORT_RECEIPT
    original = {**inherited(), **read_json(manifest_path)}
    source = git("rev-parse", "HEAD").decode().strip()
    hashes = source_hashes()
    directed = read_json(test_record)
    if (directed["exit_code"] or directed["source_sha256"] != hashes
            or git("status", "--porcelain", "--", "source", "configs", "scripts/landing", "scripts/rl_games", "tests")):
        raise ValueError("Commit and test the export-only candidate before continuing")
    equivalence = verify_export_only(ROOT, original["source_commit"], source, original["source_sha256"], hashes)
    with (CONTACT_RAW / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if destination.exists() or (CONTACT_RAW / FORMAL_RESUME).exists():
            raise ValueError("Formal export continuation already exists")
        counts, settled, previews, runs = collected(CONTACT_RAW, original, replay=True, bench=CONTACT_BENCH,
                                                   before="formal")
        if (list(runs) != original["worker_order"][:-1] or any(run["errors"] for run in runs.values())
                or startup_checks(original, settled, previews)["status"] != "PASS"
                or anchors_check(original, settled, previews)["repeatability"] != "PASS"):
            raise ValueError("Formal export continuation requires the original passing qualification")
        first = CONTACT_RAW / "formal"
        launch = read_json(first / "launch.json")
        plan = original["qualification_workers"]["formal"]
        events = list(lines(first / "events.jsonl"))
        gate = {k: sha256(CONTACT_BENCH / k) for k in ("qualification.json", "anchors.json")}
        if launch["manifest_sha256"] != sha256(manifest_path) or launch["gate_sha256"] != gate:
            raise ValueError("Saved formal worker differs from the original registration")
        _, proof = recover_export_failure(first, plan, counts, original, events)
        reservation(counts + Counter(totals(events)), plan[1:], 1, original["budget"])
        save_json(destination, dict(
            source_commit=source, source_sha256=hashes, equivalence=equivalence,
            manifest_sha256=sha256(manifest_path), remaining_slots=plan[1:], first_slot=proof,
            directed=dict(path=str(test_record.relative_to(ROOT)), sha256=sha256(test_record)),
        ))


def verify_sync(sync, clock_s, index, native_ticks):
    """Verify the buffered USD synchronization leaves clocks, native states and solve count unchanged."""
    if (sync["before"] != sync["after"] or native_ticks != STARTUP_SOLVES
            or index != native_ticks or not math.isclose(clock_s, native_ticks * .01, abs_tol=1e-7)):
        raise ValueError(f"Unexpected pose, twist or clock change around USD flush: {sync}")


class RecoveryLedger(Ledger):
    """Connect existing bounded public accounting to the 100 Hz audit stream."""

    def __init__(self, stream, audit_stream, used, manifest, *, sample_check=check_sample):
        """Bind native accounting, causal history and the applicable sample qualification."""
        super().__init__(stream, used, manifest["budget"])
        self.audit_stream = audit_stream
        self.manifest = manifest
        self.sample_check = sample_check
        self.pairs = {}
        self.subscription = None
        self.recent = deque(maxlen=3)
        self.solved = 0
        self.resets = 0
        self.residuals = {}
        self.last_row = None

    def begin(self, spec):
        """Start one admitted fragment without carrying over prior native or packet history."""
        super().begin(spec)
        self.recent.clear()
        self.solved = self.resets = 0
        self.residuals = {}

    def audit(self, row):
        """Persist each raw row before performing the independent, live acceptance checks."""
        row.update(slot=self.active["slot"], native_worker_ordinal=self.native_ticks,
                   phase=self.phase, invoked=self.invoked,
                   returned=self.returned, total_native_physical=self.counts["physical"])
        self.audit_stream.write(json.dumps(row, allow_nan=False) + "\n")
        if self.manifest.get("contact_audit_version", 1) != row.get("contact_audit_version", 1):
            raise ValueError("Sample contact audit schema differs from the frozen registration")
        if row["global_sample_id"] != self.native_ticks:
            raise ValueError("Solving callback and SDK audit serial differ")
        reset = row["kind"] == "reset"
        if reset:
            if self.native_ticks - self.started_at != self.solved:
                raise ValueError("Reset added an actual solve")
            self.recent.clear()
            self.resets += 1
        source = None if reset else self.recent[-min(2, len(self.recent))]
        for key, value in self.sample_check(row, self.last_row, self.manifest["tolerance"], source=source).items():
            self.residuals[key] = max(self.residuals.get(key, 0.), value)
        self.recent.append(row)
        self.last_row = row
        self.solved += not reset

    def admit_episode(self, panel, profile, seed):
        """Enforce a fresh public reset, then reuse the frozen scenario fingerprint check."""
        if self.resets != 1 or self.solved or self.native_ticks != self.started_at:
            raise ValueError("Unexpected initial reset or native solve before policy entry")
        super().admit_episode(panel, profile, seed)

    def return_policy_step(self, task):
        """Require the raw callback and all four solved diagnostics before accepting a public step."""
        super().return_policy_step(task)
        if self.solved != 4 * self.returned:
            raise ValueError("Every raw solve must pass the audit exactly once")
        obs = task.obs_buf["policy"][0].tolist()
        if vector_error(obs, self.last_row["observation"]) > self.manifest["tolerance"]["observation"]:
            raise ValueError("Actual public observation differs from the saved solved or reset observation")


def probe(env, journal, spec, policy, *, profile_settings=None):
    """Exercise the frozen actor for the first 0.20 s using the registered profile settings."""
    import torch

    task = env.unwrapped
    profile, seed = spec["profile"], spec["seed"]
    if profile_settings is None:
        profile_settings = profile_options(journal.manifest, spec)
    task.set_profile(profile, [seed], **profile_settings)
    obs, _ = env.reset(seed=seed)
    journal.admit_episode(spec["slot"], profile, seed)
    with torch.no_grad():
        for index in range(STARTUP_STEPS):
            before = obs["policy"].clone()
            action = policy.action(before)
            if action.shape != (1, 4) or not torch.isfinite(action).all() or (action.abs() > 1).any():
                raise ValueError("Frozen startup actor violated the public action contract")
            journal.reserve_policy_step()
            obs, _, term, trunc, _ = env.step(action)
            journal.return_policy_step(task)
            journal.record("public", step=index, observation=before[0].tolist(),
                           action=action[0].tolist(), returned_observation=obs["policy"][0].tolist())
            if bool((term | trunc)[0]):
                raise ValueError("Startup episode ended before its qualification window settled")
            torch.testing.assert_close(
                obs["policy"][0], torch.tensor(journal.recent[-1]["observation"]),
                atol=journal.manifest["tolerance"]["observation"], rtol=0,
            )
    journal.record("technical_end", checks="PASS", residuals=journal.residuals, physical_samples=journal.solved,
                   transitions=journal.returned)


def evaluate_slot(env, journal, spec, policy, output, *, evaluator_policy=None, profile_settings=None):
    """Record one original evaluation with optional method dispatch and registered motion settings."""
    from quadcopter_waypoint.landing_v2.runner import evaluate

    destination = output / spec["slot"]
    if evaluator_policy is None:
        evaluator_policy = policy if spec["method"] == "u020" else "rules"
    if profile_settings is None:
        profile_settings = profile_options(journal.manifest, spec)
    result = evaluate(env, spec["profile"], evaluator_policy,
                      1, spec["seed"], destination, ledger=journal, panel=spec["slot"],
                      profile_options=profile_settings)
    trace = destination / "trace.jsonl.gz"
    with gzip.open(trace, "rt") as stream:
        metrics = episode_metrics([json.loads(line) for line in stream], journal.terminal)
    if (not result["run_completed"] or journal.solved != journal.returned * 4 or journal.resets != 2
            or journal.solved != journal.native_ticks - journal.started_at):
        raise ValueError("Episode terminal or native solve accounting differs")
    journal.record("terminal", row=journal.terminal, metrics=metrics, transitions=journal.returned,
                   residuals=journal.residuals,
                   physical_samples=journal.solved, trace=str(trace.relative_to(output)),
                   trace_sha256=sha256(trace))


def worker_options(parser):
    """Supply the immutable parent admission to the existing Isaac bootstrap parser."""
    parser.add_argument("--recovery-worker", required=True)
    parser.add_argument("--contact-v2", action="store_true")
    parser.add_argument("--resume-formal-export", action="store_true")


def verify_worker_admission(name, output, launch, manifest):
    """Recheck the claimed parent, exact prior ledger and formal gate before starting Kit."""
    order = manifest["worker_order"]
    binding = EXPORT_RECEIPT if name == FORMAL_RESUME else "manifest.json"
    if (name not in order or output != CONTACT_RAW / name or launch.get("parent_pid") != os.getppid()
            or launch.get("cwd") != str(ROOT)
            or launch.get("command", [])[2:] != sys.argv[1:]
            or launch["manifest_sha256"] != sha256(CONTACT_BENCH / binding)):
        raise ValueError("Contact v2 worker requires a canonical parent admission")
    position = order.index(name)
    counts, settled, previews, runs = collected(
        CONTACT_RAW, manifest, replay=False, bench=CONTACT_BENCH, before=name
    )
    slots = manifest["qualification_workers"]
    if (list(runs) != order[:position] or any(run["errors"] for run in runs.values())
            or launch["prior"] != dict(counts) or launch["slots"] != slots[name]):
        raise ValueError("Contact v2 worker inherited accounting or slot identity differs")
    remaining = [slot for worker_name in order[position:] for slot in slots[worker_name]]
    reservation(counts, remaining, len(order) - position, manifest["budget"])
    if name in ("anchors", "formal", FORMAL_RESUME) and startup_checks(manifest, settled, previews)["status"] != "PASS":
        raise ValueError("Contact v2 worker requires settled startup evidence")
    if name in ("formal", FORMAL_RESUME):
        anchors = anchors_check(manifest, settled, previews)
        gate = {k: sha256(CONTACT_BENCH / k) for k in ("qualification.json", "anchors.json")}
        if (anchors["baseline"] != "BASELINE_ESTABLISHED" or anchors["repeatability"] != "PASS"
                or launch["gate_sha256"] != gate):
            raise ValueError("Contact v2 formal worker requires the frozen passing anchors")
    if name == FORMAL_RESUME:
        first = slots["formal"][0]
        return {(first["profile"], first["seed"]): settled[first["slot"]]["initial"]["fingerprint"]}
    return {}


def worker():
    """Execute one admitted worker and retain fault evidence including invocations without returns."""
    parser = argparse.ArgumentParser(add_help=False)
    worker_options(parser)
    parser.add_argument("--output-dir", type=Path, required=True)
    raw, _ = parser.parse_known_args()
    output = raw.output_dir
    launch = read_json(output / "launch.json")
    manifest = manifest_for_run(CONTACT_BENCH if raw.contact_v2 else BENCH,
                                resume_export=raw.resume_formal_export)
    paired = verify_worker_admission(raw.recovery_worker, output, launch, manifest) if raw.contact_v2 else {}
    source = manifest.get("formal_export_resume", manifest)["source_commit"]
    result = dict(worker=raw.recovery_worker, run_completed=False, source=source)
    app = env = None
    with (output / "events.jsonl").open("x", buffering=1) as log, gzip.open(
        output / "samples.jsonl.gz", "xt", compresslevel=3
    ) as audit:
        journal = RecoveryLedger(log, audit, launch["prior"], manifest)
        journal.pairs.update(paired)
        try:
            def subscribe():
                """Count actual completed PhysX steps before the scene is constructed."""
                from omni.physx import get_physx_interface

                journal.subscription = get_physx_interface().subscribe_physics_on_step_events(
                    journal.on_physics, False, 0
                )

            args, app, env = bootstrap(worker_options, after_launch=subscribe)
            task = journal.task = env.unwrapped
            verify_sync(task.cold_start_sync, task.sim.current_time,
                        task.sim.current_time_step_index, journal.native_ticks)
            journal.record("initialization", sync=task.cold_start_sync, physical_samples=journal.native_ticks,
                           sdk_steps=task.sim.current_time_step_index, sdk_time_s=task.sim.current_time)
            expected, runtime = get_runtime(args, task, manifest)
            journal.record("runtime", details=json.loads(json.dumps(runtime, default=str)))
            spec = manifest["checkpoint"]
            policy, got = load_policy(spec["candidate"], expected, spec["actor_input_rms_sha256"])
            if got != manifest["checkpoint_identity"]:
                raise ValueError("Strict live checkpoint identity differs")
            journal.record("policy", identity=got)
            task.cold_start_audit = journal.audit
            task.envelope_diagnostics = True
            for slot in launch["slots"]:
                journal.begin(slot)
                if slot["kind"] == "technical":
                    probe(env, journal, slot, policy)
                else:
                    evaluate_slot(env, journal, slot, policy, output)
                journal.end()
            if policy_identity(policy) != got or task.sim.current_time_step_index != journal.native_ticks:
                raise ValueError("Policy identity or SDK physics count changed")
            journal.phase = "shutdown"
            before = journal.native_ticks
            env.close()
            env = None
            if before != journal.native_ticks or journal.reset_error:
                raise ValueError("Unexpected native solve during shutdown")
            journal.record("session_end", counts=dict(journal.counts))
            result.update(run_completed=True, counts=dict(journal.counts))
        except Exception as error:
            # An initialization failure still consumes the parent-reserved first attempt.
            if not journal.seen:
                journal.begin(launch["slots"][0])
            journal.record("technical_error", error=repr(error), traceback=traceback.format_exc())
            result["error"] = repr(error)
            traceback.print_exc()
        finally:
            if env is not None:
                env.close()
            # Kit may end the Python process directly. Finish the member before publishing completion.
            audit.close()
            journal.subscription = None
            save_json(output / "completion.json", result)
            if app is not None:
                app.close()


def reservation(counts, slots, workers, budget=BUDGET):
    """Check worst-case charges before launching the next Kit worker or the formal matrix."""
    projected = Counter(counts)
    for spec in slots:
        steps = spec.get("max_transitions", 250)
        projected.update({spec["kind"]: 1, "attempts": 1, "transitions": steps, "physical": 4 * steps})
    projected["physical"] += workers * STARTUP_SOLVES
    if any(projected[k] > limit for k, limit in budget.items()):
        raise ValueError(f"Insufficient cross-round budget: {dict(projected)}")
    return projected


def launch_worker(name, output, prior, slots, *, bench=BENCH, budget=BUDGET, contact_v2=False):
    """Reserve the schedule, publish launch evidence and wait for a single fresh Kit process."""
    reservation(prior, slots, 1, budget)
    output.mkdir()
    first = slots[0]
    command = [sys.executable, __file__, "--recovery-worker", name, "--headless", "--device", "cpu",
               "--num-envs", "1", "--profile", H090, "--seed", str(first["seed"]), "--output-dir", str(output)]
    formal = name in ("formal", FORMAL_RESUME)
    binding = EXPORT_RECEIPT if name == FORMAL_RESUME else "manifest.json"
    gate = {k: sha256(bench / k) for k in ("qualification.json", "anchors.json")} if formal else {}
    context = {}
    if contact_v2:
        command.append("--contact-v2")
        context["parent_pid"] = os.getpid()
    if name == FORMAL_RESUME:
        command.append("--resume-formal-export")
    save_json(output / "launch.json", dict(command=command, cwd=str(ROOT), slots=slots, prior=dict(prior),
                                           manifest_sha256=sha256(bench / binding), gate_sha256=gate,
                                           **context))
    with (output / "kit.log").open("x") as log:
        try:
            process = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            exit_status = dict(returncode=process.returncode)
        except OSError as error:
            exit_status = dict(returncode=None, error=str(error))
    save_json(output / "exit.json", exit_status)
    print(f"{name}: {read_json(output / 'completion.json') if (output / 'completion.json').is_file() else exit_status}",
          flush=True)


def trace_rows(output, terminal):
    """Recompute the terminal metrics from the archived original runner trace."""
    trace = output / terminal["trace"]
    if sha256(trace) != terminal["trace_sha256"]:
        raise ValueError(f"Changed original runner trace {trace}")
    return list(lines(trace))


def evidence(name, output, planned, prior, manifest, *, replay, manifest_path=BENCH / "manifest.json",
             sample_check=check_sample):
    """Reconcile a worker's admission, raw solves, public transitions and matching sample checks."""
    launch = read_json(output / "launch.json")
    if (launch["slots"] != planned or launch["prior"] != dict(prior)
            or launch["manifest_sha256"] != sha256(manifest_path)):
        raise ValueError(f"{name}: launch differs from the frozen schedule or incoming budget")
    events = list(lines(output / "events.jsonl")) if any(
        (output / file).exists() for file in ("events.jsonl", "events.jsonl.gz")
    ) else []
    spent = Counter(totals(events))
    admitted = [event["slot"] for event in events if event["event"] == "admit"]
    # Charge a process that crashes before writing its first admission.
    if not admitted:
        spent.update((planned[0]["kind"], "attempts"))
    counts = Counter(prior) + spent
    by_phase = Counter(event["phase"] for event in events if event["event"] == "physical")
    raw_count = sum(by_phase.values())
    completion_file = output / "completion.json"
    completion = read_json(completion_file) if completion_file.exists() else {}
    errors = [event["error"] for event in events if event["event"] == "technical_error"]
    native = [event for event in events if event["event"] == "physical"]
    markers = [event for event in events if event["event"] == "initialization"]
    expected = [slot["slot"] for slot in planned]
    settled = {}
    previews = {}
    exit_path = output / "exit.json"
    exit_status = read_json(exit_path) if exit_path.exists() else {}
    hashes = {file.name: sha256(file) for file in output.iterdir()
              if file.is_file() and file.suffix != ".log"}
    recorded = dict(worker=name, delta=dict(spent), physical_by_phase=dict(by_phase),
                    completion=completion, artifact_sha256=hashes)
    if manifest.get("contact_audit_version") == 2:
        recorded["returned"] = sum(row["event"] == "return" for row in events)
    resume = manifest.get("formal_export_resume")
    if name == "formal" and resume:
        from _formal_export_recovery import recover_export_failure

        terminal, proof = recover_export_failure(output, planned, prior, manifest, events)
        if proof != resume["first_slot"]:
            raise ValueError("Recovered terminal export evidence differs from the continuation receipt")
        slot = terminal["slot"]
        initial, = [row for row in events if row["event"] == "initial"]
        front = [row for row in lines(output / "samples.jsonl.gz")
                 if row["episode_id"] == 1 and row["episode_sample_id"] <= 20]
        recorded.update(errors=[], recovered_export=proof)
        return counts, {slot: {"initial": initial, "terminal": terminal}}, {slot: front}, recorded
    if (not completion.get("run_completed") or not exit_path.exists()
            or exit_status.get("returncode") != 0 or errors):
        recorded["errors"] = errors or [exit_status.get("error", "No valid worker completion")]
        if (output / "samples.jsonl.gz").is_file():
            try:
                for row in lines(output / "samples.jsonl.gz"):
                    if row["episode_sample_id"] <= 20 and row.get("reset_kind") != "automatic":
                        previews.setdefault(row["slot"], []).append(row)
            except (EOFError, ValueError):
                recorded["errors"].append("Audit stream ended with an incomplete row")
        recorded["finished_before_error"] = [e["slot"] for e in events
                                              if e["event"] in ("technical_end", "terminal")]
        return counts, settled, previews, recorded
    expected_source = resume["source_commit"] if name == FORMAL_RESUME else manifest["source_commit"]
    if (completion["source"] != expected_source or completion["counts"] != dict(counts)
            or admitted != expected or any(counts[k] > limit for k, limit in manifest["budget"].items())
            or raw_count != STARTUP_SOLVES + 4 * spent["transitions"]
            or dict(by_phase) != {"initialization": STARTUP_SOLVES, "policy_step": raw_count - STARTUP_SOLVES}
            or any(p["ordinal"] != i or abs(p["dt_s"] - .01) > 1e-7 for i, p in enumerate(native, 1))
            or sum(e["event"] == "return" for e in events) != spent["transitions"]
            or events[-1]["event"] != "session_end"):
        raise ValueError(f"{name}: completed worker accounting differs")
    marker, = markers
    verify_sync(marker["sync"], marker["sdk_time_s"], marker["sdk_steps"], marker["physical_samples"])
    recorded["initialization"] = {k: marker[k] for k in ("sync", "sdk_time_s", "sdk_steps", "physical_samples")}
    policies = [event["identity"] for event in events if event["event"] == "policy"]
    if policies != [manifest["checkpoint_identity"]]:
        raise ValueError(f"{name}: strict live identity evidence differs")
    grouped = {slot: {} for slot in expected}
    for event in events:
        key = event["event"]
        slot = event.get("slot")
        if key in {"initial", "technical_end", "terminal"}:
            if key in grouped[slot]:
                raise ValueError(f"{name}: repeated evidence {slot} {key}")
            grouped[slot][key] = event
    callback_cursor = STARTUP_SOLVES
    recent = deque(maxlen=3)
    physics_seen = Counter()
    resets_seen = Counter()
    residuals = {slot: {} for slot in expected}
    previous = None
    for row in lines(output / "samples.jsonl.gz"):
        slot = row["slot"]
        if slot not in grouped:
            raise ValueError(f"{name}: audit row for an unregistered slot {slot}")
        if row.get("contact_audit_version", 1) != manifest.get("contact_audit_version", 1):
            raise ValueError(f"{name}: audit row contact schema differs from the registration")
        reset = row["kind"] == "reset"
        if reset:
            recent.clear()
            resets_seen[slot] += 1
        else:
            callback_cursor += 1
            physics_seen[slot] += 1
            if native[callback_cursor - 1]["slot"] != slot:
                raise ValueError(f"{name}: native solve assigned to the wrong slot")
        if row["global_sample_id"] != callback_cursor or row["native_worker_ordinal"] != callback_cursor:
            raise ValueError(f"{name}: native sample sequence differs")
        if replay:
            values = sample_check(row, previous, manifest["tolerance"],
                                  source=None if reset else recent[-min(2, len(recent))])
            for key, value in values.items():
                residuals[slot][key] = max(residuals[slot].get(key, 0.), value)
        recent.append(row)
        previous = row
        if resets_seen[slot] == 1 and row["episode_sample_id"] <= 20:
            previews.setdefault(slot, []).append(row)
    if callback_cursor != raw_count:
        raise ValueError(f"{name}: audit stream omitted native solves")
    for slot in expected:
        attempt = grouped[slot]
        terminal = attempt.get("terminal")
        end = terminal or attempt["technical_end"]
        if (resets_seen[slot] != (2 if terminal else 1)
                or end["physical_samples"] != physics_seen[slot] or end["transitions"] * 4 != physics_seen[slot]
                or len(previews[slot]) != min(20, physics_seen[slot]) + 1
                or (replay and residuals[slot] != end["residuals"])):
            raise ValueError(f"{name}: per-slot reconciliation differs for {slot}")
        if terminal and replay and episode_metrics(trace_rows(output, terminal), terminal["row"]) != terminal["metrics"]:
            raise ValueError(f"{name}: original terminal metrics changed for {slot}")
        settled[slot] = attempt
    recorded["errors"] = []
    return counts, settled, previews, recorded


def startup_checks(manifest, settled, previews):
    """Compare every cold/warm start in its own episode time while keeping recorded absolute times."""
    probes = [slot for name, slots in schedule(manifest).items()
              if name.startswith("probe-") for slot in slots]
    comparisons = {}
    for spec in probes:
        if spec["role"] == "cold" or spec["slot"] not in settled:
            continue
        key = f"technical/{spec['profile']}/{spec['seed']}/cold"
        if key in settled:
            pair = [key, spec["slot"]]
            errors = compare_startup(*(previews[s] for s in pair), manifest["tolerance"])
            fingerprints = [settled[slot]["initial"]["fingerprint"] for slot in pair]
            if len(set(fingerprints)) != 1:
                errors.append("Frozen reset/profile fingerprints differ")
            comparisons[spec["slot"]] = dict(slots=pair, errors=errors)
    complete = all(slot["slot"] in settled for slot in probes) and len(comparisons) == 6
    return dict(status="PASS" if complete and not any(x["errors"] for x in comparisons.values())
                else "FAIL" if complete else "INCOMPLETE", comparisons=comparisons,
                probes={slot["slot"]: settled[slot["slot"]]["technical_end"]["residuals"]
                        for slot in probes if slot["slot"] in settled})


def anchors_check(manifest, settled, previews):
    """Establish eight clean anchors and test two repeats against the new evidence."""
    clean, repeats = {}, {}
    for spec in manifest["anchor_slots"]:
        slot = spec["slot"]
        if slot in settled:
            entry = settled[slot]
            terminal = entry["terminal"]
            old = manifest["anchor_expected"][slot]
            delta = {k: dict(old=v, new=terminal["metrics"]["events_s"][k])
                     for k, v in old["events_s"].items()
                     if v != terminal["metrics"]["events_s"][k]}
            clean[slot] = dict(status="BASELINE_ESTABLISHED", terminal=terminal["row"]["reason"],
                               history_terminal=old["row"]["reason"], event_differences_s=delta,
                               history_outside_tolerance=anchor_errors(dict(terminal, initial=entry["initial"]),
                                                                       old, manifest["tolerance"]))
    for name in ("repeat-h090", "repeat-tilt5"):
        repeat, = manifest["qualification_workers"][name]
        new = repeat["slot"]
        base = slot_of("anchor", repeat["profile"], repeat["seed"], repeat["method"])["slot"]
        if new not in settled or base not in settled:
            continue
        a, b = [settled[slot]["terminal"] for slot in (base, new)]
        keys = ("success", "reason", "terminated", "truncated", "first_contact_seen")
        expected = dict(row={k: a["row"][k] for k in keys}, events_s=a["metrics"]["events_s"],
                        initial=settled[base]["initial"], transitions=a["transitions"])
        errors = anchor_errors(dict(b, initial=settled[new]["initial"]), expected, manifest["tolerance"])
        errors += compare_startup(previews[base], previews[new], manifest["tolerance"])
        repeats[new] = dict(base=base, status="FAIL" if errors else "PASS", errors=errors)
    return dict(baseline="BASELINE_ESTABLISHED" if len(clean) == 8 else "INCOMPLETE",
                repeatability=("PASS" if all(x["status"] == "PASS" for x in repeats.values()) else "FAIL")
                if len(repeats) == 2 else "INCOMPLETE", anchors=clean, repeats=repeats)


def collected(output, manifest, *, replay, bench=BENCH, before=None):
    """Recover the durable cross-round budget and evidence in actual worker order."""
    prior, settled, previews, runs = Counter(manifest["inherited_charges"]), {}, {}, {}
    if manifest.get("superseded"):
        archive = output / "superseded"
        spec = manifest["superseded"]
        if sha256(archive / "manifest.json") != spec["manifest_sha256"]:
            raise ValueError("Superseded candidate manifest differs")
        previous = read_json(archive / "manifest.json")
        if physics_candidate(previous["source_commit"], previous["source_sha256"], inherited()) != manifest["physics_candidate_sha256"]:
            raise ValueError("Archived worker did not run the final physics candidate")
        prior, settled, previews, record = verify_truncated_first(archive / "probe-01", previous, prior)
        if record != spec["attempt"]:
            raise ValueError("Superseded attempt evidence differs")
        runs["superseded-probe-01"] = record
    for name in manifest["worker_order"]:
        if name == before:
            break
        slots = manifest["qualification_workers"][name]
        directory = output / name
        if not (directory / "launch.json").exists():
            continue
        registration = EXPORT_RECEIPT if name == FORMAL_RESUME else "manifest.json"
        prior, worker_slots, front, recorded = evidence(
            name, directory, slots, prior, manifest, replay=replay, manifest_path=bench / registration
        )
        settled.update(worker_slots)
        previews.update(front)
        runs[name] = recorded
    return prior, settled, previews, runs


def plot_startup(manifest, previews, destination):
    """Plot native target error and its causal observation for each cold and warm realization."""
    import matplotlib.pyplot as plt

    probes = [slot for specs in schedule(manifest).values()
              for slot in specs if slot["kind"] == "technical" and slot["role"] == "cold"]
    fig, axes = plt.subplots(3, len(probes), figsize=(14, 7), squeeze=False)
    for i, spec in enumerate(probes):
        cold = spec["slot"]
        for key, color, label in ((cold, "#265f90", "Cold"),
                                  (cold.rsplit("/", 1)[0] + "/warm", "#bb6950", "Cross-profile warm")):
            rows = previews.get(key, [])
            if not rows:
                continue
            t = [row["episode_time_s"] for row in rows]
            error = [math.dist(row["deck_pose_xyzw"][:3], row["target_pose_xyzw"][:3]) for row in rows]
            lag = [row["task_time_s"] - row["consumed"]["sample_time_s"] for row in rows]
            axes[0, i].plot(t, error, color=color, label=label, lw=1.5)
            axes[1, i].plot(t, [row["observation"][3] for row in rows], color=color, lw=1.5)
            axes[2, i].plot(t, lag, color=color, lw=1.5)
        axes[0, i].set_title(spec["profile"].replace("combined_centered_", "").replace("sea_deck_", ""))
        axes[2, i].set_xlabel("Episode time (s)")
        for ax in axes[:, i]:
            ax.grid(alpha=.22)
    for ax, name in zip(axes[:, 0], ("Native COM target error (m)", "Observed deck-frame uₓ (m/s)", "Packet age (s)"), strict=True):
        ax.set_ylabel(name)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="outside upper center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .94))
    fig.savefig(destination, dpi=160)
    plt.close(fig)


def report(output, destination, manifest, *, replay, bench=BENCH):
    """Write self-contained evidence, stage outcomes and pairing from saved runs without physics."""
    counts, settled, previews, runs = collected(output, manifest, replay=replay, bench=bench)
    qualification = startup_checks(manifest, settled, previews)
    qualification["workers"] = {k: v for k, v in runs.items() if "probe-" in k}
    qualification["physics_candidate_sha256"] = manifest["physics_candidate_sha256"]
    qualification["source_sha256"] = manifest["source_sha256"]
    anchors = anchors_check(manifest, settled, previews)
    cells = summarize_cells(manifest, settled)
    formal = ("COMPLETE" if all(cell["matched_pairs"] == 8 for cell in cells.values()) else
              "INCOMPLETE" if "formal" in runs else "NOT_RUN")
    errors = {name: run["errors"] for name, run in runs.items()
              if run["errors"] and not name.startswith("superseded-")}
    if qualification["status"] == "FAIL":
        errors["cold_warm_comparison"] = [e for pair in qualification["comparisons"].values() for e in pair["errors"]]
    if anchors["repeatability"] == "FAIL":
        errors["anchor_repeatability"] = [e for item in anchors["repeats"].values() for e in item["errors"]]
    complete = (qualification["status"] == "PASS" and anchors["repeatability"] == "PASS"
                and anchors["baseline"] == "BASELINE_ESTABLISHED" and formal == "COMPLETE" and not errors)
    inherited_recovery = manifest.get("inherited_recovery")
    history = Counter(inherited_recovery["physics_by_phase"]) if inherited_recovery else Counter(
        initialization=2, policy_step=732
    )
    phases = history + sum((Counter(run["physical_by_phase"]) for run in runs.values()), Counter())
    budget, prior = manifest["budget"], manifest["inherited_charges"]
    result = dict(
        GOAL_STATUS="COMPLETE" if complete else "BLOCKED_QUALIFICATION" if errors else "INCOMPLETE",
        COLD_START_QUALIFICATION=qualification["status"], ANCHOR_BASELINE=anchors["baseline"],
        ANCHOR_REPEATABILITY=anchors["repeatability"], FROZEN_POLICY_DIAGNOSTIC=formal,
        SCENARIO_EVIDENCE="ENGINEERING_SURROGATE_ONLY", REAL_SEA_SCENARIO_QUALIFICATION="BLOCKED_MODEL_DATA",
        REAL_REPLAY="BLOCKED_DATA", PX4_CLOSED_LOOP="NOT_RUN", ENGINEERING_VALUE="UNRESOLVED",
        FINAL_METHOD="NOT_COMPLETE", source=manifest["source_commit"], budget_limits=budget,
        current_round={k: counts[k] - prior.get(k, 0) for k in budget},
        cross_round={k: counts[k] for k in budget}, physics_by_phase=dict(phases),
        technical_errors=errors, runs=runs, cells=cells,
    )
    if inherited_recovery:
        returned = sum(run["returned"] for run in runs.values())
        result["inherited_recovery"] = inherited_recovery
        result["current_round"]["returned"] = returned
        result["cross_round"]["returned"] = returned + inherited_recovery["returned"]
        qualification["contact_audit_version"] = manifest["contact_audit_version"]
    destination.mkdir(exist_ok=True, parents=True)
    save_json(destination / "qualification.json", qualification)
    save_json(destination / "anchors.json", anchors)
    for name in set(runs) & {"formal", FORMAL_RESUME}:
        gate = read_json(output / name / "launch.json")["gate_sha256"]
        if gate != {k: sha256(destination / k) for k in ("qualification.json", "anchors.json")}:
            raise ValueError("Formal launch did not bind the rebuilt qualification and anchor gate")
    if manifest.get("formal_export_resume"):
        result["formal_export_resume"] = manifest["formal_export_resume"]
    save_json(destination / "summary.json", result)
    plot_startup(manifest, previews, destination / "startup.png")
    plot_cells(cells, destination / "diagnostic.png")
    return result


def run(manifest, *, contact_v2=False):
    """Resume the canonical append-only schedule and open the formal gate only after clean repeats."""
    bench, raw = (CONTACT_BENCH, CONTACT_RAW) if contact_v2 else (BENCH, RAW)
    raw.mkdir(exist_ok=True, parents=True)
    with (raw / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        counts, settled, previews, runs = collected(raw, manifest, replay=False, bench=bench)
        try:
            if contact_v2:
                pending = [manifest["qualification_workers"][name] for name in manifest["worker_order"]
                           if name not in runs]
                reservation(counts, [slot for group in pending for slot in group], len(pending), manifest["budget"])
            for name in manifest["worker_order"]:
                slots = manifest["qualification_workers"][name]
                if name == "anchors" and startup_checks(manifest, settled, previews)["status"] != "PASS":
                    raise ValueError("The final candidate has no completed passing cold/warm qualification")
                if name in ("formal", FORMAL_RESUME):
                    anchors = anchors_check(manifest, settled, previews)
                    if (startup_checks(manifest, settled, previews)["status"] != "PASS"
                            or anchors["baseline"] != "BASELINE_ESTABLISHED" or anchors["repeatability"] != "PASS"):
                        raise ValueError("Formal matrix needs qualification, anchors and independent repeats")
                    # Persist the gate artifacts before launching the paired evaluation.
                    report(raw, bench, manifest, replay=True, bench=bench)
                if name not in runs:
                    launch_worker(name, raw / name, counts, slots, bench=bench, budget=manifest["budget"],
                                  contact_v2=contact_v2)
                    registration = EXPORT_RECEIPT if name == FORMAL_RESUME else "manifest.json"
                    counts, worker_slots, front, run_record = evidence(
                        name, raw / name, slots, counts, manifest,
                        replay=False, manifest_path=bench / registration
                    )
                    settled.update(worker_slots)
                    previews.update(front)
                    runs[name] = run_record
                if runs[name]["errors"]:
                    raise ValueError(f"{name}: {runs[name]['errors']}")
        finally:
            result = report(raw, bench, manifest, replay=contact_v2, bench=bench)
    if result["GOAL_STATUS"] != "COMPLETE":
        raise ValueError("Recovery schedule is incomplete")


def main():
    """Dispatch an offline freeze, bounded live continuation, or full offline reconstruction."""
    if "--recovery-worker" in sys.argv:
        worker()
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contact-v2", action="store_true")
    parser.add_argument("--resume-formal-export", action="store_true")
    commands = parser.add_subparsers(dest="command", required=True)
    freeze_command = commands.add_parser("freeze")
    freeze_command.add_argument("--directed", type=Path, required=True)
    freeze_command.add_argument("--recover-truncated-audit", action="store_true")
    freeze_command.add_argument("--authorization", type=Path)
    repair = commands.add_parser("prepare-formal-resume")
    repair.add_argument("--directed", type=Path, required=True)
    commands.add_parser("run")
    rebuild = commands.add_parser("rebuild")
    rebuild.add_argument("--output-dir", type=Path, required=True)
    rebuild.add_argument("--report-dir", type=Path, required=True)
    args = parser.parse_args()
    if (args.resume_formal_export or args.command == "prepare-formal-resume") and not args.contact_v2:
        parser.error("Formal export continuation requires --contact-v2")
    bench = CONTACT_BENCH if args.contact_v2 else BENCH
    if args.command == "freeze":
        freeze(args.directed.resolve(), args.recover_truncated_audit, contact_v2=args.contact_v2,
               authorization=args.authorization.resolve() if args.authorization else None)
    elif args.command == "prepare-formal-resume":
        prepare_formal_resume(args.directed.resolve())
    elif args.command == "run":
        run(manifest_for_run(bench, resume_export=args.resume_formal_export), contact_v2=args.contact_v2)
    else:
        manifest = {**inherited(), **read_json(bench / "manifest.json")}
        if args.resume_formal_export:
            manifest = with_formal_resume(manifest, read_json(bench / EXPORT_RECEIPT))
        report(args.output_dir, args.report_dir, manifest, replay=True, bench=bench)


if __name__ == "__main__":
    main()
