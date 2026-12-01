"""Own candidate changes, cumulative budgets, and evidence-based acceptance."""

import logging
import os
from pathlib import Path
import subprocess
import tempfile
import time

from .backend import NativeBackend
from .contracts import Contract, digest, freeze_verification, identifier, verify_verification
from .goal_continuation import configured_request
from .phase_admission import (
    authorize_dispatch, authorize_resume, ensure_dispatch_window, job_id_for_request, live_phase_child,
    _check_foreground, _legacy_foreground,
)
from .preflight import inspect_raw_contract
from .state import (
    Blocked, Busy, Cancelled, Interrupted, IsolationBlocked, append_event,
    group_is_live, read_json, run_process, signal_supervisor, write_json, file_lock,
)


_ACTIVE = {"PLANNING", "EXECUTING", "VERIFYING", "REVIEWING", "REVISE"}
_TERMINAL = {"ACCEPTED", "REPLAN", "BLOCKED", "BLOCKED_ISOLATION", "CANCELLED"}
_LOG = logging.getLogger(__name__)


def _audit_committed(path, event, **data):
    """Log a secondary audit failure without reversing a committed job transition."""
    try:
        append_event(path, event, **data)
    except OSError as exc:
        _LOG.warning("Could not append job audit event %s to %s: %s", event, path, exc)


def git(cwd, *args, deadline=None, binary=False):
    """Run controller-owned Git with isolated configuration and no shell."""
    timeout = 15 if deadline is None else min(15, deadline - time.time())
    if timeout <= 0:
        raise Blocked("Job wall deadline expired")
    environment = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    environment.update({
        "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull, "GIT_TERMINAL_PROMPT": "0",
        "GIT_AUTHOR_NAME": "Dual AI Controller", "GIT_AUTHOR_EMAIL": "dual-ai@localhost",
        "GIT_COMMITTER_NAME": "Dual AI Controller", "GIT_COMMITTER_EMAIL": "dual-ai@localhost",
    })
    try:
        result = subprocess.run(
            ("git", "-c", f"core.hooksPath={os.devnull}", "-c", "commit.gpgsign=false",
             "-c", "protocol.file.allow=always",
             "-C", str(cwd), *args),
            env=environment, stdin=subprocess.DEVNULL, capture_output=True, check=True,
            timeout=timeout,
        )
    except subprocess.CalledProcessError as exc:
        message = exc.stderr.decode(errors="replace").strip()
        raise Blocked(f"Git {args[0]} failed: {message}") from exc
    except subprocess.TimeoutExpired as exc:
        raise Blocked(f"Git {args[0]} exceeded its allotted time") from exc
    return result.stdout if binary else os.fsdecode(result.stdout).strip()


def cancel_record(path):
    """Read durable cancel responses and any active cancellation intent."""
    try:
        return read_json(path)
    except FileNotFoundError:
        return {}


class _Job:
    """Keep one job's durable records and transient operation callbacks together."""

    def __init__(self, directory, poll=None, stop=None):
        """Open the existing job state and its controller-owned paths."""
        self.directory = directory
        self.status_path = directory / "status.json"
        self.contract_path = directory / "contract.json"
        self.cancel_path = directory / "cancel.json"
        self.candidate = directory / "candidate"
        self.metadata = directory / "git"
        self.snapshot = directory / "snapshot"
        self.data = read_json(self.status_path)
        self.poll = poll
        self.stop = stop
        self.contract = None
        self.verification_manifest = None

    def public_status(self):
        """Return the observable status without internal request replay records."""
        return {
            **{key: value for key, value in self.data.items() if key != "_operations"},
            "cancel_requested": "requested_at" in cancel_record(self.cancel_path),
        }

    def replay(self, operation):
        """Return a state-changing request's original response if it committed earlier."""
        if operation is None:
            return None
        request_id, fingerprint = operation
        prior = self.data.get("_operations", {}).get(request_id)
        if prior and prior["fingerprint"] != fingerprint:
            raise ValueError("Request ID was already used for different content")
        return prior["status"] if prior else None

    def save(self, event, *, operation=None, **changes):
        """Persist the next state and append its transition to the audit log."""
        self.data.update(changes, updated_at=time.time())
        if operation is not None:
            request_id, fingerprint = operation
            self.data.setdefault("_operations", {})[request_id] = {
                "fingerprint": fingerprint, "status": self.public_status(),
            }
        write_json(self.status_path, self.data)
        if event:
            _audit_committed(self.directory / "events.jsonl", event, **changes)

    def verify_contract(self):
        """Check the normalized frozen contract against the original submission digest."""
        try:
            value = read_json(self.contract_path)
            if digest(value) != self.data["contract_digest"]:
                raise ValueError(" digest differs from the original submission")
            self.contract = Contract.from_dict(value)
            self.verification_manifest = verify_verification(
                self.directory, self.data["verification_manifest_digest"], self.contract,
            )
        except (OSError, ValueError, KeyError) as exc:
            raise Blocked(f"Frozen contract integrity check failed: {exc}") from exc

    def tick(self):
        """Service the mailbox and evaluate cancellation and deadlines."""
        if self.poll is not None:
            self.poll()
        if "requested_at" in cancel_record(self.cancel_path):
            raise Cancelled("Cancellation requested")
        if self.stop is not None and self.stop():
            raise Interrupted("Mailbox service stop requested")
        if time.time() >= self.data["deadline"]:
            raise Blocked("Job wall deadline expired")

    def register(self, identity):
        """Record subprocess identity durably before the supervisor can release its child."""
        self.save("child_started" if identity else "child_exited", active_child=identity)

    def run_argv(self, argv, cwd, directory, *, stdin=None):
        """Run one supervised subprocess under the same job-wide limits."""
        self.tick()
        return run_process(
            argv, cwd, directory, self.register, self.tick, self.data["deadline"], stdin=stdin,
        )

    def git(self, cwd, *args, binary=False):
        """Apply the job deadline to a controller-owned repository operation."""
        self.tick()
        return git(cwd, *args, deadline=self.data["deadline"], binary=binary)

    def ensure_candidate(self):
        """Create or safely restore the isolated checkout at the recorded candidate."""
        base = self.contract.base_sha
        if self.data["candidate_commit"] is None:
            # A previous crash can leave a partial clone. Preserve it outside model scope.
            for directory in (self.candidate, self.metadata):
                if directory.exists() or directory.is_symlink():
                    backup = Path(tempfile.mkdtemp(prefix="interrupted-", dir=self.directory))
                    directory.rename(backup / directory.name)
            object_format = "sha1" if len(base) == 40 else "sha256"
            self.git(self.directory, "init", "--quiet", "--template=",
                     f"--object-format={object_format}", "--separate-git-dir",
                     str(self.metadata), str(self.candidate))
            self.git(self.candidate, "fetch", "--no-tags", "--no-recurse-submodules",
                     "--depth=1", "--", str(self.contract.repository), base)
            self.git(self.candidate, "checkout", "--quiet", "--detach", base)
            tree = self.git(self.candidate, "rev-parse", "HEAD^{tree}")
            self.save("candidate_created", candidate_commit=base, candidate_tree=tree)
        else:
            self.assert_git_location()
            self.git(self.candidate, "checkout", "--quiet", "--detach", "--force",
                     self.data["candidate_commit"])
            self.git(self.candidate, "clean", "-ffdx")
        self.snapshot.mkdir(exist_ok=True)

    def assert_git_location(self):
        """Detect any attempt to move or redirect the controller's Git metadata."""
        marker = self.candidate / ".git"
        expected = os.fsencode(f"gitdir: {self.metadata}\n")
        if (
            self.candidate.is_symlink() or self.metadata.is_symlink()
            or marker.is_symlink() or not marker.is_file() or marker.stat().st_size != len(expected)
            or marker.read_bytes() != expected
        ):
            raise Blocked("Candidate Git metadata location changed")

    def record_candidate(self):
        """Record a valid tree, or return False for a bounded bytecode-only correction."""
        self.assert_git_location()
        previous = self.data["candidate_commit"]
        if self.git(self.candidate, "rev-parse", "HEAD") != previous:
            raise Blocked("Worker changed the controller-owned candidate HEAD")
        self.git(self.candidate, "add", "--all", "--force", "--", ".")
        changes = self.git(
            self.candidate, "diff", "--cached", "--raw", "--no-abbrev", "--no-renames",
            "-z", self.contract.base_sha, "--", binary=True,
        )
        fields = changes.split(b"\0")
        if fields.pop() != b"" or len(fields) % 2:
            raise Blocked("Could not decode cumulative candidate changes")
        paths = []
        generated = []
        for details, raw_path in zip(fields[::2], fields[1::2]):
            path = os.fsdecode(raw_path)
            paths.append(path)
            if not self.contract.allows(path):
                if (self.data.get("handoff", {}).get("goal_id") and details.split()[-1] == b"A"
                        and details.split()[1] == b"100644" and "__pycache__" in Path(path).parts
                        and path.endswith(".pyc")):
                    generated.append(path)
                    continue
                raise Blocked(f"Candidate changed disallowed path {path!r}")
            if details.split()[1] not in {b"000000", b"100644", b"100755"}:
                raise Blocked(f"Candidate introduced an unsupported Git entry at {path!r}")
        if generated:
            detail = "Remove newly generated bytecode from the candidate: " + ", ".join(generated)
            if (self.data["attempts"] >= self.contract.max_attempts
                    or self.data["model_calls"] + 2 > self.contract.max_model_calls):
                raise Blocked(detail + " (software revision budget exhausted)")
            # The unaccepted tree stays in the worker checkout; no off-scope blob is committed.
            self.save("generated_bytecode_revision", state="REVISE", next_stage="worker",
                      review={"decision": "REVISE", "feedback": detail})
            return False
        tree = self.git(self.candidate, "write-tree")
        commit = previous
        if tree != self.data["candidate_tree"]:
            commit = self.git(self.candidate, "commit-tree", tree, "-p", previous,
                              "-m", f"Dual AI job {self.data['job_id']} attempt {self.data['attempts']}")
        # Record the immutable commit first. A resume can repair a lagging checkout.
        self.save("candidate_recorded", candidate_commit=commit, candidate_tree=tree,
                  changed_paths=paths, next_stage="verify")
        if commit != previous:
            self.git(self.candidate, "update-ref", "--no-deref", "HEAD", commit, previous)
        return True

    def verification_snapshot(self):
        """Create a fresh checkout bound to the exact controller commit and tree."""
        snapshots = self.snapshot
        directory = Path(tempfile.mkdtemp(prefix="candidate-", dir=snapshots))
        commit = self.data["candidate_commit"]
        self.git(snapshots, "clone", "--quiet", "--no-hardlinks", "--no-checkout",
                 "--no-recurse-submodules", "--", str(self.candidate), str(directory))
        self.git(directory, "checkout", "--quiet", "--detach", commit)
        observed = self.git(directory, "rev-parse", "HEAD^{tree}")
        if observed != self.data["candidate_tree"]:
            raise Blocked("Independent verification snapshot does not match the candidate tree")
        self.save("verification_snapshot", snapshot_path=str(directory))
        return directory

    def model_role(self, backend, role, cwd, prompt):
        """Consume and persist model and worker budgets before launching one role."""
        self.tick()
        self.verify_contract()
        calls = self.data["model_calls"]
        attempts = self.data["attempts"]
        if calls >= self.contract.max_model_calls:
            raise Blocked("Job model-call budget exhausted")
        if role == "worker":
            if attempts >= self.contract.max_attempts:
                raise Blocked("Job execution-attempt budget exhausted")
            attempts += 1
        state = {"planner": "PLANNING", "worker": "EXECUTING", "reviewer": "REVIEWING"}[role]
        log = self.directory / "roles" / f"{calls + 1:03d}-{role}"
        self.save("model_reserved", state=state, attempts=attempts, model_calls=calls + 1,
                  role=role, role_record=str(log))
        response = backend.model(role, cwd, prompt, log, self.run_argv)
        self.tick()
        self.verify_contract()
        fields = {
            "planner": {"steps"}, "worker": {"summary"}, "reviewer": {"decision", "feedback"}
        }[role]
        if not isinstance(response, dict) or response.keys() != fields:
            raise Blocked(f"Invalid structured {role} response")
        if role == "planner":
            steps = response["steps"]
            if not isinstance(steps, list) or not steps or any(
                not isinstance(step, str) or not step.strip() for step in steps
            ):
                raise Blocked("Planner response requires nonempty textual steps")
        elif any(not isinstance(value, str) for value in response.values()):
            raise Blocked(f"Invalid structured {role} response values")
        if role == "reviewer" and response["decision"] not in {"ACCEPT", "REVISE", "REPLAN", "BLOCKED"}:
            raise Blocked("Reviewer returned an unsupported decision")
        if role != "reviewer":
            self.save("model_result", role=role, role_result=response)
        return response

    def evidence_prompt(self):
        """Build the fixed acceptance inputs without worker conversation history."""
        return {
            "objective": self.contract.objective,
            "base_sha": self.contract.base_sha,
            "allowed_paths": self.contract.allowed_paths,
            "frozen_checks": self.contract.checks,
            "verification_manifest_digest": self.data["verification_manifest_digest"],
            "remaining_attempts": self.contract.max_attempts - self.data["attempts"],
            "remaining_model_calls": self.contract.max_model_calls - self.data["model_calls"],
            "deadline_unix": self.data["deadline"],
        }

    def verify(self, backend):
        """Run frozen argv against a controller snapshot and persist each check result."""
        self.verify_contract()
        self.save("verification_started", state="VERIFYING", verification=[])
        snapshot = self.verification_snapshot()
        records = self.directory / "verification"
        records.mkdir(exist_ok=True)
        round_dir = Path(tempfile.mkdtemp(prefix="round-", dir=records))
        results = []
        effective_checks = self.verification_manifest["checks"]
        for index, (argv, effective) in enumerate(zip(self.contract.checks, effective_checks), start=1):
            result = backend.check(effective, snapshot, round_dir / f"{index:03d}", self.run_argv)
            results.append({
                "argv": list(argv), "effective_argv": effective, "returncode": result.returncode,
                "verification_manifest_digest": self.data["verification_manifest_digest"],
                "stdout": str(result.stdout), "stderr": str(result.stderr),
                "candidate_commit": self.data["candidate_commit"],
                "candidate_tree": self.data["candidate_tree"],
            })
            self.save("check_complete", verification=results)
        self.tick()
        self.verify_contract()
        self.assert_snapshot(snapshot)
        self.save("verification_complete", next_stage="review")

    def assert_snapshot(self, snapshot):
        """Reject a verification checkout changed by a check or review."""
        if self.git(snapshot, "rev-parse", "HEAD") != self.data["candidate_commit"] or self.git(
            snapshot, "status", "--porcelain", "--untracked-files=all"
        ):
            raise Blocked("Independent verification snapshot changed")

    def execute(self, backend):
        """Run the current job from its last durable phase checkpoint."""
        self.tick()
        self.verify_contract()
        self.ensure_candidate()
        backend.prepare(self.candidate, self.snapshot, self.directory, self.run_argv)
        if self.data["next_stage"] == "plan":
            plan = self.model_role(backend, "planner", self.candidate, {
                "instructions": "Plan the objective in this repository. Read only. Return steps.",
                **self.evidence_prompt(),
            })
            self.save("plan_recorded", plan=plan, next_stage="worker")
        while True:
            if self.data["next_stage"] == "worker":
                self.model_role(backend, "worker", self.candidate, {
                    "instructions": (
                        "Implement the plan in the current candidate. Change only allowed paths. "
                        "Use python -B or PYTHONDONTWRITEBYTECODE=1 for local checks. "
                        "Do not commit; the controller owns Git commits. Return a brief summary."
                    ),
                    **self.evidence_prompt(), "plan": self.data["plan"],
                    "revision_feedback": self.data.get("review"),
                })
                if not self.record_candidate():
                    continue
            if self.data["next_stage"] == "verify":
                self.verify(backend)
            snapshot = Path(self.data["snapshot_path"])
            review = self.model_role(backend, "reviewer", snapshot, {
                "instructions": (
                    "Assess the objective and frozen checks independently. Inspect the candidate "
                    "diff from base and the recorded evidence. Do not change files. "
                    "Use ACCEPT only when the candidate meets the objective and the checks passed."
                ),
                **self.evidence_prompt(),
                "candidate_commit": self.data["candidate_commit"],
                "candidate_tree": self.data["candidate_tree"],
                "changed_paths": self.data["changed_paths"],
                "verification": self.data["verification"],
            })
            if self.finish_review(review, snapshot):
                return

    def finish_review(self, review, snapshot):
        """Persist a review and its exact lifecycle outcome in one atomic state write."""
        self.tick()
        decision = review["decision"]
        outcome = {"review": review, "role_result": review}
        if decision == "ACCEPT":
            try:
                self.assert_snapshot(snapshot)
            except Blocked as exc:
                self.save("acceptance_vetoed", state="BLOCKED", reason=str(exc), **outcome)
                return True
            results = self.data["verification"]
            if len(results) != len(self.contract.checks) or any(
                check["returncode"] != 0 or check["candidate_commit"] != self.data["candidate_commit"]
                or check["candidate_tree"] != self.data["candidate_tree"]
                or check["verification_manifest_digest"] != self.data["verification_manifest_digest"]
                or check["argv"] != list(argv)
                for check, argv in zip(results, self.contract.checks)
            ):
                self.save("acceptance_vetoed", state="BLOCKED",
                          reason="Independent checks vetoed reviewer ACCEPT", **outcome)
                return True
            self.save("accepted", state="ACCEPTED", reason="Independent checks and review passed", **outcome)
            return True
        if decision in {"REPLAN", "BLOCKED"}:
            self.save("review_stopped", state=decision, reason=review["feedback"], **outcome)
            return True
        self.save("revision_requested", state="REVISE", next_stage="worker",
                  reason=review["feedback"], **outcome)
        return False


def _verify_phase_checks(directory, contract, verification_digest, pins):
    """Preflight the same verified bytes the queued job will consume."""
    frozen = verify_verification(directory, verification_digest, contract)
    inputs = frozen["inputs"]
    if {name: entry["sha256"] for name, entry in inputs.items()} != pins:
        raise Blocked("Frozen verification inputs differ from phase pins")
    report = inspect_raw_contract(contract.to_dict(), frozen_inputs=inputs)
    if not report["ok"]:
        detail = report.get("error") or report["findings"]
        raise Blocked(f"Native checker preflight: {report['status']}: {detail}")
    if any(pins.get(name) != sha for name, sha in report["checker_sha256"].items()):
        raise Blocked("Preflight checker bytes differ from phase pins")


class Controller:
    """Create and run jobs through a single exclusive execution lock."""

    def __init__(self, runtime, backend=None):
        """Initialize local storage and select the native backend by default."""
        self.runtime = Path(runtime).resolve()
        self.jobs = self.runtime / "jobs"
        self.jobs.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.lock = self.runtime / "controller.lock"
        self.backend = backend if backend is not None else NativeBackend(
            certificate=self.runtime / "exec_isolation_certificate.json",
        )

    def job_path(self, job_id):
        """Resolve a validated job identifier to its controller directory."""
        return self.jobs / identifier(job_id)

    def _verify_phase_predecessor(self, intent, repository):
        anchor = intent["anchor"]
        predecessor = _Job(self.job_path(anchor["job_id"]))
        status = predecessor.public_status()
        if (status["state"] != "ACCEPTED" or status["cancel_requested"]
                or any(status[key] != value for key, value in anchor.items())
                or repository != predecessor.candidate):
            raise Blocked("Submission predecessor differs from the accepted phase anchor")
        predecessor.assert_git_location()
        deadline = intent["deadline_unix"]
        if (git(repository, "rev-parse", "HEAD", deadline=deadline) != anchor["candidate_commit"]
                or git(repository, "rev-parse", "HEAD^{tree}", deadline=deadline) != anchor["candidate_tree"]):
            raise Blocked("Submission repository HEAD or tree differs from the accepted phase anchor")
        if git(repository, "--no-optional-locks", "status", "--porcelain", "--untracked-files=all",
               deadline=deadline):
            raise Blocked("Submission predecessor worktree is dirty")

    def submit(self, request_id, raw_contract, *, foreground_owner=None, handoff=None):
        """Create one deterministic job for a request or recover its original submission."""
        contract = Contract.from_dict(raw_contract)
        frozen = contract.to_dict()
        contract_digest = digest(frozen)
        job_id = job_id_for_request(request_id)
        directory = self.job_path(job_id)
        with authorize_dispatch(self.runtime, request_id, frozen,
                                foreground_owner=foreground_owner) as (existing, intent):
            if existing is not None:
                if handoff is not None and existing.get("handoff") != handoff["record"]:
                    raise Blocked("Job already exists outside this handoff")
                return job_id
            if intent is not None and handoff is not None:
                raise Blocked("A phase and an independent handoff cannot share ownership")
            binding = handoff if handoff is not None else intent
            if self.runtime.is_relative_to(contract.repository):
                raise ValueError("Controller runtime must be outside the source checkout")
            repository = contract.repository
            root = git(repository, "rev-parse", "--show-toplevel")
            actual = git(repository, "rev-parse", "--verify", f"{contract.base_sha}^{{commit}}")
            if Path(root).resolve() != repository or actual != contract.base_sha:
                raise ValueError("Repository root and full commit SHA must match the submitted checkout")
            if binding is not None:
                self._verify_phase_predecessor(binding, repository)
            directory.mkdir(mode=0o700, exist_ok=True)
            contract_file = directory / "contract.json"
            if contract_file.exists() and digest(read_json(contract_file)) != contract_digest:
                raise ValueError("Request ID already has a different frozen contract")
            verification_digest = freeze_verification(directory, contract, git)
            if binding is not None:
                _verify_phase_checks(directory, contract, verification_digest, binding["verification_sha256"])
            write_json(contract_file, frozen)
            now = time.time()
            ensure_dispatch_window(self.runtime, intent, contract.timeout_seconds, now)
            state = {
                "job_id": job_id, "state": "QUEUED", "reason": None, "next_stage": "plan",
                "contract_digest": contract_digest, "verification_manifest_digest": verification_digest,
                "created_at": now, "updated_at": now,
                "deadline": now + contract.timeout_seconds, "attempts": 0, "model_calls": 0,
                "candidate_commit": None, "candidate_tree": None, "changed_paths": [],
                "verification": [], "review": None, "active_child": None,
            }
            if handoff is not None:
                _check_foreground(self.runtime, foreground_owner)
                campaign = read_json(self.runtime.parent / "rl_campaign" / "control.json")
                if campaign.get("mode") != "active" or _legacy_foreground(campaign, now):
                    raise Blocked("Campaign authority changed during handoff preparation")
                if now + contract.timeout_seconds > handoff["deadline_unix"]:
                    raise Blocked("Approved handoff expired during preparation")
                record = handoff["record"]
                if "goal_id" in record and configured_request(self.runtime) != {
                        "action": "submit_after", **{key: record[key] for key in
                                                     ("request_id", "approval_sha256", "goal_id")}}:
                    raise Blocked("Goal successor authority changed during admission")
                state["handoff"] = record
                state["predecessor_settlement"] = handoff["settlement"]
            write_json(directory / "status.json", state)
            _audit_committed(directory / "events.jsonl", "submitted", request_id=request_id,
                             contract_digest=contract_digest, verification_manifest_digest=verification_digest,
                             deadline=state["deadline"])
            return job_id

    def status(self, job_id):
        """Read the latest durable status and any outstanding cancellation request."""
        return _Job(self.job_path(job_id)).public_status()

    def cancel(self, job_id, operation=None):
        """Persist a cancel request with its response before any signal or reconciliation."""
        directory = self.job_path(job_id)
        marker_path = directory / "cancel.json"
        with file_lock(directory / "cancel.lock", wait=True):
            observed = self.status(job_id)
            marker = cancel_record(marker_path)
            prior = None
            if operation is not None:
                request_id, fingerprint = operation
                prior = marker.get("operations", {}).get(request_id)
            if prior is not None:
                if prior["fingerprint"] != fingerprint:
                    raise ValueError("Request ID was already used for different content")
                response = prior["status"]
            else:
                response = observed
                if observed["state"] not in _TERMINAL:
                    marker.setdefault("requested_at", time.time())
                    response = {**observed, "cancel_requested": True}
                elif operation is None:
                    return response
                if operation is not None:
                    request_id, fingerprint = operation
                    marker.setdefault("operations", {})[request_id] = {
                        "fingerprint": fingerprint, "status": response,
                    }
                write_json(marker_path, marker)
        if not response["cancel_requested"]:
            return response
        try:
            with file_lock(self.lock):
                self._recover(_Job(directory))
        except Busy:
            pass
        return response if operation is not None else self.status(job_id)

    def _recover(self, job):
        """Preserve interrupted execution evidence without repeating an active job."""
        if job.data["state"] in _ACTIVE or (
            job.data["state"] == "QUEUED" and job.data["active_child"] is not None
        ):
            active = job.data["active_child"]
            reason = ("Controller stopped with a live subprocess" if group_is_live(active)
                      else "Controller stopped before this phase completed")
            job.save("controller_restarted", state="INTERRUPTED", reason=reason)
        if "requested_at" in cancel_record(job.cancel_path) and job.data["state"] not in _TERMINAL:
            active = job.data["active_child"]
            if not group_is_live(active):
                job.save("cancelled", state="CANCELLED", reason="Cancellation requested",
                         active_child=None)
            elif job.data["reason"] != "Owned orphan cancellation requested":
                reason = ("Owned orphan cancellation requested" if signal_supervisor(active)
                          else "Live orphan could not be safely signalled")
                if job.data["reason"] != reason:
                    job.save("orphan_cancel_reconciled", state="INTERRUPTED", reason=reason)

    def resume(self, job_id, operation=None, *, foreground_owner=None):
        """Commit the resume identity and preserved budgets in the queuing write."""
        directory = self.job_path(job_id)
        prior = _Job(directory).replay(operation)
        if prior is not None:
            return prior
        with file_lock(self.lock):
            job = _Job(directory)
            prior = job.replay(operation)
            if prior is not None:
                return prior
            with authorize_resume(self.runtime, job_id, foreground_owner=foreground_owner):
                self._recover(job)
                if job.data["state"] not in {"INTERRUPTED", "BLOCKED_ISOLATION", "QUEUED"}:
                    raise ValueError(f"Job cannot resume from {job.data['state']}")
                if group_is_live(job.data["active_child"]):
                    raise ValueError("Recorded job subprocess is still live; resume refused")
                if job.data["state"] != "QUEUED" or operation is not None:
                    job.save("resumed", operation=operation, state="QUEUED", reason=None, active_child=None)
                return job.public_status()

    def recover_successor(self, request):
        """Requeue an approved interrupted software job within its original limits."""
        jid = job_id_for_request(request["request_id"])
        directory = self.job_path(jid)
        if self.status(jid)["state"] != "INTERRUPTED":
            return
        with file_lock(self.lock), authorize_resume(self.runtime, jid):
            job = _Job(directory)
            record = job.data.get("handoff", {})
            if (job.data["state"] != "INTERRUPTED" or configured_request(self.runtime) != request
                    or any(record.get(k) != request[k] for k in ("request_id", "goal_id", "approval_sha256"))
                    or _legacy_foreground(read_json(self.runtime.parent / "rl_campaign/control.json"), time.time())
                    or self.live_orphan() or job.public_status()["cancel_requested"]):
                return
            retries = job.data.get("automatic_resumes", 0)
            limits = read_json(job.contract_path)
            # Reserve enough model calls for the remaining roles in this checkpoint.
            stage = job.data["next_stage"]
            required = {"plan": 3, "worker": 2, "verify": 1, "review": 1}[stage]
            if (retries >= 2 or time.time() >= job.data["deadline"]
                    or job.data["model_calls"] + required > limits["max_model_calls"]
                    or stage in {"plan", "worker"} and job.data["attempts"] >= limits["max_attempts"]):
                job.save("automatic_recovery_exhausted", state="BLOCKED",
                         reason="Automatic recovery reached the original software limits: " + str(job.data["reason"]))
                return
            job.save("automatic_resume", state="QUEUED", active_child=None, reason=None,
                     automatic_resumes=retries + 1)

    def live_orphan(self):
        """Find an owned live subprocess anywhere in the runtime under the controller lock."""
        for path in sorted(self.jobs.glob("job-*/status.json")):
            state = read_json(path)
            if group_is_live(state["active_child"]):
                return state["job_id"]
        return live_phase_child(self.runtime)

    def run(self, job_id, poll=None, stop=None):
        """Run one queued job and return its most recent persisted status."""
        directory = self.job_path(job_id)
        with file_lock(self.lock):
            job = _Job(directory, poll, stop)
            self._recover(job)
            if job.data["state"] != "QUEUED":
                return job.public_status()
            owner = self.live_orphan()
            if owner:
                if job.data.get("waiting_for_job") != owner:
                    job.save("orphan_slot_wait", waiting_for_job=owner)
                return job.public_status()
            if job.data.get("waiting_for_job"):
                job.save("orphan_slot_released", waiting_for_job=None)
            try:
                job.execute(self.backend)
            except Cancelled as exc:
                job.save("cancelled", state="CANCELLED", reason=str(exc))
            except (Interrupted, KeyboardInterrupt) as exc:
                job.save("interrupted", state="INTERRUPTED", reason=str(exc) or "Controller interrupted")
            except IsolationBlocked as exc:
                job.save("isolation_blocked", state="BLOCKED_ISOLATION", reason=str(exc))
            except (Blocked, OSError, ValueError) as exc:
                job.save("blocked", state="BLOCKED", reason=str(exc))
        return self.status(job_id)

    def schedulable(self):
        """List queued jobs and interrupted phases that need restart reconciliation."""
        found = []
        for path in sorted(self.jobs.glob("job-*/status.json")):
            state = read_json(path)
            if state["state"] in _ACTIVE | {"QUEUED"} or (
                state["state"] == "INTERRUPTED"
                and "requested_at" in cancel_record(path.parent / "cancel.json")
            ):
                found.append((state["created_at"], state["job_id"]))
        return [job_id for _, job_id in sorted(found)]
