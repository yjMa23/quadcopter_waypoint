"""Offline tests for the guarded pinned PX4 build runner."""

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import tempfile
import types
import unittest
from unittest import mock

SCRIPT = Path(__file__).parents[2] / "scripts/landing/px4_sih_native_build_v1.py"
SPEC = importlib.util.spec_from_file_location("px4_native_build", SCRIPT)
MOD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MOD)
REAL_CHECK_PREREQUISITES = MOD.check_prerequisites


class FakeRun:
    """Record subprocess calls and return configured offline results."""

    def __init__(self, root, head=MOD.SOURCE_COMMIT, submodules=" 1234567 modules/a (heads/main)\n",
                 build=0, remote=MOD.SOURCE_URL, superproject_status="", submodules_clean=True,
                 incomplete=False, refs=None, fetched_object="439b31fdf702cdada39ee7acf6586551a9806870",
                 peeled_commit=MOD.SOURCE_COMMIT):
        """Configure fake checkout responses and build status."""
        self.root, self.head, self.submodules, self.build = root, head, submodules, build
        self.remote = remote
        self.superproject_status = superproject_status
        self.submodules_clean = submodules_clean
        self.incomplete = incomplete
        self.refs = [] if refs is None else refs
        self.fetched_object = fetched_object
        self.peeled_commit = peeled_commit
        self.checked_out = not incomplete
        self.calls = []

    def __call__(self, argv, **kwargs):
        """Return a CompletedProcess without starting a process."""
        self.calls.append((argv, kwargs))
        source = self.root / MOD.SOURCE_DIR
        if argv[:2] == ["git", "clone"]:
            (source / ".git").mkdir(parents=True)
        stdout, code = "", 0
        if argv[:5] == ["git", "config", "--local", "--get", "remote.origin.url"]:
            stdout = self.remote + "\n"
        elif argv[:4] == ["git", "rev-parse", "--verify", "HEAD"]:
            if self.incomplete and not self.checked_out:
                code = 128
            else:
                stdout = self.head + "\n"
        elif argv[:4] == ["git", "rev-parse", "--verify", "FETCH_HEAD^{commit}"]:
            stdout = self.peeled_commit + "\n"
        elif argv[:4] == ["git", "rev-parse", "--verify", "FETCH_HEAD"]:
            stdout = self.fetched_object + "\n"
        elif argv[:4] == ["git", "rev-parse", "--verify", "refs/tags/v1.16.0^{commit}"]:
            stdout = self.peeled_commit + "\n"
        elif argv[:3] == ["git", "show-ref", "--head"]:
            if self.refs:
                stdout = "".join(f"{oid} {ref}\n" for oid, ref in self.refs)
            else:
                code = 1
        elif argv[:3] == ["git", "checkout", "--detach"]:
            self.checked_out = True
        elif argv[:2] == ["git", "status"]:
            stdout = self.superproject_status
        elif argv[:3] == ["git", "submodule", "status"]:
            stdout = self.submodules
        elif argv[:3] == ["git", "submodule", "foreach"]:
            code = 0 if self.submodules_clean else 1
        elif argv[0] == "make":
            code = self.build
            if not code:
                artifact = source / "build/px4_sitl_default/bin/px4"
                artifact.parent.mkdir(parents=True, exist_ok=True)
                artifact.write_text("binary")
                artifact.chmod(0o755)
        return subprocess.CompletedProcess(argv, code, stdout, "failure" if code else "")


class NativeBuildTests(unittest.TestCase):
    """Verify plan purity and fail-closed execution using temporary roots."""

    def setUp(self):
        """Create an isolated root and patch owner-only resource checks."""
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name) / "owner"
        self.patches = [mock.patch.object(MOD, "OWNER_ROOT", self.root),
                        mock.patch.object(MOD, "check_prerequisites", return_value=[])]
        for patch in self.patches:
            patch.start()

    def tearDown(self):
        """Stop patches and remove the temporary owned root."""
        for patch in reversed(self.patches):
            patch.stop()
        self.temp.cleanup()

    def checkout(self):
        """Create a minimal existing fake Git checkout."""
        (self.root / MOD.SOURCE_DIR / ".git").mkdir(parents=True, exist_ok=True)

    def test_plan_is_deterministic(self):
        """Repeated planning returns identical values without creating root."""
        self.assertEqual(MOD.build_plan(self.root), MOD.build_plan(self.root))
        self.assertFalse(self.root.exists())

    def test_plan_has_frozen_identity_and_zero_budgets(self):
        """Plan freezes source identity and all experimental budgets."""
        plan = MOD.build_plan(self.root)
        self.assertEqual(plan["source_commit"], MOD.SOURCE_COMMIT)
        self.assertEqual(set(plan["experiments"].values()), {0})

    def test_default_cli_is_plan_only(self):
        """Default CLI prints a plan and never invokes execution."""
        with mock.patch.object(MOD, "execute_build") as execute, mock.patch("builtins.print"):
            self.assertEqual(MOD.main([]), 0)
        execute.assert_not_called()

    def test_output_plan_writes_requested_file(self):
        """Plan mode writes only an explicitly selected output file."""
        output = Path(self.temp.name) / "plan.json"
        with mock.patch("builtins.print"):
            MOD.main(["--output-plan", str(output)])
        self.assertEqual(json.loads(output.read_text()), MOD.build_plan())

    def test_execute_and_output_plan_are_incompatible(self):
        """CLI rejects mixing execution with plan-file output."""
        with self.assertRaises(SystemExit):
            MOD.main(["--execute", "--output-plan", "x"])

    def test_wrong_root_and_traversal_are_rejected(self):
        """Root validation rejects foreign and traversal-shaped paths."""
        with self.assertRaises(ValueError):
            MOD.validate_work_root(self.root / "other", self.root)
        with self.assertRaises(ValueError):
            MOD.validate_work_root(self.root / ".." / "owner", self.root)

    def test_unknown_root_entry_is_rejected(self):
        """Unexpected top-level state cannot be overwritten or cleaned."""
        self.root.mkdir()
        (self.root / "foreign").write_text("keep")
        with self.assertRaises(ValueError):
            MOD.validate_root_contents(self.root)

    def test_external_log_symlink_is_rejected(self):
        """A dedicated log symlink may not redirect outside owner root."""
        self.root.mkdir()
        (self.root / "build.log").symlink_to(Path(self.temp.name) / "outside")
        with self.assertRaises(ValueError):
            MOD.validate_root_contents(self.root)

    def test_internal_log_symlink_is_allowed(self):
        """The ordinary dedicated log symlink may remain inside owner root."""
        self.root.mkdir()
        (self.root / "audit.json").write_text("log")
        (self.root / "build.log").symlink_to(self.root / "audit.json")
        MOD.validate_root_contents(self.root)

    def test_internal_source_symlink_allowed(self):
        """A source symlink resolving strictly inside the checkout is allowed."""
        source = self.root / MOD.SOURCE_DIR
        source.mkdir(parents=True)
        (source / "target").write_text("data")
        (source / "link").symlink_to("target")
        MOD.validate_root_contents(self.root)

    def test_external_source_symlink_blocked(self):
        """A source symlink resolving outside the checkout is blocked."""
        source = self.root / MOD.SOURCE_DIR
        source.mkdir(parents=True)
        (source / "link").symlink_to(Path(self.temp.name) / "outside")
        with self.assertRaises(ValueError):
            MOD.validate_root_contents(self.root)

    def test_external_audit_symlink_preserves_target(self):
        """An external audit symlink blocks without changing either link or target."""
        self.root.mkdir()
        sentinel = Path(self.temp.name) / "sentinel"
        sentinel.write_text("keep", encoding="utf-8")
        audit = self.root / "audit.json"
        audit.symlink_to(sentinel)
        fake = FakeRun(self.root)

        result = MOD.execute_build(fake)

        self.assertEqual(result["status"], "BLOCKED")
        self.assertNotEqual(result["status"], "PASS")
        self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep")
        self.assertTrue(audit.is_symlink())
        self.assertEqual(audit.readlink(), sentinel)
        self.assertFalse(fake.calls)

    def test_ordinary_audit_is_persisted(self):
        """A pre-existing regular audit file is atomically replaced by the report."""
        self.root.mkdir()
        audit = self.root / "audit.json"
        audit.write_text("old", encoding="utf-8")
        fake = FakeRun(self.root)

        result = MOD.execute_build(fake)

        self.assertEqual(audit.read_text(encoding="utf-8"), MOD.stable_json(result))
        self.assertFalse(audit.is_symlink())

    def test_missing_prerequisite_blocks_before_commands(self):
        """Missing dependencies are reported without invoking subprocesses."""
        fake = FakeRun(self.root)
        with mock.patch.object(MOD, "check_prerequisites", return_value=["cmake"]):
            result = MOD.execute_build(fake)
        self.assertEqual(result["status"], "BLOCKED")
        self.assertFalse(fake.calls)

    def test_preflight_reports_disk_and_memory_shortfalls(self):
        """Resource checks explicitly name insufficient disk and memory."""
        self.root.mkdir()
        ninja = Path(self.temp.name) / "ninja"
        ninja.write_text("tool")
        ninja.chmod(0o755)
        usage = types.SimpleNamespace(free=MOD.MIN_FREE_BYTES - 1)
        with mock.patch.object(MOD, "NINJA", ninja), \
             mock.patch.object(MOD.shutil, "which", return_value="/bin/sh"), \
             mock.patch.object(MOD.shutil, "disk_usage", return_value=usage), \
             mock.patch.object(MOD, "_memory_bytes", return_value=MOD.MIN_MEMORY_BYTES - 1):
            missing = REAL_CHECK_PREREQUISITES(self.root)
        self.assertIn("disk_free_10GiB", missing)
        self.assertIn("memory_2GiB", missing)

    def test_timeout_is_blocked_and_audited(self):
        """A bounded subprocess timeout cannot become false success."""
        self.checkout()
        def timeout(argv, **kwargs):
            """Simulate a subprocess exceeding its configured deadline."""
            raise subprocess.TimeoutExpired(argv, kwargs["timeout"], output="partial", stderr="late")
        result = MOD.execute_build(timeout)
        self.assertEqual(result["status"], "BLOCKED")
        self.assertTrue(result["commands"][0]["timed_out"])

    def test_clone_is_pinned_and_bounded(self):
        """A missing checkout uses only the frozen shallow tag clone."""
        fake = FakeRun(self.root)
        MOD.execute_build(fake)
        argv, kwargs = fake.calls[0]
        self.assertEqual(argv[:7], ["git", "clone", "--depth=1", "--single-branch", "--branch", MOD.SOURCE_REF, "--"])
        self.assertEqual(kwargs["timeout"], MOD.CLONE_TIMEOUT)

    def test_git_config_isolation(self):
        """Every Git subprocess ignores host config and interactive prompts."""
        self.checkout()
        fake = FakeRun(self.root)
        MOD.execute_build(fake)
        for argv, kwargs in fake.calls:
            if argv[0] == "git":
                self.assertEqual(kwargs["env"]["GIT_CONFIG_GLOBAL"], "/dev/null")
                self.assertEqual(kwargs["env"]["GIT_CONFIG_NOSYSTEM"], "1")
                self.assertEqual(kwargs["env"]["GIT_TERMINAL_PROMPT"], "0")

    def test_resume_incomplete_checkout(self):
        """An empty-worktree partial clone resumes at the exact frozen commit."""
        self.checkout()
        fake = FakeRun(self.root, incomplete=True)
        MOD.execute_build(fake)
        argvs = [call[0] for call in fake.calls]
        self.assertIn(["git", "fetch", "--depth=1", "origin", MOD.SOURCE_REF], argvs)
        self.assertIn(["git", "checkout", "--detach", MOD.SOURCE_COMMIT], argvs)
        self.assertLess(argvs.index(["git", "show-ref", "--head"]),
                        argvs.index(["git", "fetch", "--depth=1", "origin", MOD.SOURCE_REF]))
        checkout = argvs.index(["git", "checkout", "--detach", MOD.SOURCE_COMMIT])
        self.assertLess(argvs.index(["git", "rev-parse", "--verify", "FETCH_HEAD^{commit}"]), checkout)
        self.assertLess(checkout, next(i for i, argv in enumerate(argvs)
                                      if argv[:3] == ["git", "submodule", "update"]))

    def test_annotated_tag_fetch_is_peeled_before_checkout(self):
        """An annotated FETCH_HEAD is accepted only through its pinned peeled commit."""
        self.checkout()
        fake = FakeRun(self.root, incomplete=True)
        result = MOD.execute_build(fake)
        argvs = [call[0] for call in fake.calls]
        peel = argvs.index(["git", "rev-parse", "--verify", "FETCH_HEAD^{commit}"])
        checkout = argvs.index(["git", "checkout", "--detach", MOD.SOURCE_COMMIT])
        verify = argvs.index(["git", "rev-parse", "--verify", "HEAD"], checkout + 1)
        clean = argvs.index(["git", "status", "--porcelain=v1", "--untracked-files=all"])
        submodule = next(i for i, argv in enumerate(argvs) if argv[:3] == ["git", "submodule", "update"])
        self.assertEqual(result["fetched_head_commit"], MOD.SOURCE_COMMIT)
        self.assertEqual(result["fetched_head"], "439b31fdf702cdada39ee7acf6586551a9806870")
        self.assertLess(peel, checkout)
        self.assertLess(checkout, verify)
        self.assertLess(verify, clean)
        self.assertLess(clean, submodule)

    def test_existing_pinned_tag_resumes_without_fetch(self):
        """The sole pinned local tag is peeled and reused after a partial fetch."""
        self.checkout()
        tag_object = "439b31fdf702cdada39ee7acf6586551a9806870"
        fake = FakeRun(self.root, incomplete=True, refs=[(tag_object, "refs/tags/v1.16.0")])
        result = MOD.execute_build(fake)
        argvs = [call[0] for call in fake.calls]
        self.assertEqual(result["status"], "PASS")
        self.assertFalse(any(argv[:2] == ["git", "fetch"] for argv in argvs))
        self.assertLess(argvs.index(["git", "show-ref", "--head"]),
                        argvs.index(["git", "rev-parse", "--verify", "refs/tags/v1.16.0^{commit}"]))

    def test_unexpected_ref_blocks_without_fetch_or_checkout(self):
        """Additional or foreign refs block without changing partial repository state."""
        self.checkout()
        refs = [("1" * 40, "refs/tags/v1.16.0"), ("2" * 40, "refs/heads/main")]
        fake = FakeRun(self.root, incomplete=True, refs=refs)
        result = MOD.execute_build(fake)
        argvs = [call[0] for call in fake.calls]
        self.assertEqual(result["status"], "BLOCKED")
        self.assertFalse(any(argv[:2] in (["git", "fetch"], ["git", "checkout"]) for argv in argvs))

    def test_existing_pinned_tag_wrong_commit_blocks(self):
        """A pinned tag name peeling to any other commit cannot be checked out."""
        self.checkout()
        fake = FakeRun(self.root, incomplete=True,
                       refs=[("1" * 40, "refs/tags/v1.16.0")], peeled_commit="0" * 40)
        result = MOD.execute_build(fake)
        self.assertEqual(result["status"], "BLOCKED")
        self.assertFalse(any(call[0][:2] == ["git", "checkout"] for call in fake.calls))

    def test_incomplete_checkout_with_foreign_content_blocks(self):
        """A partial clone with worktree content is preserved and not resumed."""
        self.checkout()
        foreign = self.root / MOD.SOURCE_DIR / "keep.txt"
        foreign.write_text("keep")
        fake = FakeRun(self.root, incomplete=True)
        result = MOD.execute_build(fake)
        self.assertEqual(result["status"], "BLOCKED")
        self.assertEqual(foreign.read_text(), "keep")
        self.assertFalse(any(call[0][:2] == ["git", "fetch"] for call in fake.calls))

    def test_head_precedes_every_submodule_command(self):
        """Frozen HEAD verification occurs before submodule acquisition."""
        self.checkout()
        fake = FakeRun(self.root)
        MOD.execute_build(fake)
        argvs = [call[0] for call in fake.calls]
        self.assertLess(argvs.index(["git", "rev-parse", "--verify", "HEAD"]),
                        next(i for i, argv in enumerate(argvs) if argv[:3] == ["git", "submodule", "update"]))

    def test_wrong_remote_blocks_before_head_and_build(self):
        """An existing checkout must identify the exact frozen repository."""
        self.checkout()
        fake = FakeRun(self.root, remote="https://example.invalid/fork.git")
        result = MOD.execute_build(fake)
        self.assertEqual(result["status"], "BLOCKED")
        self.assertFalse(any(call[0][:2] == ["git", "rev-parse"] for call in fake.calls))
        self.assertFalse(any(call[0][0] == "make" for call in fake.calls))

    def test_dirty_superproject_blocks_before_submodules(self):
        """Tracked or untracked superproject changes block acquisition and build."""
        self.checkout()
        fake = FakeRun(self.root, superproject_status=" M src/main.cpp\n")
        result = MOD.execute_build(fake)
        self.assertEqual(result["status"], "BLOCKED")
        self.assertFalse(any(call[0][:2] == ["git", "submodule"] for call in fake.calls))

    def test_dirty_submodule_fails_before_build(self):
        """A recursively dirty submodule cannot qualify a pinned native build."""
        self.checkout()
        fake = FakeRun(self.root, submodules_clean=False)
        result = MOD.execute_build(fake)
        self.assertEqual(result["status"], "FAIL")
        self.assertFalse(any(call[0][0] == "make" for call in fake.calls))

    def test_mismatched_head_stops_without_fetch(self):
        """Existing mismatched checkout is blocked and never fetched/repaired."""
        self.checkout()
        fake = FakeRun(self.root, head="0" * 40)
        result = MOD.execute_build(fake)
        flattened = [item for call in fake.calls for item in call[0]]
        self.assertEqual(result["status"], "BLOCKED")
        self.assertNotIn("fetch", flattened)
        self.assertFalse(any(call[0][0] == "make" for call in fake.calls))

    def test_dirty_and_uninitialized_submodules_fail(self):
        """Both plus and minus gitlink status are rejected."""
        for marker in ("+", "-"):
            with self.subTest(marker=marker):
                self.checkout()
                result = MOD.execute_build(FakeRun(self.root, submodules=marker + "abc module\n"))
                self.assertEqual(result["status"], "FAIL")
                for child in self.root.iterdir():
                    if child.name == "audit.json": child.unlink()

    def test_build_command_and_environment_are_bounded(self):
        """Build uses two workers, fixed target, timeout, and scoped environment."""
        self.checkout()
        fake = FakeRun(self.root)
        result = MOD.execute_build(fake)
        argv, kwargs = next(call for call in fake.calls if call[0][0] == "make")
        self.assertEqual(argv, ["make", "-j", "2", "px4_sitl_default"])
        self.assertEqual(kwargs["timeout"], 1200)
        self.assertEqual(kwargs["env"]["PYTHONNOUSERSITE"], "1")
        self.assertEqual(result["native_px4_binary"], "PASS")

    def test_failed_build_never_passes(self):
        """A nonzero build exit cannot qualify a native artifact."""
        self.checkout()
        result = MOD.execute_build(FakeRun(self.root, build=2))
        self.assertEqual(result["status"], "FAIL")
        self.assertEqual(result["native_px4_binary"], "NOT_RUN")

    def test_missing_or_nonexecutable_artifact_never_passes(self):
        """Successful command alone is insufficient without an executable file."""
        self.checkout()
        fake = FakeRun(self.root)
        original = fake.__call__
        def no_artifact(argv, **kwargs):
            """Return success while removing the fake build artifact."""
            result = original(argv, **kwargs)
            artifact = self.root / MOD.SOURCE_DIR / "build/px4_sitl_default/bin/px4"
            if artifact.exists(): artifact.unlink()
            return result
        result = MOD.execute_build(no_artifact)
        self.assertEqual(result["status"], "FAIL")

    def test_runtime_gates_remain_not_run_after_build(self):
        """Firmware success never claims SIH, DDS, or flight execution."""
        self.checkout()
        result = MOD.execute_build(FakeRun(self.root))
        self.assertEqual([result[key] for key in ("native_sih_runtime", "native_dds_transport", "flight_response")],
                         ["NOT_RUN"] * 3)


if __name__ == "__main__":
    unittest.main()
