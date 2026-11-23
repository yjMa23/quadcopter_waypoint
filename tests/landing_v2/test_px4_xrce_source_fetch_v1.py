"""Offline tests for the bounded XRCE source acquisition runner."""
from __future__ import annotations

import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

SCRIPT = Path(__file__).parents[2] / "scripts/landing/px4_xrce_source_fetch_v1.py"
SPEC = importlib.util.spec_from_file_location("xrce_fetch_tested", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader
SPEC.loader.exec_module(MODULE)


class FetchRunnerTests(unittest.TestCase):
    """Verify the runner contract without network access or real Git children."""

    def test_plan_is_exact_and_fresh(self):
        """The pure plan exposes the exact official immutable identity."""
        plan = MODULE.pinned_source_plan()
        self.assertEqual(plan["url"], MODULE.URL)
        self.assertEqual((plan["tag"], plan["commit"]), ("v2.4.3", MODULE.COMMIT))
        self.assertEqual(plan["qualification"], "NOT_QUALIFIED")
        self.assertIsNot(plan, MODULE.pinned_source_plan())

    def test_environment_isolated_without_mutating_input(self):
        """Host rewrites and interactive prompts cannot leak into Git."""
        original = {"GIT_CONFIG_GLOBAL": "/evil", "GIT_TERMINAL_PROMPT": "1"}
        result = MODULE.git_environment(original)
        self.assertEqual(original["GIT_CONFIG_GLOBAL"], "/evil")
        self.assertEqual((result["GIT_CONFIG_NOSYSTEM"], result["GIT_CONFIG_GLOBAL"],
                          result["GIT_TERMINAL_PROMPT"]), ("1", "/dev/null", "0"))

    def test_environment_removes_git_injection(self):
        """Numbered config and executable injection cannot reach child Git."""
        result = MODULE.git_environment({"PATH": "/bin", "GIT_CONFIG_KEY_0": "url.x.insteadOf",
                                         "GIT_SSH_COMMAND": "evil"})
        self.assertEqual(result["PATH"], "/bin")
        self.assertNotIn("GIT_CONFIG_KEY_0", result)
        self.assertNotIn("GIT_SSH_COMMAND", result)

    def test_local_config_rejects_transport_rewrite(self):
        """A repository-local URL rewrite is rejected before fetch."""
        with mock.patch.object(MODULE, "_git", return_value="url.ssh://evil/.insteadof\nhttps://github.com/"):
            with self.assertRaisesRegex(MODULE.Blocked, "unsafe local"):
                MODULE._validate_local_config(Path("/unused"))

    def test_git_always_injects_empty_hooks_path_in_argv(self):
        """The shared Git wrapper isolates hooks without relying on environment config."""
        with mock.patch.object(MODULE, "run_bounded", return_value=(0, b"ok")) as run:
            self.assertEqual(MODULE._git(Path("/repo"), ["config", "--list"]), "ok")
        self.assertEqual(run.call_args.args[0][:3],
                         ["git", "-c", "core.hooksPath=/dev/null"])

    def test_preexisting_post_checkout_hook_never_runs(self):
        """A real offline checkout cannot execute a preexisting malicious hook."""
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)
            subprocess.run(["git", "init", "--template=", str(source)], check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            subprocess.run(["git", "-c", "user.name=test", "-c", "user.email=test@invalid",
                            "commit", "--allow-empty", "-m", "offline"], cwd=source, check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            marker = source / "hook-ran"
            hook = source / ".git" / "hooks" / "post-checkout"
            hook.parent.mkdir(exist_ok=True)
            hook.write_text(f"#!/bin/sh\ntouch '{marker}'\n", encoding="utf-8")
            os.chmod(hook, 0o700)
            MODULE._git(source, ["checkout", "--detach", "HEAD"])
            self.assertFalse(marker.exists())

    def test_owner_mismatch_rejected(self):
        """Execution directories owned by another uid fail closed."""
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(MODULE.os, "fstat", return_value=mock.Mock(st_uid=-1)):
            with self.assertRaisesRegex(MODULE.Blocked, "not owned"):
                MODULE._open_owned_directory(Path(tmp))

    def test_symlink_ancestor_rejected(self):
        """A symlink anywhere below the repository root fails closed."""
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            (repo / ".dual_ai_runtime").symlink_to(repo / "elsewhere")
            with self.assertRaises(MODULE.Blocked):
                MODULE.dedicated_root(repo)

    def test_preflight_has_no_side_effects(self):
        """Default CLI reports BLOCKED without creating the dedicated root."""
        with tempfile.TemporaryDirectory() as tmp, mock.patch("sys.stdout", new=io.StringIO()):
            repo = Path(tmp)
            self.assertEqual(MODULE.main(["--repo", str(repo)]), 0)
            self.assertFalse((repo / MODULE.RELATIVE_ROOT).exists())

    def test_execute_gate_is_explicit(self):
        """Only --execute can invoke the mutating entry point."""
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(MODULE, "execute") as execute:
            execute.return_value = {"identity_verified": False}
            with mock.patch("sys.stdout", new=io.StringIO()):
                self.assertEqual(MODULE.main(["--execute", "--repo", tmp]), 2)
            execute.assert_called_once()

    def test_wrong_remote_is_rejected_and_partial_preserved(self):
        """An existing partial repository with a foreign remote remains untouched."""
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            source = repo / MODULE.RELATIVE_ROOT / "source"
            (source / ".git").mkdir(parents=True)
            marker = source / "partial"
            marker.write_text("keep", encoding="utf-8")
            with mock.patch.object(MODULE.shutil, "disk_usage", return_value=mock.Mock(free=MODULE.MIN_FREE)), \
                    mock.patch.object(MODULE, "_git", return_value="https://invalid.example/repo"):
                result = MODULE.execute(repo)
            self.assertFalse(result["identity_verified"])
            self.assertEqual(marker.read_text(encoding="utf-8"), "keep")

    def test_alternates_rejected_without_touching_partial_markers(self):
        """External object storage blocks before Git and preserves partial evidence."""
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            source = repo / MODULE.RELATIVE_ROOT / "source"
            info = source / ".git" / "objects" / "info"
            info.mkdir(parents=True)
            (info / "alternates").write_text("/external/objects\n", encoding="utf-8")
            marker = source / "partial"
            marker.write_text("keep", encoding="utf-8")
            with mock.patch.object(MODULE.shutil, "disk_usage",
                                   return_value=mock.Mock(free=MODULE.MIN_FREE)), \
                    mock.patch.object(MODULE, "_git") as git:
                result = MODULE.execute(repo)
            git.assert_not_called()
            self.assertIn("external object store", result["reason"])
            self.assertEqual(marker.read_text(encoding="utf-8"), "keep")

    def test_post_checkout_symlink_blocks_verified_identity(self):
        """A link introduced by checkout is rejected before observed provenance."""
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            source = repo / MODULE.RELATIVE_ROOT / "source"
            (source / ".git").mkdir(parents=True)
            outputs = iter(["core.repositoryformatversion\n0", MODULE.URL, "", MODULE.COMMIT,
                            "", MODULE.COMMIT])

            def fake_git(_source, args, **_kwargs):
                """Return deterministic Git output and emulate a hostile checkout."""
                output = next(outputs)
                if args[:2] == ["checkout", "--detach"]:
                    (source / "escape").symlink_to(Path(tmp).parent)
                return output

            with mock.patch.object(MODULE.shutil, "disk_usage",
                                   return_value=mock.Mock(free=MODULE.MIN_FREE)), \
                    mock.patch.object(MODULE, "_git", side_effect=fake_git):
                result = MODULE.execute(repo)
            self.assertFalse(result["identity_verified"])
            self.assertNotIn("observed_commit", result)
            self.assertTrue((source / "escape").is_symlink())

    def test_peeled_identity_rejected_without_observed_commit(self):
        """A mismatched peeled SHA never becomes observed provenance."""
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            source = repo / MODULE.RELATIVE_ROOT / "source"
            (source / ".git").mkdir(parents=True)
            outputs = iter(["core.repositoryformatversion\n0", MODULE.URL, "", "0" * 40])
            with mock.patch.object(MODULE.shutil, "disk_usage", return_value=mock.Mock(free=MODULE.MIN_FREE)), \
                    mock.patch.object(MODULE, "_git", side_effect=lambda *args, **kwargs: next(outputs)):
                result = MODULE.execute(repo)
            self.assertNotIn("observed_commit", result)
            self.assertIn("mismatch", result["reason"])

    def test_output_cap_kills_process_group(self):
        """Output beyond the cap is BLOCKED and process cleanup is requested."""
        fake = mock.Mock()
        fake.stdout.fileno.return_value = 7
        with mock.patch.object(MODULE.os, "set_blocking"), \
                mock.patch.object(MODULE.selectors, "DefaultSelector") as selector_type, \
                mock.patch.object(MODULE, "_kill_group") as kill:
            selector = selector_type.return_value
            selector.get_map.side_effect = [{1: 1}, {1: 1}]
            selector.select.return_value = [(mock.Mock(fd=7, fileobj=fake.stdout), 1)]
            with mock.patch.object(MODULE.os, "read", return_value=b"12345"):
                with self.assertRaisesRegex(MODULE.Blocked, "max_output"):
                    MODULE.run_bounded(["git"], Path("/"), max_output=4, popen=lambda *a, **k: fake)
            kill.assert_called_once_with(fake)

    def test_timeout_is_blocked_and_cleaned(self):
        """Expired wall time fails closed and always cleans the process group."""
        fake = mock.Mock()
        fake.stdout.fileno.return_value = 8
        with mock.patch.object(MODULE.os, "set_blocking"), \
                mock.patch.object(MODULE.selectors, "DefaultSelector") as selector_type, \
                mock.patch.object(MODULE.time, "monotonic", side_effect=[0.0, 2.0]), \
                mock.patch.object(MODULE, "_kill_group") as kill:
            selector_type.return_value.get_map.return_value = {1: 1}
            with self.assertRaisesRegex(MODULE.Blocked, "timeout"):
                MODULE.run_bounded(["git"], Path("/"), timeout=1, popen=lambda *a, **k: fake)
            kill.assert_called_once_with(fake)

    def test_launch_failure_is_canonical_blocked(self):
        """A child launch error is converted to the canonical fail-closed exception."""
        def fail_launch(*args, **kwargs):
            """Simulate an unavailable executable without starting a process."""
            raise OSError("unavailable")

        with self.assertRaisesRegex(MODULE.Blocked, "launch failed"):
            MODULE.run_bounded(["git"], Path("/"), popen=fail_launch)

    def test_verified_report_requires_head_match(self):
        """Observed identity appears only after remote, peel, checkout, and HEAD agree."""
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            source = repo / MODULE.RELATIVE_ROOT / "source"
            (source / ".git").mkdir(parents=True)
            outputs = iter(["core.repositoryformatversion\n0", MODULE.URL, "", MODULE.COMMIT,
                            "", MODULE.COMMIT])
            with mock.patch.object(MODULE.shutil, "disk_usage", return_value=mock.Mock(free=MODULE.MIN_FREE)), \
                    mock.patch.object(MODULE, "_git", side_effect=lambda *args, **kwargs: next(outputs)):
                result = MODULE.execute(repo)
            self.assertTrue(result["identity_verified"])
            self.assertEqual(result["observed_commit"], MODULE.COMMIT)
            saved = json.loads((repo / MODULE.RELATIVE_ROOT / "provenance.json").read_text())
            self.assertEqual(saved["observed_commit"], MODULE.COMMIT)


if __name__ == "__main__":
    unittest.main()
