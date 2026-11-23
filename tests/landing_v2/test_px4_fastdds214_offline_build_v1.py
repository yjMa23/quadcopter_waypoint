#!/usr/bin/env python3
"""Offline unit tests for the bounded Fast-DDS owner build helper."""
import importlib.util
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

SCRIPT = Path(__file__).parents[2] / "scripts/landing/px4_fastdds214_offline_build_v1.py"
SPEC = importlib.util.spec_from_file_location("fastdds_offline", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class OfflineBuildTests(unittest.TestCase):
    """Exercise safety policy without invoking Git, CMake, bwrap, or readelf."""

    def test_plan_is_pure_and_exact(self):
        """The pure plan carries fixed identities and exactly three stages."""
        with tempfile.TemporaryDirectory() as name:
            before = set(Path(name).iterdir())
            plan = MODULE.build_plan(Path(name))
            self.assertEqual(before, set(Path(name).iterdir()))
            self.assertEqual(plan["source_commit"], MODULE.COMMIT)
            self.assertEqual(len(plan["commands"]), 3)

    def test_plan_disables_thirdparty_update(self):
        """Configure disables all source-updating third-party behavior."""
        command = MODULE.build_plan(Path("/tmp/x"))["commands"][0]
        self.assertIn("-DTHIRDPARTY=OFF", command)
        self.assertIn("-DTHIRDPARTY_UPDATE=OFF", command)
        self.assertNotIn("-DUAGENT_FAST_PROFILE=OFF", command)

    def test_missing_source_pin_is_blocked(self):
        """A missing acquired source fails before any build operation."""
        with tempfile.TemporaryDirectory() as name:
            result = MODULE.preflight(Path(name), which=lambda _: "/bin/tool")
            self.assertEqual(result["status"], "BLOCKED")
            self.assertIn("missing", result["reason"])

    def test_wrong_dependency_hash_is_blocked(self):
        """An altered Fast-CDR artifact never reaches configure."""
        with tempfile.TemporaryDirectory() as name, mock.patch.object(
                MODULE, "_one_regular", return_value=Path(name) / "bad"):
            (Path(name) / "bad").write_bytes(b"wrong")
            with self.assertRaises(MODULE.Blocked):
                MODULE.validate_dependencies(Path(name))

    def test_nonempty_output_is_blocked(self):
        """Preserved output content is rejected rather than reused."""
        with tempfile.TemporaryDirectory() as name:
            path = Path(name)
            (path / "content").write_text("x")
            with self.assertRaises(MODULE.Blocked):
                MODULE._owned_directory(path, empty=True)

    def test_foreign_output_is_blocked(self):
        """A directory whose metadata reports another owner is rejected."""
        fake = mock.Mock(st_mode=0o40700, st_uid=os.geteuid() + 1)
        with mock.patch.object(Path, "lstat", return_value=fake):
            with self.assertRaises(MODULE.Blocked):
                MODULE._owned_directory(Path("/tmp/foreign"))

    def test_symlink_chain_is_blocked(self):
        """No path component may redirect validation through a symlink."""
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            (root / "real").mkdir()
            (root / "link").symlink_to(root / "real")
            with self.assertRaises(MODULE.Blocked):
                MODULE._validate_chain(root / "link")

    def test_environment_is_sanitized(self):
        """Git, CMake, loader, package, and proxy injection is removed."""
        env = MODULE.isolated_environment({"PATH": "/bin", "GIT_DIR": "x",
                                           "CMAKE_PREFIX_PATH": "x",
                                           "LD_LIBRARY_PATH": "x", "HTTP_PROXY": "x"})
        self.assertEqual(env["PATH"], "/bin")
        self.assertNotIn("GIT_DIR", env)
        self.assertNotIn("CMAKE_PREFIX_PATH", env)
        self.assertNotIn("LD_LIBRARY_PATH", env)

    def test_cumulative_timeout_stops_before_stage(self):
        """An exhausted shared deadline prevents later stages from starting."""
        plan = MODULE.build_plan(Path("/tmp/x"))
        ready = plan | {"status": "READY", "reason": "", "commands": plan["commands"]}
        calls = []
        def runner(argv, cwd, timeout, env, *rest):
            calls.append(argv)
            return 0, b""
        with mock.patch.object(MODULE, "preflight", return_value=ready), \
                mock.patch.object(MODULE, "_write_report"), \
                mock.patch.object(Path, "mkdir"), \
                mock.patch.object(Path, "is_dir", return_value=True), \
                mock.patch.object(Path, "is_symlink", return_value=False):
            result = MODULE.execute(Path("/tmp/x"), runner=runner,
                                    clock=mock.Mock(side_effect=[0.0, 1801.0]))
        self.assertEqual(result["status"], "BLOCKED")
        self.assertEqual(len(calls), 1)  # isolation probe only

    def test_output_cap_constant(self):
        """Every stage is governed by the frozen 256 KiB output cap."""
        self.assertEqual(MODULE.MAX_OUTPUT, 256 * 1024)
        self.assertEqual(MODULE.build_plan(Path("/tmp/x"))["max_output_bytes"], MODULE.MAX_OUTPUT)

    def test_failed_stage_stops_following_stages(self):
        """A nonzero configure result prevents build and install calls."""
        plan = MODULE.build_plan(Path("/tmp/x"))
        ready = plan | {"status": "READY", "reason": ""}
        calls = []
        def runner(argv, cwd, timeout, env, *rest):
            calls.append(argv)
            return (0, b"") if len(calls) == 1 else (7, b"bad")
        with mock.patch.object(MODULE, "preflight", return_value=ready), \
                mock.patch.object(MODULE, "_write_report"), \
                mock.patch.object(Path, "mkdir"), \
                mock.patch.object(Path, "is_dir", return_value=True), \
                mock.patch.object(Path, "is_symlink", return_value=False):
            result = MODULE.execute(Path("/tmp/x"), runner=runner, clock=lambda: 0.0)
        self.assertEqual(result["status"], "BLOCKED")
        self.assertEqual(len(calls), 2)

    def test_bad_elf_dependency_is_blocked(self):
        """Fast-CDR 1 or absence of Fast-CDR 2 invalidates the install."""
        with tempfile.TemporaryDirectory() as name:
            install = Path(name)
            (install / "lib").mkdir()
            (install / "lib/libfastrtps.so.2").write_bytes(b"elf")
            reader = lambda *args: (0, b"NEEDED libfastcdr.so.1")
            with self.assertRaises(MODULE.Blocked):
                MODULE.validate_elf(install, reader)

    def test_good_elf_dependency_is_recorded(self):
        """Only a regular install library needing Fast-CDR 2 is accepted."""
        with tempfile.TemporaryDirectory() as name:
            install = Path(name)
            (install / "lib").mkdir()
            (install / "lib/libfastrtps.so.2.14.5").write_bytes(b"elf")
            result = MODULE.validate_elf(install, lambda *args: (0, b"libfastcdr.so.2"))
            self.assertEqual(result["needed_fastcdr"], "libfastcdr.so.2")

    def test_default_main_does_not_execute(self):
        """Default CLI selects preflight and never calls the mutating path."""
        result = {"status": "BLOCKED", "reason": "test"}
        with mock.patch.object(MODULE, "preflight", return_value=result) as preflight, \
                mock.patch.object(MODULE, "execute") as execute, \
                mock.patch("sys.stdout", new=io.StringIO()):
            MODULE.main(["--repo", "/tmp/no-write"])
        preflight.assert_called_once()
        execute.assert_not_called()


if __name__ == "__main__":
    unittest.main()
