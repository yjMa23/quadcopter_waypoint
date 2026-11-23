#!/usr/bin/env python3
"""Offline unit tests for the bounded Fast-DDS owner build helper."""
import importlib.util
import io
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

SCRIPT = Path(__file__).parents[2] / "scripts/landing/px4_fastdds214_offline_build_v1.py"
sys.path.insert(0, str(SCRIPT.parent))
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

    def test_tinyxml2_header_and_fail_closed_cases(self):
        """Accept Ubuntu header forms and reject invalid authoritative macros."""
        good = ("static const int TIXML2_MAJOR_VERSION = 9;\n"
                "#define TINYXML2_MAJOR_VERSION 9\n#define TINYXML2_MINOR_VERSION 0\n"
                "#define TINYXML2_PATCH_VERSION 0\n")
        self.assertTrue(MODULE.tinyxml2_version_matches(good))
        self.assertTrue(MODULE.tinyxml2_version_matches(
            good.replace("\n", "\r\n").replace("#define ", "#  define\t")))
        for bad in (good.replace("PATCH_VERSION 0", "PATCH_VERSION 1"),
                    good.replace("#define TINYXML2_MINOR_VERSION 0\n", ""),
                    good + "#define TINYXML2_MAJOR_VERSION 9\n",
                    good + "#define TINYXML2_MAJOR_VERSION malformed\n",
                    good + "#define TINYXML2_MAJOR_VERSION(x) x\n",
                    good + "#define TINYXML2_MAJOR_VERSION/**/ 8\n",
                    good.replace("VERSION 9", "VERSION nine"),
                    "// #define TINYXML2_MAJOR_VERSION 9\n"
                    "#define TINYXML2_MINOR_VERSION 0\n#define TINYXML2_PATCH_VERSION 0\n"):
            with self.subTest(header=bad):
                self.assertFalse(MODULE.tinyxml2_version_matches(bad))

    def test_source_guards_delegate_before_identity_git(self):
        """Run all accepted source guards in order before identity Git queries."""
        calls = []
        patches = [mock.patch.object(MODULE.source_fetch, name,
                   side_effect=lambda *args, n=name: calls.append(n)) for name in
                   ("_validate_git_admin", "_validate_source_tree", "_validate_local_config")]
        responses = iter((MODULE.URL, MODULE.COMMIT, MODULE.COMMIT, "HEAD", ""))
        runner = lambda *args: (0, next(responses).encode())
        with mock.patch.object(MODULE, "_validate_chain"), \
                mock.patch.object(MODULE, "_owned_directory"), \
                patches[0], patches[1], patches[2]:
            MODULE.validate_source(Path("/source"), runner)
        self.assertEqual(calls, ["_validate_git_admin", "_validate_source_tree",
                                 "_validate_local_config"])

    def test_delegated_local_config_git_disables_replacements(self):
        """Disable replacement objects in the delegated guard's Git child."""
        observed = {}

        def local_config(_source):
            observed.update(MODULE.source_fetch.git_environment({}))

        responses = iter((MODULE.URL, MODULE.COMMIT, MODULE.COMMIT, "HEAD", ""))
        runner = lambda *args: (0, next(responses).encode())
        with mock.patch.object(MODULE, "_validate_chain"), \
                mock.patch.object(MODULE, "_owned_directory"), \
                mock.patch.object(MODULE.source_fetch, "_validate_git_admin"), \
                mock.patch.object(MODULE.source_fetch, "_validate_source_tree"), \
                mock.patch.object(MODULE.source_fetch, "_validate_local_config",
                                  side_effect=local_config):
            MODULE.validate_source(Path("/source"), runner)
        self.assertEqual(observed["GIT_NO_REPLACE_OBJECTS"], "1")

    def test_source_guard_failure_prevents_identity_git(self):
        """A delegated replacement or config rejection prevents identity Git."""
        runner = mock.Mock()
        with mock.patch.object(MODULE, "_validate_chain"), \
                mock.patch.object(MODULE, "_owned_directory"), \
                mock.patch.object(MODULE.source_fetch, "_validate_git_admin",
                    side_effect=MODULE.source_fetch.Blocked("packed replacement")):
            with self.assertRaises(MODULE.Blocked):
                MODULE.validate_source(Path("/source"), runner)
        runner.assert_not_called()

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

    def test_stage_report_records_bounded_output_evidence(self):
        """Store stage counts and digests with only a bounded excerpt."""
        plan = MODULE.build_plan(Path("/tmp/x"))
        ready = plan | {"status": "READY", "reason": ""}
        raw = b"x" * (MODULE.MAX_OUTPUT - 1)
        runner = mock.Mock(side_effect=[(0, b""), (0, raw), (0, raw), (0, raw)])
        with mock.patch.object(MODULE, "preflight", return_value=ready), \
                mock.patch.object(MODULE, "_write_report"), \
                mock.patch.object(MODULE, "validate_elf", return_value={}), \
                mock.patch.object(MODULE, "_cache_evidence", return_value={}), \
                mock.patch.object(Path, "mkdir"), \
                mock.patch.object(Path, "is_dir", return_value=True), \
                mock.patch.object(Path, "is_symlink", return_value=False):
            result = MODULE.execute(Path("/tmp/x"), runner=runner, clock=lambda: 0.0)
        stage = result["stages"][0]
        self.assertEqual(stage["output_bytes"], len(raw))
        self.assertEqual(stage["output_sha256"], __import__("hashlib").sha256(raw).hexdigest())
        self.assertEqual(len(stage["output_excerpt"]), MODULE.REPORT_EXCERPT)
        self.assertTrue(stage["output_truncated"])
        self.assertNotIn("output", stage)
        self.assertLess(len(__import__("json").dumps(result).encode()), MODULE.MAX_OUTPUT)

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

    def test_cache_requires_every_dependency_resolution(self):
        """An incomplete CMake cache cannot produce a passing build report."""
        with tempfile.TemporaryDirectory() as name:
            build = Path(name)
            (build / "CMakeCache.txt").write_text("fastcdr_DIR:PATH=/wrong\n")
            with self.assertRaises(MODULE.Blocked):
                MODULE._cache_evidence(build, build / "native")

    def test_cache_rejects_ros_fastdds_dependency_path(self):
        """Fast-CDR must resolve to the pinned native prefix, never the ROS stack."""
        with tempfile.TemporaryDirectory() as name:
            build, base = Path(name), Path(name) / "base"
            text = self._valid_cache(base).replace(
                str(base / "fastcdr2/install/lib/cmake/fastcdr"),
                "/opt/ros/humble/lib/cmake/fastcdr")
            (build / "CMakeCache.txt").write_text(text)
            with self.assertRaises(MODULE.Blocked):
                MODULE._cache_evidence(build, base)

    def test_complete_cache_resolutions_are_recorded(self):
        """All six pinned or system dependency resolutions are retained as evidence."""
        with tempfile.TemporaryDirectory() as name:
            build, base = Path(name), Path(name) / "base"
            (build / "CMakeCache.txt").write_text(self._valid_cache(base))
            evidence = MODULE._cache_evidence(build, base)
            self.assertIn("fastcdr_DIR", evidence)
            self.assertIn("SQLite3_LIBRARY", evidence)

    @staticmethod
    def _valid_cache(base):
        """Return a minimal cache fixture covering all audited dependencies."""
        return "\n".join((
            f"fastcdr_DIR:PATH={base / 'fastcdr2/install/lib/cmake/fastcdr'}",
            "foonathan_memory_DIR:PATH=/opt/ros/humble/lib/foonathan_memory/cmake",
            "Asio_INCLUDE_DIR:PATH=/usr/include",
            "TinyXML2_DIR:PATH=/usr/lib/x86_64-linux-gnu/cmake/tinyxml2",
            "OPENSSL_SSL_LIBRARY:FILEPATH=/usr/lib/x86_64-linux-gnu/libssl.so",
            "SQLite3_LIBRARY:FILEPATH=/usr/lib/x86_64-linux-gnu/libsqlite3.so", ""))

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
