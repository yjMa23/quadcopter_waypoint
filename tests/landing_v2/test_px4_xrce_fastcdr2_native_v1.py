"""Offline regressions for the guarded Fast-CDR 2 owner build helper."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

SCRIPT = Path(__file__).parents[2] / "scripts/landing/px4_xrce_fastcdr2_native_v1.py"
SPEC = importlib.util.spec_from_file_location("fastcdr2_native", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader
SPEC.loader.exec_module(MODULE)


class FastCdrNativeTests(unittest.TestCase):
    """Exercise safety behavior without network access or native compilation."""

    def _repo(self, temporary: str) -> Path:
        """Create a temporary repository-shaped directory for one test."""
        repo = Path(temporary) / "candidate"
        repo.mkdir()
        return repo

    def test_default_preflight_is_read_only(self) -> None:
        """A successful preflight must not create the staging hierarchy."""
        with tempfile.TemporaryDirectory() as temporary:
            repo = self._repo(temporary)
            usage = mock.Mock(free=MODULE.MIN_FREE + 1)
            result = MODULE.preflight(repo, which=lambda _: "/bin/true",
                                      disk_usage=lambda _: usage)
            self.assertEqual("READY", result["status"])
            self.assertFalse((repo / MODULE.RELATIVE_ROOT).exists())
            self.assertFalse(result["identity_verified"])
            self.assertFalse(result["build_verified"])

    def test_wrong_commit_never_claims_source_or_build(self) -> None:
        """A peeled identity mismatch must leave verification fields false."""
        with tempfile.TemporaryDirectory() as temporary:
            repo = self._repo(temporary)
            def runner(argv, cwd, timeout, env):
                if argv[:2] == ["git", "-c"] and "init" in argv:
                    (Path(cwd) / ".git").mkdir()
                    (Path(cwd) / ".git" / "config").write_text("", encoding="utf-8")
                if "show-ref" in argv:
                    return 0, f"{MODULE.COMMIT} refs/tags/{MODULE.TAG}\n".encode()
                return 0, b""
            with mock.patch.object(MODULE, "_validate_git_state"), \
                 mock.patch.object(MODULE, "_git", side_effect=["", MODULE.URL, "0" * 40]):
                result = MODULE.execute(repo, runner=runner, which=lambda _: "/bin/true",
                                        disk_usage=lambda _: mock.Mock(free=MODULE.MIN_FREE + 1))
            self.assertIn("mismatch", result["reason"])
            self.assertFalse(result["identity_verified"])
            self.assertFalse(result["source_verified"])
            self.assertFalse(result["build_verified"])

    def test_fresh_execute_fetches_verifies_and_builds(self) -> None:
        """A fresh mocked repository must fetch before a fully verified PASS."""
        with tempfile.TemporaryDirectory() as temporary:
            repo = self._repo(temporary)
            commands = []

            def runner(argv, cwd, timeout, env):
                """Model Git/CMake effects locally without network access or compilation."""
                commands.append(list(argv))
                path = Path(cwd)
                if "init" in argv:
                    (path / ".git").mkdir()
                    (path / ".git" / "config").write_text("", encoding="utf-8")
                if "show-ref" in argv:
                    return 1, b""
                if argv[:2] == ["cmake", "--install"]:
                    install = repo / MODULE.RELATIVE_ROOT / MODULE.INSTALL_NAME
                    (install / "lib" / "cmake" / "fastcdr").mkdir(parents=True)
                    (install / "lib" / "libfastcdr.so").touch()
                    (install / "include" / "fastcdr").mkdir(parents=True)
                return 0, b""

            with mock.patch.object(MODULE, "_validate_git_state"), \
                 mock.patch.object(MODULE, "_git",
                                   side_effect=[MODULE.URL, MODULE.COMMIT, MODULE.COMMIT]):
                result = MODULE.execute(repo, runner=runner, which=lambda _: "/bin/true",
                                        disk_usage=lambda _: mock.Mock(free=MODULE.MIN_FREE + 1))

            self.assertEqual("PASS", result["status"])
            self.assertTrue(result["identity_verified"])
            self.assertTrue(result["source_verified"])
            self.assertTrue(result["build_verified"])
            fetches = [argv for argv in commands if "fetch" in argv]
            self.assertEqual(1, len(fetches))
            self.assertIn(f"refs/tags/{MODULE.TAG}:refs/tags/{MODULE.TAG}", fetches[0])

    def test_symlink_ancestor_is_rejected(self) -> None:
        """A symlink anywhere in the fixed staging ancestry is unsafe."""
        with tempfile.TemporaryDirectory() as temporary:
            repo = self._repo(temporary)
            target = repo / "target"
            target.mkdir()
            (repo / ".dual_ai_runtime").symlink_to(target, target_is_directory=True)
            result = MODULE.preflight(repo, which=lambda _: "/bin/true",
                                      disk_usage=lambda _: mock.Mock(free=MODULE.MIN_FREE + 1))
            self.assertEqual("BLOCKED", result["status"])
            self.assertIn("symlink", result["reason"])

    def test_runner_timeout_and_output_cap(self) -> None:
        """The real supervisor bounds time and combined child output offline."""
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(MODULE.Blocked, "timeout"):
                MODULE.run_bounded([sys.executable, "-c", "import time; time.sleep(3)"],
                                   Path(temporary), 0.05)
            with self.assertRaisesRegex(MODULE.Blocked, "output limit"):
                MODULE.run_bounded([sys.executable, "-c", "import os; os.write(1,b'x'*32)"],
                                   Path(temporary), 2, max_output=8)

    def test_environment_and_cmake_are_isolated(self) -> None:
        """Ambient injection is removed and CMake remains offline and two-job bounded."""
        env = MODULE.isolated_environment({"PATH": "/bin", "GIT_DIR": "/bad",
                                           "HTTPS_PROXY": "http://bad", "CMAKE_PREFIX_PATH": "/bad"})
        self.assertNotIn("GIT_DIR", env)
        self.assertNotIn("HTTPS_PROXY", env)
        self.assertNotIn("CMAKE_PREFIX_PATH", env)
        self.assertEqual("2", env["CMAKE_BUILD_PARALLEL_LEVEL"])
        source = SCRIPT.read_text(encoding="utf-8")
        self.assertIn("FETCHCONTENT_FULLY_DISCONNECTED=ON", source)
        self.assertIn('["cmake", "--build", str(build), "--parallel", str(MAX_JOBS)]', source)


if __name__ == "__main__":
    unittest.main()
