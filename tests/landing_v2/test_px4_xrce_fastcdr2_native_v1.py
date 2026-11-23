"""Offline regressions for the guarded Fast-CDR 2 owner build helper."""
from __future__ import annotations

import importlib.util
import os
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

    def _source(self, repo: Path) -> Path:
        """Create a minimal preserved source tree suitable for pre-Git audit tests."""
        source = repo / MODULE.RELATIVE_ROOT / MODULE.SOURCE_NAME
        (source / ".git" / "objects").mkdir(parents=True)
        (source / ".git" / "refs").mkdir()
        (source / ".git" / "HEAD").write_text("ref: refs/heads/staging\n", encoding="utf-8")
        (source / ".git" / "config").write_text("[core]\n\trepositoryformatversion = 0\n",
                                                 encoding="utf-8")
        return source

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
                if argv[0] == "git" and "init" in argv:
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
                if "cmake" in argv and "--install" in argv:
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

            sandboxed = [argv for argv in commands if argv and argv[0] == "bwrap"]
            self.assertEqual(4, len(sandboxed))
            for argv in sandboxed:
                self.assertEqual(["bwrap", "--unshare-net", "--ro-bind", "/", "/"], argv[:5])
                self.assertIn("--tmpfs", argv)
                self.assertIn("--die-with-parent", argv)
                self.assertNotIn("--share-net", argv)
            cmake_commands = [argv for argv in sandboxed if "cmake" in argv]
            self.assertEqual(3, len(cmake_commands))
            self.assertTrue(all(entry["timeout"] == MODULE.BUILD_TIMEOUT
                                for entry in result["commands"] if "cmake" in entry["argv"]))
            self.assertIn("--parallel", cmake_commands[1])
            self.assertIn(str(MODULE.MAX_JOBS), cmake_commands[1])

    def test_real_git_preflight_preserves_index(self) -> None:
        """Real offline Git reads must preserve index bytes and important metadata."""
        with tempfile.TemporaryDirectory() as temporary:
            repo = self._repo(temporary)
            source = repo / MODULE.RELATIVE_ROOT / MODULE.SOURCE_NAME
            source.mkdir(parents=True)
            env = MODULE.isolated_environment({"PATH": "/usr/bin:/bin"})
            subprocess.run(["git", "init", "--initial-branch=staging", "."], cwd=source,
                           env=env, check=True, stdout=subprocess.DEVNULL)
            subprocess.run(["git", "config", "user.name", "Offline Test"], cwd=source,
                           env=env, check=True)
            subprocess.run(["git", "config", "user.email", "offline@example.invalid"], cwd=source,
                           env=env, check=True)
            (source / "README").write_text("offline\n", encoding="utf-8")
            subprocess.run(["git", "add", "README"], cwd=source, env=env, check=True)
            subprocess.run(["git", "commit", "-m", "fixture"], cwd=source, env=env,
                           check=True, stdout=subprocess.DEVNULL)
            subprocess.run(["git", "config", "--unset", "user.name"], cwd=source,
                           env=env, check=True)
            subprocess.run(["git", "config", "--unset", "user.email"], cwd=source,
                           env=env, check=True)
            subprocess.run(["git", "remote", "add", "origin", MODULE.URL], cwd=source,
                           env=env, check=True)
            subprocess.run(["git", "config", "remote.origin.fetch",
                            f"+refs/tags/{MODULE.TAG}:refs/tags/{MODULE.TAG}"], cwd=source,
                           env=env, check=True)
            index = source / ".git" / "index"
            before = (index.read_bytes(), index.stat().st_mtime_ns, index.stat().st_ctime_ns,
                      index.stat().st_mode, index.stat().st_size, index.stat().st_ino)
            seen = []

            def runner(argv, cwd, timeout, child_env):
                """Record and execute only isolated local Git reads."""
                seen.append((list(argv), dict(child_env)))
                return MODULE.run_bounded(argv, cwd, timeout, child_env)

            self.assertFalse(MODULE._tag_exists(source, runner))
            result = MODULE.preflight(repo, which=lambda _: "/usr/bin/true",
                                      disk_usage=lambda _: mock.Mock(free=MODULE.MIN_FREE + 1),
                                      runner=runner)
            after = (index.read_bytes(), index.stat().st_mtime_ns, index.stat().st_ctime_ns,
                     index.stat().st_mode, index.stat().st_size, index.stat().st_ino)
            self.assertEqual("READY", result["status"], result["reason"])
            self.assertEqual(before, after)
            self.assertTrue(seen)
            self.assertTrue(all("--no-optional-locks" in argv and
                                child_env.get("GIT_OPTIONAL_LOCKS") == "0"
                                for argv, child_env in seen))

    def test_audit_rejects_injections_before_git(self) -> None:
        """Filesystem injections must fail before the first Git runner invocation."""
        cases = ("packed", "alternates", "hook", "nested_git", "source_symlink",
                 "special", "hardlink", "partial_git", "unexpected_config")
        for case in cases:
            with self.subTest(case=case), tempfile.TemporaryDirectory() as temporary:
                repo = self._repo(temporary)
                source = self._source(repo)
                if case == "packed":
                    (source / ".git" / "packed-refs").write_text(
                        "0" * 40 + " refs/replace/" + "1" * 40 + "\n", encoding="utf-8")
                elif case == "alternates":
                    path = source / ".git" / "objects" / "info"
                    path.mkdir(parents=True)
                    (path / "alternates").write_text("/outside\n", encoding="utf-8")
                elif case == "hook":
                    path = source / ".git" / "hooks"
                    path.mkdir()
                    (path / "pre-commit").write_text("blocked", encoding="utf-8")
                elif case == "nested_git":
                    (source / "sub" / ".git").mkdir(parents=True)
                elif case == "source_symlink":
                    (source / "link").symlink_to("README")
                elif case == "special":
                    os.mkfifo(source / "fifo")
                elif case == "hardlink":
                    original = source / "one"
                    original.write_text("x", encoding="utf-8")
                    (source / "two").hardlink_to(original)
                elif case == "partial_git":
                    (source / ".git" / "HEAD").unlink()
                else:
                    with (source / ".git" / "config").open("a", encoding="utf-8") as stream:
                        stream.write("\n[credential]\n\thelper = unsafe\n")
                runner = mock.Mock(side_effect=AssertionError("Git must not run"))
                result = MODULE.preflight(repo, which=lambda _: "/usr/bin/true",
                                          disk_usage=lambda _: mock.Mock(free=MODULE.MIN_FREE + 1),
                                          runner=runner)
                self.assertEqual("BLOCKED", result["status"])
                runner.assert_not_called()

    def test_missing_bwrap_fails_without_native_fallback(self) -> None:
        """Execution must fail closed when bubblewrap is unavailable."""
        with tempfile.TemporaryDirectory() as temporary:
            repo = self._repo(temporary)
            runner = mock.Mock()
            result = MODULE.execute(repo, runner=runner,
                                    which=lambda tool: None if tool == "bwrap" else "/bin/true",
                                    disk_usage=lambda _: mock.Mock(free=MODULE.MIN_FREE + 1))
            self.assertEqual("BLOCKED", result["status"])
            self.assertIn("bwrap", result["reason"])
            runner.assert_not_called()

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
