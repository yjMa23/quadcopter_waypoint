"""Offline unit tests for the owner-only XRCE Agent native build runner."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest import mock

SCRIPT = Path(__file__).parents[2] / "scripts/landing/px4_xrce_agent_fastdds214_native_v1.py"
SPEC = importlib.util.spec_from_file_location("agent_native_tested", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class AgentNativeTests(unittest.TestCase):
    """Check frozen planning and fail-closed evidence helpers without native work."""

    def test_plan_is_pure_and_exact(self):
        """Build planning must not touch disk and must select the frozen profile."""
        repo = Path("/owner/fixture")
        before = MODULE.build_plan(repo)
        self.assertEqual(before, MODULE.build_plan(repo))
        command = before["commands"][0]
        self.assertIn("-DUAGENT_FAST_PROFILE=ON", command)
        self.assertIn("-DUAGENT_DISCOVERY_PROFILE=OFF", command)
        self.assertEqual(before["max_jobs"], 2)

    def test_plan_uses_expected_package_paths(self):
        """Configure must use only the three explicit audited package directories."""
        plan = MODULE.build_plan(Path("/r"))
        flags = plan["commands"][0]
        self.assertIn("-Dfastrtps_DIR=/r/.dual_ai_runtime/rl_campaign/native_builds/xrce_agent_v1/fastdds214_native/install/share/fastrtps/cmake", flags)
        self.assertIn("-Dfastcdr_DIR=/r/.dual_ai_runtime/rl_campaign/native_builds/xrce_agent_v1/fastcdr2/install/lib/cmake/fastcdr", flags)

    def test_cache_rejects_wrong_profile_path(self):
        """Cache validation must reject a dependency redirected elsewhere."""
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            (root / "CMakeCache.txt").write_text(
                "fastcdr_DIR:PATH=/wrong\nfastrtps_DIR:PATH=/wrong\n"
                "foonathan_memory_DIR:PATH=/wrong\n", encoding="utf-8")
            with self.assertRaises(MODULE.Blocked):
                MODULE._cache_evidence(root, root)

    def test_hash_mismatch_is_blocked(self):
        """A dependency whose bytes do not match its pin must be rejected."""
        with tempfile.TemporaryDirectory() as raw:
            artifact = Path(raw) / "artifact"
            artifact.write_bytes(b"wrong")
            with self.assertRaises(MODULE.Blocked):
                MODULE._require_hash(artifact, "0" * 64)

    def test_dependency_wrong_link_is_blocked(self):
        """Unexpected library link targets must never pass dependency validation."""
        with tempfile.TemporaryDirectory() as raw, mock.patch.object(MODULE, "_require_hash"):
            base = Path(raw)
            for relative in ("fastdds214_native/install/lib", "fastdds214_native/install/share/fastrtps/cmake", "fastcdr2/install/lib"):
                (base / relative).mkdir(parents=True)
            (base / "fastdds214_native/install/lib/libfastrtps.so").symlink_to("wrong")
            with self.assertRaises(MODULE.Blocked):
                MODULE.validate_dependencies(base)

    def test_legacy_fastcdr_is_blocked(self):
        """Any legacy Fast-CDR1 artifact must block even when audited hashes match."""
        with tempfile.TemporaryDirectory() as raw, mock.patch.object(MODULE, "_require_hash"):
            base = Path(raw)
            fd = base / "fastdds214_native/install/lib"
            cd = base / "fastdds214_native/install/share/fastrtps/cmake"
            fc = base / "fastcdr2/install/lib"
            for directory in (fd, cd, fc):
                directory.mkdir(parents=True)
            for path, target in ((fd / "libfastrtps.so", "libfastrtps.so.2.14"),
                                 (fd / "libfastrtps.so.2.14", "libfastrtps.so.2.14.5"),
                                 (fc / "libfastcdr.so", "libfastcdr.so.2"),
                                 (fc / "libfastcdr.so.2", "libfastcdr.so.2.2.0")):
                path.symlink_to(target)
            (fc / "libfastcdr.so.1").write_bytes(b"old")
            with self.assertRaisesRegex(MODULE.Blocked, "legacy"):
                MODULE.validate_dependencies(base)

    def test_source_identity_mismatch_is_blocked(self):
        """A checkout with a wrong commit must fail after guard validation."""
        answers = iter([MODULE.URL, "bad", MODULE.COMMIT, "HEAD", ""])
        with mock.patch.object(MODULE.source_guard, "_validate_git_admin"), \
             mock.patch.object(MODULE.source_guard, "_validate_source_tree"), \
             mock.patch.object(MODULE.source_guard, "_validate_local_config"), \
             mock.patch.object(MODULE, "_git", side_effect=lambda *args: next(answers)):
            with self.assertRaises(MODULE.Blocked):
                MODULE.validate_source(Path("/source"), mock.Mock())

    def test_preflight_missing_bwrap_writes_nothing(self):
        """Missing isolation must return BLOCKED without creating the output root."""
        with tempfile.TemporaryDirectory() as raw:
            repo = Path(raw)
            result = MODULE.preflight(repo, which=lambda name: None if name == "bwrap" else "/bin/x")
            self.assertEqual(result["status"], "BLOCKED")
            self.assertFalse(Path(result["output_root"]).exists())

    def test_install_requires_official_executable_name(self):
        """A fabricated executable name must not substitute for MicroXRCEAgent."""
        with tempfile.TemporaryDirectory() as raw:
            install = Path(raw)
            (install / "bin").mkdir()
            (install / "bin/agent").write_bytes(b"elf")
            with self.assertRaises(MODULE.Blocked):
                MODULE.validate_install(install, mock.Mock())

    def test_library_readelf_requires_fastdds_and_fastcdr2(self):
        """The installed Agent library must dynamically require both audited ABI majors."""
        with tempfile.TemporaryDirectory() as raw:
            install = Path(raw)
            (install / "bin").mkdir()
            (install / "lib").mkdir()
            (install / "bin/MicroXRCEAgent").write_bytes(b"elf")
            (install / "lib/libmicroxrcedds_agent.so.2.4").write_bytes(b"elf")
            runner = mock.Mock(return_value=(0, b"Dynamic section\n"))
            with self.assertRaisesRegex(MODULE.Blocked, "lacks"):
                MODULE.validate_install(install, runner)

    def test_output_limit_exception_is_preserved(self):
        """Bounded execution errors remain explicit BLOCKED results."""
        self.assertTrue(issubclass(MODULE.Blocked, RuntimeError))
        self.assertIn("output", str(MODULE.Blocked("stage output limit exceeded")))

    def test_preflight_reports_guard_exception(self):
        """Unexpected guard failures must be returned as BLOCKED evidence."""
        with tempfile.TemporaryDirectory() as raw, \
             mock.patch.object(MODULE, "_validate_chain", side_effect=RuntimeError("guard boom")):
            result = MODULE.preflight(Path(raw), which=lambda name: "/bin/x")
            self.assertEqual(result["status"], "BLOCKED")
            self.assertEqual(result["reason"], "guard boom")


if __name__ == "__main__":
    unittest.main()
