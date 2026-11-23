"""Offline tests for the bounded PX4 SIH owner runner; no PX4 is launched."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

MODULE_PATH = Path(__file__).parents[2] / "scripts/landing/px4_sih_bounded_smoke_v1.py"
SPEC = importlib.util.spec_from_file_location("px4_sih_bounded_smoke_v1", MODULE_PATH)
runner = importlib.util.module_from_spec(SPEC)
assert SPEC.loader
SPEC.loader.exec_module(runner)


class BoundedSihTests(unittest.TestCase):
    """Exercise filesystem gates and synthetic subprocess supervision offline."""

    def setUp(self) -> None:
        """Create a minimal valid-looking pinned tree using the Python ELF only."""
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.source = self.root / "source"
        self.build = self.source / "build"
        self.binary = self.build / "bin/px4"
        self.rootfs = self.build / "etc"
        self.target = self.root / "target"
        (self.source / ".git").mkdir(parents=True)
        (self.source / ".git/HEAD").write_text(runner.SOURCE_COMMIT + "\n", encoding="ascii")
        self.binary.parent.mkdir(parents=True)
        self.binary.write_bytes(Path(sys.executable).read_bytes())
        self.binary.chmod(0o755)
        (self.rootfs / "init.d-posix").mkdir(parents=True)
        (self.rootfs / "init.d-posix/rcS").write_text("", encoding="utf-8")
        self.target.mkdir()
        (self.build / "CMakeCache.txt").write_text("CMAKE_GENERATOR:INTERNAL=Ninja\n", encoding="utf-8")
        self.digest = hashlib.sha256(self.binary.read_bytes()).hexdigest()

    def tearDown(self) -> None:
        """Release the isolated temporary test tree."""
        self.temporary.cleanup()

    def gate(self, **changes):
        """Run preflight against the synthetic tree with runtime probes disabled."""
        arguments = dict(source=self.source, build=self.build, binary=self.binary,
                         rootfs=self.rootfs, target=self.target, check_runtime=False,
                         expected_sha256=self.digest)
        arguments.update(changes)
        return runner.preflight(**arguments)

    def synthetic(self, code: str, seconds: float = 1.0, cap: int = 4096):
        """Supervise a synthetic Python child with fixed offline limits."""
        environment = {"PATH": "", "PYTHONUNBUFFERED": "1"}
        return runner.supervise([sys.executable, "-c", code], self.target, environment,
                                max_seconds=seconds, max_output_bytes=cap)

    def prepare(self, target: Path | None = None):
        """Run provisioning with the temporary directory treated as the pinned root."""
        selected = target or self.root / "bounded_smoke_v1"
        with mock.patch.object(runner, "OWNER_ROOT", self.root), \
                mock.patch.object(runner, "TARGET", self.root / "bounded_smoke_v1"):
            return runner.prepare_target(self.root, selected)

    def stubborn_tree(self) -> str:
        """Return a fake parent that creates a TERM-ignoring pipe holder."""
        return ("import os,signal,time\n"
                "signal.signal(signal.SIGTERM,signal.SIG_IGN)\n"
                "if os.fork()==0:\n time.sleep(10)\n"
                "else:\n os.write(1,b'ready')\n time.sleep(10)\n")

    def test_import_is_safe_and_default_is_preflight(self) -> None:
        """Import must not launch a child and empty CLI arguments select preflight."""
        self.assertFalse(runner.parse_args([]).execute)
        empty_proc = self.root / "empty-proc"
        empty_proc.mkdir()
        self.assertEqual([], runner._process_collisions(empty_proc))

    def test_contract_is_direct_noninteractive_px4(self) -> None:
        """The command uses direct -d, instance zero, and the pinned airframe."""
        contract = runner.command_contract(self.binary, self.rootfs, self.target)
        self.assertEqual("-d", contract["argv"][1])
        self.assertEqual(["-i", "0"], contract["argv"][-2:])
        self.assertEqual("10040", contract["environment"]["PX4_SYS_AUTOSTART"])
        self.assertTrue(contract["start_new_session"])

    def test_valid_preflight_never_promotes_runtime(self) -> None:
        """A passing filesystem preflight remains explicitly NOT_QUALIFIED."""
        report = self.gate()
        self.assertEqual("QUALIFIED", report["status"])
        self.assertEqual("NOT_QUALIFIED", report["verdict"])

    def test_wrong_commit_and_hash_block(self) -> None:
        """Either pinned identity mismatch blocks execution."""
        report = self.gate(expected_commit="0" * 40, expected_sha256="0" * 64)
        self.assertIn("source commit mismatch", report["errors"])
        self.assertIn("binary SHA-256 mismatch", report["errors"])

    def test_symlink_binary_blocks(self) -> None:
        """A symlinked binary is rejected even when its target is executable."""
        link = self.build / "bin/link"
        link.symlink_to(self.binary)
        report = self.gate(binary=link)
        self.assertEqual("BLOCKED", report["status"])

    def test_non_elf_binary_blocks(self) -> None:
        """An executable regular file without ELF magic is rejected."""
        self.binary.write_bytes(b"#!/bin/sh\n")
        self.binary.chmod(0o755)
        report = self.gate(expected_sha256=hashlib.sha256(self.binary.read_bytes()).hexdigest())
        self.assertIn("binary is not ELF", report["errors"])

    def test_invalid_rootfs_and_generator_block(self) -> None:
        """Missing startup rootfs content and a foreign generator both block."""
        (self.rootfs / "init.d-posix/rcS").unlink()
        (self.build / "CMakeCache.txt").write_text("CMAKE_GENERATOR:INTERNAL=Unix Makefiles\n")
        report = self.gate()
        self.assertTrue(any("rootfs" in error for error in report["errors"]))
        self.assertTrue(any("generator" in error for error in report["errors"]))

    def test_process_collision_parser(self) -> None:
        """Synthetic proc cmdlines identify PX4 and Agent collisions."""
        proc = self.root / "proc"
        (proc / "22").mkdir(parents=True)
        (proc / "22/cmdline").write_bytes(b"/tmp/px4\0-d\0")
        self.assertEqual(22, runner._process_collisions(proc)[0]["pid"])

    def test_combined_channel_flood_is_capped_exactly(self) -> None:
        """Both channels share one hard retained-byte budget."""
        result = self.synthetic("import os\nos.write(1,b'a'*5000)\nos.write(2,b'b'*5000)\n", cap=1024)
        self.assertEqual("output_budget", result["stop_reason"])
        self.assertEqual(1024, result["bytes_retained"]["total"])
        self.assertTrue(result["truncated"])

    def test_timeout_is_bounded_and_not_pass(self) -> None:
        """A quiet hung child expires and cannot qualify SIH."""
        started = time.monotonic()
        result = self.synthetic("import time\ntime.sleep(10)\n", seconds=0.15)
        self.assertLess(time.monotonic() - started, 2.0)
        self.assertEqual("timeout", result["stop_reason"])
        self.assertEqual("NOT_QUALIFIED", result["verdict"])

    def test_normal_early_exit_is_not_success(self) -> None:
        """Zero exit without internal evidence is not a SIH pass."""
        result = self.synthetic("print('started')")
        self.assertEqual(0, result["returncode"])
        self.assertEqual("NOT_QUALIFIED", result["verdict"])

    def test_false_sih_success_is_rejected(self) -> None:
        """Contradictory fabricated-looking markers override matching words."""
        result = self.synthetic("print('simulator_sih simulator connected step=2 FAKE')")
        self.assertTrue(result["evidence"]["contradictory"])
        self.assertFalse(result["evidence"]["passed"])

    def test_all_expected_marker_words_cannot_pass(self) -> None:
        """A synthetic transcript cannot authenticate internal SIH progression."""
        result = self.synthetic(
            "print('simulator_sih: simulator connected; time=10 step=2 update=3')")
        self.assertTrue(result["evidence"]["console_clues_complete"])
        self.assertFalse(result["evidence"]["authenticated_internal_progression"])
        self.assertFalse(result["evidence"]["passed"])
        self.assertEqual("NOT_QUALIFIED", result["verdict"])

    def test_hanging_descendant_is_killed(self) -> None:
        """A TERM-ignoring descendant retaining pipes is removed with group KILL."""
        code = ("import os,signal,time\n"
                "if os.fork()==0:\n signal.signal(signal.SIGTERM,signal.SIG_IGN); time.sleep(10)\n"
                "else:\n time.sleep(.05)\n")
        result = self.synthetic(code, seconds=0.15)
        self.assertIn("SIGKILL", result["termination_trace"])
        self.assertTrue(result["cleanup"]["complete"])

    def test_selector_failure_cleans_stubborn_session(self) -> None:
        """A register exception kills the launched session and is reported."""
        real_selector = runner.selectors.DefaultSelector()

        def fail_register(*args, **kwargs):
            """Allow the fake child to fork before injecting registration failure."""
            time.sleep(0.1)
            raise RuntimeError("injected register failure")

        with mock.patch.object(real_selector, "register", side_effect=fail_register), \
                mock.patch.object(runner.selectors, "DefaultSelector", return_value=real_selector):
            result = self.synthetic(self.stubborn_tree())
        self.assertEqual("supervision_error", result["stop_reason"])
        self.assertEqual("RuntimeError", result["exception"]["type"])
        self.assertIn("SIGKILL", result["termination_trace"])
        self.assertIsNotNone(result["returncode"])
        self.assertTrue(result["cleanup"]["complete"])
        self.assertLessEqual(result["bytes_retained"]["total"], 4096)

    def test_supervision_error_from_select_is_bounded(self) -> None:
        """A select exception cannot escape or leave the synthetic tree alive."""
        real_selector = runner.selectors.DefaultSelector()

        def fail_select(*args, **kwargs):
            """Delay fault injection until the descendant has joined the session."""
            time.sleep(0.1)
            raise OSError("injected select failure")

        with mock.patch.object(real_selector, "select", side_effect=fail_select), \
                mock.patch.object(runner.selectors, "DefaultSelector", return_value=real_selector):
            result = self.synthetic(self.stubborn_tree())
        self.assertEqual("OSError", result["exception"]["type"])
        self.assertIn("SIGKILL", result["termination_trace"])
        self.assertTrue(result["cleanup"]["complete"])
        self.assertLess(result["duration_seconds"], 2.0)

    def test_read_failure_cleans_stubborn_session(self) -> None:
        """An os.read exception is structured after TERM/KILL cleanup."""
        with mock.patch.object(runner, "_read_pipe", side_effect=OSError("injected read failure")):
            result = self.synthetic(self.stubborn_tree())
        self.assertEqual("supervision_error", result["stop_reason"])
        self.assertEqual("OSError", result["exception"]["type"])
        self.assertIn("SIGKILL", result["termination_trace"])
        self.assertTrue(result["cleanup"]["complete"])
        self.assertLessEqual(result["bytes_retained"]["total"], 4096)

    def test_spawn_failure_does_not_stop_any_group(self) -> None:
        """A Popen failure returns JSON-safe state without unrelated cleanup."""
        with mock.patch.object(runner.subprocess, "Popen", side_effect=OSError("spawn denied")), \
                mock.patch.object(runner, "_stop_group") as stop_group:
            result = self.synthetic("pass")
        stop_group.assert_not_called()
        self.assertFalse(result["process_started"])
        self.assertEqual("NOT_QUALIFIED", result["verdict"])
        self.assertEqual([], result["termination_trace"])
        self.assertEqual([], result["cleanup"]["remaining_session_members"])
        json.loads(runner.stable_json(result))

    def test_selector_close_failure_is_structured(self) -> None:
        """A close fault is retained as a supervision error, not raised."""
        real_selector = runner.selectors.DefaultSelector()

        def fail_close():
            """Close the real descriptor before injecting the synthetic fault."""
            real_selector.__class__.close(real_selector)
            raise OSError("injected close failure")

        with mock.patch.object(real_selector, "close", side_effect=fail_close), \
                mock.patch.object(runner.selectors, "DefaultSelector", return_value=real_selector):
            result = self.synthetic("print('done')")
        self.assertEqual("supervision_error", result["stop_reason"])
        self.assertEqual("OSError", result["exception"]["type"])
        self.assertTrue(result["cleanup"]["complete"])

    def test_stable_json_is_canonical(self) -> None:
        """Canonical reports have sorted compact keys and a terminal newline."""
        encoded = runner.stable_json({"z": 1, "a": 2})
        self.assertEqual('{"a":2,"z":1}\n', encoded)
        self.assertEqual({"a": 2, "z": 1}, json.loads(encoded))

    def test_prepare_target_creates_restrictive_empty_directory(self) -> None:
        """Explicit preparation creates exactly one empty 0700 leaf."""
        target = self.root / "bounded_smoke_v1"
        report = self.prepare(target)
        self.assertEqual("CREATED", report["status"])
        self.assertEqual(0o700, target.stat().st_mode & 0o777)
        self.assertEqual([], list(target.iterdir()))
        self.assertEqual("NOT_QUALIFIED", report["verdict"])

    def test_prepare_target_safe_reentry_is_already_prepared(self) -> None:
        """Only a safe empty owner directory receives ALREADY_PREPARED."""
        target = self.root / "bounded_smoke_v1"
        target.mkdir(mode=0o700)
        self.assertEqual("ALREADY_PREPARED", self.prepare(target)["status"])

    def test_prepare_target_creation_race_blocks(self) -> None:
        """A competing creator blocks even when it installs a directory."""
        target = self.root / "bounded_smoke_v1"
        real_mkdir = os.mkdir

        def race(*args, **kwargs):
            """Simulate another actor winning the leaf creation race."""
            real_mkdir(*args, **kwargs)
            raise FileExistsError("race")

        with mock.patch.object(runner.os, "mkdir", side_effect=race):
            report = self.prepare(target)
        self.assertEqual("BLOCKED", report["status"])
        self.assertTrue(any("raced" in error for error in report["errors"]))

    def test_prepare_target_parent_replacement_race_blocks(self) -> None:
        """Replacing the owner-root pathname after open fails the stable-parent gate."""
        target = self.root / "bounded_smoke_v1"
        displaced = self.root.with_name(self.root.name + "-displaced")
        real_open = os.open
        replaced = False

        def replace_parent(path, flags, *args, **kwargs):
            """Open the verified root, then substitute its pathname before creation."""
            nonlocal replaced
            descriptor = real_open(path, flags, *args, **kwargs)
            if Path(path) == self.root and not replaced:
                replaced = True
                self.root.rename(displaced)
                self.root.mkdir()
            return descriptor

        try:
            with mock.patch.object(runner.os, "open", side_effect=replace_parent):
                report = self.prepare(target)
        finally:
            self.root.rmdir()
            displaced.rename(self.root)
        self.assertEqual("BLOCKED", report["status"])
        self.assertTrue(any("owner root changed" in error for error in report["errors"]))

    def test_prepare_target_leaf_replacement_race_blocks(self) -> None:
        """Replacing the target after no-follow open fails its inode identity gate."""
        target = self.root / "bounded_smoke_v1"
        target.mkdir(mode=0o700)
        displaced = self.root / "displaced-target"
        real_open = os.open
        replaced = False

        def replace_target(path, flags, *args, **kwargs):
            """Open the target descriptor, then replace the named leaf."""
            nonlocal replaced
            descriptor = real_open(path, flags, *args, **kwargs)
            if path == runner.TARGET.name and not replaced:
                replaced = True
                target.rename(displaced)
                target.mkdir(mode=0o700)
            return descriptor

        with mock.patch.object(runner.os, "open", side_effect=replace_target):
            report = self.prepare(target)
        self.assertEqual("BLOCKED", report["status"])
        self.assertIn("target changed while opening", report["errors"])

    def test_prepare_target_rejects_nonempty_directory(self) -> None:
        """Provisioning never cleans or accepts an occupied target."""
        target = self.root / "bounded_smoke_v1"
        target.mkdir(mode=0o700)
        (target / "foreign").write_text("keep", encoding="utf-8")
        self.assertEqual("BLOCKED", self.prepare(target)["status"])
        self.assertTrue((target / "foreign").exists())

    def test_prepare_target_rejects_symlink(self) -> None:
        """A target symlink is rejected without following or replacing it."""
        destination = self.root / "destination"
        destination.mkdir()
        target = self.root / "bounded_smoke_v1"
        target.symlink_to(destination, target_is_directory=True)
        self.assertEqual("BLOCKED", self.prepare(target)["status"])
        self.assertTrue(target.is_symlink())

    def test_prepare_target_rejects_wrong_permissions(self) -> None:
        """An existing directory must have exact owner-only permissions."""
        target = self.root / "bounded_smoke_v1"
        target.mkdir(mode=0o755)
        report = self.prepare(target)
        self.assertEqual("BLOCKED", report["status"])
        self.assertEqual(0o755, target.stat().st_mode & 0o777)

    def test_prepare_target_rejects_foreign_path(self) -> None:
        """The API cannot provision a different leaf under the owner root."""
        foreign = self.root / "foreign"
        self.assertEqual("BLOCKED", self.prepare(foreign)["status"])
        self.assertFalse(foreign.exists())

    def test_preflight_and_execute_never_create_target(self) -> None:
        """Read-only preflight and execute do not invoke directory creation."""
        self.target.rmdir()
        with mock.patch.object(Path, "mkdir") as mkdir:
            self.assertEqual("BLOCKED", self.gate()["status"])
            with mock.patch.object(runner, "preflight", return_value={
                    "status": "BLOCKED", "mode": "PREFLIGHT", "verdict": "NOT_QUALIFIED"}):
                runner.execute()
        mkdir.assert_not_called()


if __name__ == "__main__":
    unittest.main()
