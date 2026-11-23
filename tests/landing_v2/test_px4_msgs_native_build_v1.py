"""Offline tests for the pinned px4_msgs native build runner."""

import importlib.util
import json
import shlex
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

SCRIPT = Path(__file__).parents[2] / "scripts/landing/px4_msgs_native_build_v1.py"
SPEC = importlib.util.spec_from_file_location("native_build", SCRIPT)
MOD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MOD)


class NativeBuildTests(unittest.TestCase):
    """Verify planning and execution policy without network or native builds."""

    def test_plan_is_deterministic_and_pinned(self):
        """Plan output is stable and contains the exact provenance pin."""
        root = Path("/tmp/example")
        self.assertEqual(MOD.build_plan(root), MOD.build_plan(root))
        self.assertEqual(MOD.build_plan(root)["source_commit"], MOD.SOURCE_COMMIT)

    def test_plan_has_closed_gates_and_zero_experiments(self):
        """Planning cannot qualify native or research execution."""
        plan = MOD.build_plan(Path("/tmp/example"))
        self.assertEqual(plan["native_messages_build"], "NOT_RUN")
        self.assertTrue(all(value == 0 for value in plan["experiments"].values()))

    def test_stable_json_round_trip(self):
        """Stable JSON is finite, sorted, and lossless."""
        plan = MOD.build_plan(Path("/tmp/example"))
        text = MOD._stable_json(plan)
        self.assertEqual(json.loads(text), plan)
        self.assertEqual(text, MOD._stable_json(plan))

    def test_plan_cli_does_not_create_root(self):
        """The default CLI prints a plan without filesystem writes."""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "absent"
            result = subprocess.run(["/usr/bin/python3", "-B", str(SCRIPT), "--work-root", str(root)],
                                    text=True, capture_output=True, check=False)
            self.assertEqual(result.returncode, 0)
            self.assertFalse(root.exists())
            self.assertEqual(json.loads(result.stdout), MOD.build_plan(root))

    def test_explicit_plan_cli_does_not_create_root(self):
        """Explicit --plan has the same no-op behavior as the default."""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "absent"
            result = subprocess.run(["/usr/bin/python3", "-B", str(SCRIPT), "--plan", "--work-root", str(root)],
                                    text=True, capture_output=True, check=False)
            self.assertEqual(result.returncode, 0)
            self.assertFalse(root.exists())

    def test_output_plan_writes_only_requested_file(self):
        """Plan output writes only the explicitly named target file."""
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "plan.json"
            root = Path(temp) / "absent"
            result = subprocess.run(["/usr/bin/python3", "-B", str(SCRIPT), "--output-plan", str(output),
                                     "--work-root", str(root)], capture_output=True, check=False)
            self.assertEqual(result.returncode, 0)
            self.assertEqual(json.loads(output.read_text()), MOD.build_plan(root))
            self.assertFalse(root.exists())

    def test_arbitrary_and_traversing_roots_are_rejected(self):
        """Validation rejects arbitrary paths and lexical traversal."""
        with self.assertRaises(ValueError):
            MOD._validate_root(Path("/tmp/other"))
        with self.assertRaises(ValueError):
            MOD._validate_root(MOD.OWNER_ROOT / ".." / "px4_msgs_v1")

    def test_symlink_root_is_rejected(self):
        """Validation rejects a symlink at the controlled leaf."""
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            real = base / "real"
            real.mkdir()
            link = base / "link"
            link.symlink_to(real, target_is_directory=True)
            with self.assertRaises(ValueError):
                MOD._validate_root(link, link)

    def test_unknown_root_entry_is_rejected(self):
        """Validation fails closed on unrecognized existing content."""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "px4_msgs_v1"
            root.mkdir()
            (root / "unknown").touch()
            with self.assertRaises(ValueError):
                MOD._validate_root(root, root)

    def test_nested_symlink_is_rejected(self):
        """Validation rejects redirection hidden below a recognized directory."""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "px4_msgs_v1"
            (root / "src").mkdir(parents=True)
            (root / "src/redirect").symlink_to(root.parent, target_is_directory=True)
            with self.assertRaises(ValueError):
                MOD._validate_root(root, root)

    def test_missing_prerequisite_is_blocked_without_writes(self):
        """A missing tool blocks before creating the workspace."""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "px4_msgs_v1"
            report = MOD.execute_build(root, allowed_root=root, which=lambda name: None,
                                       disk_usage=lambda path: SimpleNamespace(free=4 * 1024 ** 3))
            self.assertEqual(report["status"], "BLOCKED")
            self.assertFalse(root.exists())

    def test_existing_checkout_is_not_cloned_or_fetched(self):
        """An existing checkout is only inspected and then built."""
        with tempfile.TemporaryDirectory() as temp:
            root, calls = self._checkout(temp)
            self._execute(root, calls, artifact=True)
            flattened = " ".join(" ".join(call) for call in calls)
            self.assertNotIn("clone", flattened)
            self.assertNotIn("fetch", flattened)

    def test_wrong_sha_blocks_before_colcon(self):
        """A mismatched HEAD prevents every colcon invocation."""
        with tempfile.TemporaryDirectory() as temp:
            root, calls = self._checkout(temp)
            report = self._execute(root, calls, sha="0" * 40)
            self.assertEqual(report["status"], "BLOCKED")
            self.assertFalse(any("colcon" in " ".join(call) for call in calls))

    def test_build_command_timeout_and_worker_limit(self):
        """Build uses fixed Humble command, timeout, cwd, and worker limits."""
        with tempfile.TemporaryDirectory() as temp:
            root, calls = self._checkout(temp)
            observed = {}
            def run(command, **kwargs):
                calls.append(command)
                if command[:2] == ["git", "rev-parse"]:
                    return SimpleNamespace(returncode=0, stdout=MOD.SOURCE_COMMIT + "\n", stderr="")
                observed.update(kwargs)
                return SimpleNamespace(returncode=1, stdout="", stderr="failed")
            report = self._execute(root, calls, run=run)
            self.assertEqual(report["status"], "FAIL")
            self.assertEqual(observed["timeout"], 360)
            self.assertEqual(observed["cwd"], root)
            self.assertEqual(observed["env"]["CMAKE_BUILD_PARALLEL_LEVEL"], "2")
            self.assertIn("source /opt/ros/humble/setup.bash && colcon --log-base log build", calls[-1][2])

    def test_injected_build_argv_places_global_log_option_before_verb(self):
        """The assembled shell command places colcon's global option before build."""
        with tempfile.TemporaryDirectory() as temp:
            root, calls = self._checkout(temp)
            self._execute(root, calls)
            self.assertEqual(calls[1][:2], ["bash", "-lc"])
            argv = shlex.split(calls[1][2])
            colcon = argv.index("colcon")
            self.assertEqual(argv[colcon:colcon + 5], ["colcon", "--log-base", "log", "build",
                                                       "--packages-select"])
            self.assertEqual(argv.count("--log-base"), 1)

    def test_success_requires_real_artifact(self):
        """A zero build exit is still failure until the artifact exists."""
        with tempfile.TemporaryDirectory() as temp:
            root, calls = self._checkout(temp)
            report = self._execute(root, calls)
            self.assertEqual(report["status"], "FAIL")
            (root / "install/px4_msgs/share/px4_msgs").mkdir(parents=True)
            (root / "install/px4_msgs/share/px4_msgs/package.sh").touch()
            report = self._execute(root, [], artifact=True)
            self.assertEqual(report["status"], "PASS")
            self.assertEqual(report["native_px4_sih"], "NOT_RUN")

    def _checkout(self, temp):
        """Create a minimal fake existing checkout and call recorder."""
        root = Path(temp) / "px4_msgs_v1"
        (root / "src/px4_msgs/.git").mkdir(parents=True)
        return root, []

    def _execute(self, root, calls, sha=None, artifact=False, run=None):
        """Execute with fake tools, setup, disk, and subprocess results."""
        setup = root.parent / "setup.bash"
        setup.touch()
        if run is None:
            def run(command, **kwargs):
                calls.append(command)
                stdout = (MOD.SOURCE_COMMIT if sha is None else sha) + "\n" if command[:2] == ["git", "rev-parse"] else ""
                return SimpleNamespace(returncode=0, stdout=stdout, stderr="")
        return MOD.execute_build(root, run=run, which=lambda name: "/bin/" + name,
                                 disk_usage=lambda path: SimpleNamespace(free=4 * 1024 ** 3),
                                 setup_path=setup, allowed_root=root)


if __name__ == "__main__":
    unittest.main()
