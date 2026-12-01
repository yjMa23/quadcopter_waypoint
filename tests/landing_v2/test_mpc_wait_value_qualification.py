"""Software-only checks for the direct observed-acquisition production core."""
import importlib.util
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).parents[2]
SPEC = importlib.util.spec_from_file_location(
    "observed_owner", ROOT / "scripts/landing/mpc_wait_value_qualification_owner.py")
OWNER = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = OWNER
SPEC.loader.exec_module(OWNER)
GENERATOR_SPEC = importlib.util.spec_from_file_location(
    "observed_generator", ROOT / "scripts/landing/generate_mpc_wait_value_qualification_inputs.py")
GENERATOR = importlib.util.module_from_spec(GENERATOR_SPEC)
GENERATOR_SPEC.loader.exec_module(GENERATOR)


class Plant:
    """Expose the real production plant shape without physics or file writes."""
    def __init__(self, fatal_tick=None):
        """Initialize tick state and an optional post-advance fatal boundary."""
        self.tick, self.fatal_tick, self.controls = 0, fatal_tick, []

    def advance(self, command):
        """Retain the applied command and return a solved-tick record."""
        self.controls.append(command["control"])
        self.tick += 1
        return {"tick": self.tick, "fatal": self.tick == self.fatal_tick}

    def observe(self):
        """Return the currently arrived packet."""
        return {"tick": self.tick}


class Session:
    """Return prescribed responses through the real observe boundary."""
    def __init__(self, responses):
        """Retain responses and causal calls."""
        self.responses, self.calls = iter(responses), []

    def observe(self, observation, prior):
        """Record one causal request and return its response."""
        self.calls.append((observation, list(prior)))
        return next(self.responses)


class ObservedLoopTest(unittest.TestCase):
    """Check ordering, prefix retention, validation, and exact boundaries."""
    def run_loop(self, responses, cap=99, fatal_tick=None):
        """Run the production function with traceable reservation callbacks."""
        plant, session, events, ticks, solves = Plant(fatal_tick), Session(responses), [], [], []
        def reserve_command(tick):
            """Reject before the actual operation at the exact cap."""
            if tick >= cap:
                raise RuntimeError("cap")
            events.append(("command", tick))
        def reserve_solver(tick):
            """Trace the solver pre-reservation."""
            events.append(("solver", tick))
        OWNER.run_observed_periods(plant, session, [.27, 0, 0, 0], 2, reserve_command,
                                   reserve_solver, lambda record, observed: ticks.append((record, observed)),
                                   lambda observation, prior, response: solves.append(response),
                                   lambda: events.append(("deadline", plant.tick)))
        return plant, session, events, ticks, solves

    def test_two_periods_use_ticks_one_and_six_and_update_prior(self):
        """Apply one prime plus two five-tick responses with a causal prior update."""
        first = {"control": [.2, 0, 0, 0]}
        second = {"control": [.1, 0, 0, 0]}
        plant, session, _, ticks, solves = self.run_loop([first, second])
        self.assertEqual(plant.tick, 11)
        self.assertEqual([call[0]["tick"] for call in session.calls], [1, 6])
        self.assertEqual(session.calls[1][1], first["control"])
        self.assertEqual(len(ticks), 11)
        self.assertEqual(solves, [first, second])

    def test_null_stops_after_prime_and_invalid_controls_fail(self):
        """Never fabricate null control and reject malformed or non-finite output."""
        plant, _, _, ticks, _ = self.run_loop([{"control": None}])
        self.assertEqual((plant.tick, len(ticks)), (1, 1))
        for control in ([1, 2, 3], [1, 2, 3, float("nan")]):
            with self.assertRaises(ValueError):
                self.run_loop([{"control": control}])

    def test_command_cap_and_fatal_preserve_exact_prefix(self):
        """Block cap+1 before advance and retain the fatal tick callback."""
        with self.assertRaises(RuntimeError):
            self.run_loop([{"control": [.2, 0, 0, 0]}], cap=4)
        plant, session, ticks = Plant(3), Session([{"control": [.2, 0, 0, 0]}]), []
        with self.assertRaisesRegex(RuntimeError, "fatal"):
            OWNER.run_observed_periods(plant, session, [.27, 0, 0, 0], 1, lambda tick: None,
                                       lambda tick: None,
                                       lambda record, observed: ticks.append((record, observed)),
                                       lambda observation, prior, response: None, lambda: None)
        self.assertEqual(plant.tick, 3)
        self.assertEqual(len(ticks), 3)


class ApprovalTest(unittest.TestCase):
    """Ensure absent or unbound approval cannot create acquisition output."""
    def registration(self, root, registration_id="scene-1", batch_starts=1):
        """Create a fully hash-bound prospective registration for admission tests."""
        root = Path(root)
        fields = ("trajectory", "initial_template", "model", "executable",
                  "source_manifest", "input_manifest")
        values = {}
        for field in fields + ("library",):
            artifact = root / field
            if field == "initial_template":
                template = {"initial_state_seed": 62210, "value": 1}
                template["sha256"] = OWNER._configuration_digest(template)
                artifact.write_text(json.dumps(template))
            else:
                artifact.write_bytes(field.encode())
            values[field] = str(artifact.resolve())
        files = {path: sha256(Path(path).read_bytes()).hexdigest() for path in values.values()}
        budget = {"native_solves": 2, "command_steps": 6, "solver_calls": 1,
                  "batch_native_solves": 2, "batch_command_steps": 6,
                  "batch_solver_calls": 1, "batch_starts": batch_starts}
        registration = {"approval": "APPROVE_OBSERVED_ACQUISITION", "argv": ["--unit"],
                        "owner_pid": os.getppid(), "interpreter": sys.executable,
                        "scene": OWNER.SCENES[0], "deadline_unix": OWNER.time.time() + 60,
                        "output_dir": str((root / f"out-{registration_id}").resolve()),
                        "files": files, "libraries": [values["library"]], "budget": budget,
                        "batch_ledger": str((root / "batch.jsonl").resolve()),
                        "batch_id": "batch-1", "registration_id": registration_id}
        registration.update({field: values[field] for field in fields})
        registration["table_config"] = {
            "registered_table": {"path": values["trajectory"],
                                 "sha256": files[values["trajectory"]]}}
        path = root / f"registration-{registration_id}.json"
        path.write_text(json.dumps(registration))
        return path, registration

    def test_unbound_registration_is_rejected(self):
        """Reject before output creation when the owner digest is absent."""
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "registration.json"
            path.write_text(json.dumps({"output_dir": str(Path(temporary) / "out")}))
            prior = os.environ.pop("MPC089_ACQUISITION_REGISTRATION_SHA256", None)
            try:
                with self.assertRaises(ValueError):
                    OWNER.approve(path, [])
                self.assertFalse((Path(temporary) / "out").exists())
            finally:
                if prior is not None:
                    os.environ["MPC089_ACQUISITION_REGISTRATION_SHA256"] = prior

    def test_approved_registration_requires_every_consumed_file_identity(self):
        """Admit only canonical paths whose exact bytes are bound by the registration."""
        with tempfile.TemporaryDirectory() as temporary:
            path, registration = self.registration(temporary)
            digest = sha256(path.read_bytes()).hexdigest()
            with mock.patch.dict(os.environ,
                                 {"MPC089_ACQUISITION_REGISTRATION_SHA256": digest}):
                admitted = OWNER.approve(path, ["--unit"])
                self.assertEqual(admitted["registration_id"], "scene-1")
                registration["files"].pop(registration["trajectory"])
                path.write_text(json.dumps(registration))
                os.environ["MPC089_ACQUISITION_REGISTRATION_SHA256"] = sha256(path.read_bytes()).hexdigest()
                with self.assertRaisesRegex(ValueError, "unbound"):
                    OWNER.approve(path, ["--unit"])

    def test_batch_accounting_is_durable_and_forbids_restart(self):
        """Charge shared totals once and reject both replay and aggregate overflow."""
        with tempfile.TemporaryDirectory() as temporary:
            path, first = self.registration(temporary, "scene-1", batch_starts=1)
            OWNER.reserve_batch(first)
            with self.assertRaisesRegex(RuntimeError, "restart"):
                OWNER.reserve_batch(first)
            _, second = self.registration(temporary, "scene-2", batch_starts=1)
            second["scene"] = OWNER.SCENES[1]
            with self.assertRaisesRegex(RuntimeError, "cap exhausted"):
                OWNER.reserve_batch(second)
            rows = Path(first["batch_ledger"]).read_text().splitlines()
            self.assertEqual(len(rows), 1)

    def test_bootstrap_failure_preserves_completion_and_closes_ledgers(self):
        """Persist non-success evidence when the real API boundary fails to bootstrap."""
        class Guard:
            """Expose native reservation counters used by completion evidence."""
            reserved = completed = 0
        with tempfile.TemporaryDirectory() as temporary:
            _, registration = self.registration(temporary)
            def fail_bootstrap(options, pre_solve_guard):
                """Model a native startup failure after durable admission."""
                raise RuntimeError("bootstrap failed")
            with self.assertRaisesRegex(RuntimeError, "bootstrap failed"):
                OWNER.run_native(registration, fail_bootstrap, lambda path, cap: Guard(),
                                 object, object())
            completion = json.loads((Path(registration["output_dir"]) /
                                     "completion.json").read_text())
            self.assertEqual(completion["status"], "ERROR")
            self.assertEqual(completion["command_reserved"], 0)

    def test_real_main_parser_boundary_preserves_full_native_argv(self):
        """Pass the complete production argv to native bootstrap without starting Kit."""
        argv = ["--registration", "/approved/registration.json", "--output-dir",
                "/approved/output", "--headless", "--device", "cpu", "--num-envs", "1",
                "--profile", "otter_source_v1", "--state-source", "sensor_emulated",
                "--seed", "62210", "--video"]
        registration = {"output_dir": "/approved/output"}
        calls = []
        def run_native(approved, bootstrap, guard, session, np_module):
            """Assert main leaves every native argument available to bootstrap."""
            self.assertIs(approved, registration)
            self.assertEqual(sys.argv[1:], argv)
            calls.append((bootstrap, guard, session, np_module))
            return {"status": "ACQUISITION_COMPLETE"}
        stubs = {
            "_runtime": mock.Mock(bootstrap=object()),
            "native_solve_budget_v1": mock.Mock(create_worker_guard=object()),
            "mpc_wait_value_adapter": mock.Mock(NumericalSession=object()),
            "numpy": mock.Mock(),
        }
        with mock.patch.dict(sys.modules, stubs), mock.patch.object(
                OWNER, "approve", return_value=registration) as approve, mock.patch.object(
                OWNER, "reserve_batch") as reserve, mock.patch.object(
                OWNER, "run_native", side_effect=run_native), mock.patch.object(
                sys, "argv", ["owner.py", *argv]):
            self.assertEqual(OWNER.main(), 0)
        approve.assert_called_once_with(Path(argv[1]), argv)
        reserve.assert_called_once_with(registration)
        self.assertEqual(len(calls), 1)

    def test_invalid_full_cli_never_approves_or_imports_native(self):
        """Reject a wrong fixed field and duplicate option before native admission."""
        base = ["--registration", "/approved/registration.json", "--output-dir",
                "/approved/output", "--headless", "--device", "cpu", "--num-envs", "2",
                "--profile", "otter_source_v1", "--state-source", "sensor_emulated",
                "--seed", "62210", "--video"]
        for argv in (base, [*base, "--seed", "62210"]):
            with self.subTest(argv=argv), mock.patch.object(OWNER, "approve") as approve, \
                    mock.patch.object(sys, "argv", ["owner.py", *argv]):
                self.assertEqual(OWNER.main(), 2)
                approve.assert_not_called()


class GeneratorSourceTest(unittest.TestCase):
    """Check immutable source admission without importing heavy numerical modules."""
    def test_manifest_and_every_immutable_file_are_pinned(self):
        """Verify the real manifest and MAT identity before compute-only imports."""
        manifest, mat = GENERATOR.verify_source()
        self.assertEqual(GENERATOR._digest(mat), GENERATOR.SOURCE_MAT_SHA256)
        self.assertGreater(len(manifest["immutable_files"]), 1)
        source = (ROOT / "scripts/landing/generate_mpc_wait_value_qualification_inputs.py").read_text()
        self.assertIn("load_otter(mat)", source)


if __name__ == "__main__":
    unittest.main()
