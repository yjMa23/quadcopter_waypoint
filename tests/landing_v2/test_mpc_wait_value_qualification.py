"""Software-only checks for the direct observed-acquisition production core."""
import importlib.util
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import types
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
SUPERVISOR_SPEC = importlib.util.spec_from_file_location(
    "observed_supervisor", ROOT / "scripts/landing/register_mpc_wait_value_acquisition.py")
SUPERVISOR = importlib.util.module_from_spec(SUPERVISOR_SPEC)
SUPERVISOR_SPEC.loader.exec_module(SUPERVISOR)
APPROACH_SPEC = importlib.util.spec_from_file_location(
    "mpc_wait_value_approach", ROOT / "scripts/landing/mpc_wait_value_approach.py")
APPROACH = importlib.util.module_from_spec(APPROACH_SPEC)
sys.modules[APPROACH_SPEC.name] = APPROACH
APPROACH_SPEC.loader.exec_module(APPROACH)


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

    def test_approach_path_never_reserves_or_calls_terminal(self):
        """Run model responses for five-tick periods without terminal budget use."""
        class Approach:
            """Return a traceable bounded model command."""
            def __init__(self):
                """Initialize the call count."""
                self.calls = 0

            def observe(self, observation, prior):
                """Return one non-terminal response for the arrived packet."""
                self.calls += 1
                return {"control": [.2, 0, 0, 0], "solver_called": False,
                        "commit_legal": None, "wait_legal": None}
        plant, approach, phases, outputs = Plant(), Approach(), [], []
        original_advance = plant.advance
        def advance(command):
            """Retain the production phase before advancing the stub plant."""
            phases.append(command["control_phase"])
            return original_advance(command)
        plant.advance = advance
        OWNER.run_observed_periods(
            plant, Session([]), [.27, 0, 0, 0], 2, lambda unused: None,
            lambda unused: self.fail("terminal solver was reserved"), lambda *unused: None,
            lambda observation, prior, response: outputs.append(response), lambda: None,
            approach=approach)
        self.assertEqual((plant.tick, approach.calls), (11, 2))
        self.assertEqual(phases[1:], ["OBSERVED_MODEL_APPROACH"] * 10)
        self.assertTrue(all(output["commit_legal"] is None for output in outputs))


class ApproachReceiptTest(unittest.TestCase):
    """Verify the approach state receipt is complete, stable, and isolated."""

    def test_receipt_is_deterministic_finite_and_alias_free(self):
        """Snapshot empty mutable state without changing or exposing controller data."""
        profile = {"mass_kg": .0282, "max_thrust_weight_ratio": 2.0,
                   "max_body_rate_radps": [1, 2, 3],
                   "proxy_contact_flu_m": [0, 0, -.02]}
        approach = APPROACH.ObservedApproach(profile)
        before = approach.state_receipt()
        encoded = json.dumps(before, allow_nan=False, sort_keys=True)
        self.assertEqual(json.loads(encoded), approach.state_receipt())
        self.assertEqual(before["history"], {"body": [], "deck": []})
        self.assertEqual(before["calls"], 0)
        before["settings"]["standoff_m"] = 99
        before["model_limits"]["max_body_rate_radps"][0] = 99
        before["history"]["body"].append({})
        after = approach.state_receipt()
        self.assertEqual(after["settings"], APPROACH.SETTINGS)
        self.assertEqual(after["model_limits"]["max_body_rate_radps"], [1., 2., 3.])
        self.assertEqual(after["history"]["body"], [])

    def test_invalid_and_duplicate_packets_do_not_mutate_receipt(self):
        """Commit no partial state when packet validation fails before or after history checks."""
        profile = {"mass_kg": .0282, "max_thrust_weight_ratio": 2.0,
                   "max_body_rate_radps": [1, 2, 3],
                   "proxy_contact_flu_m": [0, 0, -.02]}
        approach = APPROACH.ObservedApproach(profile)
        state = {"p": [0, 0, 1], "q": [1, 0, 0, 0],
                 "v": [0, 0, 0], "w": [0, 0, 0]}
        packet = {"contact": False, "source_time_s": .01, "arrival_time_s": .01,
                  "sensor_age_s": 0., "tick": 1, "target_offset_deck_m": [0, 0, 0],
                  "body": state, "deck": state}
        empty = approach.state_receipt()
        invalid = dict(packet, target_offset_deck_m=[float("nan"), 0, 0])
        with self.assertRaises(ValueError):
            approach.observe(invalid)
        self.assertEqual(approach.state_receipt(), empty)
        approach.observe(packet)
        accepted = approach.state_receipt()
        with self.assertRaises(ValueError):
            approach.observe(packet)
        self.assertEqual(approach.state_receipt(), accepted)


class ApproachIdentityTest(unittest.TestCase):
    """Bind production approach imports to the exact registered source identity."""

    def test_actual_import_requires_registered_canonical_path_and_digest(self):
        """Accept the loaded source and reject a same-settings module at another file."""
        path = Path(APPROACH.__file__).resolve()
        registration = {"approach_file": str(path),
                        "files": {str(path): sha256(path.read_bytes()).hexdigest()}}
        self.assertIs(OWNER._approach_module(registration), APPROACH)
        fake = types.SimpleNamespace(__file__=__file__, SETTINGS=APPROACH.SETTINGS)
        with mock.patch.dict(sys.modules, {"mpc_wait_value_approach": fake}):
            with self.assertRaisesRegex(ValueError, "identity differs"):
                OWNER._approach_module(registration)

class ApproachMathTest(unittest.TestCase):
    """Check causal packet validation and frozen actuator limits."""

    def test_packet_history_bounds_and_null_gate(self):
        """Use unique samples, reject replay, and retain non-terminal provenance."""
        profile = json.loads((ROOT / "docs/landing_v2/mpc_wait_value_m1/adapter/model_profile.json").read_text())
        controller = APPROACH.ObservedApproach(profile)
        packet = {"tick": 1, "arrival_time_s": .01, "source_time_s": 0., "sensor_age_s": .01,
                  "contact": False, "target_offset_deck_m": [.04, -.03, 0.],
                  "body": {"p": [0., 0., 1.], "q": [1., 0., 0., 0.],
                           "v": [0., 0., 0.], "w": [0., 0., 0.]},
                  "deck": {"p": [0., 0., .35], "q": [1., 0., 0., 0.],
                           "v": [0., 0., 0.], "w": [0., 0., 1.]}}
        response = controller.observe(packet)
        self.assertEqual((response["solver_called"], response["commit_legal"],
                          response["wait_legal"]), (False, None, None))
        self.assertLessEqual(response["control"][0], 1.9 * profile["mass_kg"] * 9.81)
        self.assertTrue(all(abs(value) <= limit for value, limit in
                            zip(response["control"][1:], profile["max_body_rate_radps"])))
        self.assertEqual(response["reference"]["proxy_gap_m"], .30)
        self.assertFalse(response["prediction_readiness"])
        with self.assertRaisesRegex(ValueError, "reversed or duplicate"):
            controller.observe(packet)
        malformed = dict(packet, tick=3, source_time_s=.02, arrival_time_s=.03,
                         target_offset_deck_m=None)
        with self.assertRaisesRegex(ValueError, "target offset"):
            controller.observe(malformed)
        corrected = dict(malformed, target_offset_deck_m=[.04, -.03, 0.])
        controller.observe(corrected)

    def test_material_velocity_vector_bounds_and_readiness(self):
        """Include both rotational velocities and enforce radial command bounds."""
        profile = json.loads((ROOT / "docs/landing_v2/mpc_wait_value_m1/adapter/model_profile.json").read_text())
        controller = APPROACH.ObservedApproach(profile)
        packet = {"contact": False, "target_offset_deck_m": [1., 0., 0.],
                  "body": {"p": [-10., -10., 1.], "q": [1., 0., 0., 0.],
                           "v": [0., 0., 0.], "w": [0., 0., 2.]},
                  "deck": {"p": [0., 0., .3], "q": [1., 0., 0., 0.],
                           "v": [0., 0., 0.], "w": [0., 0., 1.]}}
        responses = []
        for index, source in enumerate((0., .05, .10)):
            current = dict(packet, tick=round(source * 100) + 1,
                           source_time_s=source, arrival_time_s=source + .01,
                           sensor_age_s=.01)
            responses.append(controller.observe(current))
        response = responses[-1]
        expected_proxy = APPROACH._cross((0., 0., 2.),
                                         APPROACH._rotate((1., 0., 0., 0.), controller.proxy))
        self.assertEqual(response["reference"]["proxy_material_velocity_world_mps"],
                         list(expected_proxy))
        self.assertLessEqual(math.hypot(*response["reference"]["lateral_acceleration_world_mps2"]),
                             controller.settings["max_lateral_accel_mps2"])
        self.assertTrue(response["prediction_readiness"])
        self.assertFalse(response["acceleration_bound_available"])

        irregular = APPROACH.ObservedApproach(profile)
        for tick, source in ((1, 0.), (2, .009), (11, .10)):
            current = dict(packet, tick=tick, source_time_s=source,
                           arrival_time_s=tick * .01,
                           sensor_age_s=tick * .01 - source)
            last = irregular.observe(current)
        self.assertFalse(last["prediction_readiness"])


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


class SupervisorContractTest(unittest.TestCase):
    """Check the dormant one-scene supervisor without launching a native worker."""

    def test_native_libraries_require_exact_distinct_four_sonames(self):
        """Accept the real loader set and reject missing, duplicate, or extra family names."""
        names = SUPERVISOR.NATIVE_SONAMES
        paths = [Path("/native") / name for name in names]
        line = lambda name, path: f"{name} => {path} (0x1234)"
        actual = "\n".join(line(name, path) for name, path in zip(names, paths))
        with mock.patch.object(SUPERVISOR.subprocess, "check_output", return_value=actual), \
                mock.patch.object(SUPERVISOR, "canonical_existing", side_effect=lambda path, **unused: path):
            self.assertEqual(SUPERVISOR.native_libraries(Path("/native/solver")), paths)
        invalid = (actual.replace(line(names[0], paths[0]), ""),
                   actual + "\n" + line(names[0], paths[0]),
                   actual + "\nlibacados_extra.so => /native/extra.so (0x1234)",
                   actual.replace(str(paths[0]), "not found"))
        for output in invalid:
            with self.subTest(output=output), mock.patch.object(
                    SUPERVISOR.subprocess, "check_output", return_value=output), \
                    mock.patch.object(SUPERVISOR, "canonical_existing",
                                      side_effect=lambda path, **unused: path), \
                    self.assertRaises(ValueError):
                SUPERVISOR.native_libraries(Path("/native/solver"))

    def test_description_has_exact_non_scoring_budget(self):
        """Expose only the admitted first calibration scene and frozen caps."""
        self.assertEqual(SUPERVISOR.DESCRIPTION, {
            "scene": "w64210-i62210-d090", "budget": {
                "native_solves": 998, "command_steps": 996, "solver_calls": 199,
                "batch_native_solves": 998, "batch_command_steps": 996,
                "batch_solver_calls": 199, "batch_starts": 1},
            "max_wall_seconds": 540, "ab_branches": 0,
            "training_updates": 0, "scoring": False,
            "mode": "APPROACH_ACQUISITION_V1"})

    def test_missing_authorization_never_preflights_or_launches(self):
        """Reject incomplete approval before filesystem checks or Popen."""
        argv = ["supervisor.py", "--campaign", "/abs/campaign", "--isaac-python",
                sys.executable, "--run"]
        with mock.patch.object(sys, "argv", argv), mock.patch.object(
                SUPERVISOR, "preflight") as preflight, mock.patch.object(
                SUPERVISOR.subprocess, "Popen") as launch, self.assertRaises(SystemExit):
            SUPERVISOR.main()
        preflight.assert_not_called()
        launch.assert_not_called()

    def test_registration_binds_scene_table_and_external_profile(self):
        """Bind the canonical table while retaining the external Otter CLI identity."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            paths = {}
            for name in ("trajectory", "template", "model", "solver", "source", "manifest"):
                path = root / name
                path.write_bytes(name.encode())
                paths[name] = path
            files = {str(path): sha256(path.read_bytes()).hexdigest()
                     for path in paths.values()}
            facts = {"campaign": root, "candidate_sha": "0" * 40, "files": files,
                     "input_manifest": paths["manifest"], "source_manifest": paths["source"],
                     "model": paths["model"], "solver": paths["solver"], "libraries": [],
                     "trajectory": paths["trajectory"], "template": paths["template"]}
            value = SUPERVISOR.registration(facts, root / "owner", sys.executable)
        self.assertEqual(value["scene"], "w64210-i62210-d090")
        self.assertEqual(value["run_id"], "owner")
        self.assertRegex(value["job_id"], r"^job-[0-9a-f]{64}$")
        self.assertIn("otter_source_v1", value["argv"])
        self.assertEqual(value["table_config"]["scenario_id"], value["scene"])
        self.assertEqual(value["table_config"]["registered_table"]["sha256"],
                         files[str(paths["trajectory"])])
        self.assertEqual(value["table_config"]["target_xy_m"], [0.04, -0.03])

    def test_settlement_exception_preserves_worker_returncode(self):
        """Record failed evidence settlement without replacing the actual worker result."""
        class Worker:
            """Provide the completed Popen boundary used by the supervisor."""
            pid = 123

            def wait(self, timeout=None):
                """Return the worker's nonzero native exit code."""
                return 7

        with tempfile.TemporaryDirectory() as temporary:
            campaign = Path(temporary)
            facts = {"campaign": campaign}
            value = {"argv": [], "deadline_unix": SUPERVISOR.time.time() + 10}
            with mock.patch.object(SUPERVISOR, "registration", return_value=value), \
                    mock.patch.object(SUPERVISOR.subprocess, "Popen", return_value=Worker()), \
                    mock.patch.object(SUPERVISOR, "successful",
                                      side_effect=ValueError("invalid completion evidence")), \
                    mock.patch.object(SUPERVISOR, "digest", return_value="0" * 64):
                self.assertEqual(SUPERVISOR.supervise(facts, sys.executable), 1)
            outcome = json.loads((campaign /
                                  "observed_model_approach_acquisition_01/owner_exit.json").read_text())
        self.assertEqual(outcome["returncode"], 7)
        self.assertFalse(outcome["acquisition_success"])
        self.assertEqual(outcome["settlement_error"],
                         "ValueError: invalid completion evidence")


class NativeBoundaryTest(unittest.TestCase):
    """Exercise the production runner with software-only native boundary stubs."""

    def run_native(self, kind="success", *, start_tick=0, approach_mode=False):
        """Run one native scenario and return its error, receipts, raw data, and calls."""
        temporary = tempfile.TemporaryDirectory()
        root = Path(temporary.name)
        for name in ("trajectory", "template", "model", "solver"):
            (root / name).write_text("{}")
        registration = {
            "output_dir": str(root / "out"), "deadline_unix": OWNER.time.time() + 60,
            "budget": {"native_solves": 20, "command_steps": 11, "solver_calls": 2},
            "trajectory": str(root / "trajectory"), "table_config": {},
            "initial_template": str(root / "template"), "model": str(root / "model"),
            "executable": str(root / "solver"), "scene": OWNER.SCENES[0],
        }
        if approach_mode:
            approach_path = Path(APPROACH.__file__).resolve()
            profile = {"mass_kg": .0282, "max_thrust_weight_ratio": 2.0,
                       "max_body_rate_radps": [1., 2., 3.],
                       "proxy_contact_flu_m": [0., 0., -.02]}
            (root / "model").write_text(json.dumps(profile))
            registration.update(
                mode=OWNER.APPROACH_MODE, approach_file=str(approach_path),
                approach_settings=APPROACH.SETTINGS,
                files={str(approach_path): sha256(approach_path.read_bytes()).hexdigest()})
        guard = types.SimpleNamespace(reserved=0, completed=0)
        prefix_calls = []

        class Data:
            """Provide the minimal trajectory archive context manager."""
            def __enter__(self):
                """Return the archive stub."""
                return self

            def __exit__(self, *unused):
                """Close the archive without external resources."""

            def __getitem__(self, unused):
                """Return an empty trajectory column."""
                return []

        class StubPlant:
            """Track completed plant commands and inject prefix failures."""
            def __init__(self):
                """Initialize the requested simulated tick."""
                self.tick = start_tick

            def advance(self, command):
                """Complete one command and its native operation."""
                self.tick += 1
                guard.reserved += 1
                guard.completed += 1
                return {"tick": self.tick, "time_s": self.tick * .01, "fatal": False}

            def observe(self):
                """Return the packet that arrived at the current tick."""
                if not approach_mode:
                    return {"tick": self.tick, "source_time_s": self.tick * .01}
                state = {"p": [0., 0., 1.], "q": [1., 0., 0., 0.],
                         "v": [0., 0., 0.], "w": [0., 0., 0.]}
                return {"tick": self.tick, "source_time_s": self.tick * .01,
                        "arrival_time_s": self.tick * .01, "sensor_age_s": 0.,
                        "contact": False, "target_offset_deck_m": [0., 0., 0.],
                        "body": state, "deck": state}

            def prefix(self, session, unused):
                """Inject a presentation failure after the first completed command."""
                if approach_mode:
                    prefix_calls.append((session, session.state_receipt()))
                if kind == "prefix" and self.tick == start_tick + 1:
                    raise RuntimeError("prefix failure")

        class StubSession:
            """Return controls or inject solver and cleanup failures."""
            calls = 0

            def __init__(self, *unused):
                """Accept the production constructor arguments."""

            def __enter__(self):
                """Enter the solver session."""
                return self

            def __exit__(self, *unused):
                """Inject a session settlement failure when requested."""
                if kind == "session_close":
                    raise RuntimeError("session close failure")

            def observe(self, *unused):
                """Return a valid, null, or exceptional solver response."""
                self.calls += 1
                if kind == "solver":
                    raise RuntimeError("solver failure")
                return {"control": None if kind == "null" else [.2, 0, 0, 0]}

        class RGB:
            """Represent one valid native RGB frame."""
            shape, dtype = (720, 1280, 3), "uint8"

            def any(self):
                """Report non-empty pixels."""
                return True

        class ImageResult:
            """Persist a placeholder for a captured frame."""
            def save(self, path):
                """Write the placeholder frame."""
                Path(path).write_bytes(b"png")

        task = types.SimpleNamespace(
            set_profile=lambda *args, **kwargs: None, mass=.0282,
            sim=types.SimpleNamespace(render=lambda: None), render=lambda **kwargs: RGB())
        close_kind = "sdk_exit" if kind == "sdk_exit" else None
        app = types.SimpleNamespace(close=lambda: (_ for _ in ()).throw(SystemExit(0))
                                    if close_kind else None)
        env = types.SimpleNamespace(unwrapped=task, reset=lambda **kwargs: None,
                                    close=lambda: None)
        process_calls = []

        def process(argv, **kwargs):
            """Model encode, probe, and decode outcomes while retaining calls."""
            process_calls.append(argv)
            executable = Path(argv[0]).name
            if executable == "ffprobe":
                if kind == "probe":
                    raise RuntimeError("probe failure")
                return types.SimpleNamespace(stdout=json.dumps({"streams": [{
                    "codec_name": "h264", "pix_fmt": "yuv420p", "width": 1280,
                    "height": 720, "r_frame_rate": "20/1"}]}))
            if "-framerate" in argv:
                if kind == "encode":
                    raise RuntimeError("encode failure")
                Path(argv[-1]).write_bytes(b"mp4")
            elif kind == "decode":
                raise RuntimeError("decode failure")
            return types.SimpleNamespace(stdout="")

        error = None
        modules = {"PIL": types.SimpleNamespace(
            Image=types.SimpleNamespace(fromarray=lambda unused: ImageResult()))}
        try:
            with mock.patch.dict(sys.modules, modules), mock.patch.object(
                    OWNER.subprocess, "run", side_effect=process):
                OWNER.run_native(
                    registration, lambda *args, **kwargs: (None, app, env),
                    lambda *args: guard, StubSession,
                    types.SimpleNamespace(load=lambda *args, **kwargs: Data()),
                    step_type=lambda *args: StubPlant(), table_type=lambda *args: object())
        except BaseException as exc:
            error = exc
        output = Path(registration["output_dir"])
        receipts = {}
        for name in ("completion.json", "video_manifest.json"):
            if (output / name).exists():
                receipts[name] = json.loads((output / name).read_text())
        raw = (output / "arrived_packets.jsonl").read_text() if (
            output / "arrived_packets.jsonl").exists() else ""
        self.prefix_calls = prefix_calls
        self.command_records = [json.loads(line) for line in
                                (output / "commands.jsonl").read_text().splitlines()]
        return temporary, error, receipts, raw, process_calls

    def test_success_and_null_preserve_actual_counters(self):
        """Record eleven commands/two solves on success and a distinct null stop."""
        for kind, status, commands, solves in (
                ("success", "ACQUISITION_COMPLETE", 11, 2),
                ("null", "STOPPED_NO_VALIDATED_CONTROL", 1, 1)):
            temporary, error, receipts, unused, calls = self.run_native(kind)
            self.addCleanup(temporary.cleanup)
            self.assertIsNone(error)
            completion = receipts["completion.json"]
            self.assertEqual((completion["status"], completion["command_completed"],
                              completion["solver_completed"]), (status, commands, solves))
            self.assertEqual(receipts["video_manifest.json"]["transfer_status"],
                             "LOCAL_MP4_PENDING_TRANSFER")
            self.assertTrue(any(Path(call[0]).name == "ffprobe" for call in calls))

    def test_approach_mode_prefix_uses_actual_state_and_command_provenance(self):
        """Pass one real approach to reset/each-tick prefix and apply its commands."""
        temporary, error, receipts, raw, unused_calls = self.run_native(
            approach_mode=True)
        self.addCleanup(temporary.cleanup)
        self.assertIsNone(error)
        self.assertEqual(receipts["completion.json"]["approach_calls"], 2)
        self.assertEqual(len(self.prefix_calls), 12)
        approach = self.prefix_calls[0][0]
        self.assertIsInstance(approach, APPROACH.ObservedApproach)
        self.assertTrue(all(call[0] is approach for call in self.prefix_calls))
        self.assertEqual([call[1]["calls"] for call in self.prefix_calls],
                         [0, 0] + [1] * 5 + [2] * 5)
        arrived = [json.loads(line)["record"] for line in raw.splitlines()]
        self.assertEqual([record["control_phase"] for record in arrived],
                         ["OBSERVED_HOVER_PRIME"] + ["OBSERVED_MODEL_APPROACH"] * 10)
        self.assertEqual(arrived[1]["applied_control"],
                         json.loads((Path(temporary.name) / "out/responses.jsonl")
                                    .read_text().splitlines()[0])["response"]["control"])

    def test_operation_errors_keep_raw_evidence_and_receipts(self):
        """Retain actual counters and durable completion for operational failures."""
        for kind in ("prefix", "solver", "session_close"):
            temporary, error, receipts, raw, unused = self.run_native(kind)
            self.addCleanup(temporary.cleanup)
            self.assertIsNotNone(error)
            completion = receipts["completion.json"]
            self.assertEqual(completion["status"], "ERROR")
            if kind == "prefix":
                self.assertEqual((completion["command_completed"],
                                  completion["native_completed"]), (1, 1))
                self.assertTrue(raw.strip())

    def test_video_failures_are_never_transferable(self):
        """Require successful encode, metadata probe, and full decode for transfer."""
        for kind in ("encode", "probe", "decode"):
            temporary, error, receipts, unused, calls = self.run_native(kind)
            self.addCleanup(temporary.cleanup)
            self.assertIsNotNone(error)
            self.assertEqual(receipts["completion.json"]["status"], "ERROR")
            video = receipts["video_manifest.json"]
            self.assertEqual(video["transfer_status"], "INVALID_OR_MISSING_MP4")
            self.assertIsNone(video["codec"])

    def test_simulated_deadline_and_sdk_exit_preserve_completion(self):
        """Stop before an overlong period and write completion before SDK shutdown."""
        temporary, error, receipts, raw, unused = self.run_native("success", start_tick=995)
        self.addCleanup(temporary.cleanup)
        self.assertIsInstance(error, TimeoutError)
        self.assertEqual(receipts["completion.json"]["command_completed"], 996)
        self.assertEqual(len(raw.splitlines()), 1)
        temporary, error, receipts, unused, unused_calls = self.run_native("sdk_exit")
        self.addCleanup(temporary.cleanup)
        self.assertIsNone(error)
        self.assertEqual(receipts["completion.json"]["status"], "ACQUISITION_COMPLETE")
        cleanup = json.loads((Path(temporary.name) / "out" / "cleanup_faults.json").read_text())
        self.assertEqual(cleanup["completion_status_before_cleanup"], "ACQUISITION_COMPLETE")
        self.assertTrue(any("SystemExit" in fault for fault in cleanup["faults"]))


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
