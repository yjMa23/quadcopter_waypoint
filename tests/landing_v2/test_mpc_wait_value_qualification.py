"""Software-only checks for the direct observed-acquisition production core."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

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
