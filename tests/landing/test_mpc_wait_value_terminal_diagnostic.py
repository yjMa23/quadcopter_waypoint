#!/usr/bin/env python3
"""Software fixtures for the terminal diagnostic scheduler; no physics is simulated."""
from __future__ import annotations

import pathlib
import sys
import importlib.util
import io
import json
import types
import unittest
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts/landing"))
from mpc_wait_value_terminal_diagnostic import BUDGET, run_terminal_diagnostic
import register_mpc_wait_value_acquisition as registrar

OWNER_SPEC = importlib.util.spec_from_file_location(
    "terminal_owner", pathlib.Path(__file__).resolve().parents[2] /
    "scripts/landing/mpc_wait_value_qualification_owner.py")
owner = importlib.util.module_from_spec(OWNER_SPEC)
OWNER_SPEC.loader.exec_module(owner)
BRIDGE_SPEC = importlib.util.spec_from_file_location(
    "quadcopter_waypoint.landing_v2.mpc_wait_value.isaac_bridge",
    pathlib.Path(__file__).resolve().parents[2] /
    "source/quadcopter_waypoint/quadcopter_waypoint/landing_v2/mpc_wait_value/isaac_bridge.py")
bridge = importlib.util.module_from_spec(BRIDGE_SPEC)
BRIDGE_SPEC.loader.exec_module(bridge)


class Tensor:
    """Provide the small NumPy-backed tensor surface exercised by the real bridge method."""
    def __init__(self, value):
        import numpy as np
        self.value = np.asarray(value, dtype=float)

    def __getitem__(self, key):
        """Return a tensor view so scalar and slice operations share one interface."""
        return Tensor(self.value[key])

    def __setitem__(self, key, value):
        """Assign a scalar or tensor into the backing fixture array."""
        self.value[key] = value.value if isinstance(value, Tensor) else value

    def __float__(self):
        """Convert a scalar fixture tensor to float."""
        return float(self.value)

    def __int__(self):
        """Convert a scalar fixture tensor to int."""
        return int(self.value)

    def __bool__(self):
        """Convert a scalar fixture tensor to bool."""
        return bool(self.value)

    def __sub__(self, other):
        """Subtract tensor fixture values."""
        return Tensor(self.value - _array(other))

    def __add__(self, other):
        """Add tensor fixture values."""
        return Tensor(self.value + _array(other))

    def __mul__(self, other):
        """Scale tensor fixture values."""
        return Tensor(self.value * _array(other))

    __rmul__ = __mul__

    def __neg__(self):
        """Negate tensor fixture values for symmetric moment limits."""
        return Tensor(-self.value)

    def __matmul__(self, other):
        """Apply the matrix product needed by the rate controller."""
        return Tensor(self.value @ _array(other))

    def new_tensor(self, value):
        """Create a same-host tensor without requiring torch."""
        return Tensor(value)

    def squeeze(self, axis):
        """Remove the controller's final singleton dimension."""
        import numpy as np
        return Tensor(np.squeeze(self.value, axis=axis))

    def clamp(self, lower, upper):
        """Clamp the rate moment to the configured physical bounds."""
        import numpy as np
        return Tensor(np.clip(self.value, _array(lower), _array(upper)))

    def zero_(self):
        """Clear an applied wrench buffer in place."""
        self.value.fill(0)
        return self

    def copy_(self, other):
        """Copy a frozen wrench into the applied buffer."""
        self.value[...] = _array(other)
        return self

    def clone(self):
        """Freeze an independent wrench snapshot."""
        return Tensor(self.value.copy())

    def tolist(self):
        """Expose JSON-compatible evidence like a torch tensor."""
        return self.value.tolist()


def _array(value):
    """Return the NumPy value underlying a fixture tensor or scalar."""
    return value.value if isinstance(value, Tensor) else value


class Plant:
    """Record commands while exposing the minimal real-driver plant protocol."""
    def __init__(self):
        self.tick = 0
        self.commands = []

    def observe(self):
        """Return one causal software-fixture observation."""
        return {"tick": self.tick}

    def advance(self, command):
        """Advance one fixture tick and retain the complete applied command."""
        self.commands.append(command)
        self.tick += 1
        return {"tick": self.tick, "fatal": False}


class CapturePlant(Plant):
    """Expose the fixed software-fixture capture and evaluator-success edges."""

    def advance(self, command):
        """Advance while reporting capture at 203 and proxy success at 360."""
        self.commands.append(command)
        self.tick += 1
        return {"tick": self.tick, "fatal": False,
                "capture_owned": self.tick >= 203,
                "applied_terminal": self.tick > 203,
                "evaluator_success": self.tick == 360}


class Approach:
    """Return a recognizable pre-switch command without invoking a solver."""
    def __init__(self):
        self.calls = []

    def observe(self, observation, prior):
        """Record causal input and return the fixed approach control."""
        self.calls.append((observation["tick"], list(prior)))
        return {"control": [10.0, 0.1, 0.0, 0.0], "solver_called": False}


class Session:
    """Return real-protocol-shaped native u0 fixture responses."""
    def __init__(self, invalid_at=None):
        self.calls, self.invalid_at = [], invalid_at

    def observe(self, observation, prior):
        """Record actual previous control and optionally emit one invalid solve."""
        self.calls.append((observation["tick"], list(prior)))
        valid = len(self.calls) != self.invalid_at
        return {"raw_status": 0 if valid else 2, "solver_called": True,
                "status": "VALIDATED_CANDIDATE" if valid else "FAILED",
                "control": [11.0, 0.2, 0.0, 0.0],
                "commit_legal": None, "wait_legal": None}


def execute(session, plant=None):
    """Run one fixture and return driver objects plus reservation evidence."""
    plant = Plant() if plant is None else plant
    approach = Approach()
    evidence = {"commands": [], "solvers": [], "solves": [], "ticks": []}
    result = run_terminal_diagnostic(
        plant, session, approach, [9.0, 0.0, 0.0, 0.0],
        {"max_thrust_n": 20.0, "max_body_rate_radps": [1.0, 1.0, 1.0]},
        {"reserve_command": evidence["commands"].append,
         "reserve_solver": evidence["solvers"].append,
         "on_tick": lambda record, observed: evidence["ticks"].append(record),
         "on_solve": lambda *row: evidence["solves"].append(row)})
    return result, plant, approach, evidence


class TerminalDiagnosticTests(unittest.TestCase):
    """Verify switch timing, causality, invalid-stop behavior, and hard budgets."""
    def test_first_transfer_executes_returned_u0(self):
        """The first native output at tick 201 becomes the actual next command."""
        session = Session()
        result, plant, approach, evidence = execute(session)
        self.assertEqual(result["handoff_tick"], 201)
        self.assertEqual(session.calls[0], (1, [9.0, 0.0, 0.0, 0.0]))
        self.assertEqual(session.calls[40], (201, [10.0, 0.1, 0.0, 0.0]))
        self.assertEqual(plant.commands[201]["control"], [11.0, 0.2, 0.0, 0.0])
        self.assertEqual(plant.commands[0]["control_phase"], "DIAGNOSTIC_HOVER_PRIME")
        self.assertTrue(all(x["control_phase"] != "DIAGNOSTIC_NATIVE_U0"
                            for x in plant.commands[:201]))
        self.assertEqual(result["physics_ticks"], 1000)
        self.assertLessEqual(len(session.calls), BUDGET["solver_calls"])
        self.assertEqual(len(evidence["commands"]), 1000)
        self.assertEqual(result["commit_legal"], None)
        self.assertFalse(result["scoring"])

    def test_invalid_native_result_stops_without_stale_fallback(self):
        """Stop at an invalid pre-capture solve before issuing another command."""
        for call, tick in ((42, 206), (45, 221)):
            with self.subTest(tick=tick):
                result, plant, _, evidence = execute(Session(invalid_at=call))
                self.assertEqual(result["status"], "INVALID_NATIVE_RESULT")
                self.assertEqual(plant.tick, tick)
                self.assertEqual(len(evidence["solvers"]), call)
                self.assertEqual(len(evidence["commands"]), tick)
                self.assertEqual(len(plant.commands), tick)

    def test_capture_stops_controllers_and_continues_evaluator(self):
        """Concrete capture removes controller calls but retains every physical tick."""
        plant, approach, session = CapturePlant(), Approach(), Session(invalid_at=42)
        evidence = {"commands": [], "solvers": [], "ticks": []}
        result = run_terminal_diagnostic(
            plant, session, approach, [9.0, 0.0, 0.0, 0.0],
            {"max_thrust_n": 20.0, "max_body_rate_radps": [1.0, 1.0, 1.0]},
            {"reserve_command": evidence["commands"].append,
             "reserve_solver": evidence["solvers"].append,
             "on_tick": lambda record, observed: evidence["ticks"].append(record),
             "on_solve": lambda *row: None})
        self.assertEqual(result["status"], "PROXY_EVALUATOR_SUCCESS")
        self.assertEqual(plant.tick, 360)
        self.assertEqual(session.calls[-1][0], 201)
        self.assertEqual(len(session.calls), 41)
        self.assertEqual(len(approach.calls), 40)
        self.assertTrue(all(command["control_phase"] == "CAPTURE_TRANSPORT_PLACEHOLDER"
                            for command in plant.commands[203:]))

    def test_independent_stop_priority_at_capture_edge(self):
        """Capture must preserve simultaneous fatal, evaluator and control outcomes."""
        for flags, expected in (
            ({"fatal": True, "evaluator_failure": True, "control_abort": True}, "INDEPENDENT_FATAL"),
            ({"evaluator_failure": True, "control_abort": True}, "INDEPENDENT_EVALUATOR_FAILURE"),
            ({"control_abort": True}, "CONTROL_ABORT"),
        ):
            with self.subTest(flags=flags):
                plant = Plant()
                advance = plant.advance

                def advance_with_edge(command):
                    """Report competing terminal outcomes on the capture edge."""
                    record = advance(command)
                    if plant.tick == 206:
                        record.update(flags, capture_owned_next=True, evaluator_success=True)
                    return record

                plant.advance = advance_with_edge
                result, _, _, evidence = execute(Session(invalid_at=42), plant)
                self.assertEqual((result["status"], plant.tick), (expected, 206))
                self.assertEqual(evidence["solvers"][-1], 201)

    def test_registration_budget_has_no_training_or_pairs(self):
        """The diagnostic caps exactly one start and contains no experiment branches."""
        self.assertEqual(BUDGET["batch_starts"], 1)
        self.assertEqual(BUDGET["command_steps"], 1000)
        self.assertEqual(BUDGET["native_solves"], 1002)
        self.assertEqual(BUDGET["solver_calls"], 200)

    def test_future_command_uses_same_process_supervisor_route(self):
        """The advertised command creates authority and launches through its owning process."""
        facts = {"campaign": pathlib.Path("/campaign")}
        preview = {"argv": []}
        with mock.patch.object(registrar, "terminal_registration", return_value=preview):
            plan = registrar.terminal_owner_command(
                facts, pathlib.Path("/campaign/native_terminal_diagnostic_64210_01"),
                sys.executable)
        command = plan["command"]
        self.assertIn("--terminal-diagnostic-run", command)
        self.assertIn(registrar.TERMINAL_APPROVAL, command)
        self.assertNotIn("mpc_wait_value_qualification_owner.py", " ".join(command))


class IsaacAdvanceTests(unittest.TestCase):
    """Exercise the real bridge advance method through explicit SDK and torch stubs."""

    def make_step(self, diagnostic=True):
        """Create a bridge instance without native construction and return its evaluator log."""
        state = lambda: types.SimpleNamespace(
            p_w=Tensor([[0., 0., 0.]]), v_w=Tensor([[0., 0., 0.]]),
            omega_w=Tensor([[0., 0., 0.]]), q_w=Tensor([[1., 0., 0., 0.]]))
        body, deck, packet_body, packet_deck = state(), state(), state(), state()
        truth = types.SimpleNamespace(
            contact=Tensor([0]), safe=Tensor([1]), fatal=Tensor([0]), force_n=Tensor([0]),
            angle_rad=Tensor([0]), angular_speed_rps=Tensor([0]),
            contact_state=types.SimpleNamespace(e_d=Tensor([[0., 0., 0.]]),
                                                u_d=Tensor([[0., 0., 0.]])))
        evaluator_calls = []

        class Supervisor:
            """Enter unloading on the first solved interval and then reduce its scale."""
            UNLOADING = 2

            def __init__(self):
                """Start outside capture with full scale."""
                self.state, self.scale, self.aborted = Tensor([0]), Tensor([1.]), Tensor([0])

            def step(self, unused, dt):
                """Return the entered edge once; capture applies only on the next call."""
                entered = int(self.state[0]) < self.UNLOADING
                self.state = Tensor([self.UNLOADING])
                self.scale = Tensor([.5])
                return Tensor([entered])

        class Evaluator:
            """Retain every independent evaluator argument and sample identity."""
            def consume(self, sample, dt, actual_truth, applied, scale):
                """Record the exact real-method call and return no terminal outcome."""
                evaluator_calls.append((sample, dt, actual_truth, bool(applied[0]), float(scale[0])))
                return {"failure": Tensor([0]), "success": Tensor([0])}

        driver = types.SimpleNamespace(
            clock=Tensor([0.]), read_state=lambda: deck,
            advance=lambda dt: driver.clock.__setitem__(0, float(driver.clock[0]) + dt))
        sim = types.SimpleNamespace(current_time_step_index=0)
        def sim_step(render=False):
            """Advance the stubbed SDK clock exactly once."""
            sim.current_time_step_index += 1
        sim.step = sim_step
        env = types.SimpleNamespace(
            executor=types.SimpleNamespace(
                controller=types.SimpleNamespace(config=types.SimpleNamespace(
                    max_thrust=2., max_body_rate=[5., 5., 5.], rate_gain=[1., 1., 1.],
                    max_moment=[10., 10., 10.])), inertia=Tensor([[1., 0., 0.],
                                                                  [0., 1., 0.],
                                                                  [0., 0., 1.]])),
            mass=1., estimate=types.SimpleNamespace(body=body), force=Tensor([[[0., 0., 0.]]]),
            torque=Tensor([[[0., 0., 0.]]]), supervisor=Supervisor(), evaluator=Evaluator(),
            robot=types.SimpleNamespace(permanent_wrench_composer=types.SimpleNamespace(
                set_forces_and_torques=lambda **unused: None)), body_ids=[0], driver=driver,
            sim=sim, scene=types.SimpleNamespace(write_data_to_sim=lambda: None,
                                                  update=lambda **unused: None),
            _sim_step_counter=0, cfg=types.SimpleNamespace(sensor_latency_s=.02),
            previous_velocity=Tensor([[0., 0., 0.]]),
            _update_sensor=lambda *unused: types.SimpleNamespace(body=packet_body, deck=packet_deck),
            deck_sensor=None, ground_sensor=None, vehicle=None,
            terrain=types.SimpleNamespace(env_origins=None), eval_cfg=None)
        step = bridge.IsaacMpcStep.__new__(bridge.IsaacMpcStep)
        step.env, step.tick, step.points = env, 0, []
        step.first_touch_seen, step.diagnostic_terminal = False, diagnostic
        step._diagnostic_sample, step._frozen_force, step._frozen_torque = 0, None, None
        modules = {
            "torch": types.SimpleNamespace(cross=lambda left, right, dim=-1: Tensor(
                __import__("numpy").cross(_array(left), _array(right), axis=dim))),
            "quadcopter_waypoint.landing_v2.backends.isaac": types.SimpleNamespace(
                read_body_state=lambda unused: body,
                read_truth=lambda *args, **kwargs: (kwargs["diagnostics"].update(
                    footprint_inside=[True], robot_xy_from_origin_m=[0.], robot_z_m=[0.],
                    ground_slab_contact=[False], ground_slab_force_n=[0.]) or truth)),
            "quadcopter_waypoint.utils.physical_deck_attitude_math": types.SimpleNamespace(
                quat_apply=lambda quat, value: value,
                quat_apply_inverse=lambda quat, value: value),
        }
        return step, env, evaluator_calls, modules

    def test_entered_edge_freezes_complete_wrench_for_following_interval(self):
        """Freeze force and torque on entry, then scale them without recomputation."""
        step, env, calls, modules = self.make_step()
        with mock.patch.dict(sys.modules, modules):
            entered = step.advance({"control": [3., 1., 2., 3.], "control_phase": "NATIVE",
                                    "applied_scale": 1., "applied_terminal": False})
            captured = step.advance({"control": [19., 4., 4., 4.], "control_phase": "PLACEHOLDER",
                                     "applied_scale": 0., "applied_terminal": True})
        self.assertTrue(entered["capture_owned_next"])
        self.assertFalse(entered["capture_owned"])
        self.assertFalse(entered["applied_terminal"])
        self.assertEqual(entered["applied_control"], [3., 1., 2., 3.])
        self.assertIsNone(entered["transport_placeholder_control"])
        self.assertEqual(entered["force_flu_n"], [0., 0., 3.])
        self.assertEqual(entered["torque_flu_nm"], [1., -2., -3.])
        self.assertTrue(captured["capture_owned_next"])
        self.assertTrue(captured["capture_owned"])
        self.assertTrue(captured["applied_terminal"])
        self.assertEqual(captured["force_flu_n"], [0., 0., 1.5])
        self.assertEqual(captured["torque_flu_nm"], [.5, -1., -1.5])
        self.assertIsNone(captured["applied_control"])
        self.assertEqual(captured["transport_placeholder_control"], [19., 4., 4., 4.])
        self.assertEqual([(row[0], row[3], row[4]) for row in calls],
                         [(1, False, 1.), (2, True, .5)])
        self.assertIs(calls[0][2], calls[1][2])

    def test_planning_boundary_entry_skips_invalid_solve(self):
        """Feed actual bridge records into the scheduler at the tick-206 boundary."""
        step, env, evaluator_calls, modules = self.make_step()
        supervisor_step = env.supervisor.step

        def enter_at_boundary(estimate, dt):
            """Delay estimate-side capture until the solved tick reaches 206."""
            if step.tick < 206:
                return Tensor([False])
            return supervisor_step(estimate, dt)

        env.supervisor.step = enter_at_boundary
        step.observe = lambda: {"tick": step.tick}
        session = Session(invalid_at=42)
        with mock.patch.dict(sys.modules, modules):
            result, _, approach, evidence = execute(session, step)
        self.assertEqual(result["status"], "DEADLINE")
        self.assertEqual(result["handoff_tick"], 201)
        self.assertEqual(evidence["solvers"], list(range(1, 202, 5)))
        self.assertEqual([tick for tick, _ in session.calls], evidence["solvers"])
        self.assertEqual([tick for tick, _ in approach.calls], list(range(1, 201, 5)))
        self.assertEqual(evidence["commands"], list(range(1000)))
        self.assertEqual(len(evaluator_calls), 1000)
        edge = evidence["ticks"][205]
        self.assertEqual((edge["tick"], edge["applied_terminal"], edge["capture_owned_next"]),
                         (206, False, True))
        self.assertEqual(edge["control_phase"], "DIAGNOSTIC_NATIVE_U0")
        self.assertEqual(edge["applied_control"], [11., .2, 0., 0.])
        self.assertEqual(evidence["ticks"][206]["force_flu_n"], [0., 0., 5.5])
        self.assertEqual(evidence["ticks"][206]["torque_flu_nm"], [.1, 0., 0.])
        self.assertTrue(all(row["control_phase"] == "CAPTURE_TRANSPORT_PLACEHOLDER"
                            and row["applied_terminal"] and row["applied_control"] is None
                            for row in evidence["ticks"][206:]))

    def test_legacy_mode_does_not_consume_supervisor_or_evaluator(self):
        """Keep the pre-existing non-diagnostic command path independent of capture state."""
        step, unused_env, calls, modules = self.make_step(diagnostic=False)
        with mock.patch.dict(sys.modules, modules):
            record = step.advance({"control": [4., 0., 0., 0.], "control_phase": "LEGACY",
                                   "applied_scale": .25, "applied_terminal": True})
        self.assertEqual(record["force_flu_n"], [0., 0., 1.])
        self.assertTrue(record["applied_terminal"])
        self.assertFalse(record["capture_owned_next"])
        self.assertFalse(record["capture_owned"])
        self.assertEqual(calls, [])


class OwnerSettlementTests(unittest.TestCase):
    """Exercise the actual owner frame, settlement, and two-close cleanup boundary."""

    def run_owner(self, failure):
        """Run a software-only owner fixture and return durable evidence and close attempts."""
        files = {}
        directories = set()
        next_fd = iter(range(100, 1000))
        descriptors = {}

        class MemoryFile(io.StringIO):
            """Persist text writes into the fixture's in-memory file mapping."""
            def __init__(self, path, exclusive=False):
                """Open one in-memory text file, enforcing exclusive creation when requested."""
                self.path = str(path)
                if exclusive and self.path in files:
                    raise FileExistsError(self.path)
                super().__init__(files.get(self.path, b"").decode())
                self.fd = next(next_fd)
                descriptors[self.fd] = self

            def fileno(self):
                """Return a synthetic descriptor accepted by the mocked fsync boundary."""
                return self.fd

            def flush(self):
                """Make current text immediately visible to later in-memory reads."""
                files[self.path] = self.getvalue().encode()

            def close(self):
                """Persist the final text before closing the stream."""
                if not self.closed:
                    self.flush()
                super().close()

        class MemoryPath:
            """Provide only the pathlib surface used by the real owner settlement path."""
            def __init__(self, value):
                """Normalize an absolute fixture path without touching the host filesystem."""
                self.value = str(value)

            def __truediv__(self, child):
                """Join one child name to this in-memory path."""
                return MemoryPath(self.value.rstrip("/") + "/" + str(child))

            def __str__(self):
                """Return the path consumed by subprocess protocol fixtures."""
                return self.value

            @property
            def name(self):
                """Return the final path component."""
                return self.value.rsplit("/", 1)[-1]

            def mkdir(self, **unused):
                """Record directory creation entirely in memory."""
                directories.add(self.value)

            def open(self, mode="r", **unused):
                """Open an in-memory text stream with pathlib-compatible modes."""
                return MemoryFile(self, exclusive="x" in mode)

            def write_text(self, value):
                """Store UTF-8 fixture input data and return its byte count."""
                files[self.value] = value.encode()
                return len(files[self.value])

            def write_bytes(self, value):
                """Store binary frame or encoding output data in memory."""
                files[self.value] = bytes(value)
                return len(value)

            def read_text(self):
                """Decode one durable evidence document from memory."""
                return files[self.value].decode()

            def read_bytes(self):
                """Return bytes for owner digest and JSON input operations."""
                return files[self.value]

            def exists(self):
                """Report whether an in-memory file or directory exists."""
                return self.value in files or self.value in directories

            def is_file(self):
                """Report whether this path names an in-memory file."""
                return self.value in files

            def stat(self):
                """Expose the encoded byte size needed by the video manifest."""
                return types.SimpleNamespace(st_size=len(files[self.value]))

        root = MemoryPath("/fixture")
        for name in ("trajectory", "template", "model", "solver"):
            (root / name).write_text("{}")
        registration = {
            "output_dir": str(root / "out"), "deadline_unix": owner.time.time() + 60,
            "budget": {"native_solves": 10, "command_steps": 6, "solver_calls": 1},
            "trajectory": str(root / "trajectory"), "table_config": {},
            "initial_template": str(root / "template"), "model": str(root / "model"),
            "executable": str(root / "solver"), "scene": owner.SCENES[0],
        }
        close_calls = []
        guard = types.SimpleNamespace(reserved=0, completed=0)

        class Archive:
            """Provide a minimal trajectory archive context."""
            def __enter__(self):
                """Return this archive fixture."""
                return self

            def __exit__(self, *unused):
                """Close the archive without an external resource."""

            def __getitem__(self, unused):
                """Return one empty registered trajectory column."""
                return []

        class StubPlant:
            """Implement the owner plant protocol without native physics."""
            def __init__(self):
                """Start at the deadline only for the deadline fixture."""
                self.tick = 1000 if failure == "deadline" else 0

            def prefix(self, *unused):
                """Accept replay evidence requests."""

            def observe(self):
                """Return one causal arrived packet."""
                return {"tick": self.tick, "source_time_s": self.tick * .01}

            def advance(self, unused):
                """Advance one command and its worker accounting."""
                self.tick += 1
                guard.reserved += 1
                guard.completed += 1
                return {"tick": self.tick, "time_s": self.tick * .01, "fatal": False}

        class StubSession:
            """Inject operation and settlement failures through the real owner path."""
            def __init__(self, *unused):
                """Accept the registered executable and stderr stream."""

            def __enter__(self):
                """Enter this session fixture."""
                return self

            def __exit__(self, *unused):
                """Optionally fail settlement after an earlier operation error."""
                if failure in ("settlement", "original"):
                    raise RuntimeError("session settlement failure")

            def observe(self, *unused):
                """Return a stop or raise the original operation exception."""
                if failure == "original":
                    raise ValueError("original solver failure")
                return {"control": None}

        class RGB:
            """Represent an actual-shape nonempty native frame."""
            shape, dtype = (720, 1280, 3), "uint8"

            def any(self):
                """Report that pixels exist."""
                return True

        class Image:
            """Persist the fixture frame selected by the real capture function."""
            def save(self, path):
                """Write a non-video PNG marker."""
                MemoryPath(path).write_bytes(b"png")

        task = types.SimpleNamespace(
            mass=1., set_profile=lambda *args, **kwargs: None,
            sim=types.SimpleNamespace(render=lambda: None),
            render=lambda **kwargs: None if failure == "render" else RGB())
        env = types.SimpleNamespace(
            unwrapped=task, reset=lambda **kwargs: None,
            close=lambda: (close_calls.append("env"),
                           (_ for _ in ()).throw(RuntimeError("env close failure"))
                           if failure == "close" else None)[-1])
        app = types.SimpleNamespace(
            close=lambda: (close_calls.append("app"),
                           (_ for _ in ()).throw(RuntimeError("app close failure"))
                           if failure == "close" else None)[-1])

        def process(argv, **unused):
            """Fail encoding explicitly; no fixture MP4 is ever presented as real video."""
            if failure == "encoding" and "-framerate" in argv:
                raise RuntimeError("encoding failure")
            if "-framerate" in argv:
                MemoryPath(argv[-1]).write_bytes(b"mp4")
            if MemoryPath(argv[0]).name == "ffprobe":
                return types.SimpleNamespace(stdout=json.dumps({"streams": [{
                    "codec_name": "h264", "pix_fmt": "yuv420p", "width": 1280,
                    "height": 720, "r_frame_rate": "20/1"}]}))
            return types.SimpleNamespace(stdout="")

        error = None
        modules = {"PIL": types.SimpleNamespace(
            Image=types.SimpleNamespace(fromarray=lambda unused: Image()))}
        try:
            with mock.patch.dict(sys.modules, modules), \
                    mock.patch.object(owner.subprocess, "run", side_effect=process), \
                    mock.patch.object(owner, "Path", MemoryPath), \
                    mock.patch.object(owner.os, "open", side_effect=lambda path, *unused:
                                      next(next_fd)), \
                    mock.patch.object(owner.os, "write", return_value=0), \
                    mock.patch.object(owner.os, "fsync", return_value=None), \
                    mock.patch.object(owner.os, "close", return_value=None):
                owner.run_native(
                    registration, lambda *args, **kwargs: (None, app, env),
                    lambda *args: guard, StubSession,
                    types.SimpleNamespace(load=lambda *args, **kwargs: Archive()),
                    step_type=lambda *args: StubPlant(), table_type=lambda *args: object())
        except BaseException as exc:
            error = exc
        output = MemoryPath(registration["output_dir"])
        evidence = {}
        for name in ("completion.json", "video_manifest.json", "cleanup_faults.json"):
            if (output / name).exists():
                evidence[name] = json.loads((output / name).read_text())
        return error, evidence, close_calls

    def test_render_encoding_deadline_and_settlement_are_durable(self):
        """Record every presentation/deadline/settlement failure without pretend video."""
        for failure, error_type in (("render", RuntimeError), ("encoding", RuntimeError),
                                    ("deadline", TimeoutError), ("settlement", RuntimeError)):
            error, evidence, closes = self.run_owner(failure)
            self.assertIsInstance(error, error_type)
            self.assertEqual(evidence["completion.json"]["status"], "ERROR")
            if failure in ("render", "encoding"):
                self.assertEqual(evidence["video_manifest.json"]["transfer_status"],
                                 "INVALID_OR_MISSING_MP4")
            self.assertEqual(closes, ["env", "app"])

    def test_original_exception_survives_settlement_and_both_close_failures(self):
        """Preserve the first operation exception while attempting both SDK closes."""
        error, evidence, closes = self.run_owner("original")
        self.assertIsInstance(error, ValueError)
        self.assertEqual(str(error), "original solver failure")
        self.assertEqual(evidence["completion.json"]["error"],
                         "ValueError: original solver failure")
        self.assertEqual(closes, ["env", "app"])
        error, evidence, closes = self.run_owner("close")
        self.assertIsNone(error)
        self.assertEqual(closes, ["env", "app"])
        self.assertEqual(len(evidence["cleanup_faults.json"]["faults"]), 2)


if __name__ == "__main__":
    unittest.main()
