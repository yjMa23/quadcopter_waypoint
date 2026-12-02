"""Pure-software regression for causal M1 native-WAIT evidence transport."""
import copy
import importlib.util
from pathlib import Path

MODULE = Path(__file__).parents[2] / "scripts/landing/mpc_wait_value_native_wait.py"
SPEC = importlib.util.spec_from_file_location("native_wait", MODULE)
native_wait = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(native_wait)


def fixture():
    """Return a complete controlled evidence fixture with no physics claim."""
    receipt = {"epoch": 1, "clock_sequence": 2, "request_sequence": 3,
               "owner_generation": 4, "binder_generation": 5, "prediction_generation": 6,
               "source_sequence": 7, "point_index": 8, "prepared_time_s": 1.0,
               "deadline_s": 10.0, "controller_id": "owner", "source_id": "arrived",
               "mapping_id": "map"}
    packets = [{"tick": 96 + i, "arrival_time_s": .96 + .01 * i} for i in range(5)]
    model = {"mass_kg": .0282, "com_m": [0, 0, 0], "inertia_kgm2": [1, 1, 1],
             "contact_proxy_id": "single", "contact_radius_m": .02,
             "actuator_configuration_id": "frozen"}
    controls = {"mapping_id": "map", "adopted_approach": [0, 0, 0, 0],
                "prospective_wait": [0, 0, 0, 0]}
    bounds = {name: [value] * 5 for name, value in
              (("sensor_age_s", .001), ("translation_bound_m", .001),
               ("rotation_bound_rad", .001), ("execution_error_m", .001),
               ("footprint_margin_m", .01))}
    bounds["qualification"] = [{key: "PHYSICALLY_SUPPORTED" for key in
                                ("motion", "actuation", "collision")} for _ in range(5)]
    bounds["earliest_terminal_after_wait_s"] = 8.0
    return receipt, packets, model, controls, bounds


def test_complete_fixture_remains_unknown_without_owner_provenance():
    """Report conditional cells but never promote a caller-controlled fixture."""
    args = fixture()
    result = native_wait.produce_wait_evidence(*args)
    assert result["status"] == "UNKNOWN" and len(result["conditional_cells"]) == 5
    assert native_wait.produce_wait_evidence(args[0], args[1][:-1], *args[2:])["status"] == "UNKNOWN"


def test_missing_negative_forged_and_timestamp():
    """Reject absent proof, unsafe geometry, mapping forgery, and stale timing."""
    receipt, packets, model, controls, bounds = fixture()
    bad = copy.deepcopy(bounds); bad["qualification"][2]["collision"] = "UNQUALIFIED"
    assert "collision" in native_wait.produce_wait_evidence(receipt, packets, model, controls, bad)["reason"]
    bad = copy.deepcopy(bounds); bad["footprint_margin_m"][1] = 0
    assert native_wait.produce_wait_evidence(receipt, packets, model, controls, bad)["status"] == "NEGATIVE"
    forged = copy.deepcopy(controls); forged["mapping_id"] = "forged"
    assert native_wait.produce_wait_evidence(receipt, packets, model, forged, bounds)["status"] == "UNKNOWN"
    stale = copy.deepcopy(packets); stale[3]["arrival_time_s"] -= .01
    assert native_wait.produce_wait_evidence(receipt, stale, model, controls, bounds)["status"] == "UNKNOWN"


def test_deadline_semantics_and_no_truth_input():
    """Use earliest post-WAIT completion, not the old endpoint, for deadline rejection."""
    receipt, packets, model, controls, bounds = fixture()
    receipt["endpoint_s"] = 9.5
    assert native_wait.produce_wait_evidence(receipt, packets, model, controls, bounds)["status"] == "UNKNOWN"
    bad = copy.deepcopy(bounds); bad["earliest_terminal_after_wait_s"] = 9.01
    assert native_wait.produce_wait_evidence(receipt, packets, model, controls, bad)["status"] == "NEGATIVE"
    packets[0]["post_state"] = {}
    assert native_wait.produce_wait_evidence(receipt, packets, model, controls, bounds)["status"] == "UNKNOWN"
