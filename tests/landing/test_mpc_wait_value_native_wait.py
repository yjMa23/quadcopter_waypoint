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
               "mapping_id": "map", "model_configuration_id": "frozen-089",
               "candidate_id": "candidate-8", "command_id": "wait-3"}
    packets = [{"tick": 96 + i, "arrival_time_s": .96 + .01 * i,
                "controller_id": "owner", "source_id": "arrived", "mapping_id": "map",
                "position_m": [0, 0, 0], "velocity_mps": [0.01, 0, 0],
                "attitude_rad": [0, 0, 0], "angular_rate_radps": [0, 0, 0]} for i in range(5)]
    model = {"configuration_id": "frozen-089", "mass_kg": .0282, "com_m": [0, 0, 0], "inertia_kgm2": [1, 1, 1],
             "contact_proxy_id": "single", "contact_radius_m": .02,
             "actuator_configuration_id": "frozen", "command_acceleration_mps2": 1.0,
             "command_angular_acceleration_radps2": 1.0, "support_margin_m": .01,
             "actuation_error_m": .001}
    controls = {"controller_id": "owner", "source_id": "arrived", "mapping_id": "map",
                "candidate_id": "candidate-8", "command_id": "wait-3", "adopted_approach": [0, 0, 0, 0],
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
    bad_model = copy.deepcopy(model); bad_model["support_margin_m"] = 0
    assert native_wait.produce_wait_evidence(receipt, packets, bad_model, controls, bounds)["status"] == "NEGATIVE"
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


def test_post_wait_requires_measurements_controls_and_exact_sequence():
    """Reject clock-only rollout and validate complete post-action observation transport."""
    receipt, _, _, _, _ = fixture()
    observations = [{"epoch": 1, "receipt_sequence": 3, "tick": 101 + index,
                     "source_time_s": 1.01 + .01 * index, "controller_id": "owner",
                     "source_id": "arrived", "mapping_id": "map",
                     "measurement": [0.0] * 6, "applied_control": [0.0] * 4,
                     "owner_validated_provenance": True} for index in range(5)]
    result = native_wait.verify_post_wait_observations(receipt, observations)
    assert result["status"] == "UNKNOWN"
    assert result["structural_observations_consistent"] is True
    assert "observations_verified" not in result
    missing = copy.deepcopy(observations); missing[2].pop("measurement")
    assert "measurement" in native_wait.verify_post_wait_observations(receipt, missing)["reason"]
    duplicate = copy.deepcopy(observations); duplicate[3]["tick"] = duplicate[2]["tick"]
    assert native_wait.verify_post_wait_observations(receipt, duplicate)["status"] == "UNKNOWN"
