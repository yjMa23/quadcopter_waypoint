#!/usr/bin/env python3
"""Build the read-only M1 MPC COMMIT/WAIT interface diagnostic."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


SCENARIOS = (
    "w64200-i62200-d090", "w64200-i62201-d090",
    "w64201-i62200-d090", "w64201-i62201-d090",
)
SOURCE_089 = "b6bb5744b745a8e8c64962e5cc2a7f22a06dc608"
MPC_SOURCE = "e2529c2c7d9b9fd2a5b8a6af8922be8a0a4f2c57"


def read_json(path):
    """Read one JSON document from path and return the decoded value."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_rows(path):
    """Yield non-empty JSON-lines records from a read-only archive."""
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def sha256(path):
    """Return the raw SHA256 identity of a file without modifying it."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def vector_error(left, right):
    """Return the Euclidean error between equal-length numeric vectors."""
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(left, right)))


def rotate_wxyz(quaternion, vector):
    """Rotate a 3-vector by a unit quaternion stored in wxyz order."""
    w, x, y, z = quaternion
    qv = (x, y, z)
    cross = lambda a, b: (a[1] * b[2] - a[2] * b[1],
                          a[2] * b[0] - a[0] * b[2],
                          a[0] * b[1] - a[1] * b[0])
    first = cross(qv, vector)
    second = cross(qv, first)
    return [vector[i] + 2.0 * (w * first[i] + second[i]) for i in range(3)]


def material_point(position, quaternion, velocity, omega, offset):
    """Compute a rigid material point's world position and velocity."""
    arm = rotate_wxyz(quaternion, offset)
    omega_cross_arm = (omega[1] * arm[2] - omega[2] * arm[1],
                       omega[2] * arm[0] - omega[0] * arm[2],
                       omega[0] * arm[1] - omega[1] * arm[0])
    return ([position[i] + arm[i] for i in range(3)],
            [velocity[i] + omega_cross_arm[i] for i in range(3)])


def terminal_history(events):
    """Extract the four genuine 089 direction-90 terminal histories."""
    found = {}
    for event in read_rows(events):
        if event.get("event") != "terminal" or event.get("direction_deg") != 90:
            continue
        sid = event["scenario_id"]
        if sid not in SCENARIOS or event.get("method") != "u020":
            raise ValueError("unexpected direction-90 terminal identity")
        metrics = event["metrics"]
        found[sid] = {
            "slot": event["slot"],
            "history": {
                "success": event["row"]["success"],
                "reason": event["row"]["reason"],
                "first_touch_s": metrics["events_s"]["touch"],
                "support_established": metrics["truth_support_established"],
                "hold_complete_s": metrics["events_s"]["hold_complete"],
                "verdict_time_s": metrics["verdict_time_s"],
                "failure_stage": metrics["failure_stage"],
            },
            "residuals": event.get("residuals", {}),
        }
    if set(found) != set(SCENARIOS):
        raise ValueError("the four frozen direction-90 terminals are required")
    return found


def inspect_samples(samples, terminals):
    """Reconstruct raw sample coordinates, material points, normals and clocks."""
    slots = {value["slot"]: sid for sid, value in terminals.items()}
    result = {sid: {"reset_count": 0, "solved_count": 0, "last_time_s": 0.0,
                    "max_errors": {"episode_clock_s": 0.0, "raw_body_pose_to_sdk_m": 0.0,
                                   "raw_deck_top_position_m": 0.0, "raw_deck_top_velocity_mps": 0.0,
                                   "target_position_m": 0.0, "target_velocity_mps": 0.0,
                                   "body_foot_position_m": 0.0, "body_foot_velocity_mps": 0.0,
                                   "raw_xyzw_to_wxyz": 0.0, "deck_normal_unit": 0.0}}
              for sid in SCENARIOS}
    for row in read_rows(samples):
        sid = slots.get(row.get("slot"))
        if sid is None:
            continue
        record = result[sid]
        if row.get("kind") == "reset":
            record["reset_count"] += 1
        elif row.get("kind") == "solved":
            time_s = row["episode_time_s"]
            clock_error = abs(time_s - record["last_time_s"] - 0.01)
            if row.get("dt_s") != 0.01 or clock_error > 1e-9:
                raise ValueError("non-monotonic native episode clock")
            if "p_c_w" not in row.get("truth", {}) or "offsets" not in row:
                raise ValueError("native coordinate evidence is absent")
            errors = record["max_errors"]
            errors["episode_clock_s"] = max(errors["episode_clock_s"], clock_error)
            body_raw, deck_raw = row["body_pose_xyzw"], row["deck_pose_xyzw"]
            body_q = [body_raw[6], *body_raw[3:6]]
            deck_q = [deck_raw[6], *deck_raw[3:6]]
            errors["raw_xyzw_to_wxyz"] = max(
                errors["raw_xyzw_to_wxyz"], vector_error(body_q, row["sdk_body"]["q_w"]),
                vector_error(deck_q, row["deck_top"]["q_w"]))
            errors["raw_body_pose_to_sdk_m"] = max(
                errors["raw_body_pose_to_sdk_m"], vector_error(body_raw[:3], row["sdk_body"]["p_w"]))
            deck_twist = row["deck_twist_w"]
            deck_top_p, deck_top_v = material_point(
                deck_raw[:3], deck_q, deck_twist[:3], deck_twist[3:], [0.0, 0.0, 0.02])
            errors["raw_deck_top_position_m"] = max(
                errors["raw_deck_top_position_m"], vector_error(deck_top_p, row["deck_top"]["p_w"]))
            errors["raw_deck_top_velocity_mps"] = max(
                errors["raw_deck_top_velocity_mps"], vector_error(deck_top_v, row["deck_top"]["v_w"]))
            target_p, target_v = material_point(
                deck_top_p, deck_q, deck_top_v, deck_twist[3:], row["offsets"]["r_dc_m"])
            errors["target_position_m"] = max(errors["target_position_m"],
                                                vector_error(target_p, row["truth"]["p_c_w"]))
            errors["target_velocity_mps"] = max(errors["target_velocity_mps"],
                                                  vector_error(target_v, row["truth"]["v_c_w"]))
            body_twist = row["body_twist_w"]
            foot_p, foot_v = material_point(
                body_raw[:3], body_q, body_twist[:3], body_twist[3:], row["offsets"]["r_bf_m"])
            errors["body_foot_position_m"] = max(errors["body_foot_position_m"],
                                                   vector_error(foot_p, row["truth"]["p_f_w"]))
            errors["body_foot_velocity_mps"] = max(errors["body_foot_velocity_mps"],
                                                     vector_error(foot_v, row["truth"]["v_f_w"]))
            normal = rotate_wxyz(deck_q, [0.0, 0.0, 1.0])
            errors["deck_normal_unit"] = max(
                errors["deck_normal_unit"], abs(math.sqrt(sum(v * v for v in normal)) - 1.0))
            record["solved_count"] += 1
            record["last_time_s"] = time_s
    for sid, record in result.items():
        if record["reset_count"] != 2 or record["solved_count"] == 0:
            raise ValueError("reset-prefix evidence is incomplete")
        if abs(record["last_time_s"] - terminals[sid]["history"]["verdict_time_s"]) > 1e-9:
            raise ValueError("sample and terminal clocks disagree")
    return result


def build_document(args):
    """Construct the diagnostic from the four caller-supplied frozen inputs."""
    registration = read_json(args.registration)
    inventory = read_json(args.mpc_inventory)
    if registration.get("candidate_sha") != SOURCE_089:
        raise ValueError("089 source identity differs")
    if inventory.get("source", {}).get("commit") != MPC_SOURCE:
        raise ValueError("MPC source identity differs")
    terminals = terminal_history(args.events)
    sample_audit = inspect_samples(args.samples, terminals)
    pairs = []
    for sid in SCENARIOS:
        pairs.append({
            "scenario_id": sid,
            "legality_status": "UNOBSERVABLE_MPC_INTERFACE",
            "a_status": "NOT_RUN_MPC_INTERFACE_BLOCKED",
            "b_status": "NOT_RUN_MPC_INTERFACE_BLOCKED",
            "comparison": "UNRESOLVED",
            "legal_state_count": None,
            "first_foot_normal_velocity": None,
            "first_foot_tangential_speed": None,
            "missing_reason": "Archive has no independent first-foot identity/velocity; center/proxy values and fatal zero placeholders cannot establish first-foot material-point velocity.",
            "counterfactual_available": False,
            "historical_uav_suffix_reused": False,
            "history": terminals[sid]["history"],
            "a": {"success": None, "commit_time_s": None, "first_touch_s": None, "hold_complete_s": None, "verdict_time_s": None},
            "b": {"success": None, "commit_time_s": None, "first_touch_s": None, "hold_complete_s": None, "verdict_time_s": None},
        })
    max_clock_error = max(value["max_errors"]["episode_clock_s"] for value in sample_audit.values())
    max_point_velocity_error = max(value["max_errors"]["target_velocity_mps"] for value in sample_audit.values())
    sources = [{"role": role, "path": str(Path(path).resolve()), "raw_sha256": sha256(path)}
               for role, path in (("events", args.events), ("samples", args.samples),
                                  ("registration", args.registration), ("mpc_inventory", args.mpc_inventory))]
    return {
        "schema_version": 1,
        "scope": "INTERFACE_DIAGNOSTIC",
        "scientific_status": ["BLOCKED_MPC_ACTION_AND_PLANT_INTERFACE", "BLOCKED_MODEL_AND_CONTACT_GEOMETRY_MAPPING"],
        "wait_value_hypothesis": "UNTESTED",
        "source_089_commit": SOURCE_089,
        "mpc_source_commit": MPC_SOURCE,
        "wait_period_s": 0.05,
        "physics_ticks_per_wait": 5,
        "physics_dt_s": 0.01,
        "historical_policy_dt_s": 0.04,
        "original_deadline_s": 10,
        "performance_denominator": 0,
        "new_execution": {"physics_steps": 0, "policy_forwards": 0, "training_updates": 0, "ab_branches_started": 0},
        "paired_089": pairs,
        "sources": sources,
        "archive_audit_reused": {"scenes": 12, "history_rows": 9812, "full_old_audit_rerun": False},
        "sample_audit": sample_audit,
        "coordinate_alignment": {
            "scope": "Archive identities validated; cross-MPC state alignment NOT_VALIDATED because no callable MPC state exists.",
            "frames": {
                "isaac": "ENU world / FLU body / quaternion wxyz",
                "raw_pose": "position ENU plus quaternion xyzw; reorder xyzw -> wxyz before rotation",
                "mpc": "NED world / FRD body / quaternion wxyz",
                "world_formula": "p_ned=[p_enu_y,p_enu_x,-p_enu_z]",
                "body_formula": "v_frd=[v_flu_x,-v_flu_y,-v_flu_z]",
                "quaternion_formula": "q_wxyz=(q_xyzw[3],q_xyzw[0],q_xyzw[1],q_xyzw[2]); then apply fixed ENU-to-NED and FLU-to-FRD basis rotations",
            },
            "clocks": {"episode_clock": "strictly ordered at 0.01 s", "reset_epoch": "each branch must share the same 089 reset epoch", "deadline": "reset_epoch+10.0 s", "real_contact_vs_observation": "truth touch is real contact; estimated touch is delayed observation and is not substituted"},
            "offset": {"formula": "p_target=p_deck_top+R_deck*r_dc", "raw_sample_max_target_position_error_m": max(value["max_errors"]["target_position_m"] for value in sample_audit.values())},
            "normals": {"formula": "n_world=R_deck*[0,0,1]_deck", "raw_sample_max_unit_norm_error": max(value["max_errors"]["deck_normal_unit"] for value in sample_audit.values()), "cross_mpc_normal_error": None, "status": "ARCHIVE_RECONSTRUCTED_CROSS_MPC_NOT_VALIDATED"},
            "material_point_velocity": {"formula": "v_point=v_origin+omega_world cross (R*r)", "archive_max_native_point_velocity_error_mps": max_point_velocity_error, "first_foot_status": "UNOBSERVABLE_WITH_CENTER_OR_SINGLE_PROXY"},
            "measured_archive_max_episode_clock_error_s": max_clock_error,
            "per_scenario_raw_reconstruction": {sid: sample_audit[sid]["max_errors"] for sid in SCENARIOS},
        },
        "timing_contract": {"wait_s": 0.05, "wait_ticks": 5, "common_primary_dwell_s": 1.0, "mpc_dwell_s": 0.1, "isaac_support_s": 0.12, "isaac_unload_s": 0.4, "isaac_zero_output_hold_s": 1.0, "historical_static_30s_applies": False},
        "model_compatibility": {"status": "BLOCKED_MODEL_AND_CONTACT_GEOMETRY_MAPPING", "mpc_mass_kg": 1.5, "mpc_inertia_kg_m2": [0.025, 0.03, 0.045], "mpc_com_m": [0.02, -0.01, 0.03], "mpc_contact": "four FRD feet and 2.4 m deck", "isaac_mass_kg": 0.028200002387166023, "isaac_inertia_kg_m2": [0.000016571999367442913, 0.00001665600029809866, 0.000029262002499308437], "isaac_contact": "single proxy r_bf=[0,0,-0.035] m and 0.5 m deck", "physical_performance_comparable": False},
        "missing_interfaces": [
            "observe_candidate(): expose the frozen model-selected candidate without committing",
            "step(COMMIT_CURRENT|WAIT_ONE_PERIOD): advance exactly 0.05 s for WAIT while model owns legality, recovery and abort",
            "restore/reset-prefix replay: deterministic prefix replay is known; arbitrary hidden-state restore is missing",
            "shared terminal_rollout(): genuine MPC/NMPC and plant closed loop through the fixed deadline",
            "causal forecast/noise stream indexed by absolute time without future-truth predictor peeking",
            "independent first-foot contact identity and material-point velocity observer",
            "shared mass/inertia/COM/actuator/collision/contact and deck-geometry model mapping",
        ],
    }


def write_artifacts(document, output_dir):
    """Write the final worker-only evidence artifacts to output_dir."""
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "diagnostic.json").write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    pairs = document["paired_089"]
    (directory / "paired_089.json").write_text(json.dumps(pairs, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    history = ("success", "reason", "first_touch_s", "support_established", "hold_complete_s", "verdict_time_s", "failure_stage")
    fields = ["scenario_id", "legality_status", "a_status", "b_status", "comparison", "legal_state_count", "first_foot_normal_velocity", "first_foot_tangential_speed", "missing_reason"] + ["history_" + key for key in history]
    with (directory / "paired_089.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for pair in pairs:
            row = {key: pair.get(key) for key in fields if not key.startswith("history_")}
            row.update({"history_" + key: pair["history"][key] for key in history})
            writer.writerow(row)
    representative = pairs[0]
    events = [("truth touch", representative["history"]["first_touch_s"]), ("verdict", representative["history"]["verdict_time_s"])]
    marks = "".join('<line x1="{0}" y1="105" x2="{0}" y2="145" stroke="#c2410c" stroke-width="3"/><circle cx="{0}" cy="125" r="6" fill="#c2410c"/><text x="{0}" y="172" text-anchor="middle" font-size="15">{1}: {2:.2f} s</text>'.format(80 + 70 * value, label, value) for label, value in events if value is not None)
    svg = '<svg xmlns="http://www.w3.org/2000/svg" width="900" height="230" viewBox="0 0 900 230"><rect width="900" height="230" fill="white"/><text x="450" y="30" text-anchor="middle" font-size="20" font-weight="bold">Historical interface diagnostic — A/B not run</text><text x="450" y="58" text-anchor="middle" font-size="16">{}</text><line x1="80" y1="125" x2="780" y2="125" stroke="#334155" stroke-width="4"/>{}<text x="80" y="210" font-size="14">Archived 089 trajectory only; no counterfactual curves.</text></svg>'.format(representative["scenario_id"], marks)
    (directory / "representative_timing.svg").write_text(svg + "\n", encoding="utf-8")


def parse_args():
    """Parse the exact public read-only CLI and optional worker output path."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", action="store_true", required=True)
    parser.add_argument("--events", required=True)
    parser.add_argument("--samples", required=True)
    parser.add_argument("--registration", required=True)
    parser.add_argument("--mpc-inventory", required=True, dest="mpc_inventory")
    parser.add_argument("--output-dir")
    return parser.parse_args()


def main():
    """Emit one JSON object; write only when --output-dir is explicit."""
    args = parse_args()
    document = build_document(args)
    if args.output_dir:
        write_artifacts(document, args.output_dir)
    print(json.dumps(document, ensure_ascii=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
