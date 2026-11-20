"""Reconstruct the landing approach at the 100 Hz command and native sample boundary."""

import gzip
from itertools import groupby
import json
import math
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from _cold_start_checks import DT_S, vector_error


ROOT = Path(__file__).resolve().parents[2]
CONTROL = yaml.safe_load((ROOT / "configs/landing_v2/control.yaml").read_text())
DECIMATION = 4
LIMIT_EPS = 1e-7
CHECK_TOL = 2e-6
HEIGHT_PHASES = {
    "early_high_above_0p60m": (.60, math.inf),
    "middle_0p15_to_0p60m": (.15, .60),
    "near_below_0p15m": (-math.inf, .15),
    "slowdown_high_0p78_to_0p86m": (.78, .86),
    "slowdown_low_0p23_to_0p30m": (.23, .30),
}


def json_lines(path):
    """Yield JSON records from a plain or gzip line archive."""
    opening = gzip.open if Path(path).suffix == ".gz" else open
    with opening(path, "rt") as source:
        yield from map(json.loads, source)


def native_episodes(path, slots):
    """Yield selected slot IDs and explicit-reset-to-terminal native rows in recorded order."""
    for slot, records in groupby(json_lines(path), key=lambda row: row["slot"]):
        if slot not in slots:
            continue
        first = next(records)
        if first["kind"] != "reset" or first["reset_kind"] != "public":
            raise ValueError(f"Missing explicit native reset for {slot}")
        yield slot, [first, *(r for r in records if r["episode_id"] == first["episode_id"])]


def _arrays(rows, *fields):
    """Collect a nested field from rows into a NumPy array without changing its precision."""
    for field in fields:
        rows = [row[field] for row in rows]
    return np.asarray(rows)


def _rotations(rows):
    """Convert a batch of Isaac Lab wxyz state quaternions to SciPy rotations."""
    q = _arrays(rows, "q_w")
    return Rotation.from_quat(q[:, [1, 2, 3, 0]])


def _project(vectors, limit):
    """Return vectors projected onto the SI norm bound and genuine outside-bound flags."""
    norm = np.linalg.norm(vectors, axis=1)
    return vectors * np.minimum(1, limit / np.maximum(norm, 1e-9))[:, None], norm > limit + LIMIT_EPS


def _projection(raw, prev_v, prev_a):
    """Reconstruct the bounded world-velocity slew and report each norm projection separately."""
    speed = CONTROL["max_speed_mps"]
    target, target_speed = _project(raw, speed)
    desired, acceleration = _project(
        (target - prev_v) / CONTROL["reference_response_time_s"],
        CONTROL["max_reference_acceleration_mps2"],
    )
    delta, jerk = _project(desired - prev_a, CONTROL["max_reference_jerk_mps3"] * DT_S)
    applied, output_speed = _project(prev_v + (prev_a + delta) * DT_S, speed)
    return applied, dict(
        target_speed=target_speed, reference_acceleration=acceleration,
        reference_jerk=jerk, output_speed=output_speed,
    )


def _force_tilt(acceleration):
    """Project the requested ENU specific force into the thrust cone and report tilt limiting."""
    force = acceleration + [0., 0., 9.81]
    force[:, 2] = np.maximum(force[:, 2], 1e-6)
    horizontal = np.linalg.norm(force[:, :2], axis=1)
    maximum = force[:, 2] * math.tan(math.radians(CONTROL["max_tilt_deg"]))
    force[:, :2] *= np.minimum(1., maximum / np.maximum(horizontal, 1e-9))[:, None]
    return force - [0., 0., 9.81], horizontal > maximum + LIMIT_EPS


def _coordinator(current, previous, applied, velocity_error, normal, estimate_height, stage):
    """Rebuild final acceleration using recorded loading and report separate coordinator projections."""
    max_accel = CONTROL["max_acceleration_mps2"]
    prior_v = _arrays(previous, "memory", "velocity")
    applied_a = (applied - prior_v) / DT_S
    loading = _arrays(current, "reference", "loading_mps2")
    loaded = velocity_error * CONTROL["velocity_gain"] + applied_a - normal * loading[:, None]
    base, base_limited = _project(loaded, max_accel)
    wanted = np.maximum(base[:, 2:3] + 9.81, .1) * normal / np.maximum(normal[:, 2:3], .3)
    wanted -= [0., 0., 9.81]
    near = (1. - np.maximum(estimate_height, 0.) / .25).clip(0., 1.)
    speed_weight = (1. - np.linalg.norm(velocity_error, axis=1) / .4).clip(0., 1.)
    slack = CONTROL["terminal_acceleration_slack_mps2"] * stage * near * speed_weight
    # The slack controls optional attitude coordination. Its projection has a separate role
    # from the physical acceleration ball and jerk/tilt caps on the executable command.
    correction, slack_limited = _project(wanted - base, slack)
    combined, coordinated_limited = _project(base + correction, max_accel)
    candidate, candidate_tilt = _force_tilt(combined)
    prior_final = _arrays(previous, "memory", "final_acceleration")
    delta, jerk = _project(candidate - prior_final, CONTROL["max_reference_jerk_mps3"] * DT_S)
    final, final_tilt = _force_tilt(prior_final + delta)
    return final, dict(
        loaded_base_acceleration=base_limited, coordinated_acceleration=coordinated_limited,
        candidate_tilt=candidate_tilt, final_jerk=jerk, final_tilt=final_tilt,
        attitude_coordination_slack=slack_limited & (slack > LIMIT_EPS),
    )


def _aligned(native_rows, public_rows):
    """Fence native/public twins before joining a 25 Hz action to its four solved intervals."""
    if not public_rows or not native_rows or native_rows[0]["kind"] != "reset":
        raise ValueError("Missing trajectory or native reset")
    solved = native_rows[1:]
    if len(solved) != DECIMATION * len(public_rows):
        raise ValueError("Public/native episode length mismatch")
    for step, public in enumerate(public_rows):
        if public["step"] != step or len(public["physics"]) != DECIMATION:
            raise ValueError(f"Incorrect public step sequence at step {step}")
        before = native_rows[step * DECIMATION]
        if vector_error(public["observation"][0], before["observation"]) > CHECK_TOL:
            raise ValueError(f"Public observation mismatch at step {step}")
        for tick, physics in enumerate(public["physics"], step * DECIMATION + 1):
            native, previous = native_rows[tick], native_rows[tick - 1]
            if (native["kind"] != "solved" or native["episode_sample_id"] != tick
                    or native["sample_id"] != physics["sample_id"]
                    or native["reference_packet_id"] != previous["consumed"]["packet_id"]
                    or not math.isclose(native["episode_time_s"], tick * DT_S, abs_tol=1e-8)
                    or not math.isclose(native["reference"]["command"]["time_s"],
                                        native["task_time_s"], abs_tol=1e-8)
                    or vector_error(native["action"], public["action"][0]) > CHECK_TOL
                    or native["contact"] != physics["contact"][0]
                    or native["raw_contact_force_n"] != physics["force"][0]
                    or native["estimate"]["contact_estimate"] != physics["estimated_contact"][0]
                    or native["applied_authority"] != physics["actual_authority"][0]
                    or vector_error(native["truth"]["e_d"], physics["error"][0]) > CHECK_TOL
                    or vector_error(native["truth"]["u_d"], physics["velocity"][0]) > CHECK_TOL
                    or vector_error(native["memory"]["stage"], physics["stage"][0]) > CHECK_TOL
                    or vector_error(native["reference"]["raw_velocity"], physics["raw_reference"][0]) > CHECK_TOL
                    or vector_error(native["memory"]["velocity"], physics["applied_reference"][0]) > CHECK_TOL):
                raise ValueError(f"Public/native command join mismatch at solved tick {tick}")
    return solved


def _control_kinematics(current, previous, decoupled):
    """Return paired command and native point arrays on the supplied authorized intervals."""
    a = _arrays(current, "action").clip(-1., 1.)
    request = (a[:, 3] + 1) * .5
    old_stage = _arrays(previous, "memory", "stage")
    maximum_step = CONTROL["stage_rate_per_s"] * DT_S
    stage = old_stage + (request - old_stage).clip(-maximum_step, maximum_step)
    pre = a[:, :3] * [.4, .4, .3]
    post = pre.copy()
    if not decoupled:
        post[:, 2] *= np.where(post[:, 2] < 0., .1 + .9 * stage, 1.)
    packets = [p["consumed"] for p in previous]
    estimate_body = [p["body"] for p in packets]
    estimate_deck = [p["deck"] for p in packets]
    dr, br = _rotations(estimate_deck), _rotations(estimate_body)
    offset_f = br.apply(_arrays(current, "offsets", "r_bf_m"))
    offset_c = dr.apply(_arrays(current, "offsets", "r_dc_m"))
    v_f_shift = np.cross(_arrays(estimate_body, "omega_w"), offset_f)
    v_c = _arrays(estimate_deck, "v_w") + np.cross(_arrays(estimate_deck, "omega_w"), offset_c)
    valid = _arrays(previous, "estimate", "valid")
    raw = np.where(valid[:, None], v_c + dr.apply(post) - v_f_shift, 0.)
    applied, projections = _projection(
        raw, _arrays(previous, "memory", "velocity"), _arrays(previous, "memory", "acceleration"),
    )
    logged_raw = _arrays(current, "reference", "raw_velocity")
    logged_applied = _arrays(current, "reference", "command", "v_enu_mps")
    estimate_e = _arrays(previous, "estimate", "e_d")
    estimate_u = _arrays(previous, "estimate", "u_d")
    velocity_error = logged_applied - _arrays(estimate_body, "v_w")
    final, final_projections = _coordinator(
        current, previous, logged_applied, velocity_error, dr.apply([0., 0., 1.]), estimate_e[:, 2], stage,
    )
    errors = dict(
        stage=vector_error(stage, _arrays(current, "memory", "stage")),
        raw_world_velocity_mps=vector_error(raw, logged_raw),
        applied_world_velocity_mps=vector_error(applied, logged_applied),
        final_acceleration_mps2=vector_error(final, _arrays(current, "reference", "final_acceleration")),
    )
    if max(errors.values()) > CHECK_TOL:
        raise ValueError(f"Causal stage / rigid-motion reference / limiter replay mismatch: {errors}")

    # Invert both references on the same delayed geometry used by the control mapping.
    # For actual tracking, use the contemporaneous native rotation and both native point offsets.
    applied_d = dr.inv().apply(logged_applied + v_f_shift - v_c)
    native_deck_rotation = _rotations([r["deck_top"] for r in current])
    truth_v_c = _arrays(current, "truth", "v_c_w")
    truth_v_f = _arrays(current, "truth", "v_f_w")
    truth_v_b = _arrays(current, "sdk_body", "v_w")
    applied_native = native_deck_rotation.inv().apply(logged_applied + truth_v_f - truth_v_b - truth_v_c)
    world_error = np.linalg.norm(logged_applied - truth_v_b, axis=1)
    truth_u = _arrays(current, "truth", "u_d")
    previous_e = _arrays(previous, "truth", "e_d")
    current_e = _arrays(current, "truth", "e_d")
    aligned = (
        (np.linalg.norm(estimate_e[:, :2], axis=1) < .08)
        & (np.linalg.norm(estimate_u[:, :2], axis=1) < .12)
    )
    data = dict(
        time_s=np.around(_arrays(current, "episode_time_s"), 8),
        policy_step=(_arrays(current, "episode_sample_id") - 1) // DECIMATION,
        reference_packet_id=_arrays(current, "reference_packet_id"),
        raw_a_z=a[:, 2], stage_request=request, filtered_stage=stage,
        stage_rate_limit=np.abs(request - old_stage) > maximum_step + LIMIT_EPS,
        relative_xy_request_mps=pre[:, :2],
        relative_z_before_stage_mps=pre[:, 2], relative_z_after_stage_mps=post[:, 2],
        stage_suppressed_mps=post[:, 2] - pre[:, 2],
        raw_world_reference_mps=logged_raw, applied_world_reference_mps=logged_applied,
        applied_estimated_foot_normal_mps=applied_d[:, 2],
        applied_native_foot_normal_mps=applied_native[:, 2],
        actual_relative_foot_normal_mps=truth_u[:, 2],
        actual_relative_foot_tangent_mps=np.linalg.norm(truth_u[:, :2], axis=1),
        height_rate_d_mps=_arrays(current, "truth", "e_dot_d")[:, 2],
        height_m=current_e[:, 2], height_before_m=previous_e[:, 2],
        estimated_lateral_error_m=np.linalg.norm(estimate_e[:, :2], axis=1),
        lateral_error_m=np.linalg.norm(current_e[:, :2], axis=1),
        rules_alignment_eligible=aligned,
        world_reference_gap_mps=np.linalg.norm(logged_raw - logged_applied, axis=1),
        world_body_tracking_error_mps=world_error,
        native_foot_normal_error_mps=applied_native[:, 2] - truth_u[:, 2],
        legacy_limited=_arrays(current, "reference", "saturated"),
    )
    return data, projections, final_projections, errors


def _phase(data, limit_flags, final_limit_flags, selected):
    """Summarize one physical sample subset with explicit empty and no-projection semantics."""
    count = int(selected.sum())
    if not count:
        return dict(duration_s=0., samples=0)
    values = {key: value[selected] for key, value in data.items()}
    projections = {key: flags[selected] for key, flags in limit_flags.items()}
    final_projections = {key: flags[selected] for key, flags in final_limit_flags.items()}
    hard = np.logical_or.reduce(list(projections.values()))

    def mean(key):
        """Return the mean of one named retained field."""
        return float(values[key].mean())

    def rms(key):
        """Return root mean square of a signed or unsigned tracking residual."""
        return float(np.sqrt(np.mean(values[key] ** 2)))

    return dict(
        duration_s=round(count * DT_S, 8), samples=count,
        first_tick_s=float(values["time_s"][0]), last_tick_s=float(values["time_s"][-1]),
        signed_height_change_m=float(np.sum(values["height_m"] - values["height_before_m"])),
        mean_raw_a_z=mean("raw_a_z"), mean_stage_request=mean("stage_request"),
        mean_filtered_stage=mean("filtered_stage"), stage_rate_limit_fraction=mean("stage_rate_limit"),
        mean_relative_z_before_stage_mps=mean("relative_z_before_stage_mps"),
        mean_relative_z_after_stage_mps=mean("relative_z_after_stage_mps"),
        mean_applied_estimated_foot_normal_speed_mps=mean("applied_estimated_foot_normal_mps"),
        mean_applied_native_foot_normal_speed_mps=mean("applied_native_foot_normal_mps"),
        mean_actual_relative_foot_normal_speed_mps=mean("actual_relative_foot_normal_mps"),
        mean_actual_relative_foot_tangent_speed_mps=mean("actual_relative_foot_tangent_mps"),
        mean_actual_height_rate_mps=mean("height_rate_d_mps"),
        stage_suppressed_command_distance_m=float(values["stage_suppressed_mps"].sum() * DT_S),
        mean_lateral_error_m=mean("lateral_error_m"),
        rules_alignment_eligible_fraction=mean("rules_alignment_eligible"),
        hard_projection_fraction={key: float(flags.mean()) for key, flags in projections.items()} | {
            "any": float(hard.mean()),
        },
        final_coordinator_projection_fraction={key: float(flags.mean()) for key, flags in final_projections.items()},
        legacy_reference_limited_fraction=mean("legacy_limited"),
        smoothing=dict(
            samples_without_current_hard_projection=int((~hard).sum()),
            raw_applied_world_rms_without_current_hard_projection_mps=(
                float(np.sqrt(np.mean(values["world_reference_gap_mps"][~hard] ** 2)))
                if (~hard).any() else None
            ),
            applied_minus_raw_estimated_foot_normal_mean_without_current_hard_projection_mps=(
                float((values["applied_estimated_foot_normal_mps"] -
                       values["relative_z_after_stage_mps"])[~hard].mean()) if (~hard).any() else None
            ),
        ),
        tracking=dict(
            world_body_velocity_rms_mps=rms("world_body_tracking_error_mps"),
            native_foot_normal_velocity_rms_mps=rms("native_foot_normal_error_mps"),
            native_foot_normal_actual_minus_applied_mean_mps=-mean("native_foot_normal_error_mps"),
        ),
    )


def analyze_approach(native_rows, public_rows, *, decoupled=False):
    """Validate alignment and return SI summaries plus authorized per-tick diagnostics."""
    solved = _aligned(native_rows, public_rows)
    contact = next((r["episode_sample_id"] for r in solved if r["contact"]), None)
    active = [i for i, r in enumerate(solved) if r["applied_authority"]]
    controlled = [solved[i] for i in active]
    previous = [native_rows[i] for i in active]
    summary = dict(first_contact_s=None if contact is None else round(contact * DT_S, 8), phases={})
    if not active:
        return summary, []
    data, projections, final_projections, error = _control_kinematics(controlled, previous, decoupled)
    tick_ids = _arrays(controlled, "episode_sample_id")
    # Include the commanded interval ending at touchdown. Native post-solve speed on that one
    # tick can contain the contact impulse. The prior-height band is fixed across the methods.
    approach = tick_ids <= contact if contact is not None else tick_ids > 0
    masks = {"controlled": tick_ids > 0, "precontact": approach}
    masks.update({
        name: approach & (data["height_before_m"] > low) & (data["height_before_m"] <= high)
        for name, (low, high) in HEIGHT_PHASES.items()
    })
    summary["phases"] = {key: _phase(data, projections, final_projections, mask) for key, mask in masks.items()}
    summary["max_reconstruction_error"] = error
    summary["first_rules_alignment_eligible_s"] = next(
        (float(t) for t, aligned in zip(data["time_s"], data["rules_alignment_eligible"]) if aligned), None,
    )
    summary["hard_projection_fraction"] = summary["phases"]["precontact"].get("hard_projection_fraction")
    keys, fields = zip(*(
        data | {f"hard_{key}": flag for key, flag in (projections | final_projections).items()}
    ).items())
    return summary, [dict(zip(keys, row)) for row in zip(*(field.tolist() for field in fields))]


def verify_runtime_default(native_rows):
    """Check default production planner on each recorded action, input packet, and prior memory."""
    import torch
    from quadcopter_waypoint.landing_v2.contracts import KinematicState, StateEstimate, VehicleModel
    from quadcopter_waypoint.landing_v2.geometry import contact_state
    from quadcopter_waypoint.landing_v2.observation import ControlMemory
    from quadcopter_waypoint.landing_v2.reference import ControlLimits, ReferencePlanner

    pairs = [(r, p) for p, r in zip(native_rows, native_rows[1:]) if r["applied_authority"]]
    current, previous = zip(*pairs)
    offsets = current[0]["offsets"]
    if any(r["offsets"] != offsets for r in current):
        raise ValueError("Rigid point offsets changed within the recorded flight")
    model = VehicleModel(r_dc_m=tuple(offsets["r_dc_m"]), r_bf_m=tuple(offsets["r_bf_m"]))

    def tensor(rows, *keys, dtype=torch.float32):
        """Load one audit field using the production numeric type."""
        return torch.tensor(_arrays(rows, *keys), dtype=dtype)

    def state(key):
        """Use the arrived raw kinematics the planner available before the solving interval."""
        return KinematicState(**{field: tensor(previous, "consumed", key, field)
                                 for field in KinematicState.__dataclass_fields__})

    body, deck = state("body"), state("deck")
    age = tensor(previous, "estimate", "age_s", dtype=torch.float64)
    valid = tensor(previous, "estimate", "valid", dtype=torch.bool)
    estimate = StateEstimate(
        body, deck, contact_state(body, deck, model),
        tensor(previous, "estimate", "contact_estimate", dtype=torch.bool), age, valid,
        load_valid=valid & (age <= .03 + 1e-9) & torch.tensor(
            [r["consumed"]["imu_acc_w"] is not None for r in previous], dtype=torch.bool,
        ),
    )
    memory = ControlMemory(**{field: tensor(previous, "memory", field)
                             for field in ControlMemory.__dataclass_fields__})
    # Each batch row is an independent archived prior state. The command timestamp is metadata
    # only, and _aligned already checked each real command timestamp against its solved sample.
    with torch.inference_mode():
        actual = ReferencePlanner(model, ControlLimits.from_config()).step(
            tensor(current, "action"), estimate, memory, DT_S, 0.,
        )
    errors = dict(
        raw_world_velocity_mps=vector_error(actual.raw_velocity.numpy(), _arrays(current, "reference", "raw_velocity")),
        applied_world_velocity_mps=vector_error(
            actual.command.v_enu_mps.numpy(), _arrays(current, "reference", "command", "v_enu_mps"),
        ),
        final_acceleration_mps2=vector_error(
            actual.final_acceleration.numpy(), _arrays(current, "reference", "final_acceleration"),
        ),
        loading_mps2=vector_error(actual.loading_mps2.numpy(), _arrays(current, "reference", "loading_mps2")),
        stage=vector_error(memory.stage.numpy(), _arrays(current, "memory", "stage")),
    )
    if max(errors.values()) > CHECK_TOL:
        raise ValueError(f"Default production planner replay mismatch: {errors}")
    return {"authorized_intervals": len(current), "max_error": errors}
