"""Physics-independent checks on recorded CPU solves and their causal actor inputs."""

import math

import numpy as np
from scipy.spatial.transform import Rotation

DT_S = .01
LATENCY_S = .02
STARTUP_SAMPLES = 20


def vector_error(actual, expected):
    """Return the maximum absolute component error, or infinity for invalid numeric values."""
    a, b = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        return math.inf
    return float(np.max(np.abs(a - b), initial=0.0))


def native_pose_error(actual, expected):
    """Return the greater of a position component error (m) and shortest rotation angle (rad)."""
    if len(actual) != 7 or len(expected) != 7 or not math.isfinite(vector_error(actual, expected)):
        return math.inf
    try:
        delta = Rotation.from_quat(actual[3:]) * Rotation.from_quat(expected[3:]).inv()
    except ValueError:
        return math.inf
    return max(vector_error(actual[:3], expected[:3]), float(delta.magnitude()))


def interval_twist(previous_pose, pose, dt):
    """Return ENU linear m/s and angular rad/s between xyz+xyzw poses at the same point."""
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError("Positive finite interval required")
    previous_pose, pose = np.asarray(previous_pose, dtype=float), np.asarray(pose, dtype=float)
    # Left-compose q_next with inverse(q_old) to express the shortest increment in world axes.
    delta = Rotation.from_quat(pose[3:]) * Rotation.from_quat(previous_pose[3:]).inv()
    return np.r_[(pose[:3] - previous_pose[:3]) / dt, delta.as_rotvec() / dt]


def _rotation(state):
    """Read a quaternion from an Isaac Lab wxyz state into SciPy's xyzw convention."""
    q = state["q_w"]
    return Rotation.from_quat([*q[1:], q[0]])


def _state_pose(state):
    """Return xyz+xyzw pose from the packet or SDK state for comparison to PhysX."""
    q = state["q_w"]
    return [*state["p_w"], *q[1:], q[0]]


def _shift_point(pose, twist, offset):
    """Shift a world pose/twist to an offset in the link frame, using v + omega × r."""
    world_offset = Rotation.from_quat(pose[3:]).apply(offset)
    return np.asarray(pose[:3]) + world_offset, twist[:3] + np.cross(twist[3:], world_offset)


def _native_states(row):
    """Compute native-derived body-link and deck-top points and velocities in the world frame."""
    deck_pose, body_pose = row["deck_pose_xyzw"], row["body_pose_xyzw"]
    deck_twist, body_twist = np.asarray(row["deck_twist_w"]), np.asarray(row["body_twist_w"])
    deck_com = np.asarray(row["deck_com_local_xyzw"])
    body_com = np.asarray(row["body_com_local_xyzw"])
    # Native transforms are link poses and native velocity is at COM; shift by link-to-point minus COM.
    deck_p, _ = _shift_point(deck_pose, deck_twist, [0., 0., .02])
    _, deck_v = _shift_point(deck_pose, deck_twist, np.array([0., 0., .02]) - deck_com[:3])
    _, body_v = _shift_point(body_pose, body_twist, -body_com[:3])
    return (deck_p, deck_v, deck_twist[3:]), (body_pose[:3], body_v, body_twist[3:])


def _contact(body, deck, offsets):
    """Rebuild target/foot kinematics and both deck-axis velocity definitions, in SI units."""
    dr, br = _rotation(deck), _rotation(body)
    offset_c, offset_f = dr.apply(offsets["r_dc_m"]), br.apply(offsets["r_bf_m"])
    c, f = deck["p_w"] + offset_c, body["p_w"] + offset_f
    vc = deck["v_w"] + np.cross(deck["omega_w"], offset_c)
    vf = body["v_w"] + np.cross(body["omega_w"], offset_f)
    e, u = dr.inv().apply(f - c), dr.inv().apply(vf - vc)
    # u_D is the physical relative point velocity. D itself rotates while differentiating e_D.
    edot = u - np.cross(dr.inv().apply(deck["omega_w"]), e)
    return dict(p_c_w=c, v_c_w=vc, p_f_w=f, v_f_w=vf, e_d=e, u_d=u, e_dot_d=edot)


def _observation(row, contact):
    """Reconstruct the frozen 39-value actor vector from the measured packet and memory."""
    estimate, memory = row["estimate"], row["memory"]
    body, deck = row["consumed"]["body"], row["consumed"]["deck"]
    br, dr = _rotation(body), _rotation(deck)
    up = [0., 0., 1.]
    return np.r_[
        contact["e_d"], contact["u_d"], (dr.inv() * br).as_rotvec(), dr.apply(up),
        dr.inv().apply(np.subtract(body["omega_w"], deck["omega_w"])),
        body["v_w"], br.inv().apply(body["omega_w"]), br.apply(up),
        memory["velocity"], memory["acceleration"], memory["stage"], memory["supervisor"],
        estimate["contact_estimate"], estimate["age_s"], estimate["valid"],
        max(0., 10. - row["evaluator"]["elapsed_s"]),
    ]


def check_sample(row, previous, tolerance, *, source=None):
    """Check one reset or solved row, returning residuals or raising at the first invalid sample.

    Pass the previous row and exact delayed source row for every solve. At reset the row is its own
    source and no interval velocity is formed. A provided previous reset/solve may confirm that a
    reset did not advance either global clock. Contact audit v2 verifies the cleared reset cache
    and the last solve's provenance independently.
    """
    index = row["episode_sample_id"]
    reset = row["kind"] == "reset"
    dt = 0. if reset else DT_S
    residuals = {}

    def require(condition, label):
        """Fail the active qualification at the specific measured boundary."""
        if not condition:
            raise ValueError(f"{label}: episode {row['episode_id']} sample {index} "
                             f"(global {row['global_sample_id']})")

    def close(label, actual, expected, limit, error=vector_error):
        """Record a maximum finite error and apply its registered absolute tolerance."""
        residuals[label] = error(actual, expected)
        require(residuals[label] <= tolerance[limit], f"{label} error={residuals[label]:.9g}")

    require((reset and index == 0) or (row["kind"] == "solved" and index > 0), "sample kind/index")
    close("sample duration", row["dt_s"], dt, "reset_s")
    close("episode clock", row["episode_time_s"], index * DT_S, "reset_s")
    close("task clock", row["task_time_s"], row["sample_id"] * DT_S, "reset_s")
    require(math.isfinite(row["global_time_s"]), "global clock")
    require(row["policy_boundary"] == (index % 4 == 0), "policy boundary")
    contact_version = row.get("contact_audit_version", 1)
    require(contact_version in (1, 2)
            and (previous is None or previous.get("contact_audit_version", 1) == contact_version),
            "contact audit schema")
    if not reset:
        require(previous is not None and row["episode_id"] == previous["episode_id"]
                and index == previous["episode_sample_id"] + 1, "episode sample sequence")
    if previous is not None:
        increment = 0 if reset else 1
        for key in ("sample_id", "global_sample_id"):
            require(row[key] == previous[key] + increment, key + " sequence")
        close("global clock advance", row["global_time_s"] - previous["global_time_s"], dt, "reset_s")
        policy_increment = int(not reset and row["policy_boundary"])
        require(row["sdk_policy_steps"] == previous["sdk_policy_steps"] + policy_increment,
                "SDK public policy step sequence")

    deck_pose, body_pose = row["deck_pose_xyzw"], row["body_pose_xyzw"]
    close("deck target pose", deck_pose, row["target_pose_xyzw"], "native_pose", native_pose_error)
    # This frozen symmetric deck has zero COM displacement. Targets and interval poses then share the COM.
    close("deck COM offset", row["deck_com_local_xyzw"][:3], [0.] * 3, "pose")
    native_interval = np.zeros(6) if reset else interval_twist(previous["deck_pose_xyzw"], deck_pose, dt)
    close("native deck interval twist", row["deck_twist_w"], native_interval, "native_twist")
    close("commanded interval twist", row["command_interval_twist_w"], native_interval, "native_twist")
    require(math.isfinite(vector_error(row["analytic_twist_w"], np.zeros(6))), "analytic endpoint twist")
    (deck_p, deck_v, deck_omega), (body_p, body_v, body_omega) = _native_states(row)
    close("SDK body-link pose", _state_pose(row["sdk_body"]), body_pose, "native_pose", native_pose_error)
    close("deck-top pose", _state_pose(row["deck_top"]), [*deck_p, *deck_pose[3:]], "native_pose", native_pose_error)
    close("SDK body-link twist", [*row["sdk_body"]["v_w"], *row["sdk_body"]["omega_w"]],
          [*body_v, *body_omega], "native_twist")
    close("deck-top twist", [*row["deck_top"]["v_w"], *row["deck_top"]["omega_w"]],
          [*deck_v, *deck_omega], "native_twist")
    contact = _contact(row["sdk_body"], row["deck_top"], row["offsets"])
    for key, value in contact.items():
        close("native point " + key, row["truth"][key], value,
              "native_pose" if key.startswith("p_") or key == "e_d" else "native_twist")

    packet, installed = row["packet"], row["consumed"]
    for key in ("episode_id", "sample_id", "episode_sample_id"):
        require(packet[key] == row[key], "generated packet " + key)
    require(packet["valid"] and (previous is None or packet["packet_id"] > previous["packet"]["packet_id"]),
            "generated packet validity and identity")
    close("generated packet sample time", packet["sample_time_s"], row["task_time_s"], "reset_s")
    close("generated packet arrival", packet["arrival_time_s"],
          packet["sample_time_s"] + (0. if reset else LATENCY_S), "reset_s")
    for key, measured in (("body", row["sdk_body"]), ("deck", row["deck_top"])):
        close("packet " + key + " pose", _state_pose(packet[key]), _state_pose(measured),
              "native_pose", native_pose_error)
        for component in ("v_w", "omega_w"):
            close("packet " + key + " " + component, packet[key][component], measured[component], "native_twist")
    source = row if reset else source
    require(source is not None and source["episode_id"] == row["episode_id"]
            and source["episode_sample_id"] == max(0, index - 2), "causal source row")
    # Identical owned copies establish that motion payload and identity survived the FIFO together.
    require(installed == source["packet"], "consumed packet does not match delayed source")
    ids = row["installed_packet_ids"]
    require(ids == ([installed["packet_id"]] if reset or index > 2 else []), "fresh packet installation")
    pending = [] if reset else [*previous["pending_packet_ids"], packet["packet_id"]]
    if index > 2:
        require(installed["packet_id"] in pending, "installed packet was not queued")
        pending.remove(installed["packet_id"])
    require(row["pending_packet_ids"] == pending, "packet queue lineage")
    for queued in row["pending_packets"]:
        current_episode = queued["episode_id"] == row["episode_id"]
        require(queued["valid"] == queued["sampled"] == current_episode, "packet reset fence")
        require(queued["arrival_time_s"] > row["task_time_s"], "already-arrived queued packet")
    require(installed["arrival_time_s"] <= row["task_time_s"] + tolerance["reset_s"], "future packet arrival")
    estimate = row["estimate"]
    close("estimated packet timestamp", estimate["sample_time_s"], installed["sample_time_s"], "reset_s")
    close("causal age", estimate["age_s"], min(index, 2) * DT_S, "reset_s")
    require(bool(estimate["valid"]), "estimate validity")
    measured = _contact(installed["body"], installed["deck"], row["offsets"])
    for key in ("e_d", "u_d"):
        close("estimated " + key, estimate[key], measured[key], "observation")
    close("policy observation", row["observation"], _observation(row, measured), "observation")

    prior = np.zeros(3) if reset else previous["previous_velocity_w"]
    close("prior IMU velocity", row["prior_imu_velocity_w"], prior, "native_twist")
    imu = np.zeros(3) if reset else (np.asarray(packet["body"]["v_w"], dtype=np.float32) -
                                      np.asarray(prior, dtype=np.float32)) / DT_S
    close("IMU acceleration", packet["imu_acc_w"], imu, "native_twist")
    close("saved IMU velocity", row["previous_velocity_w"],
          np.zeros(3) if reset else packet["body"]["v_w"], "native_twist")
    if reset:
        close("reset body twist", row["body_twist_w"], np.zeros(6), "twist")
        for group, exclude in (("memory", {"supervisor"}), ("supervisor", set()),
                               ("evaluator", {"last_sample", "latest", "terminal_events"})):
            for key, value in row[group].items():
                if key not in exclude:
                    require(vector_error(value, np.zeros_like(value)) == 0.0, f"reset {group}.{key}")
        for key, value in row["evaluator"]["terminal_events"].items():
            require(value == 0, "reset terminal event " + key)
        close("reset authority memory", row["memory"]["supervisor"], [1, 0, 0, 0], "observation")
        require(row["applied_authority"] and not row["applied_terminal"], "reset applied authority")
        require(row["applied_scale"] == 1.0, "reset applied scale")
        require(row["evaluator"]["last_sample"] == row["sample_id"], "reset evaluator sample fence")
        require(row["reference"] is None and row["reference_packet_id"] is None, "reset control reference")
        for key in ("action", "force_b_n", "torque_b_nm"):
            close("reset " + key, row[key], np.zeros_like(row[key]), "observation")
        require(not estimate["contact_estimate"], "reset contact")
        if contact_version == 1:
            # Keep archival replay tied to the original gate and observed failure.
            require(not row["contact"] and not row["ground_contact"], "reset contact")
            require(row["raw_contact_force_n"] == 0.0, "reset native force")
        else:
            require(row["contact_readback_fresh"] is False
                    and all(row[key] is None for key in ("contact", "ground_contact", "raw_contact_force_n")),
                    "reset contact readback freshness")
            require(row["contact_cache_n"] == [[0., 0.], [0., 0.]], "reset contact cache")
            prior = None if previous is None else previous["contact_readback"]
            require(row["contact_readback"] == prior, "reset previous contact source")
    else:
        if contact_version == 2:
            readback = row["contact_readback"]
            require(row["contact_readback_fresh"] is True and row["contact_cache_n"] is None
                    and all(readback[key] == row[key] for key in ("global_sample_id", "episode_id", "episode_sample_id")),
                    "solved contact readback provenance")
            deck_n, ground_n = readback["force_n"]
            require(all(math.isfinite(value) and value >= 0 for value in (deck_n, ground_n))
                    and row["raw_contact_force_n"] == deck_n, "solved contact force")
        require(row["reference_packet_id"] == previous["consumed"]["packet_id"], "control reference provenance")
        command = row["reference"]["command"]
        close("control reference time", command["time_s"], row["task_time_s"], "reset_s")
        close("control reference expiry", command["valid_until_s"] - command["time_s"], .08, "reset_s")
    return residuals


def _reference_error(cold, warm):
    """Return the biggest state/control reference difference; clock fields are checked separately."""
    if isinstance(cold, dict) and isinstance(warm, dict):
        if cold.keys() != warm.keys():
            return math.inf
        return max((_reference_error(cold[k], warm[k]) if k != "attitude_wxyz" else
                    native_pose_error([0., 0., 0., *cold[k][1:], cold[k][0]],
                                      [0., 0., 0., *warm[k][1:], warm[k][0]])
                    for k in cold if k not in ("time_s", "valid_until_s")), default=0.)
    if isinstance(cold, str) or isinstance(warm, str) or cold is None or warm is None:
        return 0. if cold == warm else math.inf
    return vector_error(cold, warm)


def compare_startup(cold, warm, tolerance):
    """Return differences at reset and every 100 Hz solve through 0.20 s, preserving both clocks."""
    rows = STARTUP_SAMPLES + 1
    if len(cold) < rows or len(warm) < rows:
        return ["Missing reset or 0.20 s of solved samples"]
    errors = []
    for index, (a, b) in enumerate(zip(cold[:rows], warm[:rows], strict=True)):
        if a["episode_sample_id"] != index or b["episode_sample_id"] != index:
            errors.append(f"sample {index}: unaligned sample IDs")
        fields = (
            ("episode_time_s", "reset_s", vector_error),
            ("target_pose_xyzw", "native_pose", native_pose_error),
            ("deck_pose_xyzw", "native_pose", native_pose_error),
            ("body_pose_xyzw", "native_pose", native_pose_error),
            ("deck_twist_w", "native_twist", vector_error),
            ("body_twist_w", "native_twist", vector_error),
            ("observation", "observation", vector_error),
            ("action", "observation", vector_error),
            ("reference", "observation", _reference_error),
            ("force_b_n", "observation", vector_error),
            ("torque_b_nm", "observation", vector_error),
        )
        for key, limit, error in fields:
            residual = error(a[key], b[key])
            if residual > tolerance[limit]:
                errors.append(f"sample {index}: {key} error={residual:.9g}")
        if a["consumed"]["episode_sample_id"] != b["consumed"]["episode_sample_id"]:
            errors.append(f"sample {index}: consumed episode sample ID mismatch")
        # Compare clock offsets at matched episode samples while preserving actual recorded times.
        for section in ("packet", "consumed"):
            for key in ("sample_time_s", "arrival_time_s"):
                relative_a = a[section][key] - cold[0]["task_time_s"]
                relative_b = b[section][key] - warm[0]["task_time_s"]
                if vector_error(relative_a, relative_b) > tolerance["reset_s"]:
                    errors.append(f"sample {index}: {section}.{key} offset mismatch")
        if a["reference"] is not None and b["reference"] is not None:
            for key in ("time_s", "valid_until_s"):
                relative_a = a["reference"]["command"][key] - cold[0]["task_time_s"]
                relative_b = b["reference"]["command"][key] - warm[0]["task_time_s"]
                if vector_error(relative_a, relative_b) > tolerance["reset_s"]:
                    errors.append(f"sample {index}: reference.{key} offset mismatch")
    return errors
