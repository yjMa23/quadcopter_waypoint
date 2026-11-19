"""Simulator-free replay of measured, timestamped relative landing state."""

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import torch

from .contracts import KinematicState, OBS_SCHEMA, SensorPacket, VehicleModel
from .observation import ControlMemory, ObservationEncoder, ObservationProvider
from .supervisor import Supervisor
from quadcopter_waypoint.utils.physical_deck_attitude_math import (
    quat_apply,
    quat_conjugate,
    quat_from_axis_angle,
    quat_multiply,
)

NS = 1_000_000_000
POSE_NS = 120_000_000
LOAD_NS = 30_000_000
DEADLINE_NS = 10 * NS
FORMAT = "real_state_replay_v1"
SOURCES = ("body", "deck", "imu", "actuator", "memory")
PAYLOADS = {
    "body": {"p_m", "q", "v_mps", "omega_rps"},
    "deck": {"p_m", "q", "v_mps", "omega_rps"},
    "imu": {"start_ns", "acc_i_mps2", "alpha_b_rps2"},
    "actuator": {"end_ns", "force_b_n", "execution_id"},
    "memory": {"previous_v_w", "previous_a_w", "stage", "supervisor"},
}
FALSE = torch.tensor([False])
UNKNOWN = SimpleNamespace(valid=FALSE, load_valid=FALSE, qualified_support=FALSE)


def _unique_object(pairs):
    """Reject duplicate JSON keys, including ambiguous times and source names."""
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return result


def _reject_constant(value):
    """Reject nonstandard JSON numeric tokens; invalid measurements use null."""
    raise ValueError(f"Invalid JSON number {value}")


def load_recording(manifest_path):
    """Verify the manifest-bound UTF-8 JSONL bytes and return the config and parsed rows."""
    path = Path(manifest_path)
    options = dict(object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    config = json.loads(path.read_text(encoding="utf-8"), **options)
    data = (path.parent / config["input"]["path"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != config["input"]["sha256"]:
        raise ValueError("Input SHA-256 does not match the frozen manifest")
    rows = []
    for line, raw in enumerate(data.decode("utf-8").splitlines(), 1):
        try:
            rows.append(json.loads(raw, **options))
        except ValueError as exc:
            raise ValueError(f"JSONL line {line}: {exc}") from exc
    return config, rows


def _integer(value, name, minimum=0):
    """Return an integer timestamp or duration, rejecting bool and float coercions."""
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _number(value):
    """Accept a finite JSON number representable in binary64."""
    if type(value) not in (int, float) or abs(value) > 1e100 or not math.isfinite(value):
        raise ValueError("Expected a finite numeric measurement")
    return float(value)


def _vector(value, size=3):
    """Read a finite fixed-length vector as one double-precision CPU row."""
    if not isinstance(value, (list, tuple)) or len(value) != size:
        raise ValueError(f"Expected a {size}-vector")
    return torch.tensor([[_number(x) for x in value]], dtype=torch.float64, device="cpu")


def _quaternion(value, order="wxyz"):
    """Return one unit wxyz rotation, rejecting degenerate and mis-scaled logs."""
    q = _vector(value, 4)
    if order == "xyzw":
        q = q[:, [3, 0, 1, 2]]
    norm = q.norm()
    if abs(float(norm) - 1) > 1e-4:
        raise ValueError("Expected a unit quaternion")
    return q / norm


def _text(value, name):
    """Require a nonempty provenance or identity string."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Missing {name}")
    return value


def _validate_config(cfg):
    """Check explicit model and clock declarations and fence calibration/evaluation trials."""
    if cfg["format"] != FORMAT or cfg["kind"] not in ("SYNTHETIC", "REAL"):
        raise ValueError("Unsupported replay format or provenance")
    logger = _text(cfg["logger_clock"], "logger clock")
    _integer(cfg["alignment_bound_ns"], "alignment_bound_ns")
    if _integer(cfg["continuity_gap_ns"], "continuity_gap_ns", 1) > LOAD_NS:
        raise ValueError("continuity_gap_ns exceeds the frozen load lifetime")
    if not {"body", "deck"} <= cfg["sources"].keys() <= set(SOURCES):
        raise ValueError("Body and deck source declarations are required")
    for name, clock in cfg["clocks"].items():
        if type(clock["offset_ns"]) is not int:
            raise ValueError("clock offset_ns must be an integer")
        _integer(clock["uncertainty_ns"], "clock uncertainty_ns")
        _text(clock["evidence"], "clock mapping evidence")
        if name == logger and (clock["offset_ns"] != 0 or clock["uncertainty_ns"] != 0):
            raise ValueError("Logger clock mapping must be identity")
    for source in cfg["sources"].values():
        if source["clock"] not in cfg["clocks"]:
            raise ValueError("Missing source clock mapping")
        _text(source["device"], "source device")
        _text(source["fields"], "source field mapping")
    for name in ("body", "deck"):
        pose = cfg[name]
        for key, choices in (
            ("world", ("ENU", "NED")), ("quaternion_order", ("wxyz", "xyzw")),
            ("quaternion_direction", ("local_to_world", "world_to_local")),
            ("twist_axes", ("world", "local")),
        ):
            if pose[key] not in choices:
                raise ValueError(f"Unsupported {name} {key}")
        _text(pose["local_axes"], "source axes")
        _text(pose["evidence"], "pose/twist and extrinsics evidence")
        _quaternion(pose["q_sr_wxyz"])
        _vector(pose["r_sr_m"])
    model = cfg["model"]
    _text(model["evidence"], "vehicle model evidence")
    for key in ("r_bf_m", "r_dc_m", "gravity_w_mps2"):
        _vector(model[key])
    if model["mass_kg"] is not None and _number(model["mass_kg"]) <= 0:
        raise ValueError("Mass must be positive")
    VehicleModel(tuple(model["r_bf_m"]), tuple(model["r_dc_m"]))
    if cfg["imu"] is not None:
        imu = cfg["imu"]
        if imu["kind"] not in ("specific_force", "linear_acceleration"):
            raise ValueError("Unknown IMU acceleration semantics")
        _text(imu["evidence"], "IMU calibration evidence")
        _quaternion(imu["q_bi_wxyz"])
        _vector(imu["bias_i_mps2"])
        _vector(imu["r_bi_m"])
    if cfg["force_model"] is not None:
        _text(cfg["force_model"]["evidence"], "actual actuator force model evidence")
        if type(cfg["force_model"]["calibrated"]) is not bool:
            raise ValueError("force_model.calibrated must be boolean")
    if cfg["reference"] is not None:
        ref = cfg["reference"]
        _text(ref["evidence"], "independent reference evidence")
        _text(ref["definition"], "reference measurement definition")
        _integer(ref["resolution_ns"], "reference resolution_ns", 1)
        for key in ("position_uncertainty_m", "velocity_uncertainty_mps", "attitude_uncertainty_rad"):
            if ref.get(key) is not None and _number(ref[key]) < 0:
                raise ValueError(f"Negative reference {key}")
    captures = {}
    for segment in cfg["segments"].values():
        _integer(segment["start_ns"], "segment start_ns")
        if segment["task_start_ns"] is not None:
            _integer(segment["task_start_ns"], "task_start_ns")
        if segment["control_history_evidence"] is not None:
            _text(segment["control_history_evidence"], "recorded control-history evidence")
        capture = _text(segment["capture_id"], "capture ID")
        split = segment["split"]
        if split not in ("calibration", "evaluation", "exploratory"):
            raise ValueError("Unknown segment split")
        if captures.setdefault(capture, split) != split:
            raise ValueError("One capture cannot span multiple splits")


@dataclass(frozen=True)
class _Sample:
    """A normalized event and its original clock identity and time bounds in ns."""

    row: dict
    source: str
    clock: str
    stamp: int
    arrival: int
    uncertainty: int
    start: int
    end: int


def _sample(cfg, row):
    """Map one event to logger time; enforce availability after the whole measured interval."""
    source = row["kind"]
    if source not in cfg["sources"] or set(row) != PAYLOADS[source] | {
        "kind", "segment", "sample_ns", "arrival_ns"
    }:
        raise ValueError(f"Unmapped source or invalid fields for {source}")
    clock = cfg["sources"][source]["clock"]
    mapping = cfg["clocks"][clock]
    offset = mapping["offset_ns"]
    t = _integer(row["sample_ns"], "sample_ns") + offset
    arrival = _integer(row["arrival_ns"], "arrival_ns")
    start = _integer(row.get("start_ns", row["sample_ns"]), "start_ns") + offset
    end = _integer(row.get("end_ns", row["sample_ns"]), "end_ns") + offset
    uncertainty = mapping["uncertainty_ns"]
    if not start <= t <= end or arrival < end + uncertainty:
        raise ValueError(f"{source}: invalid support interval or arrival_ns precedes measurement")
    return _Sample(row, source, clock, t, arrival, uncertainty, start, end)


def _pose(row, cfg):
    """Transform a logged common-point SI pose/twist to canonical ENU and B/D origin."""
    q_ws = _quaternion(row["q"], cfg["quaternion_order"])
    if cfg["quaternion_direction"] == "world_to_local":
        q_ws = quat_conjugate(q_ws)
    p, v, omega = (_vector(row[key]) for key in ("p_m", "v_mps", "omega_rps"))
    if cfg["twist_axes"] == "local":
        v, omega = (quat_apply(q_ws, x) for x in (v, omega))
    if cfg["world"] == "NED":
        s = math.sqrt(.5)
        q_enu_ned = q_ws.new_tensor([[0, s, s, 0]])
        p, v, omega = (quat_apply(q_enu_ned, x) for x in (p, v, omega))
        q_ws = quat_multiply(q_enu_ned, q_ws)
    # q_SR maps canonical R axes to the source pose axes; r_SR shifts to the same point for p and v.
    r_w = quat_apply(q_ws, _vector(cfg["r_sr_m"]))
    q_wr = quat_multiply(q_ws, _quaternion(cfg["q_sr_wxyz"]))
    return KinematicState(p + r_w, q_wr, v + torch.cross(omega, r_w, dim=-1), omega)


def _accelerations(imu, force, body, cfg):
    """Recover body-point linear acceleration and thrust-plus-gravity in ENU m/s²."""
    calib, model = cfg["imu"], cfg["model"]
    r_bi = _vector(calib["r_bi_m"])
    gravity = _vector(model["gravity_w_mps2"])
    specific = _vector(imu["acc_i_mps2"]) - _vector(calib["bias_i_mps2"])
    acc_b = quat_apply(_quaternion(calib["q_bi_wxyz"]), specific)
    if bool(r_bi.any()):
        alpha_b = _vector(imu["alpha_b_rps2"])
        omega_b = quat_apply(quat_conjugate(body.q_w), body.omega_w)
        # The IMU origin includes angular and centripetal acceleration absent at the body point.
        acc_b -= torch.cross(alpha_b, r_bi, dim=-1)
        acc_b -= torch.cross(omega_b, torch.cross(omega_b, r_bi, dim=-1), dim=-1)
    measured = quat_apply(body.q_w, acc_b)
    if calib["kind"] == "specific_force":
        measured += gravity
    free = quat_apply(body.q_w, force / model["mass_kg"]) + gravity
    return measured, free


def _relative_uncertainty(a, b):
    """Bound relative time error, cancelling a constant offset shared by one clock."""
    return 0 if a.clock == b.clock else a.uncertainty + b.uncertainty


def _source_usage(sample, now, start):
    """Report raw and normalized lineage plus conservative age and observed latency."""
    return dict(sample_ns=sample.row["sample_ns"], clock=sample.clock,
                mapped_elapsed_ns=sample.stamp - start, arrival_ns=sample.arrival,
                uncertainty_ns=sample.uncertainty, support_elapsed_ns=[sample.start - start, sample.end - start],
                age_ns=now - sample.start + sample.uncertainty,
                sample_age_ns=now - sample.stamp + sample.uncertainty,
                latency_ns=sample.arrival - sample.stamp,
                latency_interval_ns=[sample.arrival - sample.stamp - sample.uncertainty,
                                     sample.arrival - sample.stamp + sample.uncertainty],
                execution_id=sample.row.get("execution_id"))


def _memory(row):
    """Decode a recorded reference/stage/authority snapshot in encoder units."""
    stage = _number(row["stage"])
    authority = _integer(row["supervisor"], "supervisor")
    if not 0 <= stage <= 1 or authority >= 4:
        raise ValueError("Invalid processed stage or recorded Supervisor state")
    return ControlMemory(
        _vector(row["previous_v_w"]), _vector(row["previous_a_w"]),
        torch.tensor([stage], dtype=torch.float64),
        torch.nn.functional.one_hot(torch.tensor([authority]), 4),
        None,  # This memory member is used by ReferencePlanner, outside offline encoding.
    )


class _SegmentReplay:
    """Own one reset segment's causal join, original estimator, encoder and Supervisor."""

    def __init__(self, cfg, segment):
        """Bind one known task/reset clock and initialize empty, independent source caches."""
        self.cfg, self.segment = cfg, segment
        self.origin = segment["start_ns"]
        model = cfg["model"]
        vehicle = VehicleModel(tuple(model["r_bf_m"]), tuple(model["r_dc_m"]))
        self.provider = ObservationProvider(vehicle, mass_kg=model["mass_kg"])
        self.encoder = ObservationEncoder(vehicle)
        self.supervisor = Supervisor(1, "cpu")
        self.samples = {name: {} for name in SOURCES}
        self.actuator_intervals = []
        self.actuator_conflicts = []
        self.latest = {}
        self.bad = {}
        self.reasons = set()
        self.packet_key = None
        self.previous = None
        self.support_anchor = None
        self.pose_pair = None
        self.initial_memory = False

    def ingest(self, sample):
        """Admit the arrived sample once; a new invalid payload fences older evidence."""
        source, stamp = sample.source, sample.stamp
        if sample.start - sample.uncertainty < self.origin:
            self.reasons.add(f"{source}_before_reset")
            return
        if source == "actuator":
            self._check_actuator_overlap(sample)
        last = self.latest.get(source)
        if last is not None and stamp <= last.stamp:
            self.reasons.add(f"{source}_{'duplicate' if stamp == last.stamp else 'out_of_order'}")
            return
        self.latest[source] = sample
        row = sample.row
        try:
            if source in ("body", "deck"):
                value = _pose(row, self.cfg[source])
            elif source == "memory":
                value = _memory(row)
            elif source == "imu":
                value = _vector(row["acc_i_mps2"])
                if self.cfg["imu"] and any(self.cfg["imu"]["r_bi_m"]):
                    _vector(row["alpha_b_rps2"])
            else:
                value = _vector(row["force_b_n"])
                _text(row["execution_id"], "actual execution ID")
        except (ValueError, TypeError):
            self.bad[source] = stamp
            self.reasons.add(f"{source}_invalid_payload")
            return
        self.samples[source][stamp] = sample, value

    def _check_actuator_overlap(self, sample):
        """Track ambiguity even when the newly arrived actuator event is late or malformed."""
        for other in self.actuator_intervals:
            lo, hi = max(other.start, sample.start), min(other.end, sample.end)
            if sample.start == other.start and sample.end == other.end and all(
                sample.row[key] == other.row[key] for key in ("force_b_n", "execution_id")
            ):
                return  # An exact retransmission supplies no new evidence.
            interior = other.start < lo < other.end or sample.start < lo < sample.end
            # Adjacent interval endpoints are allowed. A point record inside another
            # interval or contradictory events with the same start remain ambiguous.
            if lo < hi or (lo == hi and (interior or sample.start == other.start)):
                self.actuator_conflicts.append((lo, hi))
        self.actuator_intervals.append(sample)

    def _pair(self, now):
        """Find the newest causal common pose epoch, retaining earlier pairs at their own age."""
        body, deck = self.samples["body"], self.samples["deck"]
        shared = body.keys() & deck.keys()
        for t in sorted(shared, reverse=True):
            if any(t <= self.bad.get(name, -1) for name in ("body", "deck")):
                break
            b, d = body[t][0], deck[t][0]
            if _relative_uncertainty(b, d) <= self.cfg["alignment_bound_ns"]:
                if self.pose_pair is None or t >= self.pose_pair[0][0].stamp:
                    self.pose_pair = body[t], deck[t]
                break
        pair = self.pose_pair
        if any(name not in self.latest for name in ("body", "deck")):
            self.reasons.add("pose_missing_source")
        elif pair is None or any(pair[0][0].stamp < self.latest[name].stamp for name in ("body", "deck")):
            self.reasons.add("pose_unaligned")
        if pair is not None:
            t = pair[0][0].stamp
            if any(t <= self.bad.get(name, -1) for name in ("body", "deck")):
                self.reasons.add("pose_invalid_source")
                return None
            if now - min(s.stamp - s.uncertainty for s, _ in pair) > POSE_NS:
                self.reasons.add("pose_stale")
        return pair

    def _load(self, pair, now):
        """Join instantaneous IMU and actual force interval; report the earliest evidence timestamp."""
        if pair is None:
            self.reasons.add("load_pose_unavailable")
            return None
        if self.cfg["imu"] is None or self.cfg["force_model"] is None or self.cfg["model"]["mass_kg"] is None:
            self.reasons.add("load_missing_calibration_or_model")
            return None
        body, state = pair[0]
        item = self.samples["imu"].get(body.stamp)
        if item is None or body.stamp <= self.bad.get("imu", -1):
            self.reasons.add("load_imu_unaligned")
            return None
        imu = item[0]
        if any(_relative_uncertainty(s, imu) > self.cfg["alignment_bound_ns"] for s, _ in pair):
            self.reasons.add("load_imu_clock_uncertain")
            return None
        actuator_items = self.samples["actuator"]
        if actuator_items:
            actuator_clock = next(iter(actuator_items.values()))[0]
            bound = _relative_uncertainty(imu, actuator_clock)
            if any(lo <= imu.end + bound and imu.start - bound <= hi
                   for lo, hi in self.actuator_conflicts):
                self.reasons.add("load_actuator_ambiguous")
                return None
        for t, (actuator, force) in reversed(actuator_items.items()):
            if self.bad.get("actuator", -1) <= imu.stamp and t <= self.bad.get("actuator", -1):
                continue
            uncertainty = _relative_uncertainty(imu, actuator)
            if actuator.start + uncertainty <= imu.start and imu.end <= actuator.end - uncertainty:
                accel = _accelerations(imu.row, force, state, self.cfg)
                delta = accel[0] - accel[1]
                # Leave arithmetic headroom for the provider's quaternion projection and scaling.
                scaled = delta * self.cfg["model"]["mass_kg"]
                if not all(bool(x.abs().max() <= 1e150) for x in (*accel, delta, scaled)):
                    self.reasons.add("load_nonfinite_derived_acceleration")
                    return None
                # Fresh IMU or late arrival cannot refresh the supporting actuator measurement.
                oldest = min(s.start - s.uncertainty for s in (imu, actuator, *(p[0] for p in pair)))
                if now - oldest > LOAD_NS:
                    self.reasons.add("load_stale")
                if not self.cfg["force_model"]["calibrated"]:
                    self.reasons.add("load_model_uncalibrated")
                return imu, actuator, accel, oldest
        self.reasons.add("load_actuator_coverage_missing")
        return None

    def _estimate(self, now, pair, load):
        """Create a conservative SensorPacket and mask separate load lifetime at the decision."""
        if pair is None:
            return None
        (b, body), (d, deck) = pair
        samples = (b, d) if load is None else (b, d, *load[:2])
        key = tuple(s.stamp for s in samples)
        newest_arrival = max(s.arrival for s in samples)
        pose_lower = min(s.stamp - s.uncertainty for s in (b, d))
        packet = None
        if key != self.packet_key:
            imu, predicted = (None, None) if load is None else load[2]
            packet = SensorPacket(
                (pose_lower - self.origin) / NS, (newest_arrival - self.origin) / NS,
                body, deck, imu, predicted, torch.tensor([True]),
            )
            self.packet_key = key
        result = self.provider.update(packet, (now - self.origin) / NS)
        # Integer ranges keep epoch rounding from changing admission at 30/120 ms.
        if result.sample_time_s.item() != (pose_lower - self.origin) / NS:
            raise ValueError("Provider did not admit the aligned pose epoch")
        pose_valid = now - pose_lower <= POSE_NS
        load_valid = (pose_valid and load is not None and now - load[3] <= LOAD_NS
                      and result.load_valid.item() and self.cfg["force_model"]["calibrated"])
        return replace(result, valid=FALSE.new_tensor([pose_valid]),
                       contact_estimate=result.contact_estimate & load_valid,
                       load_valid=FALSE.new_tensor([load_valid]),
                       qualified_support=result.qualified_support & load_valid)

    def _step(self, estimate, now, epoch, expiry):
        """Advance the frozen Supervisor without crediting stale, repeated or unbracketed support."""
        current = UNKNOWN if estimate is None else estimate
        previous, dt = self.previous, 0
        qual = current.qualified_support.item()
        if previous is not None:
            last, before, last_expiry = previous
            elapsed = now - last
            expired = last_expiry is not None and now > last_expiry
            if elapsed > self.cfg["continuity_gap_ns"] or expired:
                # Break the dwell across an unobserved interval. Only known invalid time counts
                # toward timeout, and a newly arrived endpoint gets no retroactive credit.
                if before.load_valid.item():
                    self.supervisor.step(replace(before, qualified_support=FALSE), 0)
                    if expired:
                        self.supervisor.step(UNKNOWN, (now - last_expiry) / NS)
                        elapsed = last_expiry - last
                else:
                    self.supervisor.step(UNKNOWN, elapsed / NS)
                    elapsed = 0
                self.support_anchor = None
                if self.supervisor.state.item() >= Supervisor.UNLOADING:
                    dt = elapsed
            elif self.supervisor.state.item() >= Supervisor.UNLOADING:
                dt = elapsed
            elif not before.load_valid.item():
                self.supervisor.step(UNKNOWN, elapsed / NS)
            elif current.load_valid.item():
                # A validity or qualification loss first observed now accrues no prior time.
                if not before.qualified_support.item():
                    self.supervisor.step(before, elapsed / NS)
                elif qual and self.support_anchor is not None:
                    anchor_now, anchor_epoch, anchor_expiry = self.support_anchor
                    bound = self.cfg["continuity_gap_ns"]
                    if now - anchor_now > bound or epoch - anchor_epoch > bound or now > anchor_expiry:
                        self.supervisor.step(replace(current, qualified_support=FALSE), 0)
                        self.support_anchor = None
                    elif epoch > anchor_epoch:
                        # Held evidence neither earns dwell nor moves the anchor.
                        dt = min(now - anchor_now, epoch - anchor_epoch)
        if not qual:
            self.support_anchor = None
        elif self.support_anchor is None or epoch > self.support_anchor[1]:
            self.support_anchor = (now, epoch, expiry)
        self.previous = (now, current, expiry)
        return bool(self.supervisor.step(current, dt / NS).item())

    def _encode(self, estimate, now):
        """Expose encoder fields only with their required causal evidence; null represents missing."""
        fields = dict.fromkeys(f.name for f in OBS_SCHEMA.fields)
        observation = None
        remaining = self.segment["task_start_ns"]
        if remaining is not None and remaining <= now:
            remaining = max(0, DEADLINE_NS - (now - remaining)) / NS
        else:
            remaining = None
            self.reasons.add("task_clock_unavailable")
        entry = self.samples["memory"].get(now)
        memory = entry[1] if entry is not None and self.segment["control_history_evidence"] else None
        self.initial_memory |= memory is not None and now == self.segment["task_start_ns"]
        if not self.initial_memory:
            memory = None
            self.reasons.add("missing_initial_memory")
        elif memory is None:
            self.reasons.add("memory_unavailable")
        if estimate is not None:
            # Private finite scaffolding lets the frozen encoder generate geometry; missing
            # fields are removed below and these placeholders never form an actor observation.
            e = self.encoder.encode(estimate, memory or ControlMemory.zeros(1, "cpu", torch.float64),
                                    torch.tensor([remaining or 0], dtype=torch.float64))
            if estimate.valid.item():
                for field in OBS_SCHEMA.fields[:8]:
                    fields[field.name] = e[0, OBS_SCHEMA.slices[field.name]].tolist()
            fields["age_s"] = float(estimate.age_s.item())
            if estimate.load_valid.item():
                fields["contact_estimate"] = bool(estimate.contact_estimate.item())
            if memory is not None and remaining is not None and all(
                fields[name] is not None for name in ("contact_estimate", "e_d")
            ):
                observation = e[0].tolist()
        fields["valid"] = estimate is not None and bool(estimate.valid.item())
        fields["remaining_s"] = remaining
        if memory is not None:
            fields.update(previous_v_w=memory.velocity[0].tolist(),
                          previous_a_w=memory.acceleration[0].tolist(),
                          stage=memory.stage.item(), supervisor=memory.supervisor[0].tolist())
        return fields, observation

    def decide(self, now):
        """Run one physical decision and emit observation and timing diagnostics."""
        pair = self._pair(now)
        load = self._load(pair, now)
        estimate = self._estimate(now, pair, load)
        epoch = None if pair is None else pair[0][0].stamp
        expiry = load[3] + LOAD_NS if estimate is not None and estimate.load_valid.item() else None
        entered = self._step(estimate, now, epoch, expiry)
        fields, actor = self._encode(estimate, now)
        used = {} if pair is None else {p[0].source: _source_usage(p[0], now, self.origin) for p in pair}
        if load is not None:
            used.update({s.source: _source_usage(s, now, self.origin) for s in load[:2]})
        if fields["stage"] is not None:
            used["memory"] = _source_usage(self.samples["memory"][now][0], now, self.origin)
        result = dict(
            elapsed_ns=now - self.origin, decision_ns=now, fields=fields, observation=actor,
            evidence="FULL39D_RECORDED" if actor is not None else "KINEMATICS_ONLY",
            pose_epoch_ns=epoch, pose_valid=fields["valid"],
            pose_clock_uncertainty_ns=max(p[0].uncertainty for p in pair) if pair else None,
            alignment_failed=bool(self.reasons & {"pose_missing_source", "pose_unaligned", "pose_invalid_source"}),
            e_dot_d=estimate.contact.e_dot_d[0].tolist() if fields["valid"] else None,
            points_w={name: getattr(estimate.contact, name)[0].tolist()
                      for name in ("p_f_w", "v_f_w", "p_c_w", "v_c_w")} if fields["valid"] else None,
            contact_estimate=fields["contact_estimate"],
            load_valid=estimate is not None and bool(estimate.load_valid.item()),
            residual_computable=load is not None,
            residual_normal_mps2=estimate.residual_mps2.item() if load is not None else None,
            load_proxy_n=estimate.load_proxy_n.item() if load is not None else None,
            load_lower_n=estimate.load_lower_n.item() if load is not None else None,
            proxy_has_calibration=load is not None and self.cfg["force_model"]["calibrated"],
            qualified_support=estimate is not None and bool(estimate.qualified_support.item()),
            supervisor=int(self.supervisor.state.item()), support_s=float(self.supervisor.support_s.item()),
            recoveries=int(self.supervisor.recoveries.item()), supervisor_aborted=bool(self.supervisor.aborted.item()),
            abort_reason=int(self.supervisor.abort_reason.item()), handover=entered,
            sources={name: _source_usage(s, now, self.origin) for name, s in sorted(self.latest.items())},
            used_sources=used, reasons=sorted(self.reasons),
        )
        self.reasons.clear()
        # Keep recent source history for asynchronous joins. A cached pose retains its old epoch;
        # any active force interval is retained until its end can no longer cover a usable IMU.
        self.actuator_intervals = [s for s in self.actuator_intervals if s.end >= now - POSE_NS]
        self.actuator_conflicts = [(lo, hi) for lo, hi in self.actuator_conflicts if hi >= now - POSE_NS]
        for samples in self.samples.values():
            for t, (s, _) in list(samples.items()):
                if s.end < now - POSE_NS:
                    del samples[t]
        return result


def _distribution(values):
    """Summarize valid observations with a linear empirical P95 and explicit denominator."""
    values = sorted(values)
    n = len(values)
    if not n:
        return dict(n=0, status="UNAVAILABLE", median=None, p95=None, max=None)
    quantiles = torch.tensor(values, dtype=torch.float64).quantile(torch.tensor([.5, .95], dtype=torch.float64))
    return dict(n=n, status="AVAILABLE", median=quantiles[0].item(), p95=quantiles[1].item(), max=values[-1])


def _availability(rows, key, valid=True):
    """Count decisions and measure first-to-last observed failure spans within each segment."""
    begin = longest = bad = 0
    running = False
    for row in rows:
        t = row["elapsed_ns"]
        if row[key] != valid:
            bad += 1
            if not running:
                begin, running = t, True
            longest = max(longest, t - begin)
        else:
            running = False
    return dict(valid=len(rows) - bad, denominator=len(rows), failed=bad,
                rate=(len(rows) - bad) / len(rows) if rows else None,
                longest_observed_failure_ns=longest if rows else None)


def _reference(row, cfg, origin):
    """Parse scoring-only labels in logger time, with reference resolution and definitions."""
    if cfg is None:
        raise ValueError("Reference rows require independent reference metadata")
    event = row["event"]
    if event == "relative_state" and set(row) == {
        "kind", "segment", "event", "time_ns", "e_d_m", "u_d_mps", "relative_q_wxyz"
    }:
        t = _integer(row["time_ns"], "relative reference time_ns", origin)
        values = []
        for name, uncertainty, decode in (
            ("e_d_m", "position_uncertainty_m", _vector),
            ("u_d_mps", "velocity_uncertainty_mps", _vector),
            ("relative_q_wxyz", "attitude_uncertainty_rad", _quaternion),
        ):
            value = row[name]
            if value is not None and cfg.get(uncertainty) is None:
                raise ValueError(f"Relative reference requires {uncertainty}")
            values.append(None if value is None else decode(value))
        if all(value is None for value in values):
            raise ValueError("Relative reference must contain a measured quantity")
        return t, values
    if event in ("first_touch", "sustained_support") and set(row) == {
        "kind", "segment", "event", "interval_ns"
    }:
        lo, hi = row["interval_ns"]
        _integer(lo, "reference interval start", origin)
        _integer(hi, "reference interval end", lo + cfg["resolution_ns"])
        return event, [lo, hi]
    raise ValueError("Unknown reference event or invalid fields")


def _event_comparison(t, reference, decisions):
    """Compare a detected time with a reference interval; keep absent coverage explicit."""
    result = dict(detected_ns=t, reference_interval_ns=reference, delay_interval_ns=None)
    if reference is None or not decisions:
        return dict(result, status="UNAVAILABLE")
    if not decisions[0] <= reference[0] <= reference[1] <= decisions[-1]:
        return dict(result, status="REFERENCE_OUTSIDE_REPLAY")
    if t is None:
        return dict(result, status="NOT_DETECTED_IN_REPLAY")
    a, b = reference
    return dict(result, delay_interval_ns=[t - b, t - a],
                status="EARLY" if t < a else "LATE" if t > b else "WITHIN_REFERENCE_INTERVAL")


def _score(rows, references, alignment_bound_ns, reference_cfg):
    """Compute event intervals and same-epoch errors in a branch with no estimation feedback."""
    detected, transitions, previous = {}, Counter(), {}
    estimates = {}
    for row in rows:
        if row["pose_valid"]:
            estimates.setdefault(row["pose_epoch_ns"], row)
        for key in ("contact_estimate", "qualified_support", "handover"):
            state = row[key] if key != "qualified_support" or row["load_valid"] else None
            if state:
                detected.setdefault(key, row["decision_ns"])
            if key in previous and previous[key] is not None and state is not None and previous[key] != state:
                transitions[key] += 1
            previous[key] = state
    times = [row["decision_ns"] for row in rows]
    errors = defaultdict(list)
    missing = defaultdict(Counter)
    keys = ("position_m", "velocity_mps", "attitude_rad")
    for t, values in references.items():
        if type(t) is not int:
            continue
        row = estimates.get(t)
        if row is None:
            reason = "no_valid_pose_at_reference_epoch"
        elif row["pose_clock_uncertainty_ns"] + reference_cfg["resolution_ns"] > alignment_bound_ns:
            reason = "reference_clock_uncertain"
        else:
            reason = None
        if reason:
            for key, value in zip(keys, values):
                if value is not None:
                    missing[key][reason] += 1
            continue
        est = row["fields"]
        e, u, q = values
        if e is not None:
            errors["position_m"].append((_vector(est["e_d"]) - e).norm().item())
        if u is not None:
            errors["velocity_mps"].append((_vector(est["u_d"]) - u).norm().item())
        if q is not None:
            actual = quat_from_axis_angle(_vector(est["relative_rot"]))
            errors["attitude_rad"].append(2 * math.acos(min(1, abs((q * actual).sum().item()))))
    return dict(
        first_touch=_event_comparison(detected.get("contact_estimate"), references.get("first_touch"), times),
        qualified_support=_event_comparison(detected.get("qualified_support"), references.get("sustained_support"), times),
        handover=_event_comparison(detected.get("handover"), references.get("sustained_support"), times),
        event_edge_counts={key: transitions[key] for key in ("contact_estimate", "qualified_support")},
        false_positives="UNAVAILABLE",  # Event intervals supply no exhaustive negative labels.
        relative_reference_count=sum(type(key) is int for key in references),
        relative_errors={
            key: dict(_distribution(errors[key]), missing_reasons=dict(missing[key]),
                      reference_count=len(errors[key]) + sum(missing[key].values()))
            for key in keys
        },
    )


def replay(cfg, records):
    """Replay mapped decisions in causal order and return deterministic rows and a scored summary."""
    _validate_config(cfg)
    groups = defaultdict(list)
    for row in records:
        if not isinstance(row, dict) or row.get("segment") not in cfg["segments"]:
            raise ValueError("Every JSONL row must specify a declared segment")
        groups[row["segment"]].append(row)

    rows, segments = [], {}
    for name, config in cfg["segments"].items():
        origin = config["start_ns"]
        segment = _SegmentReplay(cfg, config)
        samples, decisions, references = [], set(), {}
        for row in groups[name]:
            kind = row["kind"]
            if kind == "decision" and set(row) == {"kind", "segment", "time_ns"}:
                decisions.add(_integer(row["time_ns"], "decision time_ns", origin))
            elif kind == "reference":
                key, result = _reference(row, cfg["reference"], origin)
                if key in references:
                    raise ValueError(f"Duplicate reference in {name}: {key}")
                references[key] = result
            else:
                samples.append(_sample(cfg, row))
        # Decisions are exogenous. Reference records and EOF never add or change a decision.
        pending = iter(sorted(samples, key=lambda s: s.arrival))
        sample = next(pending, None)
        out = []
        for now in sorted(decisions):
            while sample is not None and sample.arrival <= now:
                segment.ingest(sample)
                sample = next(pending, None)
            out.append(dict(segment=name, split=config["split"], **segment.decide(now)))
        rows.extend(out)
        segments[name] = dict(
            split=config["split"], decisions=len(out),
            pose=_availability(out, "pose_valid"), load=_availability(out, "load_valid"),
            alignment=_availability(out, "alignment_failed", valid=False),
            scores=_score(out, references, cfg["alignment_bound_ns"], cfg["reference"]),
        )

    evaluated = [row for row in rows if row["split"] != "calibration"]
    full = sum(row["observation"] is not None for row in evaluated)
    source_stats = {}
    for name in cfg["sources"]:
        source_rows = [row["sources"][name] for row in evaluated if name in row["sources"]]
        source_stats[name] = dict(decisions=len(evaluated),
                                  age_ns=_distribution([s["age_ns"] for s in source_rows]),
                                  latency_ns=_distribution([s["latency_ns"] for s in source_rows]))
    synthetic = cfg["kind"] == "SYNTHETIC"
    eligible = any(r["pose_valid"] for r in evaluated)
    real = "BLOCKED_DATA" if synthetic else ("ANALYZED" if eligible else "BLOCKED_CONTRACT")
    available_splits = {segment["split"] for segment in segments.values() if segment["pose"]["valid"]}
    scope = "SYNTHETIC" if synthetic else "UNAVAILABLE"
    if not synthetic and eligible:
        scope = ("INDEPENDENT_EVALUATION" if {"evaluation", "calibration"} <= available_splits
                 else "EXPLORATORY")
    return rows, dict(
        data_kind=cfg["kind"], real_replay=real, evaluation_scope=scope,
        kinematic_validation="NOT_EVALUATED" if synthetic else "UNRESOLVED",
        support_validation="NOT_EVALUATED" if synthetic else "UNRESOLVED",
        observation_evidence="FULL39D_RECORDED" if full and full == len(evaluated) else "KINEMATICS_ONLY",
        px4_closed_loop="NOT_RUN", final_method="NOT_COMPLETE",
        evaluated_decisions=len(evaluated), full39d_decisions=full, segments=segments, sources=source_stats,
        reasons=dict(sorted(Counter(reason for row in evaluated for reason in row["reasons"]).items())),
        reference_metadata=cfg["reference"],
    )
