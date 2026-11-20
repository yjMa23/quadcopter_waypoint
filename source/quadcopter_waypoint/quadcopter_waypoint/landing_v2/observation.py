"""Causal sensor queues, minimal contact estimation and schema-generated actor encoding."""

from collections import deque
from dataclasses import dataclass
import torch
from .contracts import KinematicState, StateEstimate, OBS_SCHEMA
from .geometry import contact_state
from quadcopter_waypoint.utils.physical_deck_attitude_math import (
    quat_apply,
    quat_apply_inverse,
    quat_conjugate,
    quat_multiply,
    axis_angle_from_quat,
)


@dataclass
class ControlMemory:
    """Applied references and estimated authority only; no evaluator state."""

    velocity: torch.Tensor
    acceleration: torch.Tensor
    stage: torch.Tensor
    supervisor: torch.Tensor
    final_acceleration: torch.Tensor

    @classmethod
    def zeros(cls, n, device, dtype=torch.float32):
        """Allocate N independent control rows, with initial flying authority."""
        z = torch.zeros(n, device=device, dtype=dtype)
        onehot = torch.zeros(n, 4, device=device, dtype=dtype)
        onehot[:, 0] = 1
        return cls(z[:, None].repeat(1, 3), z[:, None].repeat(1, 3), z, onehot,
                   z[:, None].repeat(1, 3))

    def reset(self, ids):
        """Clear selected histories without modifying other environment rows."""
        self.velocity[ids] = 0
        self.acceleration[ids] = 0
        self.final_acceleration[ids] = 0
        self.stage[ids] = 0
        self.supervisor[ids] = 0
        self.supervisor[ids, 0] = 1


class ContactEstimator:
    """Estimate support from geometry, relative motion and causal IMU force residual."""

    def update(self, contact, deck, imu_acc_w, predicted_acc_w, valid):
        """Return an N boolean estimate; SI thresholds are dev-calibrated simulation parameters."""
        residual = quat_apply_inverse(deck.q_w, imu_acc_w - predicted_acc_w)[:, 2]
        return (
            valid
            & (contact.e_d[:, 2].abs() < 0.025)
            & (contact.e_d[:, :2].norm(dim=-1) < 0.2)
            & (contact.u_d[:, 2].abs() < 0.25)
            & (contact.u_d[:, :2].norm(dim=-1) < 0.25)
            & (residual > 0.3)
        )


class ObservationProvider:
    """Consume only arrived SensorPackets and expose owned copies to control components."""

    def __init__(self, model, max_age_s=0.12, mass_kg=0.0282000024):
        """Bind geometry, pose age limit and mass in kg; None disables force scaling."""
        self.model, self.max_age_s = model, max_age_s
        self.mass_kg = mass_kg
        self.pending = deque()
        self.body = self.deck = None
        self.contact_estimator = ContactEstimator()

    def reset(self, ids):
        """Flush selected queued rows and invalidate their cached state before reset initialization."""
        for packet in self.pending:
            packet.valid[ids] = False
            # A reset initialization can share the old interval's timestamp; row fencing,
            # not timestamp ordering alone, prevents that delayed packet from vetoing it.
            packet.sampled[ids] = False
        if self.body is not None:
            self.stamp[ids] = -1e9
            self.contact_flag[ids] = False
            self.load_reliable[ids] = False
            self.residual[ids] = 0

    def update(self, packet, now, *, on_install=None):
        """Return the latest arrived estimate at now (seconds) and report fresh installs if requested.

        The optional observer receives the selected packet and its per-row fresh mask.
        """
        if packet is not None:
            if (
                packet.sample_time_s > now + 1e-9
                or packet.arrival_time_s < packet.sample_time_s
            ):
                raise ValueError("Noncausal sensor timestamps")
            if (packet.imu_acc_w is None) != (packet.predicted_acc_w is None):
                raise ValueError("Both acceleration inputs are required for a residual")
            # Own packet data: neither reset invalidation nor estimate consumers can mutate the producer.
            from dataclasses import replace

            packet = replace(
                packet,
                body=KinematicState(*(x.clone() for x in vars(packet.body).values())),
                deck=KinematicState(*(x.clone() for x in vars(packet.deck).values())),
                valid=packet.valid.clone(),
                imu_acc_w=None if packet.imu_acc_w is None else packet.imu_acc_w.clone(),
                predicted_acc_w=None if packet.predicted_acc_w is None else packet.predicted_acc_w.clone(),
                sampled=torch.ones_like(packet.valid) if packet.sampled is None else packet.sampled.clone(),
            )
            self.pending.append(packet)
        waiting = deque()
        while self.pending:
            p = self.pending.popleft()
            if p.arrival_time_s > now + 1e-9:
                waiting.append(p)
                continue
            finite = p.valid.clone()
            values = (*vars(p.body).values(), *vars(p.deck).values())
            if p.imu_acc_w is not None:
                values += (p.imu_acc_w, p.predicted_acc_w)
            for value in values:
                finite &= torch.isfinite(value).all(dim=-1)
            if self.body is None:
                if not finite.all():
                    raise ValueError("First sensor state must be finite for every row")
                self.body = KinematicState(*(x.clone() for x in vars(p.body).values()))
                self.deck = KinematicState(*(x.clone() for x in vars(p.deck).values()))
                # Absolute uptime must not inherit float32 pose precision: its rounding otherwise
                # changes age and therefore actor actions for identical delayed sensor streams.
                self.stamp = torch.full(
                    (len(finite),), -1e9, device=p.body.p_w.device, dtype=torch.float64
                )
                self.contact_flag = torch.zeros_like(finite)
                self.load_reliable = torch.zeros_like(finite)
                self.residual = torch.zeros_like(p.body.p_w[:, 0])
            sampled = torch.ones_like(finite) if p.sampled is None else p.sampled
            current = sampled & (p.sample_time_s >= self.stamp)
            fresh = finite & current
            for target, source in ((self.body, p.body), (self.deck, p.deck)):
                for name, value in vars(target).items():
                    value[fresh] = getattr(source, name)[fresh]
            self.stamp[fresh] = p.sample_time_s
            if on_install is not None:
                on_install(p, fresh)
            # Installing a pose-only packet must neither invent a residual nor carry contact forward.
            if p.imu_acc_w is None:
                self.contact_flag[fresh] = False
                self.load_reliable[current] = False
                continue
            c = contact_state(self.body, self.deck, self.model)
            flag = self.contact_estimator.update(
                c, self.deck, p.imu_acc_w, p.predicted_acc_w, finite
            )
            self.contact_flag[fresh] = flag[fresh]
            # These are aligned IMU/applied-command residuals at the sampled time in deck axes.
            # Attitude discretization, mass error and unmodelled dynamics remain in this proxy.
            residual = quat_apply_inverse(p.deck.q_w, p.imu_acc_w - p.predicted_acc_w)[:, 2]
            self.residual[fresh] = residual[fresh]
            self.load_reliable[current] = finite[current]
        self.pending = waiting
        if self.body is None:
            raise ValueError("No initial arrived measurement")
        age = now - self.stamp
        valid = (age >= -1e-8) & (age <= self.max_age_s)
        # Copy owned cache into a value snapshot so historical estimates remain immutable in use.
        body = KinematicState(*(x.clone() for x in vars(self.body).values()))
        deck = KinematicState(*(x.clone() for x in vars(self.deck).values()))
        c = contact_state(body, deck, self.model)
        load_valid = valid & self.load_reliable & (age <= 0.03 + 1e-9)
        proxy = None if self.mass_kg is None else self.mass_kg * self.residual
        # Fixed 6 mN model-error allowance is a simulation assumption, not a calibrated CI.
        lower = None if proxy is None else (proxy - 0.006).clamp_min(0)
        up = quat_apply(body.q_w, body.p_w.new_tensor([0., 0., 1.]).expand_as(body.p_w))
        normal = quat_apply(deck.q_w, body.p_w.new_tensor([0., 0., 1.]).expand_as(body.p_w))
        footprint = quat_apply_inverse(deck.q_w, c.p_f_w - deck.p_w)
        qualified = (
            load_valid & ((lower > 0.02) if lower is not None else False)
            & (c.e_d[:, 2].abs() < 0.025)
            & (footprint[:, :2].abs() < 0.225).all(-1)
            & (c.e_d[:, :2].norm(dim=-1) < 0.12)
            & (c.u_d[:, 2].abs() < 0.25)
            & (c.u_d[:, :2].norm(dim=-1) < 0.25)
            & (body.omega_w.norm(dim=-1) < 1.5)
            & ((up * normal).sum(-1) > torch.cos(up.new_tensor(torch.pi / 15)))
            & (up[:, 2] > 0.90)
        )
        return StateEstimate(
            body,
            deck,
            c,
            self.contact_flag.clone() & valid,
            age,
            valid,
            self.residual.clone(), None if proxy is None else proxy.clone(), lower, load_valid,
            self.stamp.clone(), qualified,
        )


class ObservationEncoder:
    """Serialize deployment-state fields in the frozen schema order."""

    def __init__(self, model):
        """Bind the point model used by the state provider and reference planner."""
        self.model = model

    def encode(self, estimate, memory, remaining_s):
        """Return finite N×schema.dim actor/critic input with explicit data age and validity."""
        e, b, d = estimate, estimate.body, estimate.deck
        up = b.p_w.new_tensor([0.0, 0.0, 1.0]).expand_as(b.p_w)
        values = dict(
            e_d=e.contact.e_d,
            u_d=e.contact.u_d,
            relative_rot=axis_angle_from_quat(
                quat_multiply(quat_conjugate(d.q_w), b.q_w)
            ),
            deck_normal_w=quat_apply(d.q_w, up),
            relative_omega_d=quat_apply_inverse(d.q_w, b.omega_w - d.omega_w),
            body_v_w=b.v_w,
            body_omega_b=quat_apply_inverse(b.q_w, b.omega_w),
            body_up_w=quat_apply(b.q_w, up),
            previous_v_w=memory.velocity,
            previous_a_w=memory.acceleration,
            stage=memory.stage[:, None],
            supervisor=memory.supervisor,
            contact_estimate=e.contact_estimate[:, None],
            age_s=e.age_s[:, None],
            valid=e.valid[:, None],
            remaining_s=remaining_s[:, None],
        )
        return torch.cat(
            [values[f.name].to(b.p_w.dtype) for f in OBS_SCHEMA.fields], dim=-1
        )
