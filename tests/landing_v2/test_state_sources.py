"""Causal state/authority tests independent of simulator truth and trajectory generators."""

import pytest
import torch
from quadcopter_waypoint.landing_v2.contracts import (
    SensorPacket,
    VehicleModel,
    OBS_SCHEMA,
)
from quadcopter_waypoint.landing_v2.observation import (
    ObservationProvider,
    ObservationEncoder,
    ControlMemory,
)
from quadcopter_waypoint.landing_v2.supervisor import Supervisor
from test_geometry import state


def packet(t=0.0, arrival=0.0, z=0.5, valid=True):
    """Make a measurable kinematic/IMU packet; there is deliberately no contact channel."""
    return SensorPacket(
        t,
        arrival,
        state(p=(0, 0, z)),
        state(),
        torch.zeros(1, 3, dtype=torch.float64),
        torch.zeros(1, 3, dtype=torch.float64),
        torch.tensor([valid]),
    )


def test_only_arrived_samples_change_encoder():
    """An unavailable newer packet cannot leak its geometry into actor input."""
    provider = ObservationProvider(VehicleModel())
    estimate = provider.update(packet(), 0.0)
    memory = ControlMemory.zeros(1, "cpu", torch.float64)
    encoder = ObservationEncoder(VehicleModel())
    old = encoder.encode(estimate, memory, torch.tensor([10.0]))
    delayed = provider.update(packet(0.01, 0.03, z=0.1), 0.01)
    torch.testing.assert_close(
        old[:, :3], encoder.encode(delayed, memory, torch.tensor([9.99]))[:, :3]
    )
    arrived = provider.update(None, 0.03)
    assert arrived.contact.e_d[0, 2] == pytest.approx(0.065)
    assert old.shape == (1, OBS_SCHEMA.dim)
    with pytest.raises(ValueError):
        provider.update(packet(0.5, 0.5), 0.04)


def test_invalid_nan_packet_retains_finite_state_and_vetoes_authority():
    """Dropped/invalid measurements must not propagate NaN or permit takeover."""
    provider = ObservationProvider(VehicleModel(), max_age_s=0.05)
    provider.update(packet(), 0.0)
    estimate = provider.update(packet(0.1, 0.1, z=float("nan"), valid=False), 0.1)
    assert not estimate.valid.any()
    memory = ControlMemory.zeros(1, "cpu", torch.float64)
    assert torch.isfinite(
        ObservationEncoder(VehicleModel()).encode(estimate, memory, torch.tensor([9.9]))
    ).all()
    sup = Supervisor(1, "cpu")
    sup.step(estimate, 0.2)
    assert sup.state.item() == sup.FLYING


def test_control_is_invariant_to_external_truth_and_reset_flushes_delays():
    """Changing a truth object cannot affect provider/authority; reset removes queued old rows."""
    provider = ObservationProvider(VehicleModel())
    estimate = provider.update(packet(z=0.045), 0.0)
    supervisor = Supervisor(1, "cpu")
    supervisor.step(estimate, 0.04)
    before = supervisor.state.clone()
    unrelated_truth = dict(force=1e6, future_pose=-100)
    unrelated_truth.update(force=0)
    supervisor.step(estimate, 0.04)
    assert torch.equal(before, supervisor.state)
    provider.update(packet(0.01, 0.03, z=0.5), 0.01)
    provider.reset(torch.tensor([0]))
    provider.update(packet(0.02, 0.02, z=0.8), 0.02)
    assert provider.update(None, 0.04).contact.e_d[0, 2] == pytest.approx(0.765)


def test_audit_only_reports_installed_packet_after_same_tick_reset():
    """The actual installed packet stays attributable when reset shares a solve timestamp."""
    from dataclasses import replace

    provider = ObservationProvider(VehicleModel())
    installed = []

    def record(fresh_packet, fresh):
        """Record the provider's source identity for each freshly installed single-env packet."""
        if fresh.item():
            installed.append(fresh_packet.audit_source)

    original = replace(packet(), audit_source=(1, 1, 0, 0))
    previous = replace(packet(0.01, 0.03), audit_source=(2, 1, 1, 1))
    reset = replace(packet(0.01, 0.01), audit_source=(3, 2, 1, 0))
    current = replace(packet(0.02, 0.04), audit_source=(4, 2, 2, 1))
    provider.update(original, 0.0, on_install=record)
    provider.update(previous, 0.01, on_install=record)
    provider.reset(torch.tensor([0]))
    provider.update(reset, 0.01, on_install=record)
    provider.update(current, 0.02, on_install=record)
    provider.update(None, 0.03, on_install=record)
    assert installed == [original.audit_source, reset.audit_source]
    provider.update(None, 0.04, on_install=record)
    assert installed[-1] == current.audit_source


def test_float32_sensor_stamp_remains_valid_after_long_global_runtime():
    """Global simulation time cannot round a fresh measurement into future/invalid status."""
    from quadcopter_waypoint.landing_v2.contracts import KinematicState
    from dataclasses import replace

    p = packet(1234.57, 1234.57)
    p = replace(
        p,
        imu_acc_w=p.imu_acc_w.float(),
        predicted_acc_w=p.predicted_acc_w.float(),
        body=KinematicState(*(x.float() for x in vars(p.body).values())),
        deck=KinematicState(*(x.float() for x in vars(p.deck).values())),
    )
    e = ObservationProvider(VehicleModel()).update(p, 1234.57)
    assert e.valid.all() and e.age_s.abs().max() < 1e-10


def test_delayed_stream_and_policy_are_invariant_to_global_clock_offset():
    """The same 20 ms causal delay must encode identically at 0,1000,2000 s uptime."""
    from dataclasses import replace
    from quadcopter_waypoint.landing_v2.contracts import KinematicState
    from quadcopter_waypoint.landing_v2.checkpoint import (
        build_model,
        deterministic_action,
    )

    def float_packet(t, arrival):
        """Create an actually float32 sensor payload while retaining double host timestamps."""
        p = packet(t, arrival)
        return replace(
            p,
            body=KinematicState(*(v.float() for v in vars(p.body).values())),
            deck=KinematicState(*(v.float() for v in vars(p.deck).values())),
            imu_acc_w=p.imu_acc_w.float(),
            predicted_acc_w=p.predicted_acc_w.float(),
        )

    model = build_model()
    observations = []
    actions = []
    for offset in (0.0, 1000.0, 2000.0):
        provider = ObservationProvider(VehicleModel())
        provider.update(float_packet(offset, offset), offset)
        provider.update(float_packet(offset + 0.02, offset + 0.04), offset + 0.02)
        estimate = provider.update(None, offset + 0.04)
        observation = ObservationEncoder(VehicleModel()).encode(
            estimate, ControlMemory.zeros(1, "cpu"), torch.tensor([9.96])
        )
        observations.append(observation)
        actions.append(deterministic_action(model, observation))
    for observation, action in zip(observations[1:], actions[1:]):
        torch.testing.assert_close(observation, observations[0], atol=0, rtol=0)
        torch.testing.assert_close(action, actions[0], atol=0, rtol=0)
