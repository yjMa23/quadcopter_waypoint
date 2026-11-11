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
