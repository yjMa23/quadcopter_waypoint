"""Regress causal load qualification, contact dropout handling and coherent Route A loading."""

from dataclasses import replace
import pytest
import torch
from test_geometry import state
from quadcopter_waypoint.landing_v2.contracts import SensorPacket, VehicleModel
from quadcopter_waypoint.landing_v2.observation import ObservationProvider, ControlMemory
from quadcopter_waypoint.landing_v2.reference import ReferencePlanner, ControlLimits
from quadcopter_waypoint.landing_v2.supervisor import Supervisor
from quadcopter_waypoint.utils.physical_deck_attitude_math import quat_apply


def measured(residual=1.5, t=0.0, body=None, valid=True, provider=None):
    """Return an arrived SI estimate; residual is deck-up acceleration, never force truth."""
    provider = provider or ObservationProvider(VehicleModel())
    return provider.update(SensorPacket(t, t, body or state(p=(0, 0, 0.015)), state(),
                                      torch.tensor([[0., 0., residual]], dtype=torch.float64),
                                      torch.zeros(1, 3, dtype=torch.float64),
                                      torch.tensor([valid])), t)


def test_low_load_touch_never_authorizes_unload():
    """The historical 0.5 m/s² residual is touch evidence but cannot certify 0.02 N support."""
    supervisor = Supervisor(1, 'cpu')
    for i in range(30):
        e = measured(0.5, i * .01)
        assert e.contact_estimate.item()
        supervisor.step(e, .01)
    assert supervisor.authority.item()
    assert supervisor.support_s.item() == 0


def test_qualified_support_requires_full_continuous_dwell():
    """An untrusted sample resets dwell; subsequent support needs twelve complete intervals."""
    supervisor = Supervisor(1, 'cpu')
    for i in range(11):
        supervisor.step(measured(t=i * .01), .01)
    assert supervisor.authority.item()
    supervisor.step(measured(.5, .11), .01)
    for i in range(11):
        supervisor.step(measured(t=.12 + i * .01), .01)
    assert supervisor.authority.item()
    supervisor.step(measured(t=.23), .01)
    assert not supervisor.authority.item() and not supervisor.aborted.item()
    assert supervisor.state.item() == supervisor.UNLOADING


def test_raw_dropouts_do_not_exhaust_recoveries_but_confirmed_loss_counts_once():
    """Raw boolean edges cannot dispose authority; a persistent qualified-support loss can."""
    supervisor = Supervisor(1, 'cpu')
    good = measured()
    for i in range(10):
        supervisor.step(replace(good, contact_estimate=torch.tensor([i % 2 == 0])), .01)
    assert supervisor.recoveries.item() == 0
    bad = measured(.5)
    for i in range(5):
        supervisor.step(bad, .01)
    assert supervisor.recoveries.item() == 0
    supervisor.step(bad, .01)
    assert supervisor.recoveries.item() == 1
    for i in range(20):
        supervisor.step(bad, .01)
    assert supervisor.recoveries.item() == 1 and supervisor.authority.item()


def test_missing_samples_reset_dwell_without_becoming_contact_losses():
    """Short stale evidence cannot advance dwell or recovery; long invalidity has bounded failure."""
    supervisor = Supervisor(1, 'cpu')
    for i in range(5):
        supervisor.step(measured(), .01)
    missing = replace(measured(), valid=torch.tensor([False]))
    for i in range(3):
        supervisor.step(missing, .01)
    assert supervisor.support_s.item() == 0 and supervisor.recoveries.item() == 0
    for i in range(9):
        supervisor.step(missing, .01)
    assert supervisor.aborted.item() and not supervisor.authority.item()
    assert supervisor.abort_reason.item() == supervisor.ESTIMATE_TIMEOUT
    assert supervisor.state.item() < supervisor.UNLOADING


def test_partial_reset_preserves_other_support_histories():
    """Reset one row without resetting another row's qualified dwell or loading ramp."""
    sup = Supervisor(2, 'cpu')
    e = measured()
    e = replace(e, valid=torch.tensor([True, True]),
                qualified_support=torch.tensor([True, True]))
    for i in range(5):
        sup.step(e, .01)
    sup.reset(torch.tensor([0]))
    assert sup.support_s.tolist() == pytest.approx([0., .05])
    memory = ControlMemory.zeros(2, 'cpu', torch.float64)
    memory.final_acceleration[:] = -1
    memory.reset(torch.tensor([0]))
    assert memory.final_acceleration[1].tolist() == [-1., -1., -1.]


def test_load_proxy_units_age_safety_and_reset():
    """Only arrived, safe, recent model-residual lower bounds can qualify support."""
    provider = ObservationProvider(VehicleModel())
    e = measured(1.5, provider=provider)
    assert e.load_proxy_n.item() == pytest.approx(.04230000358)
    assert e.load_lower_n.item() == pytest.approx(.03630000358)
    assert e.qualified_support.item()
    assert not provider.update(None, .04).qualified_support.item()
    unsafe = measured(body=state(p=(.18, 0, .015)))
    assert not unsafe.qualified_support.item()
    provider.reset(torch.tensor([0]))
    assert not provider.update(None, .04).qualified_support.item()


@pytest.mark.parametrize('stage', [0., .5, 1.])
def test_loading_is_stage_continuous_bounded_and_route_a_coherent(stage):
    """Frozen stage remains actor-controlled; physical thrust and attitude share final acceleration."""
    planner = ReferencePlanner(VehicleModel())
    mem = ControlMemory.zeros(1, 'cpu', torch.float64)
    mem.stage[:] = stage
    e = measured()
    previous = torch.zeros(1, 3, dtype=torch.float64)
    for i in range(100):
        result = planner.step(torch.tensor([[0., 0., -1., 2*stage-1]], dtype=torch.float64), e, mem, .01, i*.01)
        assert (result.final_acceleration - previous).norm() <= .080001
        previous = result.final_acceleration.clone()
    assert 0 <= result.loading_mps2.item() <= 2.0 * stage + 1e-6
    if stage == 0:
        assert result.loading_mps2.item() == 0
    else:
        assert -result.final_acceleration[0, 2].item() * .0282000024 == pytest.approx(.060 * stage, abs=.001)
    feedback = (result.command.v_enu_mps - e.body.v_w) * torch.tensor([2., 2., 2.5])
    torch.testing.assert_close(feedback + result.command.a_ff_enu_mps2, result.final_acceleration)
    force = result.final_acceleration + torch.tensor([[0., 0., 9.81]])
    up = quat_apply(result.attitude_wxyz, torch.tensor([[0., 0., 1.]], dtype=torch.float64))
    torch.testing.assert_close(up, force / force.norm(dim=-1, keepdim=True))
    assert result.final_acceleration.norm() <= 5
    from quadcopter_waypoint.landing_v2.backends.isaac import VelocitySurrogate
    executor = VelocitySurrogate(.0282000024, torch.eye(3, dtype=torch.float64)[None]*2e-5, ControlLimits())
    wrench, torque, diag = executor.compute(result, e.body)
    assert wrench[0, 2] > 0 and wrench[0, :2].norm() == 0
    torch.testing.assert_close(diag['desired_specific_force_w'], force)


@pytest.mark.parametrize('body,valid,az', [(state(p=(0,0,.5)),True,-1.),
                                        (state(p=(0,0,.015)),False,-1.),
                                        (state(p=(0,0,.015)),True,1.),
                                        (state(p=(.24,0,.015)),True,-1.)])
def test_flight_invalid_ascent_and_outside_disable_loading(body, valid, az):
    """Loading gate cannot turn flight, retreat or an invalid/outside estimate into forced contact."""
    e = measured(body=body, valid=True)
    e = replace(e, valid=torch.tensor([valid]))
    planner = ReferencePlanner(VehicleModel())
    mem = ControlMemory.zeros(1, 'cpu', torch.float64)
    mem.stage[:] = 1
    result = planner.step(torch.tensor([[0.,0.,az,1.]],dtype=torch.float64), e, mem,.01,0.)
    assert result.loading_mps2.item() == 0


def test_explicit_control_parent_keeps_schema_and_physics_checks(tmp_path):
    """Evaluation migration changes declared control only; wrong weights/schema still fail strictly."""
    from quadcopter_waypoint.landing_v2.checkpoint import metadata, save_policy, build_model, FrozenPolicy
    from quadcopter_waypoint.landing_v2.learning_guard import file_hash
    meta = metadata()
    parent = dict(meta, control_version='parent', control_hash='legacy')
    path = tmp_path / 'frozen.pth'
    save_policy(path, build_model(), parent)
    relation = dict(checkpoint_sha256=file_hash(path), candidate_version=meta['control_version'],
                    candidate_hash=meta['control_hash'], parent_version='parent', parent_hash='legacy')
    with pytest.raises(ValueError, match='control_version'):
        FrozenPolicy(path, meta)
    policy = FrozenPolicy(path, meta, control_parent=relation)
    assert policy.validation['control_evaluation']['evaluation_only']
    with pytest.raises(ValueError, match='obs_hash'):
        FrozenPolicy(path, dict(meta, obs_hash='wrong'), control_parent=relation)
    with pytest.raises(ValueError, match='parent/hash'):
        FrozenPolicy(path, meta, control_parent=dict(relation, checkpoint_sha256='wrong'))


def test_four_confirmed_losses_abort_without_normal_unload():
    """Keep the recovery limit while distinguishing failed disposal from completed dwell/unload."""
    sup = Supervisor(1, 'cpu')
    for recovery in range(4):
        for i in range(4):
            sup.step(measured(), .01)
        for i in range(6):
            sup.step(measured(.5), .01)
    assert sup.recoveries.item() == 4
    assert sup.aborted.item() and not sup.authority.item()
    assert sup.abort_reason.item() == sup.SUPPORT_LOST
    assert sup.state.item() < sup.UNLOADING and sup.unload_s.item() == 0


def test_support_protocol_reuses_admission_and_forbids_training():
    """Only this frozen panel may launch; old closed protocols and training remain inaccessible."""
    from argparse import Namespace
    from pathlib import Path
    from quadcopter_waypoint.landing_v2.learning_guard import load_protocol, is_bounded, validate_recovery_args
    p = load_protocol('configs/landing_v2/experiment_support_load_v1.yaml')
    assert is_bounded(p)
    args = Namespace(device='cpu',state_source='sensor_emulated',video=False,panel='candidate',
                     num_envs=1,episodes=8,seed=2000,policy='checkpoint',stage_mode='learned',
                     profiles=p['profiles'],compare_checkpoints=None,matrix=False,dev_easy=False,
                     reward_check=False,log_mode='eval',checkpoint=Path(p['checkpoint']),
                     output_dir=Path(p['output_root'])/'evaluation/candidate')
    validate_recovery_args(args,p,'evaluation')
    with pytest.raises(ValueError):
        validate_recovery_args(args,p,'ppo')
    args.seed = 2008
    with pytest.raises(ValueError):
        validate_recovery_args(args,p,'evaluation')


def test_invalid_load_evidence_is_missing_even_with_cached_valid_pose():
    """An invalid arrived IMU packet resets dwell without counting a confirmed physical loss."""
    provider = ObservationProvider(VehicleModel())
    sup = Supervisor(1, 'cpu')
    for i in range(5):
        sup.step(measured(t=i*.01,provider=provider), .01)
    e = measured(t=.05,valid=False,provider=provider)
    assert e.valid.item() and not e.load_valid.item()
    sup.step(e,.01)
    assert sup.invalid_s.item() == pytest.approx(.01)
    assert sup.loss_s.item() == 0 and sup.support_s.item() == 0


def test_indexed_provider_packet_does_not_invalidate_another_row():
    """A reset-only sensor sample must preserve another environment's fresh load evidence."""
    from quadcopter_waypoint.landing_v2.contracts import KinematicState
    provider = ObservationProvider(VehicleModel())
    p = SensorPacket(0,0,state(p=(0,0,.015)),state(),torch.tensor([[0.,0.,1.5]],dtype=torch.float64),
                     torch.zeros(1,3,dtype=torch.float64),torch.tensor([True]))
    p = replace(p, body=KinematicState(*(x.repeat(2,1) for x in vars(p.body).values())),
                deck=KinematicState(*(x.repeat(2,1) for x in vars(p.deck).values())),
                imu_acc_w=p.imu_acc_w.repeat(2,1),predicted_acc_w=p.predicted_acc_w.repeat(2,1),
                valid=torch.tensor([True,True]))
    provider.update(p,0)
    provider.reset(torch.tensor([0]))
    p = replace(p,sample_time_s=.01,arrival_time_s=.01,valid=torch.tensor([True,False]),
                sampled=torch.tensor([True,False]))
    e=provider.update(p,.01)
    assert e.qualified_support[1].item() and e.sample_time_s[1].item() == 0


def test_loading_exits_on_retreat_with_bounded_final_jerk():
    """Remove loading permission immediately on ascent while the actuator reference slews safely."""
    planner = ReferencePlanner(VehicleModel())
    mem = ControlMemory.zeros(1,'cpu',torch.float64)
    mem.stage[:] = 1
    e=measured()
    for i in range(60):
        planner.step(torch.tensor([[0.,0.,-1.,1.]],dtype=torch.float64),e,mem,.01,i*.01)
    prior=mem.final_acceleration.clone()
    result=planner.step(torch.tensor([[0.,0.,1.,1.]],dtype=torch.float64),e,mem,.01,.6)
    assert result.loading_mps2.item() == 0
    assert (result.final_acceleration-prior).norm() <= .080001


@pytest.mark.parametrize("queued_time", [.01, .03])
def test_old_queued_invalid_packet_cannot_veto_newer_load_evidence(queued_time):
    """A late pre-reset packet cannot erase reliability of a newer arrived reset sample."""
    provider=ObservationProvider(VehicleModel())
    measured(t=0,provider=provider)
    late=SensorPacket(queued_time,.04,state(p=(0,0,.015)),state(),
                      torch.zeros(1,3,dtype=torch.float64),torch.zeros(1,3,dtype=torch.float64),
                      torch.tensor([False]))
    provider.update(late,queued_time)
    provider.reset(torch.tensor([0]))
    measured(t=.03,provider=provider)
    assert provider.update(None,.04).qualified_support.item()


def test_executed_authority_abort_and_normal_unload_are_distinct():
    """Execute the real env actuation method with only the native wrench boundary replaced."""
    import ast
    from pathlib import Path
    from types import SimpleNamespace
    from quadcopter_waypoint.landing_v2.backends.isaac import VelocitySurrogate

    path=Path('source/quadcopter_waypoint/quadcopter_waypoint/tasks/direct/ship_landing_v2/env.py')
    cls=next(x for x in ast.parse(path.read_text()).body if isinstance(x,ast.ClassDef))
    method=next(x for x in cls.body if isinstance(x,ast.FunctionDef) and x.name=='_apply_action')
    scope={'torch':torch}
    exec(compile(ast.Module(body=[method],type_ignores=[]),str(path),'exec'),scope)
    sup=Supervisor(1,'cpu')
    memory=ControlMemory.zeros(1,'cpu',torch.float64)
    z=torch.zeros(1,1,3,dtype=torch.float64)
    task=SimpleNamespace(supervisor=sup,memory=memory,action=torch.tensor([[0.,0.,-1.,1.]],dtype=torch.float64),
                         estimate=measured(),physics_dt=.01,_sim_step_counter=1,
                         planner=ReferencePlanner(VehicleModel()),
                         executor=VelocitySurrogate(.0282,torch.eye(3,dtype=torch.float64)[None]*2e-5,ControlLimits()),
                         force=z.clone(),torque=z.clone(),unload_force=z.clone()+.1,unload_torque=z.clone()+.001,
                         applied_terminal=torch.tensor([False]),applied_authority=torch.tensor([True]),
                         applied_scale=torch.ones(1),stage_change=torch.zeros(1),saturation_count=torch.zeros(1,dtype=torch.long),
                         body_ids=[0],driver=SimpleNamespace(advance=lambda dt:None),_consume=lambda sample:None,
                         robot=SimpleNamespace(permanent_wrench_composer=SimpleNamespace(set_forces_and_torques=lambda **kw:None)))
    apply=scope['_apply_action']
    apply(task)
    assert task.applied_authority.item() and not task.applied_terminal.item()
    for i in range(12):
        sup.step(measured(),.01)
    assert task.applied_authority.item() and not sup.authority.item()
    apply(task)
    assert not task.applied_authority.item() and task.applied_terminal.item()
    torch.testing.assert_close(task.force,task.unload_force)
    sup.reset(torch.tensor([0]))
    sup.aborted[:]=True
    apply(task)
    assert not task.applied_authority.item() and not task.applied_terminal.item()
    assert task.force.norm() == 0 and task.torque.norm() == 0
    # Execute terminal serialization too: a latched evaluator success must never hide an abort.
    from quadcopter_waypoint.landing_v2.evaluator import LandingEvaluator
    from quadcopter_waypoint.landing_v2.contracts import TruthSnapshot
    from quadcopter_waypoint.landing_v2.reward import RewardModel
    task.reward_model=RewardModel()
    task.evaluator=LandingEvaluator(1,'cpu')
    task.evaluator.success[:]=True
    task.cfg=SimpleNamespace(episode_length_s=10.)
    task.render_mode=None
    task.extras={'episodes':[]}
    task._get_observations=lambda:{'policy':torch.zeros(1,39)}
    task.truth=TruthSnapshot(torch.tensor([True]),torch.tensor([True]),torch.tensor([False]),
                             task.estimate.contact,torch.ones(1),torch.zeros(1),torch.zeros(1))
    scalar_names=('episode_return','step_reward','actor_return','terminal_return','raw_stage_min',
                  'raw_stage_max','stage_decrease_events','stage_increase_events','first_estimated_contact_s',
                  'first_contact_time','first_contact_angle','first_contact_angular','max_force',
                  'false_positive','false_negative','terminal_count','sample_count','saturation_count',
                  'stage_change','scene_seed')
    for name in scalar_names:
        setattr(task,name,torch.zeros(1))
    task.external_cut=torch.tensor([False])
    task.contact_seen=torch.tensor([True])
    task.first_contact_error=torch.zeros(1,3)
    task.first_contact_velocity=torch.zeros(1,3)
    method=next(x for x in cls.body if isinstance(x,ast.FunctionDef) and x.name=='_get_dones')
    exec(compile(ast.Module(body=[method],type_ignores=[]),str(path),'exec'),scope)
    term,cut=scope['_get_dones'](task)
    assert term.item() and not cut.item()
    row=task.extras['episodes'][0]
    assert not row['success'] and row['reason']=='control_abort'
