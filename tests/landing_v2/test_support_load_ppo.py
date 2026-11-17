"""No-Kit tests for the registered model-only warm start and bounded support PPO."""

from copy import deepcopy
import json
from pathlib import Path
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

from quadcopter_waypoint.landing_v2.checkpoint import build_model, digest, metadata
from quadcopter_waypoint.landing_v2 import learning_guard as guard

ROOT = Path(__file__).resolve().parents[2]
PYTHON_PARENT = ROOT / 'outputs/landing_v2/target_progress_v1/fixed/u020.pth'


def protocol():
    """Return the immutable new protocol; a missing file is a feature failure."""
    path = ROOT / 'configs/landing_v2/experiment_support_load_ppo_v1.yaml'
    assert path.exists(), 'registered support PPO config is missing'
    return guard.load_protocol(path)


def test_registered_protocol_and_parent_model_copy(tmp_path):
    """Model-only migration must copy every buffer and reset all RNG streams to seed42."""
    from quadcopter_waypoint.landing_v2.checkpoint import ppo_warm_start
    cfg = protocol()
    parent = torch.load(PYTHON_PARENT, map_location='cpu', weights_only=False)
    model = build_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-5)
    expected = metadata(parent['landing_v2']['env_config'])
    migration = ppo_warm_start(PYTHON_PARENT, model, optimizer, expected, cfg)
    assert digest(model.state_dict()) == digest(parent['model'])
    assert optimizer.state_dict()['state'] == {}
    assert migration['evaluation_only'] is False
    values = (random.random(), float(np.random.rand()), torch.rand(1))
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    assert values[:2] == (random.random(), float(np.random.rand()))
    assert torch.equal(values[2], torch.rand(1))
    bad = deepcopy(expected)
    bad['reward_hash'] = 'altered'
    with pytest.raises(ValueError):
        ppo_warm_start(PYTHON_PARENT, model, optimizer, bad, cfg)
    fake = tmp_path / 'fake.pth'
    torch.save(parent, fake)
    with pytest.raises(ValueError, match='SHA256'):
        ppo_warm_start(fake, model, optimizer, expected, cfg)


def test_real_offline_agent_freezes_only_input_rms(tmp_path, monkeypatch):
    """A real training-mode forward keeps input RMS while allowing value RMS training."""
    from quadcopter_waypoint.landing_v2.support_ppo import ParentProbe
    cfg = protocol()
    torch.set_num_threads(1)
    probe = ParentProbe(cfg)
    agent, context = guard.offline_agent(cfg, 'fixed', tmp_path, probe)
    assert context['initialization']['model_exact']
    assert agent.completed_updates == 0 and agent.frame == 0
    assert not agent.optimizer.state_dict()['state']
    agent.set_train()
    before = digest(agent.model.running_mean_std.state_dict())
    output = agent.model(dict(obs=probe.observation[:32], is_train=True,
                              prev_actions=torch.zeros(32, 4)))
    assert digest(agent.model.running_mean_std.state_dict()) == before
    assert agent.model.value_mean_std.training
    assert agent.model.a2c_network.training
    assert torch.isfinite(output['values']).all()
    assert probe.measure(agent.model)['parent_kl'] == pytest.approx(0, abs=1e-7)
    assert context['initialization']['raw_mu_max_error'] == 0
    agent.writer.close()


def isolated_ledger(tmp_path, monkeypatch):
    """Bind canonical admission to a temporary root without opening the real experiment ledger."""
    cfg = protocol()
    cfg['output_root'] = str(tmp_path / 'experiment')
    canonical = tmp_path / 'canonical.yaml'
    canonical.write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr(guard, 'SUPPORT_PPO_CONFIG', canonical)
    ledger = guard.BudgetLedger(cfg)
    with ledger.transaction() as state:
        state['baseline'] = dict(status='PASS', success_keys=[])
    return ledger


def test_update_optimizer_and_seed_admission(tmp_path, monkeypatch):
    """Reserve 1024 transitions and five Adam attempts; no retry or unregistered panel is legal."""
    ledger = isolated_ledger(tmp_path, monkeypatch)
    ledger.start_training('fixed', {'commit': 'test'})
    with pytest.raises(ValueError):
        ledger.start_training('fixed', {'commit': 'test'})
    ledger.reserve_update('fixed')
    for _ in range(5):
        ledger.admit_optimizer_step('fixed')
        ledger.optimizer_step('fixed')
    with pytest.raises(ValueError):
        ledger.admit_optimizer_step('fixed')
    ledger.complete_update('fixed', 'OK')
    state = ledger.read()['arms']['fixed']
    assert state['optimized_transitions'] == state['reserved_transitions'] == 1024
    assert state['optimizer_steps'] == state['optimizer_step_attempts'] == 5
    with pytest.raises(ValueError):
        ledger.begin_panel('confirm_candidate', {'commit': 'test'})
    with ledger.transaction() as state:
        state['status'] = 'CLOSED'
    with pytest.raises(ValueError):
        ledger.reserve_update('fixed')


def test_parent_probe_and_guard_are_label_free():
    """Archived public actor-authority rows drive deterministic parent KL, never teacher MSE."""
    from quadcopter_waypoint.landing_v2.support_ppo import ParentProbe, support_guard
    cfg = protocol()
    probe = ParentProbe(cfg)
    assert probe.observation.shape[1] == 39
    assert not hasattr(probe, 'labels')
    assert probe.fingerprint == ParentProbe(cfg).fingerprint
    assert support_guard({'parent_kl': .151}, {'flight_samples': 1, 'flight_mean': 0}, cfg) == 'LEARNING_GUARD_STOP'
    assert support_guard({'parent_kl': 0}, {'flight_samples': 1, 'flight_mean': .031}, cfg) == 'LEARNING_GUARD_STOP'


def test_new_promotion_gates_and_total_time_ranking(tmp_path, monkeypatch):
    """Development requires all27/all6 retained and two solved; confirmation never permits profile loss."""
    from quadcopter_waypoint.landing_v2.support_ppo import panel_result, select_confirmation
    ledger = isolated_ledger(tmp_path, monkeypatch)
    cfg = ledger.protocol
    keys = [(p, s) for p in cfg['profiles'] for s in range(2000, 2008)]
    baseline = keys[:27]
    rows = [dict(profile=p, scenario_seed=s, success=i < 29, reason='success' if i < 29 else 'deadline',
                 elapsed_s=8.0, control_abort=False) for i, (p, s) in enumerate(keys)]
    result = panel_result(rows, cfg, baseline, baseline[:6])
    assert result['qualified'] and result['mean_completion_time'] == (29*8+3*10)/32
    rows[0]['success'] = False
    assert not panel_result(rows, cfg, baseline, baseline[:6])['qualified']
    rows[0]['success'] = True
    rows[0]['reason'] = 'fatal'
    assert not panel_result(rows, cfg, baseline, baseline[:6])['qualified']
    confirm = [dict(r, scenario_seed=r['scenario_seed']+8, reason='success' if r['success'] else 'deadline') for r in rows]
    higher = dict(total_success=29, success_by_profile={p: 8 for p in cfg['profiles']})
    assert not panel_result(confirm, cfg, confirm=True, parent_result=higher)['qualified']
    candidates = [dict(panel='main_u010', update=10, checkpoint='u010.pth', sha256='a'),
                  dict(panel='main_u020', update=20, checkpoint='u020.pth', sha256='b')]
    plan = dict(candidates=candidates)
    (ledger.root/'evaluation_plan.json').write_text(json.dumps(plan))
    with ledger.transaction() as state:
        state['evaluation']['plan_sha256'] = digest(plan)
        state['evaluation']['panels'] = {c['panel']: dict(status='COMPLETE', result=dict(result, qualified=True,
                                                                                      mean_completion_time=9 if c['update'] == 10 else 8)) for c in candidates}
        selected = select_confirmation(ledger, state)
        assert selected['update'] == 20
        state['evaluation']['panels']['main_u010']['result']['total_success'] = 32
        assert select_confirmation(ledger, state) == selected


def test_no_kit_preflight_isolated_root(tmp_path, monkeypatch):
    """Offline preflight must verify archived27/32, complete model equality and source fingerprints."""
    cfg = protocol()
    cfg['output_root'] = str(tmp_path/'experiment')
    canonical = tmp_path/'canonical.yaml'
    canonical.write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr(guard, 'SUPPORT_PPO_CONFIG', canonical)
    saved = guard.prepare_recovery(cfg)
    assert saved['physical_steps'] == saved['optimizer_steps'] == 0
    assert len(saved['baseline']['success_keys']) == 27
    assert len(saved['baseline']['bc_success_keys']) == 6
    assert saved['initialization']['model_exact']
    assert saved['train_mode_forward']['mu_max_error'] <= 1e-6
    assert guard.prepare_recovery(cfg) == saved


def test_real_stock_update_and_failed_adam_invocation(tmp_path, monkeypatch):
    """A stock H64 update has five real Adam returns and its rejected next call still spends budget."""
    from quadcopter_waypoint.landing_v2.support_ppo import ParentProbe
    ledger = isolated_ledger(tmp_path, monkeypatch)
    cfg = ledger.protocol
    ledger.start_training('fixed', {'commit': 'test'})
    torch.set_num_threads(1)
    agent, context = guard.offline_agent(cfg, 'fixed', tmp_path/'agent', ParentProbe(cfg))
    agent.ledger = ledger
    agent.init_tensors()
    obs = torch.zeros(16, 39)
    from quadcopter_waypoint.landing_v2.contracts import OBS_SCHEMA
    obs[:, OBS_SCHEMA.slices['supervisor'].start] = 1

    class SyntheticVecEnv:
        """Provide bounded artificial stock inputs and no simulator or parent probe labels."""

        def set_train_info(self, frame, agent):
            """Accept stock bookkeeping with no interaction."""

        def get_env_state(self):
            """Return no environment state to checkpoints."""
            return None

        def reset(self):
            """Initialize public observations with no transition."""
            return obs.clone()

        def step(self, actions):
            """Return artificial unfinished transitions to the unchanged stock loss."""
            return obs.clone(), torch.ones(16)*.1, torch.zeros(16, dtype=torch.bool), {'episodes': []}

    agent.vec_env = SyntheticVecEnv()
    agent.is_tensor_obses = True
    agent.obs = {'obs': obs.clone()}
    agent.current_profile = 'combined_warm'
    agent.last_mean_rewards = -100500
    agent.epoch_num = 1
    before = digest(agent.model.running_mean_std.state_dict())
    agent.train_epoch()
    record = json.loads((context['output']/'updates.jsonl').read_text())
    assert record['first_minibatch']['ratio_max_deviation'] <= 1e-5
    assert record['lr']['steps'] == [[.00003]]*5
    assert record['budget']['optimizer_steps'] == record['budget']['optimizer_step_attempts'] == 5
    assert record['budget']['actual_transitions'] == record['budget']['optimized_transitions'] == 1024
    assert 'parent_probe' in record and 'bc_probe' not in record
    assert digest(agent.model.running_mean_std.state_dict()) == before
    assert agent.optimizer.state_dict()['state']
    ledger.reserve_update('fixed')
    agent.optimizer.param_groups[0]['lr'] = .1
    with pytest.raises(ValueError, match='LR'):
        agent.optimizer.step()
    assert ledger.read()['arms']['fixed']['optimizer_step_attempts'] == 6
    assert ledger.read()['arms']['fixed']['optimizer_steps'] == 5
    agent.writer.close()


def candidate_plan_fixture(ledger):
    """Write tiny hash-registered fake candidates for admission tests, with no policy inference."""
    directory = ledger.root/'fixed'
    directory.mkdir()
    records = []
    for update in (0, 10, 20):
        path = directory/f'u{update:03d}.pth'
        path.write_bytes(str(update).encode())
        records.append(dict(update=update, checkpoint=path.name, sha256=guard.file_hash(path),
                            technical_pass=True, kl_pass=True))
    (directory/'checkpoints.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in records))
    with ledger.transaction() as state:
        state['arms']['fixed'].update(status='BUDGET_COMPLETE', completed_updates=20)
        state['baseline'].update(bc_success_keys=[])
    return directory


def test_plan_rejects_changed_u000_and_unauthorized_confirmation(tmp_path, monkeypatch):
    """Immutable hashes cover u000 too; only selected confirmation panels may use new seeds."""
    ledger = isolated_ledger(tmp_path, monkeypatch)
    directory = candidate_plan_fixture(ledger)
    (directory/'u000.pth').write_bytes(b'tampered')
    with pytest.raises(ValueError, match='u000'):
        guard.freeze_evaluation_plan(ledger.protocol)


def test_registered_plan_main_and_confirmation_seed_admission(tmp_path, monkeypatch):
    """Only u010/u020 and one locked pair can reserve eight prescribed seeds per profile."""
    ledger = isolated_ledger(tmp_path, monkeypatch)
    directory = candidate_plan_fixture(ledger)
    plan = guard.freeze_evaluation_plan(ledger.protocol)
    assert [c['update'] for c in plan['candidates']] == [10, 20]
    with pytest.raises(ValueError):
        ledger.begin_panel('main_u001', {'commit': 'test'})
    with pytest.raises(ValueError):
        ledger.begin_panel('confirm_parent', {'commit': 'test'})
    ledger.begin_panel('main_u010', {'commit': 'test'})
    with pytest.raises(ValueError):
        ledger.admit_episode('main_u010', ledger.protocol['profiles'][0], 2008)
    ledger.admit_episode('main_u010', ledger.protocol['profiles'][0], 2000)
    with ledger.transaction() as state:
        state['evaluation']['panels']['main_u010'].update(status='COMPLETE', result=dict(qualified=True,total_success=29,mean_completion_time=8.))
        state['evaluation']['panels']['main_u020'] = dict(status='COMPLETE',result=dict(qualified=False,total_success=28,mean_completion_time=7.))
    selection = ledger.select_extension()
    assert selection['update'] == 10
    ledger.begin_panel('confirm_parent', {'commit': 'test'})
    with pytest.raises(ValueError):
        ledger.admit_episode('confirm_parent', ledger.protocol['profiles'][0], 2000)
    ledger.admit_episode('confirm_parent', ledger.protocol['profiles'][0], 2008)
    with pytest.raises(ValueError):
        ledger.admit_episode('confirm_parent', ledger.protocol['profiles'][0], 3000)
    (directory/'u010.pth').write_bytes(b'tampered')
    with pytest.raises(ValueError, match='SHA256'):
        ledger.target_panel(ledger.read(), 'main_u010')


def test_cli_requires_explicit_warm_start_and_exact_parameters(tmp_path):
    """New training cannot silently become BC/resume, change seed/LR, or expand its output root."""
    cfg = protocol()
    args = SimpleNamespace(device='cpu', state_source='sensor_emulated', video=False, arm='fixed',
                           variant='ppo_warm_start', training_seeds=[42], updates=20, resume=None,
                           restore_only=False, num_envs=16, sim_device='cpu', learner_device='cpu',
                           profile='combined_warm', seed=42, bc_init=None, ppo_warm_start=PYTHON_PARENT,
                           output_dir=ROOT/cfg['output_root']/'fixed')
    guard.validate_recovery_args(args, cfg, 'ppo')
    for key, value in [('variant','bc_init'), ('updates',21), ('num_envs',1), ('seed',43),
                       ('resume',PYTHON_PARENT), ('output_dir',tmp_path), ('ppo_warm_start',None)]:
        wrong = deepcopy(args)
        setattr(wrong,key,value)
        with pytest.raises(ValueError):
            guard.validate_recovery_args(wrong,cfg,'ppo')
    params = guard.resolved_params(cfg,'fixed',tmp_path)['params']['config']
    assert (params['horizon_length'],params['minibatch_size'],params['mini_epochs']) == (64,1024,5)
    assert params['learning_rate'] == .00003 and params['lr_schedule'] is None
    changed = deepcopy(cfg)
    changed['arms']['fixed']['learning_rate'] = .001
    path = tmp_path/'changed.yaml'
    path.write_text(yaml.safe_dump(changed))
    with pytest.raises(ValueError):
        guard.load_protocol(path)
    with pytest.raises(ValueError):
        guard.BudgetLedger(changed)


def test_exact_twenty_update_and_hundred_adam_attempt_limits(tmp_path, monkeypatch):
    """The single run can spend exactly20 rollouts and100 Adam calls, never a retry or refund."""
    ledger = isolated_ledger(tmp_path,monkeypatch)
    ledger.start_training('fixed', {'commit':'test'})
    with pytest.raises(ValueError):
        ledger.training_step('fixed', returned=False)
    for _ in range(20):
        ledger.reserve_update('fixed')
        for _ in range(5):
            ledger.admit_optimizer_step('fixed')
            ledger.optimizer_step('fixed')
        ledger.complete_update('fixed','OK')
    row = ledger.read()['arms']['fixed']
    assert row['update_attempts'] == 20 and row['reserved_transitions'] == 20480
    assert row['optimizer_step_attempts'] == row['optimizer_steps'] == 100
    assert row['status'] == 'BUDGET_COMPLETE'
    with pytest.raises(ValueError):
        ledger.reserve_update('fixed')
    with pytest.raises(ValueError):
        ledger.admit_optimizer_step('fixed')


def test_main_panels_are_ordered_and_nonfinite_kl_is_technical(tmp_path, monkeypatch):
    """u020 cannot precede a registered u010, and NaN parent drift cannot silently pass."""
    from quadcopter_waypoint.landing_v2.support_ppo import support_guard
    ledger = isolated_ledger(tmp_path, monkeypatch)
    candidate_plan_fixture(ledger)
    guard.freeze_evaluation_plan(ledger.protocol)
    with pytest.raises(ValueError, match='order'):
        ledger.begin_panel('main_u020', {'commit':'test'})
    with pytest.raises(ValueError, match='finite'):
        support_guard({'parent_kl':float('nan')}, {'flight_samples':0,'flight_mean':'N/A'}, ledger.protocol)


def test_returned_training_batch_is_charged_before_terminal_diagnostic_failure(tmp_path, monkeypatch):
    """A duplicate-terminal diagnostic error must retain the N16 invocation and returned batch."""
    from quadcopter_waypoint.landing_v2.support_ppo import ParentProbe

    ledger = isolated_ledger(tmp_path, monkeypatch)
    ledger.start_training('fixed', {'commit': 'test'})
    ledger.reserve_update('fixed')
    torch.set_num_threads(1)
    agent, _ = guard.offline_agent(ledger.protocol, 'fixed', tmp_path/'agent', ParentProbe(ledger.protocol))
    agent.ledger = ledger
    agent.is_tensor_obses = True

    class DuplicateTerminalVecEnv:
        """Return one artificial N16 batch followed by intentionally invalid duplicate terminal rows."""

        returned_batches = 0

        def step(self, actions):
            """Complete the stock step with duplicate env ids to fail only post-return diagnostics."""
            self.returned_batches += 1
            return (torch.zeros(16, 39), torch.zeros(16), torch.ones(16, dtype=torch.bool),
                    {'episodes': [dict(env_id=0), dict(env_id=0)]})

    agent.vec_env = DuplicateTerminalVecEnv()
    try:
        with pytest.raises(ValueError, match='Duplicate env_id'):
            agent.env_step(torch.zeros(16, 4))
        row = ledger.read()['arms']['fixed']
        assert agent.vec_env.returned_batches == row['step_calls'] == 1
        assert row['actual_transitions'] == 16
        assert row['reserved_transitions'] == 1024
    finally:
        agent.writer.close()


@pytest.mark.parametrize('budget_status,expected_promotion', [('TECHNICAL_STOP', 'NO_GO_FOR_PROMOTION'),
                                                           ('ACTIVE', 'GO')])
def test_analyzer_actual_assignments_veto_technical_promotion(budget_status, expected_promotion):
    """Execute production decision AST only: qualified panels cannot promote after a technical stop."""
    import ast

    path = ROOT/'benchmarks/landing_v2/support_load_ppo_v1/analyze.py'
    tree = ast.parse(path.read_text())
    main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'main')
    assignments = {node.targets[0].id: node for node in main.body
                   if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)}
    promotion = next(keyword.value for keyword in assignments['summary'].value.keywords
                     if keyword.arg == 'promotion')
    decision = ast.Module(body=[assignments[name] for name in ('technical', 'promoted', 'outcome')]
                         + [ast.Assign(targets=[ast.Name(id='promotion', ctx=ast.Store())], value=promotion)],
                         type_ignores=[])
    ast.fix_missing_locations(decision)
    state = dict(budget={'status': budget_status}, confirmation={'qualified': True},
                 eligible=[{'qualified': True}], improvement=True)
    exec(compile(decision, str(path), 'exec'), state)
    assert state['promotion'] == expected_promotion
    assert state['promoted'] is (budget_status != 'TECHNICAL_STOP')
    assert state['outcome'] == ('TECHNICAL_STOP' if budget_status == 'TECHNICAL_STOP' else 'CANDIDATE_PROMOTED')
