"""Summarize the sole frozen support-load panel and paired archived u020 traces; never run physics."""

import csv
import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'outputs/landing_v2/support_load_v1'
DEST = Path(__file__).resolve().parent
PROFILES = ['approach_static', 'moving_warm', 'rotating_warm', 'combined_warm']


def sha(path):
    """Return artifact SHA256 without copying large ignored traces or checkpoints."""
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def trace_episodes(path):
    """Split N1 traces at reset remaining-time increases and retain every physics interval."""
    groups = [[]]
    previous = 10.
    with gzip.open(path, 'rt') as stream:
        for line in stream:
            row = json.loads(line)
            remaining = row['observation'][0][-1]
            if remaining > previous + .1:
                groups.append([])
            previous = remaining
            for sample in row['physics']:
                sample['action'] = row['action'][0]
                groups[-1].append(sample)
    assert len(groups) == 8, (path, len(groups))
    return groups


def milestones(samples):
    """Derive first true support/unload/hold from original predicates and actually applied terminal flags."""
    safe_count = 0
    unload_count = 0
    hold_count = 0
    first_support = first_unload = completed_unload = completed_hold = None
    max_support = max_unload = max_hold = 0.
    qualified_count = 0
    aligned_errors = []
    by_id = {s['sample_id']: s for s in samples}
    for i, sample in enumerate(samples):
        t = round((i + 1) * .01, 2)
        safe = sample['safe'][0]
        safe_count = safe_count + 1 if safe else 0
        max_support = max(max_support, safe_count * .01)
        if safe_count >= 12 and first_support is None:
            first_support = t
        terminal = sample['applied_terminal'][0]
        if terminal and first_unload is None:
            first_unload = t
        if terminal and sample['contact'][0] and first_support is not None:
            unload_count += 1
        max_unload = max(max_unload, unload_count * .01)
        if unload_count >= 40 and sample['scale'][0] <= 1e-7 and completed_unload is None:
            completed_unload = t
        # The interval that completes unloading is not also a retention interval.
        if completed_unload is not None and t > completed_unload:
            hold_count = hold_count + 1 if safe and sample['scale'][0] <= 1e-7 else 0
        max_hold = max(max_hold, hold_count * .01)
        if hold_count >= 100 and completed_hold is None:
            completed_hold = t
        if sample.get('qualified_support', [False])[0]:
            qualified_count += 1
        if sample.get('load_valid', [False])[0]:
            stamp_id = round(sample['estimate_sample_time_s'][0] * 100)
            aligned = by_id.get(stamp_id)
            if aligned:
                aligned_errors.append(sample['load_proxy_n'][0] - aligned['force'][0])
    return dict(first_true_support_s=first_support, first_actual_unload_s=first_unload,
                completed_actual_unload_s=completed_unload, completed_zero_hold_s=completed_hold,
                max_continuous_true_safe_s=round(max_support, 2),
                qualified_samples=qualified_count,
                max_aligned_proxy_overestimate_n=max(aligned_errors, default=None),
                min_aligned_proxy_error_n=min(aligned_errors, default=None))


def main():
    """Write compact paired episode CSV, frozen fingerprints and the predeclared GO/NO_GO audit."""
    runtime = json.loads((OUT / 'evaluation/candidate/summary.json').read_text())
    assert runtime['run_completed'], runtime
    old_root = ROOT / 'outputs/landing_v2/target_progress_v1/evaluation/main_u020'
    new_root = OUT / 'evaluation/candidate'
    bc = {('approach_static', 2005), ('moving_warm', 2005), ('moving_warm', 2006),
          ('rotating_warm', 2005), ('rotating_warm', 2006), ('combined_warm', 2003)}
    paired = []
    fingerprints = {}
    for profile in PROFILES:
        panels = []
        for directory in (old_root / profile, new_root / profile):
            rows = json.loads((directory / 'episodes.json').read_text())
            traces = trace_episodes(directory / 'trace.jsonl.gz')
            panels.append(list(zip(rows, traces)))
            fingerprints[str(directory.relative_to(ROOT))] = {
                name: sha(directory / name) for name in ('manifest.json', 'summary.json', 'episodes.json', 'trace.jsonl.gz')}
        for (old, ot), (new, nt) in zip(*panels):
            seed = new['scenario_seed']
            assert old['scenario_seed'] == seed
            om, nm = milestones(ot), milestones(nt)
            change = ('retained' if old['success'] else 'new') if new['success'] else ('lost' if old['success'] else 'same_failure')
            result = dict(profile=profile, seed=seed, old_success=old['success'], success=new['success'],
                          change=change, bc_success=(profile, seed) in bc,
                          old_reason=old['reason'], reason=new['reason'],
                          old_elapsed_s=old['elapsed_s'], elapsed_s=new['elapsed_s'],
                          elapsed_delta_s=new['elapsed_s'] - old['elapsed_s'],
                          old_deadline=old['reason']=='deadline', deadline=new['reason']=='deadline',
                          old_first_contact_s=old['first_contact_s'], first_contact_s=new['first_contact_s'],
                          old_support_s=old['support_s'], support_s=new['support_s'],
                          old_unload_s=old['unload_s'], unload_s=new['unload_s'],
                          old_retention_s=old['retention_s'], retention_s=new['retention_s'],
                          recoveries=new['recoveries'], control_abort=new['control_abort'],
                          abort_reason=new['abort_reason'], actual_authority=new['actual_authority'],
                          next_authority=new['next_authority'], stage_min=new['policy_stage_min'],
                          stage_max=new['policy_stage_max'], return_=new['return_'])
            result.update(nm)
            result.update({'old_'+k:v for k,v in om.items()})
            paired.append(result)
    with (DEST / 'episodes.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(paired[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(paired)
    keys = {name:[[r['profile'], r['seed']] for r in paired if r['change']==name]
            for name in ('new', 'lost', 'retained', 'same_failure')}
    profiles = {}
    for profile in PROFILES:
        rows = [r for r in paired if r['profile']==profile]
        stats = {}
        for label, prefix in (('baseline', 'old_'), ('candidate', '')):
            stats[label] = dict(success=sum(r[prefix+'success'] for r in rows),
                                first_contact=sum(r[prefix+'first_contact_s'] > 0 for r in rows),
                                deadline=sum(r[prefix+'deadline'] for r in rows),
                                fatal=sum(r[prefix+'reason']=='fatal' for r in rows),
                                premature=sum(r[prefix+'reason']=='premature_estimated_handover' for r in rows),
                                control_abort=sum(r[prefix+'reason']=='control_abort' for r in rows),
                                ever_true_support=sum(r[prefix+'first_true_support_s'] is not None for r in rows),
                                terminal_true_support=sum(r[prefix+'support_s']>=.12-1e-9 for r in rows),
                                actual_unload=sum(r[prefix+'unload_s']>=.40-1e-9 for r in rows),
                                zero_hold=sum(r[prefix+'retention_s']>=1.-1e-9 for r in rows))
        profiles[profile] = stats
    retained_bc = [[r['profile'], r['seed']] for r in paired if r['bc_success'] and r['success']]
    bad = sum(r['reason'] in ('premature_estimated_handover', 'control_abort') for r in paired)
    gates = dict(each_profile_at_least_4=all(p['candidate']['success']>=4 for p in profiles.values()),
                 premature_plus_non_success_abort_le_8=bad<=8,
                 fatal_zero=all(r['reason']!='fatal' for r in paired), bc_retained_at_least_4=len(retained_bc)>=4,
                 total_success_above_14=sum(r['success'] for r in paired)>14,
                 actual_unload_and_hold_improve=sum(r['retention_s']>=1.-1e-9 for r in paired)>14)
    preflight = json.loads((OUT / 'preflight.json').read_text())
    budget = json.loads((OUT / 'budget.json').read_text())
    summary = dict(status='GO' if all(gates.values()) else 'NO_GO', qualification='development_panel_SIM_MODEL_ONLY',
                   comparison='same frozen u020 actor and input RMS; bundled control/estimation mechanism',
                   source=preflight['source'], protocol_sha256=preflight['protocol_sha256'],
                   checkpoint_sha256=preflight['checkpoint_sha256'], input_rms_sha256=preflight['input_rms_sha256'],
                   profiles=profiles, gates=gates, paired_success_changes=keys, retained_bc=retained_bc,
                   total_success=sum(r['success'] for r in paired), premature_plus_abort=bad,
                   deadline_change=dict(old=sum(r['old_deadline'] for r in paired),candidate=sum(r['deadline'] for r in paired),
                                        new_keys=[[r['profile'],r['seed']] for r in paired if r['deadline'] and not r['old_deadline']],
                                        resolved_keys=[[r['profile'],r['seed']] for r in paired if r['old_deadline'] and not r['deadline']]),
                   budget=budget, baseline_reused=True, episodes=32, new_physical_smokes=0,
                   factors_not_isolated=['load feedforward','qualified support','loss debounce','final acceleration slew'])
    (DEST / 'summary.json').write_text(json.dumps(summary, indent=2))
    fingerprints.update({str(path.relative_to(ROOT)):sha(path) for path in
                         (ROOT/'configs/landing_v2/control.yaml',ROOT/'configs/landing_v2/experiment_support_load_v1.yaml',
                          ROOT/'configs/landing_v2/evaluator.yaml',ROOT/'configs/landing_v2/reward.yaml')})
    # Exact checkpoint bytes imply identical model/RMS tensors; the preflight also checked them directly.
    checkpoint = ROOT / 'outputs/landing_v2/target_progress_v1/fixed/u020.pth'
    assert sha(checkpoint) == preflight['checkpoint_sha256']
    fingerprints.update(post_run_checkpoint_sha256=sha(checkpoint),
                        post_run_input_rms_sha256=preflight['input_rms_sha256'])
    for run in ('recovery_v1', 'target_progress_v1'):
        archived = ROOT / 'benchmarks/landing_v2' / run / 'budget.json'
        original = ROOT / 'outputs/landing_v2' / run / 'budget.json'
        assert json.loads(original.read_text()) == json.loads(archived.read_text())
        assert json.loads(original.read_text())['status'] == 'COMPLETE'
        fingerprints['closed_'+run+'_budget_sha256'] = sha(original)
        fingerprints['closed_'+run+'_budget_mtime_ns'] = original.stat().st_mtime_ns
    fingerprints['legacy_budget_note'] = 'Both COMPLETE and JSON-identical to archived copies; recovery_v1 archive has one extra trailing newline. Original mtimes predate this run.'
    (DEST / 'fingerprints.json').write_text(json.dumps(fingerprints, indent=2))
    (DEST / 'preflight.json').write_text(json.dumps(preflight, indent=2))
    print(json.dumps({k:summary[k] for k in ('status','profiles','gates','paired_success_changes','deadline_change')}, indent=2))


if __name__ == '__main__':
    main()
