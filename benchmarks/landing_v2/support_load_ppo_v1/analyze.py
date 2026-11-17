"""Build bounded-experiment evidence from existing artifacts; never run physics or learning."""

import csv
import gzip
import hashlib
import json
from pathlib import Path
import statistics
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'outputs/landing_v2/support_load_ppo_v1'
DEST = Path(__file__).resolve().parent
PROFILES = ['approach_static', 'moving_warm', 'rotating_warm', 'combined_warm']
BASE = ROOT / 'outputs/landing_v2/support_load_v1/evaluation/candidate'


def read(path, default=None):
    """Load optional JSON evidence, returning default only when the artifact is absent."""
    return json.loads(path.read_text()) if path.exists() else default


def sha(path):
    """Hash an existing artifact without loading large checkpoint/trace files at once."""
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def traces(path):
    """Split N1 archived observations at reset; retain applied actions and physical samples."""
    groups, previous = [[]], 10.
    with gzip.open(path, 'rt') as stream:
        for line in stream:
            row = json.loads(line)
            remaining = row['observation'][0][-1]
            if remaining > previous + .1:
                groups.append([])
            previous = remaining
            for sample in row['physics']:
                groups[-1].append(dict(sample, action=row['action'][0]))
    return groups


def diagnostics(samples):
    """Derive SI/time diagnostics from actual evaluator timers and executed authority in a trace."""
    def first(predicate):
        """Return seconds from episode start for the first physical interval satisfying predicate."""
        return next((round((i + 1) * .01, 2) for i, s in enumerate(samples) if predicate(s)), None)

    result = dict(
        first_true_support_s=first(lambda s: s['true_support_s'][0] >= .12 - 1e-9),
        unload_start_s=first(lambda s: s['applied_terminal'][0]),
        unload_complete_s=first(lambda s: s['actual_unload_s'][0] >= .4 - 1e-9 and s['scale'][0] <= 1e-7),
        hold_complete_s=first(lambda s: s['zero_output_retention_s'][0] >= 1. - 1e-9),
        authority_handover_s=first(lambda s: not s['actual_authority'][0]),
        first_loading_s=first(lambda s: s['loading_mps2'][0] > 1e-7),
        peak_contact_force_n=max(s['force'][0] for s in samples),
        max_loading_mps2=max(s['loading_mps2'][0] for s in samples),
        max_applied_force_n=max(sum(x*x for x in s['applied_force_b_n'][0])**.5 for s in samples),
        qualified_support_interruptions=sum(a['qualified_support'][0] and not b['qualified_support'][0]
                                            for a, b in zip(samples, samples[1:])),
        real_safe_interruptions=sum(a['safe'][0] and not b['safe'][0] for a, b in zip(samples, samples[1:])),
    )
    for height in (.5, .3, .1):
        result[f'to_{height:g}m_s'] = first(lambda s: s['error'][0][2] <= height)
    initial = samples[0]['error'][0][2]
    for seconds in (2, 4):
        available = samples[:seconds * 100]
        flight = [s for s in available if s['actual_authority'][0]]
        result[f'height_at_{seconds}s_m'] = available[-1]['error'][0][2] if len(available) == seconds*100 else None
        result[f'height_progress_{seconds}s_m'] = initial - result[f'height_at_{seconds}s_m'] if result[f'height_at_{seconds}s_m'] is not None else None
        result[f'flight_z_action_mean_{seconds}s'] = statistics.mean(s['action'][2] for s in flight) if flight else None
        result[f'flight_stage_mean_{seconds}s'] = statistics.mean(s['stage'][0] for s in flight) if flight else None
        result[f'flight_descending_stage_joint_{seconds}s'] = statistics.mean(s['action'][2]*s['stage'][0] for s in flight) if flight else None
    return result


def collect(panel, directory, old_events=False):
    """Join per-seed terminal and trace evidence; label offline-adjusted historical rewards explicitly."""
    rows = []
    for profile in PROFILES:
        source = directory / profile
        episodes = read(source / 'episodes.json', [])
        if not episodes:
            continue
        groups = traces(source / 'trace.jsonl.gz')
        if len(groups) != len(episodes):
            raise ValueError(f'Trace/terminal count mismatch: {source}')
        for episode, samples in zip(episodes, groups):
            success_count = episode.get('success_event_count', int(episode['success']))
            current_failure_count = int(not episode['success'] and episode['reason'] != 'external_cut')
            failure_count = episode.get('failure_event_count', 0 if old_events else current_failure_count)
            # The archived support-load panel has no abort/fatal/premature; its five
            # deadlines had no terminal penalty. This is an offline event-only correction.
            adjusted = episode['return_'] - (30. if old_events and episode['reason'] == 'deadline' else 0.)
            row = dict(panel=panel, profile=profile, seed=episode['scenario_seed'],
                       success=episode['success'], reason=episode['reason'], elapsed_s=episode['elapsed_s'],
                       selection_T_s=episode['elapsed_s'] if episode['success'] else 10.,
                       return_recorded=episode['return_'], return_current_events=adjusted,
                       return_semantics='historical_recorded_and_offline_event_adjusted' if old_events else 'current_events',
                       success_event_count=success_count, failure_event_count=failure_count,
                       failure_event_count_current_semantics=current_failure_count,
                       first_contact_s=episode['first_contact_s'], support_s=episode['support_s'],
                       unload_s=episode['unload_s'], retention_s=episode['retention_s'],
                       first_contact_normal_mps=episode['first_contact_velocity_mps'][2],
                       first_contact_tangent_mps=sum(x*x for x in episode['first_contact_velocity_mps'][:2])**.5,
                       first_contact_angle_rad=episode['first_contact_angle_rad'],
                       recoveries=episode['recoveries'], control_abort=episode['control_abort'],
                       **diagnostics(samples))
            if not old_events:
                trace_success = sum(s.get('success_event',[False])[0] for s in samples)
                trace_failure = sum(s.get('failed_terminal_event',[False])[0] for s in samples)
                if (trace_success != success_count or trace_failure != failure_count
                        or success_count != int(episode['success']) or failure_count != current_failure_count):
                    raise ValueError(f'Terminal reward event mismatch: {panel}/{profile}/{episode["scenario_seed"]}')
                row['trace_reward_sum_error'] = abs(sum(s['reward'][0] for s in samples)-episode['return_'])
                if row['trace_reward_sum_error'] > .001:
                    raise ValueError(f'Trace/episode reward sum mismatch: {row}')
            rows.append(row)
    return rows


def panel_summary(rows, baseline):
    """Audit development gates and pair successes against the 27 frozen baseline successes."""
    successes = {(r['profile'], r['seed']) for r in rows if r['success']}
    original = {(r['profile'], r['seed']) for r in baseline if r['success']}
    failed = {(r['profile'], r['seed']) for r in baseline if not r['success']}
    bc = {('approach_static',2005), ('moving_warm',2005), ('moving_warm',2006),
          ('rotating_warm',2005), ('rotating_warm',2006), ('combined_warm',2003)}
    gates = dict(complete=len(rows)==32, success_at_least29=len(successes)>=29,
                 retained27=original <= successes, retained_bc6=bc <= successes,
                 fatal_zero=not any(r['reason']=='fatal' for r in rows),
                 premature_zero=not any(r['reason']=='premature_estimated_handover' for r in rows),
                 nonsuccess_abort_zero=not any(r['control_abort'] and not r['success'] for r in rows),
                 resolved_at_least2=len(successes & failed)>=2,
                 original_support_unload_hold=all(r['support_s'] >= .12-1e-9 and r['unload_s'] >= .4-1e-9
                                                 and r['retention_s'] >= 1.-1e-9 for r in rows if r['success']))
    return dict(episodes=len(rows), total_success=len(successes),
                success_by_profile={p:sum(r['success'] for r in rows if r['profile']==p) for p in PROFILES},
                reasons={k:sum(r['reason']==k for r in rows) for k in sorted({r['reason'] for r in rows})},
                retained=len(original & successes), resolved=len(failed & successes),
                lost_keys=sorted(original-successes), new_keys=sorted(successes-original),
                mean_T_s=statistics.mean(r['selection_T_s'] for r in rows) if rows else None,
                gates=gates, qualified=all(gates.values()),
                diagnostics_mean={k:statistics.mean(r[k] for r in rows if r.get(k) is not None)
                    for k in ('first_contact_s','first_true_support_s','unload_start_s','unload_complete_s',
                              'hold_complete_s','height_progress_2s_m','height_progress_4s_m',
                              'flight_z_action_mean_2s','flight_z_action_mean_4s','flight_stage_mean_2s',
                              'flight_stage_mean_4s','first_contact_normal_mps','first_contact_tangent_mps',
                              'first_contact_angle_rad','peak_contact_force_n','qualified_support_interruptions')
                    if any(r.get(k) is not None for r in rows)})


def write_csv(path, rows, fields=None):
    """Write reviewable aggregate rows, serializing nested diagnostics as compact JSON cells."""
    fields = fields or list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        for row in rows:
            writer.writerow({k:json.dumps(v,sort_keys=True) if isinstance(v,(dict,list)) else v for k,v in row.items()})


def main():
    """Write required bounded-run evidence, including skipped panels and technical interruptions."""
    baseline = collect('baseline27', BASE, old_events=True)
    all_rows = list(baseline)
    panels = {}
    evaluation = OUT / 'evaluation'
    for directory in sorted(evaluation.iterdir()) if evaluation.exists() else []:
        if directory.is_dir():
            rows = collect(directory.name, directory)
            all_rows.extend(rows)
            panels[directory.name] = panel_summary(rows, baseline)
            if directory.name.startswith('confirm_'):
                for key in ('gates','qualified','retained','resolved','lost_keys','new_keys'):
                    panels[directory.name].pop(key, None)
    updates = [json.loads(line) for line in (OUT/'fixed/updates.jsonl').read_text().splitlines()] if (OUT/'fixed/updates.jsonl').exists() else []
    terminal_path = OUT/'fixed/training_episodes.jsonl'
    terminals = [json.loads(line) for line in terminal_path.read_text().splitlines()] if terminal_path.exists() else []
    compact_updates = []
    for update in updates:
        natural = [r for r in terminals if r['update'] == update['epoch']]
        compact = {k:v for k,v in update.items() if k not in ('training_progress','launch_source')}
        compact['episode_reasons'] = {k:sum(r['reason']==k for r in natural) for k in sorted({r['reason'] for r in natural})}
        compact['success_event_count'] = sum(r.get('success_event_count',0) for r in natural)
        compact['failure_event_count'] = sum(r.get('failure_event_count',0) for r in natural)
        compact_updates.append(compact)
    write_csv(DEST/'episodes.csv', all_rows)
    write_csv(DEST/'updates.csv', compact_updates, None if compact_updates else ['epoch','guard','transitions'])
    budget = read(OUT/'budget.json', {})
    (DEST/'budget.json').write_text(json.dumps(budget,indent=2))
    initialization = read(OUT/'fixed/initialization.json', read(OUT/'preflight.json',{}))
    (DEST/'initialization.json').write_text(json.dumps(initialization,indent=2))
    validation = []
    for path in sorted((OUT/'validation').glob('*.xml')):
        suites = ET.parse(path).getroot()
        for suite in suites.iter('testsuite'):
            validation.append(dict(artifact=str(path.relative_to(ROOT)), **suite.attrib))
    (DEST/'validation.json').write_text(json.dumps(dict(runs=validation,physical_smoke_debug=0,
        overall_runs=sum('regression' in r['artifact'] for r in validation)),indent=2))
    fingerprints = read(OUT/'freeze.json', {})
    fingerprints['artifacts'] = {str(p.relative_to(ROOT)):sha(p) for p in sorted((OUT/'fixed').glob('u*.pth'))}
    fingerprints['legacy_budgets_unchanged'] = all(sha(ROOT/'outputs/landing_v2'/name/'budget.json')==row['sha256']
        for name,row in read(OUT/'legacy_budgets_before.json',{}).items())
    fingerprints['archive_actor_replay'] = read(OUT/'archive_actor_replay.json')
    fingerprints['physical_compatibility'] = read(OUT/'physical_compatibility.json')
    (DEST/'fingerprints.json').write_text(json.dumps(fingerprints,indent=2))
    confirmation = 'NOT_RUN'
    if all(name in panels for name in ('confirm_parent','confirm_candidate')):
        parent = [r for r in all_rows if r['panel']=='confirm_parent']
        candidate = [r for r in all_rows if r['panel']=='confirm_candidate']
        pk = {(r['profile'],r['seed']) for r in parent if r['success']}
        ck = {(r['profile'],r['seed']) for r in candidate if r['success']}
        safe = not any(r['reason'] in ('fatal','premature_estimated_handover') or r['control_abort'] for r in candidate)
        profile_gate = all(sum(r['success'] for r in candidate if r['profile']==p) >=
                           sum(r['success'] for r in parent if r['profile']==p) for p in PROFILES)
        confirmation = dict(qualified=len(parent)==len(candidate)==32 and len(ck)>=len(pk) and profile_gate and safe,
                            new_keys=sorted(ck-pk), lost_keys=sorted(pk-ck), retained_keys=sorted(pk & ck),
                            total_no_regression=len(ck)>=len(pk), profile_no_regression=profile_gate, safety=safe)
    reference = panel_summary(baseline,baseline)
    reference.pop('gates')
    reference.pop('qualified')
    eligible = [p for name,p in panels.items() if name.startswith('main_') and p.get('qualified')]
    improvement = any(p['total_success'] > 27 or (p['total_success']==27 and p.get('retained')==27
                      and p['mean_T_s'] < reference['mean_T_s']) for name,p in panels.items() if name.startswith('main_'))
    technical = budget.get('status') == 'TECHNICAL_STOP'
    promoted = not technical and isinstance(confirmation,dict) and confirmation['qualified'] and bool(eligible)
    outcome = ('TECHNICAL_STOP' if technical else 'CANDIDATE_PROMOTED' if promoted else
               'DEVELOPMENT_IMPROVEMENT_ONLY' if improvement else 'NO_IMPROVEMENT')
    summary = dict(status=outcome, promotion='GO' if promoted else 'NO_GO_FOR_PROMOTION' if eligible else 'NO_GO',
                   baseline=reference, panels=panels,
                   training=dict(completed_updates=len(updates), last=compact_updates[-1] if compact_updates else None,
                       terminal_episodes=len(terminals),
                       episode_reasons={k:sum(r['reason']==k for r in terminals) for k in sorted({r['reason'] for r in terminals})},
                       success_event_count=sum(r.get('success_event_count',0) for r in terminals),
                       failure_event_count=sum(r.get('failure_event_count',0) for r in terminals)),
                   budget=budget, freeze=fingerprints, evaluation_plan=read(OUT/'evaluation_plan.json'),
                   paired_confirmation=confirmation, qualification='development_experiment_SIM_MODEL_ONLY',
                   factors_not_isolated=['entire PPO fine-tuning scheme','H64','reward terminal event correction'])
    (DEST/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(dict(panels=panels, completed_updates=len(updates)),indent=2))


if __name__ == '__main__':
    main()
