"""Analyze immutable independent critic controls; no model imports or updates."""
from __future__ import annotations
import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import re
import sys
import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from diagnostics.run_delay_critic_controls import read_json, sha, write_json, scores, evaluate_predictions


def write_csv(path, rows):
    with Path(path).open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=sorted({k for r in rows for k in r}))
        writer.writeheader(); writer.writerows(rows)


def _number(value):
    return isinstance(value, (int, float, np.number)) and not isinstance(value, bool) and math.isfinite(float(value))


def paired_interval(cells, metric, *, seed=20261209, expected_seeds=None, expected_scenes=None):
    """Exploratory crossed bootstrap, preserving scene and seed dependence."""
    seeds = sorted(expected_seeds if expected_seeds is not None else {r['seed'] for r in cells})
    scenes = sorted(expected_scenes if expected_scenes is not None else {r['scenario_index'] for r in cells})
    indexed = {}
    for row in cells:
        key = row['seed'], row['scenario_index']
        if key in indexed:
            raise ValueError('duplicate paired seed/scene cell')
        indexed[key] = row
    if not seeds or not scenes or set(indexed) != {(se, sc) for se in seeds for sc in scenes}:
        raise ValueError('missing or unexpected paired seed/scene cell')
    # Missing Spearman is undefined, never zero. Keep the same scene support for
    # every seed so crossed resampling does not silently reweight missing cells.
    retained = [sc for sc in scenes if all(_number(indexed[se, sc].get(metric)) for se in seeds)]
    result = dict(value=None, ci95_exploratory=None, paired_experiment_seeds=len(seeds),
                  heldout_source_scenes=len(retained), planned_source_scenes=len(scenes),
                  excluded_scenes_unavailable_metric=[sc for sc in scenes if sc not in retained],
                  paired_cell_count=len(cells), valid_metric_cells=sum(_number(r.get(metric)) for r in cells),
                  method='crossed resampling of paired minibatch seeds and source scenes; same-state valid pairs averaged within scene',
                  limitation='only three seed schedules and three source scenes, conditional original fading; not three independent training runs')
    if not retained:
        result['ci_unavailable_reason'] = 'no source scene has a finite paired effect for every seed'
        return result
    values = np.asarray([[indexed[se, sc][metric] for sc in retained] for se in seeds], dtype=float)
    result['value'] = float(values.mean())
    if len(seeds) < 2 or len(retained) < 2:
        result['ci_unavailable_reason'] = 'fewer than two retained seeds or source scenes'
        return result
    rng = np.random.default_rng(seed)
    sampled = values[rng.integers(len(seeds), size=(4000, len(seeds), 1)), rng.integers(len(retained), size=(4000, 1, len(retained)))].mean(axis=(1, 2))
    result['ci95_exploratory'] = np.quantile(sampled, [.025, .975]).tolist()
    return result


def paired_snapshot_effect(first, second, scene, metric):
    def index(rows):
        result = {}
        for row in rows:
            if row['scenario_index'] != scene:
                continue
            if row['snapshot_id'] in result:
                raise ValueError('duplicate snapshot in paired comparison')
            result[row['snapshot_id']] = row
        return result
    a, b = index(first), index(second)
    if set(a) != set(b) or len(a) != 4:
        raise ValueError('paired comparison needs identical four source snapshots')
    valid = [key for key in sorted(a) if _number(a[key].get(metric)) and _number(b[key].get(metric))]
    return dict(value=float(np.mean([a[k][metric]-b[k][metric] for k in valid])) if valid else None,
                planned_snapshot_pairs=4, valid_snapshot_pairs=len(valid),
                excluded_snapshot_ids=[k for k in sorted(a) if k not in valid])


def common_objective_cells(first, second, scenes, *, group, seed, condition, baseline):
    a = first['validation_common_original_objective']['snapshots']
    b = second['validation_common_original_objective']['snapshots']
    cells = []
    for scene in scenes:
        cell = dict(group=group,condition=condition,baseline=baseline,seed=seed,scenario_index=scene,
                    evaluation_objective='original_group_fixed_objective')
        for metric in ('spearman','top1_correct','selection_regret'):
            effect = paired_snapshot_effect(a,b,scene,metric)
            cell['delta_'+metric] = effect['value']
            cell[metric+'_valid_pairs'] = effect['valid_snapshot_pairs']
            cell[metric+'_excluded_snapshot_ids'] = '|'.join(effect['excluded_snapshot_ids'])
        cells.append(cell)
    return cells


def _argument(command, option):
    if not isinstance(command, list) or command.count(option) != 1:
        raise ValueError('missing/ambiguous execution command argument: '+option)
    index = command.index(option)
    if index+1 == len(command):
        raise ValueError('missing execution command value: '+option)
    return command[index+1]


def execution_gate(job_dir, output, plan, group, seed, condition, result):
    evidence = job_dir / 'execution_evidence'
    process_path, stderr_path = evidence/'process_result.json', evidence/'stderr.log'
    process = read_json(process_path)
    if process.get('exit_code') != 0 or process.get('unsigned_exit_code', 0) != 0 or any(process.get(k) for k in ('timed_out','timeout','terminated')):
        raise ValueError('control child did not exit cleanly: '+str(job_dir))
    stderr = stderr_path.read_text(encoding='utf-8', errors='replace')
    if re.search(r'Fatal Python error|Windows fatal exception|Windows access violation|0xc0000005|EXCEPTION_ACCESS_VIOLATION', stderr, re.I):
        raise ValueError('fatal evidence in control stderr: '+str(job_dir))
    proofs = [p for p in (job_dir/'runtime_proof.json', evidence/'runtime_proof.json') if p.is_file()]
    if len(proofs) != 1:
        raise ValueError('requires exactly one unambiguous runtime proof: '+str(job_dir))
    proof = read_json(proofs[0])
    runtime = plan['execution_runtime']
    if (proof.get('torch_version') != '2.13.0+cpu' or proof.get('cuda_compiled') is not False or
        proof.get('torch_version_cuda', 'missing') is not None or
        Path(proof['path']).resolve() != Path(runtime['path']).resolve() or
        not Path(proof['torch_file']).resolve().is_relative_to(Path(runtime['path']).resolve()) or
        proof.get('selected_package_sha256') != runtime['selected_package_sha256'] or
        result.get('torch_version') != '2.13.0+cpu' or result.get('cpu_only') is not True):
        raise ValueError('isolated CPU runtime proof mismatch: '+str(job_dir))
    for command in (process.get('command'), proof.get('program')):
        for option, expected in (('--group',group),('--seed',str(seed)),('--condition',condition),('--phase','job')):
            if str(_argument(command,option)) != expected:
                raise ValueError('execution identity mismatch: '+option)
        if Path(_argument(command,'--output-dir')).resolve() != output.resolve():
            raise ValueError('execution output-directory mismatch')
    debug_path = evidence/'debug_events.jsonl'
    if debug_path.is_file():
        for line in debug_path.read_text(encoding='utf-8').splitlines():
            event = json.loads(line)
            exception = event.get('exception') or {}
            if any(str(exception.get(key,'')).lower() in ('0xc0000005','3221225477') for key in ('code','code_hex','exception_code')):
                raise ValueError('native AV in control debugger evidence')
    return {str(p):sha(p) for p in (process_path,stderr_path,*proofs,*([debug_path] if debug_path.is_file() else []))}


def validate_result(output, plan, gp, group, seed, condition, result):
    if (result.get('group') != group or result.get('seed') != seed or result.get('condition') != condition or
        result.get('status') != 'COMPLETED' or result.get('optimizer_steps') != plan['steps'] or
        result.get('plan_sha256') != sha(output/'plan.json')):
        raise ValueError('incomplete or incompatible control identity')
    if (result.get('source_checkpoint_unchanged') is not True or result.get('actor_updates') != 0 or
        result.get('routing_updates') != 0 or result.get('production_state_loaded_for_resume') is not False or
        result.get('data_sha256') != {s:gp[s]['sha256'] for s in ('train','validation')} or
        result.get('schedule_sha256') != gp['schedules'][str(seed)]['sha256']):
        raise ValueError('control protection/data/schedule mismatch')
    expected = {(r['snapshot_id'],r['candidate_id']):r for r in gp['first_rows']['validation']}
    if len(expected) != 60 or len({k[0] for k in expected}) != 12:
        raise ValueError('requires complete held-out twelve-state/five-action design')
    candidate_ids = {'actor','random_1','random_2','random_3','random_4'}
    for snapshot in {k[0] for k in expected}:
        if {k[1] for k in expected if k[0]==snapshot} != candidate_ids:
            raise ValueError('invalid candidate identities in control plan')
    observation_steps = [r['step'] for r in result['observations']]
    if observation_steps != list(range(0,plan['steps']+1,200)):
        raise ValueError('missing/duplicate/out-of-order control observations')
    predictions = {}
    for row in result['validation_predictions']:
        key = row['step'],row['snapshot_id'],row['candidate_id']
        identity = row['snapshot_id'],row['candidate_id']
        if (key in predictions or row['step'] not in observation_steps or identity not in expected or
            row['scenario_index'] != expected[identity]['scenario_index'] or
            any(not _number(row.get(k)) for k in ('predicted_q1','return_own','return_common'))):
            raise ValueError('invalid/duplicate control prediction')
        predictions[key] = row
    if set(predictions) != {(step,*identity) for step in observation_steps for identity in expected}:
        raise ValueError('missing full control prediction grid, including final step')
    for observation in result['observations']:
        for name in ('validation','validation_common_original_objective','train'):
            snapshots = observation[name]['snapshots']
            expected_rows = gp['first_rows']['train' if name=='train' else 'validation']
            expected_states = {r['snapshot_id']:r['scenario_index'] for r in expected_rows}
            if (len(snapshots)!=12 or {r['snapshot_id'] for r in snapshots}!=set(expected_states) or
                any(r['scenario_index']!=expected_states[r['snapshot_id']] for r in snapshots)):
                raise ValueError('incomplete snapshot metric grid')
            for row in snapshots:
                if (not _number(row.get('selection_regret')) or row['selection_regret'] < 0 or
                    row.get('top1_correct') not in (0,1) or
                    (row.get('spearman') is not None and (not _number(row['spearman']) or abs(row['spearman']) > 1+1e-10))):
                    raise ValueError('invalid snapshot metric')
    return execution_gate(output/'critics'/f'{group}_{seed}_{condition}', output, plan, group, seed, condition, result)


def select_outcome(lookup, group, snapshot, selected, seed, condition):
    actual = lookup[group,snapshot,selected['candidate_id']]
    return dict(group=group,seed=seed,condition=condition,snapshot_id=snapshot,scenario_index=selected['scenario_index'],
                selected_candidate=selected['candidate_id'],complete_ee_bit_per_j=actual['complete_ee_mbit_per_j']*1e6,
                B_mbit=actual['episode_B_mbit'],energy_j=actual['episode_energy_j'],dvp=actual['dvp'],
                V=actual['system_violated_packets'],N=actual['system_eligible_packets'],fov_quality=actual['fov_quality'],
                original_group_full_reward=actual['prefix_reward']+actual['reward_sum'])


def analyze(output):
    output = Path(output).resolve()
    plan = read_json(output / 'plan.json')
    if (set(plan['groups'])!={'A','D'} or len(plan['seeds'])!=3 or len(set(plan['seeds']))!=3 or
        set(plan['conditions'])!={'td_fixed','td_mu_sequence','td_global_scale','mc_fixed','mc_episode_ratio','mc_count_surplus'} or
        len(plan['conditions'])!=6 or plan['steps']!=4000):
        raise ValueError('requires the frozen 2-group/3-seed/6-condition 4000-update design')
    inputs = {str(output/'plan.json'):sha(output/'plan.json')}
    runtime = plan.get('execution_runtime', {})
    if runtime.get('torch_version') != '2.13.0+cpu' or not runtime.get('selected_package_sha256'):
        raise ValueError('requires the frozen isolated CPU execution plan')
    for path,digest in runtime['selected_package_sha256'].items():
        if sha(path) != digest:
            raise ValueError('CPU runtime package changed')
        inputs[str(path)] = digest
    for path,digest in plan['source_inputs'].items():
        if sha(path) != digest:
            raise ValueError('frozen formal input changed')
        inputs[str(path)] = digest
    for mapping in (plan['implementation_sha256'],plan['source_model_hashes']):
        for path,digest in mapping.items():
            if sha(path)!=digest:
                raise ValueError('frozen implementation or original checkpoint changed')
            inputs[str(path)] = digest
    rows, curves, predictions, controls = [], [], [], {}
    all_results = {}
    for group, gp in plan['groups'].items():
        controls[group] = {}
        results = {}
        for split in ('train','validation'):
            if sha(gp[split]['path']) != gp[split]['sha256']:
                raise ValueError('control cache changed')
            inputs[gp[split]['path']] = gp[split]['sha256']
        for name,digest in gp['checkpoint_sha256'].items():
            path = Path(gp['checkpoint'])/name
            if sha(path) != digest:
                raise ValueError('original checkpoint changed')
            inputs[str(path)] = digest
        for seed in plan['seeds']:
            schedule = gp['schedules'][str(seed)]
            if sha(schedule['path']) != schedule['sha256']:
                raise ValueError('paired minibatch schedule changed')
            inputs[schedule['path']] = schedule['sha256']
            for condition in plan['conditions']:
                path = output / 'critics' / f'{group}_{seed}_{condition}' / 'result.json'
                r = read_json(path)
                inputs.update(validate_result(output,plan,gp,group,seed,condition,r))
                inputs[str(path)] = sha(path)
                results[(seed, condition)] = r
                all_results[group,seed,condition] = r
                final = r['observations'][-1]
                rows.append(dict(group=group, seed=seed, condition=condition, mu=final['mu'], steps=final['step'],
                                 **{k: final['validation'][k] for k in ('mean_spearman', 'top1_accuracy', 'mean_regret', 'conditional_mc_mae', 'conditional_mc_rmse')},
                                 common_regret=final['validation_common_original_objective']['mean_regret'],
                                  common_spearman=final['validation_common_original_objective']['mean_spearman'],
                                  common_top1=final['validation_common_original_objective']['top1_accuracy'],
                                  own_objective=condition if condition in ('mc_episode_ratio','mc_count_surplus') else 'original_group_objective',
                                 train_spearman=final['train']['mean_spearman'], train_top1=final['train']['top1_accuracy'],
                                 train_conditional_mc_mae=final['train']['conditional_mc_mae'],
                                 recent_physical_target_mse=final['recent_physical_target_mse'],
                                 recent_physical_abs_td_error=final['recent_physical_abs_td_error']))
                for observation in r['observations']:
                    curves.append(dict(group=group, seed=seed, condition=condition, step=observation['step'], mu=observation['mu'],
                                       **{k: observation['validation'][k] for k in ('mean_spearman', 'top1_accuracy', 'mean_regret', 'conditional_mc_mae', 'conditional_mc_rmse')},
                                       common_spearman=observation['validation_common_original_objective']['mean_spearman'],
                                       common_regret=observation['validation_common_original_objective']['mean_regret'],
                                       common_conditional_mc_mae=observation['validation_common_original_objective']['conditional_mc_mae'],
                                       recent_physical_target_mse=observation['recent_physical_target_mse'],
                                       recent_physical_abs_td_error=observation['recent_physical_abs_td_error']))
                predictions.extend(dict(group=group, seed=seed, condition=condition, **p) for p in r['validation_predictions'])
        for condition in plan['conditions']:
            subset = [r for r in rows if r['group'] == group and r['condition'] == condition]
            controls[group][condition] = dict(per_seed=subset, own_objective_descriptive=True,
                means={k: float(np.mean([r[k] for r in subset if _number(r.get(k))])) if any(_number(r.get(k)) for r in subset) else None
                       for k in ('mean_spearman','top1_accuracy','mean_regret','conditional_mc_mae','conditional_mc_rmse','train_conditional_mc_mae','common_regret','common_spearman','common_top1')})
        # Physical initial functions must agree even for global reward rescaling.
        initial = [p for p in predictions if p['group'] == group and p['step'] == 0]
        baseline = {(p['seed'], p['snapshot_id'], p['candidate_id']): p['predicted_q1'] for p in initial if p['condition'] == 'td_fixed'}
        difference = max(abs(p['predicted_q1'] - baseline[p['seed'], p['snapshot_id'], p['candidate_id']]) for p in initial)
        tolerance = .001 + 1e-6 * max(abs(v) for v in baseline.values())
        if difference > tolerance:
            raise ValueError('initial physical critic functions are not paired')
        controls[group]['initial_physical_q_equivalence'] = dict(max_abs_difference=difference, tolerance=tolerance, passed=True)
    paired, comparisons = [], {}
    contrasts = [('td_mu_sequence', 'td_fixed'), ('td_global_scale', 'td_fixed'),
                 ('mc_episode_ratio', 'mc_fixed'), ('mc_count_surplus', 'mc_fixed'), ('mc_fixed', 'td_fixed')]
    for group in plan['groups']:
        comparisons[group] = {}
        for condition, baseline_condition in contrasts:
            cells = []
            for seed in plan['seeds']:
                # Every main contrast uses one common original group objective.
                # H1's own-objective task difficulty is descriptive, not a reward
                # difference that can be subtracted from a different objective.
                ca = all_results[group,seed,condition]['observations'][-1]
                cb = all_results[group,seed,baseline_condition]['observations'][-1]
                cells.extend(common_objective_cells(ca,cb,plan['validation_scenes'],group=group,seed=seed,
                                                    condition=condition,baseline=baseline_condition))
            paired.extend(cells)
            comparison = {metric:paired_interval(cells,metric,expected_seeds=plan['seeds'],expected_scenes=plan['validation_scenes']) for metric in ('delta_spearman','delta_top1_correct','delta_selection_regret')}
            comparison.update(evaluation_objective='original_group_fixed_objective',
                              learned_objective_differs=condition in ('mc_episode_ratio','mc_count_surplus'),
                              own_objective_regret_subtracted=False)
            comparisons[group][condition+'_minus_'+baseline_condition] = comparison
    preference_rows = []
    for group, gp in plan['groups'].items():
        for split in ('train', 'validation'):
            with np.load(gp[split]['path'], allow_pickle=False) as z:
                data = {k: z[k] for k in z.files}
            fr = gp['first_rows'][split]
            ids = np.asarray([r['index'] for r in fr])
            labels = {c: scores(data, gp['reference']['mu_delay'], c, tails=True)[ids] for c in ('mc_fixed', 'mc_episode_ratio', 'mc_count_surplus')}
            for snapshot in sorted({r['snapshot_id'] for r in fr}):
                ix = [i for i, r in enumerate(fr) if r['snapshot_id'] == snapshot]
                original = labels['mc_fixed'][ix]
                for c, label in labels.items():
                    best = int(np.argmax(label[ix])); basebest = int(np.argmax(original))
                    preference_rows.append(dict(group=group, split=split, snapshot_id=snapshot, condition=c,
                                                scenario_index=fr[ix[0]]['scenario_index'],
                                                best_candidate=fr[ix[best]]['candidate_id'], original_best_candidate=fr[ix[basebest]]['candidate_id'],
                                                best_changes=bool(label[ix[basebest]] < label[ix[best]]),
                                                original_objective_regret_of_alternative_best=float(original[basebest] - original[best])))
    formal_candidates = [json.loads(line) for line in (Path(plan['formal']) / 'candidate_results.jsonl').read_text(encoding='utf-8').splitlines()]
    lookup = {(r['group'],r['snapshot_id'],r['candidate_id']):r for r in formal_candidates}
    if len(lookup) != len(formal_candidates) or len(formal_candidates) != 240 or any(r.get('snapshot_replay_verified') is not True for r in formal_candidates):
        raise ValueError('invalid formal candidate cohort for selector')
    selected_outcomes = []
    for group in plan['groups']:
        for seed in plan['seeds']:
            for condition in plan['conditions']:
                selected = [p for p in predictions if p['group'] == group and p['seed'] == seed and p['condition'] == condition and p['step'] == plan['steps']]
                for snapshot in sorted({p['snapshot_id'] for p in selected}):
                    by_snapshot = [p for p in selected if p['snapshot_id'] == snapshot]
                    best = max(by_snapshot, key=lambda p: p['predicted_q1'])
                    selected_outcomes.append(select_outcome(lookup,group,snapshot,best,seed,condition))
            first_rows = plan['groups'][group]['first_rows']['validation']
            for snapshot in sorted({r['snapshot_id'] for r in first_rows}):
                candidates = [r for r in first_rows if r['snapshot_id']==snapshot]
                actor = next(r for r in candidates if r['candidate_id']=='actor')
                original_q1 = max(candidates,key=lambda r:r['original_q1'])
                selected_outcomes.append(select_outcome(lookup,group,snapshot,actor,seed,'always_actor'))
                selected_outcomes.append(select_outcome(lookup,group,snapshot,original_q1,seed,'original_Q1_step0'))
    selector_comparisons = {}
    selector_paired = []
    for group in plan['groups']:
        selector_comparisons[group] = {}
        selector_contrasts = contrasts + [(c,b) for c in plan['conditions'] for b in ('always_actor','original_Q1_step0')]
        for condition, baseline_condition in selector_contrasts:
            cells = []
            for seed in plan['seeds']:
                for scene in plan['validation_scenes']:
                    first = [r for r in selected_outcomes if r['group'] == group and r['condition'] == condition and r['seed'] == seed and r['scenario_index'] == scene]
                    second = [r for r in selected_outcomes if r['group'] == group and r['condition'] == baseline_condition and r['seed'] == seed and r['scenario_index'] == scene]
                    if len(first)!=4 or len(second)!=4 or {r['snapshot_id'] for r in first}!={r['snapshot_id'] for r in second}:
                        raise ValueError('incomplete or mismatched selector source snapshots')
                    cell = dict(group=group, seed=seed, scenario_index=scene, condition=condition, baseline=baseline_condition)
                    for key in ('complete_ee_bit_per_j','B_mbit','energy_j','dvp','V','N','fov_quality','original_group_full_reward'):
                        cell['delta_' + key] = float(np.mean([r[key] for r in first]) - np.mean([r[key] for r in second]))
                    cells.append(cell)
            selector_paired.extend(cells)
            selector_comparisons[group][condition+'_minus_'+baseline_condition] = {metric:paired_interval(cells,metric,expected_seeds=plan['seeds'],expected_scenes=plan['validation_scenes']) for metric in ('delta_complete_ee_bit_per_j','delta_dvp','delta_original_group_full_reward')}
    summary = dict(schema='delay-critic-controls-analysis-v2',status='COMPLETE',jobs=len(rows),controls=controls,
                    analysis_implementation_sha256={str(Path(__file__).resolve()):sha(__file__)},
                   comparisons=comparisons, objective_preference_changes={}, protection=dict(actor_updates=0, routing_updates=0, source_checkpoints_unchanged=True),
                   finite_candidate_selector=selector_comparisons,
                    eligibility=dict(expected_jobs=36,verified_external_exit_zero_jobs=len(rows),runtime='2.13.0+cpu',
                                     fatal_stderr_or_recorded_av_detected=False,
                                     jobs_with_debugger_event_files=sum(Path(p).name=='debug_events.jsonl' for p in inputs)),
                    main_contrast_objective='common original fixed objective separately within each group; not Test1 common A200-after',
                    selector_scope='Four independently selected first-action branches on original actor source states; not a sequential four-decision policy, actor retraining, or a new-controller full-episode evaluation.',
                    selector_baselines=['always_actor','original_Q1_step0'],
                   limitations=['One training seed in source policies, three independent paired minibatch schedules only.',
                                'Three held-out source scenes; conditional path returns from original shared fading, not exact expectation Q.',
                                 'H1 changes the learned mathematical objective; main paired contrasts use the same original group objective. Own-objective errors are descriptive and not subtracted across objectives.',
                                'Cumulative V/N absent from original observation, so ratio MC is observation-function fitting, not proof of Markov sufficiency.',
                                'TD uses frozen online-actor continuation with no smoothing and reset matching target critics, not original actor-updating TD3.',
                                'MC-vs-TD changes estimator, so its difference cannot be attributed to delay inconsistency.',
                                'Global scaling changes all reward components and output coordinates; delay-only weighting is not called normalization.',
                                 'Selected-candidate EE/DVP uses full episode prefix+tail outcomes of already executed first-action branches, not tail EE. The four branches are not concatenated into a new policy.',
                                 'original_group_full_reward uses that group checkpoint own-used reference and router, not Test1 common A200-after. Absolute rewards across A and D are not comparable.',
                                 'always_actor and original_Q1_step0 are deterministic baselines repeated across paired optimizer seeds for matching; repetition adds no independent physical rollout.'])
    for group in plan['groups']:
        summary['objective_preference_changes'][group] = {}
        for c in ('mc_episode_ratio', 'mc_count_surplus'):
            subset = [r for r in preference_rows if r['group'] == group and r['condition'] == c]
            summary['objective_preference_changes'][group][c] = dict(changed=sum(r['best_changes'] for r in subset), snapshots=len(subset),
                                                                       split_counts={s: sum(r['best_changes'] for r in subset if r['split'] == s) for s in ('train', 'validation')})
    write_csv(output / 'critic_per_seed_results.csv', rows)
    write_csv(output / 'critic_learning_curves.csv', curves)
    write_csv(output / 'critic_validation_predictions.csv', predictions)
    write_csv(output / 'paired_seed_scene_differences.csv', paired)
    write_csv(output / 'objective_candidate_preferences.csv', preference_rows)
    write_csv(output / 'finite_candidate_selected_outcomes.csv', selected_outcomes)
    write_csv(output / 'finite_candidate_paired_outcome_differences.csv', selector_paired)
    if len(rows)!=36 or any(sha(p)!=digest for p,digest in inputs.items()):
        raise ValueError('incomplete control matrix or input changed during analysis')
    summary['inputs_sha256'] = inputs
    write_json(output / 'analysis_summary.json', summary)
    make_figures(output, rows, curves, predictions, plan)
    return summary


def make_figures(output, rows, curves, predictions, plan):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = dict(td_fixed='#2878b5', td_mu_sequence='#d9534f', td_global_scale='#28a745',
                  mc_fixed='#7057ad', mc_episode_ratio='#e69f00', mc_count_surplus='#4d9b9b')
    directory = output / 'figures'; directory.mkdir(exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(16, 8), constrained_layout=True)
    metrics = [('common_spearman','Held-out within-state Spearman'),('common_regret','Held-out selection regret (original-group reward)'),('common_conditional_mc_mae','Held-out conditional-path return MAE')]
    for i, group in enumerate(plan['groups']):
        for j, (metric, title) in enumerate(metrics):
            ax = axes[i, j]
            for condition in ('td_fixed','td_mu_sequence','td_global_scale','mc_fixed'):
                subset = [r for r in curves if r['group'] == group and r['condition'] == condition]
                steps = sorted({r['step'] for r in subset})
                points = np.array([[next(r[metric] for r in subset if r['seed']==seed and r['step']==step) for step in steps] for seed in plan['seeds']],dtype=float)
                defined = np.isfinite(points).all(axis=0)
                center, low, high = (np.full(len(steps),np.nan) for _ in range(3))
                center[defined] = points[:,defined].mean(axis=0)
                low[defined], high[defined] = points[:,defined].min(axis=0), points[:,defined].max(axis=0)
                ax.plot(steps,center,label=condition,color=colors[condition])
                ax.fill_between(steps,low,high,color=colors[condition],alpha=.10)
            ax.set_title(group + ': ' + title); ax.set_xlabel('Independent critic updates'); ax.grid(alpha=.2)
            if j == 0: ax.legend(fontsize=7)
            if j == 2: ax.set_yscale('log')
    fig.suptitle('Fixed-original-objective evaluation: 3 paired minibatch seeds; bands=min/max, not CI\nH2 moving-mu own metrics and H1 own-objective errors are separate CSV diagnostics',fontsize=12)
    fig.savefig(directory / '01_heldout_critic_learning.png', dpi=160); fig.savefig(directory / '01_heldout_critic_learning.svg'); plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(14, 8), constrained_layout=True)
    for i, group in enumerate(plan['groups']):
        conditions = plan['conditions']
        for j, metric in enumerate(('common_spearman','common_top1')):
            ax = axes[i, j]
            for seed_index, seed in enumerate(plan['seeds']):
                vals = [next(r[metric] for r in rows if r['group'] == group and r['seed'] == seed and r['condition'] == c) for c in conditions]
                ax.plot(np.arange(len(conditions)), vals, 'o-', alpha=.8, label=str(seed))
            ax.set_xticks(np.arange(len(conditions)), conditions, rotation=25, ha='right', fontsize=8)
            ax.set_title(f'{group}: {metric}, each paired seed'); ax.grid(alpha=.2)
            if j == 1: ax.legend(fontsize=8)
    fig.suptitle('Held-out common original-group objective for all six conditions; checkpoints never updated')
    fig.savefig(directory / '02_per_seed_critic_ranking.png', dpi=160); fig.savefig(directory / '02_per_seed_critic_ranking.svg'); plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args(argv)
    summary = analyze(args.directory)
    print(json.dumps(dict(status=summary['status'], jobs=summary['jobs'], objective_preference_changes=summary['objective_preference_changes'])))


if __name__ == '__main__':
    main()
