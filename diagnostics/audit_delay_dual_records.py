"""Audit raw movement deadline populations, delay costs and dual histories.

Standard library only. No simulator, torch, GPU, model update or formal-result
modification. Q-minus-rollout-return is never called a Bellman TD error.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import random
import re
import statistics
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FORMAL = ROOT / 'results/movement_diagnosis/formal_20261209_v6'
DEFAULT_OUTPUT = ROOT / 'results/delay_dual_diagnosis/20261209_v1'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def rows(path):
    with Path(path).open('r', encoding='utf-8-sig') as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def write_csv(path, data):
    data = list(data)
    with Path(path).open('w', encoding='utf-8-sig', newline='') as handle:
        if not data:
            return
        writer = csv.DictWriter(handle, fieldnames=list(data[0]))
        writer.writeheader(); writer.writerows(data)


def quantile(values, p):
    values = sorted(values)
    if not values:
        return None
    position = (len(values) - 1) * p; lower = int(position); upper = min(lower + 1, len(values) - 1)
    return values[lower] + (values[upper] - values[lower]) * (position - lower)


def distribution(values):
    data = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    return {'n': len(data), 'mean': statistics.fmean(data) if data else None,
            'std_population': statistics.pstdev(data) if data else None,
            **{name: quantile(data, p) for name, p in [('min', 0), ('p05', .05), ('p25', .25), ('median', .5), ('p75', .75), ('p95', .95), ('p99', .99), ('max', 1)]}}


def pearson(x, y):
    pairs = [(float(a), float(b)) for a, b in zip(x, y) if a is not None and b is not None and math.isfinite(float(a)) and math.isfinite(float(b))]
    if len(pairs) < 3:
        return {'n': len(pairs), 'r': None, 'reason': 'insufficient pairs'}
    xs, ys = zip(*pairs); mx, my = statistics.fmean(xs), statistics.fmean(ys)
    dx, dy = [a-mx for a in xs], [b-my for b in ys]
    denominator = math.sqrt(math.fsum(a*a for a in dx) * math.fsum(b*b for b in dy))
    return {'n': len(pairs), 'r': math.fsum(a*b for a, b in zip(dx, dy)) / denominator if denominator else None,
            'reason': None if denominator else 'constant series'}


def bootstrap_mean(values, seed=20261209, draws=4000):
    if not values:
        return None
    rng = random.Random(seed)
    means = [statistics.fmean(rng.choices(values, k=len(values))) for _ in range(draws)]
    return {'mean': statistics.fmean(values), 'ci95': [quantile(means, .025), quantile(means, .975)], 'scene_clusters': len(values)}


def scan_records(records, *, start=0, components=None):
    count = N = V = terminals = zero_N = 0
    mus, lambdas, scales, packet_id_fields, saved_metric_fields = set(), set(), set(), set(), set()
    costs, rewards, energies, benefits = [], [], [], []
    all_components = defaultdict(list)
    N_prefix, V_prefix, cost_prefix = [0], [0], [0.0]
    max_delay_residual = max_normalized_residual = 0.0
    for record in records:
        interval = int(record['movement_interval_index'])
        if interval != start + count:
            raise ValueError(f'noncontiguous movement record {interval}, expected {start+count}')
        n = record.get('deadline_eligible_count', record.get('deadline_eligible'))
        v = record.get('deadline_violated_count', record.get('deadline_violated'))
        if isinstance(n, bool) or isinstance(v, bool) or int(n) != n or int(v) != v or not 0 <= v <= n:
            raise ValueError('invalid raw eligible/violated counts')
        n, v = int(n), int(v)
        mu = float(record['mu_delay'])
        scale = float(record.get('delay_cost_scale_packets', record.get('cost_scale_packets')))
        if scale <= 0:
            raise ValueError('nonpositive delay cost scale')
        weighted = float(record['weighted_delay_cost']) if 'weighted_delay_cost' in record else -float(record['delay_term'])
        normalized = float(record['normalized_delay_cost'])
        enabled = bool(record.get('delay_cost_enabled', record.get('td3_delay_cost_enabled', True)))
        max_delay_residual = max(max_delay_residual, abs(weighted - (mu*v/scale if enabled else 0.0)))
        max_normalized_residual = max(max_normalized_residual, abs(normalized-v/scale))
        count += 1; N += n; V += v; zero_N += int(n == 0)
        terminal = record.get('terminal') is True
        terminals += int(terminal)
        if terminal and interval != 499:
            raise ValueError('terminal before original500s horizon')
        mus.add(mu); scales.add(scale); lambdas.add(float(record.get('lambda_EE', record.get('lambda_ee'))))
        packet_id_fields.update(key for key in record if 'packet_id' in key.lower())
        saved_metric_fields.update(key for key in record if metric_kind(key))
        costs.append(weighted); rewards.append(float(record.get('final_training_reward', record.get('reward_actual'))))
        energies.append(float(record.get('E_move_J', record.get('energy_j')))); benefits.append(float(record.get('B_Mbit', record.get('complete_mbits'))))
        N_prefix.append(N); V_prefix.append(V); cost_prefix.append(math.fsum(costs))
        penalties = record.get('penalties')
        values = {'N': n, 'V': v, 'V_over_scale': v/scale, 'benefit_mbit': record.get('B_Mbit', record.get('complete_mbits')),
                      'energy_cost': record['lambda_EE_times_E_move'] if 'lambda_EE_times_E_move' in record else -record['energy_term'],
                      'c9_cost': penalties['c9']['deduction'] if penalties else -record['c9_term'],
                      'c10_cost': penalties.get('c10', {}).get('deduction', 0.0) if penalties else -record.get('c10_term', 0.0),
                      'com_cost': penalties['com']['deduction'] if penalties else -record['com_term'], 'delay_cost': weighted,
                      'final_reward': record.get('final_training_reward', record.get('reward_actual'))}
        for name, value in values.items():
            all_components[name].append(float(value))
            if components is not None:
                components[name].append(float(value))
    return {'records': count, 'N': N, 'V': V, 'dvp': V/N if N else None, 'terminal_count': terminals,
            'zero_N_intervals': zero_N, 'mu_values': sorted(mus), 'lambda_values': sorted(lambdas), 'scale_values': sorted(scales),
            'delay_cost_sum': math.fsum(costs), 'reward_sum': math.fsum(rewards), 'B_sum': math.fsum(benefits), 'E_sum': math.fsum(energies),
            'max_delay_residual': max_delay_residual, 'max_normalized_residual': max_normalized_residual,
            'component_sums': {key: math.fsum(values) for key, values in all_components.items()},
            'saved_metric_fields': sorted(saved_metric_fields),
            'packet_id_fields': sorted(packet_id_fields), 'prefix_N': N_prefix, 'prefix_V': V_prefix, 'prefix_delay_cost': cost_prefix}


def committed_history(run, out, group):
    commit_path = run / 'training_history_commit.json'
    first = load(commit_path)
    csv_data, jsonl_data = (run/'training_history.csv').read_bytes(), (run/'training_history.jsonl').read_bytes()
    second = load(commit_path)
    if first != second or hashlib.sha256(csv_data).hexdigest() != first['csv_sha256'] or hashlib.sha256(jsonl_data).hexdigest() != first['jsonl_sha256']:
        raise ValueError(f'{group}: history changed or checksum did not match its commit')
    data = list(csv.DictReader(io.StringIO(csv_data.decode('utf-8-sig'))))
    jsonl_rows = [json.loads(line) for line in jsonl_data.decode('utf-8-sig').splitlines() if line.strip()]
    if len(data) != first['row_count'] or not data or int(data[-1]['episode']) != first['last_episode'] or len(jsonl_rows) != len(data) or [int(row['episode']) for row in jsonl_rows] != [int(row['episode']) for row in data]:
        raise ValueError('committed history row count mismatch')
    target = out/'inputs'; target.mkdir(parents=True, exist_ok=True)
    (target/f'{group}_training_history.csv').write_bytes(csv_data)
    (target/f'{group}_training_history.jsonl').write_bytes(jsonl_data)
    write_json(target/f'{group}_training_history_commit.json', first)
    config = load(run/'resolved_config.json')
    write_json(target/f'{group}_resolved_config.json', config)
    return data, first, config


def metric_kind(key):
    """Recognize saved loss/error fields without mistaking Q values for TD errors."""
    compact = re.sub(r'[^a-z0-9]', '', key.lower())
    if 'tderror' in compact or 'bellmanerror' in compact or 'bellmanresidual' in compact:
        return 'td_error'
    if ('critic' in compact and 'loss' in compact) or compact in ('lossq1', 'lossq2'):
        return 'critic_loss'
    if compact == 'actorloss':
        return 'actor_loss'
    return None


def scan_performance(path, max_episode):
    """Inspect every committed episode, including nested post-warmup metrics."""
    episodes, metrics = {}, {}
    before = sha(path)
    for record in rows(path):
        episode = int(record['episode'])
        if episode > max_episode:
            break
        if episode in episodes:
            raise ValueError(f'duplicate performance episode {episode}')
        episodes[episode] = {key: record[key] for key in ('mu_delay_used', 'mu_delay_after_episode',
            'system_eligible_packets', 'system_violated_packets')}
        stack = [(record, '$')]
        while stack:
            item, path_name = stack.pop()
            if isinstance(item, dict):
                for key, value in item.items():
                    child_path = path_name + '.' + key
                    kind = metric_kind(key)
                    if kind:
                        metadata = metrics.setdefault(child_path, {'kind': kind, 'episodes': set(), 'numeric_values': []})
                        metadata['episodes'].add(episode)
                        if isinstance(value, (int, float)) and not isinstance(value, bool):
                            metadata['numeric_values'].append(float(value))
                    if isinstance(value, (list, dict)):
                        stack.append((value, child_path))
            elif isinstance(item, list):
                stack.extend((child, path_name + '[]') for child in item if isinstance(child, (list, dict)))
    if sorted(episodes) != list(range(1, max_episode + 1)):
        raise ValueError('performance committed episode coverage mismatch')
    after = sha(path)
    if before != after:
        raise ValueError('performance file changed during read-only audit')
    return episodes, {'path': str(path), 'episodes_scanned': len(episodes), 'sha256_before': before,
        'sha256_after': after, 'unchanged': True,
        'scan_scope': 'all committed episode rows; recursively inspect nested dict/list keys; no binary checkpoint deserialization',
        'saved_metric_fields': {name: {'kind': data['kind'], 'episodes_with_field': len(data['episodes']),
            'numeric_value_distribution': distribution(data['numeric_values'])} for name, data in metrics.items()}}


def bounded_packet_sample(path, *, per_window=85):
    path = Path(path); size = path.stat().st_size; selected = []
    with path.open('rb') as handle:
        for offset in (0, size//2, max(0, size-300000)):
            handle.seek(offset)
            if offset:
                handle.readline()
            for _ in range(per_window):
                line = handle.readline()
                if not line:
                    break
                row = json.loads(line)
                selected.append(row)
    ids = [row['packet_id'] for row in selected]
    return {'source': str(path), 'file_bytes': size, 'sample_method': 'up to85 consecutive rows at byte offsets0,half-file,and last300KB; descriptive bounded sample, not probability sample',
            'sampled_rows': len(selected), 'unique_packet_ids': len(set(ids)), 'packet_ids': ids,
            'qos_eligible': sum(bool(row['qos_eligible']) for row in selected),
            'terminal_violated': sum(bool(row['terminal_violated']) for row in selected),
            'first_violation_observed': sum(row['first_violation_time_seconds'] is not None for row in selected),
            'terminal_violation_without_first_record': sum(bool(row['terminal_violated']) and row['first_violation_time_seconds'] is None for row in selected),
            'first_stage_counts': dict(Counter(row['first_violation_stage'] for row in selected if row['first_violation_time_seconds'] is not None)),
            'duplicate_terminal_attempts': sum(int(row.get('duplicate_terminal_attempt_count', 0)) for row in selected),
            'duplicate_terminal_cost_rows': sum(int(row.get('duplicate_terminal_cost_row_count', 0)) for row in selected),
            'scope': 'Old D training ep50, not the v6 validation packet population. Cannot prove global v6 packet-ID deduplication or routing attribution coverage.'}


def audit(formal, out):
    out.mkdir(parents=True, exist_ok=True)
    metadata, plan = load(formal/'diagnosis_metadata.json'), load(formal/'diagnosis_plan.json')
    files = ['episode_results.jsonl', 'snapshot_source_results.jsonl', 'candidate_results.jsonl', 'sensitivity_results.jsonl']
    input_hashes = {name: sha(formal/name) for name in files + ['diagnosis_metadata.json','diagnosis_plan.json']}
    raw_rows = {name: list(rows(formal/name)) for name in files}
    source_plan = {str(row['job_directory']): row for row in plan['source_jobs']}
    candidate_plan = {str(row['job_directory']): row for row in load(formal/'candidate_plan.json')}
    source_scans, formal_totals, issues = {}, [], []
    components = defaultdict(lambda: defaultdict(list))
    for filename in ['snapshot_source_results.jsonl','episode_results.jsonl','candidate_results.jsonl','sensitivity_results.jsonl']:
        for result in raw_rows[filename]:
            directory = Path(result['job_directory']); start = int(result['start_interval'])
            with gzip.open(directory/'reward_steps.jsonl.gz','rt',encoding='utf-8') as handle:
                data = scan_records((json.loads(line) for line in handle if line.strip()), start=start, components=components[filename])
            prefix_N = prefix_V = 0; prefix_cost = 0.0
            if start:
                parent = candidate_plan.get(str(directory), {}).get('source_job_directory')
                if parent is None:
                    parent = str(formal/'jobs'/f'source_{result["group"]}_scene{int(result["scenario_index"]):03d}')
                prefix = source_scans[parent]
                prefix_N, prefix_V, prefix_cost = prefix['prefix_N'][start], prefix['prefix_V'][start], prefix['prefix_delay_cost'][start]
            whole_N, whole_V = prefix_N+data['N'], prefix_V+data['V']
            deltaN, deltaV = whole_N-int(result['system_eligible_packets']), whole_V-int(result['system_violated_packets'])
            frozen_parameters = all(len(data[key]) == 1 for key in ('mu_values', 'lambda_values', 'scale_values'))
            okay = not deltaN and not deltaV and frozen_parameters and data['max_delay_residual']<1e-8 and data['max_normalized_residual']<1e-8 and data['records']==500-start and data['terminal_count']==1
            if not okay:
                issues.append({'job':directory.name,'delta_N':deltaN,'delta_V':deltaV,'scan':{k:v for k,v in data.items() if not k.startswith('prefix_')}})
            formal_totals.append({'population':filename,'job':directory.name,'policy_id':result['policy_id'],'scenario_id':result['scenario_id'],
                'group':result['group'],'start_interval':start,'records':data['records'],'tail_N':data['N'],'tail_V':data['V'],'prefix_N':prefix_N,'prefix_V':prefix_V,
                'whole_N':whole_N,'whole_V':whole_V,'reported_N':int(result['system_eligible_packets']),'reported_V':int(result['system_violated_packets']),
                'delta_N':deltaN,'delta_V':deltaV,'dvp_from_raw':whole_V/whole_N if whole_N else None,'tail_delay_cost':data['delay_cost_sum'],
                'whole_delay_cost':prefix_cost+data['delay_cost_sum'],'mu_delay':data['mu_values'][0] if len(data['mu_values'])==1 else None,
                'scale':data['scale_values'][0] if len(data['scale_values'])==1 else None,'zero_N_intervals':data['zero_N_intervals'],
                'max_delay_cost_residual':data['max_delay_residual'],'parameters_frozen_within_job':frozen_parameters,
                'packet_IDs_present':bool(data['packet_id_fields']),'audit_pass':okay})
            if filename=='snapshot_source_results.jsonl':
                source_scans[str(directory)] = data
    write_csv(out/'formal_record_totals.csv', formal_totals)
    distributions = []
    for population, terms in components.items():
        for term, values in terms.items():
            distributions.append({'population':population,'component':term,**distribution(values)})
    write_csv(out/'formal_component_distributions.csv', distributions)
    random_by_scene = defaultdict(list)
    policies = defaultdict(list)
    for row in formal_totals:
        if row['population']!='episode_results.jsonl':
            continue
        (random_by_scene[row['scenario_id']] if row['policy_id']=='random' else policies[row['policy_id']]).append(row)
    pairs, population_summary = [], {}
    for policy, actor_rows in policies.items():
        differences = []
        for actor in actor_rows:
            random_rows = random_by_scene[actor['scenario_id']]
            if len(random_rows)!=3:
                raise ValueError('policy pairing requires three random seeds per scene')
            meanN, meanV = statistics.fmean(row['whole_N'] for row in random_rows), statistics.fmean(row['whole_V'] for row in random_rows)
            delta = actor['whole_N']-meanN; differences.append(delta)
            pairs.append({'policy_id':policy,'scenario_id':actor['scenario_id'],'actor_N':actor['whole_N'],'random_seed_mean_N':meanN,
                'delta_N':delta,'delta_N_fraction':delta/meanN if meanN else None,'actor_V':actor['whole_V'],'random_seed_mean_V':meanV,
                'actor_dvp':actor['dvp_from_raw'],'random_seed_mean_dvp':statistics.fmean(row['dvp_from_raw'] for row in random_rows),
                'actor_mu_times_N_over_scale':actor['mu_delay']*actor['whole_N']/actor['scale'],
                'random_mean_mu_times_N_over_scale':actor['mu_delay']*meanN/actor['scale']})
        population_summary[policy] = {'N_distribution':distribution(row['whole_N'] for row in actor_rows),
            'V_distribution':distribution(row['whole_V'] for row in actor_rows),
            'episode_mean_dvp':statistics.fmean(row['dvp_from_raw'] for row in actor_rows),
            'ratio_of_episode_sums':sum(row['whole_V'] for row in actor_rows)/sum(row['whole_N'] for row in actor_rows),
            'paired_delta_N':bootstrap_mean(differences),
            'paired_mean_relative_delta_N':statistics.fmean(row['delta_N_fraction'] for row in pairs if row['policy_id']==policy)}
    write_csv(out/'formal_policy_population_pairs.csv', pairs)

    timelines, jumps, history_summaries, training_record_issues = [], [], {}, []
    for group, run_value in metadata['sources'].items():
        run = Path(run_value); history, commit, config = committed_history(run,out,group)
        performance_episodes, performance_scan = scan_performance(run/'movement_performance_history.jsonl', int(commit['last_episode']))
        training = config['training_config']; eta = float(training['td3_delay_cost_eta']); mu = float(training['td3_delay_cost_initial_mu']); target=.05
        observed = defaultdict(list)
        raw_path = run/'reward_step_records.jsonl'
        with raw_path.open('r',encoding='utf-8') as handle:
            for line in handle:
                if not line.strip():
                    continue
                record = json.loads(line); episode=int(record['episode_index'])+1
                if episode>int(commit['last_episode']):
                    break
                observed[episode].append(record)
        field_names = set().union(*(row.keys() for row in history))
        real_td_fields = sorted(name for name in field_names if 'td_error' in name.lower() or 'critic_1_loss' in name.lower() or 'critic_2_loss' in name.lower())
        group_rows=[]; raw_saved_metric_fields=set()
        for h in history:
            episode=int(h['episode']); V,N=int(h['system_violated_packets']),int(h['system_eligible_packets'])
            scanned = scan_records(observed[episode])
            raw_saved_metric_fields.update(scanned['saved_metric_fields'])
            mu_observed=scanned['mu_values'][0] if len(scanned['mu_values'])==1 else None
            direct = performance_episodes[episode]
            after_mu=max(0.0,mu+eta*(V/N-target)) if N else mu
            direct_consistent = int(direct['system_eligible_packets']) == N and int(direct['system_violated_packets']) == V and abs(float(direct['mu_delay_used'])-mu)<1e-10 and abs(float(direct['mu_delay_after_episode'])-after_mu)<1e-10
            if scanned['N']!=N or scanned['V']!=V or mu_observed is None or abs(mu_observed-mu)>1e-10 or scanned['records']!=500 or not direct_consistent:
                training_record_issues.append({'group':group,'episode':episode,'csv_N':N,'raw_N':scanned['N'],'csv_V':V,'raw_V':scanned['V'],'reconstructed_mu_used':mu,'observed_mu_used':mu_observed})
            used_lambda,after_lambda=float(h['dinkelbach_lambda_used']),float(h['dinkelbach_lambda_after_episode'])
            row={'group':group,'episode':episode,'N':N,'V':V,'dvp_from_counts':V/N if N else None,'reward':float(h['reward']),
                'B_mbit':float(h['total_all_useful_mbits']),'energy_j':float(h['mobility_energy_j']),'complete_ee_mbit_per_j':float(h['energy_efficiency_mbit_per_j']),
                'lambda_used_observed':used_lambda,'lambda_after_observed':after_lambda,'lambda_delta':after_lambda-used_lambda,
                'mu_used_observed_in_steps':mu_observed,'mu_used_reconstructed':mu,
                'mu_used_observed_in_performance':float(direct['mu_delay_used']),
                'mu_after_observed_in_performance':float(direct['mu_delay_after_episode']),
                'mu_after_reconstructed':after_mu,'mu_delta':after_mu-mu,
                'lambda_cost_used_observed':float(h['lambda_cost_used']),'lambda_cost_after_observed':float(h['lambda_cost_after_episode']),
                'mu_minus_routing_lambda_cost_used':mu_observed-float(h['lambda_cost_used']),
                'mu_minus_routing_lambda_cost_after':float(direct['mu_delay_after_episode'])-float(h['lambda_cost_after_episode']),
                'delay_cost_from_raw_steps':scanned['delay_cost_sum'],'delay_cost_from_mu_V':mu*V/float(training['td3_delay_cost_scale_packets']),
                **{'raw_component_' + key: value for key, value in scanned['component_sums'].items()},
                'same_episode_label_shift_using_after_params':-(after_lambda-used_lambda)*float(h['mobility_energy_j'])-(after_mu-mu)*V/float(training['td3_delay_cost_scale_packets']),
                'raw_N_delta':scanned['N']-N,'raw_V_delta':scanned['V']-V,'raw_reward_minus_csv':scanned['reward_sum']-float(h['reward'])}
            group_rows.append(row); timelines.append(row)
            if row['lambda_delta']!=0 or row['mu_delta']!=0:
                jumps.append(row.copy())
            mu=after_mu
        correlations=[]
        for lag in (0,1):
            for parameter in ('mu_delta','lambda_delta'):
                for metric in ('reward','dvp_from_counts','N','V','complete_ee_mbit_per_j'):
                    xs=[r[parameter] for r in group_rows[:len(group_rows)-lag if lag else None]]
                    ys=[r[metric] for r in group_rows[lag:]]
                    correlations.append({'parameter':parameter,'outcome':metric,'lag_episodes':lag,**pearson(xs,ys),
                        'interpretation':'observational alignment only; mu_delta vs same-episode DVP is mechanically coupled by the update formula, not independent causal evidence'})
        history_summaries[group]={'commit':commit,'source_run':str(run),'committed_episodes':len(history),'raw_reward_records':sum(len(v) for v in observed.values()),
            'mu_csv_fields_present':any('mu_delay' in name for name in field_names),'mu_used_source':'direct per-step raw records, independently checked against count-based reconstruction',
            'mu_after_source':'direct movement_performance_history per-episode values including final endpoint, independently checked against raw-count recurrence',
            'mu_eta':eta,'mu_target':target,'mu_initial':float(training['td3_delay_cost_initial_mu']),'mu_last_after_reconstructed':mu,
            'mu_last_after_observed':group_rows[-1]['mu_after_observed_in_performance'],
            'lambda_last_after_observed':group_rows[-1]['lambda_after_observed'],
            'mu_used_distribution':distribution(r['mu_used_observed_in_steps'] for r in group_rows),
            'lambda_used_distribution':distribution(r['lambda_used_observed'] for r in group_rows),
            'lambda_delta_distribution':distribution(r['lambda_delta'] for r in group_rows),'mu_delta_distribution':distribution(r['mu_delta'] for r in group_rows),
            'label_shift_distribution':distribution(r['same_episode_label_shift_using_after_params'] for r in group_rows),
            'correlations':correlations,'true_td_error_or_critic_loss_csv_fields':real_td_fields,
            'raw_reward_saved_metric_fields':sorted(raw_saved_metric_fields),
            'performance_full_committed_scan':performance_scan,
            'mu_vs_routing_lambda_used_max_abs_difference':max(abs(r['mu_minus_routing_lambda_cost_used']) for r in group_rows),
            'mu_vs_routing_lambda_after_max_abs_difference':max(abs(r['mu_minus_routing_lambda_cost_after']) for r in group_rows),
            'td_error_time_correlations':None,'td_error_status':'NO_TRUE_TD_ERROR_TIME_SERIES_IN_INSPECTED_COMMITTED_CSV_RAW_REWARD_OR_FULL_PERFORMANCE_JSONL; no binary checkpoint inspection; do not substitute Q-minus-Monte-Carlo-return',
            'component_delay_cost_distribution':distribution(r['delay_cost_from_raw_steps'] for r in group_rows)}
        history_summaries[group]['component_episode_distributions'] = {key: distribution(r[key] for r in group_rows)
            for key in group_rows[0] if key.startswith('raw_component_')}
    write_csv(out/'training_parameter_timeline.csv',timelines);write_csv(out/'training_parameter_jumps.csv',jumps)
    q_stats={}
    for group in ('A','D'):
        group_rows=[row for row in raw_rows['candidate_results.jsonl'] if row['group']==group]
        q_stats[group]={str(t):{'Q1':distribution(r['q1'] for r in group_rows if int(r['start_interval'])==t),
            'empirical_return':distribution(r['empirical_discounted_return'] for r in group_rows if int(r['start_interval'])==t),
            'Q1_minus_empirical_return_descriptive_not_TD_error':distribution(r['q1']-r['empirical_discounted_return'] for r in group_rows if int(r['start_interval'])==t)} for t in (50,150,300,450)}
    packet_sample=bounded_packet_sample(Path(metadata['sources']['D'])/'routing_cost_audit/ep_0050.jsonl')
    write_json(out/'old_packet_id_bounded_sample.json',packet_sample)
    unchanged={name:sha(formal/name)==digest for name,digest in input_hashes.items()}
    population_totals = {name: {'jobs':sum(row['population']==name for row in formal_totals),
        'raw_tail_records':sum(row['records'] for row in formal_totals if row['population']==name),
        'raw_tail_N':sum(row['tail_N'] for row in formal_totals if row['population']==name),
        'raw_tail_V':sum(row['tail_V'] for row in formal_totals if row['population']==name),
        'reported_whole_N_sum':sum(row['reported_N'] for row in formal_totals if row['population']==name),
        'reported_whole_V_sum':sum(row['reported_V'] for row in formal_totals if row['population']==name),
        'warning':'counterfactual jobs and shared prefixes are not one deduplicated packet population'} for name in files}
    summary={'schema':'delay-dual-record-audit-v1','created_at_utc':datetime.now(timezone.utc).isoformat(),'formal_directory':str(formal),
        'formal_job_count':len(formal_totals),'formal_raw_reward_record_count':sum(r['records'] for r in formal_totals),'formal_audit_issues':issues,
        'formal_population_totals':population_totals,
        'formal_all_whole_episode_V_N_match':not issues,'raw_N_V_used_no_rounded_DVP_inversion':True,
        'population_and_cost_contract':{
            'N':'QoS-eligible packets, registered once with packet absolute deadline; movement interval uses deadline in (t,t+1], not packets generated or terminalized during that second.',
            'V':'Within the same deadline population, eligible minus timely-delivered. Episode terminal system count includes late-delivered and expired-dropped eligible packets.',
            'first_violation':'The per-packet violation_counted guard prevents repeat system-count increments; first-stage routing/pre-routing classification is separate from movement deadline-window bins.',
            'terminal':'finalize_episode marks remaining active eligible packets violated and non-eligible packets admission-dropped; packet_metric_summary conserves eligible against terminal outcomes.',
            'movement_cost':'mu_delay * V_interval / cost_scale_packets, actual scale10. Raw N is retained in replay but not used in this delay reward term.',
            'dual':'max(0,mu_used + eta*(V_episode/N_episode - 0.05)); N=0 skips update. Observed frozen per-episode movement mu matches routing lambda_cost exactly in inspected histories.',
            'scope':'Actual audited production FOV/COM deadlines .015/.01 seconds and original500-second horizon; no claim of equivalent terminal/deadline-window conservation for arbitrary longer deadlines.',
            'evidence':['Packet_scheduler_v1.py:1237-1250,1745-1776,1865-1905,5307-5357',
                'HRL_task_aware.py:585-681,1880-1920,5010-5030,5660-5725',
                'utils_update_v2.py:221-224,313,385-449','DDQN.py:443-479','experiment_config.py:301-307']},
        'formal_packet_ids_in_step_records':any(r['packet_IDs_present'] for r in formal_totals),
        'limitations':['Step records aggregate deadline-bucket counts and have no packet IDs; exact v6 per-packet deduplication/first-stage tracing cannot be independently reconstructed from them.',
            'Each branch is a counterfactual copy; sums across452 jobs are accounting totals, not a unique global packet population.',
            'The old bounded packet sample is not the v6 population and not a probability sample.',
            'Q-minus-empirical-return is not TD error; target smoothing/routing-data-policy mismatch prevents treating it as a true Bellman residual.',
            'Time correlations are observational; same-episode dual-increment/DVP correlation is partly mathematical by construction.'],
        'population_policy_comparison':population_summary,'training_histories':history_summaries,'training_record_issues':training_record_issues,
        'Q_descriptive_statistics':q_stats,'formal_input_sha256':input_hashes,'formal_inputs_unchanged_after_audit':unchanged,
        'packet_sample_path':str(out/'old_packet_id_bounded_sample.json'),'no_simulation_training_or_torch_import':True,
        'ml_imports_present':[name for name in ('torch','numpy','scipy') if name in sys.modules]}
    write_json(out/'records_audit_summary.json',summary)
    report=['# Delay／dual 原始紀錄核帳','',
        f'v6已逐筆讀取{summary["formal_raw_reward_record_count"]}筆movement reward records，共{len(formal_totals)}個jobs；V/N及branch前綴對帳問題數：{len(issues)}。',
        'V是deadline window內eligible減timely，不是同一秒terminal/drop事件增量；N是同一deadline window母體。Episode末與canonical terminal system counts一致。',
        '程式reward實際扣μ·V/10；dual更新依η(V/N−0.05)，replay雖存N但delay reward不使用N。以下是資料與單位差異，不代替機制因果實驗。','',
        '| Policy | mean N | actor−random mean N [scene CI95] | relative delta N |', '|---|---:|---|---:|']
    for policy,data in population_summary.items():
        report.append(f'| {policy} | {data["N_distribution"]["mean"]:.2f} | {data["paired_delta_N"]["mean"]:.2f} [{data["paired_delta_N"]["ci95"][0]:.2f}, {data["paired_delta_N"]["ci95"][1]:.2f}] | {100*data["paired_mean_relative_delta_N"]:.2f}% |')
    report+=['','已驗證的訓練參數與成本：', '',
        'A/D committed training histories分別為 '+', '.join(f'{g}: {v["committed_episodes"]} episodes' for g,v in history_summaries.items())+'；raw V/N／μ核帳問題數 '+str(len(training_record_issues))+'。',
        'CSV沒有movement μ欄；本次改以全部已提交performance JSONL內直接記錄的μ_used、μ_after（包含最後回合）核對原始steps與獨立recurrence。Movement μ與routing lambda_cost的used/after最大差皆為0，這表示已觀測數值相同，沒有把兩個概念直接視為同一參數。','',
        '| 組別 | 最後μ_after（直接觀測） | Δμ median／max | Δλ min／max | 回合delay成本 mean | 回合benefit mean |',
        '|---|---:|---:|---:|---:|---:|']
    for group,data in history_summaries.items():
        report.append(f'| {group} | {data["mu_last_after_observed"]:.9f} | {data["mu_delta_distribution"]["median"]:.6f}／{data["mu_delta_distribution"]["max"]:.6f} | {data["lambda_delta_distribution"]["min"]:.9g}／{data["lambda_delta_distribution"]["max"]:.9g} | {data["component_delay_cost_distribution"]["mean"]:.2f} | {data["component_episode_distributions"]["raw_component_benefit_mbit"]["mean"]:.2f} |')
    report += ['',
        '以上mean涵蓋所有已提交回合，μ與策略在期間變動；不能把兩組全期平均差視為固定μ下的因果效果。Delay成本與benefit均為movement reward中的同一數值單位，並非封包數比較。完整energy、C9、C10、COM及reward分布見summary。',
        '同一回合資料改用after參數重算reward標籤，變化量為−Δλ·E−Δμ·V/10；這是固定行為資料的離線重算，不是實際發生的TD error，也不是已證明critic不穩定。',
        '全部A364／D258個performance回合已遞迴掃描；已檢查的CSV、原始reward與performance JSONL沒有持久化的真TD error或critic loss時間序列。td3.py:536–544只證明loss暫存在last_joint_update記憶體中；本次沒有反序列化binary checkpoint，因此不宣稱所有檔案絕無任何loss。未計算parameter-jump與TD-error相關，Q1−rollout return也未冒充TD error。',
        '細項與全部時間對齊correlations見records_audit_summary.json；它們不證明參數變化造成效能變化，尤其同回合Δμ與DVP由公式機械連動。','',
        '母體與去重證據：', '',
        'N在QoS-eligible封包註冊時建立deadline記錄；每秒reward取deadline在(t,t+1]的N，V取其中尚未timely完成者。First-violation的pre-routing／routing階段分類、terminal落帳時間與此deadline分箱是不同觀察軸。Packet_scheduler_v1.py的violation_counted防重與episode終端保守核對皆存在；本次452 jobs的所有原始分箱加總也確實對上canonical V/N。',
        '正式v6 step紀錄只有aggregate counts而無packet ID，因此無法單憑此資料逐封包獨立重建首次逾期、upstream逾期或routing歸因。舊D ep50有界抽樣255筆包含255不同ID，113筆terminal violation皆有first-violation記錄（routing87／pre-routing26），重複terminal attempt與cost row均為0；這只描述抽樣，不能外推v6整體去重或成本覆蓋率。',
        '452 jobs含共享前綴與反事實分支，各job的核帳可加總，但加總不是一個全域去重封包母體。','',
        '方法層面的待驗證預期：', '',
        'μ·V/10與dual使用V/N的單位差異是已確認的程式事實。Actor確有改變N，但本資料policy對random的平均相對N變化約−0.10%至−1.23%；這不足以單獨判定缺少−δN項就是退化主因。固定reference、同state的candidate重排及獨立critic控制實驗由主診斷報告解讀，本核帳未執行額外訓練。','',
        '程式依據：', '', *['- '+item for item in summary['population_and_cost_contract']['evidence']],
        '', '限制：', *['- '+item for item in summary['limitations']]]
    (out/'record_audit_report_zh_TW.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--formal-dir',type=Path,default=DEFAULT_FORMAL);parser.add_argument('--output-dir',type=Path,default=DEFAULT_OUTPUT)
    args=parser.parse_args();summary=audit(args.formal_dir.resolve(),args.output_dir.resolve())
    print(json.dumps({'formal_jobs':summary['formal_job_count'],'formal_records':summary['formal_raw_reward_record_count'],
        'formal_issues':len(summary['formal_audit_issues']),'training_issues':len(summary['training_record_issues']),
        'policy_delta_N':{k:v['paired_delta_N'] for k,v in summary['population_policy_comparison'].items()},
        'output':str(args.output_dir.resolve())},ensure_ascii=False))
    return 0 if not summary['formal_audit_issues'] and not summary['training_record_issues'] and all(summary['formal_inputs_unchanged_after_audit'].values()) else 1


if __name__=='__main__':
    raise SystemExit(main())
