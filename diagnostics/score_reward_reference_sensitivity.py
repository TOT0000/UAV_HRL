"""Secondary offline scoring of unchanged Test1 actor/random trajectories.

Only movement lambda/mu/normalization are varied. Original common-reference
scores, routing choices/dual, observations, model weights and rewards are never
modified. This does not run or train a policy and is not a new critic target.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
import sys

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from movement_diagnosis_analysis import REWARD_TERMS, clustered_mean_interval

SCHEMA = 'movement-offline-reference-sensitivity-v1'
BEGIN = '<!-- BEGIN MOVEMENT OFFLINE REFERENCE SENSITIVITY -->'
END = '<!-- END MOVEMENT OFFLINE REFERENCE SENSITIVITY -->'


class ScoringUnavailable(ValueError):
    pass


def number(value, name):
    if isinstance(value, bool) or value is None:
        raise ScoringUnavailable(f'{name}: finite number unavailable')
    try:
        value = float(value)
    except (ValueError, TypeError) as error:
        raise ScoringUnavailable(f'{name}: invalid number') from error
    if not math.isfinite(value):
        raise ScoringUnavailable(f'{name}: nonfinite number')
    return value


def packet_count(value):
    value = number(value, 'raw first-time deadline violation packet count')
    if value < 0 or value != int(value):
        raise ScoringUnavailable('raw deadline violations must be nonnegative integer packet counts')
    return int(value)


def close(actual, expected, label):
    if not math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-8):
        raise ScoringUnavailable(f'{label} does not reconcile: {actual!r} vs {expected!r}')


def normalized_reference(reference):
    weights = reference.get('weights') or {}
    com = weights.get('com', weights.get('com_range'))
    if 'com' in weights and 'com_range' in weights:
        close(number(weights['com'], 'com weight'), number(weights['com_range'], 'com_range weight'), 'COM alias')
    result = {'lambda_ee': number(reference.get('lambda_ee'), 'reference lambda_ee'),
              'mu_delay': number(reference.get('mu_delay'), 'reference mu_delay'),
              'cost_scale_packets': number(reference.get('cost_scale_packets'), 'reference delay scale'),
              'delay_cost_enabled': reference.get('delay_cost_enabled', True),
              'weights': {name: number(value, f'reference {name} weight')
                          for name, value in (('c9', weights.get('c9')), ('c10', weights.get('c10')), ('com', com))}}
    if type(result['delay_cost_enabled']) is not bool:
        raise ScoringUnavailable('delay-cost enable state must be boolean')
    if result['lambda_ee'] < 0 or result['mu_delay'] < 0 or result['cost_scale_packets'] <= 0 or any(value < 0 for value in result['weights'].values()):
        raise ScoringUnavailable('invalid nonnegative multiplier/positive packet scale')
    result['delay_reward_units_per_violated_packet'] = (result['mu_delay'] / result['cost_scale_packets']
                                                      if result['delay_cost_enabled'] else 0.0)
    return result


def sha(path):
    path = Path(path)
    if not path.is_file():
        return None
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def raw_violations(row, *, expected_steps=None):
    """Use explicit raw packet counts; never invert a cost/multiplier."""
    raw = (row.get('reward_raw_costs') or {}).get('deadline_violated')
    if raw is not None:
        return packet_count(raw), {'source': 'reward_raw_costs.deadline_violated', 'unit': 'packets'}
    directory = row.get('job_directory')
    path = Path(directory) / 'reward_steps.jsonl.gz' if directory else None
    if path is None or not path.is_file():
        raise ScoringUnavailable('raw violation count unavailable and no authoritative reward_steps.jsonl.gz; weighted cost is not a packet count')
    total, count, final = 0, 0, False
    rewards = []
    with gzip.open(path, 'rt', encoding='utf-8') as handle:
        for line in handle:
            if not line.strip():
                continue
            step = json.loads(line)
            if final:
                raise ScoringUnavailable('reward records continue after terminal')
            interval = step.get('movement_interval_index', step.get('movement_step'))
            if interval != count:
                raise ScoringUnavailable('authoritative reward steps are not contiguous from interval zero')
            value = step.get('deadline_violated', step.get('deadline_violated_count'))
            total += packet_count(value)
            rewards.append(number(step.get('reward_actual', step.get('final_training_reward')), 'step actual reward'))
            final = step.get('terminal') is True
            count += 1
    if not count or not final or (expected_steps is not None and count != expected_steps):
        raise ScoringUnavailable('authoritative raw counts do not cover a complete true-terminal episode')
    close(math.fsum(rewards), number(row.get('reward_sum'), 'episode reward'), 'reward-step/episode sum')
    return total, {'source': str(path), 'unit': 'packets', 'steps': count, 'sha256': sha(path)}


def rescore_episode(row, common_reference, own_reference, *, expected_steps=None):
    """Return a separate score record; the input row is not mutated."""
    common, own = normalized_reference(common_reference), normalized_reference(own_reference)
    observed = normalized_reference(row.get('reference') or {})
    if common != observed:
        raise ScoringUnavailable('episode movement score parameters differ from the declared common reference')
    if common['weights'] != own['weights']:
        raise ScoringUnavailable('geometry weights differ; this limited sensitivity varies only movement lambda/mu/scale')
    if row.get('gamma') != 1 or row.get('start_interval') != 0 or row.get('terminal') is not True:
        raise ScoringUnavailable('offline Test1 scoring requires gamma=1, start_interval=0 and true terminal')
    invariants = row.get('evaluation_invariants')
    if not isinstance(invariants, dict) or not invariants or not all(value is True for value in invariants.values()):
        raise ScoringUnavailable('episode does not prove evaluation invariants')
    if row.get('all_modules_eval') is not True or row.get('reward_parameters_frozen') is not True:
        raise ScoringUnavailable('episode eval/frozen-parameter evidence is missing')
    score = number(row.get('reward_sum'), 'common reward_sum')
    energy = number(row.get('energy_j'), 'whole-episode energy_j')
    ee = number(row.get('complete_ee_mbit_per_j'), 'whole-episode Complete EE')
    if energy <= 0:
        raise ScoringUnavailable('whole-episode movement energy must be positive')
    counts, provenance = raw_violations(row, expected_steps=expected_steps)
    if row.get('system_violated_packets') is not None and packet_count(row['system_violated_packets']) != counts:
        raise ScoringUnavailable('first-time reward violation count disagrees with whole-episode system packet count')
    terms = {name: number((row.get('reward_terms') or {}).get(name), f'common reward term {name}') for name in REWARD_TERMS}
    close(math.fsum(terms.values()), score, 'complete signed reward')
    close(terms['energy_term'], -common['lambda_ee'] * energy, 'common movement energy score')
    close(terms['delay_term'], -common['delay_reward_units_per_violated_packet'] * counts, 'common delay score vs raw packet count')
    energy_adjustment = -(own['lambda_ee'] - common['lambda_ee']) * energy
    delay_adjustment = -(own['delay_reward_units_per_violated_packet'] - common['delay_reward_units_per_violated_packet']) * counts
    rescored = math.fsum((score, energy_adjustment, delay_adjustment))
    own_terms = {**terms, 'energy_term': -own['lambda_ee'] * energy,
                 'delay_term': -own['delay_reward_units_per_violated_packet'] * counts}
    close(math.fsum(own_terms.values()), rescored, 'offline complete score')
    return {'common_reward_sum': score, 'offline_own_reference_reward_sum': rescored,
            'energy_reference_adjustment': energy_adjustment, 'delay_reference_adjustment': delay_adjustment,
            'energy_j': energy, 'complete_ee_mbit_per_j': ee,
            'raw_violation_packet_count': counts, 'raw_count_provenance': provenance,
            'common_reference': common, 'own_movement_reference': own,
            'routing_lambda_cost_unchanged': common_reference.get('lambda_cost'),
            'own_routing_lambda_cost_not_applied': own_reference.get('lambda_cost'),
            'score_component_residual': abs(math.fsum(own_terms.values()) - rescored),
            'score_precision': 'high-precision online episode-component algebra; not a float32 critic-return relabel',
            'behavior_job_directory': row.get('job_directory'), 'scenario_id': row.get('scenario_id'),
            'action_seed': row.get('action_seed'), 'behavior_policy_id': row.get('policy_id')}


def score_rows(metadata, plan, rows):
    """Pair unchanged actor/random behaviors separately under each own ref."""
    common = metadata.get('reference') or {}
    planned = {str(job['job_directory']): job for job in plan.get('policy_jobs') or []}
    duplicates = len(planned) != len(plan.get('policy_jobs') or [])
    observed = defaultdict(list)
    for row in rows:
        observed[str(row.get('job_directory'))].append(row)
    coverage_issues = []
    for label, values in (('missing', set(planned) - set(observed)), ('unexpected', set(observed) - set(planned))):
        if values:
            coverage_issues.append({'kind': label, 'jobs': sorted(values)})
    if duplicates or any(len(values) != 1 for values in observed.values()):
        coverage_issues.append({'kind': 'duplicate_job_identity'})
    for directory in set(planned) & set(observed):
        fingerprint = hashlib.sha256(json.dumps(planned[directory], sort_keys=True).encode()).hexdigest()
        if any(row.get('job_fingerprint') != fingerprint for row in observed[directory]):
            coverage_issues.append({'kind': 'job_fingerprint_mismatch', 'job': directory})
    random_by_scene = defaultdict(dict)
    actor_by_policy = defaultdict(dict)
    for row in rows:
        scene, policy = row.get('scenario_id'), row.get('policy_id')
        if scene is None or policy is None:
            coverage_issues.append({'kind': 'missing_scene_or_policy_identity'})
            continue
        if policy == 'random':
            seed = row.get('action_seed')
            if seed is None or seed in random_by_scene[scene]:
                raise ValueError('random action seed missing or duplicated within scene')
            random_by_scene[scene][seed] = row
        else:
            if scene in actor_by_policy[policy]:
                raise ValueError('duplicate actor outcome within policy and scene')
            actor_by_policy[policy][scene] = row
    expected_seeds = set(metadata.get('random_action_seeds') or [])
    if len(expected_seeds) != 3:
        coverage_issues.append({'kind': 'exact_three_random_action_seeds_not_declared'})
    pairs, episode_scores, policies, problems = [], [], {}, []
    for policy, scene_rows in sorted(actor_by_policy.items()):
        first = next(iter(scene_rows.values()))
        own = ((metadata.get('checkpoints') or {}).get(first.get('group'), {}).get(str(first.get('checkpoint_episode')), {}).get('last_update_reference'))
        if not own:
            problems.append({'policy_id': policy, 'reason': 'checkpoint last-update movement reference unavailable'})
            continue
        policy_pairs = []
        for scene, actor in sorted(scene_rows.items()):
            random = random_by_scene.get(scene, {})
            if len(random) != 3 or set(random) != expected_seeds:
                problems.append({'policy_id': policy, 'scenario_id': scene, 'reason': 'same three random action seeds unavailable'})
                continue
            try:
                actor_score = rescore_episode(actor, common, own, expected_steps=metadata.get('episode_seconds'))
                random_scores = [rescore_episode(random[seed], common, own, expected_steps=metadata.get('episode_seconds')) for seed in sorted(random)]
            except ScoringUnavailable as error:
                problems.append({'policy_id': policy, 'scenario_id': scene, 'reason': str(error)})
                continue
            for score in [actor_score, *random_scores]:
                episode_scores.append({'scoring_policy_reference': policy, **score})
            pair = {'policy_id': policy, 'group': first.get('group'), 'checkpoint_episode': first.get('checkpoint_episode'),
                    'scenario_id': scene, 'random_seed_count': 3,
                    'common_lambda_ee': actor_score['common_reference']['lambda_ee'],
                    'own_lambda_ee': actor_score['own_movement_reference']['lambda_ee'],
                    'common_mu_delay': actor_score['common_reference']['mu_delay'],
                    'own_mu_delay': actor_score['own_movement_reference']['mu_delay'],
                    'common_cost_scale_packets': actor_score['common_reference']['cost_scale_packets'],
                    'own_cost_scale_packets': actor_score['own_movement_reference']['cost_scale_packets']}
            for key in ('common_reward_sum', 'offline_own_reference_reward_sum', 'energy_reference_adjustment',
                        'delay_reference_adjustment', 'energy_j', 'raw_violation_packet_count', 'complete_ee_mbit_per_j'):
                pair['actor_' + key] = actor_score[key]
                pair['random_seed_mean_' + key] = mean(score[key] for score in random_scores)
                pair['delta_' + key] = actor_score[key] - pair['random_seed_mean_' + key]
            close(pair['delta_offline_own_reference_reward_sum'], math.fsum((pair['delta_common_reward_sum'],
                  pair['delta_energy_reference_adjustment'], pair['delta_delay_reference_adjustment'])), 'paired score-reference correction')
            policy_pairs.append(pair)
        estimates = {key: clustered_mean_interval([row['delta_' + key] for row in policy_pairs],
                                                [row['scenario_id'] for row in policy_pairs])
                     for key in ('common_reward_sum', 'offline_own_reference_reward_sum', 'energy_reference_adjustment',
                                 'delay_reference_adjustment', 'energy_j', 'raw_violation_packet_count', 'complete_ee_mbit_per_j')}
        policies[policy] = {'paired_scene_count': len(policy_pairs), 'common_reference': normalized_reference(common),
                            'own_movement_reference': normalized_reference(own), 'paired_actor_minus_random': estimates,
                            'own_routing_lambda_cost_not_applied': own.get('lambda_cost')}
        pairs.extend(policy_pairs)
    complete = bool(planned) and bool(rows) and not coverage_issues and not problems
    return {'schema': SCHEMA, 'status': 'POLICY_COHORT_SCORED' if complete else ('NOT_EXECUTED' if not rows else 'INCOMPLETE_OR_UNAVAILABLE'),
            'policy_cohort_complete_and_scored': complete, 'input_rows': len(rows), 'planned_rows': len(planned),
            'policies': policies, 'paired_scene_rows': pairs, 'episode_rescores': episode_scores,
            'coverage_issues': coverage_issues, 'scoring_unavailable': problems,
            'primary_common_score_preserved': True, 'simulation_or_training_performed': False,
            'interpretation': 'Secondary offline rescoring of the same trajectories; each actor and its scene-paired random seeds share that actor checkpoint movement reference. Absolute own-reference scores across different policies are not comparable. Routing remains the original Test1 common routing/dual; this is not a rollout under the checkpoint own routing and does not change any critic target.'}


def write_csv(path, rows):
    fields = sorted({key for row in rows for key in row})
    with path.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False, sort_keys=True) if isinstance(value, (dict, list)) else value for key, value in row.items()})


def estimate_text(estimate, scale=1):
    if estimate['value'] is None:
        return '未提供'
    text = f"{estimate['value'] * scale:.6f}"
    interval = estimate.get('ci95')
    return text + (f" [{interval[0] * scale:.6f}, {interval[1] * scale:.6f}]" if interval else ' [CI不足]')


def report_text(summary):
    lines = [BEGIN, '', '## 次要敏感度：同一批軌跡的 movement reward 參考參數重計分', '',
             f"狀態：`{summary['status']}`；正式解讀允許：`{summary['formal_descriptive_inference_permitted']}`。",
             '**主要結果仍是共同 A200-after 參考分數；本節只做離線參數敏感度，不替換主要結論。**', '',
             '對每個actor，將它與相同場景的3個random既有軌跡，都以該checkpoint最後critic更新episode的used movement λ／μ／scale重計分。'
             '其他signed reward項保持不變，geometry weights不同時拒絕計算。', '',
             '`Δown = Δcommon − (λown−λcommon)·ΔE − (μown/scaleown−μcommon/scalecommon)·ΔV`。'
             'V是原始首次違規封包數，與加權成本分開保存；若raw欄位缺少，只能由完整reward-step紀錄計數，不反推成本。', '',
             '| Policy | 配對場景 | Δcommon reward [95% CI] | Δoffline-own reward [95% CI] | λ重計分修正 | μ/scale重計分修正 | ΔEE bit/J [95% CI] | Δ違規封包數 |',
             '|---|---:|---|---|---|---|---|---|']
    for policy, row in summary['policies'].items():
        estimates = row['paired_actor_minus_random']
        keys = ('common_reward_sum', 'offline_own_reference_reward_sum', 'energy_reference_adjustment',
                'delay_reference_adjustment', 'complete_ee_mbit_per_j', 'raw_violation_packet_count')
        values = [estimate_text(estimates[key], 1e6 if key == 'complete_ee_mbit_per_j' else 1) for key in keys]
        lines.append(f"| {policy} | {row['paired_scene_count']} | " + ' | '.join(values) + ' |')
    lines.append('')
    for policy, row in summary['policies'].items():
        estimates, own = row['paired_actor_minus_random'], row['own_movement_reference']
        lines.append(f"{policy}（次要、同軌跡）：在{row['paired_scene_count']}個可配對場景，"
                     f"共同分數差為{estimate_text(estimates['common_reward_sum'])}，"
                     f"以該checkpoint used λ={own['lambda_ee']:.9g}、μ={own['mu_delay']:.9g}、"
                     f"scale={own['cost_scale_packets']:.9g}重計為"
                     f"{estimate_text(estimates['offline_own_reference_reward_sum'])}。"
                     "這是既有行為的參數重計分；沒有重新執行actor或routing。")
        lines.append('')
    lines.extend(['', '所有差異都是actor−同場景random seed平均；CI沿用來源場景群集bootstrap，條件於原本共同fading realization。'
                  '本節不比較不同checkpoint own-reference的絕對分數。即使分數差符號改變，也只說明參考參數敏感，不能推出重新訓練後的效果、reward設計錯誤或EE落差解釋率。', '',
                  '**Routing網路、決策與原Test1 routing λcost完全未變。** Own reference裡的routing λcost沒有套用；'
                  '這些離線分數不是own-routing rollout，也不是新的Q1 ground truth。所有分數使用高精度完整reward代數，不能與float32 empirical critic return默默混用。', '',
                  '逐軌跡原始V／E、原分數、兩項修正及新分數見 `reward_reference_episode_rescores.csv`；'
                  '逐場景配對見 `reward_reference_paired_sensitivity.csv`；參數、raw-count來源與輸入雜湊見 `reward_reference_sensitivity.json`。', '', END])
    return '\n'.join(lines) + '\n'


def run(output, *, append_report=False):
    output = Path(output).resolve()
    metadata_path, plan_path, rows_path = (output / name for name in ('diagnosis_metadata.json', 'diagnosis_plan.json', 'episode_results.jsonl'))
    paths = [metadata_path, plan_path, rows_path, output / 'supplementary_summary.json']
    hashes = {str(path): sha(path) for path in paths}
    metadata = json.loads(metadata_path.read_text(encoding='utf-8-sig'))
    plan = json.loads(plan_path.read_text(encoding='utf-8-sig'))
    rows = [json.loads(line) for line in rows_path.read_text(encoding='utf-8-sig').splitlines() if line.strip()] if rows_path.is_file() else []
    summary = score_rows(metadata, plan, rows)
    primary = json.loads((output / 'supplementary_summary.json').read_text(encoding='utf-8-sig')) if (output / 'supplementary_summary.json').is_file() else {}
    primary_eligible = (primary.get('inference_eligibility') or {}).get('formal_descriptive_inference_permitted') is True
    primary_hashes = (primary.get('postprocess_provenance') or {}).get('input_sha256') or {}
    primary_inputs_match = all(primary_hashes.get(path.name) == sha(path) and sha(path) is not None
                               for path in (metadata_path, plan_path, rows_path))
    formal_scope = (metadata.get('episode_seconds') == 500 and (metadata.get('manifest') or {}).get('count') == 20
                    and bool(summary['policies'])
                    and all(row['paired_scene_count'] == 20 for row in summary['policies'].values())
                    and {row.get('group') for row in rows if row.get('policy_id') != 'random'} == {'A', 'D'})
    summary['formal_descriptive_inference_permitted'] = (summary['policy_cohort_complete_and_scored'] and
        metadata.get('execution_status') == 'COMPLETED' and not metadata.get('smoke') and primary_eligible
        and primary_inputs_match and formal_scope)
    summary['primary_final_eligibility_required'] = primary_eligible
    summary['primary_eligibility_input_hashes_match'] = primary_inputs_match
    summary['formal_policy_scope_verified'] = formal_scope
    summary['input_sha256'] = hashes
    summary['postprocessor_sha256'] = sha(Path(__file__))
    write_csv(output / 'reward_reference_episode_rescores.csv', summary['episode_rescores'])
    write_csv(output / 'reward_reference_paired_sensitivity.csv', summary['paired_scene_rows'])
    (output / 'reward_reference_sensitivity.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    text = report_text(summary)
    (output / 'reward_reference_sensitivity.md').write_text(text, encoding='utf-8')
    if append_report:
        report = output / 'report_zh_TW.md'
        if not report.is_file():
            raise ValueError('primary report is unavailable; secondary scoring will not create a substitute primary report')
        original = report.read_text(encoding='utf-8')
        if original.count(BEGIN) != original.count(END) or original.count(BEGIN) > 1:
            raise ValueError('malformed existing secondary score block')
        if BEGIN in original:
            left, remainder = original.split(BEGIN, 1)
            _, right = remainder.split(END, 1)
            updated = left.rstrip() + '\n\n' + text + right
        else:
            updated = original.rstrip() + '\n\n' + text
        report.write_text(updated, encoding='utf-8')
    if {str(path): sha(path) for path in paths} != hashes:
        raise AssertionError('secondary scoring input changed during postprocessing')
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output_dir', type=Path)
    parser.add_argument('--append-report', action='store_true')
    args = parser.parse_args(argv)
    summary = run(args.output_dir, append_report=args.append_report)
    print(json.dumps({'status': summary['status'], 'policies': len(summary['policies']),
                      'paired_scenes': len(summary['paired_scene_rows']),
                      'formal_inference_permitted': summary['formal_descriptive_inference_permitted']}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
