from copy import deepcopy
import gzip
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from diagnostics.score_reward_reference_sensitivity import (
    BEGIN, ScoringUnavailable, raw_violations, rescore_episode, run, score_rows,
)
from movement_diagnosis_analysis import REWARD_TERMS


def reference(mu=2, scale=10, lam=.001):
    return {'lambda_ee': lam, 'mu_delay': mu, 'cost_scale_packets': scale,
            'lambda_cost': 0.75, 'weights': {'c9': 1, 'c10': 0, 'com_range': 1}}


def outcome(common, *, energy=1000, violations=10, bits=50):
    terms = dict.fromkeys(REWARD_TERMS, 0.0)
    terms.update(benefit_mbits=bits, energy_term=-common['lambda_ee'] * energy,
                 c9_term=-3, com_term=-2,
                 delay_term=-common['mu_delay'] * violations / common['cost_scale_packets'])
    return {'reference': deepcopy(common), 'gamma': 1, 'start_interval': 0,
            'terminal': True, 'all_modules_eval': True, 'reward_parameters_frozen': True,
            'evaluation_invariants': {'networks_unchanged': True, 'optimizer_unchanged': True},
            'energy_j': energy, 'B_mbit': bits, 'complete_ee_mbit_per_j': bits / energy,
            'reward_raw_costs': {'deadline_violated': violations},
            'system_violated_packets': violations, 'reward_terms': terms,
            'reward_sum': sum(terms.values())}


def paired_fixture():
    common, own = reference(), reference(mu=12)
    metadata = {'reference': common, 'episode_seconds': 500,
                'random_action_seeds': [10, 11, 12], 'smoke': True, 'execution_status': 'COMPLETED',
                'checkpoints': {'A': {'200': {'last_update_reference': own}}}}
    jobs, rows = [], []
    for scene in (0, 1):
        for seed, energy in ((None, 1000), (10, 1200), (11, 1000), (12, 800)):
            random = seed is not None
            directory = f'C:/jobs/scene{scene}_{seed}'
            job = {'job_directory': directory, 'policy_id': 'random' if random else 'A_ep0200',
                   'policy': 'random' if random else 'actor', 'scenario_index': scene}
            row = outcome(common, energy=energy, violations=20 if random else 10, bits=60 if random else 50)
            row.update(job_directory=directory, policy_id=job['policy_id'], group='random' if random else 'A',
                       checkpoint_episode=None if random else 200, scenario_id=f'scene{scene}',
                       scenario_index=scene, action_seed=seed,
                       job_fingerprint=hashlib.sha256(json.dumps(job, sort_keys=True).encode()).hexdigest())
            jobs.append(job)
            rows.append(row)
    return metadata, {'policy_jobs': jobs}, rows


class RewardReferenceSensitivityTest(unittest.TestCase):
    def test_algebra_uses_packet_counts_and_generalized_scale_without_input_mutation(self):
        common = reference(mu=2, scale=10)
        own = reference(mu=6, scale=20, lam=.002)
        own['lambda_cost'] = 99  # Routing's dual is not movement mu or applied.
        row = outcome(common)
        saved = deepcopy(row)
        result = rescore_episode(row, common, own)
        self.assertAlmostEqual(result['energy_reference_adjustment'], -1)
        self.assertAlmostEqual(result['delay_reference_adjustment'], -1)
        self.assertAlmostEqual(result['offline_own_reference_reward_sum'], row['reward_sum'] - 2)
        self.assertEqual(result['raw_violation_packet_count'], 10)
        self.assertEqual(result['routing_lambda_cost_unchanged'], .75)
        self.assertEqual(result['own_routing_lambda_cost_not_applied'], 99)
        self.assertEqual(row, saved)
        mismatch = reference(mu=6)
        mismatch['weights']['c9'] = 2
        with self.assertRaisesRegex(ScoringUnavailable, 'geometry weights'):
            rescore_episode(row, common, mismatch)

    def test_missing_raw_packets_are_not_inferred_from_a_weighted_cost(self):
        row = outcome(reference())
        row.pop('reward_raw_costs')
        with self.assertRaisesRegex(ScoringUnavailable, 'weighted cost is not a packet count'):
            raw_violations(row)
        with tempfile.TemporaryDirectory() as temporary:
            row['job_directory'] = temporary
            with gzip.open(Path(temporary) / 'reward_steps.jsonl.gz', 'wt', encoding='utf-8') as handle:
                for index, count in enumerate((4, 6)):
                    handle.write(json.dumps({'movement_interval_index': index, 'deadline_violated': count,
                                             'reward_actual': row['reward_sum'] / 2, 'terminal': index == 1}) + '\n')
            count, proof = raw_violations(row, expected_steps=2)
            self.assertEqual(count, 10)
            self.assertTrue(proof['sha256'])
            with self.assertRaisesRegex(ScoringUnavailable, 'complete true-terminal'):
                raw_violations(row, expected_steps=500)

    def test_three_seed_mean_then_scene_pairing_can_change_secondary_score_sign(self):
        metadata, plan, rows = paired_fixture()
        result = score_rows(metadata, plan, rows)
        self.assertTrue(result['policy_cohort_complete_and_scored'])
        estimates = result['policies']['A_ep0200']['paired_actor_minus_random']
        self.assertAlmostEqual(estimates['common_reward_sum']['value'], -8)
        self.assertAlmostEqual(estimates['offline_own_reference_reward_sum']['value'], 2)
        self.assertAlmostEqual(estimates['delay_reference_adjustment']['value'], 10)
        self.assertAlmostEqual(estimates['raw_violation_packet_count']['value'], -10)
        self.assertEqual(estimates['common_reward_sum']['scene_count'], 2)
        expected_delta_ee = .05 - (.05 + .06 + .075) / 3
        self.assertAlmostEqual(estimates['complete_ee_mbit_per_j']['value'], expected_delta_ee)
        missing = score_rows(metadata, plan, rows[:-1])
        self.assertFalse(missing['policy_cohort_complete_and_scored'])
        self.assertEqual(missing['policies']['A_ep0200']['paired_scene_count'], 1)
        with self.assertRaisesRegex(ValueError, 'duplicated'):
            score_rows(metadata, plan, rows + [deepcopy(rows[-1])])

    def test_outputs_are_secondary_idempotent_and_primary_eligibility_cannot_be_stale(self):
        metadata, plan, rows = paired_fixture()
        metadata.update(smoke=False)
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            for name, value in (('diagnosis_metadata.json', metadata), ('diagnosis_plan.json', plan)):
                (output / name).write_text(json.dumps(value), encoding='utf-8')
            (output / 'episode_results.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
            (output / 'report_zh_TW.md').write_text('PRIMARY COMMON REPORT\n', encoding='utf-8')
            original = {name: (output / name).read_bytes() for name in ('diagnosis_metadata.json', 'diagnosis_plan.json', 'episode_results.jsonl')}
            primary = {'inference_eligibility': {'formal_descriptive_inference_permitted': True}}
            (output / 'supplementary_summary.json').write_text(json.dumps(primary), encoding='utf-8')
            result = run(output, append_report=True)
            self.assertFalse(result['formal_descriptive_inference_permitted'])
            primary['postprocess_provenance'] = {'input_sha256': {name: hashlib.sha256(data).hexdigest() for name, data in original.items()}}
            (output / 'supplementary_summary.json').write_text(json.dumps(primary), encoding='utf-8')
            result = run(output, append_report=True)
            self.assertTrue(result['primary_eligibility_input_hashes_match'])
            self.assertFalse(result['formal_descriptive_inference_permitted'])
            self.assertFalse(result['formal_policy_scope_verified'])
            self.assertEqual((output / 'report_zh_TW.md').read_text(encoding='utf-8').count(BEGIN), 1)
            self.assertTrue((output / 'reward_reference_episode_rescores.csv').is_file())
            self.assertTrue((output / 'reward_reference_paired_sensitivity.csv').is_file())
            self.assertTrue(all((output / name).read_bytes() == data for name, data in original.items()))


if __name__ == '__main__':
    unittest.main()
