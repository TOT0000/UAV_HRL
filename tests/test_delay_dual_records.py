from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('delay_dual_records_under_test', REPO/'diagnostics/audit_delay_dual_records.py')
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def step(interval, n, v, *, normalized=False, terminal=False):
    common = {'movement_interval_index': interval, 'mu_delay': 2.0,
              'normalized_delay_cost': v/10, 'terminal': terminal}
    if normalized:
        return {**common, 'deadline_eligible': n, 'deadline_violated': v,
                'cost_scale_packets': 10, 'delay_term': -2*v/10,
                'lambda_ee': .5, 'reward_actual': 5-2*v/10,
                'energy_j': 4, 'complete_mbits': 9, 'energy_term': -2,
                'c9_term': -1, 'com_term': -1}
    return {**common, 'deadline_eligible_count': n, 'deadline_violated_count': v,
            'delay_cost_scale_packets': 10, 'weighted_delay_cost': 2*v/10,
            'lambda_EE': .5, 'final_training_reward': 5-2*v/10,
            'E_move_J': 4, 'B_Mbit': 9, 'lambda_EE_times_E_move': 2,
            'penalties': {'c9': {'deduction': 1}, 'com': {'deduction': 1}}}


class RawPopulationAuditTests(unittest.TestCase):
    def test_normalized_and_training_schema_equivalent_with_zero_population(self):
        first = audit.scan_records([step(0, 10, 2), step(1, 0, 0)])
        second = audit.scan_records([step(0, 10, 2, normalized=True), step(1, 0, 0, normalized=True)])
        self.assertEqual(first, second)
        self.assertEqual(first['N'], 10)
        self.assertEqual(first['V'], 2)
        self.assertEqual(first['zero_N_intervals'], 1)
        self.assertEqual(first['max_delay_residual'], 0)

    def test_branch_population_uses_prefix_and_tail_not_sum_of_rounded_dvp(self):
        prefix = audit.scan_records([step(0, 3, 1), step(1, 1, 1)])
        tail = audit.scan_records([step(2, 100, 0)], start=2)
        whole_N = prefix['prefix_N'][2] + tail['N']
        whole_V = prefix['prefix_V'][2] + tail['V']
        self.assertEqual((whole_N, whole_V), (104, 2))
        self.assertAlmostEqual(whole_V/whole_N, 2/104)

    def test_invalid_populations_and_interval_order_are_rejected(self):
        for records in ([step(0, 1, 2)], [step(0, 2.5, 1)], [step(1, 1, 1)],
                        [step(0, 1, 0), step(0, 1, 0)], [step(0, 1, 1, terminal=True)]):
            with self.subTest(records=records), self.assertRaises(ValueError):
                audit.scan_records(records)
        valid_terminal = audit.scan_records([step(499, 1, 1, terminal=True)], start=499)
        self.assertEqual(valid_terminal['terminal_count'], 1)

    def test_dvp_field_is_never_used_to_reconstruct_integer_counts(self):
        row = step(0, 101, 3)
        row['system_dvp'] = .9
        result = audit.scan_records([row])
        self.assertEqual((result['N'], result['V']), (101, 3))
        self.assertAlmostEqual(result['dvp'], 3/101)


class PersistedEvidenceTests(unittest.TestCase):
    def test_performance_scan_checks_later_episodes_and_nested_td_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'performance.jsonl'
            base = {'mu_delay_used': 0, 'mu_delay_after_episode': .1,
                    'system_eligible_packets': 10, 'system_violated_packets': 2}
            path.write_text('\n'.join(json.dumps({**base, 'episode': i,
                **({'intervals': [{'q1': 5, 'critic_1_loss': 7, 'td_error': .25}]} if i == 2 else {})})
                for i in (1, 2)), encoding='utf8')
            episodes, info = audit.scan_performance(path, 2)
            self.assertEqual(len(episodes), 2)
            self.assertEqual(info['saved_metric_fields']['$.intervals[].td_error']['kind'], 'td_error')
            self.assertEqual(info['saved_metric_fields']['$.intervals[].critic_1_loss']['numeric_value_distribution']['n'], 1)
            self.assertFalse(any(name.endswith('.q1') for name in info['saved_metric_fields']))

    def test_performance_scan_rejects_missing_or_duplicate_committed_episodes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'performance.jsonl'
            row = {'episode': 1, 'mu_delay_used': 0, 'mu_delay_after_episode': .1,
                   'system_eligible_packets': 10, 'system_violated_packets': 2}
            path.write_text(json.dumps(row)+'\n', encoding='utf8')
            with self.assertRaisesRegex(ValueError, 'coverage'):
                audit.scan_performance(path, 2)
            path.write_text((json.dumps(row)+'\n')*2, encoding='utf8')
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                audit.scan_performance(path, 2)

    def test_history_transaction_sha_and_count_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            run, out = Path(tmp)/'run', Path(tmp)/'out'
            run.mkdir()
            csv_bytes = b'episode,reward\n1,10\n'
            jsonl_bytes = b'{"episode":1,"reward":10}\n'
            (run/'training_history.csv').write_bytes(csv_bytes)
            (run/'training_history.jsonl').write_bytes(jsonl_bytes)
            (run/'resolved_config.json').write_text('{}', encoding='utf8')
            commit = {'row_count': 1, 'last_episode': 1,
                      'csv_sha256': hashlib.sha256(csv_bytes).hexdigest(),
                      'jsonl_sha256': hashlib.sha256(jsonl_bytes).hexdigest()}
            (run/'training_history_commit.json').write_text(json.dumps(commit), encoding='utf8')
            self.assertEqual(len(audit.committed_history(run, out, 'A')[0]), 1)
            (run/'training_history.csv').write_bytes(csv_bytes + b'2,20\n')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                audit.committed_history(run, out, 'A')
            (run/'training_history.csv').write_bytes(csv_bytes)
            commit['row_count'] = 2
            (run/'training_history_commit.json').write_text(json.dumps(commit), encoding='utf8')
            with self.assertRaisesRegex(ValueError, 'row count'):
                audit.committed_history(run, out, 'A')


if __name__ == '__main__':
    unittest.main()
