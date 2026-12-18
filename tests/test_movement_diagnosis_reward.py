import copy
import math
import unittest

import numpy as np
import torch

from HRL_task_aware import _interval_reward
from movement_diagnosis_reward import (
    record_to_reward_components,
    summarize_discounted_records,
)
from utils_update_v2 import ReplayBufferJoint


def actual_step_record(
    *, step=0, terminal=False, c10_enabled=False, potential_enabled=True,
    delay_enabled=True, llm_raw=0.0, llm_beta=0.0,
    potential=0.0, intrinsic=0.0,
):
    """Build records from the real online reward function, never a second reward."""

    raw = {"c9_penalty_mean": 0.123456789, "c10_penalty_mean": 0.234567891, "com_range_penalty_mean": 0.345678912}
    b, energy, lam, mu, scale, eligible, violated = 1.234567891, 123.4567891, 0.00023456789, 0.31415926, 10.0, 100, 7
    interval = _interval_reward(
        b, energy, lam, raw, task_potential_enabled=potential_enabled,
        c10_penalty_enabled=c10_enabled, td3_delay_cost_enabled=delay_enabled,
        deadline_violated_count=violated, mu_delay=mu, delay_cost_scale_packets=scale,
    )
    shaped = interval + llm_beta * llm_raw + potential + intrinsic
    weighted_delay = mu * violated / scale if delay_enabled else 0.0
    penalties = {}
    for name, key in (('c9', 'c9_penalty_mean'), ('c10', 'c10_penalty_mean'), ('com', 'com_range_penalty_mean')):
        enabled = potential_enabled and (name != 'c10' or c10_enabled)
        penalties[name] = {'raw': raw[key], 'configured_weight': 1.0, 'enabled': enabled, 'deduction': raw[key] if enabled else 0.0}
    return {
        'method_id': 'td3_dinkelbach', 'movement_interval_index': step,
        'B_Mbit': b, 'E_move_J': energy, 'lambda_EE': lam,
        'lambda_EE_times_E_move': lam * energy,
        'deadline_eligible_count': eligible, 'deadline_violated_count': violated,
        'mu_delay': mu, 'delay_cost_scale_packets': scale,
        'td3_delay_cost_enabled': delay_enabled,
        'normalized_delay_cost': violated / scale, 'weighted_delay_cost': weighted_delay,
        'ee_objective_term': b - lam * energy,
        'reward_before_constraint_penalties': b - lam * energy,
        'penalties': penalties,
        'c9_raw_mean': raw['c9_penalty_mean'], 'c10_raw_mean': raw['c10_penalty_mean'], 'com_raw_mean': raw['com_range_penalty_mean'],
        'applied_constraint_penalty': sum(x['deduction'] for x in penalties.values()),
        'movement_reward_after_constraints': interval,
        'llm_extra_reward': llm_raw, 'llm_reward_beta': llm_beta,
        'llm_extra_reward_weighted': llm_beta * llm_raw,
        'potential_shaping': potential, 'rnd_weighted_bonus': intrinsic,
        'final_training_reward': shaped, 'final_replay_reward': shaped,
        'terminal': terminal,
    }


class MovementDiagnosisRewardTest(unittest.TestCase):
    def test_full_reward_reconciles_real_online_path_and_c10_is_diagnostic(self):
        record = actual_step_record()
        before = copy.deepcopy(record)
        parts = record_to_reward_components(record)
        self.assertEqual(record, before)
        self.assertEqual(parts['reward_actual'], record['final_training_reward'])
        self.assertNotEqual(parts['reward_actual'], record['reward_before_constraint_penalties'])
        self.assertEqual(parts['c10_term'], 0.0)
        self.assertGreater(parts['c10_raw_mean'], 0.0)
        self.assertAlmostEqual(parts['reward_reconstructed'], parts['reward_actual'], places=14)
        self.assertTrue(parts['reconciliation_passed'])
        self.assertEqual(parts['reward_scaling_factor'], 1.0)
        self.assertFalse(parts['reward_clipping_applied'])

    def test_optional_geometry_delay_and_every_additive_shaping_are_accounted(self):
        for c10 in (False, True):
            for geometry in (False, True):
                for delay in (False, True):
                    with self.subTest(c10=c10, geometry=geometry, delay=delay):
                        record = actual_step_record(c10_enabled=c10, potential_enabled=geometry, delay_enabled=delay, llm_raw=-0.8, llm_beta=0.25, potential=0.123, intrinsic=0.04)
                        parts = record_to_reward_components(record)
                        self.assertTrue(parts['reconciliation_passed'])
                        self.assertAlmostEqual(parts['llm_term'], -0.2)
                        self.assertEqual(parts['potential_term'], 0.123)
                        self.assertEqual(parts['intrinsic_term'], 0.04)
                        self.assertIsNone(parts['reward_replay_float32_reconstructed'])
                        self.assertTrue(parts['replay_intrinsic_requires_runtime'])

    def test_float32_diagnostic_matches_actual_replay_reconstruction_exactly(self):
        for c10 in (False, True):
            for geometry in (False, True):
                record = actual_step_record(c10_enabled=c10, potential_enabled=geometry, llm_raw=0.01234567, llm_beta=0.23456789, potential=-0.07890123)
                parts = record_to_reward_components(record)
                replay = ReplayBufferJoint(2, 48, max_size=1, record_llm_reward=True, record_potential_shaping=True)
                replay.device = torch.device('cpu')
                replay.add(
                    np.zeros(2), np.zeros(48), np.ones(2), done=False,
                    delivered_mbits=record['B_Mbit'], total_mobility_energy=record['E_move_J'],
                    c9_penalty=record['c9_raw_mean'], c10_penalty=record['c10_raw_mean'], com_range_penalty=record['com_raw_mean'],
                    current_movement_mask=np.ones(16, dtype=bool), next_movement_mask=np.ones(16, dtype=bool),
                    deadline_eligible_count=100, deadline_violated_count=7,
                    llm_extra_reward=record['llm_extra_reward'], potential_shaping=record['potential_shaping'],
                )
                actual = replay._reward_numpy(
                    np.asarray([0]), current_lambda=record['lambda_EE'], gamma=1.0,
                    task_potential_enabled=geometry, c10_penalty_enabled=c10,
                    td3_delay_cost_enabled=True, mu_delay=record['mu_delay'], delay_cost_scale_packets=10.0,
                    llm_reward_beta=record['llm_reward_beta'], potential_shaping_enabled=True,
                )[0, 0]
                self.assertEqual(parts['reward_replay_float32_reconstructed'], float(actual))

    def test_reference_rescores_without_relabeling_actual_reward(self):
        record = actual_step_record(llm_raw=0.3, llm_beta=0.5, potential=-0.2)
        before = copy.deepcopy(record)
        ref = {'lambda_ee': 0.0, 'mu_delay': 0.0, 'cost_scale_packets': 20.0, 'weights': {'c9': 0.0, 'c10': 0.0, 'com_range': 0.0}}
        parts = record_to_reward_components(record, reference=ref)
        self.assertEqual(record, before)
        self.assertEqual(parts['reward_actual'], record['final_training_reward'])
        self.assertEqual(parts['lambda_ee'], record['lambda_EE'])
        self.assertEqual(parts['reference_lambda_ee'], 0.0)
        self.assertAlmostEqual(parts['reference_reward_reconstructed'], record['B_Mbit'] + 0.15 - 0.2)
        self.assertGreater(parts['reference_reward_reconstructed'], parts['reward_actual'])

    def test_actual_reward_disagreement_is_visible_not_repaired(self):
        record = actual_step_record()
        record['final_training_reward'] += 0.5
        record['final_replay_reward'] += 0.5
        parts = record_to_reward_components(record)
        self.assertFalse(parts['reconciliation_passed'])
        self.assertAlmostEqual(parts['reconciliation_residual'], 0.5)
        self.assertEqual(parts['reward_actual'], record['final_training_reward'])

    def test_wrong_intermediate_components_and_nonfinite_values_are_rejected(self):
        for key in ('weighted_delay_cost', 'applied_constraint_penalty', 'reward_before_constraint_penalties', 'llm_extra_reward_weighted'):
            record = actual_step_record()
            record[key] += 0.1
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'raw components'):
                record_to_reward_components(record)
        record = actual_step_record()
        record['penalties']['c10']['deduction'] = 0.1
        with self.assertRaisesRegex(ValueError, 'deduction'):
            record_to_reward_components(record)
        record = actual_step_record()
        record['final_training_reward'] = math.nan
        with self.assertRaisesRegex(ValueError, 'finite'):
            record_to_reward_components(record)

    def test_gamma_one_and_discounted_tail_returns_have_no_critic_bootstrap(self):
        records = [actual_step_record(step=i, terminal=i == 3) for i in range(4)]
        gamma_one = summarize_discounted_records(records, gamma=1.0)
        self.assertAlmostEqual(gamma_one['discounted_return'], sum(r['final_training_reward'] for r in records))
        self.assertEqual(gamma_one['terminal_count'], 1)
        self.assertTrue(gamma_one['last_terminal'])
        self.assertFalse(gamma_one['bootstrap_allowed_at_end'])
        self.assertTrue(gamma_one['reward_parameters_frozen'])
        tail = summarize_discounted_records(records, gamma=0.9, start_step=2)
        expected = records[2]['final_training_reward'] + 0.9 * records[3]['final_training_reward']
        self.assertAlmostEqual(tail['discounted_return'], expected)
        self.assertEqual(tail['step_count'], 2)
        self.assertAlmostEqual(tail['complete_mbits'], sum(r['B_Mbit'] for r in records[2:]))

    def test_changing_parameters_are_not_reported_as_frozen(self):
        records = [actual_step_record(step=i, terminal=i == 1) for i in range(2)]
        # Use separate correct, recorded components; no reward recalculation is
        # silently applied to either observed scalar by the summary.
        parts = [record_to_reward_components(record, reference={'lambda_ee': 0.01, 'mu_delay': 0.4}) for record in records]
        parts[1]['mu_delay'] += 0.01
        summary = summarize_discounted_records(parts, gamma=1.0)
        self.assertFalse(summary['reward_parameters_frozen'])
        self.assertTrue(summary['reference_parameters_frozen'])
        self.assertEqual(summary['mu_delay_min'], parts[0]['mu_delay'])
        self.assertEqual(summary['mu_delay_max'], parts[1]['mu_delay'])

    def test_missing_tail_terminal_remains_explicit_and_cross_episode_is_rejected(self):
        unfinished = summarize_discounted_records([actual_step_record()], gamma=1.0)
        self.assertTrue(unfinished['bootstrap_allowed_at_end'])
        with self.assertRaisesRegex(ValueError, 'terminal boundary'):
            summarize_discounted_records([actual_step_record(terminal=True), actual_step_record(step=1)], gamma=1.0)
        with self.assertRaisesRegex(ValueError, 'contiguous'):
            summarize_discounted_records([actual_step_record(step=2)], gamma=1.0)
        with self.assertRaisesRegex(ValueError, 'no movement reward'):
            summarize_discounted_records([], gamma=1.0)


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
