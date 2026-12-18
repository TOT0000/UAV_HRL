import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["PYTORCH_NVML_BASED_CUDA_CHECK"] = "1"
import unittest
import numpy as np
from diagnostics.run_delay_critic_controls import delay_costs, mu_history, scores, tail_sum, evaluate_predictions, TRAIN_SCENES, VALIDATION_SCENES


class DelayControlsTests(unittest.TestCase):
    def test_ratio_increment_telescopes_and_keeps_negative_increment(self):
        costs = delay_costs([1, 0, 1], [10, 20, 10], n_reference=200)
        self.assertLess(costs[1, 1], 0)
        self.assertAlmostEqual(costs[:, 1].sum(), 20 * (2 / 40 - .05))
        self.assertAlmostEqual(costs[:, 0].sum(), .2)

    def test_branch_prefix_not_tail_ratio(self):
        v, n, pv, pn, k = [2, 3], [10, 20], 7, 100, 30
        costs = delay_costs(v, n, prefix_v=pv, prefix_n=pn, n_reference=10 * k)
        self.assertAlmostEqual(costs[:, 1].sum(), k * (12 / 130 - 7 / 100 - .05))
        self.assertNotAlmostEqual(costs[:, 1].sum(), k * (5 / 130 - .05))

    def test_count_surplus_is_separate_target(self):
        costs = delay_costs([1, 0], [10, 100], n_reference=100)
        self.assertAlmostEqual(costs[:, 2].sum(), (1 - .05 * 110) / 10)
        self.assertNotAlmostEqual(costs[:, 1].sum(), costs[:, 2].sum())

    def test_empty_final_population_rejected_and_invalid_counts_rejected(self):
        with self.assertRaisesRegex(ValueError, "N=0"):
            delay_costs([0, 0], [0, 0])
        with self.assertRaises(ValueError):
            delay_costs([2], [1])

    def test_interim_zero_population_can_be_followed_by_eligible(self):
        costs = delay_costs([0, 1], [0, 2], n_reference=10)
        self.assertEqual(costs[0, 1], 0)
        self.assertAlmostEqual(costs[:, 1].sum(), .5 - .05)

    def test_mu_skip_and_used_after_timing(self):
        rows = [dict(system_eligible_packets=100, system_violated_packets=20),
                dict(system_eligible_packets=0, system_violated_packets=0),
                dict(system_eligible_packets=100, system_violated_packets=0)]
        used, after = mu_history(rows, eta=.1)
        np.testing.assert_allclose(used, [0, .015, .015])
        np.testing.assert_allclose(after, [.015, .015, .01])

    def test_relabel_whole_suffix_with_current_mu(self):
        costs = delay_costs([1, 2], [10, 20], n_reference=100)
        data = dict(objective=np.array([3., 4.]), delay_costs=costs,
                    tail_objective=tail_sum([3., 4.]), tail_delay_costs=tail_sum(costs))
        for mu in (.2, 2.):
            np.testing.assert_allclose(tail_sum(scores(data, mu, 'td_fixed')), scores(data, mu, 'td_fixed', tails=True))
        self.assertAlmostEqual(scores(data, 2., 'td_fixed', tails=True)[0], 7 - 2 * .3)

    def test_positive_global_scaling_preserves_label_ranking(self):
        labels = np.array([-2300., -40., 20., 3.])
        np.testing.assert_array_equal(np.argsort(labels), np.argsort(labels / 333.))

    def test_scene_partition_is_disjoint(self):
        self.assertFalse(set(TRAIN_SCENES) & set(VALIDATION_SCENES))
        self.assertEqual(sorted(TRAIN_SCENES + VALIDATION_SCENES), [0, 1, 2, 3, 4, 6])

    def test_ranking_uses_within_state_not_cross_state_correlation(self):
        rows = [dict(snapshot_id='s', scenario_index=1, candidate_id=x) for x in ['actor', 'r1', 'r2']]
        result = evaluate_predictions(np.array([3., 2., 1.]), np.array([1., 2., 5.]), rows)
        self.assertEqual(result['top1_accuracy'], 0)
        self.assertEqual(result['mean_regret'], 4)
        self.assertAlmostEqual(result['mean_spearman'], -1)


if __name__ == '__main__':
    unittest.main()
