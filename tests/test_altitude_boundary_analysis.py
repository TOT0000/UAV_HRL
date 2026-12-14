"""Numeric/statistical contracts only; no policy queries or environment jobs."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'diagnostics'))
from analyze_altitude_boundary import (classify_pair,episode_accounting,scene_cluster_summary,
    state_selection_metrics,validate_population,reward_tolerance,q_tolerance)


def outcome(candidate='actor',reward=0.,q=0.,ee=.001):
    return dict(candidate=candidate,tail_return=reward,q1=q,episode_ee_mbit_per_j=ee)


class AltitudeAnalysisTests(unittest.TestCase):
    def test_five_classes_and_non_discrimination_subtype(self):
        actor=outcome(reward=10.,q=5.)
        self.assertEqual(classify_pair(actor,outcome(reward=12.,q=4.))['primary_class'],'reward_up_q_miss')
        self.assertTrue(classify_pair(actor,outcome(reward=12.,q=5.))['critic_no_discrimination'])
        self.assertEqual(classify_pair(actor,outcome(reward=12.,q=6.))['primary_class'],'reward_up_q_up_actor_miss')
        self.assertEqual(classify_pair(actor,outcome(reward=8.,q=7.,ee=.002))['primary_class'],'ee_up_reward_down')
        self.assertEqual(classify_pair(actor,outcome(reward=10.+1e-8,q=9.))['primary_class'],'reward_tie')
        self.assertEqual(classify_pair(actor,outcome(reward=8.,q=1.))['primary_class'],'one_step_no_reward_improvement')

    def test_tolerances_are_scale_aware_and_predefined(self):
        self.assertEqual(reward_tolerance(0.,0.),1e-6)
        self.assertEqual(reward_tolerance(-1e5,-1e5),.001)
        self.assertAlmostEqual(q_tolerance(100.,100.),1e-4)

    def test_return_tie_does_not_become_successful_identified_top1(self):
        result=state_selection_metrics([outcome(reward=5.,q=10.),outcome('zero',reward=5.+1e-8,q=2.)])
        self.assertFalse(result['return_informative'])
        self.assertIsNone(result['top1_identified'])

    def test_q_tie_is_separate_from_native_return_identifiability(self):
        result=state_selection_metrics([outcome(reward=0.,q=5.),outcome('zero',reward=10.,q=5.+1e-8)])
        self.assertTrue(result['return_informative'])
        self.assertTrue(result['q1_tied'])
        self.assertIsNone(result['top1_identified'])

    def test_selection_regret_uses_all_feasible_candidates_not_one_speed(self):
        result=state_selection_metrics([outcome(reward=0.,q=5.),outcome('zero',reward=5.,q=2.),
            outcome('inward_0p5_mps',reward=10.,q=4.),outcome('inward_1p0_mps',reward=3.,q=3.)])
        self.assertEqual(result['selection_regret'],10.)
        self.assertEqual(result['actor_regret'],10.)
        self.assertEqual(result['q1_selected'],'actor')
        self.assertEqual(result['empirical_best'],'inward_0p5_mps')

    def test_scene_cluster_estimator_equal_weights_scenes_not_snapshots(self):
        rows=[dict(scene=0,value=0.),dict(scene=0,value=2.),dict(scene=1,value=10.)]
        a=scene_cluster_summary(rows,'value',scene_ids=(0,1),replicates=200)
        b=scene_cluster_summary(rows,'value',scene_ids=(0,1),replicates=200)
        self.assertEqual(a['mean'],5.5)
        self.assertEqual(a,b)
        self.assertEqual(a['eligible_scene_count'],2)
        self.assertEqual(a['snapshot_pair_count'],3)

    def test_episode_ee_and_dvp_use_prefix_plus_tail_raw_totals(self):
        result=episode_accounting(dict(B_mbit=100.,energy_j=1000.,V=10,N=100),
            dict(B_mbit=1.,energy_j=10.,V=1,N=1))
        self.assertAlmostEqual(result['episode_ee_mbit_per_j'],101/1010)
        self.assertAlmostEqual(result['episode_dvp'],11/101)
        empty=episode_accounting(dict(B_mbit=0.,energy_j=1.,V=0,N=0),dict(B_mbit=0.,energy_j=1.,V=0,N=0))
        self.assertIsNone(empty['episode_dvp'])

    def test_source_population_rejects_search_and_near_boundary(self):
        base=dict(uid=1,movement_mask=[True]*16,actor_controlled=True,roles=['FOV'],
                  z=150.,z_min=50.,z_max=150.,actor_raw_vertical=.8,time=125.)
        self.assertEqual(validate_population(base)['boundary'],'upper')
        self.assertFalse(validate_population(base)['output_saturated'])
        with self.assertRaises(ValueError):validate_population(dict(base,z=149.9999))
        with self.assertRaises(ValueError):validate_population(dict(base,roles=['Search']))
        with self.assertRaises(ValueError):validate_population(dict(base,actor_controlled=False))
        with self.assertRaises(ValueError):validate_population(dict(base,time=500.))


if __name__=='__main__':unittest.main(verbosity=2)
