"""Zeros and TRAIN strata remain intact in conditional scale summaries."""
from pathlib import Path
import copy
import json
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from diagnostics.summarize_routing_additional_pairs import calibrate_strata,tail_components,candidate_records


def records(group,scene,delta_F=0.,delta_V=0,scope='general'):
    rows=[]
    for cid,F,V,action in [('reference',100.,100,16),('alternative_1',100.+delta_F,100+delta_V,1)]:
        rows.append(dict(schema='episode-rate-calibration-candidate-v1',layer='routing',group=group,source_scene_index=scene,
            source_scene_id=f'scene{scene}',snapshot_id=f'{scope}_{group}_{scene}',candidate_id=cid,reference_candidate_id='reference',
            continuation_id=group,reference_parameters={},F_tail_non_delay=F,whole_episode_violated_packets=V,
            whole_episode_eligible_packets=1000,horizon_seconds=500,terminal=True,first_action_only_changed=True,
            same_state_verified=True,policy_updates=0,action_semantics='routing_choice',first_action={'2':action}))
    return rows


class AdditionalSummaryTests(unittest.TestCase):
    def test_all_zero_pairs_remain_insufficient_not_epsilon_scales(self):
        rows=[r for g in ['A','D'] for scene in [0,3,6] for r in records(g,scene)]
        layers,_=calibrate_strata({'general':rows,'targeted':rows},{'general':6,'targeted':6},{'general':6,'targeted':6},replicates=16)
        for value in layers.values():
            self.assertEqual(value['status'],'INSUFFICIENT');self.assertIsNone(value['K'])
            self.assertEqual(value['train_pair_count'],6);self.assertEqual(value['distribution']['train']['zero_delta_D'],6)

    def test_populations_do_not_pool_general_zeros_with_targeted_nonzero(self):
        general=[r for g in ['A','D'] for scene in [0,3,6] for r in records(g,scene)]
        targeted=[r for g in ['A','D'] for scene in [0,3,6] for r in records(g,scene,10.,10,scope='targeted')]
        layers,_=calibrate_strata({'general':general,'targeted':targeted},{'general':6,'targeted':6},{'general':6,'targeted':6},replicates=16)
        self.assertEqual(layers['general']['status'],'INSUFFICIENT')
        self.assertEqual(layers['targeted']['status'],'CALIBRATED')
        self.assertAlmostEqual(layers['targeted']['K'],1000.)
        self.assertIn('not representative',layers['targeted']['population'])

    def test_incomplete_stratum_does_not_expose_interim_scale_parameters(self):
        partial=[r for scene in [0,3,6] for r in records('A',scene,10.,10)]
        layers,_=calibrate_strata({'general':partial},{'general':6,'targeted':0},{'general':3,'targeted':0},replicates=16)
        self.assertEqual(layers['general']['status'],'PENDING');self.assertIsNone(layers['general']['K'])
        self.assertIsNone(layers['general']['multiplier_initial'])

    def test_tail_uses_intervention_through_original_terminal_and_cohort_counts(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory);rows=[]
            for slot in range(1996,2000):
                rows.append(dict(slot=slot,start=slot*.25,end=(slot+1)*.25,F=slot-1995,B=(slot-1995)*10000.,
                    V=1,N=20,v=1 if slot==1996 else 0,n=20 if slot==1996 else 0))
            (path/'slot_summaries.json').write_text(json.dumps(dict(prefix=dict(V=0,N=0),rows=rows)))
            result=tail_components(path,1998)
            self.assertEqual(result['F_tail'],7.)
            self.assertAlmostEqual(result['observed_cost_tail'],-.05)
            self.assertAlmostEqual(result['observed_cost_from50'],0.)
            rows[-1]['end']=499.5;(path/'slot_summaries.json').write_text(json.dumps(dict(prefix=dict(V=0,N=0),rows=rows)))
            with self.assertRaises(ValueError):tail_components(path,1998)

    def test_missing_slot_and_nonconserving_counts_reject(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)
            rows=[dict(slot=k,start=k*.25,end=(k+1)*.25,F=1.,B=10000.,V=0,N=20,v=0,n=0) for k in [1997,1999]]
            (path/'slot_summaries.json').write_text(json.dumps(dict(prefix=dict(V=0,N=20),rows=rows)))
            with self.assertRaises(ValueError):tail_components(path,1999)


if __name__=='__main__':unittest.main(verbosity=2)
