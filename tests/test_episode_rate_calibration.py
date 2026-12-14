import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from diagnostics.calibrate_episode_rate_global import (
    CANDIDATE_SCHEMA, TRAIN, balanced_scales, calibrate_layer,
    paired_differences, rescale_parameters, route_provenance,
)


def route_rows(scenes=TRAIN, delta_v=10, delta_f=1.0):
    rows=[]
    for scene in scenes:
        for candidate,receiver,f,v in [('reference',16,3.0,30),('alternative',2,3.0-delta_f,30-delta_v)]:
            rows.append(dict(schema=CANDIDATE_SCHEMA,layer='routing',group='A',
                             source_scene_index=scene,source_scene_id=f'scene{scene}',snapshot_id=f's{scene}',
                             candidate_id=candidate,reference_candidate_id='reference',continuation_id='frozen',
                             reference_parameters={'mu':2.0},F_tail_non_delay=f,
                             whole_episode_eligible_packets=100,whole_episode_violated_packets=v,
                             horizon_seconds=500,terminal=True,first_action_only_changed=True,
                             same_state_verified=True,policy_updates=0,action_semantics='routing_choice',
                             first_action={'0':receiver}))
    return rows


class EpisodeRateCalibrationTests(unittest.TestCase):
    def test_train_only_and_validation_cannot_change_parameters_or_bootstrap(self):
        train=route_rows()
        first,_,draws=calibrate_layer(train,'routing',replicates=64)
        validation=route_rows((1,2,4),delta_v=1,delta_f=1000000.0)
        second,_,other=calibrate_layer(train+validation,'routing',replicates=64)
        self.assertEqual(first['status'],'CALIBRATED')
        self.assertAlmostEqual(first['K'],10.)
        for field in ['K','multiplier_initial','multiplier_eta','bootstrap']:
            self.assertEqual(first[field],second[field])
        self.assertEqual(draws,other)
        self.assertFalse(second['fixed_K_validation']['K_reselected'])

    def test_zero_cost_sensitivity_is_insufficient_not_a_large_epsilon_scale(self):
        result,_,draws=calibrate_layer(route_rows(delta_v=0),'routing',replicates=64)
        self.assertEqual(result['status'],'INSUFFICIENT')
        self.assertIsNone(result['K'])
        self.assertEqual(result['distribution']['train']['zero_delta_D'],3)
        self.assertTrue(all(r['K'] is None for r in draws))

    def test_near_zero_cost_sensitivity_is_insufficient(self):
        rows=route_rows(delta_v=1)
        for row in rows:row['whole_episode_eligible_packets']=10000000
        result,_,_=calibrate_layer(rows,'routing',replicates=64)
        self.assertEqual(result['status'],'INSUFFICIENT')
        self.assertIsNone(result['K'])

    def test_each_observed_train_group_must_cover_all_train_scenes(self):
        rows=route_rows();rows[0]['group']=rows[1]['group']='D'
        result,_,_=calibrate_layer(rows,'routing',replicates=64)
        self.assertEqual(result['status'],'INSUFFICIENT')
        self.assertTrue(any('each observed' in x for x in result['reasons']))

    def test_same_state_contract_and_actions_are_enforced(self):
        for field,value in [('continuation_id','different'),('reference_parameters',{}),
                            ('first_action',{'0':16}),('whole_episode_eligible_packets',0)]:
            rows=route_rows();rows[1][field]=value
            with self.subTest(field=field),self.assertRaises(ValueError):
                paired_differences(rows,'routing')
        rows=route_rows();rows[1]['first_action']=[0.]*48
        with self.assertRaisesRegex(ValueError,'sender/receiver'):
            paired_differences(rows,'routing')

    def test_physical_scene_alias_cannot_leak_across_splits(self):
        rows=route_rows()+route_rows((1,))
        for row in rows[-2:]:row['source_scene_id']='scene0'
        with self.assertRaisesRegex(ValueError,'alias'):
            paired_differences(rows,'routing')

    def test_snapshot_median_and_scene_weights_do_not_pool_unequal_pair_counts(self):
        pairs=[]
        for scene,f,n in [(0,1.,100),(3,5.,1),(6,9.,1)]:
            for i in range(n):
                pairs.append(dict(source_scene_index=scene,group='A',snapshot_id=f's{scene}',
                                  delta_F=f,delta_D=.1,reference_D=.3))
        result=balanced_scales(pairs)
        self.assertEqual(result['F_scale'],5.)
        self.assertEqual(result['D_scale'],.1)

    def test_coordinate_rescaling_preserves_signed_reward_and_projected_dual_path(self):
        K,mu,eta=10.,.3,.2
        scaled=rescale_parameters(K,mu,eta,7.)
        mu_scaled=scaled['multiplier_initial']
        for residual,cost in [(.2,.1),(-.7,-.3),(.1,.05),(-.2,-.1)]:
            self.assertAlmostEqual(4.-mu*K*cost,4.-mu_scaled*scaled['K']*cost)
            mu=max(0.,mu+eta*residual)
            mu_scaled=max(0.,mu_scaled+scaled['multiplier_eta']*residual)
            self.assertAlmostEqual(K*mu,scaled['K']*mu_scaled)
        # An N=0 episode is skipped by the caller; skipping leaves both coordinates unchanged.
        self.assertAlmostEqual(K*mu,scaled['K']*mu_scaled)

    def test_route_external_proof_and_raw_record_reconciliation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);pair=root/'pair';evidence=pair/'execution_evidence';evidence.mkdir(parents=True)
            runtime=root/'cpu';checkpoint=root/'model';checkpoint.write_bytes(b'unchanged')
            records=route_rows((0,))
            for record in records:record['reference_service_verified']=True
            def put(path,value):path.write_text(json.dumps(value),encoding='utf-8')
            put(root/'plan.json',dict(schema='routing-rate-calibration-collection-v2',runtime=str(runtime),pairs=[dict(pair_id='pair',directory=str(pair))]))
            put(root/'collection_manifest.json',dict(status='COMPLETED',completed_pairs=1))
            put(pair/'pair_result.json',dict(status='COMPLETED',baseline_replay_exact=True,external_rng_pair_exact=True,
                                           torch_version='2.13.0+cpu',records=records,
                                           source_checkpoint_sha256={str(checkpoint):hashlib.sha256(b'unchanged').hexdigest()}))
            put(pair/'runtime_proof.json',dict(torch_version='2.13.0+cpu',cuda_compiled=False,torch_version_cuda=None,
                                              path=str(runtime),program=['collector','--pair-id','pair']))
            put(evidence/'process_result.json',dict(exit_code=0));(evidence/'stderr.log').write_bytes(b'')
            path=root/'route_records.jsonl';path.write_text('\n'.join(json.dumps(r) for r in records),encoding='utf-8')
            audits,hashes=route_provenance(path)
            self.assertEqual(audits[0]['status'],'EXTERNAL_EXIT_AND_REPLAY_VERIFIED')
            self.assertIn(str(path.resolve()),hashes)
            put(evidence/'process_result.json',dict(exit_code=3221225477))
            with self.assertRaisesRegex(ValueError,'failed'):
                route_provenance(path)
            put(evidence/'process_result.json',dict(exit_code=0))
            records[0]['F_tail_non_delay']+=1
            path.write_text('\n'.join(json.dumps(r) for r in records),encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'does not match'):
                route_provenance(path)


if __name__=='__main__':unittest.main()
