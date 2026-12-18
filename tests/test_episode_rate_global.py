"""Causal math, context relabelling, signed replay and legacy equivalence."""
from __future__ import annotations
import importlib.util
from pathlib import Path
import sys
import unittest
import numpy as np

REPO=Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0,str(REPO))

from episode_rate_global import (
    EPISODE_RATE_GLOBAL_MODE, RATE_REPLAY_FIELDS, EpisodeRateLedger, RateContextScales,
    aggregate_interval, append_movement_context, append_routing_context, context_metadata,
    signed_rate_cost,
)
from utils_update_v2 import ReplayBufferJoint, ReplayBufferEpisodeRateRouting


class CausalRateMathTests(unittest.TestCase):
    def test_exact_five_percent_and_terminal_empty_slots_telescope_to_zero(self):
        ledger=EpisodeRateLedger()
        steps=[ledger.advance(0,1,1),ledger.advance(1,0,19),ledger.advance(2,0,0),ledger.advance(3,0,0,terminal=True)]
        self.assertAlmostEqual(sum(r.signed_c for r in steps),0,places=14)
        self.assertAlmostEqual(aggregate_interval(steps).signed_c,0,places=14)
        self.assertEqual((ledger.V,ledger.N),(1,20))
        self.assertEqual(steps[-1].terminal_adjustment,-.05)

    def test_empty_episode_has_no_terminal_bonus_and_updates_are_causal(self):
        ledger=EpisodeRateLedger()
        first=ledger.advance(0,0,0)
        self.assertEqual(first.signed_c,0)
        end=ledger.advance(1,0,0,terminal=True)
        self.assertEqual(end.signed_c,0)
        self.assertEqual(end.terminal_adjustment,0)
        with self.assertRaises(ValueError):
            ledger.advance(2,0,1)

    def test_new_timely_packets_can_reduce_rate_and_produce_negative_cost(self):
        ledger=EpisodeRateLedger()
        first=ledger.advance(0,1,2)
        second=ledger.advance(1,0,8)
        self.assertEqual(first.signed_c,.5)
        self.assertAlmostEqual(second.signed_c,-.4)
        self.assertEqual((second.pre_V,second.pre_N,second.post_V,second.post_N),(1,2,1,10))
        self.assertEqual(signed_rate_cost(1,2,1,10),second.signed_c)

    def test_canonical_event_increments_cannot_replace_deadline_cohort_counts(self):
        ledger=EpisodeRateLedger()
        ledger.advance(0,0,10)
        with self.assertRaises(ValueError):
            ledger.advance(1,2,0)
        self.assertEqual((ledger.V,ledger.N,ledger.next_slot_index),(0,10,1))

    def test_four_slot_aggregation_and_resume_match_uninterrupted_ledger(self):
        counts=[(1,10),(0,5),(2,10),(0,0),(0,4),(1,8),(0,3),(0,0)]
        uninterrupted=EpisodeRateLedger();rows=[]
        for slot,(v,n) in enumerate(counts):
            rows.append(uninterrupted.advance(slot,v,n,terminal=slot==7))
        partial=EpisodeRateLedger()
        for slot,(v,n) in enumerate(counts[:3]):partial.advance(slot,v,n)
        restored=EpisodeRateLedger.from_state_dict(partial.state_dict())
        for slot,(v,n) in enumerate(counts[3:],3):
            self.assertEqual(restored.advance(slot,v,n,terminal=slot==7),rows[slot])
        self.assertEqual(restored.state_dict(),uninterrupted.state_dict())
        interval_cost=sum(aggregate_interval(rows[i:i+4]).signed_c for i in (0,4))
        self.assertAlmostEqual(interval_cost,4/40-.05)
        with self.assertRaises(ValueError):aggregate_interval(rows[1:5])
        with self.assertRaises(ValueError):EpisodeRateLedger.from_state_dict({**partial.state_dict(),'signed_cost_sum':99})

    def test_context_scaling_is_fixed_invertible_and_never_clipped(self):
        scales=RateContextScales()
        m=append_movement_context(np.array([7.,8.]),1500000,2000000,30000,.002,scales)
        r=append_routing_context(np.array([7.,8.]),1500000,2000000,30000,scales,remaining_time=.75)
        np.testing.assert_array_equal(m[-4:],[15,20,3,2])
        np.testing.assert_array_equal(r[-4:],[15,20,3,.75])
        self.assertEqual(m[-4]*scales.count_scale,1500000)
        self.assertFalse(context_metadata()['clipping'])
        for invalid in (0,-1,float('nan')):
            with self.assertRaises(ValueError):RateContextScales(count_scale=invalid)

    def test_routing_known_clock_is_required_bounded_and_explicit_in_schema(self):
        with self.assertRaises(TypeError):append_routing_context(np.zeros(2),0,0,0)
        for remaining in (-.1,1.1,float('nan')):
            with self.assertRaises(ValueError):append_routing_context(np.zeros(2),0,0,0,remaining_time=remaining)
        metadata=context_metadata()
        self.assertEqual(metadata['routing_schema'],'routing-episode-rate-context-v2')
        self.assertEqual(len(metadata['routing_features']),4)
        self.assertEqual(metadata['routing_features'][-1]['name'],'episode_remaining_time_fraction')

    def test_bad_raw_counts_slot_order_and_terminal_state_are_rejected(self):
        for preV,preN,postV,postN in ((0,0,2,1),(1,2,0,3),(0,2,1,2),(0,0,.5,1)):
            with self.assertRaises(ValueError):signed_rate_cost(preV,preN,postV,postN)
        with self.assertRaises(ValueError):EpisodeRateLedger().advance(1,0,1)


def add_joint(replay, *, terminal=False, pre=(1,10), post=(1,20)):
    state=append_movement_context(np.array([4.,5.],dtype=np.float32),*pre,9.,.9)
    next_state=append_movement_context(np.array([6.,7.],dtype=np.float32),*post,9.,.9)
    cost=signed_rate_cost(*pre,*post,terminal=terminal)
    replay.add(state,np.array([.2],dtype=np.float32),next_state,done=terminal,
        delivered_mbits=2.,total_mobility_energy=1.,c9_penalty=0.,c10_penalty=0.,com_range_penalty=0.,
        deadline_eligible_count=post[1]-pre[1],deadline_violated_count=post[0]-pre[0],
        rate_signed_cost=cost,rate_pre_V=pre[0],rate_pre_N=pre[1],rate_post_V=post[0],rate_post_N=post[1])


class ReplayRateTests(unittest.TestCase):
    def test_augmented_canonical_state_preserves_authoritative_role_projection(self):
        from centralized_movement import MOVEMENT_STATE_DIM, JOINT_ACTION_DIM, movement_mask_from_state, project_joint_action
        base=np.zeros(MOVEMENT_STATE_DIM,dtype=np.float32)
        action=np.linspace(-.8,.8,JOINT_ACTION_DIM,dtype=np.float32)
        expected_mask=movement_mask_from_state(base)
        expected_action=project_joint_action(action,movement_mask=expected_mask)
        replay=ReplayBufferJoint(MOVEMENT_STATE_DIM+4,JOINT_ACTION_DIM,max_size=1,delay_cost_mode=EPISODE_RATE_GLOBAL_MODE,episode_rate_K=10)
        state=append_movement_context(base,0,0,1,.001)
        next_state=append_movement_context(base,1,20,1,.001)
        replay.add(state,action,next_state,True,1,1,0,0,0,deadline_eligible_count=20,deadline_violated_count=1,
            rate_signed_cost=0.,rate_pre_V=0,rate_pre_N=0,rate_post_V=1,rate_post_N=20)
        sampled=replay.sample(1,0,1,td3_delay_cost_enabled=True,include_movement_masks=True)
        np.testing.assert_array_equal(sampled[1].numpy()[0],expected_action)
        np.testing.assert_array_equal(sampled[5].numpy()[0],expected_mask)
        np.testing.assert_array_equal(sampled[6].numpy()[0],expected_mask)

    def test_joint_sample_relabels_both_contexts_and_reward_without_mutating_storage(self):
        replay=ReplayBufferJoint(6,1,max_size=2,delay_cost_mode=EPISODE_RATE_GLOBAL_MODE,episode_rate_K=10)
        add_joint(replay,terminal=True)
        before=replay.state.copy()
        sampled=replay.sample(1,current_lambda=.25,gamma=1,td3_delay_cost_enabled=True,mu_delay=.75)
        self.assertAlmostEqual(sampled[3].item(),2-.25-.75*10*(-.1),places=6)
        np.testing.assert_allclose(sampled[0].numpy()[0,-4:],[1e-5,1e-4,7.5/10000,.25/.001],rtol=1e-7)
        np.testing.assert_allclose(sampled[2].numpy()[0,-4:],[1e-5,2e-4,7.5/10000,.25/.001],rtol=1e-7)
        np.testing.assert_array_equal(replay.state,before)
        self.assertEqual(replay.rate_pre_V.dtype,np.dtype('int64'))
        self.assertEqual(replay.rate_signed_cost.dtype,np.dtype('float64'))
        self.assertTrue(set(RATE_REPLAY_FIELDS)<=set(replay.checkpoint_fields))
        self.assertTrue(replay.rate_terminal[0,0])
        with self.assertRaises(ValueError):replay.sample(1,0,1,episode_rate_K=20)
        with self.assertRaises(ValueError):replay.sample(1,0,.99,td3_delay_cost_enabled=True)

    def test_fixed_effective_multiplier_is_invariant_under_K_reparameterization(self):
        outputs=[]
        for K,mu in ((10,.6),(30,.2)):
            replay=ReplayBufferJoint(6,1,max_size=1,delay_cost_mode=EPISODE_RATE_GLOBAL_MODE,episode_rate_K=K)
            add_joint(replay)
            batch=replay.sample(1,current_lambda=.4,gamma=1,td3_delay_cost_enabled=True,mu_delay=mu)
            outputs.append(batch)
        np.testing.assert_array_equal(outputs[0][3].numpy(),outputs[1][3].numpy())
        np.testing.assert_array_equal(outputs[0][0].numpy(),outputs[1][0].numpy())
        np.testing.assert_array_equal(outputs[0][2].numpy(),outputs[1][2].numpy())

    def test_routing_signed_cost_and_reward_share_the_same_row_and_relabel_contexts(self):
        replay=ReplayBufferEpisodeRateRouting(6,3,max_size=2,episode_rate_K=20)
        before=append_routing_context(np.array([1.,2.],dtype=np.float32),1,2,99.,remaining_time=1.)
        after=append_routing_context(np.array([3.,4.],dtype=np.float32),1,10,99.,remaining_time=.75)
        replay.add(before,1,after,17.,terminal=False,rate_signed_cost=-.4,rate_pre_V=1,rate_pre_N=2,rate_post_V=1,rate_post_N=10,
            sender_id=0,slot_index=7,episode_id=2,action_mask=[True,True,False],next_action_mask=[False,True,False])
        s,a,ns,reward,cost,nd,mask,nmask=replay.sample_with_masks(2,current_lambda_cost=.5)
        self.assertTrue((reward.numpy()==17).all());self.assertTrue((cost.numpy()==-8).all())
        self.assertTrue((a.numpy()==1).all());self.assertTrue((nd.numpy()==1).all())
        np.testing.assert_allclose(s.numpy()[:,-4:],[[1e-5,2e-5,.001,1.]]*2)
        np.testing.assert_allclose(ns.numpy()[:,-4:],[[1e-5,1e-4,.001,.75]]*2)
        np.testing.assert_array_equal(mask.numpy(),[[True,True,False]]*2)
        np.testing.assert_array_equal(nmask.numpy(),[[False,True,False]]*2)
        self.assertEqual(set(replay.all_fields),set(replay.checkpoint_fields))
        self.assertEqual(replay.sender_id[0],0);self.assertEqual(replay.slot_index[0],7)

    def test_multiple_senders_share_one_ledger_cost_without_multiplying_global_statistics(self):
        ledger=EpisodeRateLedger();step=ledger.advance(0,1,10)
        replay=ReplayBufferEpisodeRateRouting(5,4,max_size=8,episode_rate_K=10)
        for sender in range(3):
            before=append_routing_context(np.array([sender],dtype=np.float32),step.pre_V,step.pre_N,0,remaining_time=1.)
            after=append_routing_context(np.array([sender+10],dtype=np.float32),step.post_V,step.post_N,0,remaining_time=.9995)
            replay.add(before,sender,after,2+sender,False,rate_signed_cost=step.signed_c,
                rate_pre_V=step.pre_V,rate_pre_N=step.pre_N,rate_post_V=step.post_V,rate_post_N=step.post_N,
                sender_id=sender,slot_index=0,episode_id=0)
        self.assertEqual(replay.size,3)
        self.assertEqual(ledger.next_slot_index,1)
        self.assertEqual(ledger.signed_cost_sum,.1)
        sampled=replay.sample_with_masks(8,current_lambda_cost=.7)
        np.testing.assert_array_equal(sampled[4].numpy(),np.ones((8,1),dtype=np.float32))
        np.testing.assert_array_equal(sampled[2].numpy()[:,0]-sampled[0].numpy()[:,0],np.full(8,10,dtype=np.float32))
        self.assertEqual(replay.path_cost_total_added,0)

    def test_legacy_replay_is_bit_identical_to_archived_implementation(self):
        archived=REPO.parent/'results/episode_rate_global/implementation_baseline_20261209/utils_update_v2.py'
        if not archived.is_file():self.skipTest('one-time baseline archive unavailable')
        spec=importlib.util.spec_from_file_location('archived_joint_replay_for_compatibility',archived)
        baseline=importlib.util.module_from_spec(spec);spec.loader.exec_module(baseline)
        buffers=[module.ReplayBufferJoint(3,2,max_size=3,rng=np.random.default_rng(701),record_llm_reward=True,record_potential_shaping=True)
                 for module in (baseline,sys.modules['utils_update_v2'])]
        for i in range(5):
            for replay in buffers:
                replay.add(np.full(3,i,dtype=np.float32),np.full(2,i/5,dtype=np.float32),np.full(3,i+1,dtype=np.float32),
                    i==4,3+i,2+i,.1*i,.2*i,.3*i,ratio_objective_reward=.5*i,
                    deadline_eligible_count=10+i,deadline_violated_count=i,llm_extra_reward=.2*i,potential_shaping=.3*i)
        self.assertEqual(buffers[0].all_fields,buffers[1].all_fields)
        for name in buffers[0].all_fields:np.testing.assert_array_equal(getattr(buffers[0],name),getattr(buffers[1],name))
        for mode in ('dinkelbach','ratio'):
            for enabled in (True,False):
                samples=[replay.sample(7,.3,.95,reward_mode=mode,td3_delay_cost_enabled=enabled,mu_delay=.7,delay_cost_scale_packets=10,
                    llm_reward_beta=.4,potential_shaping_enabled=True,c10_penalty_enabled=True) for replay in buffers]
                for old,new in zip(*samples):np.testing.assert_array_equal(old.numpy(),new.numpy())
        alias=ReplayBufferJoint(1,1,delay_cost_mode='legacy',max_size=1)
        self.assertEqual(alias.delay_cost_mode,'legacy_packet_count')
        self.assertFalse(set(RATE_REPLAY_FIELDS)&set(alias.all_fields))


if __name__=='__main__':
    unittest.main(verbosity=2)
