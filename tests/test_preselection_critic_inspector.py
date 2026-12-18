"""Offline inspector mechanics; no source model or environment is modified."""
from __future__ import annotations
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
import shutil
import copy
import json
from types import SimpleNamespace
import numpy as np
import torch

REPO=Path(__file__).resolve().parents[1];sys.path.insert(0,str(REPO))
spec=importlib.util.spec_from_file_location('preselection_critic_inspector',REPO/'diagnostics/inspect_preselection_critic.py')
inspector=importlib.util.module_from_spec(spec);spec.loader.exec_module(inspector)
from utils_update_v2 import ReplayBufferJoint
from episode_rate_global import append_movement_context
from centralized_movement import HOVER_ACTION


class FixedActor(torch.nn.Module):
    def forward(self,state):return torch.full((len(state),48),.2,dtype=state.dtype)


class FixedCritic(torch.nn.Module):
    def __init__(self,value):super().__init__();self.value=float(value)
    def forward(self,state,action):return torch.full((len(state),1),self.value,dtype=state.dtype)


class PreselectionCriticInspectorTests(unittest.TestCase):
    def test_end_to_end_inspection_of_temporary_actual_codec_fixture(self):
        import training_checkpoint
        from tests.test_episode_rate_ddqn_checkpoint import EpisodeRateCheckpointTest
        original_model=training_checkpoint.save_model_checkpoint
        original_full=training_checkpoint.save_full_resume_checkpoint
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            def save_model(*args,**kwargs):
                path=original_model(*args,**kwargs)
                shutil.copytree(path,root/'models/ep_0001')
                return path
            def save_full(*args,**kwargs):
                path=original_full(*args,**kwargs)
                shutil.copytree(path,root/'full/ep_0001')
                return path
            fixture=EpisodeRateCheckpointTest('test_actual_factory_model_and_full_checkpoint_roundtrip_after_updates')
            with mock.patch.object(training_checkpoint,'save_model_checkpoint',side_effect=save_model), \
                 mock.patch.object(training_checkpoint,'save_full_resume_checkpoint',side_effect=save_full):
                fixture.test_actual_factory_model_and_full_checkpoint_roundtrip_after_updates()
            # The codec fixture stores a flat test hint; production uses the
            # real nested TD3DelayCostState. Test the inspector against that
            # canonical shape, without changing the original codec fixture.
            from HRL_task_aware import TD3DelayCostState
            full_state_path=root/'full/ep_0001/training_state.pt'
            payload=torch.load(full_state_path,map_location='cpu',weights_only=False)
            dual=TD3DelayCostState.from_config(SimpleNamespace(**payload['formal_config'])).metadata()
            dual['current_mu_delay']=payload['training_state'].pop('mu_delay')
            payload['training_state']['td3_delay_cost_state']=dual
            torch.save(payload,full_state_path)
            for metadata_path in (root/'full/ep_0001/metadata.json',root/'models/ep_0001/metadata.json'):
                metadata=json.loads(metadata_path.read_text(encoding='utf8'))
                metadata['experiment']['td3_delay_cost_state']=copy.deepcopy(dual)
                metadata_path.write_text(json.dumps(metadata),encoding='utf8')
            report=inspector.inspect(root/'full/ep_0001',root/'diagnostic',samples=256)
            self.assertEqual(report['sample_count'],1)
            self.assertEqual(report['gradient_updates'],0)
            self.assertTrue(report['checkpoint_files_unchanged'])
            self.assertTrue(report['offline_networks_unchanged'])
            self.assertTrue(report['process_torch_rng_unchanged'])
            self.assertTrue((root/'diagnostic/samples.npz').is_file())
            with np.load(root/'diagnostic/samples.npz') as sample:
                np.testing.assert_array_equal(sample['source_replay_insertion_numbers'],[1])
                # This codec fixture has one replay row but a synthetic 500-step
                # lifecycle; do not label an inferred insertion as an env step.
                np.testing.assert_array_equal(sample['source_global_movement_steps'],[-1])

    def test_missing_canonical_mu_and_mismatched_metadata_are_rejected(self):
        from HRL_task_aware import TD3DelayCostState
        formal=dict(td3_delay_cost_enabled=True,td3_delay_cost_scale_packets=10.,
                    td3_delay_cost_eta=.05,td3_delay_cost_initial_mu=.1)
        dual=TD3DelayCostState.from_config(SimpleNamespace(**formal)).metadata()
        metadata=dict(experiment=dict(formal_config=formal,lambda_ee=0.,td3_delay_cost_state=copy.deepcopy(dual)))
        payload=dict(training_state=dict(td3_delay_cost_state=copy.deepcopy(dual),current_dinkelbach_lambda=0.))
        result=inspector.checkpoint_parameters(payload,metadata)
        self.assertEqual(result['movement_mu_delay'],.1)
        bad=copy.deepcopy(payload);bad['training_state'].pop('td3_delay_cost_state');bad['training_state']['mu_delay']=.1
        with self.assertRaisesRegex(ValueError,'canonical'):inspector.checkpoint_parameters(bad,metadata)
        wrong=copy.deepcopy(metadata);wrong['experiment']['td3_delay_cost_state']['current_mu_delay']=.2
        with self.assertRaisesRegex(ValueError,'metadata'):inspector.checkpoint_parameters(payload,wrong)

    def test_terminal_targets_noise_reproducibility_and_global_rng_preservation(self):
        networks=dict(actor_target=FixedActor(),critic_1=FixedCritic(2),critic_2=FixedCritic(3),
                      critic_1_target=FixedCritic(5),critic_2_target=FixedCritic(7))
        state=np.zeros((2,619),dtype=np.float32);action=np.zeros((2,48),dtype=np.float32)
        mask=np.ones((2,16),dtype=bool);mask[:,0]=False
        kwargs=dict(policy_noise=.1,noise_clip=.25,gamma=1.,noise_seed=123)
        rng_before=torch.random.get_rng_state().clone()
        first=inspector.bellman_batch(networks,state,action,state,np.array([[1],[0]],np.float32),mask,
            np.array([[-1],[-1]],np.float32),**kwargs)
        second=inspector.bellman_batch(networks,state,action,state,np.array([[1],[0]],np.float32),mask,
            np.array([[-1],[-1]],np.float32),**kwargs)
        self.assertTrue(torch.equal(rng_before,torch.random.get_rng_state()))
        np.testing.assert_array_equal(first['bellman_target'],[[4],[-1]])
        np.testing.assert_array_equal(first['td_error_q1'],[[-2],[3]])
        np.testing.assert_array_equal(first['target_policy_noise'],second['target_policy_noise'])
        np.testing.assert_array_equal(first['target_policy_noise'][:,:3],0.)
        np.testing.assert_array_equal(first['target_smoothed_action'][:,:3],np.tile(HOVER_ACTION,(2,1)))

    def test_bounded_subset_and_global_current_parameter_reward_context(self):
        replay=ReplayBufferJoint(623,48,max_size=8,delay_cost_mode='episode_rate_global',episode_rate_K=10.)
        mask=np.ones(16,dtype=bool)
        for i in range(8):
            state=append_movement_context(np.zeros(619,np.float32),1,10,999.,999.)
            nxt=append_movement_context(np.zeros(619,np.float32),2,20,999.,999.)
            terminal=i==7
            replay.add(state,np.zeros(48,np.float32),nxt,terminal,4.,2.,.5,.7,.25,
                current_movement_mask=mask,next_movement_mask=mask,rate_signed_cost=-.05 if terminal else 0.,
                rate_pre_V=1,rate_pre_N=10,rate_post_V=2,rate_post_N=20)
        formal=dict(delay_constraint_mode='episode_rate_global',episode_rate_K_move=10.,episode_rate_count_scale=100000.,
            episode_rate_coefficient_scale=10000.,episode_rate_lambda_scale=.001,td3_delay_cost_enabled=True,
            td3_delay_cost_scale_packets=10.,c10_penalty_enabled=False)
        method=dict(method_id='td3_dinkelbach',reward_mode='dinkelbach',task_potential_enabled=True)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'joint.npz';replay.save_npz(path);before=inspector.sha(path)
            subset,indices=inspector.sampled_replay(path,dict(size=8),formal,4,123)
            self.assertEqual(subset.size,4);self.assertEqual(subset.max_size,4)
            self.assertEqual(len(set(indices)),4)
            state,nxt,parts=inspector.reward_batch(subset,formal,method,.2,.3)
            np.testing.assert_allclose(state[:,-2],.3*10/10000)
            np.testing.assert_allclose(state[:,-1],.2/.001)
            np.testing.assert_allclose(state[:,-4],1/100000)
            np.testing.assert_allclose(nxt[:,-4],2/100000)
            np.testing.assert_allclose(parts['non_delay_reward'],4-.2*2-.5-.25)
            np.testing.assert_allclose(parts['reward'],parts['non_delay_reward']-parts['delay_weighted_cost'])
            self.assertEqual(before,inspector.sha(path))
            with self.assertRaises(ValueError):inspector.sampled_replay(path,dict(size=8),formal,257,123)

    def test_legacy_delay_component_keeps_first_violation_count_definition(self):
        replay=ReplayBufferJoint(619,48,max_size=1)
        mask=np.ones(16,dtype=bool)
        replay.add(np.zeros(619,np.float32),np.zeros(48,np.float32),np.zeros(619,np.float32),True,
            5.,2.,0.,0.,0.,current_movement_mask=mask,next_movement_mask=mask,deadline_eligible_count=3,deadline_violated_count=3)
        _,_,parts=inspector.reward_batch(replay,dict(td3_delay_cost_enabled=True,td3_delay_cost_scale_packets=10.),
            dict(method_id='td3_dinkelbach',reward_mode='dinkelbach',task_potential_enabled=True),0.,2.)
        np.testing.assert_allclose(parts['delay_raw_cost'],.3)
        np.testing.assert_allclose(parts['delay_weighted_cost'],.6)
        np.testing.assert_allclose(parts['reward'],4.4)


if __name__=='__main__':
    if torch.cuda._is_compiled():raise RuntimeError('use isolated CPU launcher')
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
