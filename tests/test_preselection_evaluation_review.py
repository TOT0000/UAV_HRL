"""Small independent checks for pilot evaluation semantics; no rollout tails."""
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest

import numpy as np
import torch

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
sys.path.insert(0,str(REPO/'diagnostics'))

from td3 import TD3
from object import UAV
from episode_rate_preselection_evaluation import EvaluationController,EXOGENOUS_STREAMS
from episode_rate_preselection_analysis import common_reference
from rng_contract import NamedRNGStreams
from movement_diagnostics import MovementTrainingLifecycle


class PositiveHeadingActor(torch.nn.Module):
    def forward(self,state):
        blocks=torch.zeros((state.shape[0],16,3),dtype=state.dtype,device=state.device)
        blocks[:,:,1]=1.
        return blocks.reshape(state.shape[0],48)


def endpoint_agent():
    # select_action/decode_action are the actual production methods. Neither
    # needs optimizers or other networks for deterministic endpoint checks.
    agent=TD3.__new__(TD3)
    agent.actor=PositiveHeadingActor()
    return agent


class PreselectionEvaluationReviewTests(unittest.TestCase):
    def test_real_selector_preserves_raw_endpoint_in_diagnostics(self):
        command,diagnostics=endpoint_agent().select_action(np.zeros(619,dtype=np.float32),
            add_noise=False,noise_std=0.,return_diagnostics=True)
        np.testing.assert_array_equal(diagnostics['actor_action'].reshape(16,3)[:,1],1.)
        np.testing.assert_array_equal(command.reshape(16,3)[:,1],-1.)

    def test_evaluation_records_raw_actor_separately_from_wrapped_command(self):
        controller=EvaluationController(capture_times=())
        controller.agent=endpoint_agent()
        controller.stats=dict(pairs=0,valid=0,quality_sum=0.)
        command=controller.select_action(dict(interval=0,episode=0,state=np.zeros(619,dtype=np.float32),
            env=SimpleNamespace(num_UAV=16,multi_tasks={})))
        np.testing.assert_array_equal(np.asarray(command).reshape(16,3)[:,1],-1.)
        np.testing.assert_array_equal(controller.last_actor[:,1],1.,
            err_msg='raw +1 heading must count as positive actor saturation, even when command wraps to -1')

    def test_physical_endpoints_use_real_decode_and_quarter_second_proposal(self):
        agent=endpoint_agent()
        np.testing.assert_allclose(agent.decode_action(np.array([-1.,0.,-1.])),[0.,0.,-2.],atol=1e-7)
        np.testing.assert_allclose(agent.decode_action(np.array([1.,0.,1.])),[10.,0.,2.],atol=1e-7)
        uav=UAV(1,500.,500.,100.)
        velocity=agent.decode_action(np.array([1.,0.,1.]))
        proposal=uav.propose_movement(*velocity,step_time=.25)
        np.testing.assert_allclose(np.array(proposal['new_position'])-proposal['old_position'],
                                   [2.5,0.,.5],atol=1e-7)

    def test_raw_actor_and_executed_command_saturation_have_distinct_populations(self):
        controller=EvaluationController(capture_times=())
        controller.agent=endpoint_agent()
        context=dict(episode=0,interval=0,state=np.zeros(619,dtype=np.float32),
                     env=SimpleNamespace(num_UAV=16,multi_tasks={}))
        controller.observe_boundary(context)
        command=controller.select_action(context)
        streams=NamedRNGStreams(23)
        for name in EXOGENOUS_STREAMS:
            streams.numpy(name)
        context.update(current_movement_mask=np.ones(16,dtype=bool),
            replay_policy_command_action=command,actual_executed_normalized_action=command,
            rng_streams=streams)
        controller.observe_step(context)
        summary=controller.episode_summary()
        self.assertEqual(summary['actor_positive_saturation']['heading'],1.)
        self.assertEqual(summary['actor_negative_saturation']['heading'],0.)
        self.assertEqual(summary['command_positive_saturation']['heading'],0.)
        self.assertEqual(summary['command_negative_saturation']['heading'],1.)
        self.assertEqual(len(controller.episodes[0]['exogenous_digests']),1)

    def test_missing_exogenous_stream_cannot_silently_hash_empty_registry(self):
        controller=EvaluationController(capture_times=())
        controller.agent=endpoint_agent()
        context=dict(episode=0,interval=0,state=np.zeros(619,dtype=np.float32),
                     env=SimpleNamespace(num_UAV=16,multi_tasks={}))
        controller.observe_boundary(context)
        command=controller.select_action(context)
        context.update(current_movement_mask=np.ones(16,dtype=bool),
            replay_policy_command_action=command,actual_executed_normalized_action=command,
            rng_streams=NamedRNGStreams(23))
        with self.assertRaisesRegex(AssertionError,'exogenous'):
            controller.observe_step(context)

    def test_common_reference_uses_raw_episode_counts_and_true_penalties(self):
        row=dict(delivered_mbits=10.,mobility_energy_j=100.,actual_applied_constraint_penalty_sum=2.,
                 system_violated_packets=2,system_eligible_packets=10)
        reference=dict(lambda_ee=.01,delay_effective_coefficient=30.)
        # 10 - .01*100 - 2 - 30*(2/10-.05) = 2.5
        self.assertAlmostEqual(common_reference(row,reference),2.5)
        row.update(system_violated_packets=0,system_eligible_packets=0)
        self.assertAlmostEqual(common_reference(row,reference),7.)

    def test_formal_d_policy_delay_keeps_episode20_actor_untrained(self):
        torch.set_num_threads(1)
        agent=TD3(3,48,1.,gamma=1.,policy_delay=2,policy_noise=0.,master_seed=1701)
        # At completed step 9999, inclusive critic updates from step 2000
        # total exactly 8000. Test the next two real gradient updates only.
        agent.num_critic_update_iteration=8000
        agent.num_training=8000
        agent.num_target_critic_update_iteration=4000
        class TerminalReplay:
            def sample(self,**kwargs):
                return (torch.zeros(2,3),torch.zeros(2,48),torch.zeros(2,3),
                        torch.ones(2,1),torch.zeros(2,1),
                        torch.ones(2,16,dtype=torch.bool),torch.ones(2,16,dtype=torch.bool))
        lifecycle=MovementTrainingLifecycle()
        agent.update_joint(TerminalReplay(),current_lambda=0.,batch_size=2,actor_enabled=True)
        self.assertEqual(agent.num_critic_update_iteration,8001)
        self.assertEqual(agent.num_actor_update_iteration,0)
        lifecycle.observe_update(10000,19,499,agent)
        self.assertIsNone(lifecycle.data['first_actor_update'])
        lifecycle.observe_control(10000,20,0,'actor',active_uav_count=16)
        agent.update_joint(TerminalReplay(),current_lambda=0.,batch_size=2,actor_enabled=True)
        lifecycle.observe_update(10001,20,0,agent)
        self.assertEqual(agent.num_actor_update_iteration,1)
        self.assertEqual(lifecycle.data['first_actor_control']['episode'],21)
        self.assertEqual(lifecycle.data['first_actor_control']['episode_time_seconds'],0.)
        self.assertEqual(lifecycle.data['first_actor_update']['episode'],21)
        self.assertEqual(lifecycle.data['first_actor_update']['episode_time_seconds'],1.)


if __name__=='__main__':
    unittest.main(verbosity=2)
