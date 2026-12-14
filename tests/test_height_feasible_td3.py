"""Real optimizer, once-only action semantics and legacy network regression."""
import contextlib
import io
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

import td3 as td3_module
from centralized_movement import project_joint_action
from movement_control import HEIGHT_FEASIBLE_ANTISAT, policy_to_feasible_command
from td3 import Actor, Critic, TD3
from utils_update_v2 import ReplayBufferJoint


BOUNDS=tuple((50.,150.) for _ in range(16))


def state_at(height,*,active=True):
    state=np.zeros(619,dtype=np.float32)
    for uid in range(16):
        state[uid*17+(1 if active else 3)]=1.
        state[uid*17+6]=(height-50.)/100.
    return state


def replay_row(state,next_state,command,mask):
    replay=ReplayBufferJoint(619,48,max_size=4,rng=np.random.default_rng(99))
    replay.add(state,command,next_state,False,1.,0.,0.,0.,0.,
               current_movement_mask=mask,next_movement_mask=mask)
    return replay


def new_agent(**kwargs):
    options=dict(gamma=1.,master_seed=91,movement_control_variant=HEIGHT_FEASIBLE_ANTISAT,
                 movement_height_bounds=BOUNDS,policy_delay=1,policy_noise=0.)
    options.update(kwargs)
    return TD3(619,48,1.,**options)


class HeightFeasibleTD3Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def setUp(self):
        patch=mock.patch.object(td3_module,'device','cpu');patch.start();self.addCleanup(patch.stop)

    def test_actor_optional_logits_is_single_forward_and_exact_default(self):
        actor=Actor(619,48,1.)
        state=torch.randn((3,619))
        ordinary=actor(state)
        with mock.patch.object(actor.l5,'forward',wraps=actor.l5.forward) as last:
            raw,logits=actor(state,return_logits=True)
        self.assertEqual(last.call_count,1)
        self.assertTrue(torch.equal(ordinary,raw))
        self.assertTrue(torch.equal(raw,torch.tanh(logits)))
        self.assertEqual(set(actor.state_dict()),{f'l{i}.{part}' for i in range(1,6) for part in ('weight','bias')})

    def test_behavior_diagnostics_never_maps_and_uses_one_actor_forward(self):
        agent=new_agent()
        state=state_at(150.)
        with torch.no_grad():
            for p in agent.actor.parameters():p.zero_()
        with mock.patch.object(agent.actor,'forward',wraps=agent.actor.forward) as actor_forward:
            raw,diagnostics=agent.select_action(state,add_noise=False,return_diagnostics=True)
        self.assertEqual(actor_forward.call_count,1)
        self.assertTrue(np.array_equal(raw,np.zeros(48,dtype=np.float32)))
        self.assertTrue(np.array_equal(diagnostics['actor_logits'],np.zeros(48,dtype=np.float32)))
        command=policy_to_feasible_command(project_joint_action(raw,movement_mask=np.ones(16,dtype=bool)),
            heights=np.full(16,150.),height_bounds=BOUNDS,movement_mask=np.ones(16,dtype=bool))
        self.assertEqual(command[2],-.5)

    def test_current_replay_target_and_actor_paths_are_mapped_exactly_once(self):
        agent=new_agent();mask=np.ones(16,dtype=bool)
        state,next_state=state_at(150.),state_at(50.)
        with torch.no_grad():
            for module in (agent.actor,agent.actor_target):
                for p in module.parameters():p.zero_()
        command=agent.policy_command_from_state(torch.zeros((1,48)),torch.tensor(state[None]),torch.tensor(mask[None]))[0].numpy()
        self.assertEqual(command[2],-.5)
        replay=replay_row(state,next_state,command,mask)
        np.testing.assert_array_equal(replay.action[0],command)
        sampled=replay.sample(batch_size=1,current_lambda=0.,gamma=1.,include_movement_masks=True)
        self.assertEqual(sampled[1][0,2].item(),-.5)
        current_actions=[]
        hook=agent.critic_1.register_forward_pre_hook(lambda _m,args:current_actions.append(args[1].detach().clone()))
        try:
            updated=agent.update_joint(replay,0.,batch_size=1,task_potential_enabled=False)
        finally:hook.remove()
        self.assertTrue(updated)
        self.assertEqual(current_actions[0][0,2].item(),-.5)  # not -.75
        self.assertEqual(current_actions[1][0,2].item(),-.5)
        self.assertEqual(agent.last_joint_update['actor_action'][0,2].item(),-.5)
        self.assertEqual(agent.last_joint_update['target_actor_action'][0,2].item(),.5)
        self.assertEqual(agent.last_joint_update['target_smoothed_action'][0,2].item(),.5)
        np.testing.assert_array_equal(replay.action[0],command)

    def test_real_optimizer_step_recovers_a_saturated_logit_when_q_gradient_is_zero(self):
        agent=new_agent();mask=np.zeros(16,dtype=bool);mask[0]=True
        state=state_at(150.)
        with torch.no_grad():
            for module in (agent.actor,agent.actor_target,agent.critic_1,agent.critic_2,
                           agent.critic_1_target,agent.critic_2_target):
                for p in module.parameters():p.zero_()
            agent.actor.l5.bias[2]=20.;agent.actor_target.l5.bias[2]=20.
            agent.actor.l5.bias[5]=20.  # inactive vertical must have no regularization
        raw,logits=agent.actor(torch.tensor(state[None]),return_logits=True)
        self.assertEqual(raw[0,2].item(),1.)
        self.assertEqual(torch.autograd.grad(raw[0,2],logits,retain_graph=True)[0][0,2].item(),0.)
        command=agent.policy_command_from_state(raw.detach(),torch.tensor(state[None]),torch.tensor(mask[None]))[0].numpy()
        replay=replay_row(state,state,command,mask)
        bias_before=agent.actor.l5.bias.detach().clone()
        self.assertTrue(agent.update_joint(replay,0.,batch_size=1,task_potential_enabled=False))
        info=agent.last_joint_update
        self.assertEqual(info['actor_saturation_loss'],17.**2)
        self.assertAlmostEqual(info['actor_saturation_weighted_loss'],.001*17.**2,places=7)
        self.assertAlmostEqual(info['actor_loss'],info['actor_q_loss']+info['actor_saturation_weighted_loss'],places=6)
        self.assertLess(agent.actor.l5.bias[2].item(),bias_before[2].item())
        self.assertEqual(agent.actor.l5.bias[5].item(),bias_before[5].item())
        self.assertGreater(info['actor_gradient_norm_before_clip'],0.)
        self.assertEqual(info['active_vertical_count'],1)
        self.assertEqual(info['active_vertical_logit_exceed_fraction'],1.)
        self.assertEqual(info['active_vertical_raw_saturation_fraction'],1.)
        self.assertTrue(torch.equal(info['original_reward'],info['training_reward']))
        self.assertEqual(info['critic_1_loss'],1.)
        optimizer_state=agent.actor_optimizer.state[agent.actor.l5.bias]
        self.assertEqual(int(optimizer_state['step']),1)
        self.assertGreater(optimizer_state['exp_avg'][2].item(),0.)

    def test_all_inactive_mask_regularizer_zero_and_horizontal_not_penalized(self):
        agent=new_agent();state=state_at(150.,active=False);mask=np.zeros(16,dtype=bool)
        with torch.no_grad():
            for p in agent.actor.parameters():p.zero_()
            agent.actor.l5.bias.fill_(20.)
        command=project_joint_action(np.zeros(48,dtype=np.float32),movement_mask=mask)
        replay=replay_row(state,state,command,mask)
        agent.update_joint(replay,0.,batch_size=1,task_potential_enabled=False)
        info=agent.last_joint_update
        self.assertEqual(info['actor_saturation_loss'],0.)
        self.assertEqual(info['active_vertical_count'],0)
        self.assertTrue(np.isfinite(info['actor_loss']))

    def test_geometry_configure_rejects_drift_and_missing_context(self):
        agent=TD3(619,48,1.,gamma=1.,movement_control_variant=HEIGHT_FEASIBLE_ANTISAT)
        with self.assertRaisesRegex(RuntimeError,'actual runtime'):
            agent.policy_command_from_state(torch.zeros((1,48)),torch.tensor(state_at(100.)[None]),torch.ones((1,16),dtype=torch.bool))
        agent.configure_height_control(BOUNDS,command_seconds=1.)
        agent.configure_height_control(BOUNDS,command_seconds=1.)
        with self.assertRaisesRegex(ValueError,'height bounds'):
            agent.configure_height_control(tuple((40.,160.) for _ in range(16)))
        with self.assertRaisesRegex(ValueError,'duration'):
            agent.configure_height_control(BOUNDS,command_seconds=.5)

    def test_new_mode_rejects_incompatible_network_or_encoding(self):
        for args,kwargs in [((6,48,1.),dict(gamma=1.)),((619,48,1.),dict(gamma=1.,critic_action_encoding='sin_cos')),
                            ((619,48,1.),dict(gamma=.99))]:
            with self.assertRaisesRegex(ValueError,'Legacy A'):
                TD3(*args,movement_control_variant=HEIGHT_FEASIBLE_ANTISAT,**kwargs)

    def test_legacy_default_explicit_and_missing_new_fields_match_exactly(self):
        a=TD3(619,48,1.,gamma=1.,master_seed=881,policy_delay=1)
        b=TD3(619,48,1.,gamma=1.,master_seed=881,policy_delay=1,movement_control_variant='legacy')
        for key in ('movement_control_variant','movement_antisat_beta','movement_antisat_logit_limit',
                    'movement_height_bounds','movement_command_seconds'):
            delattr(b,key)
        state=state_at(150.);mask=np.ones(16,dtype=bool)
        left=a.select_action(state,add_noise=True,noise_std=.2)
        right=b.select_action(state,add_noise=True,noise_std=.2)
        np.testing.assert_array_equal(left,right)
        command=project_joint_action(left,movement_mask=mask)
        ra=replay_row(state,state,command,mask);rb=replay_row(state,state,command,mask)
        for _ in range(3):
            self.assertEqual(a.update_joint(ra,0.,batch_size=1),b.update_joint(rb,0.,batch_size=1))
        for name in ('actor','actor_target','critic_1','critic_2','critic_1_target','critic_2_target'):
            for key,value in getattr(a,name).state_dict().items():
                self.assertTrue(torch.equal(value,getattr(b,name).state_dict()[key]),(name,key))

    def test_standalone_model_sidecar_blocks_cross_variant_and_roundtrips(self):
        with tempfile.TemporaryDirectory() as tmp:
            legacy=TD3(619,48,1.,gamma=1.,master_seed=5)
            new=new_agent()
            with contextlib.redirect_stdout(io.StringIO()):legacy.save(tmp+'/legacy');new.save(tmp+'/new')
            with self.assertRaisesRegex(ValueError,'variant'):
                new.load(tmp+'/legacy')
            with self.assertRaisesRegex(ValueError,'variant'):
                legacy.load(tmp+'/new')
            restored=new_agent(movement_height_bounds=None)
            with contextlib.redirect_stdout(io.StringIO()):restored.load(tmp+'/new')
            self.assertEqual(restored.movement_height_bounds,BOUNDS)
            for key,value in new.actor.state_dict().items():self.assertTrue(torch.equal(value,restored.actor.state_dict()[key]))


if __name__=='__main__':unittest.main()
