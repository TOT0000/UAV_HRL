"""No environment rollouts: synthetic CPU networks and immutable source metadata."""
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import torch
from torch import nn

from centralized_movement import project_joint_action
from diagnostics.altitude_boundary_q import AltitudeBoundaryQProbe, audit_source
from movement_action_encoding import encode_critic_action
from td3 import Critic, TD3


class TinyActor(nn.Module):
    def __init__(self, vertical=.995, uid=2):
        super().__init__()
        self.max_action=1.
        self.l5=nn.Linear(619,48)
        with torch.no_grad():
            self.l5.weight.zero_()
            self.l5.bias.copy_(torch.linspace(-.4,.4,48))
            self.l5.bias[3*uid+2]=math.atanh(vertical) if abs(vertical)<1 else math.copysign(25.,vertical)

    def forward(self,state):return torch.tanh(self.l5(state))


class AnalyticCritic(nn.Module):
    def __init__(self,uid=2,offset=0.):
        super().__init__()
        self.critic_action_encoding='raw_heading'
        self.l1=nn.Linear(667,1)
        self.uid=uid;self.offset=offset

    def forward(self,state,action):
        encoded=encode_critic_action(action,self.critic_action_encoding)
        z=encoded[:,3*self.uid+2:3*self.uid+3]
        return 2.*z+.2*z.square()+.03*encoded.sum(1,keepdim=True)+self.offset+state[:,:1]*.01


def fixture(vertical=.995,uid=2,real_critic=False):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(901)
        actor=TinyActor(vertical,uid)
        c1=Critic(619,48,'raw_heading') if real_critic else AnalyticCritic(uid)
        c2=Critic(619,48,'raw_heading') if real_critic else AnalyticCritic(uid,-.2)
    agent=SimpleNamespace(actor=actor,critic_1=c1,critic_2=c2,
        decode_action=lambda action:TD3.decode_action(None,action))
    state=np.linspace(-.2,.3,619,dtype=np.float32)
    with torch.no_grad():raw=actor(torch.tensor(state).reshape(1,-1)).numpy().reshape(-1)
    mask=np.ones(16,dtype=bool);mask[9]=False
    return agent,state,raw,mask


class AltitudeBoundaryQTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def probe(self,vertical=.995,real_critic=False):
        agent,state,raw,mask=fixture(vertical,real_critic=real_critic)
        probe=AltitudeBoundaryQProbe(agent)
        side='upper' if vertical>0 else 'lower'
        result=probe.probe(state,mask,2,raw,side,100. if vertical>0 else 10.,10.,100.)
        return agent,state,raw,mask,probe,result

    def test_candidates_change_only_selected_vertical_and_use_actual_decoder(self):
        for vertical,sign in ((.995,-1.),(-.995,1.)):
            _,_,raw,_,_,result=self.probe(vertical)
            rows=result['candidates'];coordinate=8;other=np.arange(48)!=coordinate
            self.assertEqual([r['candidate_id'] for r in rows],['actor','zero','inward_0p5_mps','inward_1p0_mps'])
            for row,target in zip(rows[1:],(0.,sign*.25,sign*.5)):
                self.assertEqual(row['raw_vertical'],target)
                np.testing.assert_array_equal(np.array(row['raw_joint_action'])[other],raw[other])
                self.assertEqual(row['decoded_selected_velocity_mps'][2],2.*target)
            for row in rows:np.testing.assert_array_equal(row['critic_action'][27:30],[-1.,0.,0.])
            self.assertEqual(result['q_curve']['raw_vertical'][0],-1.)
            self.assertEqual(result['q_curve']['raw_vertical'][-1],1.)
            for row in rows:self.assertIn(row['raw_vertical'],result['q_curve']['raw_vertical'])
            self.assertGreaterEqual(len(result['q_curve']['raw_vertical']),201)

    def test_analytic_gradient_projection_tanh_and_finite_difference(self):
        _,_,raw,_,_,result=self.probe()
        gradient=result['grad_summary'];expected=2.03+.4*float(raw[8])
        self.assertAlmostEqual(gradient['dq1_d_raw_vertical'],expected,places=6)
        self.assertAlmostEqual(gradient['dq1_d_critic_command_vertical'],expected,places=6)
        self.assertEqual(gradient['projection_jacobian'],1.)
        self.assertAlmostEqual(gradient['actor_loss_gradient_selected_raw'],-expected,places=6)
        self.assertAlmostEqual(gradient['actor_tanh_derivative'],1.-float(raw[8])**2,places=6)
        self.assertAlmostEqual(gradient['local_inward_directional_derivative'],-expected,places=6)
        for row in gradient['finite_differences']:
            self.assertEqual(row['scheme'],'central_in_domain')
            self.assertAlmostEqual(row['dq1_d_raw_vertical'],expected,delta=.004)
        self.assertGreater(gradient['full_joint_actor_parameter_gradients']['l2'],gradient['selected_vertical_vjp_parameter_gradients']['l2'])

    def test_float32_saturated_endpoint_zero_tanh_but_Q_gradient_remains(self):
        _,_,_,_,_,result=self.probe(1.)
        grad=result['grad_summary']
        self.assertEqual(grad['actor_raw_vertical'],1.)
        self.assertEqual(grad['actor_pre_tanh_vertical'],25.)
        self.assertEqual(grad['actor_tanh_derivative'],0.)
        self.assertGreater(grad['dq1_d_raw_vertical'],2.)
        self.assertEqual(grad['selected_vertical_vjp_parameter_gradients']['l2'],0.)
        self.assertGreater(grad['full_joint_actor_parameter_gradients']['l2'],0.)
        for row in grad['finite_differences']:
            self.assertEqual(row['scheme'],'backward_in_domain');self.assertLessEqual(row['raw_hi'],1.)

    def test_original_critic_forward_raw_encoding_and_gradient_match(self):
        agent,state,raw,mask,_,result=self.probe(real_critic=True)
        tensor=torch.tensor(state).reshape(1,-1)
        for row in result['candidates']:
            action=torch.tensor(row['raw_joint_action']).reshape(1,-1)
            command=project_joint_action(action,movement_mask=torch.tensor(mask).reshape(1,-1))
            with torch.no_grad():q1=agent.critic_1(tensor,command);q2=agent.critic_2(tensor,command)
            self.assertEqual(row['q1'],q1.item());self.assertEqual(row['q2'],q2.item())
        action=torch.tensor(raw).reshape(1,-1).requires_grad_()
        q=agent.critic_1(tensor,project_joint_action(action,movement_mask=torch.tensor(mask).reshape(1,-1)))
        expected=torch.autograd.grad(q.sum(),action)[0][0,8].item()
        self.assertEqual(result['grad_summary']['dq1_d_raw_vertical'],expected)

    def test_readonly_no_optimizer_no_backward_and_preserved_rng_grad_modes(self):
        agent,state,raw,mask=fixture()
        agent.actor.train();next(agent.actor.parameters()).requires_grad_(False)
        next(agent.critic_1.parameters()).grad=torch.ones_like(next(agent.critic_1.parameters()))
        original={name:value.clone() for name,value in agent.actor.state_dict().items()}
        original_grad=next(agent.critic_1.parameters()).grad.clone();rng=torch.random.get_rng_state().clone()
        with mock.patch('torch.optim.Adam',side_effect=AssertionError('no optimizer')),mock.patch('torch.Tensor.backward',side_effect=AssertionError('no backward')):
            probe=AltitudeBoundaryQProbe(agent);result=probe.probe(state,mask,2,raw,'upper',100.,10.,100.)
        self.assertTrue(agent.actor.training);self.assertFalse(next(agent.actor.parameters()).requires_grad)
        self.assertTrue(torch.equal(original_grad,next(agent.critic_1.parameters()).grad))
        self.assertTrue(torch.equal(rng,torch.random.get_rng_state()))
        for name,value in original.items():self.assertTrue(torch.equal(value,agent.actor.state_dict()[name]))
        self.assertEqual(result['checks']['optimizer_steps'],0);self.assertEqual(result['checks']['backward_calls'],0)

    def test_reject_inactive_nonboundary_nonactor_and_incompatible_encoding(self):
        agent,state,raw,mask=fixture();probe=AltitudeBoundaryQProbe(agent)
        inactive=mask.copy();inactive[2]=False
        with self.assertRaisesRegex(ValueError,'policy-owned'):probe.probe(state,inactive,2,raw,'upper',100.,10.,100.)
        with self.assertRaisesRegex(ValueError,'actual altitude'):probe.probe(state,mask,2,raw,'upper',99.99,10.,100.)
        wrong=raw.copy();wrong[0]+=.01
        with self.assertRaisesRegex(ValueError,'raw deterministic'):probe.probe(state,mask,2,wrong,'upper',100.,10.,100.)
        agent.critic_1.critic_action_encoding='sin_cos'
        with self.assertRaisesRegex(ValueError,'raw-heading'):AltitudeBoundaryQProbe(agent)

    def test_role_mask_zeroes_inactive_gradient_and_domain_projection_is_original(self):
        _,_,raw,mask=fixture()
        action=torch.tensor(raw).reshape(1,-1).requires_grad_();command=project_joint_action(action,movement_mask=torch.tensor(mask).reshape(1,-1))
        grad=torch.autograd.grad(command.sum(),action)[0]
        self.assertEqual(grad[0,29].item(),0.)
        self.assertEqual(grad[0,8].item(),1.)


class AltitudeSourceAuditTest(unittest.TestCase):
    def make_source(self,root):
        ck=root/'checkpoints/models/ep_0200';ck.mkdir(parents=True)
        formal=dict(episode_seconds=500,routing_slot_seconds=.25,warmup_joint_transitions=10000,
            task_reassignment_trigger_mode='new_roi_periodic',task_reassignment_interval_seconds=20,routing_mode='gs_reachable')
        delay=dict(enabled=True,target_probability=.05,cost_scale_packets=10.,eta_delay=.05,current_mu_delay=.5)
        experiment=dict(formal_config=formal,td3_delay_cost_state=delay,mutual_next_hop_guard_enabled=True,
            lambda_ee=.02,effective_movement_constraint_penalty_weights=dict(C9=1.,C10=0.,COM=1.))
        meta=dict(episode=199,checkpoint_schema_version=40,movement_state_dim=619,joint_action_dim=48,routing_state_dim=143,
            movement_agent_gamma=1.,routing_ddqn_gamma=.99,experiment=experiment,routing_agent_configuration=dict(lambda_cost=.5))
        (ck/'metadata.json').write_text(json.dumps(meta),encoding='utf8');(ck/'models.pt').write_bytes(b'immutable-test-model-not-deserialized')
        (root/'resolved_config.json').write_text(json.dumps(dict(mutual_next_hop_guard='on')),encoding='utf8')
        fields=['episode','system_eligible_packets','system_violated_packets','dinkelbach_lambda_used','lambda_cost_used','lambda_cost_after_episode']
        stream=io.StringIO(newline='');writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for i in range(200):writer.writerow(dict(zip(fields,[i+1,100,10,.01,i*.0025,(i+1)*.0025])))
        raw=stream.getvalue().encode();(root/'training_history.csv').write_bytes(raw)
        (root/'training_history_commit.json').write_text(json.dumps(dict(csv_sha256=hashlib.sha256(raw).hexdigest(),row_count=200,transaction_id='test-commit')),encoding='utf8')
        return ck,meta

    def test_used_not_after_reconstruction_and_missing_old_fields_labeled(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);self.make_source(root);out=root/'new/audit.json'
            result=audit_source(root,output=out)
            self.assertAlmostEqual(result['used_reference']['mu_delay'],.4975)
            self.assertAlmostEqual(result['after_reference']['mu_delay'],.5)
            self.assertEqual(result['used_reference']['lambda_ee'],.01)
            self.assertFalse(result['original_metadata_encoding_explicit'])
            self.assertFalse(any(result['original_metadata_start_fields_explicit'].values()))
            self.assertEqual(result['source_contract']['movement_actor_start_steps'],10000)
            self.assertEqual(result['checkpoint_sha256_before'],result['checkpoint_sha256_after'])
            with self.assertRaises(FileExistsError):audit_source(root,output=out)

    def test_bad_context_and_after_recurrence_fail_closed(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);ck,meta=self.make_source(root)
            meta['experiment']['td3_delay_cost_state']['current_mu_delay']=.6
            (ck/'metadata.json').write_text(json.dumps(meta),encoding='utf8')
            with self.assertRaisesRegex(ValueError,'mu recurrence'):audit_source(root)
            meta['experiment']['td3_delay_cost_state']['current_mu_delay']=.5
            meta['experiment']['formal_config']['movement_actor_start_steps']=2000
            (ck/'metadata.json').write_text(json.dumps(meta),encoding='utf8')
            with self.assertRaisesRegex(ValueError,'shared 10000'):audit_source(root)


if __name__=='__main__':unittest.main(verbosity=2)
