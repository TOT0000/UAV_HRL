"""Same-size networks cannot bypass the new action/loss checkpoint contract."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from DDQN import DDQN
from dinkelbach_blocks import DinkelbachBlockState,dinkelbach_config_metadata
from centralized_movement import MOVEMENT_STATE_DIM,JOINT_ACTION_DIM,LOCAL_MOVEMENT_DIM,movement_mask_from_state
from experiment_config import MethodSpec,effective_training_config
from HRL_task_aware import formal_training_config
from movement_control import movement_control_metadata
from routing_lifecycle import RoutingLearnerLifecycle
from td3 import TD3
from training_checkpoint import (_movement_training_payload,_restore_movement_training_payload,
    _validate_movement_control_contract,load_model_checkpoint,save_model_checkpoint)
from utils_update_v2 import ReplayBufferDiscrete,ReplayBufferJoint
import tests.test_training_checkpoints as existing
from tests.test_height_feasible_config import height_config


BOUNDS=tuple((40.+i,140.+i) for i in range(16))


def movement(variant='height_feasible_antisat',*,configured=True,beta=.001,master_seed=0):
    agent=TD3(MOVEMENT_STATE_DIM,JOINT_ACTION_DIM,1.,gamma=1.,
        movement_control_variant=variant,movement_antisat_beta=beta,master_seed=master_seed)
    if configured:agent.configure_height_control(BOUNDS,command_seconds=1.)
    return agent


class HeightFeasibleCheckpointTest(unittest.TestCase):
    def test_old_A_missing_fields_are_legacy_and_both_cross_directions_reject(self):
        source=Path(__file__).resolve().parents[2]/'results/periodic_20s/td3_dinkelbach/run-seed20260817-7fbf264-20261208T142204737628Z-8fcc0686/checkpoints/models/ep_0200/metadata.json'
        old=json.loads(source.read_text(encoding='utf-8'))
        self.assertNotIn('movement_control_variant',old)
        self.assertEqual(_validate_movement_control_contract(old,movement('legacy'))['movement_control_variant'],'legacy')
        with self.assertRaisesRegex(RuntimeError,'control variant/loss'):
            _validate_movement_control_contract(old,movement(configured=False))
        new=movement_control_metadata(movement());new['num_uav']=16
        _validate_movement_control_contract(new,movement(configured=False))
        with self.assertRaisesRegex(RuntimeError,'control variant/loss'):
            _validate_movement_control_contract(new,movement('legacy'))

    def test_new_contract_requires_numeric_bounds_and_exact_loss_settings(self):
        good=movement_control_metadata(movement());_validate_movement_control_contract(good)
        for key,value in [('movement_height_bounds',None),('movement_control_configuration',{}),('movement_control_contract_version','bad')]:
            bad=copy.deepcopy(good)
            if value is None:bad.pop(key)
            else:bad[key]=value
            with self.subTest(key=key),self.assertRaises(RuntimeError):_validate_movement_control_contract(bad)
        with self.assertRaisesRegex(RuntimeError,'loss'):
            _validate_movement_control_contract(good,movement(beta=.002))

    def test_payload_geometry_and_loss_cannot_silently_change(self):
        source=movement();payload=_movement_training_payload(source)
        restored=movement(configured=False);_restore_movement_training_payload(restored,payload)
        self.assertEqual(restored.movement_height_bounds,BOUNDS)
        self.assertEqual(restored.movement_antisat_beta,.001)
        for dest in (movement('legacy'),movement(beta=.002)):
            with self.assertRaisesRegex(RuntimeError,'variant/loss'):_restore_movement_training_payload(dest,payload)
        bad=copy.deepcopy(payload);bad.pop('movement_control_runtime')
        with self.assertRaisesRegex(RuntimeError,'runtime contract'):_restore_movement_training_payload(movement(),bad)
        legacy_payload=_movement_training_payload(movement('legacy'))
        for key in ('movement_control_variant','movement_antisat_logit_limit','movement_antisat_beta'):
            legacy_payload['td3_hyperparameters'].pop(key)
        legacy_payload.pop('movement_control_runtime')
        _restore_movement_training_payload(movement('legacy'),legacy_payload)

    def test_model_roundtrip_restores_bounds_before_first_runtime_mapping(self):
        source=movement();router=DDQN(143,17,hidden_dim=16)
        method=MethodSpec();formal=effective_training_config(height_config(total_episodes=1,random_seed=1),method)
        experiment=dict(method_id=method.method_id,method_spec=method.to_dict(),method_spec_fingerprint=method.fingerprint,
            training_seed=1,git_sha='height-fixture',formal_config=formal)
        dinkelbach=DinkelbachBlockState.from_config(formal);dinkelbach.record_episode(1.,2.)
        experiment.update(dinkelbach_config_metadata(formal),lambda_ee=dinkelbach.current_lambda,
            dinkelbach_state=dinkelbach.training_state())
        calibration={'height-fixture':True}
        with tempfile.TemporaryDirectory() as directory:
            checkpoint=Path(directory)/'ep_0001'
            save_model_checkpoint(checkpoint,episode=0,td3=source,ddqn=router,movement_state_dim=MOVEMENT_STATE_DIM,
                joint_action_dim=JOINT_ACTION_DIM,routing_state_dim=143,calibration=calibration,
                experiment_metadata=experiment,routing_lifecycle_state=RoutingLearnerLifecycle().state_dict())
            restored=movement(configured=False)
            meta=load_model_checkpoint(checkpoint,td3=restored,ddqn=DDQN(143,17,hidden_dim=16),
                movement_state_dim=MOVEMENT_STATE_DIM,joint_action_dim=JOINT_ACTION_DIM,routing_state_dim=143,
                calibration=calibration,expected_formal_config=formal)
            self.assertEqual(meta['movement_height_bounds'],[list(x) for x in BOUNDS])
            self.assertEqual(restored.movement_height_bounds,BOUNDS)
            for left,right in zip(source.actor.parameters(),restored.actor.parameters()):self.assertTrue(torch.equal(left,right))
            for other in (movement('legacy'),movement(beta=.002)):
                with self.assertRaisesRegex(RuntimeError,'variant/loss'):
                    load_model_checkpoint(checkpoint,td3=other,ddqn=DDQN(143,17,hidden_dim=16))

    def test_actual_full_roundtrip_preserves_optimizer_replay_rng_and_geometry(self):
        """Reuse the strict fixture, with real new-variant optimizer updates."""
        fixture=existing.FullResumeCheckpointTest(methodName='test_full_resume_round_trip_restores_exact_training_state_and_rng')
        created=[]
        routing_buffers=[]
        def components():
            agent=movement(configured=not created,master_seed=123)
            created.append(agent)
            routing=ReplayBufferDiscrete(143,17,max_size=8,n_step=1,gamma=.99)
            routing_buffers.append(routing)
            return (agent,DDQN(143,17,hidden_dim=16),ReplayBufferJoint(MOVEMENT_STATE_DIM,JOINT_ACTION_DIM,max_size=8),routing)
        fixture._components=components
        populate=fixture._populate_and_train
        def populate_active(agent,router,joint,routing):
            populate(agent,router,joint,routing)
            state=np.zeros(MOVEMENT_STATE_DIM,dtype=np.float32);state[LOCAL_MOVEMENT_DIM+1]=1.;state[LOCAL_MOVEMENT_DIM+6]=.5
            mask=movement_mask_from_state(state)
            with torch.no_grad():agent.actor.l5.bias[5]=6.
            joint.add(state,np.zeros(48,dtype=np.float32),state,done=True,delivered_mbits=1.,total_mobility_energy=2.,
                c9_penalty=0.,c10_penalty=0.,com_range_penalty=0.,current_movement_mask=mask,next_movement_mask=mask)
            agent.update_joint(joint,current_lambda=.1,batch_size=1)
            agent.update_joint(joint,current_lambda=.1,batch_size=1)
        fixture._populate_and_train=populate_active
        original=existing.formal_training_config
        def config(*args,**kwargs):
            kwargs.update(mode='smoke',movement_control_variant='height_feasible_antisat',
                task_reassignment_trigger_mode='new_roi_periodic',task_reassignment_interval_seconds=20,routing_mode='gs_reachable')
            return original(*args,**kwargs)
        load=existing.load_full_resume_checkpoint
        def load_with_rng_assertions(*args,**kwargs):
            routing_alias=kwargs['routing_replay'].rng
            movement_alias=kwargs['td3'].rng_streams
            expected_routing=routing_buffers[0].rng.integers(0,2**31,size=12)
            expected_target=torch.randn(12,generator=created[0].rng_streams.torch('td3_target_policy_noise'))
            result=load(*args,**kwargs)
            self.assertIs(kwargs['routing_replay'].rng,routing_alias)
            self.assertIs(kwargs['td3'].rng_streams,movement_alias)
            np.testing.assert_array_equal(kwargs['routing_replay'].rng.integers(0,2**31,size=12),expected_routing)
            self.assertTrue(torch.equal(torch.randn(12,generator=kwargs['td3'].rng_streams.torch('td3_target_policy_noise')),expected_target))
            return result
        with mock.patch.object(existing,'formal_training_config',side_effect=config),mock.patch.object(existing,'load_full_resume_checkpoint',side_effect=load_with_rng_assertions):
            fixture.test_full_resume_round_trip_restores_exact_training_state_and_rng()
        self.assertEqual(len(created),2)
        self.assertEqual(created[1].movement_height_bounds,BOUNDS)
        self.assertEqual(created[1].movement_control_variant,'height_feasible_antisat')
        self.assertEqual(created[1].movement_command_seconds,1.)


if __name__=='__main__':unittest.main()
