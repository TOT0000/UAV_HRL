"""Configuration and reward contract integration; no rollout or learner update."""
from __future__ import annotations
import argparse
import ast
from dataclasses import asdict
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np

REPO=Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:sys.path.insert(0,str(REPO))

import HRL_task_aware as hrl
from episode_rate_config import add_episode_rate_arguments, episode_rate_overrides
from episode_rate_global import EpisodeRateLedger, aggregate_interval
from experiment_config import METHOD_REGISTRY, MethodSpec, effective_training_config


def configuration(**changes):
    values=dict(total_episodes=1,episode_seconds=500,delay_constraint_mode='episode_rate_global',
        episode_rate_K_move=10.,episode_rate_K_route=20.,episode_rate_eta_move=.001,episode_rate_eta_route=.002,
        episode_rate_initial_mu=.1,episode_rate_initial_lambda=.2,
        task_reassignment_trigger_mode='new_roi_periodic',task_reassignment_interval_seconds=20,routing_mode='gs_reachable',
        enable_model_checkpoints=False,enable_full_resume=False,enable_plots=False,enable_csv=False)
    values.update(changes)
    return hrl.TrainingConfig(**values)


def archived_reward_function():
    source=REPO.parent/'results/episode_rate_global/implementation_baseline_20261209/HRL_task_aware.py'
    tree=ast.parse(source.read_text(encoding='utf8'))
    selected=[node for node in tree.body if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)) and node.name in {'_interval_reward','_movement_constraint_penalty_total'}]
    namespace={'np':np,**{name:getattr(hrl,name) for name in ('MOVEMENT_CONSTRAINT_WEIGHT_C9','MOVEMENT_CONSTRAINT_WEIGHT_C10','MOVEMENT_CONSTRAINT_WEIGHT_COM')}}
    exec(compile(ast.Module(body=selected,type_ignores=[]),str(source),'exec'),namespace)
    return namespace['_interval_reward']


class EpisodeRateConfigurationTests(unittest.TestCase):
    def test_explicit_new_mode_resolves_layer_parameters_and_context_units(self):
        config=configuration();resolved=effective_training_config(config,MethodSpec.parse('td3_dinkelbach'))
        self.assertTrue(config.td3_delay_cost_enabled)
        self.assertEqual(config.td3_delay_cost_eta,.001)
        self.assertEqual(config.td3_delay_cost_initial_mu,.1)
        self.assertEqual(resolved['movement_state_dim'],623)
        self.assertEqual(resolved['routing_state_dim'],hrl.ROUTING_STATE_DIM+4)
        self.assertEqual(resolved['routing_agent_configuration']['gamma'],1.)
        self.assertEqual(resolved['safe_ddqn_initial_lambda_cost'],.2)
        self.assertEqual(resolved['safe_ddqn_eta_c'],.002)
        self.assertFalse(resolved['episode_rate_context']['clipping'])

    def test_true_horizon_fixed_slots_and_explicit_critical_parameters_are_required(self):
        for value in (4,499,501,500.5):
            with self.subTest(horizon=value),self.assertRaisesRegex(ValueError,'500'):
                configuration(episode_seconds=value)
        for overrides in ({'episode_rate_K_move':None},{'episode_rate_K_route':0},{'episode_rate_eta_move':None},
                          {'episode_rate_initial_lambda':-1},{'td3_delay_cost_enabled':False},
                          {'routing_slot_seconds':.5},{'task_reassignment_interval_seconds':10},{'routing_mode':'range_progress'}):
            with self.subTest(overrides=overrides),self.assertRaises(ValueError):configuration(**overrides)

    def test_unsupported_methods_reject_before_any_rollout(self):
        config=configuration()
        unsupported=[name for name in METHOD_REGISTRY if name!='td3_dinkelbach']
        self.assertTrue(unsupported)
        for name in unsupported:
            with self.subTest(method=name),self.assertRaisesRegex(ValueError,'episode_rate_global supports only'):
                hrl.train(config=config,method_spec=MethodSpec.parse(name))

    def test_legacy_effective_config_is_identical_to_archived_metadata_for_A_and_D(self):
        path=REPO.parent/'results/episode_rate_global/implementation_baseline_20261209/experiment_config.py'
        if not path.exists():self.skipTest('baseline archive missing')
        name='_archived_episode_rate_experiment_config'
        spec=importlib.util.spec_from_file_location(name,path);old=importlib.util.module_from_spec(spec)
        sys.modules[name]=old;spec.loader.exec_module(old)
        for changes in ({},{'movement_critic_action_encoding':'sin_cos','movement_critic_start_steps':2000,
                            'movement_actor_start_steps':10000,'movement_behavior_start_steps':10000}):
            config=hrl.TrainingConfig(total_episodes=1500,**changes)
            original_fields={key:value for key,value in asdict(config).items() if key!='delay_constraint_mode' and not key.startswith('episode_rate_')}
            expected=old.effective_training_config(original_fields,old.MethodSpec.parse('td3_dinkelbach'))
            actual=effective_training_config(config,MethodSpec.parse('td3_dinkelbach'))
            self.assertEqual(actual,expected)
            self.assertNotIn('delay_constraint_mode',actual)


class EpisodeRateRewardIntegrationTests(unittest.TestCase):
    def test_signed_cost_only_changes_delay_term_and_preserves_original_F(self):
        old_reward=archived_reward_function()
        penalties={'c9_penalty_mean':.7,'c10_penalty_mean':.4,'com_range_penalty_mean':.2}
        base=old_reward(5,2,.3,penalties,c10_penalty_enabled=True)
        unchanged=hrl._interval_reward(5,2,.3,penalties,c10_penalty_enabled=True)
        new=hrl._interval_reward(5,2,.3,penalties,c10_penalty_enabled=True,td3_delay_cost_enabled=True,
            deadline_violated_count=999,delay_cost_scale_packets=10,mu_delay=.5,rate_signed_cost=-.2,episode_rate_K=4)
        self.assertEqual(unchanged,base)
        self.assertAlmostEqual(new,base+.4)
        self.assertEqual(hrl._interval_reward(5,2,.3,penalties,td3_delay_cost_enabled=True,deadline_violated_count=3,
            mu_delay=.5,delay_cost_scale_packets=10),old_reward(5,2,.3,penalties,td3_delay_cost_enabled=True,
            deadline_violated_count=3,mu_delay=.5,delay_cost_scale_packets=10))

    def test_whole_episode_reward_uses_equal_episode_rate_not_packet_count_sum(self):
        counts=[(1,10),(0,10),(1,15),(0,5),(0,5),(1,15),(0,10),(0,10)]
        ledger=EpisodeRateLedger();steps=[ledger.advance(i,v,n,terminal=i==7) for i,(v,n) in enumerate(counts)]
        intervals=[aggregate_interval(steps[:4]),aggregate_interval(steps[4:])]
        penalties={'c9_penalty_mean':.1,'c10_penalty_mean':0,'com_range_penalty_mean':.2}
        F=sum(hrl._interval_reward(3+i,2,.3,penalties) for i in (0,1))
        actual=sum(hrl._interval_reward(3+i,2,.3,penalties,td3_delay_cost_enabled=True,mu_delay=.4,
            rate_signed_cost=row.signed_c,episode_rate_K=12) for i,row in enumerate(intervals))
        self.assertAlmostEqual(actual,F-.4*12*(3/80-.05))
        self.assertAlmostEqual(sum(row.signed_c for row in intervals),3/80-.05)

    def test_new_reward_rejects_nonfinite_cost_and_negative_multiplier(self):
        zero={'c9_penalty_mean':0,'c10_penalty_mean':0,'com_range_penalty_mean':0}
        for changes in ({'rate_signed_cost':float('nan')},{'mu_delay':-.1},{'episode_rate_K':float('inf')}):
            kwargs=dict(rate_signed_cost=.1,mu_delay=.2,episode_rate_K=10);kwargs.update(changes)
            with self.subTest(changes=changes),self.assertRaises(ValueError):hrl._interval_reward(1,1,0,zero,**kwargs)


class EpisodeRateCLIConfigurationTests(unittest.TestCase):
    def parser(self):
        parser=argparse.ArgumentParser();add_episode_rate_arguments(parser)
        parser.add_argument('--record-reward-steps',action='store_true')
        return parser

    def test_legacy_cli_has_no_new_overrides_and_rejects_accidental_parameters(self):
        parser=self.parser()
        self.assertEqual(episode_rate_overrides(parser.parse_args([])),{})
        with self.assertRaises(ValueError):episode_rate_overrides(parser.parse_args(['--episode-rate-K-move','10']))

    def test_calibrated_file_load_explicit_override_and_insufficient_layer_rejection(self):
        parser=self.parser()
        fixture={'schema':'episode-rate-calibration-fixture','ready_for_training':True,'layers':{
            'movement':{'status':'CALIBRATED','K':10,'multiplier_eta':.001,'multiplier_initial':.1},
            'routing':{'status':'CALIBRATED','K':20,'multiplier_eta':.002,'multiplier_initial':.2}}}
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'calibration.json';path.write_text(json.dumps(fixture),encoding='utf8')
            args=parser.parse_args(['--delay-constraint-mode','episode_rate_global','--episode-rate-calibration-file',str(path),
                '--episode-rate-K-move','17'])
            values=episode_rate_overrides(args)
            self.assertEqual(values['episode_rate_K_move'],17)
            self.assertEqual(values['episode_rate_K_route'],20)
            self.assertEqual(values['episode_rate_initial_lambda'],.2)
            self.assertEqual(values['episode_rate_eta_move'],.001)
            self.assertEqual(values['episode_rate_scale_source'],'calibrated_with_explicit_overrides')
            fixture['layers']['routing']['status']='INSUFFICIENT';path.write_text(json.dumps(fixture),encoding='utf8')
            with self.assertRaisesRegex(ValueError,'insufficient'):episode_rate_overrides(args)


if __name__=='__main__':unittest.main(verbosity=2)
