"""Explicit A-only height control settings and legacy CLI/resume defaults."""
from copy import deepcopy
import unittest

from experiment_config import (MethodSpec, effective_training_config,
    resolve_method_training_config, validate_movement_control_configuration)
from HRL_task_aware import TrainingConfig
from movement_control import movement_control_metadata, normalize_movement_control_config
from run_experiment import build_parser, _movement_cli_overrides, _restore_resume_movement_settings
from training_checkpoint import _validate_formal_config, FORMAL_CORE_CONFIG_FIELDS


def height_config(**overrides):
    values=dict(total_episodes=1500,episode_seconds=500,routing_slot_seconds=.25,
        mode='custom',warmup_joint_transitions=10000,routing_mode='gs_reachable',
        task_reassignment_trigger_mode='new_roi_periodic',task_reassignment_interval_seconds=20,
        movement_control_variant='height_feasible_antisat',td3_delay_cost_enabled=True)
    values.update(overrides)
    return TrainingConfig(**values)


class HeightFeasibleConfigTest(unittest.TestCase):
    def test_default_remains_legacy_and_cli_selects_A_explicitly(self):
        parser=build_parser();args=parser.parse_args(['td3_dinkelbach'])
        self.assertEqual(_movement_cli_overrides(args),{})
        self.assertEqual(normalize_movement_control_config(TrainingConfig(total_episodes=1))['movement_control_variant'],'legacy')
        args=parser.parse_args(['td3_dinkelbach','--movement-ablation','A',
            '--movement-control-variant','height_feasible_antisat',
            '--movement-antisat-logit-limit','3','--movement-antisat-beta','.001'])
        values=_movement_cli_overrides(args)
        self.assertEqual(values['movement_critic_action_encoding'],'raw_heading')
        self.assertEqual(values['movement_critic_start_steps'],10000)
        self.assertEqual(values['movement_actor_start_steps'],10000)
        self.assertEqual(values['movement_control_variant'],'height_feasible_antisat')
        self.assertEqual(values['movement_antisat_logit_limit'],3.)
        self.assertEqual(values['movement_antisat_beta'],.001)

    def test_new_settings_are_explicit_in_formal_and_effective_configuration(self):
        config=height_config();formal=effective_training_config(config,MethodSpec())
        self.assertEqual(formal['movement_control_variant'],'height_feasible_antisat')
        self.assertEqual(formal['movement_control_contract_version'],'state-height-feasible-command-pre-tanh-antisat-v1')
        self.assertEqual(formal['movement_command_seconds'],1.)
        self.assertEqual(formal['movement_max_vertical_speed_mps'],2.)
        self.assertEqual(formal['movement_agent_configuration']['movement_antisat_beta'],.001)
        self.assertEqual(formal['movement_critic_start_steps'],10000)
        self.assertEqual(formal['routing_agent_configuration']['gamma'],.99)

    def test_other_methods_encoding_delay_and_C_D_E_settings_rejected(self):
        for method in ('ddpg_dinkelbach','td3_ratio','td3_dinkelbach_dqn','td3_dinkelbach_llm'):
            with self.subTest(method=method),self.assertRaisesRegex(ValueError,'Legacy A'):
                resolve_method_training_config(height_config(),MethodSpec.parse(method))
        changes=[dict(movement_critic_action_encoding='sin_cos'),dict(delay_constraint_mode='episode_rate_global'),
            dict(td3_delay_cost_enabled=False),dict(movement_critic_start_steps=2000),
            dict(movement_behavior_start_steps=20000),dict(episode_seconds=499),
            dict(routing_mode='range_progress'),dict(task_reassignment_trigger_mode='performance_degradation',task_reassignment_interval_seconds=None)]
        for change in changes:
            with self.subTest(change=change),self.assertRaises(ValueError):
                validate_movement_control_configuration(height_config(**change),MethodSpec())

    def test_engineering_low_thresholds_have_an_explicit_smoke_mode(self):
        cfg=height_config(mode='smoke',movement_critic_start_steps=64,movement_actor_start_steps=128,movement_behavior_start_steps=128)
        contract=validate_movement_control_configuration(cfg,MethodSpec())
        self.assertEqual(contract['movement_control_variant'],'height_feasible_antisat')
        cfg.mode='custom'
        with self.assertRaisesRegex(ValueError,'engineering low thresholds'):
            validate_movement_control_configuration(cfg,MethodSpec())

    def test_resume_omission_restores_saved_and_cross_mode_assertion_fails(self):
        parser=build_parser();old={'training_config':{'warmup_joint_transitions':10000}}
        restored=_restore_resume_movement_settings(old,parser.parse_args(['resume','fixture']))
        self.assertEqual(restored['movement_control_variant'],'legacy')
        with self.assertRaisesRegex(RuntimeError,'conflicts'):
            _restore_resume_movement_settings(old,parser.parse_args(['resume','fixture','--movement-control-variant','height_feasible_antisat']))
        new={'training_config':dict(vars(height_config()))}
        restored=_restore_resume_movement_settings(new,parser.parse_args(['resume','fixture']))
        self.assertEqual(restored['movement_control_variant'],'height_feasible_antisat')
        for extra in (['--movement-control-variant','legacy'],['--movement-antisat-beta','.002'],['--movement-antisat-logit-limit','4']):
            with self.subTest(extra=extra),self.assertRaisesRegex(RuntimeError,'conflicts'):
                _restore_resume_movement_settings(new,parser.parse_args(['resume','fixture',*extra]))

    def test_old_formal_fields_normalize_to_legacy_not_a_wildcard(self):
        old={'total_episodes':1500,'mode':'custom','warmup_joint_transitions':10000}
        expected=deepcopy(old);expected.update(movement_control_metadata())
        fields=tuple(k for k in FORMAL_CORE_CONFIG_FIELDS if k.startswith('movement_control') or k.startswith('movement_antisat'))
        _validate_formal_config(old,expected,fields)
        expected.update(movement_control_metadata({'movement_control_variant':'height_feasible_antisat'}))
        with self.assertRaisesRegex(RuntimeError,'incompatible'):_validate_formal_config(old,expected,fields)

    def test_invalid_regularizer_values_fail(self):
        for change in (dict(movement_antisat_beta=-1),dict(movement_antisat_beta=float('nan')),
                       dict(movement_antisat_logit_limit=0),dict(movement_antisat_logit_limit=float('inf'))):
            with self.subTest(change=change),self.assertRaises(ValueError):height_config(**change)


if __name__=='__main__':unittest.main()
