"""Bounded pilot/provenance gates and preselection checkpoint semantics."""
from __future__ import annotations
import argparse
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from episode_rate_config import add_episode_rate_arguments, episode_rate_overrides, validate_episode_rate_normal_resume
from episode_rate_global import ROUTING_CONTROL_CONTRACT
from episode_rate_pilot import (
    PILOT_PARAMETERS, PILOT_SCALE_SCHEMA, TRAIN_SCENES, file_sha256,
    load_pilot_scale, pilot_training_overrides, validate_pilot_training_config,
)
from training_checkpoint import (
    EPISODE_RATE_CHECKPOINT_SCHEMA_VERSION, EPISODE_RATE_CONFIG_FIELDS,
    EPISODE_RATE_CONTEXT_SCHEMA, EPISODE_RATE_ROUTING_STATE_SCHEMA,
    _episode_rate_scale_provenance, _validate_delay_config_pair,
    _validate_episode_rate_metadata, _validate_checkpoint_schema,
)
from centralized_movement import MOVEMENT_STATE_DIM
from experiment_config import ROUTING_STATE_DIM


def scale_fixture(directory):
    source = Path(directory) / 'source.json'
    source.write_text('{"frozen":true}', encoding='utf8')
    rows = [dict(group=group, source_scene_index=scene,
                 whole_episode_non_delay_routing_return=float(10 + index))
            for index, (group, scene) in enumerate((g, s) for g in ('A', 'D') for s in TRAIN_SCENES)]
    value = dict(schema=PILOT_SCALE_SCHEMA, source='predefined_experimental',
        ready_for_training=False, candidate_sensitivity_calibration_status='INSUFFICIENT',
        routing_control_contract=ROUTING_CONTROL_CONTRACT, validation_used=False,
        F_ref=12.5, K_route=12.5, **PILOT_PARAMETERS,
        limits=dict(max_episodes=40, max_movement_steps=20000, episode_seconds=500, training_seeds=1),
        reference_rows=rows, input_sha256={str(source):file_sha256(source)})
    path = Path(directory) / 'scale.json'
    path.write_text(json.dumps(value), encoding='utf8')
    return path, source, value


def rate_metadata():
    formal = {key:1. for key in EPISODE_RATE_CONFIG_FIELDS}
    formal['delay_constraint_mode'] = 'episode_rate_global'
    formal['total_episodes'] = 40
    return dict(checkpoint_schema_version=EPISODE_RATE_CHECKPOINT_SCHEMA_VERSION,
        delay_constraint_mode='episode_rate_global', experiment=dict(formal_config=formal),
        episode_rate_context_schema=EPISODE_RATE_CONTEXT_SCHEMA,
        movement_state_dim=MOVEMENT_STATE_DIM+4, routing_state_dim=ROUTING_STATE_DIM+4,
        routing_context_schema=EPISODE_RATE_ROUTING_STATE_SCHEMA, routing_context_dimension=4,
        routing_state_schema_version=EPISODE_RATE_ROUTING_STATE_SCHEMA,
        movement_agent_kind='td3', routing_agent_kind='safe_ddqn', routing_ddqn_gamma=1.,
        movement_agent_gamma=1., routing_control_contract=ROUTING_CONTROL_CONTRACT,
        episode_rate_context_configuration={key:formal[key] for key in EPISODE_RATE_CONFIG_FIELDS},
        episode_rate_scale_provenance=_episode_rate_scale_provenance(formal))


class PilotScaleGateTests(unittest.TestCase):
    def test_acceptance_and_complete_episode_budget_cannot_be_bypassed(self):
        with tempfile.TemporaryDirectory() as directory:
            path, _, _ = scale_fixture(directory)
            self.assertEqual(load_pilot_scale(path)['K_route'], 12.5)
            for count in (0, 41, 1500, 40., True):
                with self.subTest(count=count), self.assertRaises(ValueError):
                    pilot_training_overrides(path, episodes=count, accept_predefined_experimental=True)
            with self.assertRaises(ValueError):
                pilot_training_overrides(path, episodes=40, accept_predefined_experimental=False)
            with self.assertRaises(TypeError):
                pilot_training_overrides({}, episodes=40, accept_predefined_experimental=True)
            values = pilot_training_overrides(path, episodes=40, accept_predefined_experimental=True)
            self.assertEqual(values['episode_rate_scale_source'], 'predefined_experimental')
            self.assertEqual(values['episode_rate_scale_artifact_sha256'], file_sha256(path))
            self.assertEqual(values['episode_rate_pilot_max_episodes'], 40)

    def test_no_calibrated_relabel_zero_fallback_or_input_change(self):
        with tempfile.TemporaryDirectory() as directory:
            path, source, good = scale_fixture(directory)
            for changes in ({'ready_for_training':True}, {'F_ref':0}, {'K_route':0},
                            {'candidate_sensitivity_calibration_status':'CALIBRATED'},
                            {'validation_used':True}, {'limits':{}}):
                bad = copy.deepcopy(good); bad.update(changes)
                path.write_text(json.dumps(bad), encoding='utf8')
                with self.subTest(changes=changes), self.assertRaises(ValueError):load_pilot_scale(path)
            path.write_text(json.dumps(good), encoding='utf8')
            source.write_text('{"frozen":false}', encoding='utf8')
            with self.assertRaisesRegex(ValueError, 'changed'):load_pilot_scale(path)

    def test_formal_D_timing_and_true_horizon_required_for_pilot(self):
        with tempfile.TemporaryDirectory() as directory:
            path, _, _ = scale_fixture(directory)
            cfg = dict(total_episodes=40, episode_seconds=500, routing_slot_seconds=.25,
                warmup_joint_transitions=10000, movement_critic_action_encoding='sin_cos',
                movement_critic_start_steps=2000, movement_actor_start_steps=10000,
                movement_behavior_start_steps=10000, task_reassignment_trigger_mode='new_roi_periodic',
                task_reassignment_interval_seconds=20, routing_mode='gs_reachable',
                **pilot_training_overrides(path, episodes=40, accept_predefined_experimental=True))
            validate_pilot_training_config(cfg, path, accept_predefined_experimental=True)
            for change in ({'episode_seconds':499}, {'movement_actor_start_steps':10},
                           {'movement_critic_start_steps':10000}, {'movement_behavior_start_steps':0}):
                bad = dict(cfg, **change)
                with self.subTest(change=change), self.assertRaises(ValueError):
                    validate_pilot_training_config(bad, path, accept_predefined_experimental=True)

    def test_regular_CLI_requires_ready_calibrated_artifact_even_with_explicit_values(self):
        parser = argparse.ArgumentParser();add_episode_rate_arguments(parser)
        args = ['--delay-constraint-mode','episode_rate_global']
        for key in ('K-move','K-route','eta-move','eta-route','initial-mu','initial-lambda'):
            args += ['--episode-rate-'+key,'1']
        with self.assertRaisesRegex(ValueError, 'CALIBRATED'):episode_rate_overrides(parser.parse_args(args))
        with tempfile.TemporaryDirectory() as directory:
            path, _, _ = scale_fixture(directory)
            with self.assertRaisesRegex(ValueError, 'bounded pilot'):
                episode_rate_overrides(parser.parse_args(args+['--episode-rate-calibration-file',str(path)]))


class PreselectionCheckpointGateTests(unittest.TestCase):
    def test_existing_old_v41_model_and_full_metadata_rejected_without_change(self):
        root = Path(__file__).resolve().parents[2]
        original = root/'results/episode_rate_global/smoke_20261209_unit_route_v2/checkpoints'
        if not original.exists():self.skipTest('retained v41 smoke evidence is unavailable')
        for kind in ('models', 'full'):
            directory = original/kind/'ep_0001'
            names = ['metadata.json', 'models.pt'] if kind=='models' else ['metadata.json', 'training_state.pt', 'joint_replay.npz', 'routing_replay.npz']
            before = {name:file_sha256(directory/name) for name in names}
            metadata = json.loads((directory/'metadata.json').read_text(encoding='utf8'))
            self.assertEqual(metadata['checkpoint_schema_version'], 41)
            with self.assertRaisesRegex(RuntimeError, 'empty-HOL forced WAIT'):_validate_checkpoint_schema(metadata)
            self.assertEqual(before, {name:file_sha256(directory/name) for name in names})

    def test_old_v41_rejected_before_weight_or_resume_loading(self):
        for metadata in ({'checkpoint_schema_version':41},dict(rate_metadata(), checkpoint_schema_version=41)):
            with self.subTest(metadata=metadata), self.assertRaisesRegex(RuntimeError, 'empty-HOL forced WAIT'):
                _validate_checkpoint_schema(metadata)

    def test_v42_requires_explicit_control_contract_and_scale_provenance(self):
        good = rate_metadata();_validate_episode_rate_metadata(good)
        for changes in ({'routing_control_contract':'empty-HOL-forced-WAIT'},
                        {'episode_rate_scale_provenance':{}}, {'movement_agent_gamma':.99}):
            bad = copy.deepcopy(good);bad.update(changes)
            with self.subTest(changes=changes), self.assertRaises(RuntimeError):_validate_episode_rate_metadata(bad)
        bad = copy.deepcopy(good)
        bad['experiment']['formal_config']['episode_rate_scale_source']='predefined_experimental'
        bad['episode_rate_scale_provenance']=_episode_rate_scale_provenance(bad['experiment']['formal_config'])
        with self.assertRaisesRegex(RuntimeError, 'bounded pilot'):_validate_episode_rate_metadata(bad)

    def test_resume_provenance_mismatch_rejected_and_legacy_unchanged(self):
        first = rate_metadata()['experiment']['formal_config']
        second = dict(first, episode_rate_scale_source='predefined_experimental')
        with self.assertRaisesRegex(RuntimeError, 'provenance'):_validate_delay_config_pair(first, second)
        _validate_delay_config_pair({}, {})
        _validate_episode_rate_metadata({'checkpoint_schema_version':40})


class OrdinaryResumeSourceGateTests(unittest.TestCase):
    def test_legacy_resume_has_no_added_fields_or_mutations(self):
        for resolved in ({},{'training_config':{}},{'training_config':{'delay_constraint_mode':'legacy'}}):
            before=copy.deepcopy(resolved);validate_episode_rate_normal_resume(resolved)
            self.assertEqual(resolved,before)

    def test_pilot_engineering_unspecified_and_missing_hash_cannot_use_normal_resume(self):
        for source in ('predefined_experimental','engineering_test_only','unspecified','physical_equivalence_fixed_commands'):
            with self.subTest(source=source),self.assertRaisesRegex(RuntimeError,'normal CLI resume'):
                validate_episode_rate_normal_resume(dict(training_config=dict(delay_constraint_mode='episode_rate_global',
                    episode_rate_scale_source=source,episode_rate_scale_artifact_sha256='a'*64)))
        for digest in (None,'','not-a-sha256','0'*63):
            with self.subTest(digest=digest),self.assertRaisesRegex(RuntimeError,'SHA256'):
                validate_episode_rate_normal_resume(dict(training_config=dict(delay_constraint_mode='episode_rate_global',
                    episode_rate_scale_source='calibrated',episode_rate_scale_artifact_sha256=digest)))
        for source in ('calibrated','calibrated_with_explicit_overrides'):
            validate_episode_rate_normal_resume(dict(training_config=dict(delay_constraint_mode='episode_rate_global',
                episode_rate_scale_source=source,episode_rate_scale_artifact_sha256='a'*64)))

    def test_rejection_precedes_resume_reconciliation_or_writes(self):
        import run_experiment
        resolved={'training_config':{'delay_constraint_mode':'episode_rate_global','episode_rate_scale_source':'predefined_experimental'}}
        before=copy.deepcopy(resolved)
        with mock.patch.object(run_experiment,'_load_run_context',return_value=(None,resolved,None,None)), \
             mock.patch.object(run_experiment,'_restore_resume_movement_settings') as restore, \
             mock.patch.object(run_experiment,'_write_json_atomic') as write:
            with self.assertRaisesRegex(RuntimeError,'bounded pilot'):
                run_experiment.run_resume(SimpleNamespace(run_directory='not-read-under-mock'))
            restore.assert_not_called();write.assert_not_called()
        self.assertEqual(resolved,before)


if __name__=='__main__':unittest.main(verbosity=2)
