"""Regression: bounded new-mode summaries must survive append and resume reads."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import tempfile
import unittest

REPO=Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:sys.path.insert(0,str(REPO))
from episode_rate_config import add_episode_rate_arguments, episode_rate_overrides
from run_experiment import (
    MOVEMENT_PERFORMANCE_HISTORY_FILENAME,
    _movement_performance_episode_row,
    _read_movement_performance_history,
    _reconcile_movement_performance_history,
    _write_movement_performance_history,
)


def summary_source(episode):
    return {'episode':episode,'delay_constraint_mode':'episode_rate_global','scenario_id':f's{episode}',
        'system_qos_eligible_packets':20,'system_qos_violation_count':1,'system_qos_violation_probability':.05,
        'episode_rate_global':{'schema':'episode-rate-global-v1','movement_raw_cost_sum':0.,'routing_raw_cost_sum':0.},
        'movement_reward_decomposition':{'base':2.,'delay_cost':0.,'total':2.},
        'performance_interval_history':[{'payload':'x'*1000} for _ in range(500)],
        'task_assignment_history':[{'payload':'x'*1000} for _ in range(100)]}


class BoundedHistoryTests(unittest.TestCase):
    def test_summary_excludes_interval_and_assignment_payloads(self):
        row=_movement_performance_episode_row(summary_source(1))
        self.assertEqual(row['schema_version'],'episode-rate-global-summary-v1')
        self.assertNotIn('intervals',row)
        self.assertNotIn('task_assignments',row)
        self.assertLess(len(json.dumps(row)),1000)

    def test_new_summary_append_read_reconcile_and_rewrite_same_episode(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/MOVEMENT_PERFORMANCE_HISTORY_FILENAME
            _write_movement_performance_history(temp,summary_source(1))
            _write_movement_performance_history(temp,summary_source(2))
            self.assertEqual([r['episode'] for r in _read_movement_performance_history(path)],[1,2])
            _write_movement_performance_history(temp,summary_source(2))
            self.assertEqual([r['episode'] for r in _read_movement_performance_history(path)],[1,2])
            _reconcile_movement_performance_history(temp,1)
            self.assertEqual([r['episode'] for r in _read_movement_performance_history(path)],[1])
            _write_movement_performance_history(temp,summary_source(2))
            self.assertEqual([r['episode'] for r in _read_movement_performance_history(path)],[1,2])
            self.assertTrue(all('intervals' not in r for r in _read_movement_performance_history(path)))

    def test_legacy_interval_rows_keep_existing_schema_and_reconcile(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/MOVEMENT_PERFORMANCE_HISTORY_FILENAME
            legacy={'episode':1,'scenario_id':'legacy','performance_interval_history':[{'interval':0}]}
            _write_movement_performance_history(temp,legacy)
            before=_read_movement_performance_history(path)
            self.assertEqual(before[0]['intervals'],[{'interval':0}])
            self.assertNotEqual(before[0]['schema_version'],'episode-rate-global-summary-v1')
            _reconcile_movement_performance_history(temp,1)
            self.assertEqual(before,_read_movement_performance_history(path))

    def test_malformed_new_summaries_do_not_pass_the_legacy_reader_branch(self):
        row=_movement_performance_episode_row(summary_source(1))
        for replacement in ({'system_violated_packets':21},{'system_eligible_packets':'20'},
                            {'episode':True},{'intervals':[]},{'episode_rate_global':None}):
            with self.subTest(replacement=replacement),tempfile.TemporaryDirectory() as temp:
                path=Path(temp)/'history.jsonl'
                path.write_text(json.dumps({**row,**replacement})+'\n',encoding='utf8')
                with self.assertRaises(RuntimeError):_read_movement_performance_history(path)

    def test_truncated_tail_retains_completed_new_summary(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/MOVEMENT_PERFORMANCE_HISTORY_FILENAME
            row=_movement_performance_episode_row(summary_source(1))
            path.write_text(json.dumps(row)+'\n{"episode":2',encoding='utf8')
            self.assertEqual(_read_movement_performance_history(path),[row])
            _reconcile_movement_performance_history(temp,1)
            self.assertEqual(_read_movement_performance_history(path),[row])


class DiagnosticRowBoundTests(unittest.TestCase):
    def setUp(self):
        temporary=tempfile.TemporaryDirectory();self.addCleanup(temporary.cleanup)
        self.calibration_path=Path(temporary.name)/'calibration.json'
        self.calibration_path.write_text(json.dumps(dict(ready_for_training=True,layers={
            layer:dict(status='CALIBRATED',K=10.,multiplier_eta=.01,multiplier_initial=.1)
            for layer in ('movement','routing')})),encoding='utf8')

    def calibrated_prefix(self):
        return ['--delay-constraint-mode','episode_rate_global',
                '--episode-rate-calibration-file',str(self.calibration_path)]

    def parser(self):
        parser=argparse.ArgumentParser();add_episode_rate_arguments(parser)
        parser.add_argument('--record-reward-steps',action='store_true')
        return parser

    def test_recording_requires_both_episode_selection_and_positive_row_bound(self):
        parser=self.parser();prefix=self.calibrated_prefix()+['--record-reward-steps']
        for suffix in ([],['--episode-rate-diagnostic-episodes','1'],
                       ['--episode-rate-diagnostic-max-records','3'],
                       ['--episode-rate-diagnostic-episodes','1','--episode-rate-diagnostic-max-records','0'],
                       ['--episode-rate-diagnostic-episodes','1','--episode-rate-diagnostic-max-records','-1']):
            with self.subTest(suffix=suffix),self.assertRaises(ValueError):episode_rate_overrides(parser.parse_args(prefix+suffix))
        args=parser.parse_args(prefix+['--episode-rate-diagnostic-episodes','1','3','--episode-rate-diagnostic-max-records','5'])
        values=episode_rate_overrides(args)
        self.assertEqual(values['episode_rate_diagnostic_episodes'],(1,3))
        self.assertEqual(values['episode_rate_diagnostic_max_records'],5)

    def test_no_default_per_step_output_selection(self):
        parser=self.parser();args=parser.parse_args(self.calibrated_prefix())
        values=episode_rate_overrides(args)
        self.assertEqual(values['episode_rate_diagnostic_episodes'],())
        self.assertEqual(values['episode_rate_diagnostic_max_records'],0)


if __name__=='__main__':unittest.main(verbosity=2)
