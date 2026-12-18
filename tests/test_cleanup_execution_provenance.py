from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from diagnostics.cleanup_execution_provenance import (
    PROVENANCE_KEY, RAW_NAMES, archive_inherited, cleanup,
)


def metadata(old, progress):
    return {'execution_status': 'COMPLETED', 'schema_version': 'diagnosis-v1',
            'reference': {'lambda_ee': .0001, 'mu_delay': 1.2},
            'source_code_sha256': {'Simulator.py': 'frozen-source'},
            'checkpoint_sha256_before': {'model': 'frozen-model'},
            'checkpoint_sha256_after': {'model': 'frozen-model'},
            'verification': {'no_training_updates': True},
            'episode_seconds': 500, 'snapshot_times': [50, 150, 300, 450],
            'frozen_plan_source': {'directory': str(old), 'created_at': 'old-created-at'},
            'chunked_dispatcher': {'execution_status': 'FAILED', 'progress_path': str(progress),
                                   'native_recoveries': [{'case': f'old-{index}'} for index in range(23)]}}


class ExecutionProvenanceCleanupTest(unittest.TestCase):
    def test_archives_only_explicit_old_scope_keeps_bytes_backup_and_all_data(self):
        with tempfile.TemporaryDirectory() as temporary:
            current = Path(temporary) / 'current_v6'
            old = Path(temporary) / 'prior_v4'
            current.mkdir()
            original = metadata(old, old / 'dispatcher_progress.json')
            raw = json.dumps(original, indent=1).encode('utf-8')
            (current / 'diagnosis_metadata.json').write_bytes(raw)
            evidence = Path(temporary) / 'current_repair_verified.json'
            evidence.write_text('{"500_seconds": true, "repetition_exact": true}', encoding='utf-8')
            raw_files = {name: (name + '\nunchanged physical data\n').encode() for name in RAW_NAMES}
            for name, content in raw_files.items():
                (current / name).write_bytes(content)
            with self.assertRaisesRegex(RuntimeError, 'runner-exited'):
                cleanup(current, apply=True, validation_paths=[evidence])
            report = cleanup(current, apply=True, runner_exited=True, validation_paths=[evidence])
            updated = json.loads((current / 'diagnosis_metadata.json').read_text(encoding='utf-8'))
            self.assertEqual(report['status'], 'APPLIED')
            self.assertEqual(report['archived_keys'], ['chunked_dispatcher'])
            self.assertEqual(report['historical_archived_native_recovery_records_total'], 23)
            self.assertNotIn('chunked_dispatcher', updated)
            history = updated['frozen_plan_source']['execution_history']
            self.assertEqual(history[0]['subtrees']['chunked_dispatcher'], original['chunked_dispatcher'])
            self.assertEqual(Path(report['backup_path']).read_bytes(), raw)
            self.assertEqual(report['backup_sha256'], hashlib.sha256(raw).hexdigest())
            for key, value in original.items():
                if key not in {'chunked_dispatcher', 'frozen_plan_source'}:
                    self.assertEqual(updated[key], value)
            self.assertEqual(updated['frozen_plan_source']['created_at'], 'old-created-at')
            self.assertEqual(updated[PROVENANCE_KEY]['startup_fix_validation_evidence'][0]['sha256'], hashlib.sha256(evidence.read_bytes()).hexdigest())
            self.assertTrue(all((current / name).read_bytes() == content for name, content in raw_files.items()))
            first_cleaned_bytes = (current / 'diagnosis_metadata.json').read_bytes()
            second = cleanup(current, apply=True, runner_exited=True, validation_paths=[evidence])
            self.assertEqual(second['status'], 'UNCHANGED')
            self.assertEqual(second['historical_archived_native_recovery_records_total'], 23)
            self.assertEqual((current / 'diagnosis_metadata.json').read_bytes(), first_cleaned_bytes)

    def test_ambiguous_relative_current_or_prefix_lookalike_paths_are_kept(self):
        for progress in ('dispatcher_progress.json', 'C:/results/v6/dispatcher_progress.json',
                         'C:/results/v4-other/dispatcher_progress.json', None):
            with self.subTest(progress=progress):
                original = metadata('C:/results/v4', progress)
                if progress is None:
                    original['chunked_dispatcher'].pop('progress_path')
                before = deepcopy(original)
                updated, report = archive_inherited(original, 'C:/results/v6', before_sha256='old-sha',
                                                    backup_path='C:/results/v6/backup.json', validation_evidence=[])
                self.assertEqual(original, before)
                self.assertEqual(report['archived_keys'], [])
                self.assertEqual(updated['chunked_dispatcher'], original['chunked_dispatcher'])
                self.assertEqual(report['kept_execution_subtrees'][0]['classification'], 'historical_or_ambiguous_execution_subtree')
                self.assertNotIn('execution_history', updated['frozen_plan_source'])

    def test_active_or_incomplete_metadata_is_never_rewritten_even_with_apply(self):
        with tempfile.TemporaryDirectory() as temporary:
            current = Path(temporary)
            original = metadata('C:/old', 'C:/old/progress.json')
            original['execution_status'] = 'RUNNING'
            raw = json.dumps(original).encode('utf-8')
            (current / 'diagnosis_metadata.json').write_bytes(raw)
            with self.assertRaisesRegex(RuntimeError, 'active/incomplete'):
                cleanup(current, apply=True, runner_exited=True)
            self.assertEqual((current / 'diagnosis_metadata.json').read_bytes(), raw)
            self.assertEqual({path.name for path in current.iterdir()}, {'diagnosis_metadata.json'})


if __name__ == '__main__':
    unittest.main()
