import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from movement_diagnosis_runner import write_json


class MovementDiagnosisJsonIoTest(unittest.TestCase):
    def test_transient_reader_lock_retries_and_commits_complete_json(self):
        original_replace = Path.replace
        attempts = []
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary) / 'result.json'
            target.write_text('{"previous": true}', encoding='utf-8')

            def reader_lock_then_release(source, destination):
                attempts.append(source)
                if len(attempts) <= 2:
                    self.assertEqual(json.loads(target.read_text()), {'previous': True})
                    raise PermissionError('Windows sharing violation')
                return original_replace(source, destination)

            with patch.object(Path, 'replace', reader_lock_then_release), patch('movement_diagnosis_runner.time.sleep') as sleep:
                write_json(target, {'terminal': True, 'steps': 500})
            self.assertEqual(json.loads(target.read_text()), {'terminal': True, 'steps': 500})
            self.assertEqual(len(attempts), 3)
            self.assertEqual(sleep.call_count, 2)
            self.assertFalse(target.with_suffix('.json.tmp').exists())

    def test_permanent_lock_is_not_hidden_and_preserves_previous_and_pending_data(self):
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary) / 'result.json'
            target.write_text('{"previous": true}', encoding='utf-8')
            with patch.object(Path, 'replace', side_effect=PermissionError('still locked')) as replace, patch('movement_diagnosis_runner.time.sleep') as sleep:
                with self.assertRaises(PermissionError):
                    write_json(target, {'terminal': True, 'steps': 500})
            self.assertEqual(replace.call_count, 6)
            self.assertEqual(sleep.call_count, 5)
            self.assertEqual(json.loads(target.read_text()), {'previous': True})
            self.assertEqual(json.loads(target.with_suffix('.json.tmp').read_text()), {'terminal': True, 'steps': 500})


if __name__ == '__main__':
    unittest.main()
