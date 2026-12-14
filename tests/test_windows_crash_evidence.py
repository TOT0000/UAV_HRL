from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest


REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('windows_crash_evidence_test_module', REPO / 'diagnostics/windows_crash_evidence.py')
evidence = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evidence)


def fixture_dump(path):
    """A real-layout minimal AMD64 dump with an execute AV in unloaded code."""
    data = bytearray(4096)
    entries = [(0, 0, 0), (0, 0, 0), (4, 112, 128), (14, 36, 256),
               (6, 168, 320), (3, 52, 512), (16, 64, 576)]
    struct.pack_into('<4sIIIIIQ', data, 0, b'MDMP', 0xA793, len(entries), 32, 0, 1700000000, 0)
    for index, entry in enumerate(entries):
        struct.pack_into('<III', data, 32 + index * 12, *entry)
    def string(offset, value):
        encoded = value.encode('utf-16-le')
        struct.pack_into('<I', data, offset, len(encoded)); data[offset + 4:offset + 4 + len(encoded)] = encoded
    string(1024, 'DXCore.dll'); string(1080, 'nvdxgdmal64.dll')
    struct.pack_into('<I', data, 128, 1)
    struct.pack_into('<QIIII', data, 132, 0x70000000, 0x100000, 0, 0, 1024)
    struct.pack_into('<II', data, 132 + 32, 10 << 16, (19041 << 16) | 5794)
    struct.pack_into('<III', data, 256, 12, 24, 1)
    struct.pack_into('<QIIII', data, 268, 0x80000000, 0xA0000, 0, 0, 1080)
    struct.pack_into('<I', data, 320, 99)
    struct.pack_into('<IIQQII', data, 328, 0xC0000005, 0, 0, 0x80008190, 2, 0)
    struct.pack_into('<15Q', data, 360, 8, 0x80008190, *([0] * 13))
    struct.pack_into('<II', data, 480, 256, 1200)
    struct.pack_into('<I', data, 1248, 0x10001F)
    struct.pack_into('<Q', data, 1200 + 152, 0x90000000)
    struct.pack_into('<Q', data, 1200 + 248, 0x80008190)
    struct.pack_into('<I', data, 512, 1)
    struct.pack_into('<I', data, 516, 99)
    struct.pack_into('<QII', data, 516 + 24, 0x90000000, 256, 1600)
    struct.pack_into('<Q', data, 1600, 0x7002144E)
    struct.pack_into('<IIQ', data, 576, 16, 48, 1)
    struct.pack_into('<QQIIQIIII', data, 592, 0x80000000, 0, 0, 0, 0xA0000, 0x10000, 0, 0, 0)
    Path(path).write_bytes(data)


class WindowsCrashEvidenceTest(unittest.TestCase):
    def test_dump_maps_execute_address_to_unloaded_module_and_preserves_raw_stack_scope(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'fixture.dmp'; fixture_dump(path)
            report = evidence.parse_minidump(path)
            exception = report['exception']
            self.assertEqual(exception['access_type'], 'execute')
            self.assertIsNone(exception['loaded_module'])
            self.assertEqual(exception['unloaded_module']['path'], 'nvdxgdmal64.dll')
            self.assertEqual(exception['unloaded_module']['offset_hex'], '0x8190')
            self.assertEqual(exception['registers']['rip'], '0x80008190')
            self.assertEqual(exception['address_region']['state_name'], 'MEM_FREE')
            self.assertEqual(exception['raw_stack']['words_in_loaded_modules'][0]['module']['path'], 'DXCore.dll')
            self.assertIn('not a symbol-unwound', exception['raw_stack']['scope'])
            self.assertEqual(report['source_sha256'], evidence.sha256_file(path))

    def test_dump_rejects_non_dump_and_out_of_bounds_streams(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'fixture.dmp'
            path.write_bytes(bytes(32))
            with self.assertRaisesRegex(ValueError, 'not a Windows minidump'):
                evidence.parse_minidump(path)
            fixture_dump(path)
            with path.open('r+b') as handle:
                handle.seek(32 + 2 * 12 + 8); handle.write(struct.pack('<I', 99999))
            with self.assertRaisesRegex(ValueError, 'RVA exceeds'):
                evidence.parse_minidump(path)

    def test_observer_preserves_nonzero_exit_and_ordinary_output(self):
        with tempfile.TemporaryDirectory() as temporary:
            result = evidence.observe_child([sys.executable, '-c', 'print(123); raise SystemExit(7)'], temporary, REPO, .05)
            self.assertEqual(result['exit_code'], 7)
            self.assertEqual(result['unsigned_exit_code'], 7)
            self.assertFalse(result['native_cause_claimed'])
            self.assertIn('123', (Path(temporary) / 'stdout.log').read_text())
            self.assertTrue((Path(temporary) / 'resources.jsonl').read_text().strip())
            command = json.loads((Path(temporary) / 'command.json').read_text())
            self.assertEqual(command['child_env_overrides']['PYTHONFAULTHANDLER'], '1')

    def test_posthoc_resolution_uses_hashed_pe_file_and_preserves_first_second_chance(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); dll = root / 'dummy.dll'
            image = bytearray(512); struct.pack_into('<I', image, 60, 128)
            image[128:132] = b'PE\x00\x00'; struct.pack_into('<HHI', image, 132, 0x8664, 3, 123456)
            struct.pack_into('<I', image, 128 + 24 + 56, 0xA0000); dll.write_bytes(image)
            module = {'base': 0x80000000, 'size': 0, 'path': str(dll), 'state': 'loaded'}
            rows = [{'at': 't1', 'event_code': 6, 'pid': 7, 'tid': 8, 'module': module},
                    {'at': 't2', 'event_code': 7, 'pid': 7, 'tid': 8, 'module': {**module, 'state': 'unloaded'}}]
            for first in (True, False):
                rows.append({'at': 't3', 'event_code': 1, 'pid': 7, 'tid': 99, 'exception':
                    {'code': 0xC0000005, 'address': 0x80008190, 'first_chance': first, 'information': [8, 0x80008190]}})
            rows.append({'at': 't4', 'event_code': 5, 'pid': 7, 'tid': 8, 'exit_code': 0xC0000005})
            path = root / 'events.jsonl'; path.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
            before = path.read_bytes(); result = evidence.correlate_debug_log(path)
            self.assertEqual([row['exception']['first_chance'] for row in result['access_violations']], [True, False])
            self.assertEqual(result['access_violations'][1]['exception']['unloaded_module_resolved']['offset_hex'], '0x8190')
            self.assertIsNone(result['access_violations'][1]['exception']['loaded_module_resolved'])
            self.assertEqual(result['pe_images'][str(dll)]['sha256'], evidence.sha256_file(dll))
            self.assertEqual(path.read_bytes(), before)

    def test_matrix_separates_successful_nvml_stub_import_from_runtime_initialization(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); case = root / 'native_nvml'; outer = case / 'outer_evidence'; outer.mkdir(parents=True)
            evidence.write_json(case / 'case.json', {'mode': 'native', 'argv': ['--cuda-check', 'nvml'],
                'fixture': {'identity': {'source_sha256': {'checkpoint': 'original'}}}})
            evidence.write_json(outer / 'command.json', {'debugger_attached': True})
            evidence.write_json(outer / 'process_result.json', {'unsigned_exit_code': 0, 'pid': 7})
            evidence.write_json(case / 'result.json', {'status': 'COMPLETED', 'terminal': True,
                'evaluation_invariants': {'networks_unchanged': True}, 'source_checkpoint_sha256_after': {'checkpoint': 'original'}})
            evidence.write_json(case / 'progress.json', {'completed_movement_steps': 500})
            (outer / 'debug_events.jsonl').write_text(json.dumps({'event_code': 6, 'module':
                {'base': 0x70000000, 'size': 0x10000, 'path': 'C:/Windows/System32/nvcuda.dll'}}) + '\n' +
                json.dumps({'event_code': 5, 'pid': 7, 'tid': 8, 'exit_code': 0}) + '\n', encoding='utf-8')
            report = evidence.summarize_repro_windows_evidence(root)
            self.assertFalse(report['read_errors'])
            row = report['cases'][0]
            self.assertEqual(row['status'], 'COMPLETED_UAV_CASE')
            self.assertEqual(row['cuda_check_requested'], 'nvml')
            self.assertTrue(row['source_checkpoint_hashes_unchanged'])
            self.assertTrue(row['no_av_observed_in_debugger'])
            self.assertTrue(row['no_driverstore_runtime_init_observed'])
            self.assertEqual(len(row['nvcuda_stub_modules']), 1)

    def test_matrix_missing_debugger_observation_is_unknown_not_proof_of_no_av(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); outer = root / 'plain/outer_evidence'; outer.mkdir(parents=True)
            evidence.write_json(outer / 'command.json', {'debugger_attached': False})
            evidence.write_json(outer / 'process_result.json', {'unsigned_exit_code': 0, 'pid': 7})
            report = evidence.summarize_repro_windows_evidence(root)
            row = report['cases'][0]
            self.assertIsNone(row['no_av_observed_in_debugger'])
            self.assertIsNone(row['no_driverstore_runtime_init_observed'])
            self.assertFalse(row['terminal_result'])
            self.assertEqual(row['status'], 'PROCESS_COMPLETED_WITHOUT_UAV_TERMINAL_RESULT')

    def test_matrix_debugger_claim_without_matching_exit_is_not_complete_observation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); outer = root / 'incomplete/outer_evidence'; outer.mkdir(parents=True)
            evidence.write_json(outer / 'command.json', {'debugger_attached': True})
            evidence.write_json(outer / 'process_result.json', {'unsigned_exit_code': 0, 'pid': 7})
            missing = evidence.summarize_repro_windows_evidence(root)['cases'][0]
            self.assertFalse(missing['debug_observation_complete'])
            self.assertIsNone(missing['no_av_observed_in_debugger'])
            self.assertIsNone(missing['no_driverstore_runtime_init_observed'])
            log = outer / 'debug_events.jsonl'
            log.write_text(json.dumps({'event_code': 5, 'pid': 8, 'exit_code': 0}) + '\n', encoding='utf-8')
            wrong_pid = evidence.summarize_repro_windows_evidence(root)['cases'][0]
            self.assertFalse(wrong_pid['debug_observation_complete'])
            self.assertIsNone(wrong_pid['no_av_observed_in_debugger'])
            log.write_text(json.dumps({'event_code': 5, 'pid': 7, 'exit_code': 7}) + '\n', encoding='utf-8')
            wrong_code = evidence.summarize_repro_windows_evidence(root)['cases'][0]
            self.assertFalse(wrong_code['debug_observation_complete'])
            self.assertIsNone(wrong_code['no_driverstore_runtime_init_observed'])
            evidence.write_json(outer / 'process_result.json', {'pid': 7})
            log.write_text(json.dumps({'event_code': 5, 'pid': 7, 'exit_code': 0}) + '\n', encoding='utf-8')
            missing_code = evidence.summarize_repro_windows_evidence(root)['cases'][0]
            self.assertFalse(missing_code['debug_observation_complete'])
            self.assertIsNone(missing_code['no_av_observed_in_debugger'])

    @unittest.skipUnless(os.name == 'nt' and struct.calcsize('P') == 8, 'Windows AMD64 native debugger')
    def test_debugger_does_not_turn_handled_first_chance_av_into_failure(self):
        with tempfile.TemporaryDirectory() as temporary:
            child_path = Path(temporary) / 'handled_av.py'
            child_path.write_text('import ctypes\ntry:\n    ctypes.windll.kernel32.RaiseException(0xC0000005, 0, 0, None)\nexcept OSError:\n    print("HANDLED_FIRST_CHANCE")\n', encoding='utf-8')
            result = evidence.observe_child([sys.executable, str(child_path)], temporary, REPO, .05, debugger=True)
            self.assertEqual(result['exit_code'], 0)
            rows = [json.loads(line) for line in (Path(temporary) / 'debug_events.jsonl').read_text().splitlines()]
            avs = [row for row in rows if row.get('exception', {}).get('code') == 0xC0000005]
            self.assertTrue(avs)
            self.assertTrue(avs[0]['exception']['first_chance'])
            self.assertTrue(avs[0]['not_declared_fatal'])
            self.assertTrue(avs[0]['dump']['success'])
            self.assertTrue(Path(avs[0]['dump']['path']).is_file())


if __name__ == '__main__':
    unittest.main()
