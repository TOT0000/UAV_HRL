"""The CPU diagnostic entrypoints must not invoke CUDA's runtime probe."""
import json
from pathlib import Path
import subprocess
import sys
import unittest


REPO = Path(__file__).resolve().parents[1]
CHILD = r'''
import json, os, runpy, sys
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['PYTORCH_NVML_BASED_CUDA_CHECK'] = '0'
import torch
calls = []
def forbidden_runtime_check():
    calls.append(True)
    raise AssertionError('CPU diagnosis invoked CUDA runtime availability')
torch._C._cuda_getDeviceCount = forbidden_runtime_check
runpy.run_path(sys.argv[1], run_name='cpu_diagnosis_import_test')
assert os.environ['CUDA_VISIBLE_DEVICES'] == '-1'
assert os.environ['PYTORCH_NVML_BASED_CUDA_CHECK'] == '1'
assert not torch.cuda.is_available()
assert torch.cuda.device_count() == 0
assert not calls
print(json.dumps({'cuda_runtime_calls': len(calls), 'cuda_available': False}))
'''


class MovementCpuCudaCheckTest(unittest.TestCase):
    def test_all_cpu_entrypoints_bypass_cuda_runtime_probe(self):
        for relative in ('run_movement_diagnosis.py', 'run_movement_diagnosis_shard.py',
                         'diagnostics/chunked_movement_diagnosis.py',
                         'diagnostics/recover_chunk_manifest.py'):
            with self.subTest(entry=relative):
                child = subprocess.run([sys.executable, '-X', 'utf8', '-c', CHILD,
                                        str(REPO / relative)], cwd=REPO,
                                       capture_output=True, text=True, timeout=60)
                self.assertEqual(child.returncode, 0, child.stdout + child.stderr)
                result = json.loads(child.stdout.splitlines()[-1])
                self.assertEqual(result['cuda_runtime_calls'], 0)


if __name__ == '__main__':
    unittest.main()
