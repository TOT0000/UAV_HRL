"""No UAV, snapshot, hashing, PSAPI, ctypes, model or evaluation."""
import os
import sys
import time

print('PID', os.getpid(), 'BEFORE_TORCH_IMPORT', flush=True)
import torch
print('AFTER_TORCH_IMPORT', flush=True)
print('CUDA_AVAILABLE', torch.cuda.is_available(), flush=True)
print('AFTER_CUDA_QUERY', flush=True)
time.sleep(float(sys.argv[1]))
print('BARE_COMPLETED', flush=True)
