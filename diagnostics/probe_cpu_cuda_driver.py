"""Minimal CPU-only CUDA availability probe; no UAV, snapshots or evaluation.

The parent imports only the standard library. Each fresh child differs only in
PYTORCH_NVML_BASED_CUDA_CHECK and performs the former td3 import-time CUDA
availability calls, followed by bounded standard-library hashing work.
"""
from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
from datetime import datetime, timezone
import faulthandler
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, row):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(row, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def module_paths():
    """Read module filenames through documented Windows PSAPI calls."""
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    psapi = ctypes.WinDLL('psapi', use_last_error=True)
    kernel.GetCurrentProcess.argtypes = []
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.EnumProcessModulesEx.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.HMODULE), wintypes.DWORD, ctypes.POINTER(wintypes.DWORD), wintypes.DWORD]
    psapi.EnumProcessModulesEx.restype = wintypes.BOOL
    psapi.GetModuleFileNameExW.argtypes = [wintypes.HANDLE, wintypes.HMODULE, wintypes.LPWSTR, wintypes.DWORD]
    psapi.GetModuleFileNameExW.restype = wintypes.DWORD
    handle = kernel.GetCurrentProcess()
    modules = (wintypes.HMODULE * 4096)()
    needed = wintypes.DWORD()
    if not psapi.EnumProcessModulesEx(handle, modules, ctypes.sizeof(modules), ctypes.byref(needed), 3):
        return {'error': ctypes.get_last_error()}
    count = min(needed.value // ctypes.sizeof(wintypes.HMODULE), len(modules))
    names = []
    for index in range(count):
        buffer = ctypes.create_unicode_buffer(32768)
        if psapi.GetModuleFileNameExW(handle, modules[index], buffer, len(buffer)):
            names.append(buffer.value)
    relevant = [path for path in names if any(term in Path(path).name.lower() for term in ('nvcuda', 'nvml', 'nvdxgdmal', 'cudart', 'torch_cuda', 'c10_cuda'))]
    return {'all_modules': sorted(names), 'cuda_related_modules': sorted(relevant), 'module_count': len(names)}


def append_event(output, row):
    event = {'utc': utc_now(), 'pid': os.getpid(), **row}
    with (output / 'events.jsonl').open('a', encoding='utf-8') as handle:
        handle.write(json.dumps(event, ensure_ascii=False) + '\n')
        handle.flush()
        os.fsync(handle.fileno())
    print(json.dumps(event, ensure_ascii=False), flush=True)


def child(output, seconds):
    output.mkdir(parents=True, exist_ok=True)
    faulthandler.enable(all_threads=True)
    append_event(output, {'stage': 'before_torch_import', 'modules': module_paths()})
    import torch
    append_event(output, {'stage': 'after_torch_import', 'torch_version': torch.__version__, 'modules': module_paths()})
    # Exact former td3 import-time queries; no CUDA tensors or GPU work.
    first_available = torch.cuda.is_available()
    second_available = torch.cuda.is_available()
    devices = torch.cuda.device_count()
    if first_available or second_available or devices:
        raise AssertionError('CPU probe unexpectedly found a visible CUDA device')
    append_event(output, {'stage': 'after_cuda_queries', 'first_available': first_available,
                          'second_available': second_available, 'device_count': devices,
                          'cuda_initialized': torch.cuda.is_initialized(), 'modules': module_paths()})
    started = time.monotonic()
    next_heartbeat = 0.0
    iterations = 0
    block = bytes(range(256)) * 4
    checksum = ''
    while time.monotonic() - started < seconds:
        for _ in range(5000):
            checksum = hashlib.sha256(block).hexdigest()
        iterations += 5000
        elapsed = time.monotonic() - started
        if elapsed >= next_heartbeat:
            row = {'stage': 'hash_workload', 'elapsed_seconds': elapsed, 'iterations': iterations,
                   'checksum': checksum, 'modules': module_paths()}
            append_event(output, row)
            write_json(output / 'progress.json', row)
            next_heartbeat = elapsed + 5.0
        time.sleep(0.005)
    final = {'status': 'COMPLETED', 'seconds_requested': seconds, 'elapsed_seconds': time.monotonic() - started,
             'iterations': iterations, 'checksum': checksum, 'cuda_initialized': torch.cuda.is_initialized(),
             'modules': module_paths()}
    append_event(output, {'stage': 'completed', **final})
    write_json(output / 'result.json', final)
    return 0


def parent(output, cases, seconds, bare=False):
    output.mkdir(parents=True, exist_ok=True)
    versions = {}
    for package in ('torch', 'numpy', 'scipy', 'pandas', 'matplotlib'):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    plan = {'scope': 'CPU torch import/availability only; no UAV modules, evaluation, snapshot, model or training',
            'python': sys.version, 'executable': sys.executable, 'versions': versions,
            'seconds_per_case': seconds, 'cases': cases, 'bare_no_psapi_no_hash': bare, 'created_utc': utc_now(),
            'parent_script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'child_script_sha256': hashlib.sha256((Path(__file__).with_name('minimal_cpu_availability.py') if bare else Path(__file__)).read_bytes()).hexdigest()}
    write_json(output / 'plan.json', plan)
    results = []
    for case in cases:
        case_dir = output / case
        case_dir.mkdir(parents=True, exist_ok=True)
        environment = os.environ.copy()
        environment.update(CUDA_VISIBLE_DEVICES='-1', PYTHONFAULTHANDLER='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
        if case == 'nvml':
            environment['PYTORCH_NVML_BASED_CUDA_CHECK'] = '1'
        else:
            environment.pop('PYTORCH_NVML_BASED_CUDA_CHECK', None)
        if bare:
            command = [sys.executable, '-X', 'utf8', '-X', 'faulthandler',
                       str(Path(__file__).with_name('minimal_cpu_availability.py').resolve()), str(seconds)]
        else:
            command = [sys.executable, '-X', 'utf8', '-X', 'faulthandler', str(Path(__file__).resolve()),
                       '--child', '--output-dir', str(case_dir), '--seconds', str(seconds)]
        row = {'case': case, 'command': command, 'selected_environment': {name: environment.get(name) for name in
               ('CUDA_VISIBLE_DEVICES', 'PYTORCH_NVML_BASED_CUDA_CHECK', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'PYTHONFAULTHANDLER')},
               'started_utc': utc_now()}
        started = time.monotonic()
        with (case_dir / 'stdout.log').open('w', encoding='utf-8') as stdout, (case_dir / 'stderr.log').open('w', encoding='utf-8') as stderr:
            process = subprocess.Popen(command, stdout=stdout, stderr=stderr, env=environment,
                                       creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            row['child_pid'] = process.pid
            write_json(case_dir / 'command.json', row)
            print(json.dumps({'case': case, 'child_pid': process.pid, 'status': 'RUNNING', 'output': str(case_dir)}), flush=True)
            code = process.wait()
        row.update(returncode=code, returncode_hex=f'0x{code & 0xffffffff:08X}', elapsed_seconds=time.monotonic() - started,
                   finished_utc=utc_now(), committed_result=(case_dir / 'result.json').is_file())
        row['bare_completion_marker'] = bare and 'BARE_COMPLETED' in (case_dir / 'stdout.log').read_text(encoding='utf-8')
        row['passed'] = code == 0 and (row['bare_completion_marker'] if bare else row['committed_result'])
        write_json(case_dir / 'external_exit.json', row)
        results.append(row)
        write_json(output / 'summary.json', {'results': results, 'all_completed': len(results) == len(cases) and all(r['passed'] for r in results)})
        print(json.dumps({key: row[key] for key in ('case', 'child_pid', 'returncode', 'returncode_hex', 'elapsed_seconds', 'passed')}), flush=True)
    return 0 if all(row['passed'] for row in results) else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--seconds', type=float, default=120)
    parser.add_argument('--case', choices=('default', 'nvml', 'both'), default='both')
    parser.add_argument('--bare', action='store_true', help='child only imports torch, queries CUDA and sleeps; no module enumeration or hash workload')
    parser.add_argument('--child', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not 0 < args.seconds <= 600:
        parser.error('seconds must be in (0, 600]')
    output = args.output_dir.resolve()
    if args.child:
        return child(output, args.seconds)
    return parent(output, ['default', 'nvml'] if args.case == 'both' else [args.case], args.seconds, bare=args.bare)


if __name__ == '__main__':
    raise SystemExit(main())
