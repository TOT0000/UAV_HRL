"""Use an isolated CPU Torch wheel without changing the original environment.

Only this child and its spawned workers receive the overlay path. This module
does not patch Torch, optimizers, autograd, driver DLLs or production settings.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys


def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def runtime_identity(runtime):
    runtime = Path(runtime).resolve()
    metadata = list(runtime.glob('torch-*.dist-info/METADATA'))
    if len(metadata) != 1:
        raise ValueError('requires exactly one isolated Torch distribution')
    version = next(line.split(': ', 1)[1] for line in metadata[0].read_text(encoding='utf-8').splitlines() if line.startswith('Version: '))
    if version != '2.13.0+cpu':
        raise ValueError('this control freezes Torch 2.13.0+cpu, not a version upgrade')
    files = [metadata[0], metadata[0].parent / 'RECORD', runtime / 'torch/__init__.py',
             runtime / 'torch/lib/torch_cpu.dll', *runtime.glob('torch/_C*.pyd')]
    return dict(path=str(runtime), torch_version=version, official_index='https://download.pytorch.org/whl/cpu/torch/',
                install_scope='pip --target --no-deps --no-cache-dir; original GPU environment retained',
                selected_package_sha256={str(p): sha(p) for p in files},
                installed_utc_observation=datetime.now(timezone.utc).isoformat())


def prepare_plan(source, output, runtime):
    source, output = Path(source).resolve(), Path(output).resolve()
    if (output / 'plan.json').exists():
        raise FileExistsError('do not replace an existing frozen plan')
    plan_path = source / 'plan.json'
    plan = json.loads(plan_path.read_text(encoding='utf-8'))
    for item in plan['groups'].values():
        for split in ('train', 'validation'):
            if sha(item[split]['path']) != item[split]['sha256']:
                raise ValueError('source cache changed')
        for schedule in item['schedules'].values():
            if sha(schedule['path']) != schedule['sha256']:
                raise ValueError('source sampling schedule changed')
    plan['execution_runtime'] = runtime_identity(runtime)
    plan['runtime_plan_source'] = dict(path=str(plan_path), sha256=sha(plan_path),
                                       reason='isolate compiled CPU autograd after fresh native fault evidence',
                                       data_and_parameter_schedules_reused=True, completed_critic_results_reused=False,
                                       model_optimizer_math_or_hyperparameters_changed=False)
    plan['created_utc'] = datetime.now(timezone.utc).isoformat()
    dump(output / 'plan.json', plan)
    return plan


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime', type=Path, required=True)
    parser.add_argument('--prepare-plan-from', type=Path)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--proof', type=Path)
    parser.add_argument('program', nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if args.prepare_plan_from:
        if args.output_dir is None:
            parser.error('prepare requires output-dir')
        plan = prepare_plan(args.prepare_plan_from, args.output_dir, args.runtime)
        print(json.dumps(dict(status='PREPARED_CPU_RUNTIME', version=plan['execution_runtime']['torch_version'])), flush=True)
        return
    program = args.program[1:] if args.program and args.program[0] == '--' else args.program
    if not program:
        parser.error('specify a Python script after --')
    runtime = args.runtime.resolve()
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    os.environ['PYTORCH_NVML_BASED_CUDA_CHECK'] = '1'
    os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('MKL_NUM_THREADS', '1')
    previous = os.environ.get('PYTHONPATH', '')
    os.environ['PYTHONPATH'] = str(runtime) + (os.pathsep + previous if previous else '')
    sys.path.insert(0, str(runtime))
    import torch
    if not Path(torch.__file__).resolve().is_relative_to(runtime) or torch.__version__ != '2.13.0+cpu' or torch.cuda._is_compiled() or torch.version.cuda is not None:
        raise RuntimeError('CPU-only runtime proof failed; refuse to start any optimizer')
    if args.proof:
        dump(args.proof, dict(**runtime_identity(runtime), torch_file=torch.__file__, cuda_compiled=False,
                              torch_version_cuda=None, executable=sys.executable,
                              child_only_pythonpath=os.environ['PYTHONPATH'], program=program))
    sys.argv = program
    # runpy does not add the target script directory as a normal Python launch
    # would; retain the CPU overlay first, then make sibling imports available.
    sys.path.insert(1, str(Path(program[0]).resolve().parent))
    runpy.run_path(program[0], run_name='__main__')


if __name__ == '__main__':
    main()
