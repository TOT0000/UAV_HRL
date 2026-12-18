"""Run every critic copy in a separate externally observed CPU-only process.

No retries: failure stops new dispatches and retains all process evidence.
Each process must exit successfully after writing its result, not merely create
a result file. Only frozen data/schedules from the declared plan are used.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from collections import deque
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys

REPO = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def run_one(root, runtime, identity):
    group, seed, condition = identity
    job_dir = root / 'critics' / f'{group}_{seed}_{condition}'
    job_dir.mkdir(parents=True, exist_ok=True)
    evidence = job_dir / 'execution_evidence'
    if (evidence / 'process_result.json').exists():
        raise FileExistsError('Do not overwrite process evidence; use a new run if necessary')
    command = [sys.executable, '-X', 'utf8', str(REPO / 'diagnostics/windows_crash_evidence.py'),
               '--output-dir', str(evidence), '--cwd', str(REPO), '--',
               sys.executable, '-X', 'utf8', '-X', 'faulthandler', str(REPO / 'diagnostics/cpu_diagnosis_launcher.py'),
               '--runtime', str(runtime), '--proof', str(job_dir / 'runtime_proof.json'), '--',
               str(REPO / 'diagnostics/run_delay_critic_controls.py'), '--output-dir', str(root),
               '--phase', 'job', '--group', group, '--seed', str(seed), '--condition', condition]
    completed = subprocess.run(command, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=600)
    (job_dir / 'wrapper_stdout.log').write_bytes(completed.stdout)
    (job_dir / 'wrapper_stderr.log').write_bytes(completed.stderr)
    external = read(evidence / 'process_result.json') if (evidence / 'process_result.json').exists() else {}
    result = read(job_dir / 'result.json') if (job_dir / 'result.json').exists() else {}
    runtime_proof = read(job_dir / 'runtime_proof.json') if (job_dir / 'runtime_proof.json').exists() else {}
    stderr = (evidence / 'stderr.log').read_text(encoding='utf-8', errors='replace') if (evidence / 'stderr.log').exists() else ''
    valid = (completed.returncode == 0 and external.get('unsigned_exit_code') == 0 and result.get('status') == 'COMPLETED'
             and result.get('torch_version') == '2.13.0+cpu' and runtime_proof.get('cuda_compiled') is False
             and 'fatal exception' not in stderr.lower() and 'access violation' not in stderr.lower())
    return dict(group=group, seed=seed, condition=condition, status='COMPLETED' if valid else 'FAILED',
                wrapper_exit=completed.returncode, external_exit=external.get('unsigned_exit_code'),
                torch_version=result.get('torch_version'), wall_seconds=external.get('wall_seconds'),
                result_sha256=sha(job_dir / 'result.json') if result else None, stderr_bytes=len(stderr.encode('utf-8')),
                process_result=str(evidence / 'process_result.json'))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args(argv)
    root = args.directory.resolve()
    plan = read(root / 'plan.json')
    runtime = Path(plan['execution_runtime']['path'])
    if not (root / 'preflight_verification.json').exists():
        raise ValueError('Run independent preflight first')
    preflight = read(root / 'preflight_verification.json')
    if preflight.get('status') not in ('PASSED', 'PASS'):
        raise ValueError('Preflight has not passed')
    jobs = deque((g, s, c) for g in plan['groups'] for s in plan['seeds'] for c in plan['conditions'])
    manifest = dict(schema='cpu-critic-external-dispatch-v1', status='RUNNING', started_utc=datetime.now(timezone.utc).isoformat(),
                    plan_sha256=sha(root / 'plan.json'), dispatcher_sha256=sha(__file__), workers=args.workers,
                    planned_jobs=[list(x) for x in jobs], automatic_retries=0, results=[])
    write(root / 'dispatch_manifest.json', manifest)
    failed = False
    with (root / 'dispatch_progress.jsonl').open('w', encoding='utf-8', buffering=1) as progress, ThreadPoolExecutor(max_workers=args.workers) as pool:
        active = {pool.submit(run_one, root, runtime, jobs.popleft()) for _ in range(min(args.workers, len(jobs)))}
        while active:
            done, active = wait(active, return_when=FIRST_COMPLETED)
            for future in done:
                try:
                    result = future.result()
                except Exception as error:
                    result = dict(status='FAILED', error_type=type(error).__name__, error=str(error))
                failed |= result['status'] != 'COMPLETED'
                manifest['results'].append(result)
                progress.write(json.dumps(result, ensure_ascii=False) + '\n'); progress.flush()
                print(json.dumps(result, ensure_ascii=False), flush=True)
            if not failed:
                while jobs and len(active) < args.workers:
                    active.add(pool.submit(run_one, root, runtime, jobs.popleft()))
    manifest.update(status='FAILED' if failed else 'COMPLETED', finished_utc=datetime.now(timezone.utc).isoformat(),
                    not_started_jobs=[list(x) for x in jobs])
    write(root / 'dispatch_manifest.json', manifest)
    raise SystemExit(1 if failed else 0)


if __name__ == '__main__':
    main()
