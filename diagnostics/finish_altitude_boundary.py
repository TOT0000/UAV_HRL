"""Finish verification/reporting only after the bounded rollout manifest completes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    execution = output / 'execution'
    target = execution / 'finalization.json'
    if target.exists():
        raise FileExistsError('preserve an existing finalization record')
    while True:
        stage = json.loads((execution / 'nonbaseline_status.json').read_text(encoding='utf-8'))
        if stage.get('failures') or stage.get('status') == 'FAILED':
            raise RuntimeError('bounded rollouts failed; do not finalize or retry blindly')
        if stage.get('status') == 'COMPLETE':
            if len(stage['finished']) != 72 or stage.get('unstarted'):
                raise AssertionError('incomplete alternative branch population')
            break
        print(json.dumps(dict(status='WAITING_FOR_FULL_TERMINAL_BRANCHES',
                              alternatives_complete=len(stage.get('finished', [])))), flush=True)
        time.sleep(30)
    commands = [
        ['diagnostics/verify_altitude_boundary.py', '--output', str(output)],
        ['diagnostics/altitude_boundary_protection.py', '--verify', str(output / 'protection_before.json'),
         '--output', str(output / 'protection_after.json')],
        ['diagnostics/analyze_altitude_boundary.py', '--output-dir', str(output)],
    ]
    record = dict(status='RUNNING', completed=[])
    target.write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
    for index, arguments in enumerate(commands):
        command = [sys.executable, '-B', '-u', '-X', 'utf8', *arguments]
        logfile = execution / f'finalization_{index:02d}.log'
        with logfile.open('x', encoding='utf-8') as stream:
            completed = subprocess.run(command, cwd=REPO, stdout=stream, stderr=subprocess.STDOUT)
        step = dict(command=command, exit_code=completed.returncode, log=str(logfile))
        record['completed'].append(step)
        record['status'] = 'FAILED' if completed.returncode else 'RUNNING'
        target.write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
        print(json.dumps(step), flush=True)
        if completed.returncode:
            raise SystemExit(completed.returncode)
    record['status'] = 'COMPLETE'
    target.write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(dict(status='COMPLETE_VERIFIED_REPORTED', output=str(output))), flush=True)


if __name__ == '__main__':
    main()
