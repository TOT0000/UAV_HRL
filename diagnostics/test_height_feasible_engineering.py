"""Bounded affected-contract unittest suite; invoke through the CPU launcher."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import sys
import time
import unittest

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
sys.path.insert(1,str(REPO/'tests'))
MODULES=(
    'tests.test_height_feasible_control',
    'tests.test_height_feasible_td3',
    'tests.test_height_feasible_config',
    'tests.test_height_feasible_checkpoint',
    'tests.test_height_control_summary',
    'tests.test_height_feasible_engineering',
    'tests.test_movement_critic_encoding',
    'tests.test_movement_ablation_contract',
    'tests.test_formal_checkpoint_validation',
    'tests.test_movement_mask_checkpoints',
    'tests.test_resume_recovery',
    'tests.test_training_checkpoints',
)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--modules',nargs='+',default=list(MODULES))
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError('preserve prior test evidence')
    import torch
    if torch.cuda._is_compiled() or torch.version.cuda is not None:raise RuntimeError('isolated CPU runtime required')
    torch.set_num_threads(1)
    started=time.monotonic();stream=io.StringIO()
    suite=unittest.defaultTestLoader.loadTestsFromNames(args.modules)
    result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    report=dict(status='PASSED' if result.wasSuccessful() else 'FAILED',
        completed_utc=datetime.now(timezone.utc).isoformat(),wall_seconds=time.monotonic()-started,
        torch_version=torch.__version__,cuda_compiled=False,modules=args.modules,tests_run=result.testsRun,
        failures=[dict(test=str(t),traceback=message) for t,message in result.failures],
        errors=[dict(test=str(t),traceback=message) for t,message in result.errors],
        skipped=[dict(test=str(t),reason=reason) for t,reason in result.skipped],
        transcript=stream.getvalue(),scope='Unit/contract/regression checks; not formal performance training')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({key:report[key] for key in ('status','tests_run','wall_seconds')}),flush=True)
    if not result.wasSuccessful():
        print(stream.getvalue(),file=sys.stderr,flush=True)
        raise SystemExit(1)


if __name__=='__main__':main()
