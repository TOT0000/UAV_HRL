"""Run only altitude-Q and affected movement regression unittests on CPU."""
from __future__ import annotations
import argparse
import contextlib
import hashlib
import io
import json
from pathlib import Path
import sys
import time
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(1,str(ROOT/'tests'))
DEFAULT_MODULES=['test_altitude_boundary_q','test_movement_diagnosis_snapshot',
    'test_movement_diagnosis_reward','test_movement_diagnosis_flow','test_movement_critic_encoding']


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--modules',nargs='+',default=DEFAULT_MODULES)
    args=parser.parse_args();out=args.output_dir.resolve()
    if (out/'tests.json').exists():raise FileExistsError('preserve prior test evidence')
    out.mkdir(parents=True,exist_ok=True)
    import torch
    if torch.cuda._is_compiled() or torch.version.cuda is not None:raise RuntimeError('CPU launcher is required')
    torch.set_num_threads(1)
    stdout=io.StringIO();stderr=io.StringIO();started=time.perf_counter()
    with contextlib.redirect_stdout(stdout),contextlib.redirect_stderr(stderr):
        suite=unittest.defaultTestLoader.loadTestsFromNames(args.modules)
        result=unittest.TextTestRunner(stream=stderr,verbosity=2).run(suite)
    (out/'stdout.log').write_text(stdout.getvalue(),encoding='utf8')
    (out/'stderr.log').write_text(stderr.getvalue(),encoding='utf8')
    source_paths=[ROOT/'diagnostics/altitude_boundary_q.py',Path(__file__),
        *[ROOT/'tests'/f'{name}.py' for name in args.modules]]
    report=dict(status='PASS' if result.wasSuccessful() else 'FAIL',modules=args.modules,
        tests_run=result.testsRun,failures=[str(test) for test,_ in result.failures],
        errors=[str(test) for test,_ in result.errors],skipped=[dict(test=str(test),reason=reason) for test,reason in result.skipped],
        elapsed_seconds=time.perf_counter()-started,torch_version=torch.__version__,cuda_compiled=False,
        source_sha256={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in source_paths if path.exists()},
        stdout=str(out/'stdout.log'),stderr=str(out/'stderr.log'))
    (out/'tests.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
    print(json.dumps(report,ensure_ascii=False),flush=True)
    if not result.wasSuccessful():
        print(stderr.getvalue(),file=sys.stderr,flush=True)
        raise SystemExit(1)


if __name__=='__main__':main()
