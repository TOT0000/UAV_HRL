"""Bounded unittest suite for the opt-in cost contract; use CPU launcher."""
from pathlib import Path
import json
import sys
import unittest

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))

if __name__=='__main__':
    import torch
    if torch.__version__!='2.13.0+cpu' or torch.cuda._is_compiled():
        raise RuntimeError('use the isolated CPU diagnosis launcher')
    torch.set_num_threads(1)
    suite=unittest.defaultTestLoader.discover(str(REPO/'tests'),pattern='test_episode_rate*.py')
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    summary=dict(tests_run=result.testsRun,failures=len(result.failures),errors=len(result.errors),
                 successful=result.wasSuccessful(),torch_version=torch.__version__)
    print(json.dumps(summary),flush=True)
    if len(sys.argv)>1:
        path=Path(sys.argv[1]);path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    raise SystemExit(0 if result.wasSuccessful() else 1)
