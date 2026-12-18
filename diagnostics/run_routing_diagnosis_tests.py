"""Run the observer/identity/census/budget tests in the isolated CPU runtime."""
import argparse
import json
from pathlib import Path
import sys
import unittest

repo=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(repo))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    import torch
    if torch.__version__!='2.13.0+cpu' or torch.cuda._is_compiled():raise RuntimeError('use the isolated CPU launcher')
    torch.set_num_threads(1)
    names=['tests.test_routing_packet_trace','tests.test_routing_opportunity_census',
           'tests.test_routing_additional_pairs','tests.test_summarize_routing_additional_pairs']
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(names))
    summary=dict(status='PASSED' if result.wasSuccessful() else 'FAILED',tests=result.testsRun,
                 errors=len(result.errors),failures=len(result.failures),modules=names,torch_version=torch.__version__)
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(summary),flush=True)
    raise SystemExit(0 if result.wasSuccessful() else 1)
