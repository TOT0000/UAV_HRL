"""Full500-second original A replay regression, with no training or source writes."""
import argparse
import copy
import json
from pathlib import Path
import sys

import numpy as np

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from movement_diagnosis_runner import run_job, write_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();output=args.output.resolve()
    prior=REPO.parent/'results/movement_diagnosis/formal_20261209_v6'
    plan=json.loads((prior/'diagnosis_plan.json').read_text(encoding='utf-8'))
    job=copy.deepcopy(next(j for j in plan['source_jobs'] if j['group']=='A' and j['scenario_index']==0))
    original=Path(job['job_directory'])/'trajectory.npz'
    job.update(kind='policy',snapshot_times=[],job_directory=str(output/'legacy500'))
    row=run_job(job)
    checks={}
    with np.load(original,allow_pickle=False) as old,np.load(row['trajectory_path'],allow_pickle=False) as new:
        for name in old.files:
            checks[name]=bool(np.array_equal(old[name],new[name]))
            if not checks[name]:raise AssertionError(f'legacy500 regression: {name}')
    result=dict(status='PASSED',horizon=500,all_trace_fields_bit_exact=checks,
        no_training_updates=all(row['evaluation_invariants'].values()),
        model_checkpoint='original Legacy A ep200',legacy_missing_control_fields_accepted=True,
        original_trace=str(original),new_trace=row['trajectory_path'])
    write_json(output/'legacy500_regression.json',result)
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
