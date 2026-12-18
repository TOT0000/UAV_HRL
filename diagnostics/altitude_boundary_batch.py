"""Bounded standard-library CPU launcher for the altitude experiment."""
from __future__ import annotations
import argparse
from collections import deque
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

REPO=Path(__file__).resolve().parents[1]
DEFAULT=REPO.parent/'results/altitude_boundary_diagnosis/20261210_v1'
RUNTIME=REPO.parent/'results/delay_dual_diagnosis/20261209_v1/cpu_torch_runtime'


def dump(path,value):
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf8')
    temp.replace(path)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['sources','baselines','nonbaseline','pilot'])
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--output',type=Path,default=DEFAULT)
    args=parser.parse_args()
    if not 1<=args.workers<=3:raise ValueError('only1..3 workers')
    if args.stage=='pilot' and args.workers!=1:raise ValueError('pilot runs baseline then zero sequentially; use --workers 1')
    output=args.output.resolve();execution=output/'execution';execution.mkdir(parents=True,exist_ok=True)
    if args.stage=='sources':
        plan=json.loads((output/'plan.json').read_text(encoding='utf8'))
        queue=deque((f'source_{j["scenario_index"]:03d}',['source','--scene',str(j['scenario_index'])],Path(j['job_directory'])) for j in plan['source_jobs'])
    else:
        jobs=json.loads((output/'branch_jobs.json').read_text(encoding='utf8'))
        selected=[(i,j) for i,j in enumerate(jobs) if (args.stage=='baselines' and j['candidate_id']=='actor') or (args.stage=='nonbaseline' and j['candidate_id']!='actor') or (args.stage=='pilot' and i in [0,1])]
        if args.stage=='nonbaseline':
            gate=json.loads((output/'baseline_gate.json').read_text(encoding='utf8'))
            if gate['status']!='PASSED':raise AssertionError('baseline gate required')
        queue=deque((f'tail_{i:03d}',['job','--job-index',str(i)],Path(j['job_directory'])) for i,j in selected)
    running={};finished=[];failures=[];started=time.monotonic();last_sample=0
    with (execution/f'{args.stage}_resources.jsonl').open('a',encoding='utf8') as resources:
        while queue or running:
            while queue and len(running)<args.workers and not failures:
                name,extra,jobdir=queue.popleft()
                command=[sys.executable,'-B','-u','-X','utf8','-X','faulthandler','diagnostics/cpu_diagnosis_launcher.py','--runtime',str(RUNTIME),'--proof',str(execution/f'{name}_runtime.json'),'--','diagnostics/altitude_boundary_runner.py',*extra,'--output',str(output)]
                stream=(execution/f'{name}_process.log').open('ab')
                process=subprocess.Popen(command,cwd=REPO,stdout=stream,stderr=subprocess.STDOUT)
                running[process.pid]=(process,stream,name,time.monotonic(),command,jobdir)
                print(json.dumps({'event':'START','name':name,'pid':process.pid,'command':command}),flush=True)
            for pid,item in list(running.items()):
                process,stream,name,t0,command,jobdir=item
                exitcode=process.poll()
                if exitcode is None:continue
                stream.close();row={'name':name,'pid':pid,'exit_code':exitcode,'wall_seconds':time.monotonic()-t0,'command':command,'result_path':str(jobdir/'altitude_result.json')}
                dump(execution/f'{name}_exit.json',row)
                (finished if exitcode==0 else failures).append(row)
                del running[pid]
                print(json.dumps({'event':'FINISHED',**row}),flush=True)
            now=time.monotonic()
            if now-last_sample>=30:
                usage={'utc':datetime.now(timezone.utc).isoformat(),'elapsed_seconds':now-started,'active_pids':list(running),'queue_count':len(queue),'finished_count':len(finished),'disk_free_bytes':shutil.disk_usage(output).free}
                try:
                    import psutil
                    memory=psutil.virtual_memory();usage.update(system_available_bytes=memory.available,system_total_bytes=memory.total,system_commit=psutil.swap_memory()._asdict())
                    usage['processes']={str(pid):psutil.Process(pid).memory_info()._asdict() for pid in running}
                except (ImportError,ProcessLookupError):pass
                resources.write(json.dumps(usage)+'\n');resources.flush();last_sample=now
                dump(execution/f'{args.stage}_status.json',{'stage':args.stage,'active':list(running),'remaining':len(queue),'finished':finished,'failures':failures,'elapsed_seconds':now-started})
            if failures and not running:break
            time.sleep(1)
    status={'stage':args.stage,'status':'FAILED' if failures else 'COMPLETE','finished':finished,'failures':failures,'unstarted':len(queue),'wall_seconds':time.monotonic()-started}
    dump(execution/f'{args.stage}_status.json',status)
    if failures:raise SystemExit(1)


if __name__=='__main__':main()
