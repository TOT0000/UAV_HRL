"""Bounded, evaluation-only real routing-action pairs from saved movement snapshots."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

REPO=Path(__file__).resolve().parents[1]


def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path):
    with Path(path).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def write(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def run_pair(plan_path,pair_id):
    # Only an isolated CPU-launcher child may import the simulation stack.
    os.environ['CUDA_VISIBLE_DEVICES']='-1';os.environ['PYTORCH_NVML_BASED_CUDA_CHECK']='1'
    sys.path.insert(0,str(REPO))
    import numpy as np
    import torch
    if torch.__version__!='2.13.0+cpu' or torch.cuda._is_compiled():
        raise RuntimeError('requires the verified isolated CPU runtime')
    from movement_diagnosis_runner import DiagnosisController,run_job
    plan=read(plan_path);pair=next(p for p in plan['pairs'] if p['pair_id']==pair_id)
    root=Path(pair['directory']);before={p:sha(p) for p in pair['checkpoint_paths']}

    class RouteController(DiagnosisController):
        def __init__(self,job):
            super().__init__(job);self.route_event=None;self.live=None;self.prefix_routing=None;self.final_routing=None
            self.pending_events={};self.pending_slot=None;self.executed_service=None
        def configure_models(self,context):
            super().configure_models(context)
            self.router.diagnostic_routing_action_override=self.override_route
        def restore_runtime(self,context):
            restored=super().restore_runtime(context)
            self.prefix_routing=float(restored['episode_routing_reward'])
            return restored
        def select_action(self,context):
            self.live=context
            return super().select_action(context)
        def observe_step(self,context):
            super().observe_step(context)
            self.final_routing=float(context['episode_routing_reward'])
        def override_route(self,*,uid,slot_index,state,mask,selected_action,selected_prefix):
            if self.route_event is not None or self.live is None:return None
            expected=self.job.get('routing_expected_event')
            if expected is not None and (int(slot_index),int(uid))!=(expected['slot_index'],expected['uid']):return None
            if self.pending_slot!=int(slot_index):self.pending_events={};self.pending_slot=int(slot_index)
            legal=[int(x) for x in np.flatnonzero(mask) if int(x)!=int(uid)]
            engine=self.live['packet_engine'];env=self.live['env']
            hol=engine.get_hol_packet(uid)
            if len(legal)<2 or hol is None or selected_action not in legal:return None
            other=[a for a in legal if a!=selected_action]
            if env.GS_ID in other:alternative=int(env.GS_ID)
            else:
                gs=np.asarray(env.GS_pos,dtype=float)
                alternative=max(other,key=lambda a:(float(np.linalg.norm(np.asarray(env.uav_dict[a].get_position())-gs)), -a))
            event=dict(uid=int(uid),slot_index=int(slot_index),time_seconds=float(env.current_time),
                       state_sha256=hashlib.sha256(np.asarray(state,dtype=np.float32).tobytes()).hexdigest(),
                       mask_sha256=hashlib.sha256(np.asarray(mask,dtype=bool).tobytes()).hexdigest(),
                       legal_actions=legal,selected_prefix={str(k):int(v) for k,v in selected_prefix.items()},
                       policy_action=int(selected_action),alternative_action=int(alternative),
                       hol_already_overdue=bool(float(hol['deadline_abs'])<float(env.current_time)))
            if expected is not None:
                if event!=expected:raise AssertionError('routing candidate state/prefix differs from reference')
                self.route_event=event
                return alternative
            self.pending_events[int(uid)]=event
            return None
        def observe_service(self,result):
            links=[link for link in result.get('active_links',[]) if float(link.get('transmitted_bits',0.0))>0.0]
            if self.route_event is None:
                candidates=[(event,link) for uid,event in self.pending_events.items() for link in links
                            if int(link['sender_id'])==uid and int(link['receiver_id'])==event['policy_action']]
                if candidates:
                    # Predeclared chronological slot, then sender ID; never select by tail outcome.
                    event,link=min(candidates,key=lambda item:item[0]['uid'])
                    self.route_event=event;self.executed_service=dict(link)
            elif self.executed_service is None and self.pending_slot==self.route_event['slot_index']:
                chosen=self.route_event['alternative_action'] if self.job['routing_variant']=='alternative_1' else self.route_event['policy_action']
                self.executed_service={
                    'sender_id':self.route_event['uid'],'receiver_id':chosen,
                    'transmitted_bits':sum(float(link['transmitted_bits']) for link in links if int(link['sender_id'])==self.route_event['uid'] and int(link['receiver_id'])==chosen),
                    'selected_action_reached_service':True,
                }

    captured=[]
    from Packet_scheduler_v1 import PacketEngine
    original_serve=PacketEngine.serve_event_driven_slot
    def observed_serve(engine,*args,**kwargs):
        result=original_serve(engine,*args,**kwargs)
        if captured:captured[-1].observe_service(result)
        return result
    PacketEngine.serve_event_driven_slot=observed_serve
    def factory(job):
        controller=RouteController(job);captured.append(controller);return controller
    reference_job=copy.deepcopy(pair['base_job'])
    reference_job.update(job_directory=str(root/'reference'),routing_variant='reference')
    reference=run_job(reference_job,controller_factory=factory);ref=captured[-1]
    if ref.route_event is None:
        write(root/'pair_result.json',dict(status='INSUFFICIENT_NO_ROUTING_CHOICE',pair_id=pair_id,records=[]))
        return
    # The baseline must replay the old source exactly under the current legacy path.
    with np.load(Path(reference_job['source_job_directory'])/'trajectory.npz',allow_pickle=False) as original,np.load(reference['trajectory_path'],allow_pickle=False) as actual:
        indices=np.flatnonzero(original['interval']>=reference['branch_time_seconds'])
        for key in original.files:np.testing.assert_array_equal(original[key][indices],actual[key],err_msg=pair_id+':baseline '+key)
    alternative_job=copy.deepcopy(reference_job)
    alternative_job.update(job_directory=str(root/'alternative_1'),routing_variant='alternative_1',routing_expected_event=ref.route_event)
    alternative=run_job(alternative_job,controller_factory=factory);alt=captured[-1]
    with np.load(reference['trajectory_path'],allow_pickle=False) as a,np.load(alternative['trajectory_path'],allow_pickle=False) as b:
        np.testing.assert_array_equal(a['exogenous_rng_digest'],b['exogenous_rng_digest'])
    records=[]
    snapshot=f"routing_{pair_id}_slot{ref.route_event['slot_index']}_u{ref.route_event['uid']}"
    for cid,row,controller in [('reference',reference,ref),('alternative_1',alternative,alt)]:
        records.append(dict(schema='episode-rate-calibration-candidate-v1',layer='routing',group=row['group'],
                            source_scene_index=row['scenario_index'],source_scene_id=row['scenario_id'],snapshot_id=snapshot,
                            candidate_id=cid,reference_candidate_id='reference',continuation_id=pair['continuation_id'],
                            reference_parameters=row['reference'],F_tail_non_delay=controller.final_routing-controller.prefix_routing,
                            whole_episode_violated_packets=row['system_violated_packets'],whole_episode_eligible_packets=row['system_eligible_packets'],
                            horizon_seconds=500,terminal=row['terminal'],first_action_only_changed=True,same_state_verified=True,
                            policy_updates=0,action_semantics='routing_choice',
                            first_action={str(ref.route_event['uid']):ref.route_event['policy_action'] if cid=='reference' else ref.route_event['alternative_action']},
                            routing_reward_scope='sum total_routing_reward once per slot; gs_reachable includes timely+late complete useful bits/10000',
                            first_routing_event=controller.route_event,actual_first_slot_service=controller.executed_service,
                            reference_service_verified=bool(ref.executed_service and float(ref.executed_service['transmitted_bits'])>0.0),result_path=str(Path(row['job_directory'])/'result.json')))
    if before!={p:sha(p) for p in before}:raise AssertionError('source checkpoint changed')
    write(root/'pair_result.json',dict(status='COMPLETED',pair_id=pair_id,records=records,baseline_replay_exact=True,
                                     external_rng_pair_exact=True,reference_actual_service=ref.executed_service,alternative_actual_service=alt.executed_service,source_checkpoint_sha256=before,torch_version=torch.__version__))
    print(json.dumps(dict(pair_id=pair_id,status='COMPLETED',delta_D=records[0]['whole_episode_violated_packets']/records[0]['whole_episode_eligible_packets']-records[1]['whole_episode_violated_packets']/records[1]['whole_episode_eligible_packets'])),flush=True)


def collect(formal,output,runtime,groups,scenes,snapshot_time,workers):
    formal,output,runtime=Path(formal).resolve(),Path(output).resolve(),Path(runtime).resolve()
    if output.exists():raise FileExistsError('use an unused independent output directory')
    if not groups or not scenes or len(groups)!=len(set(groups)) or len(scenes)!=len(set(scenes)) or not 1<=workers<=6 or len(groups)*len(scenes)>12:
        raise ValueError('requires unique bounded groups/scenes, at most 12 pairs and 1..6 workers')
    if not set(scenes)<={0,3,6}:raise ValueError('routing calibration collection is TRAIN-only: source scenes 0,3,6')
    candidates=read(formal/'candidate_plan.json');pairs=[]
    for group in groups:
        for scene in scenes:
            selected=[j for j in candidates if j['group']==group and j['scenario_index']==scene and j['candidate_id']=='actor' and j['snapshot_id'].endswith(f't{snapshot_time:04d}')]
            if len(selected)!=1:raise ValueError('missing unique source snapshot')
            job=selected[0];identity=f'{group}_scene{scene:03d}_m{snapshot_time:04d}'
            paths=sorted({str(Path(job[k])/name) for k in ('movement_checkpoint','routing_checkpoint') for name in ('models.pt','metadata.json')})
            pairs.append(dict(pair_id=identity,directory=str(output/'pairs'/identity),base_job=job,checkpoint_paths=paths,
                              continuation_id=hashlib.sha256(json.dumps({k:job[k] for k in ('movement_checkpoint','routing_checkpoint','reference','continuation_policy')},sort_keys=True).encode()).hexdigest()))
    output.mkdir(parents=True)
    plan=dict(schema='routing-rate-calibration-collection-v2',formal=str(formal),runtime=str(runtime),pairs=pairs,
              source_input_sha256={str(formal/n):sha(formal/n) for n in ('candidate_plan.json','diagnosis_metadata.json')},
              implementation_sha256=sha(__file__),
              selection_rule='reference-only earliest slot with actual positive transmitted bits on an observed HOL decision and at least two legal forwarding actions, then lowest sender ID; branch exactly that uid/slot from same snapshot; alternate direct GS if baseline differs, otherwise farthest legal other receiver; no selection using tail F/D',
              maximum_candidates_per_snapshot=2,policy_updates=0,episode_horizon_seconds=500,
              created_utc=datetime.now(timezone.utc).isoformat())
    write(output/'plan.json',plan)
    def execute(pair):
        directory=Path(pair['directory']);directory.mkdir(parents=True)
        command=[sys.executable,'-X','utf8',str(REPO/'diagnostics/windows_crash_evidence.py'),'--output-dir',str(directory/'execution_evidence'),'--cwd',str(REPO),'--',
                 sys.executable,'-X','utf8','-X','faulthandler',str(REPO/'diagnostics/cpu_diagnosis_launcher.py'),'--runtime',str(runtime),'--proof',str(directory/'runtime_proof.json'),'--',
                 str(Path(__file__).resolve()),'--phase','pair','--plan',str(output/'plan.json'),'--pair-id',pair['pair_id']]
        completed=subprocess.run(command,cwd=REPO,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=900)
        (directory/'wrapper_stdout.log').write_bytes(completed.stdout);(directory/'wrapper_stderr.log').write_bytes(completed.stderr)
        external=read(directory/'execution_evidence/process_result.json') if (directory/'execution_evidence/process_result.json').exists() else {}
        stderr=(directory/'execution_evidence/stderr.log').read_text(encoding='utf-8',errors='replace') if (directory/'execution_evidence/stderr.log').exists() else 'missing stderr'
        if completed.returncode!=0 or external.get('exit_code')!=0 or stderr:
            return dict(pair_id=pair['pair_id'],status='FAILED',external_exit=external.get('exit_code'),stderr_tail=stderr[-500:])
        result=read(directory/'pair_result.json');return dict(pair_id=pair['pair_id'],status=result['status'],records=result['records'])
    results=[]
    with ThreadPoolExecutor(max_workers=min(workers,len(pairs))) as pool:
        for future in as_completed([pool.submit(execute,p) for p in pairs]):
            result=future.result();results.append(result)
            write(output/'collection_manifest.json',dict(status='RUNNING',planned_pairs=len(pairs),completed_pairs=len(results),results=results))
            print(json.dumps({k:v for k,v in result.items() if k!='records'},ensure_ascii=False),flush=True)
    with (output/'route_records.jsonl').open('w',encoding='utf-8') as handle:
        for result in sorted(results,key=lambda r:r['pair_id']):
            for row in result.get('records',[]):handle.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
    status='COMPLETED' if all(r['status']=='COMPLETED' for r in results) else 'INSUFFICIENT_OR_FAILED'
    write(output/'collection_manifest.json',dict(status=status,planned_pairs=len(pairs),completed_pairs=len(results),results=results))
    return status


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--phase',choices=('collect','pair'),default='collect')
    parser.add_argument('--formal-dir',type=Path);parser.add_argument('--output-dir',type=Path);parser.add_argument('--runtime',type=Path)
    parser.add_argument('--groups',nargs='+',default=['A']);parser.add_argument('--scenes',nargs='+',type=int,default=[0,3,6]);parser.add_argument('--snapshot-time',type=int,default=50);parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--plan',type=Path);parser.add_argument('--pair-id')
    args=parser.parse_args(argv)
    if args.phase=='pair':run_pair(args.plan,args.pair_id)
    else:print(collect(args.formal_dir,args.output_dir,args.runtime,args.groups,args.scenes,args.snapshot_time,args.workers),flush=True)


if __name__=='__main__':main()
