"""Bounded TRAIN routing pairs, with cached full-horizon references.

Planning uses only predeclared census metadata. Execution is explicit and
never changes calibration readiness or any production/training settings.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
import hashlib
import inspect
import json
import math
from pathlib import Path
import subprocess
import sys

REPO=Path(__file__).resolve().parents[1]
MAX_PAIRS=12
ALLOWED_SCENES={0,3,6}


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def dump(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def candidate_key(row):
    return f"{row['group']}_scene{int(row['source_scene_index'])}_slot{int(row['slot_index'])}_u{int(row['uid'])}"


def stable_priority(row):return int(hashlib.sha256(candidate_key(row).encode()).hexdigest(),16)


def legal_positive(row):
    legal=set(map(int,row['legal_forward_actions']))
    positive=list(map(int,row['positive_capacity_legal_forward_actions']))
    if len(positive)<2 or len(positive)!=len(set(positive)) or not set(positive)<=legal:
        raise ValueError('candidate requires at least two distinct legal positive-envelope receivers')
    return positive


def choose_alternative(row,stratum,gs_id=16):
    actions=legal_positive(row);selected=int(row['selected_action'])
    other=[a for a in actions if a!=selected]
    if not other:raise ValueError('no distinct legal routing action')
    if stratum=='general':
        if gs_id in other:return gs_id
        distances=row['receiver_gs_distance_m']
        return max(other,key=lambda a:(float(distances[str(a)]),-a))
    if stratum!='targeted':raise ValueError('unknown selection stratum')
    hol=row['hol'];slack=max(float(hol['deadline_remaining_seconds']),0.)
    tol=float(row.get('deadline_tolerance_seconds',1e-12))
    values=row['optimistic_held_action_lower_bound_seconds']
    def bound(a):
        value=values.get(str(a))
        return math.inf if value is None else float(value)
    good=[a for a in actions if bound(a)<=slack+tol]
    bad=[a for a in actions if bound(a)>slack+tol]
    if not hol['decision_not_overdue'] or not row.get('bound_valid_for_deadline') or not good or not bad:
        raise ValueError('targeted candidate lacks a fresh, in-slot deadline straddle')
    opposite=[a for a in other if (bound(a)<=slack+tol)!=(bound(selected)<=slack+tol)]
    if not opposite:raise ValueError('targeted action does not change the optimistic deadline class')
    return (max(opposite,key=lambda a:(bound(a),-a)) if selected in good
            else min(opposite,key=lambda a:(bound(a),a)))


def validate_candidate(row,group,scene):
    if row.get('group')!=group or int(row.get('source_scene_index',-1))!=scene or scene not in ALLOWED_SCENES:
        raise ValueError('candidate source is not the declared TRAIN stratum')
    if row.get('selected_using_tail_outcome') is not False or not isinstance(row.get('hol'),dict):
        raise ValueError('candidate selection needs an actual HOL and no tail-outcome selection')
    for key in ('state_sha256','mask_sha256','mask','selected_prefix','held_actions','receiver_gs_distance_m'):
        if key not in row:raise ValueError('census omitted required observation metadata: '+key)
    legal_positive(row)


def select_stratum(rows,stratum):
    if not rows:return None
    if stratum=='general':return min(rows,key=lambda r:(stable_priority(r),candidate_key(r)))
    def rank(row):
        slack=max(float(row['hol']['deadline_remaining_seconds']),0.)
        bounds=row['optimistic_held_action_lower_bound_seconds']
        good=[float(v) for v in bounds.values() if v is not None and float(v)<=slack+1e-12]
        return (abs(slack-min(good)) if good else math.inf,stable_priority(row),candidate_key(row))
    return min(rows,key=rank)


def select_targeted(sensitive,general,excluded=()):
    """Pre-service straddle first, then the predeclared reservoir heuristic."""
    excluded=set(excluded);remaining=list(sensitive)
    while remaining:
        row=select_stratum(remaining,'targeted');remaining.remove(row)
        alternative=choose_alternative(row,'targeted')
        if (candidate_key(row),alternative) not in excluded:
            return row,alternative,'strict_deadline_lower_bound_straddle'
    ranked=[]
    for row in general:
        hol=row['hol']
        if not hol['decision_not_overdue'] or not row.get('bound_valid_for_deadline'):continue
        actions=legal_positive(row);selected=int(row['selected_action']);slack=max(float(hol['deadline_remaining_seconds']),0.)
        values=row['optimistic_held_action_lower_bound_seconds']
        def bound(a):return math.inf if values.get(str(a)) is None else float(values[str(a)])
        if bound(selected)>slack+float(row.get('deadline_tolerance_seconds',1e-12)):continue
        alternatives=[a for a in actions if a!=selected and (candidate_key(row),a) not in excluded]
        if not alternatives:continue
        alternative=max(alternatives,key=lambda a:(bound(a),-a))
        ratio=bound(alternative)/slack if slack>0 else (math.inf if bound(alternative)>0 else 0.)
        ranked.append(((-ratio,stable_priority(row),candidate_key(row)),row,alternative))
    if not ranked:return None,None,None
    _,row,alternative=min(ranked,key=lambda x:x[0])
    return row,alternative,'heuristic_urgency_not_proven_sensitive'


def make_plan(replay_root,output,runtime,*,selection='both',max_pairs=12,census_overrides=None,census_override_root=None):
    replay_root,output,runtime=Path(replay_root).resolve(),Path(output).resolve(),Path(runtime).resolve()
    if selection not in {'general','targeted','both'} or not 1<=int(max_pairs)<=MAX_PAIRS:
        raise ValueError('explicit strata and at most twelve additional pairs required')
    if output.exists():raise FileExistsError('plan needs a new independent directory')
    replay_plan=read(replay_root/'plan.json');pairs=[];missing=[];seen=set();hashes={str(replay_root/'plan.json'):sha(replay_root/'plan.json')}
    if census_overrides is None:overrides={}
    elif isinstance(census_overrides,dict):overrides=dict(census_overrides)
    else:
        override_path=Path(census_overrides).resolve();overrides=read(override_path);hashes[str(override_path)]=sha(override_path)
    if not isinstance(overrides,dict) or not set(overrides)<={f'{g}:{s}' for g in ['A','D'] for s in ALLOWED_SCENES}:
        raise ValueError('census override keys must be A/D TRAIN group:scene')
    if census_override_root is not None:
        repair_root=Path(census_override_root).resolve()
        for item in replay_plan['pairs']:
            repaired=repair_root/item['pair_id']/'reference'
            if (repaired/'candidates.json').exists():
                source=next(p for p in read(item['source_plan'])['pairs'] if p['pair_id']==item['pair_id'])['base_job']
                key=f"{source['group']}:{int(source['scenario_index'])}"
                if key in overrides and Path(overrides[key]).resolve()!=repaired:raise ValueError('conflicting census overrides')
                overrides[key]=str(repaired)
    strata=('general','targeted') if selection=='both' else (selection,)
    for item in replay_plan['pairs']:
        source_plan=read(item['source_plan']);source=next(p for p in source_plan['pairs'] if p['pair_id']==item['pair_id'])
        base_job=source['base_job'];group,scene=base_job['group'],int(base_job['scenario_index'])
        if group not in {'A','D'} or scene not in ALLOWED_SCENES:raise ValueError('TRAIN sources only')
        if (group,scene) in seen:raise ValueError('duplicate source policy/scene stratum')
        seen.add((group,scene))
        reference=Path(item['directory'])/'reference'
        census_reference=Path(overrides.get(f'{group}:{scene}',reference)).resolve()
        candidate_path=census_reference/'candidates.json'
        if census_reference!=reference.resolve():
            import numpy as np
            # A repaired observer must replay the same physical reference,
            # not silently substitute candidates from a different state.
            repaired_trace=census_reference/'trajectory.npz'
            with np.load(reference/'trajectory.npz',allow_pickle=False) as a,np.load(repaired_trace,allow_pickle=False) as b:
                if set(a.files)!=set(b.files):raise ValueError('repaired census trace schema differs')
                for name in a.files:np.testing.assert_array_equal(a[name],b[name],err_msg='repaired census reference differs: '+name)
            hashes[str(repaired_trace)]=sha(repaired_trace)
        candidates=read(candidate_path);old=read(item['source_pair_result'])
        if read(reference/'result.json').get('terminal') is not True:
            raise ValueError('cached reference did not reach the true terminal')
        for f in (Path(item['source_plan']),Path(item['source_pair_result']),candidate_path,reference/'result.json',reference/'terminal_index.sqlite',reference/'slot_summaries.json',reference/'trajectory.npz'):
            if not f.is_file():raise ValueError('cached reference is incomplete: '+str(f))
            hashes[str(f)]=sha(f)
        chosen_actions=set()
        for stratum in strata:
            if stratum=='general':
                row=select_stratum(candidates.get('general',[]),'general')
                alternative=None if row is None else choose_alternative(row,'general')
                selection_basis='general_hash_sample'
            else:
                row,alternative,selection_basis=select_targeted(candidates.get('sensitive',[]),candidates.get('general',[]),chosen_actions)
            if row is None:
                missing.append(dict(group=group,source_scene_index=scene,stratum=stratum,reason='no candidate under the predeclared census rule'));continue
            validate_candidate(row,group,scene);chosen_actions.add((candidate_key(row),alternative))
            pair_id=f'{stratum}_{group}_s{scene:03d}_k{int(row["slot_index"]):04d}_u{int(row["uid"]):02d}'
            pairs.append(dict(pair_id=pair_id,stratum=stratum,selection_basis=selection_basis,group=group,source_scene_index=scene,candidate=row,
                alternative_action=int(alternative),directory=str(output/'pairs'/pair_id),reference_directory=str(reference),
                census_reference_directory=str(census_reference),
                source_pair_result=item['source_pair_result'],source_plan=item['source_plan'],base_job=base_job,
                cached_reference_record=old['records'][0],checkpoint_paths=source['checkpoint_paths']))
    # Twelve is a hard total budget, not a request to fill missing strata.
    if len(pairs)>int(max_pairs):raise ValueError('requested plan exceeds the explicit additional-pair budget')
    output.mkdir(parents=True)
    plan=dict(schema='routing-additional-pairs-plan-v1',pairs=pairs,missing_strata=missing,
        new_pair_budget=int(max_pairs),planned_pairs=len(pairs),train_scenes=sorted(ALLOWED_SCENES),
        selection_rules=dict(general='minimum stable source/slot/sender SHA256 among all retained general candidates; zeros retained',
            targeted='strict fresh held-path deadline straddle first; else fresh baseline-LB-feasible states within fixed general hash reservoir, greatest alternate held-LB/slack, stable hash ties; heuristic urgency is not proven sensitivity; no duplicate state/action with general',
            general_alternative='GS if legal and different; else greatest GS distance among positive-envelope alternatives'),
        reference_reused=True,reference_snapshot_seconds=50.,true_terminal_seconds=500.,continuation='source deterministic frozen actor and own router',
        physical_rules_changed=False,training_updates=False,calibration_write_enabled=False,
        population_warning='general is conditional on HOL and >=2 legal positive-envelope candidates; targeted is a deliberate subset, never population-representative',
        runtime=str(runtime),input_sha256=hashes,implementation_sha256=sha(__file__))
    dump(output/'plan.json',plan);return plan


def run_alternative(plan_path,pair_id):
    sys.path.insert(0,str(REPO))
    import numpy as np
    import torch
    if torch.__version__!='2.13.0+cpu' or torch.cuda._is_compiled():raise RuntimeError('isolated CPU launcher required')
    from movement_diagnosis_runner import DiagnosisController,run_job
    from Packet_scheduler_v1 import PacketEngine
    from diagnostics.routing_packet_trace import BoundedTrace,compare_pair
    from diagnostics.routing_opportunity_census import packet_key
    plan=read(plan_path);item=next(p for p in plan['pairs'] if p['pair_id']==pair_id)
    row=item['candidate'];output=Path(item['directory']);reference=Path(item['reference_directory'])
    protected={p:sha(p) for p in item['checkpoint_paths']}
    cached={str(p):sha(p) for p in [reference/'result.json',reference/'terminal_index.sqlite',reference/'slot_summaries.json',reference/'trajectory.npz']}
    event=dict(uid=int(row['uid']),slot_index=int(row['slot_index']),state_sha256=row['state_sha256'],mask_sha256=row['mask_sha256'],
        selected_prefix={str(k):int(v) for k,v in row['selected_prefix'].items()},policy_action=int(row['selected_action']),alternative_action=item['alternative_action'])
    monitors=[];active=[None]

    class Controller(DiagnosisController):
        def __init__(self,job):
            super().__init__(job);self.monitor=BoundedTrace(job['job_directory'],event,'alternative_1')
        def configure_models(self,context):
            super().configure_models(context);self.router.diagnostic_routing_action_override=self.override
        def restore_runtime(self,context):
            restored=super().restore_runtime(context);m=self.monitor;m.engine=restored['packet_engine'];m.env=restored['env']
            m.V=int(restored['episode_deadline_violated_count']);m.N=int(restored['episode_deadline_eligible_count']);m.prefix=dict(V=m.V,N=m.N)
            m.prefix_routing=float(restored['episode_routing_reward']);return restored
        def select_action(self,context):
            m=self.monitor;m.live=context;m.engine=context['packet_engine'];m.env=context['env'];active[0]=m
            return super().select_action(context)
        def override(self,**kwargs):
            if (int(kwargs['uid']),int(kwargs['slot_index']))==(event['uid'],event['slot_index']):
                packet=self.monitor.engine.get_hol_packet(event['uid'])
                if packet is None or list(packet_key(packet))!=row['hol']['natural_key']:
                    raise AssertionError('actual candidate HOL identity differs from the census')
            return self.monitor.observe_decision(**kwargs)
        def observe_step(self,context):
            super().observe_step(context);self.monitor.last_routing=float(context['episode_routing_reward'])

    original_serve=PacketEngine.serve_event_driven_slot;original_partial=PacketEngine.record_hop_transmission
    original_terminal=PacketEngine.mark_packet_done;original_count=PacketEngine._count_violation
    def serve(engine,env,actions,current_time,**kwargs):
        m=active[0]
        if m is None:return original_serve(engine,env,actions,current_time,**kwargs)
        m.before_slot(engine,env,actions,current_time)
        prior_held=kwargs.get('held_action_packet_observer');prior_hop=kwargs.get('uav_hop_observer')
        def held(e):
            if prior_held:prior_held(e)
            m.held(e)
        def hop(e):
            if prior_hop:prior_hop(e)
            m.hop(e)
        kwargs.update(held_action_packet_observer=held,uav_hop_observer=hop)
        result=original_serve(engine,env,actions,current_time,**kwargs);m.after_slot(result,current_time);return result
    def partial(engine,pkt,sender,receiver,bits):
        m=active[0]
        if m is not None and (m.slot==event['slot_index'] and int(sender)==event['uid'] or int(pkt['id']) in m.packet_ids):
            m.partial(pkt,sender,receiver,bits,inspect.currentframe().f_back)
        return original_partial(engine,pkt,sender,receiver,bits)
    def terminal(engine,pkt,current_time=None,reason=None,remove_from_queue=True):
        original_terminal(engine,pkt,current_time=current_time,reason=reason,remove_from_queue=remove_from_queue)
        if active[0] is not None and pkt is not None:active[0].terminal(pkt,current_time,reason)
    def count(engine,pkt,**kwargs):
        before=bool(pkt.get('violation_counted'));value=original_count(engine,pkt,**kwargs);m=active[0]
        if m is not None and not before and pkt.get('violation_counted'):
            frame=inspect.currentframe().f_back;m.event('first_violation_counted',pkt,current_time=frame.f_locals.get('current_time'),reason=frame.f_locals.get('reason'))
        return value
    PacketEngine.serve_event_driven_slot=serve;PacketEngine.record_hop_transmission=partial
    PacketEngine.mark_packet_done=terminal;PacketEngine._count_violation=count
    job=copy.deepcopy(item['base_job']);job.update(job_directory=str(output/'alternative_1'),routing_variant='alternative_1')
    def factory(j):
        controller=Controller(j);monitors.append(controller);return controller
    result=run_job(job,controller_factory=factory);controller=monitors[-1];monitor=controller.monitor;monitor.close()
    if monitor.decision is None:raise AssertionError('planned routing intervention did not occur')
    # Cached reference has detailed events for its original calibration action,
    # not this newly selected action. The state/mask/prefix/HOL equality above
    # comes from its saved census; raw SQL and slot comparisons remain exact.
    comparison=compare_pair(reference,output/'alternative_1',require_same_decision=False)
    with np.load(reference/'trajectory.npz',allow_pickle=False) as a,np.load(result['trajectory_path'],allow_pickle=False) as b:
        np.testing.assert_array_equal(a['exogenous_rng_digest'],b['exogenous_rng_digest'])
    if protected!={p:sha(p) for p in protected}:raise AssertionError('original checkpoint changed')
    if cached!={p:sha(p) for p in cached}:raise AssertionError('cached reference changed')
    old=item['cached_reference_record'];base_F=float(old['F_tail_non_delay']);alt_F=monitor.last_routing-monitor.prefix_routing
    base_V,base_N=int(old['whole_episode_violated_packets']),int(old['whole_episode_eligible_packets'])
    alt_V,alt_N=int(result['system_violated_packets']),int(result['system_eligible_packets'])
    delta=dict(delta_F=alt_F-base_F,delta_V=alt_V-base_V,delta_N=alt_N-base_N,
        delta_D=(alt_V/alt_N-base_V/base_N) if alt_N and base_N else None,
        sign_convention='alternative minus reference')
    record=dict(schema='routing-additional-pair-result-v1',status='COMPLETED',pair_id=pair_id,stratum=item['stratum'],selection_basis=item['selection_basis'],
        source_scene_index=item['source_scene_index'],group=item['group'],horizon_seconds=500,terminal=result['terminal'],
        snapshot_seconds=50.,intervention_time_seconds=float(row['time_seconds']),
        current_mode='legacy',routing_gamma=float(controller.router.gamma),aggregation_gamma=1.,
        base_F=base_F,alternative_F=alt_F,base_V=base_V,alternative_V=alt_V,base_N=base_N,alternative_N=alt_N,**delta,
        reference_action=event['policy_action'],alternative_action=event['alternative_action'],
        baseline_selected_slot_link_service=row.get('baseline_selected_link_service'),
        alternative_changed_slot=monitor.changed_slot_result,
        state_mask_prefix_hol_verified=True,external_rng_pair_exact=True,training_updates=0,
        source_checkpoint_sha256=protected,cached_reference_sha256=cached,
        reference_directory=str(reference),alternative_directory=str(output/'alternative_1'),
        calibration_ready_changed=False,comparison=comparison)
    dump(output/'pair_result.json',record);print(json.dumps(dict(pair_id=pair_id,status='COMPLETED',**delta)),flush=True)


def execute(plan_path,workers=3):
    plan_path=Path(plan_path).resolve();plan=read(plan_path)
    if not 1<=int(workers)<=3 or len(plan['pairs'])>min(MAX_PAIRS,int(plan['new_pair_budget'])):
        raise ValueError('bounded workers/pair budget required')
    for path,value in plan['input_sha256'].items():
        if sha(path)!=value:raise ValueError('frozen reference/census input changed: '+path)
    runtime=Path(plan['runtime']);results=[]
    def run(item):
        directory=Path(item['directory']);directory.mkdir(parents=True,exist_ok=False)
        command=[sys.executable,'-X','utf8',str(REPO/'diagnostics/windows_crash_evidence.py'),'--output-dir',str(directory/'execution_evidence'),'--cwd',str(REPO),'--',
            sys.executable,'-u','-X','utf8','-X','faulthandler',str(REPO/'diagnostics/cpu_diagnosis_launcher.py'),'--runtime',str(runtime),
            '--proof',str(directory/'runtime_proof.json'),'--',str(Path(__file__).resolve()),'--phase','pair','--plan',str(plan_path),'--pair-id',item['pair_id']]
        completed=subprocess.run(command,cwd=REPO,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=1200)
        (directory/'wrapper_stdout.log').write_bytes(completed.stdout);(directory/'wrapper_stderr.log').write_bytes(completed.stderr)
        external=read(directory/'execution_evidence/process_result.json') if (directory/'execution_evidence/process_result.json').exists() else {}
        stderr=(directory/'execution_evidence/stderr.log').read_text(encoding='utf-8',errors='replace') if (directory/'execution_evidence/stderr.log').exists() else 'missing stderr'
        okay=completed.returncode==0 and external.get('exit_code')==0 and not stderr and (directory/'pair_result.json').exists()
        return dict(pair_id=item['pair_id'],stratum=item['stratum'],status='COMPLETED' if okay else 'FAILED',external_exit=external.get('exit_code'),stderr_tail=stderr[-1500:])
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for future in as_completed([pool.submit(run,item) for item in plan['pairs']]):
            results.append(future.result());dump(plan_path.parent/'manifest.json',dict(status='RUNNING',pairs=results));print(json.dumps(results[-1]),flush=True)
    dump(plan_path.parent/'manifest.json',dict(status='COMPLETED' if all(r['status']=='COMPLETED' for r in results) else 'FAILED',pairs=results))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--phase',choices=('plan','execute','pair'),default='plan')
    parser.add_argument('--replay-root');parser.add_argument('--output-dir');parser.add_argument('--runtime');parser.add_argument('--plan');parser.add_argument('--pair-id')
    parser.add_argument('--census-overrides',help='JSON mapping A:0 etc to independently repaired reference directories; exact trace equality required')
    parser.add_argument('--census-override-root',help='repair output root with source-pair/reference layout; every reused trace must match exactly')
    parser.add_argument('--selection',choices=('general','targeted','both'),default='both');parser.add_argument('--max-pairs',type=int,default=12);parser.add_argument('--workers',type=int,default=3)
    args=parser.parse_args()
    if args.phase=='plan':
        result=make_plan(args.replay_root,args.output_dir,args.runtime,selection=args.selection,max_pairs=args.max_pairs,census_overrides=args.census_overrides,census_override_root=args.census_override_root)
        print(json.dumps(dict(planned_pairs=result['planned_pairs'],missing_strata=result['missing_strata'])),flush=True)
    elif args.phase=='pair':run_alternative(args.plan,args.pair_id)
    else:execute(args.plan,args.workers)


if __name__=='__main__':main()
