"""Bounded read-only event replay of the six existing routing calibration pairs.

Production simulation functions are observed, not changed. Compact terminal
indexes live on disk; detailed events are restricted to the changed slot and a
bounded set of related packets. No training or calibration update is performed.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import time

REPO=Path(__file__).resolve().parents[1]
MAX_PACKETS=350000
MAX_DB_BYTES=160*1024*1024
MAX_TRACKED=128
MAX_EVENTS=20000
MAX_DETAIL_BYTES=16*1024*1024


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def dump(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def encoded(value):return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def digest(value):return hashlib.sha256(encoded(value)).digest()[:16]


def logical_identity(pkt):
    # capture IDs are appended by create_packet AFTER _new_packet, so compute
    # identity only once the packet is observed in a queue or at termination.
    # Payload/coverage are attributes to compare, never matching keys.
    return [str(pkt.get('source_kind','UAV')),int(pkt.get('source_id',pkt.get('source',-1))),
            str(pkt.get('task_type')),float(pkt['generation_time']).hex(),
            pkt.get('capture_roi_id'),pkt.get('capture_task_id')]


def packet_snapshot(pkt):
    if pkt is None:return None
    fields=('id','source_kind','source_id','task_type','generation_time','deadline_abs','deadline',
            'size_bits','rem_bits','capture_coverage_ratio','capture_image_quantity','capture_roi_id',
            'capture_task_id','hop_receiver','hop_bits_sent','hop_service_start_time','queue_enter_time',
            'violation_counted','qos_eligible','routing_eligible','routing_eligible_time','path','per_hop',
            'terminal_outcome','finish_time','delivered_useful_bits','timely_useful_bits','late_useful_bits')
    result={name:copy.deepcopy(pkt.get(name)) for name in fields}
    result.update(logical_identity=logical_identity(pkt),identity_hex=digest(logical_identity(pkt)).hex())
    return result


class BoundedTrace:
    def __init__(self,output,event,variant,*,compact_index=True):
        self.output=Path(output);self.output.mkdir(parents=True,exist_ok=True)
        self.expected=event;self.variant=variant;self.live=None;self.engine=None;self.env=None
        self.slot=-1;self.census=None;self.decision=None;self.events=[];self.detail_bytes=0
        self.tracked={};self.packet_ids={};self.bounds_hit=[];self.slot_rows=[]
        self.terminal_count=0;self.identity_collisions=0;self.terminal_hash=hashlib.sha256()
        self.compact_index_enabled=bool(compact_index)
        self.db=sqlite3.connect(self.output/'terminal_index.sqlite')
        self.db.execute('PRAGMA journal_mode=OFF');self.db.execute('PRAGMA synchronous=OFF')
        self.db.execute('''CREATE TABLE outcomes(
          key BLOB PRIMARY KEY,pid INTEGER,kind TEXT,source INTEGER,task TEXT,gen REAL,
          deadline REAL,finish REAL,viol INTEGER,eligible INTEGER,delivered INTEGER,
          useful REAL,size REAL,coverage REAL,roi INTEGER,taskid INTEGER,pathsig BLOB
        ) WITHOUT ROWID''')
        self.prefix=None;self.prefix_routing=None;self.last_routing=None

    def track(self,pkt,reason):
        if pkt is None:return None
        key=digest(logical_identity(pkt)).hex()
        if key not in self.tracked:
            if len(self.tracked)>=MAX_TRACKED:
                if 'tracked_packet_cap' not in self.bounds_hit:self.bounds_hit.append('tracked_packet_cap')
                return None
            self.tracked[key]=dict(first_observation=packet_snapshot(pkt),reasons=[reason],terminal=None)
        elif reason not in self.tracked[key]['reasons']:self.tracked[key]['reasons'].append(reason)
        self.packet_ids[int(pkt['id'])]=key
        return key

    def event(self,kind,pkt=None,**details):
        key=None if pkt is None else digest(logical_identity(pkt)).hex()
        if key is not None and key not in self.tracked:return
        row=dict(kind=kind,slot_index=self.slot,identity_hex=key,packet_id=None if pkt is None else int(pkt['id']))
        row.update(details)
        size=len(encoded(row))+1
        if len(self.events)>=MAX_EVENTS or self.detail_bytes+size>MAX_DETAIL_BYTES:
            if 'detail_event_cap' not in self.bounds_hit:self.bounds_hit.append('detail_event_cap')
            return
        self.detail_bytes+=size;self.events.append(row)

    def observe_decision(self,**kwargs):
        uid,slot=int(kwargs['uid']),int(kwargs['slot_index'])
        self.slot=slot
        if self.census is not None:self.census.observe_decision(self.engine,self.env,**kwargs)
        if (uid,slot)!=(self.expected['uid'],self.expected['slot_index']):return None
        pkt=self.engine.get_hol_packet(uid);self.track(pkt,'decision_HOL')
        q=list(self.engine.uav_queues[uid])
        from Packet_scheduler_v1 import event_time_tolerance_seconds
        tolerance=event_time_tolerance_seconds(float(self.env.current_time),float(pkt['deadline_abs'])) if pkt is not None else None
        self.decision=dict(uid=uid,slot_index=slot,current_time=float(self.env.current_time),
                           proposed_receiver=int(kwargs['selected_action']),
                           requested_receiver=self.expected['alternative_action'] if self.variant=='alternative_1' else int(kwargs['selected_action']),
                           state_sha256=hashlib.sha256(kwargs['state'].tobytes()).hexdigest(),
                           mask=kwargs['mask'].tolist(),selected_prefix={str(k):int(v) for k,v in kwargs['selected_prefix'].items()},
                           HOL=packet_snapshot(pkt),queue_length=len(q),
                           known_age_seconds=None if pkt is None else float(self.env.current_time)-float(pkt['generation_time']),
                           remaining_deadline_seconds=None if pkt is None else float(pkt['deadline_abs'])-float(self.env.current_time),
                           event_time_tolerance_seconds=tolerance,
                           logical_deadline_has_passed=None if pkt is None else float(self.env.current_time)>float(pkt['deadline_abs'])+tolerance,
                           legacy_violation_already_counted=None if pkt is None else bool(pkt.get('violation_counted')))
        if self.decision['state_sha256']!=self.expected['state_sha256'] or hashlib.sha256(kwargs['mask'].tobytes()).hexdigest()!=self.expected['mask_sha256']:
            raise AssertionError('changed routing decision state/mask differs from archived pair')
        if self.decision['selected_prefix']!=self.expected['selected_prefix'] or int(kwargs['selected_action'])!=self.expected['policy_action']:
            raise AssertionError('changed routing decision prefix/policy action differs from archived pair')
        for related_uid in set([uid,self.expected['policy_action'],self.expected['alternative_action']]):
            if 0<=related_uid<int(self.env.num_UAV):
                self.track(self.engine.get_hol_packet(related_uid),f'affected_queue_HOL_{related_uid}')
        self.event('routing_decision',pkt,**{k:v for k,v in self.decision.items() if k!='HOL'})
        return self.expected['alternative_action'] if self.variant=='alternative_1' else None

    def before_slot(self,engine,env,actions,current_time):
        self.engine,self.env=engine,env;self.slot=int(round(float(current_time)/.25))
        if self.census is not None:self.census.before_service(engine,env,actions=actions,current_time=current_time)
        if self.slot==self.expected['slot_index']:
            self.event('held_actions',actions={str(k):int(v) for k,v in actions.items()})

    def held(self,event):
        if self.census is not None:
            self.census.observe_held_packet(event,self.engine.get_hol_packet(event['sender_uav_id']))
        if self.slot==self.expected['slot_index'] and int(event['sender_uav_id'])==self.expected['uid']:
            pkt=self.engine.get_hol_packet(event['sender_uav_id']);self.track(pkt,'changed_held_action_encounter')
            self.event('held_packet_observation',pkt,**event)

    def hop(self,event):
        pid=int(event['packet_id']);key=self.packet_ids.get(pid)
        if key in self.tracked:self.event('uav_hop_'+event['phase'],**dict(event,identity_hex=key))

    def partial(self,pkt,sender,receiver,bits,frame):
        if self.slot==self.expected['slot_index'] and int(sender)==self.expected['uid']:
            self.track(pkt,'actual_changed_sender_service')
        if digest(logical_identity(pkt)).hex() not in self.tracked:return
        t=frame.f_locals.get('t');end=frame.f_locals.get('next_time');rates=frame.f_locals.get('rates_bps',{})
        rate=rates.get((int(sender),int(receiver)))
        self.event('partial_service',pkt,sender=int(sender),receiver=int(receiver),
            service_start=t,service_end=end,duration=None if t is None or end is None else end-t,
            bits=float(bits),capacity_bps=rate,rem_bits_before=float(pkt['rem_bits']),
            receiver_lock_before=pkt.get('hop_receiver'),violation_counted_before=bool(pkt.get('violation_counted')))

    def terminal(self,pkt,current_time,reason):
        if not self.compact_index_enabled:
            self.terminal_count+=1
            if self.census is not None:self.census.observe_terminal_packet(pkt,float(current_time))
            return
        key=digest(logical_identity(pkt));identity=logical_identity(pkt)
        if self.terminal_count>=MAX_PACKETS:raise RuntimeError('compact terminal-index row cap exceeded')
        if self.terminal_count and self.terminal_count%4096==0:
            self.db.commit()
            if (self.output/'terminal_index.sqlite').stat().st_size>MAX_DB_BYTES:raise RuntimeError('terminal index byte cap exceeded')
        delivered=reason in ('delivered','late_delivered')
        row=(key,int(pkt['id']),identity[0],identity[1],identity[2],float(pkt['generation_time']),float(pkt['deadline_abs']),
             float(current_time),int(bool(pkt.get('violation_counted'))),int(bool(pkt.get('qos_eligible'))),int(delivered),
             float(pkt.get('delivered_useful_bits',0)),float(pkt.get('size_bits',0)),pkt.get('capture_coverage_ratio'),
             pkt.get('capture_roi_id'),pkt.get('capture_task_id'),digest([pkt.get('path'),pkt.get('per_hop')]))
        try:self.db.execute('INSERT INTO outcomes VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',row)
        except sqlite3.IntegrityError:
            self.identity_collisions+=1
            raise RuntimeError('ambiguous logical packet identity collision; integer ID matching forbidden')
        self.terminal_count+=1;self.terminal_hash.update(encoded([key.hex(),*row[1:-1],row[-1].hex()]))
        if key.hex() in self.tracked:
            self.tracked[key.hex()]['terminal']=packet_snapshot(pkt)
            self.event('terminal',pkt,current_time=float(current_time),reason=str(reason),snapshot=packet_snapshot(pkt))
        if self.census is not None:self.census.observe_terminal_packet(pkt,float(current_time))

    def after_slot(self,result,current_time):
        counts=self.engine.deadline_slot_qos_counts(current_time,current_time+.25)
        self.V+=int(counts['violated_packets']);self.N+=int(counts['eligible_packets'])
        self.slot_rows.append(dict(slot=self.slot,start=float(current_time),end=float(current_time)+.25,
            v=int(counts['violated_packets']),n=int(counts['eligible_packets']),V=self.V,N=self.N,
            F=float(result['total_routing_reward']),B=float(result['total_all_useful_bits']),
            timely_B=float(result['total_timely_useful_bits']),late_B=float(result['total_late_useful_bits'])))
        if self.slot==self.expected['slot_index']:
            self.changed_slot_result=dict(active_links=result.get('active_links'),
                 completed_hops=result.get('completed_uav_hops'),
                 transmitted_bits_by_link={str(k):float(v) for k,v in result['transmitted_bits_by_link'].items()})
        if self.census is not None:self.census.observe_slot_result(self.engine,self.env,result,current_time=current_time)

    def close(self):
        self.db.commit();self.db.close()
        dump(self.output/'packet_details.json',dict(schema='routing-selected-packet-timelines-v1',decision=self.decision,
            packets=self.tracked,events=self.events,changed_slot_result=getattr(self,'changed_slot_result',None),
            caps=dict(max_packets=MAX_TRACKED,max_events=MAX_EVENTS,max_bytes=MAX_DETAIL_BYTES),
            bounds_hit=self.bounds_hit,detail_bytes=self.detail_bytes))
        dump(self.output/'slot_summaries.json',dict(prefix=self.prefix,rows=self.slot_rows))
        dump(self.output/'compact_index_summary.json',dict(rows=self.terminal_count,identity_collisions=self.identity_collisions,
            compact_index_enabled=self.compact_index_enabled,
            ordered_terminal_sha256=self.terminal_hash.hexdigest(),bytes=(self.output/'terminal_index.sqlite').stat().st_size,
            max_rows=MAX_PACKETS,max_bytes=MAX_DB_BYTES,identity_schema='source_kind/source_id/task/generation_float_hex/capture_roi_id/capture_task_id',
            payload_and_quality_are_attributes_not_keys=True,integer_id_used_for_crossbranch_matching=False))
        if self.census is not None:self.census.write(self.output)


def compare_pair(reference,alternative,*,require_same_decision=True):
    ref_details=read(Path(reference)/'packet_details.json') if (Path(reference)/'packet_details.json').exists() else None
    alt_details=read(Path(alternative)/'packet_details.json') if (Path(alternative)/'packet_details.json').exists() else None
    if require_same_decision and ref_details is not None and alt_details is not None:
        for key in ('uid','slot_index','current_time','state_sha256','mask','selected_prefix','HOL'):
            if ref_details['decision'][key]!=alt_details['decision'][key]:
                raise AssertionError(f'preaction routing observation differs across branches: {key}')
    db=sqlite3.connect(':memory:');db.execute('ATTACH DATABASE ? AS a',(str(Path(reference)/'terminal_index.sqlite'),));db.execute('ATTACH DATABASE ? AS b',(str(Path(alternative)/'terminal_index.sqlite'),))
    db.create_function('event_tol',2,lambda a,b:max(1e-12,32.0*math.ulp(max(abs(float(a)),abs(float(b)),1.0))))
    counts={}
    conditions=dict(finish_changed='a.finish!=b.finish',timely_flipped='a.viol!=b.viol',
        finish_changed_beyond_event_tolerance='abs(a.finish-b.finish)>event_tol(a.finish,b.finish)',
        improved='a.viol=1 AND b.viol=0',worsened='a.viol=0 AND b.viol=1',
        eligibility_changed='a.eligible!=b.eligible',delivered_changed='a.delivered!=b.delivered',
        payload_changed='a.size!=b.size OR a.coverage IS NOT b.coverage',
        useful_delivery_changed='a.useful!=b.useful',
        path_or_hop_timing_changed='a.pathsig!=b.pathsig',integer_id_changed='a.pid!=b.pid')
    counts['matched']=db.execute('SELECT count(*) FROM a.outcomes a JOIN b.outcomes b USING(key)').fetchone()[0]
    for name,condition in conditions.items():counts[name]=db.execute(f'SELECT count(*) FROM a.outcomes a JOIN b.outcomes b USING(key) WHERE {condition}').fetchone()[0]
    counts['maximum_finish_abs_delta_seconds']=db.execute('SELECT coalesce(max(abs(a.finish-b.finish)),0) FROM a.outcomes a JOIN b.outcomes b USING(key)').fetchone()[0]
    for left,right in [('a','b'),('b','a')]:counts[f'only_{left}']=db.execute(f'SELECT count(*) FROM {left}.outcomes l LEFT JOIN {right}.outcomes r USING(key) WHERE r.key IS NULL').fetchone()[0]
    columns='hex(a.key),a.pid,b.pid,a.kind,a.source,a.task,a.gen,a.deadline,a.finish,b.finish,a.viol,b.viol,a.useful,b.useful'
    examples=db.execute(f'SELECT {columns} FROM a.outcomes a JOIN b.outcomes b USING(key) WHERE a.finish!=b.finish OR a.viol!=b.viol OR a.pathsig!=b.pathsig LIMIT 24').fetchall()
    db.close()
    rs=read(Path(reference)/'slot_summaries.json');as_=read(Path(alternative)/'slot_summaries.json')
    assert rs['prefix']==as_['prefix']
    changed=[];positive=negative=0.
    for r,a in zip(rs['rows'],as_['rows']):
        assert r['slot']==a['slot']
        diff={k:a[k]-r[k] for k in ['F','B','timely_B','late_B','v','n','V','N']}
        positive+=max(diff['F'],0);negative+=min(diff['F'],0)
        if any(x!=0 for x in diff.values()):changed.append(dict(slot=r['slot'],**diff))
    return dict(terminal_packet_comparison=counts,examples_columns=['identity_hex','ref_id','alt_id','source_kind','source_id','task','generation','deadline','reference_finish','alternative_finish','ref_viol','alt_viol','ref_useful','alt_useful'],examples=examples,
                changed_slot_count=len(changed),changed_slots=changed[:2000],positive_slot_F_delta=positive,negative_slot_F_delta=negative,
                final_F_delta=math.fsum(a['F']-r['F'] for r,a in zip(rs['rows'],as_['rows'])))


def run_pair(plan_path,pair_id,*,reference_census_only=False,census_output_root=None):
    sys.path.insert(0,str(REPO));import numpy as np;import torch
    if torch.__version__!='2.13.0+cpu' or torch.cuda._is_compiled():raise RuntimeError('requires CPU overlay')
    from movement_diagnosis_runner import DiagnosisController,run_job
    from Packet_scheduler_v1 import PacketEngine
    from diagnostics.routing_opportunity_census import RoutingOpportunityCensus
    plan=read(plan_path);item=next(x for x in plan['pairs'] if x['pair_id']==pair_id)
    old=read(item['source_pair_result']);oldplan=read(item['source_plan']);pair=next(x for x in oldplan['pairs'] if x['pair_id']==pair_id)
    event=old['records'][0]['first_routing_event'];output=Path(item['directory'])
    if census_output_root is not None:output=Path(census_output_root)/pair_id
    protected={p:sha(p) for p in pair['checkpoint_paths']};controllers=[];active=[None]

    class Controller(DiagnosisController):
        def __init__(self,job):
            super().__init__(job);self.monitor=BoundedTrace(job['job_directory'],event,job['routing_variant'],compact_index=not reference_census_only)
            if job['routing_variant']=='reference':self.monitor.census=RoutingOpportunityCensus(job['group'],job['scenario_index'],source_start=50.,source_end=500.,max_candidates=64)
        def configure_models(self,context):
            super().configure_models(context);self.router.diagnostic_routing_action_override=self.override
        def restore_runtime(self,context):
            restored=super().restore_runtime(context);m=self.monitor;m.engine=restored['packet_engine'];m.env=restored['env']
            m.V=int(restored['episode_deadline_violated_count']);m.N=int(restored['episode_deadline_eligible_count']);m.prefix=dict(V=m.V,N=m.N)
            m.prefix_routing=float(restored['episode_routing_reward']);return restored
        def select_action(self,context):
            self.monitor.live=context;self.monitor.engine=context['packet_engine'];self.monitor.env=context['env'];active[0]=self.monitor
            return super().select_action(context)
        def override(self,**kwargs):return self.monitor.observe_decision(**kwargs)
        def observe_step(self,context):super().observe_step(context);self.monitor.last_routing=float(context['episode_routing_reward'])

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
        m=active[0]
        if m is not None and pkt is not None:m.terminal(pkt,current_time,reason)
    def count(engine,pkt,**kwargs):
        m=active[0];before=bool(pkt.get('violation_counted'))
        value=original_count(engine,pkt,**kwargs)
        if m is not None and not before and pkt.get('violation_counted'):
            frame=inspect.currentframe().f_back
            m.event('first_violation_counted',pkt,current_time=frame.f_locals.get('current_time'),reason=frame.f_locals.get('reason'))
        return value
    PacketEngine.serve_event_driven_slot=serve;PacketEngine.record_hop_transmission=partial
    PacketEngine.mark_packet_done=terminal;PacketEngine._count_violation=count
    rows=[]
    for variant in (['reference'] if reference_census_only else ['reference','alternative_1']):
        directory_name='reference' if reference_census_only else variant
        active[0]=None;job=copy.deepcopy(pair['base_job']);job.update(job_directory=str(output/directory_name),routing_variant=variant)
        def factory(j):
            c=Controller(j);controllers.append(c);return c
        row=run_job(job,controller_factory=factory);controller=controllers[-1];controller.monitor.close();rows.append(row)
        old_row=old['records'][0 if variant=='reference' else 1]
        assert row['system_violated_packets']==old_row['whole_episode_violated_packets'] and row['system_eligible_packets']==old_row['whole_episode_eligible_packets']
        assert controller.monitor.last_routing-controller.monitor.prefix_routing==old_row['F_tail_non_delay']
        with np.load(row['trajectory_path'],allow_pickle=False) as a,np.load(Path(old_row['result_path']).parent/'trajectory.npz',allow_pickle=False) as b:
            for key in a.files:np.testing.assert_array_equal(a[key],b[key],err_msg=pair_id+variant+key)
        print(json.dumps(dict(pair_id=pair_id,variant=variant,status='REPLAY_EXACT')),flush=True)
    if reference_census_only:
        assert protected=={p:sha(p) for p in protected}
        dump(output/'reference_census_replay.json',dict(status='COMPLETED',source_pair_result=item['source_pair_result'],
            original_result_and_trajectory_exact=True,source_checkpoint_sha256=protected,production_rules_changed=False,
            reason='repair late-added held-action census observation; existing packet-pair evidence preserved',
            implementation_sha256=sha(__file__)))
        return
    comparison=compare_pair(output/'reference',output/'alternative_1')
    with np.load(rows[0]['trajectory_path'],allow_pickle=False) as a,np.load(rows[1]['trajectory_path'],allow_pickle=False) as b:np.testing.assert_array_equal(a['exogenous_rng_digest'],b['exogenous_rng_digest'])
    assert protected=={p:sha(p) for p in protected}
    dump(output/'pair_analysis.json',dict(schema='routing-packet-pair-analysis-v1',status='COMPLETED',pair_id=pair_id,
        old_result_replay_exact=True,external_rng_pair_exact=True,source_checkpoint_sha256=protected,
        actual_mode='legacy',routing_gamma=float(controllers[-1].router.gamma),movement_gamma=float(controllers[-1].agent.gamma),
        diagnostics_global_cost_gamma=1.,candidate_F_aggregation='undiscounted complete timely+late useful bits /10000',
        **comparison))


def collect(output,runtime,workers=3):
    output=Path(output).resolve();runtime=Path(runtime).resolve()
    if not 1<=int(workers)<=3:raise ValueError('bounded replay permits only 1..3 pair processes')
    if output.exists():raise FileExistsError('independent trace output must not exist')
    source=REPO.parent/'results/episode_rate_global';pairs=[]
    for group in ['A','D']:
        old=source/f'route_candidates_20261209_train{group}_service_v2'
        p=read(old/'plan.json')
        for row in p['pairs']:
            pairs.append(dict(pair_id=row['pair_id'],directory=str(output/row['pair_id']),source_plan=str(old/'plan.json'),source_pair_result=str(Path(row['directory'])/'pair_result.json')))
    output.mkdir(parents=True)
    plan=dict(schema='routing-existing-packet-replay-plan-v1',pairs=pairs,workers=workers,source_start=50.,horizon_seconds=500,
        maximum_pairs=6,new_candidate_pairs=0,reference_census_shared=True,implementation_sha256=sha(__file__),
        bounds=dict(max_detailed_packets=MAX_TRACKED,max_event_rows=MAX_EVENTS,max_detail_bytes=MAX_DETAIL_BYTES,max_compact_outcomes=MAX_PACKETS,max_compact_index_bytes=MAX_DB_BYTES))
    dump(output/'plan.json',plan);result=[]
    def execute(pair):
        directory=Path(pair['directory']);directory.mkdir(parents=True)
        cmd=[sys.executable,'-X','utf8',str(REPO/'diagnostics/windows_crash_evidence.py'),'--output-dir',str(directory/'execution_evidence'),'--cwd',str(REPO),'--',sys.executable,'-u','-X','utf8','-X','faulthandler',str(REPO/'diagnostics/cpu_diagnosis_launcher.py'),'--runtime',str(runtime),'--proof',str(directory/'runtime_proof.json'),'--',str(Path(__file__).resolve()),'--phase','pair','--plan',str(output/'plan.json'),'--pair-id',pair['pair_id']]
        completed=subprocess.run(cmd,cwd=REPO,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=1200)
        (directory/'wrapper_stdout.log').write_bytes(completed.stdout);(directory/'wrapper_stderr.log').write_bytes(completed.stderr)
        external=read(directory/'execution_evidence/process_result.json') if (directory/'execution_evidence/process_result.json').exists() else {}
        stderr=(directory/'execution_evidence/stderr.log').read_text(encoding='utf-8',errors='replace') if (directory/'execution_evidence/stderr.log').exists() else 'missing stderr'
        okay=completed.returncode==0 and external.get('exit_code')==0 and not stderr
        return dict(pair_id=pair['pair_id'],status='COMPLETED' if okay else 'FAILED',external_exit=external.get('exit_code'),stderr_tail=stderr[-1500:])
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for future in as_completed([pool.submit(execute,p) for p in pairs]):
            result.append(future.result());dump(output/'manifest.json',dict(status='RUNNING',pairs=result));print(json.dumps(result[-1]),flush=True)
    dump(output/'manifest.json',dict(status='COMPLETED' if all(p['status']=='COMPLETED' for p in result) else 'FAILED',pairs=result))


def repair_census(plan_path,output,runtime,workers=3):
    """Three explicitly bounded A-source reference repairs, no new candidate."""
    plan_path=Path(plan_path).resolve();output=Path(output).resolve();runtime=Path(runtime).resolve()
    if output.exists():raise FileExistsError('census repair output must be new')
    pairs=[p for p in read(plan_path)['pairs'] if p['pair_id'].startswith('A_')]
    if len(pairs)!=3 or not 1<=workers<=3:raise ValueError('only the three bounded A references may be repaired')
    output.mkdir(parents=True);results=[]
    def execute(pair):
        directory=output/pair['pair_id'];directory.mkdir(parents=True)
        cmd=[sys.executable,'-X','utf8',str(REPO/'diagnostics/windows_crash_evidence.py'),'--output-dir',str(directory/'execution_evidence'),'--cwd',str(REPO),'--',sys.executable,'-u','-X','utf8','-X','faulthandler',str(REPO/'diagnostics/cpu_diagnosis_launcher.py'),'--runtime',str(runtime),'--proof',str(directory/'runtime_proof.json'),'--',str(Path(__file__).resolve()),'--phase','census','--plan',str(plan_path),'--pair-id',pair['pair_id'],'--census-output-root',str(output)]
        completed=subprocess.run(cmd,cwd=REPO,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=1200)
        (directory/'wrapper_stdout.log').write_bytes(completed.stdout);(directory/'wrapper_stderr.log').write_bytes(completed.stderr)
        external=read(directory/'execution_evidence/process_result.json') if (directory/'execution_evidence/process_result.json').exists() else {}
        stderr=(directory/'execution_evidence/stderr.log').read_text(encoding='utf-8',errors='replace') if (directory/'execution_evidence/stderr.log').exists() else 'missing stderr'
        okay=completed.returncode==0 and external.get('exit_code')==0 and not stderr
        return dict(pair_id=pair['pair_id'],status='COMPLETED' if okay else 'FAILED',external_exit=external.get('exit_code'),stderr_tail=stderr[-1500:])
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for future in as_completed([pool.submit(execute,p) for p in pairs]):
            results.append(future.result());dump(output/'manifest.json',dict(status='RUNNING',pairs=results));print(json.dumps(results[-1]),flush=True)
    dump(output/'manifest.json',dict(status='COMPLETED' if all(p['status']=='COMPLETED' for p in results) else 'FAILED',pairs=results,
        source_plan=str(plan_path),new_candidate_pairs=0,reference_only_repairs=3,implementation_sha256=sha(__file__)))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--phase',choices=['collect','pair','census','repair-census'],default='collect');p.add_argument('--output-dir');p.add_argument('--runtime');p.add_argument('--workers',type=int,default=3);p.add_argument('--plan');p.add_argument('--pair-id');p.add_argument('--census-output-root');a=p.parse_args()
    if a.phase in ('pair','census'):run_pair(a.plan,a.pair_id,reference_census_only=a.phase=='census',census_output_root=a.census_output_root)
    elif a.phase=='repair-census':repair_census(a.plan,a.output_dir,a.runtime,a.workers)
    else:collect(a.output_dir,a.runtime,a.workers)


if __name__=='__main__':main()
