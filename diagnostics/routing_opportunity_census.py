"""Bounded observational TRAIN census. No action, simulator, cache or RNG mutation."""
from __future__ import annotations
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import numpy as np

SCHEMA = 'routing-opportunity-census-v1'

def tolerance(*values):
    from Packet_scheduler_v1 import event_time_tolerance_seconds
    return event_time_tolerance_seconds(*values)

def packet_key(packet):
    return (str(packet.get('source_kind','UAV')),
        int(packet.get('source_id',packet.get('src',-1))), str(packet.get('task_type','COM')),
        float(packet.get('generation_time',0.)).hex(),
        str(packet.get('capture_task_id',packet.get('task_id',''))),
        str(packet.get('capture_roi_id','')))

def snapshot(packet,now):
    if packet is None:return None
    deadline=float(packet.get('deadline_abs',math.inf));generation=float(packet.get('generation_time',now))
    return dict(packet_id=int(packet['id']),natural_key=list(packet_key(packet)),
        task_type=str(packet.get('task_type','COM')),generation_time=generation,deadline_abs=deadline,
        age_seconds=now-generation,deadline_remaining_seconds=deadline-now,
        decision_not_overdue=bool(now<=deadline+tolerance(now,deadline)),
        first_violation_recorded=bool(packet.get('violation_counted',False)),
        remaining_bits=max(float(packet.get('rem_bits',0.)),0.),size_bits=float(packet.get('size_bits',0.)),
        hop_receiver_lock=packet.get('hop_receiver'),hop_bits_sent=float(packet.get('hop_bits_sent',0.)))

def pure_peak_rate_matrix(env):
    """Full total bandwidth, best already-sampled block: an optimistic envelope.

    This is not a feasible allocation, not a forecast, and not a completion
    witness. It combines incompatible fade blocks and ignores competing links.
    The true equal-FDMA rate cannot exceed this envelope in this fixed slot.
    """
    from Channel_model import block_capacity_profile_mbps
    from experiment_config import COMMUNICATION_RANGE_M
    n,gs=int(env.num_UAV),int(env.GS_ID);rates=np.zeros((n,n+1),dtype=float)
    distances=[float(np.linalg.norm(np.asarray(env.uav_dict[i].get_position(),float)-np.asarray(env.GS_pos,float))) for i in range(n)]
    for sender in range(n):
        for receiver in range(n+1):
            if sender==receiver:continue
            receiver_position=env.GS_pos if receiver==gs else env.uav_dict[receiver].get_position()
            if env.distance_3d(env.uav_dict[sender].get_position(),receiver_position)>COMMUNICATION_RANGE_M:continue
            if receiver!=gs and not distances[receiver]<distances[sender]:continue
            kind='U2G' if receiver==gs else 'U2U'
            pl=float(env.PL_ug_cache[sender] if receiver==gs else env.PL_uu_cache[sender,receiver])
            profile=block_capacity_profile_mbps(pl,float(env.B_tot),float(env.uav_tx_power_dbm),env.channel.gain_profile(kind,sender,receiver))
            maximum=float(np.max(np.asarray(profile,dtype=float)))
            if math.isfinite(maximum) and maximum>0:rates[sender,receiver]=maximum*1e6
    return rates,distances

def optimistic_bounds(sender,first_actions,remaining_bits,size_bits,rates,distances,actions):
    """Serialization lower bounds: empty queues, physical / held-action paths."""
    n=rates.shape[0];gs=n;physical={gs:0.}
    for node in sorted(range(n),key=lambda x:(distances[x],x)):
        physical[node]=min((size_bits/rates[node,r]+physical.get(r,math.inf)
            for r in range(n+1) if rates[node,r]>0),default=math.inf)
    def held_tail(node):
        total=0.;visited=set()
        while node!=gs:
            if node in visited:return math.inf
            visited.add(node);receiver=int(actions.get(node,node))
            if receiver==node or receiver<0 or receiver>gs or rates[node,receiver]<=0:return math.inf
            total+=size_bits/rates[node,receiver];node=receiver
        return total
    physical_bounds={};held_bounds={}
    for receiver in first_actions:
        rate=float(rates[sender,receiver]);first=remaining_bits/rate if rate>0 else math.inf
        physical_bounds[int(receiver)]=first+physical.get(receiver,math.inf)
        held_bounds[int(receiver)]=first+held_tail(receiver)
    return physical_bounds,held_bounds

def finite_bounds(values):
    return {str(k):(float(v) if math.isfinite(v) else None) for k,v in values.items()}

class RoutingOpportunityCensus:
    def __init__(self,group,scene,*,source_start=50.,source_end=500.,max_candidates=64):
        if str(group) not in {'A','D'} or int(scene) not in {0,3,6}:raise ValueError('TRAIN sources only')
        if not 1<=int(max_candidates)<=128:raise ValueError('bounded candidate limit required')
        self.group,self.scene=str(group),int(scene);self.start,self.end=float(source_start),float(source_end)
        self.max_candidates=int(max_candidates);self.counts=Counter();self.by_task={}
        self.pending={};self.current_slot=None;self.current_hols={};self.current_hol_keys=set()
        self._general={};self._sensitive={};self._terminal_keys=set();self._witnesses=set();self._held_uses={}
        self._slots=[];self._errors=Counter()

    def observe_decision(self,engine,env,*,uid,slot_index,state,mask,selected_action,selected_prefix):
        now=float(env.current_time)
        if not self.start<=now<self.end:return
        slot,uid=int(slot_index),int(uid)
        if self.current_slot!=slot:self.pending={};self.current_slot=slot
        if uid in self.pending:raise AssertionError('duplicate sender decision')
        hol=snapshot(engine.get_hol_packet(uid),now)
        legal=[int(a) for a in np.flatnonzero(np.asarray(mask,dtype=bool)) if int(a)!=uid]
        row=dict(uid=uid,slot_index=slot,time_seconds=now,selected_action=int(selected_action),legal_forward_actions=legal,hol=hol,
            state_sha256=hashlib.sha256(np.asarray(state,dtype=np.float32).tobytes()).hexdigest(),
            mask=np.asarray(mask,dtype=bool).tolist(),
            mask_sha256=hashlib.sha256(np.asarray(mask,dtype=bool).tobytes()).hexdigest(),
            selected_prefix={str(k):int(v) for k,v in selected_prefix.items()})
        self.pending[uid]=row;self.counts['sender_decisions']+=1
        if hol is None:self.counts['empty_hol_decisions']+=1;return
        task=self.by_task.setdefault(hol['task_type'],Counter());self.counts['hol_decisions']+=1;task['hol_decisions']+=1
        label='not_overdue_hol_decisions' if hol['decision_not_overdue'] else 'overdue_hol_decisions'
        self.counts[label]+=1;task[label]+=1
        if hol['first_violation_recorded']:self.counts['first_violation_already_recorded']+=1
        if hol['hop_receiver_lock'] is not None:self.counts['receiver_locked_hol_decisions']+=1
        if len(legal)>=2:self.counts['at_least_two_mask_legal_forward_hol']+=1;task['at_least_two_mask_legal_forward_hol']+=1

    def _keep(self,pool,key,priority,row):
        pool[key]=(priority,row)
        if len(pool)>self.max_candidates:del pool[max(pool,key=lambda k:(pool[k][0],k))]

    def before_service(self,engine,env,*,actions,current_time):
        del engine
        now=float(current_time)
        if not self.start<=now<self.end:return
        slot=int(round(now/.25))
        if slot!=self.current_slot or len(self.pending)!=int(env.num_UAV):raise AssertionError('all boundary decisions required')
        self.counts['routing_slots']+=1
        self.current_hols={uid:r['hol'] for uid,r in self.pending.items() if r['hol'] is not None}
        self.current_hol_keys={tuple(r['natural_key']) for r in self.current_hols.values()}
        self._terminal_keys=set();self._witnesses=set();self._held_uses={}
        try:rates,distances=pure_peak_rate_matrix(env)
        except (AttributeError,KeyError,RuntimeError,ValueError) as error:
            self._errors[type(error).__name__+':'+str(error)[:120]]+=1;self.counts['capacity_bound_unknown_slots']+=1;return
        for uid,row in self.pending.items():
            hol=row['hol']
            if hol is None:continue
            possible=[a for a in row['legal_forward_actions'] if rates[uid,a]>0.]
            row['positive_capacity_legal_forward_actions']=possible
            row['receiver_gs_distance_m']={str(a):(0. if a==int(env.GS_ID) else distances[a]) for a in possible}
            if len(possible)>=2:self.counts['at_least_two_positive_capacity_legal_hol']+=1
            deadline_in_slot=hol['deadline_abs']<=now+.25+tolerance(now+.25,hol['deadline_abs'])
            physical,held=optimistic_bounds(uid,possible,hol['remaining_bits'],hol['size_bits'],rates,distances,actions)
            row['optimistic_physical_lower_bound_seconds']=finite_bounds(physical)
            row['optimistic_held_action_lower_bound_seconds']=finite_bounds(held)
            row['bound_valid_for_deadline']=deadline_in_slot
            slack=max(hol['deadline_remaining_seconds'],0.);tol=tolerance(now,hol['deadline_abs'])
            physical_good=[a for a,b in physical.items() if b<=slack+tol]
            held_good=[a for a,b in held.items() if b<=slack+tol]
            row['physical_lb_not_ruled_out_actions']=physical_good;row['held_lb_not_ruled_out_actions']=held_good
            if hol['decision_not_overdue'] and deadline_in_slot:
                self.counts['not_overdue_hol_capacity_bound_evaluated']+=1
                if len(possible)>=2:self.counts['not_overdue_hol_at_least_two_positive_candidates']+=1
                self.counts['not_overdue_hol_physical_lb_not_ruled_out' if physical_good else 'not_overdue_hol_physical_lb_impossible']+=1
                self.counts['not_overdue_hol_held_lb_not_ruled_out' if held_good else 'not_overdue_hol_held_lb_impossible']+=1
            if len(possible)<2:continue
            key=f'{self.group}_scene{self.scene}_slot{slot}_u{uid}'
            saved=dict(row,group=self.group,source_scene_index=self.scene,selected_using_tail_outcome=False,
                held_actions={str(k):int(v) for k,v in actions.items()})
            uniform=int(hashlib.sha256(key.encode()).hexdigest(),16)
            self._keep(self._general,key,uniform,saved)
            if hol['decision_not_overdue'] and deadline_in_slot and 0<len(held_good)<len(possible):
                self.counts['high_sensitivity_held_bound_straddles_deadline']+=1
                self._keep(self._sensitive,key,(abs(slack-min(held[a] for a in held_good)),uniform),saved)

    def observe_held_packet(self,record,packet=None):
        self.counts['held_packet_uses']+=1
        sender,pid=int(record['sender_uav_id']),int(record['packet_id'])
        if len(self._held_uses)>=4096 and (sender,pid) not in self._held_uses:self.counts['held_packet_use_identity_overflow']+=1;return
        initial=self.current_hols.get(sender);later=initial is None or int(initial['packet_id'])!=pid
        self._held_uses[sender,pid]=later
        if later:self.counts['held_action_used_for_non_boundary_hol_packet']+=1
        if packet is not None:
            moment=float(record['observation_time_seconds']);deadline=float(packet.get('deadline_abs',-math.inf))
            if moment<=deadline+tolerance(moment,deadline):
                self.counts['not_overdue_at_actual_held_action_use']+=1
                if later:self.counts['later_packet_not_overdue_at_held_action_use']+=1

    def observe_terminal_packet(self,packet,completion_time):
        key=packet_key(packet)
        if key in self._terminal_keys or not bool(packet.get('complete_gs_delivery_counted',False)):return
        self._terminal_keys.add(key)
        finish=float(completion_time);deadline=float(packet.get('deadline_abs',-math.inf))
        if finish>deadline+tolerance(finish,deadline):return
        self.counts['actual_timely_gs_packet_completions']+=1
        if key in self.current_hol_keys:self._witnesses.add(key)
        for (sender,pid),later in self._held_uses.items():
            if pid==int(packet['id']) and later:self.counts['actual_timely_later_packet_under_held_action']+=1

    def observe_slot_result(self,engine,env,result,*,current_time):
        del env
        now=float(current_time)
        if not self.start<=now<self.end:return
        for outcome in result.get('outcomes',()):
            packet=outcome.get('packet')
            if packet is not None and packet.get('finish_time') is not None:self.observe_terminal_packet(packet,packet['finish_time'])
        positive={(int(link['sender_id']),int(link['receiver_id'])) for link in result.get('active_links',())
            if str(link.get('link_type','')).startswith('U2') and float(link.get('transmitted_bits',0.))>0.}
        serviced=sum((uid,r['selected_action']) in positive for uid,r in self.pending.items())
        cohort=engine.deadline_slot_qos_counts(now,now+.25) if hasattr(engine,'deadline_slot_qos_counts') else None
        for uid,r in self.pending.items():
            key=f'{self.group}_scene{self.scene}_slot{int(round(now/.25))}_u{uid}'
            links=[x for x in result.get('active_links',()) if int(x['sender_id'])==uid and int(x['receiver_id'])==r['selected_action'] and str(x.get('link_type','')).startswith('U2')]
            service=dict(sender_id=uid,receiver_id=r['selected_action'],transmitted_bits=sum(float(x.get('transmitted_bits',0.)) for x in links),
                active_seconds=sum(float(x.get('active_seconds',0.)) for x in links),
                scope='selected link aggregate for full slot, not necessarily boundary HOL payload',links=links)
            for pool in (self._general,self._sensitive):
                if key in pool:
                    pool[key][1].update(baseline_selected_link_service=service,baseline_slot_F=float(result.get('total_routing_reward',0.)),
                        baseline_slot_deadline_cohort=cohort)
        self.counts['selected_sender_links_with_positive_bits']+=serviced
        witnesses=sum(bool(h['decision_not_overdue']) and tuple(h['natural_key']) in self._witnesses for h in self.current_hols.values())
        self.counts['not_overdue_boundary_hol_actual_timely_witness']+=witnesses
        self.counts['not_overdue_boundary_hol_unknown_without_actual_witness']+=sum(bool(h['decision_not_overdue']) for h in self.current_hols.values())-witnesses
        if len(self._slots)<2000:self._slots.append(dict(slot_index=int(round(now/.25)),sender_decisions=len(self.pending),
            hol_decisions=len(self.current_hols),not_overdue_hol=sum(bool(h['decision_not_overdue']) for h in self.current_hols.values()),
            selected_links_positive_bits=serviced,timely_boundary_hol_witnesses=witnesses,
            total_timely_useful_bits=float(result.get('total_timely_useful_bits',0.)),total_all_useful_bits=float(result.get('total_all_useful_bits',0.))))
        else:self.counts['slot_summary_overflow']+=1

    def summary(self):
        c=dict(self.counts)
        def ratio(num,den):return c.get(num,0)/c.get(den,0) if c.get(den,0) else None
        return dict(schema=SCHEMA,group=self.group,source_scene_index=self.scene,
            scope=dict(start_seconds=self.start,end_seconds=self.end,boundary_rule='start inclusive/end exclusive',
                source_mode='legacy calibration reference',movement_gamma=1.,routing_gamma=.99),
            counts=c,by_task={k:dict(v) for k,v in self.by_task.items()},
            proportions=dict(hol_per_sender_decision=ratio('hol_decisions','sender_decisions'),
                not_overdue_per_hol=ratio('not_overdue_hol_decisions','hol_decisions'),
                two_mask_legal_per_hol=ratio('at_least_two_mask_legal_forward_hol','hol_decisions'),
                two_positive_capacity_legal_per_hol=ratio('at_least_two_positive_capacity_legal_hol','hol_decisions'),
                optimistic_physical_not_ruled_out_per_not_overdue=ratio('not_overdue_hol_physical_lb_not_ruled_out','not_overdue_hol_decisions'),
                optimistic_held_not_ruled_out_per_not_overdue=ratio('not_overdue_hol_held_lb_not_ruled_out','not_overdue_hol_decisions'),
                actual_timely_witness_per_not_overdue=ratio('not_overdue_boundary_hol_actual_timely_witness','not_overdue_hol_decisions'),
                high_sensitivity_straddle_per_hol=ratio('high_sensitivity_held_bound_straddles_deadline','hol_decisions')),
            definitions=dict(positive_capacity_legal='legal mask/lock plus positive upper-envelope rate, not actual alternative allocation',
                theoretical_lower_bound='oracle full total bandwidth/peak sampled current-slot fade/empty queues, only valid when deadline is in this slot',
                actual_feasible_witness='same boundary HOL timely GS completion under original service and event tolerance',
                unknown='optimistic feasibility alone is never declared attainable',
                causal_effect='only paired branches establish effects on later-packet timeliness'),
            selection=dict(general='smallest stable-key SHA256, ALL HOL with >=2 positive mask-legal candidates including overdue',
                sensitive='fresh HOL held-action LB straddle, selected pre-service without tail outcomes',
                maximum_candidates_per_pool=self.max_candidates,general_retained=len(self._general),sensitive_retained=len(self._sensitive)),
            capacity_bound_errors=dict(self._errors),bounds=dict(max_current_slot_sender_rows=16,max_current_slot_held_uses=4096,
                max_candidate_rows=2*self.max_candidates,max_slot_summaries=2000,historical_packet_records_retained=0))

    def write(self,directory):
        directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
        rows=[('census_summary.json',self.summary()),('candidates.json',dict(schema=SCHEMA,
            general=[v[1] for _,v in sorted(self._general.items())],sensitive=[v[1] for _,v in sorted(self._sensitive.items())])),('slot_summary.json',self._slots)]
        for name,value in rows:(directory/name).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')

