"""Bounded, observational routing counters. No packet history is retained."""
from collections import Counter
from Packet_scheduler_v1 import event_time_tolerance_seconds


class RoutingExecutionSummary:
    def __init__(self):
        self.begin_episode(-1)

    def begin_episode(self, episode_index):
        self.episode_index=int(episode_index)
        self.counts=Counter()
        self.initial_empty={}
        self.slot_start=0.

    def observe_selection(self, *, env, hol_by_sender, actions, masks, current_time):
        self.slot_start=float(current_time)
        self.initial_empty={int(uid):pkt is None for uid,pkt in hol_by_sender.items()}
        self.counts['routing_slots']+=1
        for uid,empty in self.initial_empty.items():
            action=int(actions.get(uid,uid));mask=masks[uid]
            self.counts['sender_decisions']+=1
            self.counts['empty_boundary_hol_decisions' if empty else 'nonempty_boundary_hol_decisions']+=1
            forwarding=any(bool(ok) and i!=uid for i,ok in enumerate(mask))
            if empty and forwarding:self.counts['empty_boundary_with_legal_forwarding']+=1
            if empty and action!=uid:self.counts['empty_boundary_preselected_forward']+=1
            if not forwarding and action==uid:self.counts['genuine_forced_wait']+=1
            pkt=hol_by_sender[uid]
            if pkt is not None and pkt.get('hop_receiver') is not None:
                self.counts['receiver_locked_boundary_hol']+=1

    def observe_hop(self,event,packet_engine):
        phase=event.get('phase')
        if phase=='completed':
            self.counts['completed_uav_hops']+=1
            return
        if phase!='started':return
        uid=int(event['sender_uav_id'])
        packet=packet_engine.get_hol_packet(uid)
        if packet is None or int(packet['id'])!=int(event['packet_id']):
            raise AssertionError('hop-start observation must match the actual FIFO HOL')
        start=float(event['service_start_time_seconds']);generation=float(packet['generation_time'])
        tol=event_time_tolerance_seconds(start,self.slot_start,generation)
        self.counts['started_uav_hop_attempts']+=1
        if generation>self.slot_start+tol:
            self.counts['slot_later_generated_packet_hop_starts']+=1
            if self.initial_empty.get(uid,False):
                self.counts['empty_boundary_later_generated_packet_hop_starts']+=1
        hops=packet.get('per_hop') or []
        if hops:
            incoming=hops[-1];arrival=float(packet.get('queue_enter_time',-1))
            if int(incoming.get('to',-1))==uid and arrival>=self.slot_start-tol and arrival<=start+tol:
                self.counts['same_slot_received_then_forwarded_hop_starts']+=1
                if incoming.get('link_type')=='U2U':
                    self.counts['same_slot_uav_relay_forward_hop_starts']+=1
                    if self.initial_empty.get(uid,False):
                        self.counts['empty_relay_same_slot_forward_hop_starts']+=1

    def observe_slot_result(self,result):
        positive={int(row['sender_id']) for row in result.get('active_links',())
                  if row.get('link_type') in {'U2U','U2G'} and float(row.get('transmitted_bits',0))>0}
        self.counts['positive_uav_sender_slots']+=len(positive)
        self.counts['empty_boundary_with_actual_uav_service']+=sum(self.initial_empty.get(uid,False) for uid in positive)

    def summary(self):
        return dict(schema='routing-execution-summary-v1',episode_index=self.episode_index,
                    counts=dict(self.counts),
                    definitions=dict(sender_slot='one UAV sender in one routing slot',
                        hop_start='one physical hop-start attempt; not a unique packet count',
                        namespace='positive service includes only U2U/U2G, never same-ID S2U/S2G',
                        memory='scalar counters plus at most num_UAV initial-empty flags; no packet history'))
