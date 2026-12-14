from pathlib import Path
import copy
import json
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from diagnostics.routing_packet_trace import BoundedTrace,logical_identity,digest,compare_pair,dump,packet_snapshot
from diagnostics.summarize_routing_packet_trace import timeline


def packet(pid=1,**values):
    result=dict(id=pid,source_kind='UAV',source_id=2,task_type='FOV',generation_time=50.,
        deadline_abs=50.015,size_bits=100.,rem_bits=0.,capture_coverage_ratio=.8,
        capture_roi_id=7,capture_task_id=3,violation_counted=False,qos_eligible=True,
        delivered_useful_bits=80.,path=[2,16],per_hop=[])
    result.update(values);return result


class IdentityTests(unittest.TestCase):
    def test_integer_id_payload_and_coverage_are_not_identity(self):
        a=packet();b=packet(pid=999,size_bits=200.,capture_coverage_ratio=.1)
        self.assertEqual(logical_identity(a),logical_identity(b))
    def test_same_source_time_multiple_roi_are_distinct(self):
        self.assertNotEqual(digest(logical_identity(packet())),digest(logical_identity(packet(capture_roi_id=8))))
    def test_different_generation_time_not_rounded_together(self):
        self.assertNotEqual(logical_identity(packet()),logical_identity(packet(generation_time=50.00000000000001)))


class TraceTests(unittest.TestCase):
    def test_sr_uav_numeric_sender_collision_does_not_prove_uav_service(self):
        with tempfile.TemporaryDirectory() as d:
            p=packet();snap=packet_snapshot(p);key=snap['identity_hex']
            links=[dict(sender_id=2,receiver_id=9,link_type='S2U',transmitted_bits=3328.),
                   dict(sender_id=2,receiver_id=9,link_type='U2U',transmitted_bits=66272.)]
            dump(Path(d)/'packet_details.json',dict(decision=dict(uid=2,requested_receiver=9,HOL=snap),
                packets={key:dict(first_observation=snap,terminal=snap,reasons=['decision_HOL','actual_changed_sender_service'])},
                events=[],bounds_hit=[],changed_slot_result=dict(active_links=links)))
            result=timeline(d)
            self.assertEqual(result['source_slot_sender_link_bits_UAV_only'],66272.)
            self.assertEqual(result['source_slot_matching_SR_link_bits'],3328.)
            old_first_match=next(x['transmitted_bits'] for x in links if x['sender_id']==2 and x['receiver_id']==9)
            self.assertEqual(old_first_match,3328.)
            self.assertNotEqual(old_first_match,result['source_slot_sender_link_bits_UAV_only'])
    def test_event_callbacks_can_include_packet_id_and_identity(self):
        with tempfile.TemporaryDirectory() as d:
            m=BoundedTrace(d,dict(uid=2,slot_index=200),'reference');p=packet();m.track(p,'test')
            m.event('observation',p,packet_id=1);m.event('started',identity_hex=digest(logical_identity(p)).hex(),packet_id=1)
            self.assertEqual(len(m.events),2);m.db.close()
    def test_terminal_identity_collision_cannot_silently_pair_integer_ids(self):
        with tempfile.TemporaryDirectory() as d:
            m=BoundedTrace(d,dict(uid=2,slot_index=200),'reference');m.terminal(packet(),50.01,'delivered')
            with self.assertRaisesRegex(RuntimeError,'ambiguous'):
                m.terminal(packet(pid=2),50.012,'delivered')
            m.db.close()
    def test_equal_aggregate_violation_can_hide_packet_result_swaps(self):
        with tempfile.TemporaryDirectory() as d:
            roots=[Path(d)/'reference',Path(d)/'alternative']
            for i,root in enumerate(roots):
                m=BoundedTrace(root,dict(uid=2,slot_index=200),'reference')
                m.terminal(packet(pid=1,violation_counted=bool(1-i)),50.02 if i==0 else 50.01,'late_delivered' if i==0 else 'delivered')
                m.terminal(packet(pid=2,source_id=3,violation_counted=bool(i)),50.01 if i==0 else 50.02,'delivered' if i==0 else 'late_delivered')
                m.prefix=dict(V=0,N=0);m.db.commit();m.db.close()
                dump(root/'slot_summaries.json',dict(prefix=m.prefix,rows=[dict(slot=200,F=1.,B=1.,timely_B=1.,late_B=0.,v=1,n=2,V=1,N=2)]))
            result=compare_pair(*roots)['terminal_packet_comparison']
            self.assertEqual(result['timely_flipped'],2);self.assertEqual(result['improved'],1);self.assertEqual(result['worsened'],1)


if __name__=='__main__':unittest.main()
