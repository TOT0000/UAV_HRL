"""Unit evidence for observational routing census."""
from pathlib import Path
import sys
import unittest
import math
import copy
import numpy as np
from unittest.mock import patch
import tempfile
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from diagnostics.routing_opportunity_census import packet_key,snapshot,optimistic_bounds,RoutingOpportunityCensus

def packet():
    return dict(id=1,source_kind='UAV',source_id=0,task_type='FOV',generation_time=50.,deadline_abs=50.015,
                size_bits=1000.,rem_bits=100.,hop_receiver=None,hop_bits_sent=0.,violation_counted=False)

class CensusTests(unittest.TestCase):
    def test_packet_identity_excludes_id_payload_quality(self):
        a=packet();b=copy.deepcopy(a);b.update(id=99,size_bits=2000.,capture_coverage_ratio=.2)
        self.assertEqual(packet_key(a),packet_key(b));b['source_id']=1;self.assertNotEqual(packet_key(a),packet_key(b))

    def test_overdue_uses_clock_not_legacy_flag(self):
        p=packet();p['deadline_abs']=49.99
        self.assertFalse(snapshot(p,50.)['decision_not_overdue']);self.assertFalse(snapshot(p,50.)['first_violation_recorded'])
        p['deadline_abs']=50.;self.assertTrue(snapshot(p,50.)['decision_not_overdue'])

    def test_serial_bound_respects_partial_first_hop(self):
        rates=np.zeros((2,3));rates[0,1]=rates[1,2]=1000.
        a,b=optimistic_bounds(0,[1],100.,1000.,rates,[2.,1.],{0:1,1:2})
        self.assertAlmostEqual(a[1],1.1);self.assertAlmostEqual(b[1],1.1)
        _,b=optimistic_bounds(0,[1],100.,1000.,rates,[2.,1.],{0:1,1:1});self.assertTrue(math.isinf(b[1]))

    def test_later_packet_can_use_empty_sender_held_action(self):
        c=RoutingOpportunityCensus('A',0);p=packet()
        c.observe_held_packet(dict(sender_uav_id=0,packet_id=1,observation_time_seconds=50.001),p)
        self.assertEqual(c.counts['later_packet_not_overdue_at_held_action_use'],1)
        p['complete_gs_delivery_counted']=True;c.observe_terminal_packet(p,50.002)
        self.assertEqual(c.counts['actual_timely_later_packet_under_held_action'],1)

    def test_validation_scene_rejected(self):
        with self.assertRaises(ValueError):RoutingOpportunityCensus('A',1)

    def test_complete_observer_path_saves_bounded_candidates_and_witness(self):
        class Env:
            num_UAV=3;GS_ID=3;current_time=50.
        class Engine:
            def __init__(self):self.p=packet();self.p['deadline_abs']=49.99
            def get_hol_packet(self,uid):return self.p if uid==0 else None
            def deadline_slot_qos_counts(self,a,b):return dict(violated_packets=1,eligible_packets=1)
        env=Env();engine=Engine();c=RoutingOpportunityCensus('A',0,max_candidates=1)
        for uid in range(3):
            mask=np.zeros(4,dtype=bool);mask[uid]=True;mask[3]=True
            if uid==0:mask[1]=True
            c.observe_decision(engine,env,uid=uid,slot_index=200,state=np.zeros(3),mask=mask,selected_action=3,selected_prefix={})
        rates=np.zeros((3,4));rates[0,1]=rates[:,3]=1e9
        with patch('diagnostics.routing_opportunity_census.pure_peak_rate_matrix',return_value=(rates,[3.,2.,1.])):
            c.before_service(engine,env,actions={0:3,1:3,2:3},current_time=50.)
        self.assertEqual(c.counts['hol_decisions'],1);self.assertEqual(c.counts['overdue_hol_decisions'],1)
        self.assertEqual(len(c._general),1);self.assertEqual(len(c._sensitive),0)
        result=dict(active_links=[dict(sender_id=0,receiver_id=3,link_type='U2G',transmitted_bits=100.,active_seconds=.001)],total_routing_reward=2.)
        c.observe_slot_result(engine,env,result,current_time=50.)
        row=next(iter(c._general.values()))[1]
        self.assertIn('mask_sha256',row);self.assertIn('state_sha256',row);self.assertIn('receiver_gs_distance_m',row)
        self.assertEqual(row['baseline_slot_F'],2.);self.assertEqual(row['baseline_selected_link_service']['transmitted_bits'],100.)
        self.assertFalse(row['selected_using_tail_outcome'])
        with tempfile.TemporaryDirectory() as d:
            c.write(d);self.assertTrue((Path(d)/'census_summary.json').is_file())

if __name__=='__main__':unittest.main(verbosity=2)
