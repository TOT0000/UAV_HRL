"""Indexed quarter cohorts equal the retained exact linear reference."""
from __future__ import annotations
import ast
import copy
from pathlib import Path
import sys
import unittest
import numpy as np

REPO=Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:sys.path.insert(0,str(REPO))
from Packet_scheduler_v1 import PacketEngine, event_time_tolerance_seconds


def packet(engine, deadline, *, qos=True):
    pkt=engine.create_sr_packet(0,1.,max(0.,deadline-.01),qos_eligible=qos)
    engine._set_packet_deadline(pkt,deadline)
    return pkt


class QuarterDeadlineIndexTests(unittest.TestCase):
    def equal_windows(self, engine, windows):
        for start in windows:
            with self.subTest(start=start):
                self.assertEqual(engine.deadline_slot_qos_counts(start,start+.25),engine.deadline_window_qos_counts(start,start+.25))

    def test_old_deadline_window_function_is_verbatim_unchanged(self):
        old=REPO.parent/'results/episode_rate_global/implementation_baseline_20261209/Packet_scheduler_v1.py'
        def method(path):
            tree=ast.parse(path.read_text(encoding='utf8'))
            cls=next(node for node in tree.body if isinstance(node,ast.ClassDef) and node.name=='PacketEngine')
            return ast.dump(next(node for node in cls.body if isinstance(node,ast.FunctionDef) and node.name=='deadline_window_qos_counts'),include_attributes=False)
        self.assertEqual(method(old),method(REPO/'Packet_scheduler_v1.py'))

    def test_random_and_numerical_boundary_deadlines_equal_every_quarter_reference(self):
        engine=PacketEngine(1)
        rng=np.random.default_rng(20261209)
        for deadline in rng.uniform(.001,500.01,size=500):packet(engine,float(deadline))
        for boundary in (0.,.25,.5,1.,2.,64.,128.,255.75,256.,256.25,499.75,500.):
            tolerance=event_time_tolerance_seconds(boundary,boundary)
            for delta in (-2*tolerance,-tolerance,-.5*tolerance,0,.5*tolerance,tolerance,2*tolerance):
                packet(engine,boundary+delta)
        self.assertFalse(hasattr(engine,'_performance_slot_deadline_buckets'))
        self.equal_windows(engine,[i*.25 for i in range(2000)])

    def test_registration_deadline_changes_timely_and_late_delivery_maintain_index(self):
        engine=PacketEngine(1);engine.enable_deadline_slot_index()
        first=packet(engine,.4);second=packet(engine,.6);ignored=packet(engine,.3,qos=False)
        self.equal_windows(engine,(0,.25,.5,.75))
        engine._count_complete_gs_delivery(first,engine._event_result(),timely=True)
        engine._count_complete_gs_delivery(first,engine._event_result(),timely=True)
        engine._count_complete_gs_delivery(second,engine._event_result(),timely=False)
        self.equal_windows(engine,(0,.25,.5,.75))
        self.assertEqual(engine.deadline_slot_qos_counts(.25,.5),{'eligible_packets':1,'violated_packets':0})
        engine._set_packet_deadline(first,.8)
        self.equal_windows(engine,(0,.25,.5,.75))
        self.assertEqual(engine.deadline_slot_qos_counts(.75,1),{'eligible_packets':1,'violated_packets':0})
        self.assertNotIn(ignored['id'],engine._performance_deadline_records)

    def test_derived_index_survives_deepcopy_and_reset_without_shared_mutation(self):
        engine=PacketEngine(1);first=packet(engine,.4)
        engine.deadline_slot_qos_counts(.25,.5)
        clone=copy.deepcopy(engine)
        engine._count_complete_gs_delivery(first,engine._event_result(),timely=True)
        self.assertEqual(engine.deadline_slot_qos_counts(.25,.5)['violated_packets'],0)
        self.assertEqual(clone.deadline_slot_qos_counts(.25,.5)['violated_packets'],1)
        clone.reset_packet_state()
        self.assertEqual(clone.deadline_slot_qos_counts(.25,.5),{'eligible_packets':0,'violated_packets':0})
        packet(clone,.3)
        self.equal_windows(clone,(0,.25,.5))

    def test_query_does_not_scan_episode_records_after_one_time_build(self):
        class NoScanDict(dict):
            def values(self):raise AssertionError('full episode record scan after index enabled')
        engine=PacketEngine(1);packet(engine,.2);engine.enable_deadline_slot_index()
        engine._performance_deadline_records=NoScanDict(engine._performance_deadline_records)
        self.assertEqual(engine.deadline_slot_qos_counts(0,.25),{'eligible_packets':1,'violated_packets':1})
        self.assertEqual(engine.deadline_slot_qos_counts(.25,.5),{'eligible_packets':0,'violated_packets':0})

    def test_future_known_deadlines_do_not_enter_current_slot_and_invalid_grid_rejects(self):
        engine=PacketEngine(1);packet(engine,10.)
        self.assertEqual(engine.deadline_slot_qos_counts(0,.25),{'eligible_packets':0,'violated_packets':0})
        for start,end in ((0,.5),(-.25,0),(.1,.35),(float('nan'),.25)):
            with self.subTest(start=start,end=end),self.assertRaises(ValueError):engine.deadline_slot_qos_counts(start,end)

    def test_production_decimal_deadlines_sum_to_existing_integer_window_counts(self):
        engine=PacketEngine(1)
        for n in range(100):
            packet(engine,(n+1)*.01)
        slots=[engine.deadline_slot_qos_counts(i*.25,(i+1)*.25) for i in range(4)]
        old=engine.deadline_window_qos_counts(0,1)
        self.assertEqual(sum(row['eligible_packets'] for row in slots),old['eligible_packets'])
        self.assertEqual(sum(row['violated_packets'] for row in slots),old['violated_packets'])


if __name__=='__main__':unittest.main(verbosity=2)
