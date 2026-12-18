"""Read-only bounded service statistics, with UAV/SR namespaces kept distinct."""
from __future__ import annotations
import ast
from collections import deque
import copy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
import numpy as np

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO));sys.path.insert(0,str(Path(__file__).resolve().parent))
from Packet_scheduler_v1 import PacketEngine, PACKET_DEADLINE_POLICY_CONTINUE
from Channel_model import FADING_BLOCKS_PER_ROUTING_SLOT
from routing_execution_summary import RoutingExecutionSummary


def capacity_environment_fixture():
    # Reuse the existing deterministic environment without importing pytest;
    # the isolated diagnostic runtime deliberately has no pytest dependency.
    source=Path(__file__).resolve().parent/'test_event_time_packet_service.py'
    module=ast.parse(source.read_text(encoding='utf8'))
    definition=next(node for node in module.body if isinstance(node,ast.ClassDef) and node.name=='EventCapacityEnvironment')
    context=dict(np=np,SimpleNamespace=SimpleNamespace,FADING_BLOCKS_PER_ROUTING_SLOT=FADING_BLOCKS_PER_ROUTING_SLOT)
    exec(compile(ast.Module(body=[definition],type_ignores=[]),str(source),'exec'),context)
    return context['EventCapacityEnvironment']


EventCapacityEnvironment=capacity_environment_fixture()


def plain(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,dict):return {key:plain(item) for key,item in value.items()}
    if isinstance(value,(tuple,list,deque)):return [plain(item) for item in value]
    return value


class RoutingExecutionSummaryTests(unittest.TestCase):
    def test_selection_reads_inputs_and_distinguishes_genuine_wait(self):
        summary=RoutingExecutionSummary()
        hol={0:None,1:{'id':7,'hop_receiver':3},2:None}
        actions={0:1,1:3,2:2}
        masks={0:np.array([False,True,False,False]),1:np.array([False,False,False,True]),
               2:np.array([False,False,True,False])}
        original=copy.deepcopy((hol,actions,plain(masks)))
        summary.observe_selection(env=object(),hol_by_sender=hol,actions=actions,masks=masks,current_time=2.)
        self.assertEqual((hol,actions,plain(masks)),original)
        c=summary.summary()['counts']
        self.assertEqual(c['empty_boundary_hol_decisions'],2)
        self.assertEqual(c['empty_boundary_preselected_forward'],1)
        self.assertEqual(c['genuine_forced_wait'],1)
        self.assertEqual(c['receiver_locked_boundary_hol'],1)

    def test_same_numeric_SR_and_UAV_id_is_not_an_UAV_relay(self):
        summary=RoutingExecutionSummary();summary.slot_start=1.;summary.initial_empty={1:True}
        packet=dict(id=7,generation_time=1.001,queue_enter_time=1.003,
            per_hop=[dict(link_type='S2U',to=1,**{'from':'SR:1'})])
        event=dict(phase='started',sender_uav_id=1,packet_id=7,service_start_time_seconds=1.004,link_type='U2G')
        before=copy.deepcopy((packet,event))
        summary.observe_hop(event,SimpleNamespace(get_hol_packet=lambda uid:packet))
        self.assertEqual((packet,event),before)
        c=summary.summary()['counts']
        self.assertEqual(c['same_slot_received_then_forwarded_hop_starts'],1)
        self.assertEqual(c.get('same_slot_uav_relay_forward_hop_starts',0),0)
        self.assertEqual(c.get('empty_relay_same_slot_forward_hop_starts',0),0)
        self.assertEqual(c['empty_boundary_later_generated_packet_hop_starts'],1)
        packet['per_hop'][-1]={'from':0,'to':1,'link_type':'U2U'}
        summary.observe_hop(event,SimpleNamespace(get_hol_packet=lambda uid:packet))
        self.assertEqual(summary.counts['same_slot_uav_relay_forward_hop_starts'],1)
        self.assertEqual(summary.counts['empty_relay_same_slot_forward_hop_starts'],1)

    def test_SR_active_link_same_sender_id_does_not_fake_UAV_service(self):
        summary=RoutingExecutionSummary();summary.initial_empty={0:True,1:True}
        result={'active_links':[
            dict(sender_id=0,link_type='S2U',transmitted_bits=50.),
            dict(sender_id=1,link_type='S2G',transmitted_bits=50.),
            dict(sender_id=0,link_type='U2U',transmitted_bits=0.),
            dict(sender_id=1,link_type='U2G',transmitted_bits=10.),
            dict(sender_id=1,link_type='U2U',transmitted_bits=20.)]}
        before=copy.deepcopy(result);summary.observe_slot_result(result)
        self.assertEqual(result,before)
        self.assertEqual(summary.counts['positive_uav_sender_slots'],1)
        self.assertEqual(summary.counts['empty_boundary_with_actual_uav_service'],1)

    def test_real_event_engine_is_identical_with_or_without_observer(self):
        def run(observe):
            env=EventCapacityEnvironment(2,bits_per_second_per_hz=.01)
            engine=PacketEngine(2,packet_deadline_policy=PACKET_DEADLINE_POLICY_CONTINUE)
            engine.create_packet(0,'COM',1000.,generation_time=0.)
            engine.create_packet(0,'COM',100000.,generation_time=0.)
            summary=RoutingExecutionSummary() if observe else None
            if summary:
                summary.observe_selection(env=env,hol_by_sender={uid:engine.get_hol_packet(uid) for uid in range(2)},
                    actions={0:1,1:2},masks={0:np.array([False,True,False]),1:np.array([False,False,True])},current_time=0.)
            result=engine.serve_event_driven_slot(env,{0:1,1:2},current_time=0.,
                uav_hop_observer=(lambda event:summary.observe_hop(event,engine)) if summary else None)
            if summary:summary.observe_slot_result(result)
            return plain(result),plain(engine.checkpoint_state()),plain(env.allocation_calls),summary,engine.partial_transmissions
        baseline=run(False);observed=run(True)
        self.assertEqual(baseline[:3],observed[:3])
        c=observed[3].counts
        self.assertEqual(c['empty_relay_same_slot_forward_hop_starts'],1)
        self.assertGreater(c['empty_boundary_with_actual_uav_service'],0)
        self.assertGreater(observed[4],0)
        self.assertEqual(baseline[4],observed[4])

    def test_summary_memory_is_bounded_and_resets_each_episode(self):
        summary=RoutingExecutionSummary();summary.initial_empty={0:True}
        for packet_id in range(1000):
            packet=dict(id=packet_id,generation_time=.1)
            summary.observe_hop(dict(phase='started',sender_uav_id=0,packet_id=packet_id,
                service_start_time_seconds=.2),SimpleNamespace(get_hol_packet=lambda uid:packet))
        self.assertEqual(summary.counts['started_uav_hop_attempts'],1000)
        self.assertLessEqual(len(summary.counts),3)
        self.assertEqual(set(vars(summary)),{'episode_index','counts','initial_empty','slot_start'})
        summary.begin_episode(1)
        self.assertEqual(summary.summary()['counts'],{})
        self.assertEqual(summary.initial_empty,{})

    def test_diagnostic_lambda_refresh_does_not_depend_on_runtime_observer(self):
        module=ast.parse((REPO/'HRL_task_aware.py').read_text(encoding='utf8'))
        train=next(node for node in module.body if isinstance(node,ast.FunctionDef) and node.name=='train')
        def guarded_by(name):
            return next(node for node in train.body if isinstance(node,ast.If)
                        and ast.unparse(node.test)==name+' is not None')
        def is_refresh(node):
            return isinstance(node,ast.Assign) and any(isinstance(target,ast.Name) and target.id=='lambda_ee' for target in node.targets)
        self.assertTrue(any(is_refresh(node) for node in guarded_by('diagnostic_controller').body))
        self.assertFalse(any(is_refresh(node) for node in guarded_by('runtime_observer').body))


if __name__=='__main__':unittest.main(verbosity=2)
