"""Packet-only audit cases runnable with unittest when pytest is unavailable."""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest
import numpy as np

from Channel_model import FADING_BLOCKS_PER_ROUTING_SLOT
from Packet_scheduler_v1 import PacketEngine, PACKET_DEADLINE_POLICY_CONTINUE


def _existing_definitions(filename, names):
    """Execute only named fixture/test definitions, without pytest module imports."""
    path = Path(__file__).with_name(filename)
    tree = ast.parse(path.read_text(encoding="utf-8"))
    selected = [node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names]
    if {node.name for node in selected} != set(names):
        raise AssertionError("an original selected test/fixture definition is missing")
    namespace = {"np": np, "SimpleNamespace": SimpleNamespace, "PacketEngine": PacketEngine,
                 "PACKET_DEADLINE_POLICY_CONTINUE": PACKET_DEADLINE_POLICY_CONTINUE,
                 "FADING_BLOCKS_PER_ROUTING_SLOT": FADING_BLOCKS_PER_ROUTING_SLOT}
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


EVENT = _existing_definitions("test_event_time_packet_service.py", {
    "EventCapacityEnvironment", "_actions", "test_formal_policy_partial_delivery_at_episode_end_adds_no_useful_bits"})


class DelayPacketPopulationAuditTest(unittest.TestCase):
    def test_partial_hol_and_waiting_tail_all_enter_system_deadline_population(self):
        engine = PacketEngine(2, task_deadlines_seconds={"FOV": .1, "COM": .1},
                              packet_deadline_policy=PACKET_DEADLINE_POLICY_CONTINUE)
        packets = [engine.create_packet(0, "FOV", 100., 0.) for _ in range(3)]
        self.assertFalse(engine.record_hop_transmission(packets[0], 0, 1, 40.))
        self.assertIs(engine.get_hol_packet(0), packets[0])
        self.assertEqual(packets[0]["hop_receiver"], 1)
        self.assertIsNone(engine.get_hol_packet(1))
        self.assertEqual(engine.deadline_window_qos_counts(0., 1.), {"eligible_packets":3,"violated_packets":3})
        engine.finalize_episode(1.)
        engine.finalize_episode(1.)
        self.assertEqual(engine.system_qos_counts(), (3,3))
        self.assertEqual(len({x["packet_id"] for x in engine.packet_outcomes}),3)
        self.assertEqual(engine.total_all_useful_bits,0.)

    def test_truly_unassigned_sr_has_empty_undefined_population(self):
        engine = PacketEngine(1)
        env = SimpleNamespace(source_uavs=set(), multi_tasks={0:[]},
                              SR_teams=[SimpleNamespace(id=0,assigned_gt_id=None)], load_factor=1.)
        events = engine.schedule_generation_events(env,0.,rate_overrides={"FOV":0.,"COM":4.})
        self.assertEqual(events,[])
        summary=engine.finalize_episode(1.)["COM"]
        self.assertEqual(engine.system_qos_counts(),(0,0))
        self.assertIsNone(summary["violation_probability"])

    def test_continue_late_wait_window_and_final_unique_population(self):
        env = EVENT["EventCapacityEnvironment"](1)
        engine = PacketEngine(1, task_deadlines_seconds={"FOV": .015, "COM": .1},
                              packet_deadline_policy=PACKET_DEADLINE_POLICY_CONTINUE)
        packet = engine.create_packet(0, "COM", 100., 0.)
        mask = np.array([True, True])
        for start in (0., .25):
            engine.serve_event_driven_slot(env, {0: 0}, start, observed_hol_by_sender={0: packet},
                                          observed_backlog_bits_by_sender={0: packet["rem_bits"]},
                                          effective_masks_by_sender={0: mask})
        self.assertFalse(packet["done"])
        self.assertEqual(engine.deadline_window_qos_counts(0., .5), {"eligible_packets": 1, "violated_packets": 1})
        # Continue mode records the terminal counter later than the deadline-window cost.
        self.assertEqual(engine.system_qos_counts(), (0, 1))
        result = engine.serve_event_driven_slot(env, {0: env.GS_ID}, .5, observed_hol_by_sender={0: packet},
                                               observed_backlog_bits_by_sender={0: packet["rem_bits"]},
                                               effective_masks_by_sender={0: mask})
        self.assertEqual(packet["terminal_outcome"], "late_delivered")
        self.assertEqual(result["total_timely_useful_bits"], 0.)
        self.assertAlmostEqual(result["total_late_useful_bits"], 100.)
        self.assertEqual(engine.system_qos_counts(), (1, 1))
        engine.finalize_episode(.75)
        engine.finalize_episode(.75)
        self.assertEqual(engine.system_qos_counts(), (1, 1))
        self.assertEqual(len(engine.packet_outcomes), 1)
        self.assertEqual(engine.deadline_window_qos_counts(0., 1.), {"eligible_packets": 1, "violated_packets": 1})
        self.assertEqual(engine.deadline_window_qos_counts(1., 2.), {"eligible_packets": 0, "violated_packets": 0})

    def test_partitioned_deadline_windows_match_creation_population_under_cutoff(self):
        horizon, cutoff = 2., 1.5
        engine = PacketEngine(1, task_deadlines_seconds={"FOV": .4, "COM": .5}, injection_cutoff_seconds=cutoff,
                              packet_deadline_policy=PACKET_DEADLINE_POLICY_CONTINUE)
        packets = [engine.create_sr_packet(0, 100., .2), engine.create_packet(0, "FOV", 100., cutoff)]
        self.assertTrue(all(p["generation_time"] <= cutoff and 0 < p["deadline_abs"] <= horizon for p in packets))
        windows = [engine.deadline_window_qos_counts(t, t+1.) for t in (0., 1.)]
        engine.finalize_episode(horizon)
        v, n = engine.system_qos_counts()
        self.assertEqual((v, n), (2, 2))
        self.assertEqual(sum(x["eligible_packets"] for x in windows), n)
        self.assertEqual(sum(x["violated_packets"] for x in windows), v)

    def test_arbitrary_early_finalize_does_not_imply_window_conservation(self):
        engine = PacketEngine(1, task_deadlines_seconds={"FOV": 2., "COM": 2.},
                              packet_deadline_policy=PACKET_DEADLINE_POLICY_CONTINUE)
        engine.create_sr_packet(0, 100., 0.)
        engine.finalize_episode(1.)
        self.assertEqual(engine.system_qos_counts(), (1, 1))
        self.assertEqual(engine.deadline_window_qos_counts(0., 1.), {"eligible_packets": 0, "violated_packets": 0})


def load_tests(loader, tests, pattern):
    # Both original functions use plain asserts and no pytest fixtures or helpers.
    original = _existing_definitions("test_performance_reassignment.py", {
        "test_deadline_windows_include_active_packets_once_and_timely_delivery"})
    tests.addTest(unittest.FunctionTestCase(original["test_deadline_windows_include_active_packets_once_and_timely_delivery"]))
    tests.addTest(unittest.FunctionTestCase(EVENT["test_formal_policy_partial_delivery_at_episode_end_adds_no_useful_bits"]))
    return tests


if __name__ == "__main__":
    unittest.main()
