import json
from pathlib import Path
import random
import sys
import tempfile
import unittest

from diagnostics.movement_phase_monitor import monitor_phases


@unittest.skipUnless(hasattr(sys, 'monitoring'), 'requires Python 3.12')
class MovementPhaseMonitorTest(unittest.TestCase):
    def test_function_result_rng_and_code_remain_unchanged(self):
        def routing(value):
            return value + 1
        code_before = routing.__code__
        rng_before = random.getstate()
        with tempfile.TemporaryDirectory() as temporary:
            with monitor_phases(temporary, functions=[(routing, 'routing')], flush_seconds=0) as monitor:
                self.assertEqual(routing(4), 5)
                monitor.mark_movement({'movement_interval_index': 7})
            rows = [json.loads(line) for line in (Path(temporary) / 'phases.jsonl').read_text().splitlines()]
            self.assertEqual([row['event'] for row in rows if row['stage'] == 'routing'], ['start', 'return'])
            self.assertEqual(rows[-1]['completed_movement_steps'], 8)
            self.assertEqual(rows[-1]['last_completed_movement_interval'], 7)
        self.assertIs(routing.__code__, code_before)
        self.assertEqual(random.getstate(), rng_before)

    def test_records_exact_completed_routing_slot_from_enclosing_train(self):
        def routing():
            return 9
        def train():
            interval, absolute_slot = 3, 345
            return routing()
        with tempfile.TemporaryDirectory() as temporary:
            with monitor_phases(temporary, functions=[(routing, 'routing')], flush_seconds=0):
                self.assertEqual(train(), 9)
            rows = [json.loads(line) for line in (Path(temporary) / 'phases.jsonl').read_text().splitlines()]
            self.assertEqual(rows[-1]['last_completed_routing_slot'], 345)
            routing_rows = [row for row in rows if row['stage'] == 'routing']
            self.assertEqual(routing_rows[-1]['movement_interval'], 3)

    def test_exception_restores_monitoring_registration(self):
        occupied_before = [sys.monitoring.get_tool(index) for index in range(6)]
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError, 'intentional'):
                with monitor_phases(temporary):
                    raise ValueError('intentional')
            last = json.loads((Path(temporary) / 'phase_current.json').read_text())
            self.assertEqual(last['python_exception'], 'ValueError')
        self.assertEqual([sys.monitoring.get_tool(index) for index in range(6)], occupied_before)


if __name__ == '__main__':
    unittest.main()
