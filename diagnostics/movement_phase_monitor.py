"""Read-only Python 3.12 function-boundary monitoring for native crash evidence.

No training/simulation functions are replaced and no model/runtime roots are
copied. Local sys.monitoring events observe only selected code objects. The
existing reward sink can call mark_movement after its interval is recorded.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time


class MovementPhaseMonitor:
    def __init__(self, directory, *, flush_seconds=0.25):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.flush_seconds = float(flush_seconds)
        self.started = time.monotonic()
        self.last_write = float('-inf')
        self.completed_movement = 0
        self.completed_routing_slot = -1
        self.tool_id = None
        self.codes = {}
        self.handle = None
        self.last = None

    def add(self, function, stage):
        function = getattr(function, '__func__', function)
        code = getattr(function, '__code__', None)
        if code is not None:
            self.codes[code] = str(stage)

    def add_project_functions(self):
        targets = {
            'HRL_task_aware': {'train': 'evaluation', '_run_routing_slot': 'routing',
                             '_interval_reward': 'reward'},
            'centralized_movement': {'get_global_movement_state': 'movement_state',
                                    'movement_constraint_penalties': 'movement_penalties'},
        }
        for module_name, names in targets.items():
            module = sys.modules.get(module_name)
            if module is not None:
                for name, stage in names.items():
                    function = getattr(module, name, None)
                    if function is not None:
                        self.add(function, stage)
        module = sys.modules.get('movement_diagnosis_snapshot')
        cls = getattr(module, 'EvaluationSnapshot', None)
        if cls is not None:
            for name in ('capture', 'save', 'load', 'fork', 'digest'):
                self.add(getattr(cls, name), 'snapshot_' + name)
        module = sys.modules.get('movement_diagnosis_runner')
        cls = getattr(module, 'DiagnosisController', None)
        if cls is not None:
            for name in ('configure_models', 'restore_runtime', 'observe_boundary',
                         'select_action', 'observe_step'):
                self.add(getattr(cls, name), 'diagnosis_' + name)

    def _write(self, row, force=False):
        now = time.monotonic()
        self.last = row
        if not force and now - self.last_write < self.flush_seconds:
            return
        self.last_write = now
        row = {**row, 'pid': os.getpid(), 'utc': datetime.now(timezone.utc).isoformat(),
               'wall_seconds': now - self.started,
               'last_completed_movement_interval': self.completed_movement - 1,
               'completed_movement_steps': self.completed_movement,
               'last_completed_routing_slot': self.completed_routing_slot}
        line = json.dumps(row, ensure_ascii=False, allow_nan=False)
        self.handle.write(line + '\n')
        self.handle.flush()
        path = self.directory / 'phase_current.json'
        temporary = path.with_suffix('.json.tmp')
        temporary.write_text(line + '\n', encoding='utf-8')
        temporary.replace(path)

    def mark_movement(self, record):
        interval = record.get('movement_interval_index', record.get('movement_step'))
        if interval is None:
            raise ValueError('movement record must contain its absolute interval')
        self.completed_movement = int(interval) + 1
        self._write({'stage': 'movement_recorded', 'event': 'completed',
                     'movement_interval': int(interval)}, force=True)

    def _event(self, code, event):
        # The monitored callee remains on the Python stack for PY_START/RETURN.
        frame = sys._getframe(1)
        while frame is not None and frame.f_code is not code:
            frame = frame.f_back
        if frame is None:
            return
        values = frame.f_locals
        caller = frame
        while caller is not None and caller.f_code.co_name != 'train':
            caller = caller.f_back
        enclosing = caller.f_locals if caller is not None else values
        interval = enclosing.get('interval')
        absolute_slot = enclosing.get('absolute_slot')
        stage = self.codes[code]
        if stage == 'routing' and event == 'return' and absolute_slot is not None:
            self.completed_routing_slot = int(absolute_slot)
        row = {'stage': stage, 'event': event, 'function': code.co_qualname,
               'file': code.co_filename, 'line': frame.f_lineno,
               'movement_interval': None if interval is None else int(interval),
               'routing_slot_absolute': None if absolute_slot is None else int(absolute_slot)}
        self._write(row, force=stage.startswith('snapshot_') or stage == 'evaluation')

    def _start(self, code, offset):
        self._event(code, 'start')

    def _return(self, code, offset, result):
        self._event(code, 'return')

    def __enter__(self):
        monitoring = getattr(sys, 'monitoring', None)
        if monitoring is None:
            raise RuntimeError('phase monitoring requires Python 3.12 sys.monitoring')
        self.tool_id = next((index for index in (3, 4, 2, 5, 1, 0)
                             if monitoring.get_tool(index) is None), None)
        if self.tool_id is None:
            raise RuntimeError('all sys.monitoring tool IDs are occupied')
        self.handle = (self.directory / 'phases.jsonl').open('a', encoding='utf-8', buffering=1)
        monitoring.use_tool_id(self.tool_id, 'uav-movement-crash-phases')
        monitoring.register_callback(self.tool_id, monitoring.events.PY_START, self._start)
        monitoring.register_callback(self.tool_id, monitoring.events.PY_RETURN, self._return)
        for code in self.codes:
            monitoring.set_local_events(self.tool_id, code,
                                        monitoring.events.PY_START | monitoring.events.PY_RETURN)
        self._write({'stage': 'phase_monitor', 'event': 'enabled',
                     'monitored_functions': sorted(code.co_qualname for code in self.codes)}, force=True)
        return self

    def __exit__(self, exception_type, exception, traceback):
        monitoring = sys.monitoring
        for code in self.codes:
            monitoring.set_local_events(self.tool_id, code, 0)
        for event in (monitoring.events.PY_START, monitoring.events.PY_RETURN):
            monitoring.register_callback(self.tool_id, event, None)
        monitoring.set_events(self.tool_id, 0)
        monitoring.free_tool_id(self.tool_id)
        self._write({'stage': 'phase_monitor', 'event': 'disabled',
                     'python_exception': None if exception_type is None else exception_type.__name__}, force=True)
        self.handle.close()


@contextmanager
def monitor_phases(directory, *, functions=None, flush_seconds=0.25):
    monitor = MovementPhaseMonitor(directory, flush_seconds=flush_seconds)
    monitor.add_project_functions()
    for function, stage in functions or ():
        monitor.add(function, stage)
    with monitor:
        yield monitor
