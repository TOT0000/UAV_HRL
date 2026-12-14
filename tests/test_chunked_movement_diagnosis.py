"""Chunk state/continuation contracts, without running training."""
from collections import deque
import copy
import json
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from diagnostics.chunked_movement_diagnosis import (
    ChunkDiagnosisController, ChunkPaused, job_fingerprint, run_one_chunk,
)
from movement_diagnosis_runtime import DIAGNOSTIC_RUNTIME_KEYS
from movement_diagnosis_snapshot import EvaluationSnapshot


def job(directory, **extra):
    return {"job_directory": str(directory), "reference": {}, "policy": "actor",
            "episode_seconds": 500, "action_seed": 9, "smoothing_seed": 15,
            "snapshot_times": [100, 300], **extra}


def context(interval=100):
    packet = {"id": 3, "rem_bits": 7, "hop_bits_sent": 9, "hop_receiver": 1}
    env = SimpleNamespace(num_UAV=0)
    engine = SimpleNamespace(packets=[packet], queues={0: deque([packet])})
    result = dict.fromkeys(DIAGNOSTIC_RUNTIME_KEYS)
    result.update(env=env, packet_engine=engine, rng_streams={}, interval=interval,
                  episode=0, scenario_id="same", state=np.arange(4, dtype=np.float32),
                  current_movement_mask=np.array([True]), episode_delivered_mbits=50.,
                  episode_energy=60., episode_reward=-70., total_joint_transitions=0)
    return result


class ChunkDiagnosisTest(unittest.TestCase):
    def test_pause_restore_retains_partial_packet_prefixes_rng_alias_and_origin(self):
        with tempfile.TemporaryDirectory() as directory:
            source = context(40)
            source.update(_python_rng_state=random.getstate(), _numpy_rng_state=np.random.get_state(),
                          _torch_rng_state=torch.get_rng_state(), _diagnosis_statistics={"fov_pairs": 4})
            path = Path(directory) / "original.pkl.gz"
            EvaluationSnapshot.capture(source, source={}).save(path, compress=True)
            original_job = job(directory, snapshot_path=str(path), first_action=[0.] * 48)
            controller = ChunkDiagnosisController(original_job, chunk_size=60)
            controller.restore_runtime({"episode": 0, "scenario_id": "same"})
            controller.step_rows = [{"interval": 40, "terminal": False}]
            controller.trace = [{"interval": 40, "proposed": np.ones(48)}]
            controller.first_action_applied = True
            controller.action_rng.normal(size=5)
            controller.smoothing_rng.normal(size=7)
            expected_action = copy.deepcopy(controller.action_rng).normal(size=10)
            expected_smoothing = copy.deepcopy(controller.smoothing_rng).normal(size=10)
            graph = context(100)
            graph["episode_delivered_mbits"] = 99.
            with patch.object(controller, "_check_no_learning", return_value={"all_unchanged": True}):
                with self.assertRaises(ChunkPaused) as pause:
                    controller.observe_boundary(graph)
            self.assertEqual(pause.exception.payload["next_interval"], 100)
            self.assertFalse((Path(directory) / "result.json").exists())
            self.assertEqual(controller.pending_capture, [100, 300])
            resumed = ChunkDiagnosisController(original_job, chunk_size=60)
            restored = resumed.restore_runtime({"episode": 0, "scenario_id": "same"})
            self.assertEqual((resumed.start_interval, resumed.resume_interval, resumed.chunk_stop), (40, 100, 160))
            self.assertEqual((resumed.prefix_B, resumed.prefix_E, resumed.prefix_reward), (50., 60., -70.))
            self.assertEqual(restored["episode_delivered_mbits"], 99.)
            self.assertEqual(resumed.step_rows, controller.step_rows)
            np.testing.assert_array_equal(resumed.trace[0]["proposed"], controller.trace[0]["proposed"])
            self.assertTrue(resumed.first_action_applied)
            np.testing.assert_array_equal(resumed.action_rng.normal(size=10), expected_action)
            np.testing.assert_array_equal(resumed.smoothing_rng.normal(size=10), expected_smoothing)
            packet = restored["packet_engine"].packets[0]
            self.assertIs(packet, restored["packet_engine"].queues[0][0])
            self.assertEqual((packet["rem_bits"], packet["hop_bits_sent"], packet["hop_receiver"]), (7, 9, 1))
            self.assertEqual(resumed.pending_capture, [100, 300])
            self.assertEqual(resumed.prior_chunks_completed, 1)

    def test_first_candidate_action_is_applied_once_even_at_original_boundary(self):
        with tempfile.TemporaryDirectory() as directory:
            controller = ChunkDiagnosisController(job(directory, first_action=[.25] * 48), chunk_size=10)
            controller.agent = SimpleNamespace(select_action=lambda *args, **kwargs: np.full(48, .75))
            graph = {"interval": 0, "state": np.zeros(4), "current_movement_mask": np.ones(1, dtype=bool),
                     "env": SimpleNamespace(num_UAV=0)}
            np.testing.assert_array_equal(controller.select_action(graph), np.full(48, .25))
            np.testing.assert_array_equal(controller.select_action(graph), np.full(48, .75))
            self.assertTrue(controller.first_action_applied)

    def test_mismatched_job_and_snapshot_manifest_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            original = job(directory)
            controller = ChunkDiagnosisController(original, chunk_size=100)
            with patch.object(controller, "_check_no_learning", return_value={"ok": True}):
                with self.assertRaises(ChunkPaused):
                    controller.observe_boundary(context())
            with self.assertRaisesRegex(ValueError, "different job"):
                ChunkDiagnosisController({**original, "action_seed": 17})
            manifest_path = Path(directory) / "chunk_resume.json"
            manifest = json.loads(manifest_path.read_text())
            manifest["snapshot_digest"] = "invalid"
            manifest_path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "do not reconcile"):
                ChunkDiagnosisController(original)

    def test_chunk_pause_calls_real_invariant_functions_and_dual_check(self):
        with tempfile.TemporaryDirectory() as directory:
            controller = ChunkDiagnosisController(job(directory))
            controller.agent = SimpleNamespace()
            controller.router = SimpleNamespace(lambda_cost=2.)
            controller.delay_state = SimpleNamespace(current_mu_delay=3., update_count=4)
            controller.frozen_duals = (2., 3., 4)
            graph = context()
            graph.update(movement_timing={"movement_behavior_start_steps": 0}, movement_agent=controller.agent,
                         ddqn=controller.router, joint_replay=None, routing_replay=None, dinkelbach_state=None,
                         evaluation_state_before={"before": True}, routing_epsilon_log=[0.], td3_noise_log=[])
            with patch("diagnostics.chunked_movement_diagnosis._evaluation_state_snapshot", return_value={"after": True}) as snapshot, patch(
                    "diagnostics.chunked_movement_diagnosis._evaluation_invariants", return_value={"unchanged": True}) as checks:
                self.assertTrue(controller._check_no_learning(graph)["frozen_duals_unchanged"])
                self.assertEqual(checks.call_args.args[:2], ({"before": True}, {"after": True}))
                self.assertEqual(snapshot.call_args.args[-1], {"movement_post_warmup_transition_count": 0, "routing_lifecycle_state": None})
                controller.delay_state.update_count += 1
                with self.assertRaisesRegex(AssertionError, "dual"):
                    controller._check_no_learning(graph)

    def test_no_pause_at_true_horizon_and_pause_is_success_status(self):
        with tempfile.TemporaryDirectory() as directory:
            original = job(directory, snapshot_times=[])
            controller = ChunkDiagnosisController(original, chunk_size=100)
            with patch.object(controller, "_check_no_learning") as check:
                controller.observe_boundary(context(500))
                check.assert_not_called()
            with patch("diagnostics.chunked_movement_diagnosis.run_job", side_effect=ChunkPaused(
                    {"status": "CHUNK_PAUSED", "next_interval": 100})):
                self.assertEqual(run_one_chunk(original)["status"], "CHUNK_PAUSED")

    def test_wall_budget_always_advances_and_never_turns_terminal_into_pause(self):
        with tempfile.TemporaryDirectory() as directory:
            controller = ChunkDiagnosisController(job(directory, snapshot_times=[]),
                                                 invocation_started=0., max_wall_seconds=30.)
            with patch("diagnostics.chunked_movement_diagnosis.time.monotonic", return_value=40.), patch.object(
                    controller, "_check_no_learning", return_value={"unchanged": True}):
                controller.observe_boundary(context(0))
                self.assertFalse(controller.resume_path.exists())
                with self.assertRaises(ChunkPaused) as pause:
                    controller.observe_boundary(context(1))
                self.assertEqual(pause.exception.payload["next_interval"], 1)
                self.assertEqual(pause.exception.payload["pause_reason"], "wall_budget")
                controller.observe_boundary(context(500))

    def test_completed_cache_keeps_original_job_fingerprint(self):
        with tempfile.TemporaryDirectory() as directory:
            original = job(directory)
            for name in ("chunk_resume.pkl.gz", "chunk_resume.json", "snapshot_t0100.pkl.gz"):
                (Path(directory) / name).write_bytes(b"own temporary fixture")
            cached = {"terminal": True, "wall_seconds": 3., "start_interval": 0,
                      "job_fingerprint": job_fingerprint(original)}
            with patch("diagnostics.chunked_movement_diagnosis.run_job", return_value=cached) as run:
                self.assertEqual(run_one_chunk(original)["status"], "COMPLETED")
                self.assertIs(run.call_args.args[0], original)
            self.assertFalse((Path(directory) / "chunk_resume.pkl.gz").exists())
            self.assertFalse((Path(directory) / "chunk_resume.json").exists())
            self.assertTrue((Path(directory) / "snapshot_t0100.pkl.gz").exists())


if __name__ == "__main__":
    unittest.main()
