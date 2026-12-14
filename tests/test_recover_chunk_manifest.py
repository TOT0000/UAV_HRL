"""Operational manifest recovery never changes saved simulation state."""
import json
import os
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from diagnostics.chunked_movement_diagnosis import CHUNK_SCHEMA, job_fingerprint
from diagnostics.recover_chunk_manifest import REQUIRED_PAUSE_INVARIANTS, recover_job_manifest
from movement_diagnosis_runtime import DIAGNOSTIC_RUNTIME_KEYS
from movement_diagnosis_snapshot import EvaluationSnapshot


def fixture(directory):
    output = Path(directory)
    job = {"job_directory": str(output), "scenario_index": 0, "episode_seconds": 500}
    fingerprint = job_fingerprint(job)
    context = dict.fromkeys(DIAGNOSTIC_RUNTIME_KEYS)
    context.update(env=SimpleNamespace(channel=SimpleNamespace(movement_interval_index=3)),
                   packet_engine=SimpleNamespace(partial_bits=7), rng_streams={},
                   interval=3, episode=0, scenario_id="fixed", _python_rng_state=random.getstate(),
                   _numpy_rng_state=np.random.get_state(), _torch_rng_state=torch.get_rng_state(),
                   _chunk_controller_state={
                       "start_interval": 0, "trace": [{"interval": i} for i in range(3)],
                       "step_rows": [{"movement_interval_index": i, "terminal": False,
                                      "reconciliation_passed": True} for i in range(3)],
                       "action_rng_state": np.random.default_rng(1).bit_generator.state,
                       "smoothing_rng_state": np.random.default_rng(2).bit_generator.state,
                       "pending_capture": [], "snapshots": [], "stats": {}, "first_action_applied": False})
    source = {"schema": CHUNK_SCHEMA, "job_fingerprint": fingerprint, "scenario_index": 0,
              "scenario_id": "fixed", "next_interval": 3, "original_start_interval": 0,
              "original_snapshot_path": None, "chunks_completed": 2,
              "pause_invariants": dict.fromkeys(REQUIRED_PAUSE_INVARIANTS, True)}
    path = output / "chunk_resume.pkl.gz"
    EvaluationSnapshot.capture(context, source=source).save(path, compress=True)
    manifest = {**source, "next_interval": 1, "chunks_completed": 1, "snapshot_digest": "previous",
                "wall_seconds": 4., "snapshot_path": str(path)}
    manifest_path = output / "chunk_resume.json"
    manifest_path.write_text(json.dumps(manifest))
    old = path.stat().st_mtime_ns - 1_000_000_000
    os.utime(manifest_path, ns=(old, old))
    return job, path, manifest_path


class RecoverChunkManifestTest(unittest.TestCase):
    def test_repair_preserves_snapshot_and_old_manifest_and_is_idempotent(self):
        with tempfile.TemporaryDirectory() as directory:
            job, snapshot, manifest = fixture(directory)
            before_snapshot, before_manifest = snapshot.read_bytes(), manifest.read_bytes()
            proposed = recover_job_manifest(job)
            self.assertEqual(proposed["status"], "RECOVERY_AVAILABLE")
            self.assertEqual(manifest.read_bytes(), before_manifest)
            repaired = recover_job_manifest(job, apply=True)
            self.assertEqual(repaired["status"], "RECOVERED")
            self.assertTrue(repaired["native_retry_safe"])
            self.assertEqual(snapshot.read_bytes(), before_snapshot)
            self.assertEqual(Path(repaired["previous_manifest_backup"]).read_bytes(), before_manifest)
            result = json.loads(manifest.read_text())
            self.assertEqual((result["next_interval"], result["chunks_completed"]), (3, 2))
            self.assertEqual(result["wall_seconds"], 5.)
            self.assertTrue(result["recovery"]["wall_seconds_is_estimated"])
            self.assertEqual(recover_job_manifest(job, apply=True)["status"], "VALID_UNCHANGED")

    def test_rejects_unrelated_job_missing_generation_and_terminal_result(self):
        with tempfile.TemporaryDirectory() as directory:
            job, _, manifest = fixture(directory)
            with self.assertRaisesRegex(ValueError, "different schema/job"):
                recover_job_manifest({**job, "scenario_index": 1}, apply=True)
            previous = json.loads(manifest.read_text())
            previous["chunks_completed"] = 0
            manifest.write_text(json.dumps(previous))
            with self.assertRaisesRegex(ValueError, "immediately newer"):
                recover_job_manifest(job, apply=True)
            (Path(directory) / "result.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "terminal result"):
                recover_job_manifest(job, apply=True)

    def test_corrupt_complete_file_cannot_be_used_to_repair_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            job, snapshot, manifest = fixture(directory)
            original = manifest.read_bytes()
            snapshot.write_bytes(snapshot.read_bytes()[:-15])
            with self.assertRaises((EOFError, ValueError, OSError)):
                recover_job_manifest(job, apply=True)
            self.assertEqual(manifest.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
