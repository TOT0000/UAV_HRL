import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from diagnostics.reproduce_movement_crash import (
    SnapshotOperationGuard, make_controller_classes, patch_metadata_reference, write_json, write_progress_mirror,
)


class SnapshotDouble:
    @classmethod
    def capture(cls, value, *, source):
        return cls()

    @classmethod
    def load(cls, path):
        return cls()

    def save(self, path, compress=False):
        return str(path)

    def fork(self):
        return {"isolated": True}


class MovementCrashReproductionTest(unittest.TestCase):
    def test_transient_windows_reader_lock_is_retried_without_changing_value(self):
        original = Path.replace
        calls = []
        def occasionally_busy(path, target):
            calls.append(str(target))
            if len(calls) < 3:
                raise PermissionError("reader does not permit delete sharing")
            return original(path, target)
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "progress.json"
            with patch.object(Path, "replace", occasionally_busy), patch("diagnostics.reproduce_movement_crash.time.sleep"):
                write_json(target, {"completed_movement_steps": 377})
            self.assertEqual(len(calls), 3)
            self.assertEqual(json.loads(target.read_text())["completed_movement_steps"], 377)

    def test_busy_progress_mirror_cannot_abort_physics_after_journal_flush(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            journal = root / "progress.jsonl"
            journal.write_text('{"completed_movement_steps":377}\n')
            before = journal.read_bytes()
            with patch("diagnostics.reproduce_movement_crash.write_json", side_effect=PermissionError("reader lock")):
                self.assertFalse(write_progress_mirror(root / "progress.json", {"completed_movement_steps": 377}, root / "warnings.jsonl"))
            self.assertEqual(journal.read_bytes(), before)
            self.assertEqual(json.loads((root / "warnings.jsonl").read_text())["completed_movement_steps"], 377)

    def test_native_and_record_reject_actual_snapshot_operations(self):
        original = vars(SnapshotDouble)["capture"]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "operations.json"
            with SnapshotOperationGuard(SnapshotDouble, set(), path) as guard:
                for name in ("capture", "load", "save", "fork"):
                    with self.assertRaisesRegex(AssertionError, "truly disabled"):
                        if name == "capture":
                            SnapshotDouble.capture({}, source={})
                        elif name == "load":
                            SnapshotDouble.load("unused")
                        elif name == "save":
                            SnapshotDouble().save("unused")
                        else:
                            SnapshotDouble().fork()
                self.assertEqual(guard.counts, dict(capture=1, load=1, save=1, fork=1))
            self.assertIs(vars(SnapshotDouble)["capture"], original)
            self.assertEqual(json.loads(path.read_text())["allowed_operations"], [])

    def test_storage_and_branch_operation_permissions_are_independent(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "operations.json"
            with SnapshotOperationGuard(SnapshotDouble, {"capture", "save"}, path) as guard:
                snapshot = SnapshotDouble.capture({}, source={})
                snapshot.save("unused", compress=True)
                with self.assertRaises(AssertionError):
                    snapshot.fork()
                self.assertEqual(guard.counts["load"], 0)
            with SnapshotOperationGuard(SnapshotDouble, {"load", "fork"}, path) as guard:
                self.assertEqual(SnapshotDouble.load("unused").fork(), {"isolated": True})
                with self.assertRaises(AssertionError):
                    SnapshotDouble.capture({}, source={})
                self.assertEqual(guard.counts["save"], 0)

    def test_fixture_patches_only_runtime_scalars_without_changing_original(self):
        metadata = {"experiment": {
            "dinkelbach_state": {"current_dinkelbach_lambda": .4, "dinkelbach_update_count": 4},
            "td3_delay_cost_state": {"current_mu_delay": .8, "update_count": 200},
            "formal_config": {"reward_weight": 1, "initial_lambda_cost": 0}},
            "training_provenance": {"constraint": {"lambda_cost": .8}}}
        before = json.dumps(metadata, sort_keys=True)
        changed, differences = patch_metadata_reference(metadata, {"lambda_ee": .3, "mu_delay": .7, "lambda_cost": .7})
        self.assertEqual(json.dumps(metadata, sort_keys=True), before)
        self.assertEqual(len(differences), 3)
        self.assertEqual(changed["experiment"]["formal_config"], metadata["experiment"]["formal_config"])
        self.assertEqual(changed["experiment"]["td3_delay_cost_state"]["update_count"], 200)

    def test_record_controller_does_not_delegate_to_snapshot_implementations(self):
        class Base:
            def __init__(self, job):
                self.job = job

            def observe_boundary(self, context):
                raise AssertionError("snapshot boundary implementation was called")

            def restore_runtime(self, context):
                raise AssertionError("snapshot restoration implementation was called")
        record, storage, branch = make_controller_classes(Base, SnapshotDouble, (), None, None)
        controller = record({})
        self.assertIsNone(controller.observe_boundary({}))
        self.assertIsNone(controller.restore_runtime({}))
        with self.assertRaisesRegex(ValueError, "cannot be configured"):
            record({"snapshot_times": [50]})
        with self.assertRaisesRegex(ValueError, "cannot be configured"):
            record({"snapshot_path": "unused"})


if __name__ == "__main__":
    unittest.main()
