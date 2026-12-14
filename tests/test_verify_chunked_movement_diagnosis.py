"""Independent artifact comparison without importing NumPy or a simulator."""
import gzip
import json
from pathlib import Path
import struct
import tempfile
import unittest
import zipfile

from diagnostics.verify_chunked_movement_diagnosis import verify_job_directories


def npy_bytes(values):
    header = repr({"descr": "<f8", "fortran_order": False, "shape": (len(values),)}).encode("ascii")
    header += b" " * ((16 - (10 + len(header) + 1) % 16) % 16) + b"\n"
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header + struct.pack("<" + "d" * len(values), *values)


class IndependentVerifierTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.actual, self.golden = root / "actual", root / "golden"
        for directory in (self.actual, self.golden):
            directory.mkdir()
            (directory / "result.json").write_text(json.dumps({"terminal": True, "reward_sum": 3.0,
                "wall_seconds": 1 if directory == self.actual else 99, "job_directory": str(directory)}), encoding="utf-8")
            self.write_npz(directory)
            with gzip.open(directory / "reward_steps.jsonl.gz", "wt", encoding="utf-8") as handle:
                for index in range(2):
                    handle.write(json.dumps({"movement_interval_index": index, "terminal": index == 1,
                                             "reward_actual": index + 1}) + "\n")

    def write_npz(self, directory, values=(1.0, 2.0)):
        with zipfile.ZipFile(directory / "trajectory.npz", "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("reward.npy", npy_bytes(values))
            archive.writestr("interval.npy", npy_bytes((0.0, 1.0)))

    def test_all_array_and_reward_bytes_match(self):
        result = verify_job_directories(self.actual, self.golden)
        self.assertEqual(result["verification_status"], "PASSED")
        self.assertEqual(len(result["trajectory"]["members"]), 2)
        self.assertEqual(result["reward_records"]["actual"]["records"], 2)

    def test_changed_array_is_detected(self):
        self.write_npz(self.actual, values=(1.0, 2.00000000001))
        result = verify_job_directories(self.actual, self.golden)
        self.assertEqual(result["verification_status"], "FAILED")
        self.assertFalse(result["trajectory"]["members"]["reward.npy"]["equal"])

    def test_changed_reward_is_detected(self):
        with gzip.open(self.actual / "reward_steps.jsonl.gz", "wt", encoding="utf-8") as handle:
            handle.write('{"movement_interval_index":0,"terminal":false,"reward_actual":9}\n')
            handle.write('{"movement_interval_index":1,"terminal":true,"reward_actual":2}\n')
        result = verify_job_directories(self.actual, self.golden)
        self.assertEqual(result["verification_status"], "FAILED")
        self.assertFalse(result["reward_records"]["passed"])

    def test_unfinished_job_remains_pending(self):
        (self.actual / "result.json").unlink()
        result = verify_job_directories(self.actual, self.golden)
        self.assertEqual(result["verification_status"], "PENDING")
        self.assertFalse(result["passed"])

    def test_history_transaction_is_separate_but_numeric_reference_is_exact(self):
        for directory, history in ((self.actual, "new"), (self.golden, "old")):
            path = directory / "result.json"
            row = json.loads(path.read_text(encoding="utf-8"))
            row["reference"] = {"history_transaction_id": history, "lambda_ee": .001,
                                "mu_delay": 2.0, "weights": {"c9": 1.0}}
            path.write_text(json.dumps(row), encoding="utf-8")
        result = verify_job_directories(self.actual, self.golden)
        self.assertTrue(result["passed"])
        self.assertTrue(result["preparation_provenance"]["different"])
        path = self.actual / "result.json"
        original = json.loads(path.read_text(encoding="utf-8"))
        for name, value in (("lambda_ee", .001000000001), ("mu_delay", 3.0), ("weights", {"c9": 2.0})):
            with self.subTest(parameter=name):
                row = {**original, "reference": {**original["reference"], name: value}}
                path.write_text(json.dumps(row), encoding="utf-8")
                self.assertFalse(verify_job_directories(self.actual, self.golden)["passed"])


if __name__ == "__main__":
    unittest.main()
