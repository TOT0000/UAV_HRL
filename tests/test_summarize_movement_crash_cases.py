import io
import json
from pathlib import Path
import struct
import tempfile
import unittest
import zipfile

from diagnostics.summarize_movement_crash_cases import classify_case, compare_cases


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def npy(rows):
    header = (repr({"descr": "<f8", "fortran_order": False, "shape": (len(rows),)}) + "\n").encode("ascii")
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header + struct.pack("<" + "d" * len(rows), *rows)


class MovementCrashCaseSummaryTest(unittest.TestCase):
    def make_case(self, directory, exit_code, *, first_chance=True, terminal=True):
        save_json(directory / "case.json", {"mode": "native", "status": "RUNNING", "argv": [],
                  "feature_switches": {"snapshot_capture": False, "snapshot_load": False}})
        save_json(directory / "outer_evidence/process_result.json", {"unsigned_exit_code": exit_code})
        (directory / "outer_evidence/debug_events.jsonl").write_text(json.dumps({
            "event_code": 1, "exception": {"code": 0xC0000005, "first_chance": first_chance}}) + "\n")
        if terminal:
            save_json(directory / "result.json", {"status": "COMPLETED", "terminal": True,
                      "original_horizon_seconds": 500, "last_completed_movement_interval": 499,
                      "evaluation_invariants": {"no_updates": True}})

    def test_fatal_exit_overrides_stale_running_and_fake_terminal(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            self.make_case(directory, 0xC0000005, first_chance=False)
            row = classify_case(directory)
            self.assertEqual(row["status"], "NATIVE_ACCESS_VIOLATION")
            self.assertFalse(row["verified_500_second_terminal"])
            self.assertEqual(row["second_chance_av_count"], 1)

    def test_handled_first_chance_does_not_turn_success_into_fatal(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            self.make_case(directory, 0)
            row = classify_case(directory)
            self.assertEqual(row["status"], "COMPLETED_WITH_HANDLED_AV")
            self.assertTrue(row["verified_500_second_terminal"])
            self.assertEqual(row["second_chance_av_count"], 0)

    def test_enabled_but_not_reached_is_not_operation_coverage(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            self.make_case(directory, 0xC0000005, terminal=False)
            save_json(directory / "case.json", {"mode": "snapshot", "feature_switches": {"snapshot_capture": True}})
            save_json(directory / "snapshot_operations.json", {"calls": {"capture": 0, "save": 0, "load": 0, "fork": 0}})
            self.assertEqual(classify_case(directory)["feature_coverage"]["capture"], "ENABLED_BUT_NOT_REACHED")

    def test_exit_zero_without_terminal_and_invariants_is_not_completion(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            self.make_case(directory, 0, terminal=False)
            self.assertFalse(classify_case(directory)["verified_500_second_terminal"])

    def test_exact_branch_tail_and_reward_change_are_detected_without_numpy(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            reference, actual = root / "source", root / "branch"
            fields = ("total_all_useful_bits", "total_timely_useful_bits", "total_late_useful_bits", "total_mobility_energy_j",
                      "energy_efficiency_mbit_per_j", "system_eligible_packets", "system_violated_packets", "system_violation_probability")
            for directory, start, values in ((reference, 0, list(map(float, range(500)))), (actual, 150, list(map(float, range(150, 500))))):
                save_json(directory / "result.json", {"terminal": True, "original_horizon_seconds": 500, "last_completed_movement_interval": 499, "start_interval": start,
                          "episode": {key: index + 1 for index, key in enumerate(fields)}, "reference": {"lambda": .1},
                          "prefix_complete_mbits": float(start), "prefix_energy_j": float(2 * start), "prefix_reward": -float(start),
                          "tail_complete_mbits": float(500 - start), "tail_energy_j": float(2 * (500 - start)), "tail_reward": -float(500 - start),
                          "fixture": {"tensor_hashes": {"actor": "immutable"}}})
                with zipfile.ZipFile(directory / "trajectory.npz", "w") as handle:
                    handle.writestr("state.npy", npy(values))
                (directory / "reward_steps.jsonl").write_text("".join(json.dumps({"step": i, "B_Mbit": 1., "E_move_J": 2., "final_training_reward": -1.}) + "\n" for i in range(start, 500)))
            self.assertTrue(compare_cases(reference, actual)["passed"])
            (actual / "reward_steps.jsonl").write_text('{"changed":1}\n')
            self.assertFalse(compare_cases(reference, actual)["passed"])


if __name__ == "__main__":
    unittest.main()
