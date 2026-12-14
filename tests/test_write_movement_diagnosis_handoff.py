import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from diagnostics.write_movement_diagnosis_handoff import build_execution_summary, write_handoff


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def setup_run(path):
    jobs = []
    for index in range(2):
        jobs.append({"job_directory": str(path / "jobs" / f"actor_{index}"), "kind": "policy", "policy_id": "A_ep0050",
                     "group": "A", "checkpoint_episode": 50, "scenario_index": index})
    source = {"job_directory": str(path / "jobs" / "source_A"), "kind": "snapshot_source", "policy_id": "A_ep0200_own_routing",
              "group": "A", "checkpoint_episode": 200, "scenario_index": 0, "snapshot_times": [50, 450]}
    plan = {"policy_jobs": jobs, "source_jobs": [source], "smoothing_seeds": [10, 11]}
    write_json(path / "diagnosis_plan.json", plan)
    write_json(path / "diagnosis_metadata.json", {"execution_status": "FAILED", "smoke": False,
               "chunked_dispatcher": {"execution_status": "FAILED", "parameters": {"native_access_violation_retries": 2},
                                      "native_recoveries": [{"case": "sources:0"}, {"case": "sources:0"}]}})
    write_json(path / "dispatcher_failure.json", {"error": "native 0xC0000005", "phase": "sources", "case": "sources:0"})
    write_json(path / "dispatcher_progress.json", {"elapsed_seconds": 218.875})

    def result(job):
        return {**job, "terminal": True, "gamma": 1, "scenario_id": "scene0",
                "job_fingerprint": hashlib.sha256(json.dumps(job, sort_keys=True).encode()).hexdigest(),
                "complete_ee_mbit_per_j": 987.654321}

    write_json(Path(jobs[0]["job_directory"]) / "result.json", result(jobs[0]))
    source_result = result(source)
    source_result["snapshots"] = [{"snapshot_id": f"A_s000_t{time:04d}", "snapshot_path": f"snapshot_{time}", "actual_time_seconds": time,
                                   "candidates": [{"candidate_id": cid} for cid in ("actor", "random_1", "random_2", "random_3", "random_4")]}
                                  for time in (50, 450)]
    write_json(Path(source["job_directory"]) / "result.json", source_result)
    return plan


class WriteHandoffTest(unittest.TestCase):
    def test_exact_phase_counts_keep_unmaterialized_and_missing_jobs_distinct(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            setup_run(path)
            summary = build_execution_summary(path)
            self.assertEqual(summary["phases"]["policy"]["committed_valid_jobs"], 1)
            self.assertEqual(summary["phases"]["sources"]["committed_valid_jobs"], 1)
            self.assertEqual(summary["phases"]["candidates"]["full_design_jobs"], 10)
            self.assertEqual(summary["phases"]["candidates"]["instantiated_jobs"], 10)
            self.assertEqual(summary["phases"]["sensitivity"]["full_design_jobs"], 10)
            self.assertEqual(summary["requested_snapshot_count"], 2)
            self.assertFalse(summary["formal_comparison_complete"])
            self.assertEqual(summary["dispatcher"]["native_recovery_records"], 2)
            self.assertEqual(summary["dispatcher"]["native_recovery_limit_per_case"], 2)
            self.assertNotIn("987.654321", json.dumps(summary))

    def test_wrong_fingerprint_and_nonterminal_are_never_complete(self):
        for change in ({"job_fingerprint": "wrong"}, {"terminal": False}):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as directory:
                path = Path(directory)
                plan = setup_run(path)
                result_path = Path(plan["policy_jobs"][0]["job_directory"]) / "result.json"
                result = json.loads(result_path.read_text())
                result.update(change)
                write_json(result_path, result)
                summary = build_execution_summary(path)
                self.assertEqual(summary["phases"]["policy"]["committed_valid_jobs"], 0)
                self.assertEqual(len(summary["phases"]["policy"]["invalid_committed_results"]), 1)

    def test_incomplete_source_cannot_shrink_full_candidate_requirement(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            plan = setup_run(path)
            (Path(plan["source_jobs"][0]["job_directory"]) / "result.json").unlink()
            summary = build_execution_summary(path)
            self.assertEqual(summary["phases"]["candidates"]["full_design_jobs"], 10)
            self.assertEqual(summary["phases"]["candidates"]["instantiated_jobs"], 0)
            self.assertEqual(summary["phases"]["candidates"]["uninstantiated_jobs"], 10)

    def test_writer_records_engineering_scope_without_outcomes_or_raw_mutation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            setup_run(path)
            write_json(path / "isolation.json", {"status": "FAILED", "observer_record": {
                "exit_code": 1, "last_completed_movement_steps": 350, "last_completed_wall_seconds": 86.031,
                "root_cause": "UNCONFIRMED", "trace": "trace.txt"}})
            (path / "trace.txt").write_text("Windows fatal exception: access violation")
            write_json(path / "chunk_equivalence_policy_00000.json", {"passed": True, "verification_status": "PASSED",
                       "reward_records": {"actual": {"records": 500, "first_interval": 0, "last_interval": 499, "terminal_count": 1}, "decompressed_content": {"equal": True}},
                       "trajectory": {"passed": True}})
            smoke = path / "smoke"
            write_json(smoke / "diagnosis_metadata.json", {"smoke": True, "episode_seconds": 12, "execution_status": "COMPLETED"})
            hashes = {str(file): hashlib.sha256(file.read_bytes()).hexdigest() for file in path.rglob("*.json")}
            summary = write_handoff(path, smoke_dir=smoke, execution_evidence=[path / "isolation.json"])
            report = (path / "execution_report_zh_TW.md").read_text(encoding="utf-8")
            self.assertIn("主要原因：尚無法判斷", report)
            self.assertIn("不能排除診斷程式的影響", report)
            self.assertIn("horizon=12秒", report)
            self.assertIn("350", report)
            self.assertNotIn("987.654321", report)
            self.assertTrue(summary["golden_equivalence"]["passed"])
            self.assertTrue(summary["additional_execution_evidence"][0]["trace_sha256"])
            self.assertTrue(all(hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest for name, digest in hashes.items()))
            self.assertFalse((path / "figures").exists())


if __name__ == "__main__":
    unittest.main()
