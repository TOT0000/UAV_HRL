"""Dispatcher contracts with mocked children; no ML imports or simulation."""
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from diagnostics.execute_chunked_movement_diagnosis import (
    CHILD_TIMEOUT_SECONDS, ChunkDispatcher, compare_golden, job_fingerprint,
    load_jobs, main, parse_last_json, read_json, write_json,
)


class DispatcherTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.output = Path(temporary.name)
        self.hashes = {"sim.py": "frozen"}
        write_json(self.output / "diagnosis_metadata.json", {
            "source_code_sha256": self.hashes, "checkpoint_sha256_before": {},
            "execution_status": "PREPARED", "untouched": {"parameter": 9}})
        self.fingerprint = hashlib.sha256(json.dumps(self.hashes, sort_keys=True).encode()).hexdigest()
        self.job = self.make_job(0)
        write_json(self.output / "diagnosis_plan.json", {"policy_jobs": [self.job], "source_jobs": [], "smoke": False})
        output_patch = patch("builtins.print")
        output_patch.start()
        self.addCleanup(output_patch.stop)

    def make_job(self, index):
        return {"job_directory": str(self.output / "jobs" / str(index)), "episode_seconds": 500,
                "simulation_code_fingerprint": self.fingerprint}

    def save_result(self, job=None, **fields):
        job = self.job if job is None else job
        path = Path(job["job_directory"])
        path.mkdir(parents=True, exist_ok=True)
        row = {"terminal": True, "job_fingerprint": job_fingerprint(job), "energy_j": 123.0, **fields}
        write_json(path / "result.json", row)
        return row

    def dispatcher(self, runner, **options):
        return ChunkDispatcher(self.output, subprocess_runner=runner, heartbeat_seconds=3600, **options)

    def test_parse_last_json_tolerates_logs(self):
        self.assertEqual(parse_last_json('log\n{"status":"CHUNK_PAUSED"}\n'), {"status": "CHUNK_PAUSED"})
        self.assertEqual(parse_last_json(b'log\n{"status":"COMPLETED"}\n'), {"status": "COMPLETED"})
        with self.assertRaises(ValueError):
            parse_last_json("no object")

    def test_pause_requeues_same_case_and_commits_once(self):
        calls = []

        def child(command, **options):
            calls.append((command, options))
            if len(calls) == 1:
                return subprocess.CompletedProcess(command, 0, 'log\n{"status":"CHUNK_PAUSED","next_interval":100}', "")
            self.save_result()
            return subprocess.CompletedProcess(command, 0, '{"status":"COMPLETED"}', "")

        dispatcher = self.dispatcher(child)
        dispatcher._phase_state("policy", 1)
        self.assertTrue(dispatcher.run_case("policy", 0, self.job)["terminal"])
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0][0], calls[1][0])
        self.assertEqual(calls[0][0][:3], [sys.executable, "-X", "utf8"])
        self.assertEqual(calls[0][1]["timeout"], CHILD_TIMEOUT_SECONDS)
        self.assertEqual(calls[0][1]["env"]["CUDA_VISIBLE_DEVICES"], "-1")
        self.assertEqual(calls[0][1]["env"]["PYTHONFAULTHANDLER"], "1")
        self.assertIn("creationflags", calls[0][1])
        self.assertEqual(dispatcher.state["completed_jobs"], 1)
        self.assertEqual(dispatcher.state["chunks_paused"], 1)
        self.assertEqual(len(list((self.output / "chunk_logs").glob("*.stdout.log"))), 2)
        self.assertEqual(len(list((self.output / "chunk_logs").glob("*.stderr.log"))), 2)

    def test_valid_cache_skips_child_and_invalid_cache_fails(self):
        self.save_result()
        dispatcher = self.dispatcher(lambda *a, **k: self.fail("cached child launched"))
        dispatcher._phase_state("policy", 1)
        dispatcher.run_case("policy", 0, self.job)
        self.assertEqual(dispatcher.state["cached_jobs"], 1)
        self.save_result(job_fingerprint="wrong")
        dispatcher = self.dispatcher(lambda *a, **k: self.fail("invalid cache child launched"))
        dispatcher._phase_state("policy", 1)
        with self.assertRaisesRegex(ValueError, "cached job configuration differs"):
            dispatcher.run_case("policy", 0, self.job)
        self.assertTrue(dispatcher.stop.is_set())

    def test_nonzero_exit_stops_new_jobs_and_retains_streams(self):
        calls = []

        def child(command, **options):
            calls.append(command)
            return subprocess.CompletedProcess(command, 7, "partial stdout", "bad stderr")

        dispatcher = self.dispatcher(child, workers=1)
        with self.assertRaisesRegex(RuntimeError, "exited 7"):
            dispatcher.run_phase("policy", [self.job, self.make_job(1), self.make_job(2)])
        self.assertEqual(len(calls), 1)
        self.assertEqual(dispatcher.state["completed_jobs"], 0)
        self.assertEqual(next((self.output / "chunk_logs").glob("*.stderr.log")).read_text(), "bad stderr")

    def test_timeout_saves_partial_output(self):
        def child(command, **options):
            raise subprocess.TimeoutExpired(command, options["timeout"], output=b"partial", stderr=b"timed out")

        dispatcher = self.dispatcher(child)
        dispatcher._phase_state("policy", 1)
        with self.assertRaisesRegex(RuntimeError, "exceeded"):
            dispatcher.run_case("policy", 0, self.job)
        self.assertEqual(read_json(next((self.output / "chunk_logs").glob("*.exit.json")))["status"], "TIMEOUT")
        self.assertEqual(next((self.output / "chunk_logs").glob("*.stdout.log")).read_text(), "partial")

    def test_false_completion_and_nonadvancing_pause_fail(self):
        for status, message in (({"status": "COMPLETED"}, "without a committed terminal result"),
                                ({"status": "CHUNK_PAUSED", "next_interval": 100}, "no valid nonterminal progress")):
            with self.subTest(status=status):
                directory = Path(self.job["job_directory"])
                directory.mkdir(parents=True, exist_ok=True)
                write_json(directory / "chunk_resume.json", {"next_interval": 100})
                dispatcher = self.dispatcher(lambda command, **kw: subprocess.CompletedProcess(command, 0, json.dumps(status), ""))
                dispatcher._phase_state("policy", 1)
                with self.assertRaisesRegex(ValueError, message):
                    dispatcher.run_case("policy", 0, self.job)
                self.assertEqual(dispatcher.state["completed_jobs"], 0)

    def test_failure_metadata_preserves_sources_and_parameters(self):
        dispatcher = self.dispatcher(lambda command, **kw: subprocess.CompletedProcess(command, 1, "", "error"), phases=("policy",))
        with patch("diagnostics.execute_chunked_movement_diagnosis.validate_frozen_inputs"):
            self.assertEqual(dispatcher.run(), 1)
        metadata = read_json(self.output / "diagnosis_metadata.json")
        self.assertEqual(metadata["execution_status"], "FAILED")
        self.assertEqual(metadata["source_code_sha256"], self.hashes)
        self.assertEqual(metadata["untouched"], {"parameter": 9})
        self.assertTrue((self.output / "dispatcher_failure.json").exists())

    def test_partial_success_does_not_claim_formal_completion(self):
        self.save_result()
        dispatcher = self.dispatcher(lambda *a, **k: self.fail("cached"), phases=("policy",))
        with patch("diagnostics.execute_chunked_movement_diagnosis.validate_frozen_inputs"):
            self.assertEqual(dispatcher.run(), 0)
        metadata = read_json(self.output / "diagnosis_metadata.json")
        self.assertEqual(metadata["execution_status"], "PARTIAL_PHASE_COMPLETE")
        self.assertEqual(metadata["chunked_dispatcher"]["execution_status"], "COMPLETED")

    def test_dynamic_plans_and_duplicate_case_rejection(self):
        write_json(self.output / "candidate_plan.json", [self.job, self.make_job(1), self.make_job(2)])
        self.assertEqual(len(load_jobs(self.output, "candidates")), 3)
        dispatcher = self.dispatcher(lambda *a, **k: self.fail("duplicate plan"))
        with self.assertRaisesRegex(ValueError, "more than once"):
            dispatcher.run_phase("policy", [self.job, self.job])

    def test_optional_golden_checks_metrics_not_runtime(self):
        actual = {"energy_j": 12.0, "terminal": True, "trajectory_path": "new", "wall_seconds": 2.0}
        golden = {"energy_j": 12.0, "terminal": True, "trajectory_path": "old", "wall_seconds": 90.0}
        self.assertTrue(compare_golden(actual, golden)["passed"])
        with self.assertRaisesRegex(AssertionError, "measurement differs"):
            compare_golden({**actual, "energy_j": 13.0}, golden)

    def test_golden_history_provenance_differs_but_numeric_reference_must_match(self):
        actual = {"reference": {"history_transaction_id": "new", "lambda_ee": .001,
                                  "mu_delay": 2.0, "weights": {"c9": 1.0}}}
        golden = {"reference": {**actual["reference"], "history_transaction_id": "old"}}
        result = compare_golden(actual, golden)
        self.assertTrue(result["passed"])
        self.assertEqual(result["provenance_differences"][0]["field"], "reference.history_transaction_id")
        for name, value in (("lambda_ee", .002), ("mu_delay", 3.0), ("weights", {"c9": 2.0})):
            with self.subTest(parameter=name), self.assertRaises(AssertionError):
                compare_golden({"reference": {**actual["reference"], name: value}}, golden)

    def test_full_pipeline_order_uses_dynamic_counts_and_finalizer_gate(self):
        policies = [self.job, self.make_job(1)]
        source = self.make_job(2)
        candidate = self.make_job(3)
        sensitivity = self.make_job(4)
        write_json(self.output / "diagnosis_plan.json", {"policy_jobs": policies, "source_jobs": [source], "smoke": False})
        events = []

        def child(command, **options):
            script = Path(command[3]).name
            if script == "chunked_movement_diagnosis.py":
                phase = command[command.index("--phase") + 1]
                index = int(command[command.index("--job-index") + 1])
                events.append(f"{phase}:{index}")
                self.save_result(load_jobs(self.output, phase)[index])
                return subprocess.CompletedProcess(command, 0, '{"status":"COMPLETED"}', "")
            if script == "complete_movement_diagnosis_report.py":
                events.append("report")
            else:
                phase = command[command.index("--phase") + 1]
                events.append(phase)
                if phase == "build-candidates":
                    write_json(self.output / "candidate_plan.json", [candidate])
                    write_json(self.output / "sensitivity_plan.json", [sensitivity])
                if phase == "finalize":
                    metadata = read_json(self.output / "diagnosis_metadata.json")
                    metadata.update(execution_status="COMPLETED", checkpoint_sha256_after={}, verification={
                        "no_training_updates": True, "reward_reconciled": True, "snapshot_replay": True})
                    write_json(self.output / "diagnosis_metadata.json", metadata)
            return subprocess.CompletedProcess(command, 0, "{}", "")

        dispatcher = self.dispatcher(child, workers=8)
        with patch("diagnostics.execute_chunked_movement_diagnosis.validate_frozen_inputs"):
            self.assertEqual(dispatcher.run(), 0)
        self.assertEqual(events, ["policy:0", "sources:0", "build-candidates", "policy:1", "candidates:0", "sensitivity:0", "finalize", "report"])
        self.assertEqual(dispatcher.state["completed_jobs"], 5)
        self.assertEqual(read_json(self.output / "diagnosis_metadata.json")["execution_status"], "COMPLETED")

    def test_only_native_av_retries_after_safe_recovery_gate(self):
        calls = []

        def child(command, **options):
            calls.append(command)
            if len(calls) == 1:
                return subprocess.CompletedProcess(command, 3221225477, "", "native stack")
            if Path(command[3]).name == "recover_chunk_manifest.py":
                directory = Path(self.job["job_directory"])
                directory.mkdir(parents=True, exist_ok=True)
                write_json(directory / "chunk_resume.json", {"next_interval": 100})
                return subprocess.CompletedProcess(command, 0, json.dumps({
                    "status": "RECOVERED", "native_retry_safe": True, "snapshot_valid": True,
                    "runtime_modified": False, "job_fingerprint": job_fingerprint(self.job), "next_interval": 100}), "")
            self.save_result()
            return subprocess.CompletedProcess(command, 0, '{"status":"COMPLETED"}', "")

        dispatcher = self.dispatcher(child)
        dispatcher._phase_state("policy", 1)
        self.assertTrue(dispatcher.run_case("policy", 0, self.job)["terminal"])
        self.assertEqual(len(calls), 3)
        self.assertEqual(dispatcher.state["native_recoveries"][0]["status"], "VALIDATED_RETRY")
        self.assertFalse(dispatcher.state["native_recoveries"][0]["native_cause_fixed"])
        self.assertEqual(next((self.output / "chunk_logs").glob("policy_00000_000001.stderr.log")).read_text(), "native stack")

    def test_unsafe_native_recovery_never_restarts_simulator(self):
        calls = []

        def child(command, **options):
            calls.append(command)
            if len(calls) == 1:
                return subprocess.CompletedProcess(command, -1073741819, "", "native stack")
            return subprocess.CompletedProcess(command, 0, '{"status":"RECOVERED","native_retry_safe":false}', "")

        dispatcher = self.dispatcher(child)
        dispatcher._phase_state("policy", 1)
        with self.assertRaisesRegex(RuntimeError, "did not validate"):
            dispatcher.run_case("policy", 0, self.job)
        self.assertEqual(len(calls), 2)
        self.assertTrue(dispatcher.stop.is_set())
        self.assertEqual(dispatcher.state["native_recoveries"][0]["status"], "RECOVERY_FAILED")

    def test_native_retry_budget_persists_across_dispatcher_restarts(self):
        metadata = read_json(self.output / "diagnosis_metadata.json")
        metadata["chunked_dispatcher"] = {"native_recoveries": [{"case": "policy:0", "attempt": 1},
                                                                    {"case": "policy:0", "attempt": 2}]}
        write_json(self.output / "diagnosis_metadata.json", metadata)
        calls = []

        def child(command, **options):
            calls.append(command)
            return subprocess.CompletedProcess(command, 3221225477, "", "native stack")

        dispatcher = self.dispatcher(child, native_access_violation_retries=2)
        dispatcher._phase_state("policy", 1)
        with self.assertRaisesRegex(RuntimeError, "native access violation"):
            dispatcher.run_case("policy", 0, self.job)
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(dispatcher.state["native_recoveries"]), 2)

    def test_cli_passes_child_timeout_and_rejects_invalid_budget(self):
        with patch("diagnostics.execute_chunked_movement_diagnosis.ChunkDispatcher") as dispatcher:
            dispatcher.return_value.run.return_value = 0
            self.assertEqual(main([str(self.output), "--workers", "16", "--chunk-size", "200",
                                   "--max-chunk-wall-seconds", "50", "--child-timeout-seconds", "110"]), 0)
            self.assertEqual(dispatcher.call_args.kwargs["child_timeout"], 110.0)
            self.assertEqual(dispatcher.call_args.kwargs["max_chunk_wall_seconds"], 50.0)
        for timeout in ("nan", "inf", "0", "49", "50"):
            with self.subTest(timeout=timeout), patch("sys.stderr", new=io.StringIO()), self.assertRaises(SystemExit) as error:
                main([str(self.output), "--max-chunk-wall-seconds", "50", "--child-timeout-seconds", timeout])
            self.assertEqual(error.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
