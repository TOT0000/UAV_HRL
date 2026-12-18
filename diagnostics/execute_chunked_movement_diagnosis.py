"""Dispatch frozen diagnostic jobs through short, fresh Python processes.

The parent deliberately uses only the standard library.  The frozen simulator,
Torch, snapshot loading, and all numerical verification stay in child commands.
An existing prepared output directory is required; no training is started.
"""
from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import traceback


REPO = Path(__file__).resolve().parents[1]
SCHEMA = "movement-diagnosis-chunk-dispatcher-v1"
PHASES = ("sources", "build-candidates", "policy", "candidates", "sensitivity", "finalize", "report")
CHUNK_PHASES = ("sources", "policy", "candidates", "sensitivity")
CHILD_TIMEOUT_SECONDS = 45.0
HEARTBEAT_SECONDS = 10.0
NATIVE_ACCESS_VIOLATION = 0xC0000005


class NativeChildFailure(RuntimeError):
    def __init__(self, label, returncode, log_prefix):
        self.returncode = returncode
        self.log_prefix = str(log_prefix)
        super().__init__(f"child native access violation 0xC0000005 ({returncode}): {label}; logs: {log_prefix}")


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def job_fingerprint(job):
    return hashlib.sha256(json.dumps(job, sort_keys=True).encode()).hexdigest()


def parse_last_json(stdout):
    """Read the last complete JSON line, tolerating earlier import/log output."""
    if isinstance(stdout, bytes):
        stdout = stdout.decode("utf-8", errors="replace")
    for line in reversed((stdout or "").splitlines()):
        try:
            value = json.loads(line)
        except (ValueError, TypeError):
            continue
        if isinstance(value, dict):
            return value
    raise ValueError("child stdout has no JSON object status line")


def load_jobs(output, phase):
    output = Path(output)
    if phase in ("policy", "sources"):
        plan = read_json(output / "diagnosis_plan.json")
        jobs = plan["policy_jobs" if phase == "policy" else "source_jobs"]
    else:
        filename = "candidate_plan.json" if phase == "candidates" else "sensitivity_plan.json"
        jobs = read_json(output / filename)
        if isinstance(jobs, dict):
            jobs = jobs["jobs"]
    if not isinstance(jobs, list) or any(not isinstance(job, dict) for job in jobs):
        raise ValueError(f"invalid {phase} job plan")
    return jobs


def validate_frozen_inputs(output, repo=REPO):
    """Use the runner's frozen identities without importing its ML modules."""
    metadata = read_json(Path(output) / "diagnosis_metadata.json")
    expected = metadata["source_code_sha256"]
    paths = list(Path(repo).glob("*.py"))
    chunk_driver = Path(repo) / "diagnostics/chunked_movement_diagnosis.py"
    if chunk_driver.exists():
        paths.append(chunk_driver)
    actual = {str(path.relative_to(repo)): file_sha256(path) for path in sorted(paths)}
    if actual != expected:
        raise RuntimeError("diagnostic source code changed; prepare a new frozen output directory")
    for path, digest in metadata["checkpoint_sha256_before"].items():
        if file_sha256(path) != digest:
            raise RuntimeError(f"frozen checkpoint changed: {path}")
    return metadata


def cached_result(job):
    path = Path(job["job_directory"]) / "result.json"
    if not path.exists():
        return None
    row = read_json(path)
    if row.get("job_fingerprint") != job_fingerprint(job):
        raise ValueError(f"cached job configuration differs: {path.parent}")
    if row.get("terminal") is not True:
        raise ValueError(f"cached result is not a true terminal result: {path}")
    return row


def compare_golden(actual, golden, *, absolute_tolerance=1e-8):
    """Compare golden result measurements, excluding execution/path provenance.

    This is a result-metric gate, not an assertion of byte-identical trajectories.
    Full trajectory replay and frozen-state checks remain the finalizer's job.
    A small JSON measurement subset is also accepted as the golden input.
    """
    ignored = {"job_directory", "job_fingerprint", "wall_seconds", "chunks_completed",
               "chunk_completed", "execution_mode", "chunk_size", "max_chunk_wall_seconds",
               "chunk_resume_retained"}
    checked = []
    provenance_differences = []

    def visit(value, expected, key):
        if isinstance(expected, dict):
            if not isinstance(value, dict):
                raise AssertionError(f"golden type differs at {key}")
            for name, item in expected.items():
                if key == "result.reference" and name == "history_transaction_id":
                    if value.get(name) != item:
                        provenance_differences.append({"field": "reference.history_transaction_id",
                                                       "actual": value.get(name), "golden": item})
                    continue
                if name in ignored or name.endswith("_path"):
                    continue
                if name not in value:
                    raise AssertionError(f"golden field is missing: {key}.{name}")
                visit(value[name], item, f"{key}.{name}")
        elif isinstance(expected, list):
            if not isinstance(value, list) or len(value) != len(expected):
                raise AssertionError(f"golden list differs at {key}")
            for index, item in enumerate(expected):
                visit(value[index], item, f"{key}[{index}]")
        elif isinstance(expected, (int, float)) and not isinstance(expected, bool):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isclose(
                    value, expected, rel_tol=0.0, abs_tol=absolute_tolerance):
                raise AssertionError(f"golden measurement differs at {key}: {value!r} != {expected!r}")
            checked.append(key)
        elif value != expected:
            raise AssertionError(f"golden value differs at {key}: {value!r} != {expected!r}")
        else:
            checked.append(key)

    visit(actual, golden, "result")
    if not checked:
        raise ValueError("golden input contains no comparable measurement fields")
    return {"passed": True, "checked_fields": len(checked), "absolute_tolerance": absolute_tolerance,
            "excluded_provenance_fields": ["reference.history_transaction_id"],
            "provenance_differences": provenance_differences,
            "scope": "result measurements; finalizer separately verifies trajectory replay"}


class ChunkDispatcher:
    def __init__(self, output, *, workers=4, chunk_size=100, max_chunk_wall_seconds=5.0,
                 phases=PHASES, golden_result=None, subprocess_runner=None,
                 heartbeat_seconds=HEARTBEAT_SECONDS, child_timeout=CHILD_TIMEOUT_SECONDS,
                 native_access_violation_retries=2):
        self.output = Path(output).resolve()
        self.workers = workers
        self.chunk_size = chunk_size
        self.max_chunk_wall_seconds = max_chunk_wall_seconds
        self.phases = tuple(phases)
        self.golden_result = None if golden_result is None else Path(golden_result).resolve()
        self.subprocess_runner = subprocess.run if subprocess_runner is None else subprocess_runner
        self.heartbeat_seconds = heartbeat_seconds
        self.child_timeout = child_timeout
        self.native_access_violation_retries = native_access_violation_retries
        self.stop = threading.Event()
        self.heartbeat_stop = threading.Event()
        self.lock = threading.RLock()
        self.started = time.monotonic()
        self.done_cases = set()
        metadata_path = self.output / "diagnosis_metadata.json"
        prior_recoveries = read_json(metadata_path).get("chunked_dispatcher", {}).get("native_recoveries", []) if metadata_path.exists() else []
        self.state = {"schema": SCHEMA, "execution_status": "RUNNING", "started_at": utc_now(),
                      "output_directory": str(self.output), "phase": "starting", "phases": {},
                      "active_cases": {}, "completed_jobs": 0, "cached_jobs": 0,
                      "chunks_launched": 0, "chunks_paused": 0, "native_recoveries": list(prior_recoveries)}
        self.log_directory = self.output / "chunk_logs"
        self.log_directory.mkdir(parents=True, exist_ok=True)

    def emit(self, event, **fields):
        with self.lock:
            self.state["updated_at"] = utc_now()
            self.state["elapsed_seconds"] = time.monotonic() - self.started
            write_json(self.output / "dispatcher_progress.json", self.state)
            message = {"event": event, **self.state, **fields}
            line = json.dumps(message, ensure_ascii=False, allow_nan=False)
            with (self.output / "dispatcher_events.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
            print(line, flush=True)

    def heartbeat(self):
        while not self.heartbeat_stop.wait(self.heartbeat_seconds):
            try:
                self.emit("heartbeat")
            except BaseException as error:
                self.stop.set()
                with self.lock:
                    self.state["heartbeat_failure"] = {"type": type(error).__name__, "error": str(error)}
                return

    def update_metadata(self, status, **fields):
        # Reread so that short runner commands can add their own verification.
        with self.lock:
            path = self.output / "diagnosis_metadata.json"
            metadata = read_json(path)
            previous = metadata.get("chunked_dispatcher", {})
            metadata["execution_status"] = status
            metadata["chunked_dispatcher"] = {
                **previous, "schema": SCHEMA, "execution_status": self.state["execution_status"],
                "source_path": str(Path(__file__).resolve()), "source_sha256": file_sha256(__file__),
                "parameters": {"workers": self.workers, "chunk_size": self.chunk_size,
                               "max_chunk_wall_seconds": self.max_chunk_wall_seconds,
                               "child_timeout_seconds": self.child_timeout,
                               "native_access_violation_retries": self.native_access_violation_retries,
                               "heartbeat_seconds": self.heartbeat_seconds, "phases": list(self.phases),
                               "golden_result": str(self.golden_result) if self.golden_result else None},
                "started_at": self.state["started_at"], "updated_at": utc_now(),
                "progress_path": str(self.output / "dispatcher_progress.json"), **fields}
            write_json(path, metadata)

    def _logs(self, label):
        with self.lock:
            index = 1
            while (self.log_directory / f"{label}_{index:06d}.stdout.log").exists():
                index += 1
            prefix = self.log_directory / f"{label}_{index:06d}"
            stdout_path = prefix.with_suffix(".stdout.log")
            # Reserve the attempt before launching; each case has one owner.
            stdout_path.touch()
            return prefix, stdout_path, prefix.with_suffix(".stderr.log")

    def child(self, command, label):
        if self.stop.is_set():
            raise RuntimeError("dispatch stopped before a new child invocation")
        prefix, stdout_path, stderr_path = self._logs(label)
        write_json(prefix.with_suffix(".command.json"), {
            "command": command, "cwd": str(REPO), "started_at": utc_now(),
            "timeout_seconds": self.child_timeout})
        environment = dict(os.environ)
        environment["CUDA_VISIBLE_DEVICES"] = "-1"
        environment.setdefault("OMP_NUM_THREADS", "1")
        environment.setdefault("MKL_NUM_THREADS", "1")
        environment["PYTHONIOENCODING"] = "utf-8"
        environment["PYTHONFAULTHANDLER"] = "1"
        try:
            completed = self.subprocess_runner(
                command, cwd=str(REPO), env=environment, capture_output=True, text=True,
                encoding="utf-8", errors="replace", timeout=self.child_timeout,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except subprocess.TimeoutExpired as error:
            self.stop.set()
            for path, value in ((stdout_path, error.stdout), (stderr_path, error.stderr)):
                if isinstance(value, bytes):
                    value = value.decode("utf-8", errors="replace")
                path.write_text(value or "", encoding="utf-8")
            write_json(prefix.with_suffix(".exit.json"), {"status": "TIMEOUT", "timeout_seconds": self.child_timeout})
            raise RuntimeError(f"child exceeded {self.child_timeout:g}s: {label}; logs: {prefix}") from error
        except BaseException:
            self.stop.set()
            stderr_path.write_text(traceback.format_exc(), encoding="utf-8")
            raise
        stdout_path.write_text(completed.stdout or "", encoding="utf-8")
        stderr_path.write_text(completed.stderr or "", encoding="utf-8")
        write_json(prefix.with_suffix(".exit.json"), {"returncode": completed.returncode,
                   "returncode_hex": f"0x{completed.returncode & 0xFFFFFFFF:08X}", "finished_at": utc_now()})
        if completed.returncode != 0:
            if completed.returncode & 0xFFFFFFFF == NATIVE_ACCESS_VIOLATION:
                # Only the case owner may attempt the explicit, bounded native
                # recovery gate. Other nonzero exits stop dispatch immediately.
                raise NativeChildFailure(label, completed.returncode, prefix)
            self.stop.set()
            raise RuntimeError(f"child exited {completed.returncode}: {label}; logs: {prefix}")
        return completed.stdout

    def _phase_state(self, phase, total):
        with self.lock:
            self.state["phase"] = phase
            self.state["phases"].setdefault(phase, {"total": total, "completed": 0, "cached": 0})
            self.state["phases"][phase]["total"] = total

    def _completed(self, phase, index, cached):
        key = f"{phase}:{index}"
        with self.lock:
            if key not in self.done_cases:
                self.done_cases.add(key)
                self.state["completed_jobs"] += 1
                self.state["cached_jobs"] += int(cached)
                self.state["phases"][phase]["completed"] += 1
                self.state["phases"][phase]["cached"] += int(cached)
            self.state["active_cases"].pop(key, None)
        self.emit("job_completed", case=key, cached=cached)

    def run_case(self, phase, index, job):
        key = f"{phase}:{index}"
        native_attempts = sum(row.get("case") == key for row in self.state["native_recoveries"])
        try:
            if self.stop.is_set():
                return None
            output = Path(job["job_directory"]).resolve()
            if not output.is_relative_to(self.output):
                raise ValueError(f"job directory escapes the prepared output: {output}")
            expected_simulation = hashlib.sha256(json.dumps(
                read_json(self.output / "diagnosis_metadata.json")["source_code_sha256"], sort_keys=True).encode()).hexdigest()
            if job.get("simulation_code_fingerprint") != expected_simulation:
                raise ValueError(f"job simulation fingerprint differs from frozen metadata: {key}")
            row = cached_result(job)
            if row is not None:
                self._completed(phase, index, True)
                return row
            previous_interval = -1
            manifest = output / "chunk_resume.json"
            if manifest.exists():
                previous_interval = int(read_json(manifest)["next_interval"])
            while not self.stop.is_set():
                with self.lock:
                    self.state["active_cases"][key] = {"job_directory": str(output), "next_interval": max(previous_interval, 0),
                                                       "chunk_started_at": utc_now()}
                    self.state["chunks_launched"] += 1
                command = [sys.executable, "-X", "utf8", str(REPO / "diagnostics/chunked_movement_diagnosis.py"),
                           str(self.output), "--phase", phase, "--job-index", str(index),
                           "--chunk-size", str(self.chunk_size),
                           "--max-chunk-wall-seconds", str(self.max_chunk_wall_seconds)]
                try:
                    stdout = self.child(command, f"{phase}_{index:05d}")
                except NativeChildFailure as error:
                    if native_attempts >= self.native_access_violation_retries or self.stop.is_set():
                        raise
                    native_attempts += 1
                    recovery = {"case": key, "attempt": native_attempts, "max_attempts": self.native_access_violation_retries,
                                "native_returncode": error.returncode, "native_returncode_hex": "0xC0000005",
                                "original_chunk_logs": error.log_prefix, "started_at": utc_now(),
                                "status": "RECOVERY_PENDING", "native_cause_fixed": False}
                    with self.lock:
                        self.state["native_recoveries"].append(recovery)
                    self.emit("native_recovery_started", recovery=recovery)
                    self.update_metadata("RUNNING", native_recoveries=list(self.state["native_recoveries"]))
                    recovery_command = [sys.executable, "-X", "utf8", str(REPO / "diagnostics/recover_chunk_manifest.py"),
                                        str(self.output), "--phase", phase, "--job-index", str(index), "--apply"]
                    try:
                        recovery_stdout = self.child(recovery_command, f"recover_{phase}_{index:05d}")
                        recovery_status = parse_last_json(recovery_stdout)
                        if (recovery_status.get("status") not in {"RECOVERED", "VALID_UNCHANGED"}
                                or recovery_status.get("native_retry_safe") is not True
                                or recovery_status.get("snapshot_valid") is not True
                                or recovery_status.get("runtime_modified") is not False
                                or recovery_status.get("job_fingerprint") != job_fingerprint(job)):
                            raise RuntimeError(f"native recovery did not validate a safe own-job transaction: {key}: {recovery_status!r}")
                        manifest = output / "chunk_resume.json"
                        previous_interval = int(read_json(manifest)["next_interval"])
                        if previous_interval != recovery_status["next_interval"]:
                            raise RuntimeError(f"native recovery interval differs from committed manifest: {key}")
                    except BaseException as recovery_error:
                        with self.lock:
                            recovery.update(status="RECOVERY_FAILED", finished_at=utc_now(), error=str(recovery_error))
                        self.emit("native_recovery_failed", recovery=recovery)
                        raise
                    with self.lock:
                        recovery.update(status="VALIDATED_RETRY", finished_at=utc_now(),
                                        next_interval=previous_interval, validation=recovery_status)
                    self.update_metadata("RUNNING", native_recoveries=list(self.state["native_recoveries"]))
                    self.emit("native_recovery_validated", recovery=recovery)
                    continue
                status = parse_last_json(stdout)
                if status.get("phase", phase) != phase or status.get("job_index", index) != index:
                    raise ValueError(f"child returned another case's status: {key}")
                if status.get("status") == "CHUNK_PAUSED":
                    interval = status.get("next_interval")
                    if isinstance(interval, bool) or not isinstance(interval, int) or not previous_interval < interval < int(job["episode_seconds"]):
                        raise ValueError(f"chunk pause made no valid nonterminal progress: {key}: {interval}")
                    previous_interval = interval
                    with self.lock:
                        self.state["chunks_paused"] += 1
                        self.state["active_cases"][key]["next_interval"] = interval
                    self.emit("chunk_paused", case=key, child_status=status)
                    continue
                if status.get("status") != "COMPLETED":
                    raise ValueError(f"unexpected chunk status for {key}: {status!r}")
                row = cached_result(job)
                if row is None:
                    raise ValueError(f"child reported COMPLETED without a committed terminal result: {key}")
                self._completed(phase, index, False)
                return row
            return None
        except BaseException:
            self.stop.set()
            raise
        finally:
            with self.lock:
                self.state["active_cases"].pop(key, None)

    def run_phase(self, phase, jobs, indices=None):
        directories = [str(Path(job["job_directory"]).resolve()) for job in jobs]
        if len(set(directories)) != len(directories):
            raise ValueError(f"{phase} plan schedules a job directory more than once")
        self._phase_state(phase, len(jobs))
        selected = iter(range(len(jobs)) if indices is None else indices)
        self.emit("phase_started")
        with ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="chunk-case") as executor:
            active = {}

            def submit_next():
                if self.stop.is_set():
                    return
                index = next(selected, None)
                if index is not None:
                    active[executor.submit(self.run_case, phase, index, jobs[index])] = index

            for _ in range(self.workers):
                submit_next()
            failure = None
            while active:
                finished, _ = wait(active, return_when=FIRST_COMPLETED)
                for future in finished:
                    index = active.pop(future)
                    try:
                        future.result()
                    except BaseException as error:
                        self.stop.set()
                        if failure is None:
                            failure = error
                            with self.lock:
                                self.state["failed_case"] = f"{phase}:{index}"
                    if failure is None:
                        submit_next()
            if failure is not None:
                raise failure
        if self.stop.is_set():
            raise RuntimeError("dispatcher stopped; inspect child or heartbeat failure")
        self.emit("phase_completed")

    def short_command(self, phase):
        with self.lock:
            self.state["phase"] = phase
        self.emit("phase_started")
        if phase == "report":
            command = [sys.executable, "-X", "utf8", str(REPO / "diagnostics/complete_movement_diagnosis_report.py"), str(self.output)]
        else:
            command = [sys.executable, "-X", "utf8", str(REPO / "run_movement_diagnosis.py"),
                       "--output-dir", str(self.output), "--phase", phase, "--workers", "1"]
        stdout = self.child(command, f"main_{phase}")
        if phase == "build-candidates":
            load_jobs(self.output, "candidates")
            load_jobs(self.output, "sensitivity")
        if phase == "finalize":
            metadata = read_json(self.output / "diagnosis_metadata.json")
            required = ("no_training_updates", "reward_reconciled", "snapshot_replay")
            if metadata.get("execution_status") != "COMPLETED" or any(
                    metadata.get("verification", {}).get(key) is not True for key in required):
                raise AssertionError("main finalizer did not complete every required verification")
            if metadata.get("checkpoint_sha256_after") != metadata["checkpoint_sha256_before"]:
                raise AssertionError("main finalizer did not verify unchanged source checkpoints")
        self.emit("phase_completed", child_summary=stdout[-4000:])

    def run(self):
        heartbeat = None
        try:
            validate_frozen_inputs(self.output)
            self.update_metadata("RUNNING")
            heartbeat = threading.Thread(target=self.heartbeat, name="dispatcher-heartbeat", daemon=True)
            heartbeat.start()
            self.emit("dispatcher_started")
            # Gate parallel work on one complete policy rollout, including cache.
            policy_jobs = load_jobs(self.output, "policy") if "policy" in self.phases else []
            if policy_jobs:
                self._phase_state("policy", len(policy_jobs))
                row = self.run_case("policy", 0, policy_jobs[0])
                if self.golden_result is not None:
                    golden = compare_golden(row, read_json(self.golden_result))
                    with self.lock:
                        self.state["golden_verification"] = {**golden, "path": str(self.golden_result), "sha256": file_sha256(self.golden_result)}
                    self.emit("golden_verified")
            elif self.golden_result is not None:
                raise ValueError("--golden-result requires a nonempty selected policy phase")
            for phase in PHASES:
                if phase not in self.phases:
                    continue
                if phase in CHUNK_PHASES:
                    jobs = policy_jobs if phase == "policy" else load_jobs(self.output, phase)
                    # The ordinary smoke finalizer has no sensitivity population.
                    if phase == "sensitivity" and read_json(self.output / "diagnosis_plan.json").get("smoke"):
                        self.emit("phase_skipped", skipped_phase=phase, reason="smoke plan has no formal sensitivity population")
                        continue
                    self.run_phase(phase, jobs, range(1, len(jobs)) if phase == "policy" else None)
                else:
                    self.short_command(phase)
            if self.stop.is_set():
                raise RuntimeError("dispatcher stopped; inspect child or heartbeat failure")
            with self.lock:
                self.state["execution_status"] = "COMPLETED"
                self.state["finished_at"] = utc_now()
            # Partial phase commands finish the dispatcher, not the experiment.
            metadata_status = "COMPLETED" if "finalize" in self.phases else "PARTIAL_PHASE_COMPLETE"
            self.update_metadata(metadata_status, finished_at=self.state["finished_at"],
                                 golden_verification=self.state.get("golden_verification"),
                                 native_recoveries=list(self.state["native_recoveries"]))
            self.emit("dispatcher_completed", diagnostic_execution_status=metadata_status)
            return 0
        except BaseException as error:
            self.stop.set()
            with self.lock:
                self.state["execution_status"] = "FAILED"
                self.state["finished_at"] = utc_now()
                failure = {"type": type(error).__name__, "error": str(error), "traceback": traceback.format_exc(),
                           "phase": self.state["phase"], "case": self.state.get("failed_case"), "at": utc_now()}
                self.state["failure"] = failure
            # A full disk may also prevent recording the failure. Retain the
            # original error on stderr and never turn that into success.
            for save in (lambda: self.update_metadata("FAILED", failure=failure, native_recoveries=list(self.state["native_recoveries"])),
                         lambda: write_json(self.output / "dispatcher_failure.json", failure),
                         lambda: self.emit("dispatcher_failed")):
                try:
                    save()
                except BaseException as recording_error:
                    print(json.dumps({"event": "failure_recording_failed", "failure": failure,
                                      "recording_error": str(recording_error)}, ensure_ascii=False), file=sys.stderr, flush=True)
            return 1
        finally:
            self.heartbeat_stop.set()
            if heartbeat is not None:
                heartbeat.join(timeout=1.0)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path, help="existing prepared, frozen diagnostic output")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--chunk-size", type=int, default=100)
    parser.add_argument("--max-chunk-wall-seconds", type=float, default=5.0)
    parser.add_argument("--child-timeout-seconds", type=float, default=CHILD_TIMEOUT_SECONDS,
                        help="whole child-process timeout, including imports, snapshot validation and saving (default: 45)")
    parser.add_argument("--phases", nargs="+", choices=("all", *PHASES), default=["all"],
                        help="selected phases run in dependency order; default runs the full pipeline")
    parser.add_argument("--golden-result", type=Path, help="optional policy-case-0 result JSON or measurement subset")
    parser.add_argument("--native-access-violation-retries", type=int, choices=range(4), default=2,
                        help="own-job snapshot validation/repair gates before retrying only 0xC0000005 (default: 2)")
    args = parser.parse_args(argv)
    if args.workers < 1 or args.chunk_size < 1:
        parser.error("workers and chunk-size must be positive")
    if not math.isfinite(args.max_chunk_wall_seconds) or args.max_chunk_wall_seconds <= 0:
        parser.error("max-chunk-wall-seconds must be positive and finite")
    if not math.isfinite(args.child_timeout_seconds) or args.child_timeout_seconds <= args.max_chunk_wall_seconds:
        parser.error("child-timeout-seconds must be finite and greater than max-chunk-wall-seconds")
    if "all" in args.phases and len(args.phases) > 1:
        parser.error("--phases all cannot be combined with individual phases")
    phases = PHASES if args.phases == ["all"] else tuple(phase for phase in PHASES if phase in args.phases)
    return ChunkDispatcher(args.output_dir, workers=args.workers, chunk_size=args.chunk_size,
                           max_chunk_wall_seconds=args.max_chunk_wall_seconds, phases=phases,
                           golden_result=args.golden_result,
                           child_timeout=args.child_timeout_seconds,
                           native_access_violation_retries=args.native_access_violation_retries).run()


if __name__ == "__main__":
    raise SystemExit(main())
