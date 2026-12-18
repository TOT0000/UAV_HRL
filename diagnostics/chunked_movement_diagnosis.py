"""Lossless, process-sized continuations of frozen movement evaluations.

A chunk ends at an ordinary pre-action boundary. It is neither an episode end
nor a truncated transition: the complete runtime and diagnostic prefixes are
saved, and a fresh process executes the next action from that same boundary.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

# Must precede torch/runner imports, including when invoked by file path.
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["PYTORCH_NVML_BASED_CUDA_CHECK"] = "1"
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import numpy as np
import torch

from HRL_task_aware import _evaluation_invariants, _evaluation_state_snapshot
from movement_diagnosis_runner import DiagnosisController, run_job, write_json
from movement_diagnosis_runtime import DIAGNOSTIC_RUNTIME_KEYS
from movement_diagnosis_snapshot import EvaluationSnapshot


CHUNK_SCHEMA = "movement-diagnosis-lossless-chunk-v1"
CONTROLLER_FIELDS = (
    "step_rows", "trace", "snapshots", "pending_capture", "stats",
    "prefix_stats", "start_interval", "first_action_applied", "actor_used",
    "action_source", "prefix_B", "prefix_E", "prefix_reward", "last_proposed",
    "snapshot_restored_exactly",
)


def job_fingerprint(job):
    # Exactly the fingerprint used by the ordinary runner. Never amend job.
    return hashlib.sha256(json.dumps(job, sort_keys=True).encode()).hexdigest()


class ChunkPaused(Exception):
    """Expected control flow; no terminal/finalization code should run."""

    def __init__(self, payload):
        self.payload = payload
        super().__init__(f"evaluation paused at interval {payload['next_interval']}")


class ChunkDiagnosisController(DiagnosisController):
    def __init__(self, job, *, chunk_size=100, invocation_started=None, max_wall_seconds=None):
        if isinstance(chunk_size, bool) or int(chunk_size) != chunk_size or chunk_size <= 0:
            raise ValueError("chunk_size must be a positive integer")
        self.chunk_size = int(chunk_size)
        if max_wall_seconds is not None and (not math.isfinite(float(max_wall_seconds)) or float(max_wall_seconds) <= 0):
            raise ValueError("max_wall_seconds must be positive and finite")
        self.max_wall_seconds = None if max_wall_seconds is None else float(max_wall_seconds)
        self.invocation_started = time.monotonic() if invocation_started is None else invocation_started
        self.resume_path = Path(job["job_directory"]) / "chunk_resume.pkl.gz"
        self.manifest_path = Path(job["job_directory"]) / "chunk_resume.json"
        self.fingerprint = job_fingerprint(job)
        self._chunk_snapshot = None
        self.prior_wall_seconds = 0.0
        self.prior_chunks_completed = 0
        self.first_action_applied = False
        if self.resume_path.exists() != self.manifest_path.exists():
            raise ValueError("incomplete chunk transaction: snapshot/manifest pair is missing")
        if self.resume_path.exists():
            manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            if manifest.get("schema") != CHUNK_SCHEMA or manifest.get("job_fingerprint") != self.fingerprint:
                raise ValueError("chunk manifest belongs to a different job or schema")
            snapshot = EvaluationSnapshot.load(self.resume_path)
            if snapshot.digest() != manifest["snapshot_digest"]:
                raise ValueError("chunk snapshot and manifest do not reconcile")
            source = snapshot.source
            if source.get("job_fingerprint") != self.fingerprint or source.get("schema") != CHUNK_SCHEMA:
                raise ValueError("chunk snapshot belongs to a different job or schema")
            if snapshot.interval != int(manifest["next_interval"]):
                raise ValueError("chunk resume interval differs from manifest")
            self._chunk_snapshot = snapshot
            self.prior_wall_seconds = float(manifest["wall_seconds"])
            self.prior_chunks_completed = int(manifest["chunks_completed"])
        # Avoid holding the large original branch snapshot as well as a newer
        # chunk snapshot. Its original branch origin/prefix is in controller data.
        base_job = job if self._chunk_snapshot is None else {key: value for key, value in job.items() if key != "snapshot_path"}
        super().__init__(base_job)
        self.job = job
        if self._chunk_snapshot is not None:
            self.resume_interval = self._chunk_snapshot.interval
        else:
            self.resume_interval = self.start_interval
        self.chunk_stop = self.resume_interval + self.chunk_size
        self.pause_invariants = None

    def _controller_state(self):
        # Return references, then deepcopy the entire enclosing graph once.
        state = {key: getattr(self, key) for key in CONTROLLER_FIELDS if hasattr(self, key)}
        state["action_rng_state"] = self.action_rng.bit_generator.state
        state["smoothing_rng_state"] = self.smoothing_rng.bit_generator.state
        return state

    def restore_runtime(self, context):
        if self._chunk_snapshot is None:
            return super().restore_runtime(context)
        restored = self._chunk_snapshot.fork()
        if int(restored["episode"]) != int(context["episode"]) or restored["scenario_id"] != context["scenario_id"]:
            raise ValueError("chunk snapshot belongs to another episode/scenario")
        saved = restored.pop("_chunk_controller_state")
        for key in CONTROLLER_FIELDS:
            if key in saved:
                setattr(self, key, saved[key])
        self.action_rng.bit_generator.state = saved["action_rng_state"]
        self.smoothing_rng.bit_generator.state = saved["smoothing_rng_state"]
        random.setstate(restored["_python_rng_state"])
        np.random.set_state(restored["_numpy_rng_state"])
        torch.set_rng_state(restored["_torch_rng_state"])
        self.restored_state = restored["state"].copy()
        self.restored_mask = restored["current_movement_mask"].copy()
        self.snapshot_restored_exactly = True
        return restored

    def _check_no_learning(self, context):
        schedule = {
            "movement_post_warmup_transition_count": max(
                context["total_joint_transitions"] - context["movement_timing"]["movement_behavior_start_steps"], 0),
            "routing_lifecycle_state": context["routing_lifecycle"].state_dict() if context["routing_lifecycle"] is not None else None,
        }
        after = _evaluation_state_snapshot(
            context["movement_agent"], context["ddqn"], context["joint_replay"],
            context["routing_replay"], context["dinkelbach_state"], schedule)
        checks = _evaluation_invariants(
            context["evaluation_state_before"], after,
            context["routing_epsilon_log"], context["td3_noise_log"])
        actual_duals = (self.router.lambda_cost, self.delay_state.current_mu_delay, self.delay_state.update_count)
        if actual_duals != self.frozen_duals:
            raise AssertionError("frozen dual state changed before a chunk pause")
        checks["frozen_duals_unchanged"] = True
        for agent in (self.agent, self.router):
            if any(module.training for module in vars(agent).values() if isinstance(module, torch.nn.Module)):
                raise AssertionError("a diagnostic module left evaluation mode")
        checks["all_modules_eval"] = True
        return checks

    def observe_boundary(self, context):
        interval = int(context["interval"])
        if self._chunk_snapshot is not None and interval == self.resume_interval:
            np.testing.assert_array_equal(context["state"], self.restored_state)
            np.testing.assert_array_equal(context["current_movement_mask"], self.restored_mask)
        wall_limit_reached = (
            self.max_wall_seconds is not None and interval > self.resume_interval
            and time.monotonic() - self.invocation_started >= self.max_wall_seconds)
        if (interval >= self.chunk_stop or wall_limit_reached) and interval < int(self.job["episode_seconds"]):
            # Pause before handling a pending requested source capture: resume
            # handles it exactly once, without a new action or terminal label.
            self.pause_invariants = self._check_no_learning(context)
            graph = {key: context[key] for key in DIAGNOSTIC_RUNTIME_KEYS}
            graph.update(
                interval=interval, episode=int(context["episode"]), state=context["state"].copy(),
                current_movement_mask=context["current_movement_mask"].copy(),
                _python_rng_state=random.getstate(), _numpy_rng_state=np.random.get_state(),
                _torch_rng_state=torch.get_rng_state(), _diagnosis_statistics=self.stats,
                _chunk_controller_state=self._controller_state())
            source = {"schema": CHUNK_SCHEMA, "job_fingerprint": self.fingerprint,
                      "scenario_id": context["scenario_id"], "scenario_index": int(context["episode"]),
                      "next_interval": interval, "original_start_interval": self.start_interval,
                      "pause_invariants": self.pause_invariants,
                      "original_snapshot_path": self.job.get("snapshot_path"),
                      "pause_reason": "step_limit" if interval >= self.chunk_stop else "wall_budget",
                      "chunks_completed": self.prior_chunks_completed + 1}
            snapshot = EvaluationSnapshot.capture(graph, source=source)
            snapshot.save(self.resume_path, compress=True)
            manifest = {**source, "snapshot_digest": snapshot.digest(),
                        "snapshot_path": str(self.resume_path),
                        "wall_seconds": self.prior_wall_seconds + time.monotonic() - self.invocation_started}
            write_json(self.manifest_path, manifest)
            raise ChunkPaused({"status": "CHUNK_PAUSED", "next_interval": interval,
                               "chunk_completed": self.prior_chunks_completed + 1,
                               "chunks_completed": self.prior_chunks_completed + 1,
                               "start_interval": self.start_interval,
                               "resume_path": str(self.resume_path), "path": str(self.resume_path),
                               "result_path": None, "wall_seconds": manifest["wall_seconds"],
                               "pause_reason": source["pause_reason"],
                               "evaluation_invariants": self.pause_invariants})
        return super().observe_boundary(context)

    def select_action(self, context):
        first = self.first_action
        if self.first_action_applied:
            self.first_action = None
        try:
            result = super().select_action(context)
        finally:
            self.first_action = first
        if first is not None and int(context["interval"]) == self.start_interval:
            self.first_action_applied = True
        return result


def run_one_chunk(job, chunk_size=100, max_wall_seconds=None):
    """Run at most chunk_size new movement steps, returning a JSON-safe status."""
    started = time.monotonic()
    controllers = []

    def factory(original_job):
        controller = ChunkDiagnosisController(original_job, chunk_size=chunk_size,
                                             invocation_started=started, max_wall_seconds=max_wall_seconds)
        controllers.append(controller)
        return controller

    try:
        row = run_job(job, controller_factory=factory)
    except ChunkPaused as pause:
        return pause.payload
    result_path = Path(job["job_directory"]) / "result.json"
    if not row.get("terminal"):
        raise AssertionError("a chunk cannot be reported complete before true episode terminal")
    # A cached final result needs no controller or further execution.
    if controllers:
        controller = controllers[0]
        row["wall_seconds"] = controller.prior_wall_seconds + time.monotonic() - started
        row["chunks_completed"] = controller.prior_chunks_completed + 1
        row["execution_mode"] = "lossless_pre_action_chunks"
        row["chunk_size"] = int(chunk_size)
        row["max_chunk_wall_seconds"] = max_wall_seconds
        row["chunk_resume_retained"] = False
        write_json(result_path, row)
    # Only these two job-owned temporary files are removed, after the ordinary
    # runner has atomically committed a true terminal result. Source snapshots,
    # reward rows, and trajectories remain intact.
    for filename in ("chunk_resume.pkl.gz", "chunk_resume.json"):
        (Path(job["job_directory"]) / filename).unlink(missing_ok=True)
    return {"status": "COMPLETED", "next_interval": int(job["episode_seconds"]),
            "chunk_completed": row.get("chunks_completed", 1),
            "chunks_completed": row.get("chunks_completed", 1),
            "start_interval": row["start_interval"], "result_path": str(result_path),
            "path": str(result_path), "wall_seconds": row["wall_seconds"]}


def load_frozen_job(output_dir, phase, job_index):
    """Validate source/checkpoint identities before loading the frozen job."""
    from movement_diagnosis_runner import file_sha256
    from run_movement_diagnosis import _source_hashes
    output = Path(output_dir).resolve()
    metadata = json.loads((output / "diagnosis_metadata.json").read_text(encoding="utf-8"))
    hashes = _source_hashes()
    if metadata["source_code_sha256"] != hashes:
        raise RuntimeError("diagnostic source code changed; prepare a new frozen output directory")
    for path, expected in metadata["checkpoint_sha256_before"].items():
        if file_sha256(path) != expected:
            raise RuntimeError(f"frozen checkpoint changed: {path}")
    if phase in {"policy", "sources"}:
        plan = json.loads((output / "diagnosis_plan.json").read_text(encoding="utf-8"))
        jobs = plan["policy_jobs" if phase == "policy" else "source_jobs"]
    else:
        filename = "candidate_plan.json" if phase == "candidates" else "sensitivity_plan.json"
        jobs = json.loads((output / filename).read_text(encoding="utf-8"))
    if not 0 <= job_index < len(jobs):
        raise IndexError(f"job_index {job_index} outside 0..{len(jobs) - 1}")
    job = jobs[job_index]
    expected_fingerprint = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    if job.get("simulation_code_fingerprint") != expected_fingerprint:
        raise RuntimeError("job simulation fingerprint differs from frozen metadata")
    return job


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--phase", choices=("policy", "sources", "candidates", "sensitivity"), required=True)
    parser.add_argument("--job-index", type=int, required=True)
    parser.add_argument("--chunk-size", type=int, default=100)
    parser.add_argument("--max-chunk-wall-seconds", type=float, default=30.0)
    args = parser.parse_args(argv)
    job = load_frozen_job(args.output_dir, args.phase, args.job_index)
    status = run_one_chunk(job, args.chunk_size, max_wall_seconds=args.max_chunk_wall_seconds)
    status.update(job_index=args.job_index, phase=args.phase)
    print(json.dumps(status, ensure_ascii=False, allow_nan=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
