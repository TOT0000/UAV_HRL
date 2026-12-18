"""Validate an atomic runtime snapshot and repair only its stale side manifest.

This operational repair never edits the runtime snapshot, action history, RNG,
reward prefix, source snapshots, simulation source, or model checkpoints.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["PYTORCH_NVML_BASED_CUDA_CHECK"] = "1"
REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from diagnostics.chunked_movement_diagnosis import CHUNK_SCHEMA, job_fingerprint, load_frozen_job
from movement_diagnosis_runner import write_json
from movement_diagnosis_runtime import DIAGNOSTIC_RUNTIME_KEYS
from movement_diagnosis_snapshot import EvaluationSnapshot


REQUIRED_PAUSE_INVARIANTS = (
    "online_networks_unchanged", "target_networks_unchanged", "optimizer_states_unchanged",
    "replay_state_unchanged", "update_counters_unchanged", "dinkelbach_state_unchanged",
    "schedule_counters_unchanged", "exploration_disabled", "frozen_duals_unchanged", "all_modules_eval",
)


def validate_snapshot_for_job(snapshot, job):
    """Validate saved provenance and completed nonterminal prefixes, read-only."""
    source = snapshot.source
    context = snapshot._payload["context"]  # Inspection avoids a second full-graph deepcopy.
    fingerprint = job_fingerprint(job)
    if source.get("schema") != CHUNK_SCHEMA or source.get("job_fingerprint") != fingerprint:
        raise ValueError("snapshot schema/job fingerprint does not match the frozen job")
    missing = sorted(set(DIAGNOSTIC_RUNTIME_KEYS) - context.keys())
    if missing:
        raise ValueError(f"snapshot omits runtime roots: {missing}")
    for key in ("_python_rng_state", "_numpy_rng_state", "_torch_rng_state", "_chunk_controller_state"):
        if key not in context:
            raise ValueError(f"snapshot omits continuation state: {key}")
    interval = snapshot.interval
    saved = context["_chunk_controller_state"]
    origin = int(saved["start_interval"])
    if not 0 <= origin < interval < int(job["episode_seconds"]):
        raise ValueError("snapshot is not a progressed, nonterminal job boundary")
    if source.get("next_interval") != interval or source.get("original_start_interval") != origin:
        raise ValueError("source/controller/runtime movement intervals disagree")
    if int(source["scenario_index"]) != int(job["scenario_index"]) or int(context["episode"]) != int(job["scenario_index"]):
        raise ValueError("snapshot scenario index differs from frozen job")
    if source["scenario_id"] != context["scenario_id"]:
        raise ValueError("snapshot source/runtime scenario identity disagrees")
    if source.get("original_snapshot_path") != job.get("snapshot_path"):
        raise ValueError("snapshot original branch path differs from frozen job")
    expected = list(range(origin, interval))
    trace, rows = saved["trace"], saved["step_rows"]
    if [int(row["interval"]) for row in trace] != expected:
        raise ValueError("snapshot trajectory prefix is incomplete or duplicated")
    if [int(row["movement_interval_index"]) for row in rows] != expected:
        raise ValueError("snapshot reward prefix is incomplete or duplicated")
    if any(row["terminal"] or not row["reconciliation_passed"] for row in rows):
        raise ValueError("snapshot prefix contains terminal or unreconciled reward")
    if any(source.get("pause_invariants", {}).get(key) is not True for key in REQUIRED_PAUSE_INVARIANTS):
        raise ValueError("snapshot does not prove all no-update/frozen-dual invariants")
    for key in ("action_rng_state", "smoothing_rng_state", "pending_capture", "snapshots", "stats", "first_action_applied"):
        if key not in saved:
            raise ValueError(f"snapshot omits diagnostic controller state: {key}")
    if job.get("first_action") is not None and not saved["first_action_applied"]:
        raise ValueError("a progressed candidate snapshot has not applied its first action")
    if job.get("snapshot_path") is not None and any(key not in saved for key in ("prefix_B", "prefix_E", "prefix_reward")):
        raise ValueError("candidate snapshot omits its original reward/B/E prefix")
    channel = getattr(context["env"], "channel", None)
    if channel is not None and getattr(channel, "movement_interval_index", interval) != interval:
        raise ValueError("channel was not prepared for the saved movement boundary")
    return {"snapshot_valid": True, "next_interval": interval, "original_start_interval": origin,
            "chunks_completed": int(source["chunks_completed"]), "trace_rows": len(trace),
            "reward_rows": len(rows), "job_fingerprint": fingerprint, "source": source}


def recover_job_manifest(job, *, apply=False):
    """Repair a validated newer atomic snapshot; unchanged valid pairs are safe.

    Callers must establish frozen job/source/checkpoint identity first (the CLI
    and recover_chunk_manifest do this). Native-crash retry limits and failure
    logging remain the dispatcher's responsibility.
    """
    output = Path(job["job_directory"])
    snapshot_path = output / "chunk_resume.pkl.gz"
    manifest_path = output / "chunk_resume.json"
    if (output / "result.json").exists():
        raise ValueError("terminal result already exists; no runtime recovery is needed")
    if not snapshot_path.is_file() or not manifest_path.is_file():
        raise ValueError("recovery requires an existing snapshot and previous manifest")
    before_bytes = manifest_path.read_bytes()
    before = json.loads(before_bytes)
    fingerprint = job_fingerprint(job)
    if before.get("schema") != CHUNK_SCHEMA or before.get("job_fingerprint") != fingerprint:
        raise ValueError("previous manifest belongs to a different schema/job")
    snapshot_stat = snapshot_path.stat()
    manifest_stat = manifest_path.stat()
    snapshot = EvaluationSnapshot.load(snapshot_path)  # CRC/footer + envelope graph checksum.
    proof = validate_snapshot_for_job(snapshot, job)
    digest = snapshot.digest()
    base = {key: proof[key] for key in proof if key != "source"}
    base.update(snapshot_digest=digest, snapshot_path=str(snapshot_path), manifest_path=str(manifest_path),
                native_retry_safe=True, runtime_modified=False)
    if before.get("snapshot_digest") == digest and int(before["next_interval"]) == proof["next_interval"]:
        if int(before["chunks_completed"]) != proof["chunks_completed"]:
            raise ValueError("otherwise current manifest has a conflicting chunk count")
        return {**base, "status": "VALID_UNCHANGED", "applied": False}
    # A process can replace its snapshot once before failing to write manifest.
    # Refuse rollback, skipped generations, or an unrelated old snapshot.
    if proof["next_interval"] <= int(before["next_interval"]) or proof["chunks_completed"] != int(before["chunks_completed"]) + 1:
        raise ValueError("snapshot is not the immediately newer complete chunk")
    if snapshot_stat.st_mtime_ns < manifest_stat.st_mtime_ns:
        raise ValueError("newer runtime snapshot has an older file timestamp than manifest")
    recorded_wall = float(before["wall_seconds"])
    estimated_increment = max(0., (snapshot_stat.st_mtime_ns - manifest_stat.st_mtime_ns) / 1e9)
    recovery = {
        "schema": "movement-diagnosis-manifest-recovery-v1",
        "at": datetime.now(timezone.utc).isoformat(),
        "reason": "valid newer atomic snapshot survived before side-manifest commit",
        "previous_interval": int(before["next_interval"]),
        "previous_chunks_completed": int(before["chunks_completed"]),
        "previous_manifest_sha256": hashlib.sha256(before_bytes).hexdigest(),
        "wall_seconds_is_estimated": True,
        "wall_seconds_known_recorded_prefix": recorded_wall,
        "wall_seconds_added_mtime_estimate": estimated_increment,
        "wall_time_note": "Snapshot source did not store wall time; mtime delta includes process startup/dispatcher gaps and omits work after atomic save. Physics/RNG/reward are exact.",
    }
    recovered = {**proof["source"], "snapshot_digest": digest, "snapshot_path": str(snapshot_path),
                 "wall_seconds": recorded_wall + estimated_increment, "recovery": recovery}
    status = {**base, "status": "RECOVERED" if apply else "RECOVERY_AVAILABLE", "applied": bool(apply),
              "previous_interval": int(before["next_interval"]), "wall_seconds": recovered["wall_seconds"],
              "wall_seconds_is_estimated": True}
    if apply:
        # Verify the inspected files have not changed underneath us. A running
        # worker must never race this command; this guard is an extra check.
        if manifest_path.read_bytes() != before_bytes or snapshot_path.stat().st_mtime_ns != snapshot_stat.st_mtime_ns:
            raise RuntimeError("resume files changed during validation; recovery aborted")
        backup = output / f"chunk_resume.before_recovery_t{before['next_interval']}_c{before['chunks_completed']}.json"
        if backup.exists() and backup.read_bytes() != before_bytes:
            raise ValueError("a different prior-manifest backup already exists")
        if not backup.exists():
            with backup.open("xb") as handle:
                handle.write(before_bytes)
                handle.flush()
                os.fsync(handle.fileno())
        write_json(manifest_path, recovered)
        status["previous_manifest_backup"] = str(backup)
        # Persistent evidence survives later normal side-manifest replacement.
        audit = output / f"chunk_manifest_recovery_t{proof['next_interval']}_c{proof['chunks_completed']}.json"
        write_json(audit, {**status, "recovery": recovery})
        status["recovery_record"] = str(audit)
    return status


def recover_chunk_manifest(output_dir, phase, job_index, *, apply=False):
    job = load_frozen_job(output_dir, phase, job_index)
    result = recover_job_manifest(job, apply=apply)
    return {**result, "phase": phase, "job_index": job_index}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--phase", required=True, choices=("policy", "sources", "candidates", "sensitivity"))
    parser.add_argument("--job-index", type=int, required=True)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args(argv)
    print(json.dumps(recover_chunk_manifest(args.output_dir, args.phase, args.job_index, apply=args.apply),
                     ensure_ascii=False, allow_nan=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
