"""Independently compare a completed chunked policy job with an unchunked one.

Only standard-library readers are used: NPZ ZIP members are compared after
decompression, as are the complete gzip reward records. No learner, simulator,
Torch, NumPy, checkpoint, or source run is imported or modified.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import sys
import zipfile


SCHEMA = "movement-diagnosis-independent-chunk-equivalence-v1"
VOLATILE_FIELDS = {"job_directory", "job_fingerprint", "wall_seconds", "chunks_completed",
                   "chunk_completed", "execution_mode", "chunk_size", "max_chunk_wall_seconds",
                   "chunk_resume_retained", "trajectory_path"}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def compare_streams(actual, golden):
    hashes = (hashlib.sha256(), hashlib.sha256())
    sizes = [0, 0]
    equal = True
    while True:
        left, right = actual.read(1024 * 1024), golden.read(1024 * 1024)
        if not left and not right:
            break
        equal = equal and left == right
        for index, block in enumerate((left, right)):
            hashes[index].update(block)
            sizes[index] += len(block)
    return {"equal": equal, "actual_bytes": sizes[0], "golden_bytes": sizes[1],
            "actual_sha256": hashes[0].hexdigest(), "golden_sha256": hashes[1].hexdigest()}


def compare_trajectories(actual_path, golden_path):
    with zipfile.ZipFile(actual_path) as actual, zipfile.ZipFile(golden_path) as golden:
        actual_names, golden_names = actual.namelist(), golden.namelist()
        if len(set(actual_names)) != len(actual_names) or len(set(golden_names)) != len(golden_names):
            raise ValueError("trajectory NPZ contains duplicate ZIP members")
        if not actual_names or any(not name.endswith(".npy") for name in actual_names + golden_names):
            raise ValueError("trajectory NPZ is empty or contains a non-NPY member")
        members = {}
        for name in sorted(set(actual_names) & set(golden_names)):
            with actual.open(name) as left, golden.open(name) as right:
                members[name] = compare_streams(left, right)
        same_members = set(actual_names) == set(golden_names)
        return {"passed": same_members and all(row["equal"] for row in members.values()),
                "member_names_equal": same_members, "actual_members": sorted(actual_names),
                "golden_members": sorted(golden_names), "members": members,
                "scope": "every uncompressed NPY header and array byte; ZIP timestamps/compression excluded"}


def reward_record_structure(path):
    count, terminals, first_interval, previous_interval, contiguous = 0, 0, None, None, True
    last_terminal = False
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            if last_terminal:
                raise ValueError("reward records continue after a terminal record")
            interval = record.get("movement_interval_index", record.get("movement_step", count))
            if isinstance(interval, bool) or not isinstance(interval, int):
                raise ValueError("reward movement interval is not an integer")
            contiguous = contiguous and (previous_interval is None or interval == previous_interval + 1)
            if first_interval is None:
                first_interval = interval
            previous_interval = interval
            last_terminal = record.get("terminal") is True
            terminals += int(last_terminal)
            count += 1
    return {"records": count, "first_interval": first_interval, "last_interval": previous_interval,
            "contiguous": contiguous, "terminal_count": terminals, "last_terminal": last_terminal}


def compare_rewards(actual_path, golden_path):
    with gzip.open(actual_path, "rb") as actual, gzip.open(golden_path, "rb") as golden:
        content = compare_streams(actual, golden)
    structures = {"actual": reward_record_structure(actual_path), "golden": reward_record_structure(golden_path)}
    valid = all(row["records"] > 0 and row["contiguous"] and row["terminal_count"] == 1 and row["last_terminal"]
                for row in structures.values())
    return {"passed": content["equal"] and valid, "decompressed_content": content,
            **structures, "scope": "all decompressed JSONL bytes and true-terminal record structure; gzip headers excluded"}


def verify_job_directories(actual_directory, golden_directory):
    actual_directory, golden_directory = Path(actual_directory).resolve(), Path(golden_directory).resolve()
    result = {"schema": SCHEMA, "verified_at": datetime.now(timezone.utc).isoformat(),
              "actual_job_directory": str(actual_directory), "golden_job_directory": str(golden_directory),
              "verification_status": "PENDING", "passed": False,
              "operation": "read-only comparison; derived verification JSON only"}
    actual_result = actual_directory / "result.json"
    if not actual_result.is_file():
        return {**result, "reason": "chunked job has not committed a terminal result.json"}
    actual, golden = read_json(actual_result), read_json(golden_directory / "result.json")
    if actual.get("terminal") is not True or golden.get("terminal") is not True:
        raise ValueError("both jobs must have committed true-terminal results")
    actual_measurements = {key: value for key, value in actual.items() if key not in VOLATILE_FIELDS}
    golden_measurements = {key: value for key, value in golden.items() if key not in VOLATILE_FIELDS}
    provenance = {}
    for label, measurements in (("actual", actual_measurements), ("golden", golden_measurements)):
        reference = measurements.get("reference")
        if isinstance(reference, dict):
            reference = dict(reference)
            provenance[label] = {"reference.history_transaction_id": reference.pop("history_transaction_id", None)}
            measurements["reference"] = reference
        else:
            provenance[label] = {"reference.history_transaction_id": None}
    result["preparation_provenance"] = {
        **provenance, "excluded_from_measurements": ["reference.history_transaction_id"],
        "different": provenance["actual"] != provenance["golden"],
        "scope": "source history transaction identity only; all numeric reference parameters remain in exact measurement comparison"}
    different = sorted(key for key in set(actual_measurements) | set(golden_measurements)
                       if key not in actual_measurements or key not in golden_measurements
                       or actual_measurements[key] != golden_measurements[key])
    result["result_measurements"] = {"passed": not different, "different_fields": different,
                                     "excluded_execution_fields": sorted(VOLATILE_FIELDS),
                                     "comparison": "exact decoded JSON equality; no numeric tolerance"}
    result["trajectory"] = compare_trajectories(actual_directory / "trajectory.npz", golden_directory / "trajectory.npz")
    result["reward_records"] = compare_rewards(actual_directory / "reward_steps.jsonl.gz", golden_directory / "reward_steps.jsonl.gz")
    result["passed"] = all(result[key]["passed"] for key in ("result_measurements", "trajectory", "reward_records"))
    result["verification_status"] = "PASSED" if result["passed"] else "FAILED"
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path, help="prepared diagnostic output containing diagnosis_plan.json")
    parser.add_argument("--golden-directory", type=Path, required=True, help="completed unchunked job directory")
    parser.add_argument("--job-index", type=int, default=0)
    parser.add_argument("--report-path", type=Path)
    args = parser.parse_args(argv)
    output = args.output_dir.resolve()
    report_path = args.report_path or output / f"chunk_equivalence_policy_{args.job_index:05d}.json"
    try:
        jobs = read_json(output / "diagnosis_plan.json")["policy_jobs"]
        if not 0 <= args.job_index < len(jobs):
            raise IndexError("policy job index is outside the frozen plan")
        result = verify_job_directories(jobs[args.job_index]["job_directory"], args.golden_directory)
    except Exception as error:
        result = {"schema": SCHEMA, "verification_status": "FAILED", "passed": False,
                  "error": {"type": type(error).__name__, "message": str(error)}}
    temporary = report_path.with_suffix(report_path.suffix + ".tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(report_path)
    print(json.dumps({"verification_status": result["verification_status"], "passed": result["passed"],
                      "report_path": str(report_path.resolve())}, ensure_ascii=False), flush=True)
    return {"PASSED": 0, "FAILED": 1, "PENDING": 2}[result["verification_status"]]


if __name__ == "__main__":
    raise SystemExit(main())
