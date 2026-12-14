"""Read-only native-fault classification and exact trajectory/tail comparisons.

Uses only the Python standard library: postprocessing never imports Torch,
NumPy, a simulator, or a CUDA availability check.
"""
from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import struct
import zipfile


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def optional_json(path):
    return read_json(path) if Path(path).is_file() else None


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def classify_case(directory):
    directory = Path(directory).resolve()
    case = read_json(directory / "case.json")
    process = optional_json(directory / "outer_evidence/process_result.json")
    terminal = optional_json(directory / "result.json")
    operations = optional_json(directory / "snapshot_operations.json") or {"calls": {}}
    progress = optional_json(directory / "progress.json")
    phases = optional_json(directory / "phase/phase_current.json")
    faults = []
    debug_path = directory / "outer_evidence/debug_events.jsonl"
    if debug_path.is_file():
        for line in debug_path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            exception = row.get("exception") or {}
            if exception.get("code") == 0xC0000005:
                faults.append({"at": row.get("at"), "pid": row.get("pid"), "tid": row.get("tid"),
                               **exception, "dump": row.get("dump")})
    exit_code = None if process is None else process.get("unsigned_exit_code", process.get("exit_code"))
    if exit_code is not None:
        exit_code &= 0xFFFFFFFF
    invariants = {} if terminal is None else terminal.get("evaluation_invariants", {})
    complete = bool(exit_code == 0 and terminal and terminal.get("status") == "COMPLETED" and terminal.get("terminal") is True
                    and terminal.get("original_horizon_seconds") == 500 and terminal.get("last_completed_movement_interval") == 499
                    and invariants and all(value is True for value in invariants.values()))
    if "--prepare-only" in case.get("argv", []):
        status = "FIXTURE_PREPARATION_ONLY"
    elif exit_code == 0xC0000005:
        status = "NATIVE_ACCESS_VIOLATION"
    elif complete:
        status = "COMPLETED_WITH_HANDLED_AV" if faults else "COMPLETED"
    elif exit_code is not None and exit_code != 0:
        status = "PYTHON_OR_OTHER_PROCESS_FAILURE"
    elif process is not None:
        status = "EXITED_WITHOUT_VERIFIED_500_SECOND_TERMINAL"
    else:
        status = "RUNNING_OR_NOT_OBSERVED_BY_WRAPPER"
    counts = operations.get("calls", {})
    switches = case.get("feature_switches", {})
    feature_coverage = {}
    for operation in ("capture", "save", "load", "fork"):
        enabled = bool(switches.get("snapshot_" + operation))
        count = int(counts.get(operation, 0))
        feature_coverage[operation] = ("ENABLED_AND_REACHED" if count else "ENABLED_BUT_NOT_REACHED") if enabled else (
            "DISABLED_AND_NOT_CALLED" if not count else "ERROR_DISABLED_OPERATION_CALLED")
    return {"schema": "movement-crash-case-outcome-v1", "case_directory": str(directory), "mode": case["mode"],
            "status": status, "verified_500_second_terminal": complete, "process": process,
            "last_completed_progress": progress, "last_phase": phases,
            "feature_switches": switches, "snapshot_operation_counts": counts, "feature_coverage": feature_coverage,
            "access_violations": faults, "second_chance_av_count": sum(fault.get("first_chance") is False for fault in faults),
            "raw_launch_case_status": case.get("status"), "raw_case_status_is_not_authoritative_after_native_exit": True,
            "environment": case.get("environment"), "versions": case.get("versions"),
            "harness_source_sha256_captured_at_launch": case.get("harness_source_sha256"),
            "fixture": case.get("fixture"), "command": case.get("argv"),
            "root_cause_inferred_from_python_frame": False}


def npy_payload(content):
    stream = io.BytesIO(content)
    if stream.read(6) != b"\x93NUMPY":
        raise ValueError("not an NPY array")
    version = tuple(stream.read(2))
    if version == (1, 0):
        length = struct.unpack("<H", stream.read(2))[0]
    elif version in ((2, 0), (3, 0)):
        length = struct.unpack("<I", stream.read(4))[0]
    else:
        raise ValueError("unsupported NPY version")
    header = ast.literal_eval(stream.read(length).decode("utf-8" if version == (3, 0) else "latin1").strip())
    if header["fortran_order"] or not header["shape"]:
        raise ValueError("comparison requires the actual C-order movement-row arrays")
    return header, stream.read()


def compare_cases(reference_directory, actual_directory):
    reference_directory, actual_directory = Path(reference_directory).resolve(), Path(actual_directory).resolve()
    reference = read_json(reference_directory / "result.json")
    actual = read_json(actual_directory / "result.json")
    for row in (reference, actual):
        if row.get("terminal") is not True or row.get("original_horizon_seconds") != 500 or row.get("last_completed_movement_interval") != 499:
            raise ValueError("comparison requires real 500-second terminal results")
    reference_start = int(reference["start_interval"])
    actual_start = int(actual["start_interval"])
    offset = actual_start - reference_start
    if offset < 0:
        raise ValueError("actual branch starts before the reference trajectory")
    members = {}
    with zipfile.ZipFile(reference_directory / "trajectory.npz") as left, zipfile.ZipFile(actual_directory / "trajectory.npz") as right:
        if set(left.namelist()) != set(right.namelist()):
            raise ValueError("trajectory array keys differ")
        for name in sorted(left.namelist()):
            h1, d1 = npy_payload(left.read(name))
            h2, d2 = npy_payload(right.read(name))
            rows1, rows2 = int(h1["shape"][0]), int(h2["shape"][0])
            if rows1 != 500 - reference_start or rows2 != 500 - actual_start:
                raise ValueError("trajectory rows do not cover the declared start through interval499")
            if rows1 <= 0 or len(d1) % rows1:
                raise ValueError("invalid reference row structure")
            expected = d1[(len(d1) // rows1) * offset:]
            same_header = h1["descr"] == h2["descr"] and tuple(h1["shape"][1:]) == tuple(h2["shape"][1:]) and rows1 - offset == rows2
            members[name] = {"equal": same_header and expected == d2, "reference_rows": rows1,
                             "actual_rows": rows2, "reference_slice_start": offset,
                             "expected_data_sha256": hashlib.sha256(expected).hexdigest(),
                             "actual_data_sha256": hashlib.sha256(d2).hexdigest(),
                             "concatenated_prefix_and_branch_full500_equal": same_header and d1[:(len(d1) // rows1) * offset] + d2 == d1}
    full_rewards = (reference_directory / "reward_steps.jsonl").read_bytes().splitlines(keepends=True)
    expected_rewards = full_rewards[offset:]
    actual_rewards = (actual_directory / "reward_steps.jsonl").read_bytes().splitlines(keepends=True)
    differing = []
    for index, (left, right) in enumerate(zip(expected_rewards, actual_rewards)):
        if left != right:
            a, b = json.loads(left), json.loads(right)
            differing.append({"interval": actual_start + index, "keys": sorted(key for key in set(a) | set(b) if a.get(key) != b.get(key))})
            if len(differing) == 3:
                break
    reward_equal = expected_rewards == actual_rewards
    prefix_conservation = {"applicable": offset > 0, "absolute_tolerance": 1e-8, "passed": True}
    if offset > 0:
        raw_source = [json.loads(line) for line in full_rewards]
        for name, raw_key in (("complete_mbits", "B_Mbit"), ("energy_j", "E_move_J"), ("reward", "final_training_reward")):
            expected_prefix = math.fsum(row[raw_key] for row in raw_source[:offset])
            observed_prefix = actual.get("prefix_" + name)
            observed_tail = actual.get("tail_" + name)
            expected_whole = math.fsum(row[raw_key] for row in raw_source)
            valid = observed_prefix is not None and observed_tail is not None
            prefix_residual = None if not valid else observed_prefix - expected_prefix
            full_residual = None if not valid else observed_prefix + observed_tail - expected_whole
            passed = bool(valid and abs(prefix_residual) < 1e-8 and abs(full_residual) < 1e-8)
            prefix_conservation[name] = {"passed": passed, "expected_prefix": expected_prefix, "observed_prefix": observed_prefix,
                                         "prefix_residual": prefix_residual, "full_episode_residual": full_residual}
            prefix_conservation["passed"] &= passed
    fields = ("total_all_useful_bits", "total_timely_useful_bits", "total_late_useful_bits", "total_mobility_energy_j",
              "energy_efficiency_mbit_per_j", "system_eligible_packets", "system_violated_packets", "system_violation_probability")
    episode_fields = {key: {"reference": reference["episode"].get(key), "actual": actual["episode"].get(key),
                            "equal": reference["episode"].get(key) is not None and actual["episode"].get(key) is not None
                                     and reference["episode"].get(key) == actual["episode"].get(key)} for key in fields}
    result = {"schema": "movement-crash-exact-comparison-v1", "reference_directory": str(reference_directory),
              "actual_directory": str(actual_directory), "actual_start_interval": actual_start, "original_terminal_interval": 499,
              "trajectory_members": members, "trajectory_all_exact": all(value["equal"] for value in members.values()),
              "reward_jsonl_exact": reward_equal, "expected_reward_rows": len(expected_rewards), "actual_reward_rows": len(actual_rewards),
              "reward_prefix_plus_branch_full500_exact": full_rewards[:offset] + actual_rewards == full_rewards,
              "prefix_tail_conservation": prefix_conservation,
              "first_reward_differences": differing, "whole_episode_fields": episode_fields,
              "reference_parameters_exact": reference["reference"] == actual["reference"],
              "all_neural_tensors_exact": reference["fixture"]["tensor_hashes"] == actual["fixture"]["tensor_hashes"]}
    result["passed"] = bool(result["trajectory_all_exact"] and reward_equal and all(value["equal"] for value in episode_fields.values())
                            and result["reference_parameters_exact"] and result["all_neural_tensors_exact"]
                            and result["reward_prefix_plus_branch_full500_exact"] and prefix_conservation["passed"])
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case_root", type=Path)
    parser.add_argument("--compare", nargs=2, metavar=("REFERENCE", "ACTUAL"), type=Path)
    parser.add_argument("--comparison-output", type=Path)
    args = parser.parse_args(argv)
    rows = []
    for case_file in sorted(args.case_root.glob("*/case.json")):
        outcome = classify_case(case_file.parent)
        write_json(case_file.parent / "case_outcome.json", outcome)
        rows.append(outcome)
    summary = {"schema": "movement-crash-feature-matrix-v1", "created_at": datetime.now(timezone.utc).isoformat(), "cases": rows}
    write_json(args.case_root / "feature_ablation_outcomes.json", summary)
    if args.compare:
        comparison = compare_cases(*args.compare)
        write_json(args.comparison_output or args.case_root / "exact_comparison.json", comparison)
        print(json.dumps({"comparison_passed": comparison["passed"]}), flush=True)
        return 0 if comparison["passed"] else 1
    print(json.dumps({"cases": len(rows), "statuses": {row["case_directory"]: row["status"] for row in rows}}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
