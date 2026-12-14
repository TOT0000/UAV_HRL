"""Execute an independent deterministic shard without nested process pools.

Use separate PowerShell sessions for different shard indices, then finalize.
Every job uses its own interpreter-local models, RNG and output directory.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import time

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["PYTORCH_NVML_BASED_CUDA_CHECK"] = "1"
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from movement_diagnosis_runner import run_job, write_json
from run_movement_diagnosis import _source_hashes


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_directory", type=Path)
    parser.add_argument("--phase", choices=("policy", "sources", "candidates", "sensitivity"), required=True)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--shard-count", type=int, default=8)
    args = parser.parse_args(argv)
    if not 0 <= args.shard_index < args.shard_count:
        parser.error("shard index must be between zero and shard-count minus one")
    output = args.output_directory.resolve()
    metadata = json.loads((output / "diagnosis_metadata.json").read_text(encoding="utf-8"))
    if metadata["source_code_sha256"] != _source_hashes():
        raise RuntimeError("diagnostic source differs from the frozen plan; use a new directory")
    plan = json.loads((output / "diagnosis_plan.json").read_text(encoding="utf-8"))
    if args.phase in {"policy", "sources"}:
        jobs = plan["policy_jobs" if args.phase == "policy" else "source_jobs"]
    else:
        jobs = json.loads((output / ("candidate_plan.json" if args.phase == "candidates" else "sensitivity_plan.json")).read_text(encoding="utf-8"))
    selected = jobs[args.shard_index::args.shard_count]
    status_path = output / f"shard_{args.phase}_{args.shard_index:02d}.json"
    started = time.monotonic()
    status = {"phase": args.phase, "shard_index": args.shard_index,
              "shard_count": args.shard_count, "completed": 0, "total": len(selected), "status": "RUNNING"}
    write_json(status_path, status)
    print(json.dumps(status), flush=True)
    try:
        for job in selected:
            result = run_job(job)
            status.update(completed=status["completed"] + 1, elapsed_seconds=time.monotonic() - started,
                          last_job=job["job_directory"], last_job_seconds=result["wall_seconds"])
            write_json(status_path, status)
            print(json.dumps(status), flush=True)
            del result
            gc.collect()
        status["status"] = "COMPLETED"
    except BaseException as error:
        status.update(status="FAILED", error_type=type(error).__name__, error=str(error))
        write_json(status_path, status)
        raise
    write_json(status_path, status)
    print(json.dumps(status), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
