"""Disposable single-process reproduction; production controls remain untouched.

Copies only the frozen plan into a new directory. Dataset/schedule paths and
checksums continue to reference the original immutable inputs. Run under
windows_crash_evidence.py --debugger to capture native exceptions.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-plan", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--group", choices=("A", "D"), default="A")
    parser.add_argument("--seed", type=int, default=2026120903)
    parser.add_argument("--condition", default="td_fixed")
    parser.add_argument("--hold-seconds", type=float, default=120.)
    parser.add_argument("--expected-torch-runtime", type=Path)
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["PYTORCH_NVML_BASED_CUDA_CHECK"] = "1"
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    if args.expected_torch_runtime:
        runtime_path = str(args.expected_torch_runtime.resolve())
        # Never fall back to the installed GPU build when the overlay is
        # unreadable (e.g. a pip temporary-directory ACL moved with its tree).
        with (Path(runtime_path) / "torch" / "__init__.py").open("rb") as runtime_file:
            runtime_file.read(1)
        sys.path.insert(0, runtime_path)
        inherited_path = os.environ.get("PYTHONPATH")
        os.environ["PYTHONPATH"] = runtime_path + (os.pathsep + inherited_path if inherited_path else "")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / "plan.json").exists():
        raise FileExistsError("Use a new probe directory; no result is overwritten")
    source_plan = args.source_plan.resolve()
    plan_bytes = source_plan.read_bytes()
    plan = json.loads(plan_bytes)
    for gp in plan["groups"].values():
        for split in ("train", "validation"):
            if not Path(gp[split]["path"]).is_absolute():
                raise ValueError("Probe requires existing absolute frozen cache paths")
        for sp in gp["schedules"].values():
            if not Path(sp["path"]).is_absolute():
                raise ValueError("Probe requires existing absolute frozen schedule paths")
    (output / "plan.json").write_bytes(plan_bytes)
    started = time.monotonic()
    journal = (output / "probe_stages.jsonl").open("w", encoding="utf-8", buffering=1)

    def mark(stage, **details):
        row = dict(stage=stage, utc=datetime.now(timezone.utc).isoformat(),
                   elapsed_seconds=time.monotonic() - started, pid=os.getpid(), **details)
        journal.write(json.dumps(row, ensure_ascii=False) + "\n")
        journal.flush()
        print(json.dumps(row, ensure_ascii=False), flush=True)

    imports = set()

    def audit(event, values):
        if event == "import" and values and isinstance(values[0], str):
            name = values[0]
            if name.startswith(("torch._dynamo", "torch.cuda")) and name not in imports:
                imports.add(name)
                mark("selected_import", module=name)

    sys.addaudithook(audit)
    mark("start", python=sys.executable, argv=sys.argv,
         cuda_visible=os.environ["CUDA_VISIBLE_DEVICES"],
         cuda_check=os.environ["PYTORCH_NVML_BASED_CUDA_CHECK"],
         pythonpath=os.environ.get("PYTHONPATH"),
         source_plan=str(source_plan), source_plan_sha256=hashlib.sha256(plan_bytes).hexdigest(),
         probe_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
         frozen_plan_copy_byte_identical=True)
    if args.expected_torch_runtime:
        import torch
        runtime = args.expected_torch_runtime.resolve()
        package = Path(torch.__file__).resolve()
        if not package.is_relative_to(runtime):
            raise ValueError(f"Torch resolved outside isolated runtime: {package}")
        if torch.cuda._is_compiled() or torch.version.cuda is not None:
            raise ValueError("Expected a CPU-only Torch build; CUDA compiled in")
        mark("isolated_cpu_torch_verified", torch_file=str(package),
             torch_version=torch.__version__, cuda_compiled=torch.cuda._is_compiled(),
             torch_cuda_version=torch.version.cuda, pythonpath=os.environ.get("PYTHONPATH"))
    import run_delay_critic_controls as controls
    mark("runner_imported", runner_sha256=controls.sha(controls.__file__))
    mark("job_start", group=args.group, seed=args.seed, condition=args.condition,
         steps=plan["steps"])
    result = controls.train_job(output, args.group, args.seed, args.condition)
    mark("job_complete", result=result)
    mark("post_job_hold_start", seconds=args.hold_seconds, activity="time.sleep only")
    deadline = time.monotonic() + args.hold_seconds
    while time.monotonic() < deadline:
        time.sleep(min(5., deadline - time.monotonic()))
        mark("post_job_hold_heartbeat")
    mark("completed", job_result=result)
    journal.close()


if __name__ == "__main__":
    main()
