"""Small native-fault probe; no UAV data or production code is loaded."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
import traceback


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--operation", choices=("backward", "adam_construct", "adam_step", "accelerator_query"), default="adam_step")
    parser.add_argument("--hold-seconds", type=float, default=120.)
    parser.add_argument("--disable-backward-multithreading", action="store_true")
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["PYTORCH_NVML_BASED_CUDA_CHECK"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    journal = (args.output_dir / "stages.jsonl").open("x", encoding="utf-8", buffering=1)
    started = time.monotonic()

    def mark(stage, **fields):
        row = dict(stage=stage, utc=datetime.now(timezone.utc).isoformat(),
                   elapsed_seconds=time.monotonic() - started, pid=os.getpid(), **fields)
        journal.write(json.dumps(row) + "\n"); journal.flush()
        print(json.dumps(row), flush=True)

    seen = set()

    def profile(frame, event, arg):
        if event != "c_call":
            return
        name = getattr(arg, "__name__", "")
        if name in {"_accelerator_getAccelerator", "_cuda_getDeviceCount", "_cuda_init", "_cuda_isInBadFork", "run_backward"} and name not in seen:
            seen.add(name)
            mark("native_cuda_related_call", name=name,
                 stack=traceback.format_list(traceback.extract_stack(frame, limit=12)))

    sys.setprofile(profile)
    mark("start", operation=args.operation, cuda_visible=os.environ["CUDA_VISIBLE_DEVICES"],
         cuda_check=os.environ["PYTORCH_NVML_BASED_CUDA_CHECK"])
    import torch
    torch.set_num_threads(1)
    mark("torch_imported", torch_version=torch.__version__)
    if args.disable_backward_multithreading:
        torch.autograd.set_multithreading_enabled(False)
        mark("backward_multithreading_disabled")
    p = torch.nn.Parameter(torch.tensor([1., -2.]))
    if args.operation == "accelerator_query":
        mark("accelerator_query_start")
        result = torch.accelerator.current_accelerator(check_available=True)
        mark("accelerator_query_done", result=str(result))
    elif args.operation in {"adam_construct", "adam_step"}:
        mark("adam_construct_start")
        opt = torch.optim.Adam([p], lr=2e-4)
        mark("adam_construct_done")
        if args.operation == "adam_step":
            mark("adam_step_start")
            for step in range(10):
                opt.zero_grad(set_to_none=True)
                if step == 0:
                    mark("first_backward_start")
                p.square().sum().backward()
                if step == 0:
                    mark("first_backward_done")
                    mark("first_step_start")
                opt.step()
                if step == 0:
                    mark("first_step_done")
            mark("adam_step_done", parameters=p.detach().tolist())
    else:
        mark("backward_start")
        p.square().sum().backward()
        mark("backward_done")
    sys.setprofile(None)
    mark("hold_start", seconds=args.hold_seconds, activity="CPU deterministic add_ plus sleep")
    # Keep real CPU Python/Torch work alive without changing any job or RNG.
    health = torch.zeros(2)
    deadline = time.monotonic() + args.hold_seconds
    while time.monotonic() < deadline:
        health.add_(1)
        time.sleep(min(.02, max(0., deadline - time.monotonic())))
    mark("completed", native_calls=sorted(seen), health=float(health[0]))
    journal.close()


if __name__ == "__main__":
    main()
