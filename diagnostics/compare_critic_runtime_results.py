"""Compare two completed disposable critics across isolated Torch runtimes.

Report actual discrepancies; do not assume CPU/GPU-package bit equality.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys


def numeric_differences(left, right, prefix=""):
    differences = []
    if isinstance(left, dict) and isinstance(right, dict):
        if set(left) != set(right):
            raise ValueError(f"different observation fields at {prefix}")
        for key in left:
            if key == "wall_seconds":
                continue
            differences.extend(numeric_differences(left[key], right[key], f"{prefix}.{key}"))
    elif isinstance(left, list) and isinstance(right, list):
        if len(left) != len(right):
            raise ValueError(f"different observation lengths at {prefix}")
        for index, (a, b) in enumerate(zip(left, right)):
            differences.extend(numeric_differences(a, b, f"{prefix}[{index}]"))
    elif isinstance(left, (int, float)) and isinstance(right, (int, float)):
        if left != right:
            differences.append(dict(field=prefix, previous=left, isolated_cpu=right, absolute_difference=abs(left - right)))
    elif left != right:
        differences.append(dict(field=prefix, previous=left, isolated_cpu=right,
                                absolute_difference=None, nonnumerical_value_changed=True))
    return differences


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous-job", type=Path, required=True)
    parser.add_argument("--cpu-job", type=Path, required=True)
    parser.add_argument("--cpu-runtime", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["PYTORCH_NVML_BASED_CUDA_CHECK"] = "1"
    runtime = args.cpu_runtime.resolve()
    sys.path.insert(0, str(runtime))
    import torch
    if not Path(torch.__file__).resolve().is_relative_to(runtime) or torch.cuda._is_compiled() or torch.version.cuda is not None:
        raise ValueError("comparison must run under the isolated CPU-only Torch")
    previous = json.loads((args.previous_job / "result.json").read_text(encoding="utf-8"))
    current = json.loads((args.cpu_job / "result.json").read_text(encoding="utf-8"))
    contract = ("status", "group", "seed", "condition", "optimizer_steps", "data_sha256", "schedule_sha256", "global_scale", "actor_updates", "routing_updates")
    for key in contract:
        if previous[key] != current[key]:
            raise ValueError(f"result contract mismatch {key}")
    if current["status"] != "COMPLETED" or current["optimizer_steps"] != 4000:
        raise ValueError("requires two complete 4000-step jobs")
    metric_differences = numeric_differences(previous["observations"], current["observations"])
    prediction_differences = numeric_differences(previous["validation_predictions"], current["validation_predictions"])
    tensors = [torch.load(path / "critic_copies.pt", map_location="cpu", weights_only=True)
               for path in (args.previous_job, args.cpu_job)]
    tensor_rows = []
    if set(tensors[0]) != set(tensors[1]):
        raise ValueError("critic pair schema mismatch")
    for critic in tensors[0]:
        if set(tensors[0][critic]) != set(tensors[1][critic]):
            raise ValueError("critic tensor schema mismatch")
        for key in tensors[0][critic]:
            a, b = tensors[0][critic][key], tensors[1][critic][key]
            if a.shape != b.shape or a.dtype != b.dtype:
                raise ValueError("critic tensor shape/dtype mismatch")
            delta = (a.double() - b.double()).abs()
            tensor_rows.append(dict(critic=critic, tensor=key, shape=list(a.shape),
                                    bit_exact=bool(torch.equal(a, b)), max_absolute_difference=float(delta.max()),
                                    mean_absolute_difference=float(delta.mean())))
    ranking = [r for r in metric_differences if any(k in r["field"] for k in ("spearman", "top1", "regret"))]
    result = dict(schema="isolated-cpu-critic-compatibility-v1", previous_job=str(args.previous_job.resolve()),
                  isolated_cpu_job=str(args.cpu_job.resolve()), torch_version=torch.__version__, torch_file=torch.__file__,
                  identical_input_contract=True, both_completed_4000_steps=True,
                  all_final_tensors_bit_exact=all(row["bit_exact"] for row in tensor_rows),
                  all_observations_numerically_exact=not metric_differences,
                  all_predictions_numerically_exact=not prediction_differences,
                  max_final_tensor_absolute_difference=max(row["max_absolute_difference"] for row in tensor_rows),
                  observation_difference_count=len(metric_differences), prediction_difference_count=len(prediction_differences),
                  ranking_metric_difference_count=len(ranking), tensor_comparisons=tensor_rows,
                  numerical_observation_differences=metric_differences,
                  numerical_prediction_differences=prediction_differences,
                  interpretation="Measures runtime differences; no numeric tolerance or scientific equivalence is silently assumed")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError("comparison evidence must not be overwritten")
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k.endswith("count") or k.startswith("all_") or k.startswith("max_")}))


if __name__ == "__main__":
    main()
