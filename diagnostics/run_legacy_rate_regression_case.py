"""Native 500-second, no-update evaluation using baseline or current sources."""
from __future__ import annotations
import argparse
import hashlib
import importlib
import json
from pathlib import Path
import runpy
import sys


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("baseline", "current"), required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--plan-dir", type=Path, required=True)
    args = parser.parse_args()
    import torch
    if torch.cuda._is_compiled() or torch.version.cuda is not None:
        raise RuntimeError("run through the isolated CPU Torch launcher")
    repo = Path(__file__).resolve().parents[1]
    archive = args.baseline.resolve()
    sys.path.insert(0, str(repo))
    if args.variant == "baseline":
        sys.path.insert(0, str(archive))
    expected = archive if args.variant == "baseline" else repo
    hrl = importlib.import_module("HRL_task_aware")
    if Path(hrl.__file__).resolve() != expected / "HRL_task_aware.py":
        raise RuntimeError("regression imported the wrong HRL source")
    imported = {}
    for path in archive.glob("*.py"):
        module = sys.modules.get(path.stem)
        if module is not None:
            actual = Path(module.__file__).resolve()
            if actual != expected / path.name:
                raise RuntimeError(f"mixed archived/current source: {path.name}: {actual}")
            imported[path.stem] = dict(file=str(actual), sha256_at_import=sha(actual))
    routing_factory = importlib.import_module("routing_agents")
    imported["routing_agents"] = dict(file=routing_factory.__file__, sha256_at_import=sha(routing_factory.__file__),
                                     shared_current_factory=True,
                                     limitation="factory was not in original14-source archive; legacy branch is shared")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    provenance = dict(variant=args.variant, torch_version=torch.__version__, torch_file=torch.__file__,
                      archived_source_count=len(list(archive.glob("*.py"))), source_modules=imported,
                      horizon_seconds=500, evaluation=True, exploration=False)
    (output / "regression_source_origins.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    sys.argv = [str(repo / "diagnostics/reproduce_movement_crash.py"), "--plan-dir", str(args.plan_dir.resolve()),
                "--source-index", "2", "--mode", "native", "--output-dir", str(output), "--cuda-check", "nvml"]
    try:
        runpy.run_path(sys.argv[0], run_name="__main__")
    except SystemExit as error:
        if error.code not in (None, 0):
            raise
    for row in imported.values():
        row["source_bytes_stable_during_case"] = sha(row["file"]) == row["sha256_at_import"]
    provenance["completed"] = True
    (output / "regression_source_origins.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
