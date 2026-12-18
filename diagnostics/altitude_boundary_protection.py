"""Stdlib-only immutable-source inventory for the altitude evaluation experiment."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
WORKSPACE = REPO.parent
SOURCE = WORKSPACE / "results/periodic_20s/td3_dinkelbach/run-seed20260817-7fbf264-20261208T142204737628Z-8fcc0686"


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def protected_files() -> list[Path]:
    # Capture existing production modules, never the append-only live training history.
    files = list(REPO.glob("*.py"))
    files += [SOURCE / "resolved_config.json"]
    files += list((SOURCE / "checkpoints/models/ep_0200").rglob("*"))
    files += [WORKSPACE / "results/movement_diagnosis/formal_20261209_v6/diagnosis_metadata.json",
              WORKSPACE / "results/diagnosis_A_vs_range_progress/20261210_v1/report_zh_TW.md"]
    return sorted({path.resolve() for path in files if path.is_file()})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite source protection evidence: {args.output}")
    usage = shutil.disk_usage(WORKSPACE)
    now = datetime.now(timezone.utc).isoformat()
    if args.verify:
        before = json.loads(args.verify.read_text(encoding="utf-8"))
        observed = []
        for row in before["files"]:
            path = WORKSPACE / row["path"]
            observed.append(dict(path=row["path"], sha256=digest(path) if path.is_file() else None,
                                 unchanged=path.is_file() and digest(path) == row["sha256"]))
        result = dict(created_utc=now, verified_against=str(args.verify.resolve()),
                      checked_files=len(observed), all_unchanged=all(x["unchanged"] for x in observed),
                      free_disk_bytes=usage.free, files=observed)
    else:
        versions = {}
        for package in ("numpy", "torch", "scipy", "matplotlib", "pytest"):
            try:
                versions[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                versions[package] = None
        result = dict(created_utc=now, source_run=str(SOURCE), python=sys.version,
                      executable=sys.executable, platform=platform.platform(),
                      base_distribution_versions_without_import=versions,
                      version_note="Model execution uses separately proved isolated CPU runtime; base torch is never imported here.",
                      free_disk_bytes=usage.free, projected_maximum_output_bytes=8 * 2**30,
                      training_history_excluded="Live A CSV/JSONL and current training checkpoint are append-only or updated by the existing training process.",
                      files=[dict(path=str(path.relative_to(WORKSPACE)), size_bytes=path.stat().st_size,
                                  sha256=digest(path)) for path in protected_files()])
        if usage.free < result["projected_maximum_output_bytes"] * 2:
            raise RuntimeError("Less than twice the projected experiment output remains available")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "files"}, ensure_ascii=False))
    if args.verify and not result["all_unchanged"]:
        raise SystemExit("Source protection mismatch")


if __name__ == "__main__":
    main()
