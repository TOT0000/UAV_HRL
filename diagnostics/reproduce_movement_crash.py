"""Single-process feature ablation of one frozen 500-second movement case.

The native mode passes no DiagnosisController.  A local checkpoint fixture
contains identical neural tensors and only the frozen used lambda/mu scalars,
so the normal checkpoint loader supplies the same objective in all four modes.
No source run/checkpoint is modified; no mode performs any training update.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import time

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
MODES = ("native", "record", "snapshot", "branch")
SNAPSHOT_OPERATIONS = ("capture", "save", "load", "fork")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    # Windows readers may omit FILE_SHARE_DELETE for a few milliseconds.
    # Retry only that specific transient condition; never change the data.
    for attempt in range(6):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 5:
                raise
            time.sleep(.01 * (2 ** attempt))


def write_progress_mirror(path, event, warning_path):
    """The already flushed append-only movement journal is authoritative."""
    try:
        write_json(path, event)
        return True
    except PermissionError as error:
        warning = {"kind": "progress_mirror_sharing_violation", "completed_movement_steps": event["completed_movement_steps"],
                   "winerror": getattr(error, "winerror", None), "error": str(error),
                   "authoritative_record": "progress.jsonl movement record was flushed before mirror write"}
        with Path(warning_path).open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(warning, ensure_ascii=False) + "\n")
            handle.flush()
        return False


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def patch_metadata_reference(metadata, reference):
    """Patch only existing frozen runtime scalars, recording every changed path."""
    result = copy.deepcopy(metadata)
    changes = []
    mapping = {"current_dinkelbach_lambda": "lambda_ee", "current_mu_delay": "mu_delay", "lambda_cost": "lambda_cost"}

    def visit(value, path=()):
        if isinstance(value, dict):
            for key, item in value.items():
                if key in mapping and isinstance(item, (int, float)):
                    target = float(reference[mapping[key]])
                    if item != target:
                        changes.append({"path": ".".join((*path, key)), "before": item, "after": target})
                    value[key] = target
                else:
                    visit(item, (*path, key))
        elif isinstance(value, list):
            for index, item in enumerate(value):
                visit(item, (*path, str(index)))

    visit(result)
    for key in ("dinkelbach_state", "td3_delay_cost_state"):
        if key not in result.get("experiment", {}):
            raise ValueError(f"checkpoint lacks required runtime state: {key}")
    assert result["experiment"]["dinkelbach_state"]["current_dinkelbach_lambda"] == reference["lambda_ee"]
    assert result["experiment"]["td3_delay_cost_state"]["current_mu_delay"] == reference["mu_delay"]
    return result, changes


def tensor_hashes(value, torch, path=""):
    result = {}
    if isinstance(value, torch.Tensor):
        raw = value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
        result[path] = {"shape": list(value.shape), "dtype": str(value.dtype), "sha256": hashlib.sha256(raw).hexdigest()}
    elif isinstance(value, dict):
        for key, item in value.items():
            result.update(tensor_hashes(item, torch, path + "/" + str(key)))
    elif isinstance(value, (tuple, list)):
        for index, item in enumerate(value):
            result.update(tensor_hashes(item, torch, path + "/" + str(index)))
    return result


def prepare_fixture(job, directory, torch):
    directory = Path(directory).resolve()
    original = Path(job["movement_checkpoint"])
    if directory.parent.name != "models" or directory.parent.parent.name != "checkpoints":
        raise ValueError("fixture must preserve .../checkpoints/models/ep_NNNN layout for native provenance validation")
    if Path(job["routing_checkpoint"]).resolve() != original.resolve():
        raise ValueError("feature ablation uses a source case with its own paired routing checkpoint")
    originals = {str(original / name): sha256(original / name) for name in ("models.pt", "metadata.json")}
    identity = {"source_sha256": originals, "reference": job["reference"]}
    manifest_path = directory / "fixture_manifest.json"
    if manifest_path.exists():
        manifest = read_json(manifest_path)
        if manifest["identity"] != identity:
            raise ValueError("existing fixture has a different source/reference")
        for name, expected in manifest["fixture_sha256"].items():
            if sha256(directory / name) != expected:
                raise ValueError("existing evaluation fixture changed")
        return manifest
    directory.mkdir(parents=True, exist_ok=True)
    metadata_original = read_json(original / "metadata.json")
    fixture_run = directory.parent.parent.parent
    source_run = Path(job["run_directory"]).resolve()
    copied_manifests = []
    for segment in metadata_original.get("experiment", {}).get("training_manifest_segments", []):
        relative = Path(segment["manifest_path"])
        source_manifest = (source_run / relative).resolve()
        target_manifest = (fixture_run / relative).resolve()
        if not source_manifest.is_relative_to(source_run) or not target_manifest.is_relative_to(fixture_run):
            raise ValueError("manifest provenance must remain inside its run root")
        target_manifest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_manifest, target_manifest)
        digest = sha256(source_manifest)
        if sha256(target_manifest) != digest:
            raise AssertionError("fixture training manifest copy changed content")
        copied_manifests.append({"source": str(source_manifest), "fixture": str(target_manifest), "sha256": digest})
    payload = torch.load(original / "models.pt", map_location="cpu", weights_only=False)
    before_tensors = tensor_hashes(payload, torch)
    prior_lambda = payload["ddqn"]["constraint_state"]["lambda_cost"]
    payload["ddqn"]["constraint_state"]["lambda_cost"] = float(job["reference"]["lambda_cost"])
    metadata, changes = patch_metadata_reference(metadata_original, job["reference"])
    torch.save(payload, directory / "models.pt")
    write_json(directory / "metadata.json", metadata)
    after_tensors = tensor_hashes(torch.load(directory / "models.pt", map_location="cpu", weights_only=False), torch)
    if not before_tensors or before_tensors != after_tensors:
        raise AssertionError("derived fixture changed neural tensors")
    if any(sha256(path) != digest for path, digest in originals.items()):
        raise AssertionError("source checkpoint changed during fixture construction")
    manifest = {"schema": "movement-native-repro-fixture-v1", "identity": identity,
                "fixture_directory": str(directory), "tensor_hashes": before_tensors,
                "all_neural_tensors_identical": True, "source_files_unchanged": True,
                "training_manifest_copies": copied_manifests,
                "metadata_changes": changes,
                "model_non_tensor_changes": [{"path": "ddqn.constraint_state.lambda_cost", "before": prior_lambda,
                                               "after": payload["ddqn"]["constraint_state"]["lambda_cost"]}],
                "fixture_sha256": {name: sha256(directory / name) for name in ("models.pt", "metadata.json")}}
    write_json(manifest_path, manifest)
    return manifest


class SnapshotOperationGuard:
    """Count real snapshot operations and reject disabled operations at entry."""
    def __init__(self, snapshot_class, allowed, output):
        self.snapshot_class = snapshot_class
        self.allowed = set(allowed)
        self.output = Path(output)
        self.counts = {name: 0 for name in SNAPSHOT_OPERATIONS}
        self.originals = {}

    def __enter__(self):
        guard = self
        for name in SNAPSHOT_OPERATIONS:
            descriptor = vars(self.snapshot_class)[name]
            self.originals[name] = descriptor
            original = getattr(self.snapshot_class, name)
            if isinstance(descriptor, classmethod):
                def wrapper(cls, *args, _name=name, _original=original, **kwargs):
                    guard.before(_name)
                    return _original(*args, **kwargs)
                replacement = classmethod(wrapper)
            else:
                def wrapper(*args, _name=name, _original=original, **kwargs):
                    guard.before(_name)
                    return _original(*args, **kwargs)
                replacement = wrapper
            setattr(self.snapshot_class, name, replacement)
        self.persist()
        return self

    def before(self, name):
        self.counts[name] += 1
        self.persist()
        if name not in self.allowed:
            raise AssertionError(f"snapshot operation is truly disabled in this mode: {name}")

    def persist(self):
        write_json(self.output, {"allowed_operations": sorted(self.allowed), "calls": self.counts})

    def __exit__(self, *exception):
        for name, descriptor in self.originals.items():
            setattr(self.snapshot_class, name, descriptor)
        self.persist()


def make_controller_classes(base, snapshot_class, runtime_keys, np, torch):
    class RecordController(base):
        def __init__(self, job):
            if job.get("snapshot_path") or job.get("snapshot_times"):
                raise ValueError("record-only controller cannot be configured with snapshot work")
            super().__init__(job)

        def restore_runtime(self, context):
            return None

        def observe_boundary(self, context):
            return None

    class StorageController(base):
        def restore_runtime(self, context):
            if self.snapshot is not None:
                raise AssertionError("storage-only mode cannot restore a snapshot")
            return None

        def observe_boundary(self, context):
            interval = int(context["interval"])
            mask = context["current_movement_mask"]
            if not self.pending_capture or interval < self.pending_capture[0] or not bool(mask.any()):
                return
            requested = self.pending_capture.pop(0)
            graph = {key: context[key] for key in runtime_keys}
            graph.update(interval=interval, episode=int(context["episode"]), state=context["state"].copy(),
                         current_movement_mask=mask.copy(), _python_rng_state=random.getstate(),
                         _numpy_rng_state=np.random.get_state(), _torch_rng_state=torch.get_rng_state(),
                         _diagnosis_statistics=copy.deepcopy(self.stats))
            source = {"scenario_id": context["scenario_id"], "scenario_index": int(context["episode"]),
                      "requested_time_seconds": int(requested), "actual_time_seconds": interval,
                      "selection_rule": "predeclared source time, first subsequent active decision", "group": self.job["group"],
                      "checkpoint_episode": self.job["checkpoint_episode"]}
            snapshot = snapshot_class.capture(graph, source=source)
            path = self.output / f"snapshot_t{interval:04d}.pkl.gz"
            snapshot.save(path, compress=True)
            self.snapshots.append({"snapshot_path": str(path), "snapshot_digest": snapshot.digest(), **source})

    class BranchController(base):
        def observe_boundary(self, context):
            if self.pending_capture:
                raise AssertionError("branch restoration must not capture additional snapshots")
            if int(context["interval"]) == self.start_interval:
                np.testing.assert_array_equal(context["state"], self.restored_state)
                np.testing.assert_array_equal(context["current_movement_mask"], self.restored_mask)

        def restore_runtime(self, context):
            restored = super().restore_runtime(context)
            if restored is None:
                raise AssertionError("branch mode requires a snapshot")
            if self.job["candidate_id"] == "actor":
                self.first_action = self.agent.select_action(restored["state"], add_noise=False, noise_std=0.0)
            else:
                candidate = int(self.job["candidate_id"].split("_")[1])
                requested = int(self.snapshot.source["requested_time_seconds"])
                generator = np.random.default_rng(np.random.SeedSequence([
                    int(self.job["candidate_seed"]), int(self.job["scenario_index"]), requested]))
                for _ in range(candidate):
                    self.first_action = generator.uniform(-1.0, 1.0, size=48).astype(np.float32)
            return restored

    return RecordController, StorageController, BranchController


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan-dir", type=Path, required=True)
    parser.add_argument("--source-index", type=int, default=2)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fixture-dir", type=Path)
    parser.add_argument("--snapshot-path", type=Path)
    parser.add_argument("--candidate-id", choices=("actor", "random_1", "random_2", "random_3", "random_4"), default="actor")
    parser.add_argument("--cuda-check", choices=("runtime", "nvml"), default="runtime",
                        help="explicit causal switch before any ML import; runtime reproduces old CUDA runtime availability check")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args(argv)
    if args.mode == "branch" and args.snapshot_path is None:
        parser.error("branch mode requires --snapshot-path")
    if args.mode != "branch" and args.snapshot_path is not None:
        parser.error("snapshot restoration is disabled outside branch mode")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / "result.json").exists():
        raise ValueError("use a new output directory for every real repetition; cached execution is not a rerun")
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["PYTORCH_NVML_BASED_CUDA_CHECK"] = "1" if args.cuda_check == "nvml" else "0"
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    plan = read_json(args.plan_dir / "diagnosis_plan.json")
    job = copy.deepcopy(plan["source_jobs"][args.source_index])
    if int(job["episode_seconds"]) != 500:
        raise ValueError("crash reproduction must use the original full 500-second horizon")
    original_job = copy.deepcopy(job)
    fixture = (args.fixture_dir or output.parent / f"evaluation_fixture_source_{args.source_index:03d}" /
               "checkpoints" / "models" / f"ep_{int(job['checkpoint_episode']):04d}").resolve()
    manifest_data = read_json(job["manifest_path"])
    case = {"schema": "movement-crash-feature-ablation-v1", "pid": os.getpid(),
            "harness_source_sha256": sha256(__file__),
            "phase_monitor_source_sha256": sha256(REPO / "diagnostics/movement_phase_monitor.py"),
            "started_at": datetime.now(timezone.utc).isoformat(), "mode": args.mode,
            "argv": sys.argv, "original_job": original_job,
            "scenario": manifest_data["episodes"][int(job["scenario_index"])] ,
            "feature_switches": {"diagnostic_controller": args.mode != "native", "diagnosis_reward_components": args.mode != "native",
                                 "snapshot_capture": args.mode == "snapshot", "snapshot_save": args.mode == "snapshot",
                                 "snapshot_load": args.mode == "branch", "snapshot_fork": args.mode == "branch",
                                 "candidate_first_action": args.mode == "branch", "native_existing_reward_sink": True,
                                 "native_existing_transition_observer": True},
            "environment": {key: os.environ.get(key) for key in ("CUDA_VISIBLE_DEVICES", "PYTORCH_NVML_BASED_CUDA_CHECK", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "PYTHONFAULTHANDLER")},
            "versions": {package: importlib.metadata.version(package) for package in ("numpy", "torch", "scipy")},
            "python": sys.version, "status": "IMPORTING"}
    write_json(output / "case.json", case)
    # Both switches have been set explicitly above, before these ML imports.
    import numpy as np
    import torch
    from HRL_task_aware import train
    from experiment_config import MethodSpec
    from movement_diagnosis_runner import DiagnosisController, _config
    from movement_diagnosis_snapshot import EvaluationSnapshot
    from movement_diagnosis_runtime import DIAGNOSTIC_RUNTIME_KEYS
    from scenario_manifest import ScenarioManifest
    from diagnostics.movement_phase_monitor import monitor_phases
    torch.set_num_threads(int(job.get("torch_threads", 1)))
    case["fixture"] = prepare_fixture(job, fixture, torch)
    case["status"] = "PREPARED"
    write_json(output / "case.json", case)
    if args.prepare_only:
        return 0
    job.update(movement_checkpoint=str(fixture), routing_checkpoint=str(fixture), job_directory=str(output))
    if args.mode != "snapshot":
        job["snapshot_times"] = []
    if args.mode == "branch":
        job.update(snapshot_path=str(args.snapshot_path.resolve()), candidate_id=args.candidate_id, kind="candidate")
    classes = make_controller_classes(DiagnosisController, EvaluationSnapshot, DIAGNOSTIC_RUNTIME_KEYS, np, torch)
    controller_class = dict(zip(("record", "snapshot", "branch"), classes)).get(args.mode)
    allowed = {"snapshot": {"capture", "save"}, "branch": {"load", "fork"}}.get(args.mode, set())
    source_config = read_json(Path(job["run_directory"]) / "resolved_config.json")["training_config"]
    config = _config(job, source_config)
    source_sha = case["fixture"]["identity"]["source_sha256"]
    rewards, transitions, episodes = [], [], []
    started = time.monotonic()
    progress_file = (output / "progress.jsonl").open("w", encoding="utf-8", buffering=1)
    reward_file = (output / "reward_steps.jsonl").open("w", encoding="utf-8", buffering=1)

    def record_reward(record):
        rewards.append(record)
        reward_file.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        reward_file.flush()
        if controller is not None:
            controller.record_reward(record)
        phase.mark_movement(record)

    def transition(record):
        transitions.append({key: np.asarray(record[key]).copy() for key in (
            "state", "replay_policy_command_action", "actual_executed_normalized_action", "actual_all_controller_normalized_action",
            "actual_displacement_m", "current_movement_mask", "next_movement_mask", "next_state", "done")})
        step = int(record["movement_step"]) + 1
        event = {"pid": os.getpid(), "stage": "movement_interval_completed", "completed_movement_steps": step,
                 "last_completed_movement_interval": step - 1, "routing_slot_note": "exact slot available in phase monitor, not inferred from movement time",
                 "wall_seconds": time.monotonic() - started, "terminal": bool(record["done"]),
                 "lambda_ee": record["lambda_EE"], "mu_delay": record["mu_delay"]}
        progress_file.write(json.dumps(event, ensure_ascii=False) + "\n")
        progress_file.flush()
        write_progress_mirror(output / "progress.json", event, output / "observer_warnings.jsonl")

    with monitor_phases(output / "phase") as phase, SnapshotOperationGuard(EvaluationSnapshot, allowed, output / "snapshot_operations.json") as operation_guard:
        controller = controller_class(job) if controller_class else None
        case["status"] = "RUNNING"
        write_json(output / "case.json", case)
        try:
            result = train(config, scenario_manifest=ScenarioManifest.load(job["manifest_path"]), method_spec=MethodSpec(),
                           evaluation=True, checkpoint_dir=str(fixture), mutual_next_hop_guard=True,
                           diagnostic_controller=controller, evaluation_episode_indices=(int(job["scenario_index"]),),
                           reward_step_record_sink=record_reward, transition_observer=transition, episode_observer=episodes.append)
            if not transitions or not bool(transitions[-1]["done"]) or int(rewards[-1]["movement_interval_index"]) != 499:
                raise AssertionError("case did not reach the original true 500-second terminal")
            if not all(result["evaluation_invariants"].values()):
                raise AssertionError("evaluation modified learning state")
            if any(sha256(path) != digest for path, digest in source_sha.items()):
                raise AssertionError("source checkpoint bytes changed")
            np.savez_compressed(output / "trajectory.npz", **{key: np.asarray([row[key] for row in transitions]) for key in transitions[0]})
            summary = {"status": "COMPLETED", "mode": args.mode, "pid": os.getpid(), "terminal": True,
                       "harness_source_sha256": case["harness_source_sha256"],
                       "original_horizon_seconds": 500, "start_interval": 0 if controller is None else controller.start_interval,
                       "recorded_movement_intervals": len(transitions), "last_completed_movement_interval": 499,
                       "evaluation_invariants": result["evaluation_invariants"], "snapshot_operations": operation_guard.counts,
                       "snapshots": [] if controller is None else controller.snapshots,
                       "episode": episodes[0], "source_checkpoint_sha256_after": {path: sha256(path) for path in source_sha},
                       "fixture": case["fixture"], "wall_seconds": time.monotonic() - started,
                       "prefix_complete_mbits": 0.0 if controller is None else float(getattr(controller, "prefix_B", 0.0)),
                       "prefix_energy_j": 0.0 if controller is None else float(getattr(controller, "prefix_E", 0.0)),
                       "prefix_reward": 0.0 if controller is None else float(getattr(controller, "prefix_reward", 0.0)),
                       "tail_complete_mbits": math.fsum(row["B_Mbit"] for row in rewards),
                       "tail_energy_j": math.fsum(row["E_move_J"] for row in rewards),
                       "tail_reward": math.fsum(row["final_training_reward"] for row in rewards),
                       "reference": job["reference"]}
            write_json(output / "result.json", summary)
            print(json.dumps({"status": "COMPLETED", "mode": args.mode, "output": str(output), "intervals": len(transitions)}), flush=True)
            case["status"] = "COMPLETED"
        except BaseException as error:
            case.update(status="FAILED", error_type=type(error).__name__, error=str(error))
            raise
        finally:
            progress_file.close()
            reward_file.close()
            write_json(output / "case.json", case)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
