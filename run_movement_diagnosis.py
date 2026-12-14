"""Run paired frozen-policy and same-state critic-ranking diagnostics.

This command performs evaluations only. Existing training outputs are read-only.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import copy
from datetime import datetime, timedelta, timezone
import hashlib
import io
import json
import math
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
import time

# Keep diagnostic inference off the GPU occupied by the user's live learners.
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
# A hidden GPU still lets the default availability check initialize its driver.
# These CPU-only evaluations use PyTorch's NVML check before importing torch.
os.environ["PYTORCH_NVML_BASED_CUDA_CHECK"] = "1"
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

from movement_diagnosis_runner import file_sha256, run_job, write_json
from scenario_manifest import ScenarioManifest, generate_manifest


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RUNS = {
    "A": ROOT / "results/periodic_20s/td3_dinkelbach/run-seed20260817-7fbf264-20261208T142204737628Z-8fcc0686",
    "D": ROOT / "results/movement_ablation/D/td3_dinkelbach/run-seed20260817-7fbf264-20261208T170740947765Z-5b00ff7a",
}
ACTIVE_OUTPUT_DIRECTORY = None


def _read_history(run):
    for _ in range(20):
        before = json.loads((run / "training_history_commit.json").read_text(encoding="utf-8"))
        raw = (run / "training_history.csv").read_bytes()
        after = json.loads((run / "training_history_commit.json").read_text(encoding="utf-8"))
        if before == after and hashlib.sha256(raw).hexdigest() == after["csv_sha256"]:
            rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
            assert len(rows) == after["row_count"]
            return rows, after
        time.sleep(0.05)
    raise RuntimeError(f"could not read committed training history: {run}")


def _checkpoints(run):
    return {int(path.name[3:]): path for path in (run / "checkpoints/models").glob("ep_*")
            if (path / "models.pt").is_file() and (path / "metadata.json").is_file()}


def _reference(run, checkpoint, *, last_update=False):
    metadata = json.loads((checkpoint / "metadata.json").read_text(encoding="utf-8"))
    experiment = metadata["experiment"]
    delay = experiment["td3_delay_cost_state"]
    history, commit = _read_history(run)
    episode = int(metadata["episode"]) + 1
    row = history[episode - 1]
    mu = float(experiment["formal_config"].get("td3_delay_cost_initial_mu", 0.0))
    before_last = None
    for record in history[:episode]:
        before_last = mu
        eligible = int(record["system_eligible_packets"])
        if eligible:
            mu = max(0.0, mu + float(delay["eta_delay"]) * (
                int(record["system_violated_packets"]) / eligible - float(delay["target_probability"])))
    if not math.isclose(mu, float(delay["current_mu_delay"]), rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError("reconstructed movement dual disagrees with checkpoint state")
    return {
        "lambda_ee": float(row["dinkelbach_lambda_used"] if last_update else experiment["lambda_ee"]),
        "mu_delay": before_last if last_update else mu,
        "lambda_cost": float(row["lambda_cost_used"] if last_update else row["lambda_cost_after_episode"]),
        "cost_scale_packets": float(delay["cost_scale_packets"]),
        "weights": dict(experiment["effective_movement_constraint_penalty_weights"]),
        "source_checkpoint": str(checkpoint), "source_episode": episode,
        "parameter_time": "last_critic_update_episode_used" if last_update else "checkpoint_after_episode",
        "mu_reconstruction_verified": True, "history_transaction_id": commit["transaction_id"],
        "after_lambda_ee": float(experiment["lambda_ee"]), "after_mu_delay": mu,
    }


def _write_jsonl(path, rows):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def _source_hashes():
    repo = ROOT / "UAV_HRL"
    paths = list(repo.glob("*.py"))
    chunk_driver = repo / "diagnostics/chunked_movement_diagnosis.py"
    if chunk_driver.exists():
        paths.append(chunk_driver)
    return {str(path.relative_to(repo)): file_sha256(path) for path in sorted(paths)}


def prepare(args, output):
    if (output / "diagnosis_plan.json").exists():
        saved_metadata = json.loads((output / "diagnosis_metadata.json").read_text(encoding="utf-8"))
        if saved_metadata["source_code_sha256"] != _source_hashes():
            raise RuntimeError("diagnostic source code changed; use a new output directory to avoid mixing cached simulation versions")
        return json.loads((output / "diagnosis_plan.json").read_text(encoding="utf-8"))
    if args.plan_from is not None:
        original = args.plan_from.resolve()
        plan = json.loads((original / "diagnosis_plan.json").read_text(encoding="utf-8"))
        metadata = json.loads((original / "diagnosis_metadata.json").read_text(encoding="utf-8"))
        metadata = copy.deepcopy(metadata)
        metadata["frozen_plan_source"] = {"directory": str(original), "created_at": metadata["created_at"],
                                          "reason": "preserve the originally selected scenarios/checkpoints across execution-backend retries"}
        metadata["created_at"] = datetime.now(timezone(timedelta(hours=8))).isoformat()
        metadata["source_code_sha256"] = _source_hashes()
        metadata["execution_status"] = "PREPARED"
        metadata["verification"] = {"no_training_updates": False, "reward_reconciled": False, "snapshot_replay": False}
        for key in ("failure", "checkpoint_sha256_after", "snapshot_replay_verification", "exogenous_pairing_verification"):
            metadata.pop(key, None)
        for path, expected in metadata["checkpoint_sha256_before"].items():
            if file_sha256(path) != expected:
                raise RuntimeError("a frozen source checkpoint changed")
        manifest = ScenarioManifest.load(original / "scenario_manifest.json")
        manifest.save_atomic(output / "scenario_manifest.json")
        metadata["manifest"]["path"] = str(output / "scenario_manifest.json")
        fingerprint = hashlib.sha256(json.dumps(metadata["source_code_sha256"], sort_keys=True).encode()).hexdigest()
        for job in plan["policy_jobs"] + plan["source_jobs"]:
            job["manifest_path"] = str(output / "scenario_manifest.json")
            job["job_directory"] = str(output / Path(job["job_directory"]).relative_to(original))
            job["simulation_code_fingerprint"] = fingerprint
        plan["workers"] = args.workers
        write_json(output / "diagnosis_metadata.json", metadata)
        write_json(output / "diagnosis_plan.json", plan)
        return plan
    runs = {"A": Path(args.run_a).resolve(), "D": Path(args.run_d).resolve()}
    available = {group: _checkpoints(run) for group, run in runs.items()}
    common = sorted(set(available["A"]) & set(available["D"]))
    if not common:
        raise FileNotFoundError("no interface-compatible common A/D checkpoint is available")
    requested = sorted(set(args.checkpoint_episodes + [common[-1]]))
    selected = {group: [ep for ep in requested if ep in paths] for group, paths in available.items()}
    if 200 not in common:
        ranking_episode = min(common, key=lambda ep: (abs(ep - 200), -ep))
    else:
        ranking_episode = 200
    if args.smoke:
        selected = {group: [ranking_episode] for group in runs}
    shared_router = available["A"][ranking_episode]
    reference = _reference(runs["A"], shared_router)
    count = 2 if args.smoke else args.scenarios
    horizon = 12 if args.smoke else args.episode_seconds
    if not args.smoke and horizon != 500:
        raise ValueError("formal critic diagnostics must keep the original 500-second terminal; use --smoke for a short engineering check")
    snapshot_times = [3, 8] if args.smoke else args.snapshot_times
    snapshot_scenes = [0] if args.smoke else args.snapshot_scenario_indices
    if any(index < 0 or index >= count for index in snapshot_scenes):
        raise ValueError("snapshot scenario indices must fall inside the fixed manifest")
    if any(t < 0 or t >= horizon for t in snapshot_times):
        raise ValueError("snapshot time must precede episode terminal")
    manifest = generate_manifest("validation", args.manifest_seed, count, balanced_num_gt=True)
    manifest.save_atomic(output / "scenario_manifest.json")
    checkpoints = {}
    fingerprints = {}
    for group in runs:
        checkpoints[group] = {}
        for ep in sorted(set(selected[group] + [ranking_episode])):
            checkpoint = available[group][ep]
            metadata = json.loads((checkpoint / "metadata.json").read_text(encoding="utf-8"))
            assert metadata["routing_state_dim"] == 143
            assert metadata["joint_action_dim"] == 48
            item = {"path": str(checkpoint), "episode": ep,
                    "last_update_reference": _reference(runs[group], checkpoint, last_update=True),
                    "after_reference": _reference(runs[group], checkpoint),
                    "movement_gamma": float(metadata["movement_agent_gamma"]),
                    "encoding": metadata.get("movement_critic_action_encoding", "raw_heading"),
                    "actor_had_controlled_environment": ep * 500 > 10000}
            checkpoints[group][str(ep)] = item
            for filename in ("models.pt", "metadata.json"):
                path = checkpoint / filename
                fingerprints[str(path)] = file_sha256(path)
    metadata = {
        "schema_version": "movement-critic-reward-diagnosis-v1",
        "created_at": datetime.now(timezone(timedelta(hours=8))).isoformat(),
        "smoke": args.smoke, "execution_status": "PREPARED", "sources": {k: str(v) for k, v in runs.items()},
        "checkpoints": checkpoints, "available_checkpoint_episodes": {g: sorted(v) for g, v in available.items()},
        "missing_requested_checkpoint_episodes": {g: [ep for ep in requested if ep not in v] for g, v in available.items()},
        "latest_common_checkpoint_at_preparation": common[-1], "ranking_checkpoint_episode": ranking_episode,
        "reference": reference, "routing_checkpoint": str(shared_router),
        "routing_selection_reason": "A checkpoint nearest ep200; same 143D safe-DDQN interface; common network and after-episode dual for all test1 policies",
        "manifest": {"path": str(output / "scenario_manifest.json"), "content_hash": manifest.content_hash,
                     "seed": args.manifest_seed, "split": "validation", "count": count,
                     "roi_counts": dict(Counter(int(e["num_GT"]) for e in manifest.episodes))},
        "episode_seconds": horizon, "random_action_seeds": args.random_action_seeds,
        "candidate_seed": args.candidate_seed, "snapshot_times": snapshot_times,
        "snapshot_scenario_indices": snapshot_scenes,
        "snapshot_selection_rule": "predeclared six source scenes and four times per model, independently of Q, EE or outcome; first subsequent active decision if the requested boundary has no controlled UAV",
        "source_code_sha256": _source_hashes(), "checkpoint_sha256_before": fingerprints,
        "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, text=True).strip(),
        "worktree_status": subprocess.check_output(["git", "status", "--short"], cwd=Path(__file__).parent, text=True).splitlines(),
        "verification": {"no_training_updates": False, "reward_reconciled": False, "snapshot_replay": False},
        "limitations": [
            "Critic ranking's main continuation is deterministic online actor; TD3 trains bootstrapped targets using a lagged target actor plus clipped smoothing noise. Absolute errors are descriptive, not an exact Q ground-truth claim.",
            "A/D gamma is 1 and the original full episode horizon is a true done transition; full formal tail rollouts require no critic-valued tail correction.",
            "The smoke uses a shortened horizon and fewer scenes; its values are engineering checks, not evidence about trained policy quality.",
            "Counterfactual samples within one snapshot and multiple snapshots of one scene are dependent; analysis clusters by source scenario.",
            "Channel RNG states and SR trajectories are checked across scene-paired policies; geometry-dependent actual capacities may differ legitimately.",
        ],
    }
    write_json(output / "diagnosis_metadata.json", metadata)
    base = {"manifest_path": str(output / "scenario_manifest.json"), "scenario_count": count,
            "episode_seconds": horizon, "training_seed": args.training_seed, "torch_threads": args.torch_threads,
            "candidate_seed": args.candidate_seed,
            "simulation_code_fingerprint": hashlib.sha256(json.dumps(metadata["source_code_sha256"], sort_keys=True).encode()).hexdigest()}
    policy_jobs = []
    source_jobs = []
    for group, episodes in selected.items():
        for ep in episodes:
            for scene in range(count):
                policy_id = f"{group}_ep{ep:04d}"
                policy_jobs.append({**base, "kind": "policy", "group": group, "policy": "actor", "policy_id": policy_id,
                                    "checkpoint_episode": ep, "scenario_index": scene, "run_directory": str(runs[group]),
                                    "movement_checkpoint": str(available[group][ep]), "routing_checkpoint": str(shared_router),
                                    "reference": reference, "job_directory": str(output / "jobs" / f"{policy_id}_scene{scene:03d}")})
    for seed in args.random_action_seeds:
        for scene in range(count):
            policy_jobs.append({**base, "kind": "policy", "group": "random", "policy": "random", "policy_id": "random",
                                "checkpoint_episode": None, "scenario_index": scene, "action_seed": seed,
                                "run_directory": str(runs["A"]), "movement_checkpoint": str(shared_router),
                                "routing_checkpoint": str(shared_router), "reference": reference,
                                "job_directory": str(output / "jobs" / f"random_seed{seed}_scene{scene:03d}")})
    for group in runs:
        checkpoint = available[group][ranking_episode]
        for scene in snapshot_scenes:
            source_jobs.append({**base, "kind": "snapshot_source", "group": group, "policy": "actor",
                                "policy_id": f"{group}_ep{ranking_episode:04d}_own_routing", "checkpoint_episode": ranking_episode,
                                "scenario_index": scene, "run_directory": str(runs[group]),
                                "movement_checkpoint": str(checkpoint), "routing_checkpoint": str(checkpoint),
                                "reference": checkpoints[group][str(ranking_episode)]["last_update_reference"],
                                "snapshot_times": snapshot_times,
                                "job_directory": str(output / "jobs" / f"source_{group}_scene{scene:03d}")})
    plan = {"policy_jobs": policy_jobs, "source_jobs": source_jobs,
            "workers": args.workers, "smoothing_seeds": args.smoothing_seeds, "smoke": args.smoke}
    write_json(output / "diagnosis_plan.json", plan)
    return plan


def execute_jobs(jobs, workers, phase, output):
    results = []
    if not jobs:
        return results
    started = time.monotonic()
    print(json.dumps({"phase": phase, "jobs": len(jobs), "workers": workers}), flush=True)
    if workers == 1:
        for job in jobs:
            result = run_job(job)
            results.append(result)
            progress = {"phase": phase, "completed": len(results), "total": len(jobs),
                        "elapsed_seconds": time.monotonic() - started, "last_job": job["job_directory"],
                        "last_job_seconds": result["wall_seconds"]}
            write_json(output / "progress.json", progress)
            print(json.dumps(progress), flush=True)
        return sorted(results, key=lambda row: row["job_directory"])
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as executor:
        futures = {executor.submit(run_job, job): job for job in jobs}
        for future in as_completed(futures):
            job = futures[future]
            try:
                result = future.result()
            except BaseException as error:
                write_json(output / "last_failure.json", {"phase": phase, "job": job, "type": type(error).__name__, "error": str(error)})
                for pending in futures:
                    pending.cancel()
                raise
            results.append(result)
            progress = {"phase": phase, "completed": len(results), "total": len(jobs),
                        "elapsed_seconds": time.monotonic() - started, "last_job": job["job_directory"],
                        "last_job_seconds": result["wall_seconds"]}
            write_json(output / "progress.json", progress)
            print(json.dumps(progress), flush=True)
    return sorted(results, key=lambda row: row["job_directory"])


def _cached_results(jobs):
    return [json.loads((Path(job["job_directory"]) / "result.json").read_text(encoding="utf-8")) for job in jobs]


def candidate_jobs(sources, source_jobs, *, sensitivity=False, smoothing_seeds=()):
    lookup = {str(job["job_directory"]): job for job in source_jobs}
    jobs = []
    chosen_groups = set()
    for source in sources:
        parent = lookup[source["job_directory"]]
        for snapshot in source["snapshots"]:
            if sensitivity:
                if snapshot["actual_time_seconds"] != max(parent["snapshot_times"]) or source["group"] in chosen_groups:
                    continue
                chosen_groups.add(source["group"])
            seeds = smoothing_seeds if sensitivity else (None,)
            for seed in seeds:
                for candidate in snapshot["candidates"]:
                    folder = f'{snapshot["snapshot_id"]}_{candidate["candidate_id"]}'
                    if sensitivity:
                        folder += f"_smooth{seed}"
                    job = {**parent, **candidate, "kind": "sensitivity" if sensitivity else "candidate",
                           "snapshot_times": [], "snapshot_id": snapshot["snapshot_id"],
                           "snapshot_path": snapshot["snapshot_path"], "source_job_directory": source["job_directory"],
                           "continuation_policy": "target_smoothed" if sensitivity else "deterministic_actor",
                           "job_directory": str(Path(parent["job_directory"]).parent / folder)}
                    if seed is not None:
                        job["smoothing_seed"] = seed
                    jobs.append(job)
    return jobs


def verify_replays(candidates, candidate_plan):
    jobs = {job["job_directory"]: job for job in candidate_plan}
    verified = {}
    for row in candidates:
        if row["candidate_id"] != "actor":
            continue
        job = jobs[row["job_directory"]]
        with np.load(Path(job["source_job_directory"]) / "trajectory.npz") as original, np.load(row["trajectory_path"]) as replay:
            indices = np.flatnonzero(original["interval"] >= row["branch_time_seconds"])
            for name in original.files:
                np.testing.assert_array_equal(original[name][indices], replay[name], err_msg=f'{row["snapshot_id"]}: {name}')
        source = json.loads((Path(job["source_job_directory"]) / "result.json").read_text(encoding="utf-8"))
        for key in ("episode_B_mbit", "episode_energy_j", "complete_ee_mbit_per_j", "system_eligible_packets", "system_violated_packets", "dvp"):
            if source[key] != row[key]:
                raise AssertionError(f'{row["snapshot_id"]}: prefix/whole-episode {key} differs from source')
        if not math.isclose(row["prefix_B_mbit"] + row["B_mbit"], row["episode_B_mbit"], rel_tol=1e-12, abs_tol=1e-8):
            raise AssertionError("snapshot prefix and suffix complete data do not reconcile")
        if not math.isclose(row["prefix_energy_j"] + row["energy_j"], row["episode_energy_j"], rel_tol=1e-12, abs_tol=1e-6):
            raise AssertionError("snapshot prefix and suffix movement energy do not reconcile")
        verified[row["snapshot_id"]] = True
    for row in candidates:
        row["snapshot_replay_verified"] = bool(verified.get(row["snapshot_id"], False))
        write_json(Path(row["job_directory"]) / "result.json", row)
    if len(verified) != len({row["snapshot_id"] for row in candidates}):
        raise AssertionError("some snapshot has no verified deterministic actor continuation")
    return {"verified_snapshot_count": len(verified), "all_actor_replays_exact": all(verified.values())}


def verify_exogenous(rows):
    scenes = defaultdict(list)
    for row in rows:
        scenes[row["scenario_id"]].append(row)
    checked = 0
    sr_differences = []
    for scene_rows in scenes.values():
        reference = scene_rows[0]
        with np.load(reference["trajectory_path"]) as expected:
            for row in scene_rows[1:]:
                with np.load(row["trajectory_path"]) as actual:
                    np.testing.assert_array_equal(expected["exogenous_rng_digest"], actual["exogenous_rng_digest"])
                    if not np.array_equal(expected["sr_positions"], actual["sr_positions"]):
                        distances = np.linalg.norm(expected["sr_positions"] - actual["sr_positions"], axis=-1)
                        changed = np.flatnonzero(np.any(distances > 0.0, axis=1))
                        sr_differences.append({"scenario_id": row["scenario_id"],
                                               "reference_policy": reference["policy_id"],
                                               "policy": row["policy_id"], "action_seed": row["action_seed"],
                                               "first_different_step": int(actual["interval"][changed[0]]),
                                               "max_SR_position_difference_m": float(distances.max())})
                checked += 1
    return {"paired_policy_rollouts_checked": checked, "sr_trajectories_equal": not sr_differences,
            "external_rng_states_equal": True, "sr_path_differences": sr_differences,
            "sr_path_interpretation": "SR mission targets follow policy-dependent RoI discovery; actual SR paths are endogenous, unlike channel latent RNG. These paths are measured, not overwritten to match another policy."}


def main(argv=None):
    global ACTIVE_OUTPUT_DIRECTORY
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--run-a", type=Path, default=DEFAULT_RUNS["A"])
    parser.add_argument("--run-d", type=Path, default=DEFAULT_RUNS["D"])
    parser.add_argument("--plan-from", type=Path, help="Freeze the scenarios/checkpoints of an existing plan into a new output directory")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--phase", choices=("prepare", "policy", "ranking", "build-candidates", "sensitivity", "finalize", "analyze", "all"), default="all")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--scenarios", type=int, default=20)
    parser.add_argument("--episode-seconds", type=int, default=500)
    parser.add_argument("--training-seed", type=int, default=20260817)
    parser.add_argument("--manifest-seed", type=int, default=20260817)
    parser.add_argument("--checkpoint-episodes", nargs="+", type=int, default=[50, 100, 200])
    parser.add_argument("--random-action-seeds", nargs="+", type=int, default=[2026081701, 2026081702, 2026081703])
    parser.add_argument("--candidate-seed", type=int, default=2026081704)
    parser.add_argument("--snapshot-times", nargs="+", type=int, default=[50, 150, 300, 450])
    parser.add_argument("--snapshot-scenario-indices", nargs="+", type=int, default=[0, 1, 2, 3, 4, 6])
    parser.add_argument("--smoothing-seeds", nargs="+", type=int, default=[2026081705, 2026081706])
    args = parser.parse_args(argv)
    if args.workers < 1 or args.scenarios < 1:
        parser.error("workers and scenarios must be positive")
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d_%H%M%S")
    output = (args.output_dir or ROOT / "results/movement_diagnosis" / (f"smoke_{stamp}" if args.smoke else f"formal_{stamp}")).resolve()
    output.mkdir(parents=True, exist_ok=True)
    ACTIVE_OUTPUT_DIRECTORY = output
    if args.phase == "analyze":
        from movement_diagnosis_analysis import analyze_diagnosis
        analyze_diagnosis(output)
        return 0
    plan = prepare(args, output)
    metadata_path = output / "diagnosis_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["execution_status"] = "RUNNING"
    write_json(metadata_path, metadata)
    print(json.dumps({"output_directory": str(output), "smoke": plan["smoke"]}), flush=True)
    if args.phase == "prepare":
        metadata["execution_status"] = "PREPARED"
        write_json(metadata_path, metadata)
        return 0
    if args.phase == "build-candidates":
        sources = _cached_results(plan["source_jobs"])
        _write_jsonl(output / "snapshot_source_results.jsonl", sources)
        write_json(output / "candidate_plan.json", candidate_jobs(sources, plan["source_jobs"]))
        write_json(output / "sensitivity_plan.json", candidate_jobs(sources, plan["source_jobs"], sensitivity=True, smoothing_seeds=plan["smoothing_seeds"]))
        return 0
    if args.phase == "finalize":
        policies = _cached_results(plan["policy_jobs"])
        sources = _cached_results(plan["source_jobs"])
        candidate_plan = candidate_jobs(sources, plan["source_jobs"])
        candidates = _cached_results(candidate_plan)
        metadata["exogenous_pairing_verification"] = verify_exogenous(policies)
        metadata["snapshot_replay_verification"] = verify_replays(candidates, candidate_plan)
        metadata["verification"]["snapshot_replay"] = True
        _write_jsonl(output / "episode_results.jsonl", policies)
        _write_jsonl(output / "snapshot_source_results.jsonl", sources)
        _write_jsonl(output / "candidate_results.jsonl", candidates)
        if not plan["smoke"]:
            sensitivity_plan = candidate_jobs(sources, plan["source_jobs"], sensitivity=True, smoothing_seeds=plan["smoothing_seeds"])
            sensitivity = _cached_results(sensitivity_plan)
            _write_jsonl(output / "sensitivity_results.jsonl", sensitivity)
            metadata["target_smoothing_sensitivity_rollouts"] = len(sensitivity)
    if args.phase in {"policy", "all"}:
        policies = execute_jobs(plan["policy_jobs"], args.workers, "policy_comparison", output)
        _write_jsonl(output / "episode_results.jsonl", policies)
        metadata["exogenous_pairing_verification"] = verify_exogenous(policies)
        if not metadata["exogenous_pairing_verification"]["sr_trajectories_equal"]:
            metadata["limitations"].append("Actual SR trajectories differ in some policy pairs because RoI discovery assigns permanent SR missions. Original rules were preserved; test1 estimates total movement-policy effects under common exogenous draws, not a direct effect with externally clamped SR trajectories.")
    if args.phase in {"ranking", "all"}:
        sources = execute_jobs(plan["source_jobs"], args.workers, "snapshot_sources", output)
        _write_jsonl(output / "snapshot_source_results.jsonl", sources)
        candidate_plan = candidate_jobs(sources, plan["source_jobs"])
        write_json(output / "candidate_plan.json", candidate_plan)
        candidates = execute_jobs(candidate_plan, args.workers, "critic_ranking", output)
        metadata["snapshot_replay_verification"] = verify_replays(candidates, candidate_plan)
        metadata["verification"]["snapshot_replay"] = True
        _write_jsonl(output / "candidate_results.jsonl", candidates)
    if args.phase in {"sensitivity", "all"} and not plan["smoke"]:
        sources = _cached_results(plan["source_jobs"])
        sensitivity_plan = candidate_jobs(sources, plan["source_jobs"], sensitivity=True, smoothing_seeds=plan["smoothing_seeds"])
        sensitivity = execute_jobs(sensitivity_plan, args.workers, "target_smoothing_sensitivity", output)
        _write_jsonl(output / "sensitivity_results.jsonl", sensitivity)
        metadata["target_smoothing_sensitivity_rollouts"] = len(sensitivity)
    raw_rows = []
    for name in ("episode_results.jsonl", "candidate_results.jsonl", "sensitivity_results.jsonl"):
        path = output / name
        if path.exists():
            raw_rows.extend(json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line)
    metadata["verification"]["no_training_updates"] = bool(raw_rows) and all(all(row["evaluation_invariants"].values()) and row["all_modules_eval"] for row in raw_rows)
    metadata["verification"]["reward_reconciled"] = bool(raw_rows) and all(row["reward_reconciliation_max_abs"] < 1e-8 and row["reward_parameters_frozen"] for row in raw_rows)
    metadata["checkpoint_sha256_after"] = {path: file_sha256(path) for path in metadata["checkpoint_sha256_before"]}
    assert metadata["checkpoint_sha256_after"] == metadata["checkpoint_sha256_before"]
    metadata["execution_status"] = "COMPLETED" if (output / "episode_results.jsonl").exists() and (output / "candidate_results.jsonl").exists() else "PARTIAL_PHASE_COMPLETE"
    write_json(metadata_path, metadata)
    if args.phase in {"analyze", "finalize", "all"}:
        from movement_diagnosis_analysis import analyze_diagnosis
        analyze_diagnosis(output)
    print(json.dumps({"output_directory": str(output), "status": metadata["execution_status"], "verification": metadata["verification"]}), flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        if ACTIVE_OUTPUT_DIRECTORY is not None:
            path = ACTIVE_OUTPUT_DIRECTORY / "diagnosis_metadata.json"
            if path.exists():
                failed = json.loads(path.read_text(encoding="utf-8"))
                failed["execution_status"] = "FAILED"
                failed["failure"] = {"type": type(error).__name__, "error": str(error)}
                write_json(path, failed)
        raise
