"""Bounded, from-scratch paired pilot; use the isolated CPU launcher.

Prepare freezes the design before outcomes. Train refuses to pass the separate
500-second physical-equivalence gate. This is deliberately not the normal
training CLI and cannot certify an insufficient sensitivity calibration.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, fields
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

REPO = Path(__file__).resolve().parents[1]
WORKSPACE = REPO.parent
sys.path.insert(0, str(REPO))
GROUPS = ("legacy", "episode_rate_global")
CHECKPOINTS = (20, 21, 30, 40)
EVALUATION_CHECKPOINTS = (20, 30, 40)
TRAINING_SEED = 20260817
VALIDATION_SEED = 2026120917
SCHEMA = "episode-rate-preselection-pilot-plan-v1"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False,
                                   default=lambda x: x.item() if hasattr(x, "item") else str(x)) + "\n", encoding="utf-8")
    for attempt in range(7):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 6:
                raise
            time.sleep(.02 * 2 ** attempt)


def compact_metrics(row):
    """Keep scalars and bounded diagnostic dictionaries, never packet histories."""
    bounded = {"movement_reward_decomposition", "episode_rate_global", "movement_training_lifecycle",
               "movement_training_timing", "pilot_diagnostics", "routing_service_summary",
               "movement_diagnostic_summary", "routing_training_diagnostics", "routing_execution_summary"}
    result = {k: v for k, v in row.items() if v is None or isinstance(v, (str, bool, int, float)) or k in bounded}
    energy = float(result.get("mobility_energy_j", result.get("total_mobility_energy_j", 0.)))
    bits = float(result.get("delivered_mbits", result.get("total_all_useful_mbits", 0.)))
    result["complete_ee_mbit_per_j"] = bits / energy if energy else None
    return result


def base_config(source, directory, *, group, scale_path):
    from HRL_task_aware import TrainingConfig
    from episode_rate_pilot import pilot_training_overrides, validate_pilot_training_config
    known = {f.name for f in fields(TrainingConfig)}
    values = {k: v for k, v in source.items() if k in known}
    values.update(total_episodes=40, mode="custom", random_seed=TRAINING_SEED,
                  episode_seconds=500, routing_slot_seconds=.25,
                  warmup_joint_transitions=10000, movement_critic_action_encoding="sin_cos",
                  movement_critic_start_steps=2000, movement_actor_start_steps=10000,
                  movement_behavior_start_steps=10000, record_movement_diagnostics=False,
                  routing_cost_audit=False, routing_training_diagnostics=False,
                  collect_packet_outcomes=False, packet_outcome_artifact_mode="disabled",
                  packet_outcome_collection_limit=0, enable_plots=False, enable_csv=False,
                  enable_model_checkpoints=True, enable_full_resume=True,
                  model_checkpoint_every=1000, full_resume_every=1000, full_resume_keep_last=2,
                  checkpoint_root=str(directory / "checkpoints"), run_directory=str(directory), resume_dir=None,
                  task_reassignment_trigger_mode="new_roi_periodic", task_reassignment_interval_seconds=20,
                  routing_mode="gs_reachable", td3_delay_cost_enabled=True,
                  episode_rate_diagnostic_episodes=(), episode_rate_diagnostic_max_records=0)
    if "pilot_bounded_diagnostics" in known:
        values["pilot_bounded_diagnostics"] = True
    if group == "episode_rate_global":
        values.update(pilot_training_overrides(scale_path, episodes=40, accept_predefined_experimental=True))
    elif group != "legacy":
        raise ValueError("unknown group")
    config = TrainingConfig(**values)
    if group == "episode_rate_global":
        validate_pilot_training_config(config, scale_path, accept_predefined_experimental=True)
    return config


def prepare(output, source_run, scale_path):
    from scenario_manifest import generate_manifest, ScenarioManifest
    from episode_rate_pilot import load_pilot_scale
    output, source_run, scale_path = output.resolve(), source_run.resolve(), scale_path.resolve()
    if (output / "plan.json").exists():
        raise FileExistsError("the pre-registered plan is immutable; use the existing plan")
    load_pilot_scale(scale_path)
    source_path = source_run / "resolved_config.json"
    source = read_json(source_path)["training_config"]
    train = generate_manifest("train", TRAINING_SEED, 40)
    validation = generate_manifest("validation", VALIDATION_SEED, 3)
    old = ScenarioManifest.load(source_run / "scenario_manifest.json")
    if tuple(old.episodes[:40]) != tuple(train.episodes):
        raise ValueError("current generator does not reproduce the original D training prefix")
    train_path = train.save(output / "train_scenario_manifest.json")
    validation_path = validation.save(output / "heldout_scenario_manifest.json")
    configs = {}
    for group in GROUPS:
        directory = output / group
        config = base_config(source, directory, group=group, scale_path=scale_path)
        path = directory / "config.json"
        write_json(path, asdict(config))
        configs[group] = {"path": str(path), "sha256": sha(path)}
    plan = dict(schema=SCHEMA, created_utc=datetime.now(timezone.utc).isoformat(),
                groups=list(GROUPS), training_seed=TRAINING_SEED, training_episodes=40,
                movement_steps_per_group=20000, true_horizon_seconds=500,
                model_checkpoint_episodes=list(CHECKPOINTS), full_resume_keep_last=2,
                evaluation_checkpoint_episodes=list(EVALUATION_CHECKPOINTS),
                evaluation_policy="deterministic online actor; frozen routing greedy; no smoothing/exploration/learning",
                heldout_scene_indices=[0, 1, 2], heldout_seed=VALIDATION_SEED,
                ranking=dict(checkpoint_episode=40, scene_index=0, times_seconds=[50, 250],
                             candidates=["actor", "uniform_candidate"], candidate_seed=2026120923,
                             continuation="deterministic online actor and frozen greedy router",
                             terminal=500, snapshot_method="reset and replay identical prefix; single candidate intervention",
                             limitation="learned Q training includes target smoothing and changing joint policies; this deterministic continuation is a bounded diagnostic"),
                train_manifest=dict(path=str(train_path), sha256=sha(train_path), content_hash=train.content_hash),
                heldout_manifest=dict(path=str(validation_path), sha256=sha(validation_path), content_hash=validation.content_hash),
                source_D_config=dict(path=str(source_path), sha256=sha(source_path)),
                scale=dict(path=str(scale_path), sha256=sha(scale_path)), configs=configs,
                initialization="each original agent factory with the same named seed; different observation dimensions mean different network initial values; no prefix weight transplantation",
                observation_dimensions=dict(legacy=dict(movement=619, routing=143), episode_rate_global=dict(movement=623, routing=147)),
                common_reward_reference=dict(lambda_ee=0., delay_effective_coefficient=309.37682987481605 * .1,
                                             formula="B_Mbit - applied_constraint_penalty - 30.937682987481607*(DVP-.05) if N>0; no terminal bonus if N=0",
                                             source="predeclared initial movement effective coefficient; lambdaEE remains zero under the retained 50-episode Dinkelbach interval in this 40-episode pilot"),
                physical_gate_required=True, sensitivity_calibration_status="INSUFFICIENT", ready_for_training=False,
                interpretation="single paired training seed; short exploratory pilot, not long-run convergence or algorithm superiority")
    write_json(output / "plan.json", plan)
    print(json.dumps(dict(status="PREPARED", plan=str(output / "plan.json"), heldout_num_GT=[s["num_GT"] for s in validation.episodes])), flush=True)
    return plan


def load_plan(path):
    path = Path(path).resolve()
    plan = read_json(path)
    if plan.get("schema") != SCHEMA or plan.get("training_episodes") != 40 or plan.get("movement_steps_per_group") != 20000:
        raise ValueError("pilot plan or budget changed")
    for item in [plan["train_manifest"], plan["heldout_manifest"], plan["source_D_config"], plan["scale"], *plan["configs"].values()]:
        if sha(item["path"]) != item["sha256"]:
            raise ValueError("frozen pilot input changed: " + item["path"])
    return plan


def validate_gate(path):
    proof = read_json(path)
    # The physical checker publishes this explicit final gate only after both
    # complete 500-second common-command executions and strict comparisons.
    if proof.get("status") not in {"PASSED", "PASS", "COMPLETED"}:
        raise ValueError("physical consistency proof is not complete")
    if proof.get("physical_equivalence_passed") is not True:
        raise ValueError("requires explicit physical_equivalence_passed=true")
    if proof.get("true_horizon_seconds") != 500:
        raise ValueError("requires the original full 500-second equivalence proof")
    return dict(path=str(Path(path).resolve()), sha256=sha(path), **proof)


def run_train(plan_path, group, gate_path, *, resume_latest=False):
    import torch
    if torch.cuda._is_compiled():
        raise RuntimeError("use the verified isolated CPU launcher")
    torch.set_num_threads(1)
    from HRL_task_aware import TrainingConfig, train
    from experiment_config import MethodSpec
    from scenario_manifest import ScenarioManifest
    from episode_rate_pilot import validate_pilot_training_config
    plan = load_plan(plan_path)
    gate = validate_gate(gate_path)
    output = Path(plan_path).resolve().parent / group
    completion = output / "training_summary.json"
    if completion.exists() and read_json(completion).get("status") == "COMPLETED":
        print(json.dumps(dict(status="ALREADY_COMPLETED", group=group)), flush=True)
        return
    config = TrainingConfig(**read_json(plan["configs"][group]["path"]))
    if group == "episode_rate_global":
        validate_pilot_training_config(config, plan["scale"]["path"], accept_predefined_experimental=True)
    journal = output / "episode_metrics.jsonl"
    if resume_latest:
        candidates = sorted((output / "checkpoints/full").glob("ep_*"))
        candidates = [p for p in candidates if (p / "training_state.pt").exists()]
        if not candidates:
            raise FileNotFoundError("exact resume requires this pilot's own full optimizer/replay/RNG state")
        config.resume_dir = str(candidates[-1])
        completed = int(candidates[-1].name.split("_")[-1])
        if journal.exists():
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            shutil.copyfile(journal, output / f"episode_metrics_pre_resume_{stamp}.jsonl")
            rows = [read for line in journal.read_text(encoding="utf-8").splitlines() if line.strip() and (read := json.loads(line))["episode"] <= completed]
            journal.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    elif journal.exists() or (output / "checkpoints").exists():
        raise FileExistsError("partial pilot exists; use --resume-latest, never silently restart")
    manifest = ScenarioManifest.load(plan["train_manifest"]["path"])
    execution_path = output / "execution_manifest.json"
    if execution_path.exists():
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        shutil.copyfile(execution_path, output / f"execution_manifest_pre_resume_{stamp}.json")
    source_paths = [REPO / "HRL_task_aware.py", REPO / "training_checkpoint.py", REPO / "td3.py",
                    REPO / "episode_rate_global.py", REPO / "episode_rate_pilot.py",
                    Path(__file__), REPO / "diagnostics/episode_rate_preselection_evaluation.py"]
    write_json(execution_path, dict(status="RUNNING", group=group, physical_gate=gate,
               plan_sha256=sha(plan_path), configuration=asdict(config), restart_kind="own full-state resume" if resume_latest else "from scratch",
               optimizer_reconstructed=False, training_seed=TRAINING_SEED, source_sha256={str(p):sha(p) for p in source_paths},
               mutual_next_hop_guard=True,
               started_utc=datetime.now(timezone.utc).isoformat()))
    started = time.monotonic()
    from routing_execution_summary import RoutingExecutionSummary
    from episode_rate_preselection_evaluation import TrainingObserver
    diagnostics = TrainingObserver()

    def observe(row):
        compact = compact_metrics(row)
        compact["pilot_diagnostics"] = diagnostics.finish_episode()
        compact["wall_seconds_since_process_start"] = time.monotonic() - started
        with journal.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(compact, ensure_ascii=False, allow_nan=False) + "\n")
            handle.flush()
        write_json(output / "progress.json", dict(status="RUNNING", group=group, completed_episode=row["episode"],
                   completed_movement_steps=int(row["episode"]) * 500, last_episode=compact))
        print(json.dumps(dict(group=group, completed_episode=row["episode"], EE=compact["complete_ee_mbit_per_j"],
                              DVP=compact.get("system_violation_probability")), ensure_ascii=False), flush=True)

    result = train(config, scenario_manifest=manifest, method_spec=MethodSpec.parse("td3_dinkelbach"),
                   mutual_next_hop_guard=True,
                   checkpoint_episodes=CHECKPOINTS, episode_observer=observe,
                   training_history_manifest_hash=manifest.content_hash,
                   runtime_observer=diagnostics.configure_models,
                   transition_observer=diagnostics.observe_transition,
                   routing_execution_summary=RoutingExecutionSummary())
    if result["joint_transitions"] != 20000 or result["episodes"] != 40:
        raise AssertionError("pilot did not complete the full registered training budget")
    summary = {key: result.get(key) for key in ("episodes", "episodes_run", "joint_transitions", "critic_updates", "actor_updates",
               "routing_state_dim", "movement_state_dim", "movement_training_lifecycle", "movement_training_timing", "routing_ddqn_gamma")}
    summary.update(status="COMPLETED", group=group, plan_sha256=sha(plan_path), true_horizon_seconds=500,
                   physical_gate_sha256=sha(gate_path), wall_seconds=time.monotonic() - started,
                   exploratory_single_training_seed=True, long_training_readiness=False,
                   model_checkpoint_episodes=list(CHECKPOINTS), full_resume_keep_last=2)
    write_json(completion, summary)
    write_json(output / "progress.json", summary)
    execution = read_json(execution_path)
    execution.update(status="COMPLETED", completed_utc=datetime.now(timezone.utc).isoformat(),
                     training_summary_sha256=sha(completion), completed_movement_steps=20000)
    write_json(execution_path, execution)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "train", "evaluate", "analyze"))
    parser.add_argument("--output-dir", type=Path, default=WORKSPACE / "results/episode_rate_preselection_pilot/20261209_v1")
    parser.add_argument("--source-run", type=Path, default=WORKSPACE / "results/movement_ablation/D/td3_dinkelbach/run-seed20260817-7fbf264-20261208T170740947765Z-5b00ff7a")
    parser.add_argument("--scale-file", type=Path)
    parser.add_argument("--group", choices=GROUPS)
    parser.add_argument("--physical-gate", type=Path)
    parser.add_argument("--accept-predefined-experimental-scales", action="store_true")
    parser.add_argument("--resume-latest", action="store_true")
    parser.add_argument("--checkpoint-episodes", type=int, nargs="+", default=list(EVALUATION_CHECKPOINTS))
    parser.add_argument("--ranking", action="store_true")
    args = parser.parse_args(argv)
    if args.phase in {"prepare", "train"} and not args.accept_predefined_experimental_scales:
        parser.error("pilot requires --accept-predefined-experimental-scales; calibration remains INSUFFICIENT")
    if args.phase == "prepare":
        prepare(args.output_dir, args.source_run, args.scale_file or args.output_dir / "scales/predefined_experimental.json")
    elif args.phase == "train":
        if args.group is None or args.physical_gate is None:
            parser.error("train requires --group and --physical-gate")
        run_train(args.output_dir / "plan.json", args.group, args.physical_gate, resume_latest=args.resume_latest)
    elif args.phase == "evaluate":
        from episode_rate_preselection_evaluation import evaluate_group
        if args.group is None:
            parser.error("evaluate requires --group")
        evaluate_group(args.output_dir / "plan.json", args.group, args.checkpoint_episodes, ranking=args.ranking)
    else:
        from episode_rate_preselection_analysis import analyze
        analyze(args.output_dir / "plan.json")


if __name__ == "__main__":
    main()
