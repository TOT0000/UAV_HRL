"""Evaluation-only movement controls and exact mid-episode continuations."""
from __future__ import annotations

from dataclasses import fields
import copy
import gzip
import hashlib
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch

from centralized_movement import _tasks_by_type, fov_task_geometry
from experiment_config import MethodSpec
from HRL_task_aware import TrainingConfig, train
from movement_diagnosis_reward import record_to_reward_components, summarize_discounted_records
from movement_diagnosis_runtime import DIAGNOSTIC_RUNTIME_KEYS
from movement_diagnosis_snapshot import EvaluationSnapshot
from movement_action_encoding import encode_critic_action
from scenario_manifest import ScenarioManifest
from td3 import project_joint_action


REWARD_TERMS = (
    "benefit_mbits", "energy_term", "c9_term", "c10_term", "com_term",
    "delay_term", "llm_term", "potential_term", "intrinsic_term",
)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    # A Windows status reader may temporarily omit FILE_SHARE_DELETE. Keep the
    # old complete file until replacement succeeds; never accept a partial row.
    for attempt in range(6):
        try:
            temporary.replace(path)
            break
        except PermissionError:
            if attempt == 5:
                raise
            time.sleep(0.01 * (2 ** attempt))


def file_sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def model_modes(agent):
    return {name: value.training for name, value in vars(agent).items() if isinstance(value, torch.nn.Module)}


class DiagnosisController:
    def __init__(self, job):
        self.job = job
        self.reference = job["reference"]
        self.output = Path(job["job_directory"])
        self.output.mkdir(parents=True, exist_ok=True)
        self.started_at = time.monotonic()
        self.action_rng = np.random.default_rng(job.get("action_seed", 0))
        self.smoothing_rng = np.random.default_rng(job.get("smoothing_seed", 0))
        self.step_rows = []
        self.trace = []
        self.snapshots = []
        self.pending_capture = list(job.get("snapshot_times", []))
        self.snapshot = EvaluationSnapshot.load(job["snapshot_path"]) if job.get("snapshot_path") else None
        self.start_interval = self.snapshot.interval if self.snapshot is not None else 0
        self.first_action = np.asarray(job["first_action"], dtype=np.float32) if "first_action" in job else None
        self.actor_used = False
        self.action_source = "diagnostic"
        self.initial_modes = None
        self.prefix_stats = None
        self.stats = {"actor_owned_uav_intervals": 0, "policy_uav_intervals": 0,
                      "total_uav_intervals": 0, "fov_pairs": 0,
                      "fov_valid_sum": 0, "fov_quality_sum": 0.0,
                      "commanded_speed_sum": 0.0, "actual_speed_sum": 0.0,
                      "xy_truncated": 0, "z_truncated": 0}

    def configure_models(self, context):
        if getattr(context["movement_agent"], "movement_control_variant", "legacy") != "legacy":
            raise ValueError(
                "legacy DiagnosisController does not support height_feasible_antisat: "
                "its Q candidates and snapshot statistics assume unmapped policy commands; "
                "use ordinary variant-aware evaluation or a dedicated height-control diagnostic"
            )
        if context["method_spec"].method_id != "td3_dinkelbach":
            raise ValueError("this diagnosis currently supports the actual A/D td3_dinkelbach method only")
        if context["sampling_mode"] or context["config"].resume_dir is not None:
            raise ValueError("diagnosis cannot use training resume or ordinary exploration")
        if any(context.get(key) is not None for key in ("llm_runtime", "potential_runtime", "rnd_explorer", "llm_explorer")):
            raise ValueError("unimplemented stateful reward runtimes cannot be silently omitted")
        self.agent = context["movement_agent"]
        self.router = context["ddqn"]
        routing_path = Path(self.job["routing_checkpoint"]) / "models.pt"
        payload = torch.load(routing_path, map_location="cpu", weights_only=False)["ddqn"]
        for name in ("q_network", "target_q_network", "cost_network", "target_cost_network"):
            getattr(self.router, name).load_state_dict(payload[name])
        self.router.load_constraint_state(payload["constraint_state"])
        self.router.lambda_cost = float(self.reference["lambda_cost"])
        context["dinkelbach_state"].current_lambda = float(self.reference["lambda_ee"])
        context["td3_delay_cost_state"].current_mu_delay = float(self.reference["mu_delay"])
        if float(context["td3_delay_cost_state"].cost_scale_packets) != float(self.reference["cost_scale_packets"]):
            raise ValueError("checkpoint delay-cost normalization conflicts with the frozen reference")
        for agent in (self.agent, self.router):
            for value in vars(agent).values():
                if isinstance(value, torch.nn.Module):
                    value.eval()
        self.initial_modes = {"movement": model_modes(self.agent), "routing": model_modes(self.router)}
        assert not any(self.initial_modes["movement"].values())
        assert not any(self.initial_modes["routing"].values())
        self.frozen_duals = (self.router.lambda_cost,
                             context["td3_delay_cost_state"].current_mu_delay,
                             context["td3_delay_cost_state"].update_count)
        self.delay_state = context["td3_delay_cost_state"]

    def restore_runtime(self, context):
        if self.snapshot is None:
            return None
        restored = self.snapshot.fork()
        if int(restored["episode"]) != int(context["episode"]):
            raise ValueError("snapshot scenario index differs from the selected episode")
        if restored["scenario_id"] != context["scenario_id"]:
            raise ValueError("snapshot belongs to another scenario")
        random.setstate(restored["_python_rng_state"])
        np.random.set_state(restored["_numpy_rng_state"])
        torch.set_rng_state(restored["_torch_rng_state"])
        self.stats = copy.deepcopy(restored["_diagnosis_statistics"])
        self.prefix_stats = copy.deepcopy(self.stats)
        self.restored_state = restored["state"].copy()
        self.restored_mask = restored["current_movement_mask"].copy()
        self.prefix_B = float(restored["episode_delivered_mbits"])
        self.prefix_E = float(restored["episode_energy"])
        self.prefix_reward = float(restored["episode_reward"])
        self.snapshot_restored_exactly = True
        return restored

    def observe_boundary(self, context):
        interval = int(context["interval"])
        mask = context["current_movement_mask"]
        if self.snapshot is not None and interval == self.start_interval:
            np.testing.assert_array_equal(context["state"], self.restored_state)
            np.testing.assert_array_equal(mask, self.restored_mask)
        if not self.pending_capture or interval < self.pending_capture[0] or not bool(mask.any()):
            return
        requested = self.pending_capture.pop(0)
        graph = {key: context[key] for key in DIAGNOSTIC_RUNTIME_KEYS}
        graph.update(interval=interval, episode=int(context["episode"]),
                     state=context["state"].copy(), current_movement_mask=mask.copy(),
                     _python_rng_state=random.getstate(), _numpy_rng_state=np.random.get_state(),
                     _torch_rng_state=torch.get_rng_state(), _diagnosis_statistics=copy.deepcopy(self.stats))
        source = {"scenario_id": context["scenario_id"], "scenario_index": int(context["episode"]),
                  "requested_time_seconds": int(requested), "actual_time_seconds": interval,
                  "selection_rule": "predeclared time, or first subsequent decision with at least one policy-owned UAV",
                  "group": self.job["group"], "checkpoint_episode": self.job["checkpoint_episode"]}
        snapshot = EvaluationSnapshot.capture(graph, source=source)
        path = self.output / f"snapshot_t{interval:04d}.pkl.gz"
        snapshot.save(path, compress=True)
        actor_action = self.agent.select_action(context["state"], add_noise=False, noise_std=0.0)
        candidate_rng = np.random.default_rng(np.random.SeedSequence([
            int(self.job["candidate_seed"]), int(context["episode"]), int(requested)]))
        candidates = [actor_action] + [candidate_rng.uniform(-1.0, 1.0, size=48).astype(np.float32) for _ in range(4)]
        candidate_rows = []
        device = next(self.agent.critic_1.parameters()).device
        state_tensor = torch.as_tensor(context["state"].reshape(1, -1), dtype=torch.float32, device=device)
        for i, proposed in enumerate(candidates):
            command = project_joint_action(proposed, movement_mask=mask)
            action_tensor = torch.as_tensor(command.reshape(1, -1), dtype=torch.float32, device=device)
            with torch.no_grad():
                q1 = float(self.agent.critic_1(state_tensor, action_tensor).item())
                q2 = float(self.agent.critic_2(state_tensor, action_tensor).item())
            candidate_rows.append({"candidate_id": "actor" if i == 0 else f"random_{i}",
                                   "first_action": np.asarray(proposed).tolist(), "critic_action": command.tolist(),
                                   "q1": q1, "q2": q2, "q_min": min(q1, q2)})
        self.snapshots.append({"snapshot_id": f'{self.job["group"]}_s{context["episode"]:03d}_t{interval:04d}',
                               "snapshot_path": str(path), "snapshot_digest": snapshot.digest(),
                               "active_uav_count": int(mask.sum()), "candidates": candidate_rows, **source})

    def select_action(self, context):
        interval = int(context["interval"])
        state = context["state"]
        mask = context["current_movement_mask"]
        if self.first_action is not None and interval == self.start_interval:
            result = self.first_action.copy()
            self.actor_used = self.job.get("candidate_id") == "actor"
            self.action_source = "diagnostic_first_action_" + self.job.get("candidate_id", "candidate")
        elif self.job["policy"] == "random":
            result = self.action_rng.uniform(-1.0, 1.0, size=48).astype(np.float32)
            self.actor_used = False
            self.action_source = "diagnostic_warmup_uniform"
        elif self.job.get("continuation_policy") == "target_smoothed":
            device = next(self.agent.actor_target.parameters()).device
            with torch.no_grad():
                result = self.agent.actor_target(torch.as_tensor(state.reshape(1, -1), dtype=torch.float32, device=device)).cpu().numpy().reshape(-1)
            noise = self.smoothing_rng.normal(0.0, self.agent.policy_noise, size=48).clip(-self.agent.noise_clip, self.agent.noise_clip)
            # Keep the raw sum: the shared physical-domain projection wraps
            # heading and clips speed/vertical, exactly as TD3 bootstrap does.
            result = result + noise.astype(np.float32)
            self.actor_used = True
            self.action_source = "diagnostic_frozen_target_actor_with_smoothing"
        else:
            result = self.agent.select_action(state, add_noise=False, noise_std=0.0)
            self.actor_used = True
            self.action_source = "diagnostic_deterministic_actor"
        self.last_proposed = np.asarray(result, dtype=np.float32).copy()
        self.stats["actor_owned_uav_intervals"] += int(mask.sum()) if self.actor_used else 0
        self.stats["policy_uav_intervals"] += int(mask.sum())
        self.stats["total_uav_intervals"] += int(len(mask))
        env = context["env"]
        for uid in range(env.num_UAV):
            for task in _tasks_by_type(env, uid)["FOV"]:
                geometry = fov_task_geometry(env, uid, task)
                self.stats["fov_pairs"] += 1
                self.stats["fov_valid_sum"] += int(geometry.sensing_valid_now)
                self.stats["fov_quality_sum"] += float(geometry.coverage_ratio * np.clip(geometry.image_quantity, 0.0, 1.0))
        return result

    def record_reward(self, record):
        record = dict(record, td3_delay_cost_enabled=True)
        row = record_to_reward_components(record)
        for key in ("com_distance_min_m", "com_distance_mean_m", "com_distance_max_m", "com_assigned_pair_count"):
            row[key] = record.get(key)
        if not row["reconciliation_passed"]:
            raise AssertionError("movement reward does not reconcile")
        if row["lambda_ee"] != self.reference["lambda_ee"] or row["mu_delay"] != self.reference["mu_delay"]:
            raise AssertionError("movement reward reference changed during evaluation")
        self.step_rows.append(row)

    def observe_step(self, context):
        mask = np.asarray(context["current_movement_mask"], dtype=bool)
        command = np.asarray(context["replay_policy_command_action"]).reshape(16, 3)
        actual = np.asarray(context["actual_executed_normalized_action"]).reshape(16, 3)
        speeds = 5.0 * (command[:, 0] + 1.0)
        actual_speeds = 5.0 * (actual[:, 0] + 1.0)
        self.stats["commanded_speed_sum"] += float(speeds[mask].sum())
        self.stats["actual_speed_sum"] += float(actual_speeds[mask].sum())
        self.stats["xy_truncated"] += int(np.count_nonzero(mask & (np.abs(speeds - actual_speeds) > 1e-6)))
        self.stats["z_truncated"] += int(np.count_nonzero(mask & (np.abs(command[:, 2] - actual[:, 2]) > 1e-6)))
        external_rng_states = {
            name: generator.bit_generator.state
            for name, generator in context["rng_streams"]._numpy.items()
            if name in {"evaluation_environment", "evaluation_channel_large_scale_state",
                        "evaluation_channel_small_scale_fading", "evaluation_s2g_small_scale_fading"}
        }
        external_rng_digest = hashlib.sha256(json.dumps(external_rng_states, sort_keys=True).encode()).hexdigest()
        self.trace.append({"interval": int(context["interval"]),
                           "state": context["state"].copy(), "next_state": context["next_state"].copy(),
                           "proposed": self.last_proposed.copy(), "command": command.reshape(-1).copy(),
                           "actual": actual.reshape(-1).copy(),
                           "actual_all_controllers": context["actual_all_controller_normalized_action"].copy(),
                           "positions": np.asarray([context["env"].uav_dict[uid].get_position() for uid in range(16)]),
                           "sr_positions": np.asarray([context["env"].SR_teams[sid].get_position() for sid in range(context["env"].num_GT)]),
                           "exogenous_rng_digest": external_rng_digest,
                           "mask": mask.copy(), "reward_actual": self.step_rows[-1]["reward_actual"],
                           "reward_replay": self.step_rows[-1]["reward_replay_float32_reconstructed"],
                           "B_mbit": float(context["interval_delivered_mbits"]),
                           "energy_j": float(context["interval_energy"]),
                           "eligible": int(context["interval_deadline_eligible"]),
                           "violated": int(context["interval_deadline_violated"])})
        if (int(context["interval"]) + 1) % 50 == 0:
            write_json(self.output / "progress.json", {
                "completed_movement_steps": int(context["interval"]) + 1,
                "episode_seconds": self.job["episode_seconds"],
                "wall_seconds": time.monotonic() - self.started_at,
                "tail_complete_mbits_so_far": math.fsum(row["complete_mbits"] for row in self.step_rows),
            })


def _config(job, source):
    valid = {field.name for field in fields(TrainingConfig)}
    values = {key: value for key, value in source.items() if key in valid}
    values.update(total_episodes=int(job["scenario_count"]), episode_seconds=int(job["episode_seconds"]),
                  mode="custom", run_directory=None, checkpoint_root=None, resume_dir=None,
                  enable_model_checkpoints=False, enable_full_resume=False, enable_plots=False,
                  enable_csv=False, record_movement_diagnostics=False, routing_cost_audit=False,
                  routing_training_diagnostics=False, collect_packet_outcomes=False,
                  packet_outcome_artifact_mode="disabled", batch_size=1, replay_max_size=1,
                  random_seed=int(job["training_seed"]))
    return TrainingConfig(**values)


def run_job(job, *, controller_factory=None):
    """Execute one independent scene/branch; never write into a training run."""
    import contextlib
    import time
    torch.set_num_threads(int(job.get("torch_threads", 1)))
    output = Path(job["job_directory"])
    output.mkdir(parents=True, exist_ok=True)
    result_path = output / "result.json"
    fingerprint = hashlib.sha256(json.dumps(job, sort_keys=True).encode()).hexdigest()
    if result_path.exists():
        cached = json.loads(result_path.read_text(encoding="utf-8"))
        if cached.get("job_fingerprint") != fingerprint:
            raise ValueError(f"cached job configuration differs: {output}")
        return cached
    started = time.monotonic()
    source = json.loads((Path(job["run_directory"]) / "resolved_config.json").read_text(encoding="utf-8"))
    manifest = ScenarioManifest.load(job["manifest_path"])
    controller = (controller_factory or DiagnosisController)(job)
    episode_rows = []
    config = _config(job, source["training_config"])
    before_models = file_sha256(Path(job["movement_checkpoint"]) / "models.pt")
    with (output / "evaluation.log").open("w", encoding="utf-8") as log, contextlib.redirect_stdout(log):
        result = train(config, scenario_manifest=manifest, method_spec=MethodSpec(),
                       evaluation=True, checkpoint_dir=job["movement_checkpoint"],
                       mutual_next_hop_guard=True, diagnostic_controller=controller,
                       evaluation_episode_indices=(int(job["scenario_index"]),),
                       reward_step_record_sink=controller.record_reward, episode_observer=episode_rows.append)
    assert before_models == file_sha256(Path(job["movement_checkpoint"]) / "models.pt")
    invariants = result["evaluation_invariants"]
    assert all(invariants.values())
    assert not any(model_modes(controller.agent).values())
    assert not any(model_modes(controller.router).values())
    assert controller.router.lambda_cost == controller.reference["lambda_cost"]
    assert (controller.router.lambda_cost, controller.delay_state.current_mu_delay,
            controller.delay_state.update_count) == controller.frozen_duals
    assert all(row["reconciliation_passed"] for row in controller.step_rows)
    summary = summarize_discounted_records(controller.step_rows, controller.agent.gamma, start_step=controller.start_interval)
    assert summary["last_terminal"] and not summary["bootstrap_allowed_at_end"]
    assert summary["reward_parameters_frozen"]
    episode = episode_rows[0]
    stats = controller.stats
    pair_count = stats["fov_pairs"]
    controlled = stats["policy_uav_intervals"]
    trace_path = output / "trajectory.npz"
    np.savez_compressed(trace_path, **{key: np.asarray([row[key] for row in controller.trace]) for key in controller.trace[0]})
    with gzip.open(output / "reward_steps.jsonl.gz", "wt", encoding="utf-8") as handle:
        for row in controller.step_rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    first = controller.trace[0]
    empirical = summary["discounted_return_replay_float32"]
    row = {
        "test": "policy_comparison" if job["kind"] == "policy" else job["kind"],
        "policy_id": job["policy_id"], "group": job["group"],
        "checkpoint_episode": job["checkpoint_episode"], "scenario_id": episode["scenario_id"],
        "roi_count": int(manifest.episodes[job["scenario_index"]]["num_GT"]),
        "scenario_index": int(job["scenario_index"]), "action_seed": job.get("action_seed"),
        "complete_ee_mbit_per_j": float(episode["energy_efficiency_mbit_per_j"]),
        "B_mbit": summary["complete_mbits"], "energy_j": summary["energy_j"],
        "episode_B_mbit": float(episode["total_all_useful_bits"]) / 1e6,
        "episode_energy_j": float(episode["total_mobility_energy_j"]),
        "timely_mbit": float(episode["total_timely_useful_bits"]) / 1e6,
        "late_mbit": float(episode["total_late_useful_bits"]) / 1e6,
        "system_eligible_packets": int(episode["system_eligible_packets"]),
        "system_violated_packets": int(episode["system_violated_packets"]),
        "dvp": float(episode["system_violation_probability"]),
        "reward_sum": summary["reward_sum"], "discounted_return": summary["discounted_return"],
        "empirical_discounted_return": empirical if empirical is not None else summary["discounted_return"],
        "reward_terms": {key: summary[key] for key in REWARD_TERMS},
        "reward_raw_costs": {key: summary[key] for key in ("c9_raw_mean", "c10_raw_mean", "com_raw_mean", "deadline_eligible", "deadline_violated")},
        "reward_reconciliation_max_abs": summary["reconciliation_max_abs_residual"],
        "reward_parameters_frozen": summary["reward_parameters_frozen"],
        "fov_valid_fraction": stats["fov_valid_sum"] / pair_count if pair_count else None,
        "fov_quality": stats["fov_quality_sum"] / pair_count if pair_count else None,
        "fov_statistics_population": "assigned FOV pairs at movement decision boundaries, not packet weighted",
        "actor_control_fraction": stats["actor_owned_uav_intervals"] / stats["total_uav_intervals"] if stats["total_uav_intervals"] else 0.0,
        "policy_control_fraction": controlled / stats["total_uav_intervals"] if stats["total_uav_intervals"] else 0.0,
        "mean_commanded_speed_mps": stats["commanded_speed_sum"] / controlled if controlled else None,
        "mean_actual_speed_mps": stats["actual_speed_sum"] / controlled if controlled else None,
        "movement_interval_xy_truncation_fraction": stats["xy_truncated"] / controlled if controlled else None,
        "movement_interval_altitude_truncation_fraction": stats["z_truncated"] / controlled if controlled else None,
        "com_in_range_pairs": episode.get("com_in_range_assigned_pair_count"),
        "com_out_of_range_pairs": episode.get("com_out_of_range_assigned_pair_count"),
        "s2u_completed_packets": episode.get("s2u_completed_packets"),
        "routing_wait_count": episode.get("routing_wait_count"),
        "partial_transmission_count": episode.get("partial_transmission_count"),
        "fov_mean_capture_coverage": episode.get("fov_mean_capture_coverage"),
        "fov_zero_coverage_packet_count": episode.get("fov_zero_coverage_packet_count"),
        "coverage": episode.get("coverage"), "found_GT_ratio": episode.get("found_GT_ratio"),
        "evaluation_invariants": invariants, "all_modules_eval": True,
        "reference": controller.reference, "gamma": float(controller.agent.gamma),
        "start_interval": controller.start_interval, "terminal": True,
        "job_directory": str(output), "trajectory_path": str(trace_path),
        "snapshots": controller.snapshots, "uncaptured_times": controller.pending_capture,
        "wall_seconds": time.monotonic() - started,
    }
    if job["kind"] in {"candidate", "sensitivity"}:
        critic_tensor = torch.as_tensor(first["command"].reshape(1, -1), dtype=torch.float32)
        encoded = encode_critic_action(critic_tensor, controller.agent.critic_action_encoding).reshape(-1).tolist()
        row.update({key: job[key] for key in ("snapshot_id", "candidate_id", "q1", "q2", "q_min")})
        row.update(branch_time_seconds=controller.start_interval,
                   snapshot_replay_verified=False, snapshot_state_restored=True,
                   prefix_B_mbit=controller.prefix_B, prefix_energy_j=controller.prefix_E,
                   prefix_reward=controller.prefix_reward,
                   proposed_action=first["proposed"].tolist(), critic_action=first["command"].tolist(),
                   actual_executed_action=first["actual"].tolist(),
                   actual_all_controller_action=first["actual_all_controllers"].tolist(),
                   active_uav_mask=first["mask"].tolist(),
                   critic_encoded_action=encoded, critic_action_input_dim=len(encoded),
                   critic_action_encoding=controller.agent.critic_action_encoding,
                   metric_populations={"B_mbit": "suffix from candidate first action through terminal",
                                       "energy_j": "suffix from candidate first action through terminal",
                                       "reward_sum": "suffix from candidate first action through terminal",
                                       "empirical_discounted_return": "suffix; frozen float32 replay reward labels; first reward exponent zero",
                                       "complete_ee_mbit_per_j": "whole episode including saved prefix B/E",
                                       "dvp": "whole episode eligible/violated packets, including undelivered"},
                   continuation_policy=job.get("continuation_policy", "deterministic_actor"))
    row["job_fingerprint"] = fingerprint
    write_json(result_path, row)
    return row
