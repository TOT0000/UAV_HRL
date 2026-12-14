"""Frozen held-out evaluation and bounded full-terminal Q1 ranking probes."""
from __future__ import annotations

import contextlib
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from run_episode_rate_preselection_pilot import compact_metrics, load_plan, read_json, sha, write_json
from centralized_movement import _tasks_by_type, fov_task_geometry
from HRL_task_aware import TrainingConfig, train
from experiment_config import MethodSpec, effective_training_config
from scenario_manifest import ScenarioManifest
from td3 import project_joint_action

EVALUATION_CONTRACT = "preselection-pilot-frozen-evaluation-v2-raw-actor-exogenous-gate"
EXOGENOUS_STREAMS = frozenset({"evaluation_environment", "evaluation_channel_large_scale_state",
                               "evaluation_channel_small_scale_fading", "evaluation_s2g_small_scale_fading"})


def module_modes(agent):
    return {name: value.training for name, value in vars(agent).items() if isinstance(value, torch.nn.Module)}


class TrainingObserver:
    """Read-only, bounded saturation/Q summaries; actor queries use no RNG."""
    def __init__(self):
        self.agent = None
        self.reset()

    def reset(self):
        self.controlled = 0
        self.actor_controlled = 0
        self.actor_positive = np.zeros(3, dtype=np.int64)
        self.actor_negative = np.zeros(3, dtype=np.int64)
        self.command_positive = np.zeros(3, dtype=np.int64)
        self.command_negative = np.zeros(3, dtype=np.int64)
        self.q_samples = []

    def configure_models(self, context):
        self.agent = context["movement_agent"]
        self.router = context["ddqn"]

    def observe_transition(self, row):
        mask = np.asarray(row["current_movement_mask"], dtype=bool)
        command = np.asarray(row["replay_policy_command_action"]).reshape(16, 3)
        count = int(mask.sum())
        self.controlled += count
        # Pure actor projection is separated from the actual exploratory command.
        actor = self.agent.select_action(row["state"], add_noise=False, noise_std=0.).reshape(16, 3)
        self.actor_positive += np.sum(actor[mask] > .99, axis=0)
        self.actor_negative += np.sum(actor[mask] < -.99, axis=0)
        self.command_positive += np.sum(command[mask] > .99, axis=0)
        self.command_negative += np.sum(command[mask] < -.99, axis=0)
        self.actor_controlled += count if "actor" in row.get("action_source", "") else 0
        if len(self.q_samples) < 4 and self.controlled >= (len(self.q_samples) + 1) * 1000:
            with torch.no_grad():
                state = torch.as_tensor(row["state"].reshape(1, -1), dtype=torch.float32)
                action = torch.as_tensor(command.reshape(1, -1), dtype=torch.float32)
                self.q_samples.append(dict(q1=float(self.agent.critic_1(state, action).item()),
                                           q2=float(self.agent.critic_2(state, action).item())))

    def finish_episode(self):
        result = dict(policy_owned_uav_intervals=self.controlled, actor_behavior_uav_intervals=self.actor_controlled,
                      bounded_q_samples=self.q_samples,
                      q_note="read-only Q magnitude samples; not an accuracy or ranking test")
        for prefix in ("actor", "command"):
            for sign in ("positive", "negative"):
                values = getattr(self, prefix + "_" + sign)
                result[prefix + "_" + sign + "_saturation"] = dict(zip(("speed", "heading", "vertical"),
                    (values / self.controlled).tolist() if self.controlled else [None] * 3))
        self.reset()
        return result


class EvaluationController:
    """No runtime snapshots; branch by exact prefix replay and one intervention."""
    def __init__(self, *, capture_times=(50, 250), candidate_seed=2026120923, branch_time=None):
        self.capture_times = tuple(capture_times)
        self.candidate_seed = candidate_seed
        self.branch_time = branch_time
        self.action_source = "pilot_deterministic_actor"
        self.actor_used = True
        self.episodes = {}
        self.current_episode = None
        self.records = []

    def configure_models(self, context):
        self.agent = context["movement_agent"]
        self.router = context["ddqn"]
        self.delay_state = context["td3_delay_cost_state"]
        self.lambda_state = context["dinkelbach_state"]
        for agent in (self.agent, self.router):
            for value in vars(agent).values():
                if isinstance(value, torch.nn.Module):
                    value.eval()
        self.frozen = dict(mu=self.delay_state.current_mu_delay, lambda_cost=self.router.lambda_cost,
                           lambda_ee=self.lambda_state.current_lambda,
                           delay_update_count=self.delay_state.update_count)

    def restore_runtime(self, context):
        return None

    def observe_boundary(self, context):
        episode = int(context["episode"])
        if episode != self.current_episode:
            self.current_episode = episode
            self.stats = dict(controlled=0, pairs=0, valid=0, quality_sum=0., command_speed_sum=0.,
                              actual_speed_sum=0., xy_truncated=0, z_truncated=0,
                              actor_positive=np.zeros(3, dtype=np.int64), actor_negative=np.zeros(3, dtype=np.int64),
                              command_positive=np.zeros(3, dtype=np.int64), command_negative=np.zeros(3, dtype=np.int64))
            self.episodes[episode] = dict(q_states=[], reward_steps=[], exogenous_digests=[])
        interval = int(context["interval"])
        if interval not in self.capture_times:
            return
        state = np.asarray(context["state"], dtype=np.float32)
        mask = np.asarray(context["current_movement_mask"], dtype=bool)
        actor = self.agent.select_action(state, add_noise=False, noise_std=0.)
        rng = np.random.default_rng(np.random.SeedSequence([self.candidate_seed, episode, interval]))
        alternative = rng.uniform(-1., 1., 48).astype(np.float32)
        proposals = (actor, alternative)
        q_rows = []
        with torch.no_grad():
            state_tensor = torch.as_tensor(state.reshape(1, -1))
            for name, proposal in zip(("actor", "uniform_candidate"), proposals):
                command = project_joint_action(proposal, movement_mask=mask)
                command_tensor = torch.as_tensor(command.reshape(1, -1), dtype=torch.float32)
                q_rows.append(dict(candidate=name, proposed=proposal.tolist(), command=command.tolist(),
                                   q1=float(self.agent.critic_1(state_tensor, command_tensor).item()),
                                   q2=float(self.agent.critic_2(state_tensor, command_tensor).item())))
        self.episodes[episode]["q_states"].append(dict(time_seconds=interval, state_sha256=hashlib.sha256(state.tobytes()).hexdigest(),
                                                       mask=mask.tolist(), active_count=int(mask.sum()), candidates=q_rows))

    def select_action(self, context):
        interval = int(context["interval"])
        actor, diagnostics = self.agent.select_action(context["state"], add_noise=False, noise_std=0., return_diagnostics=True)
        result = actor
        self.actor_used = True
        self.action_source = "pilot_deterministic_actor"
        if self.branch_time is not None and interval == self.branch_time:
            rng = np.random.default_rng(np.random.SeedSequence([self.candidate_seed, int(context["episode"]), interval]))
            result = rng.uniform(-1., 1., 48).astype(np.float32)
            self.actor_used = False
            self.action_source = "pilot_one_movement_candidate"
        self.last_actor = np.asarray(diagnostics["actor_action"]).reshape(16, 3)
        env = context["env"]
        for uid in range(env.num_UAV):
            for task in _tasks_by_type(env, uid)["FOV"]:
                geometry = fov_task_geometry(env, uid, task)
                self.stats["pairs"] += 1
                self.stats["valid"] += int(geometry.sensing_valid_now)
                self.stats["quality_sum"] += float(geometry.coverage_ratio * np.clip(geometry.image_quantity, 0., 1.))
        return result

    def record_reward(self, record):
        keys = ("episode_index", "movement_step", "B_Mbit", "E_move_J", "lambda_EE", "mu_delay", "deadline_eligible_count",
                "deadline_violated_count", "normalized_delay_cost", "weighted_delay_cost", "applied_constraint_penalty",
                "final_training_reward", "final_replay_reward", "terminal", "rate_interval", "episode_rate_K_move", "delay_constraint_mode")
        row = {key: record[key] for key in keys if key in record}
        self.episodes[self.current_episode]["reward_steps"].append(row)

    def observe_step(self, context):
        mask = np.asarray(context["current_movement_mask"], dtype=bool)
        command = np.asarray(context["replay_policy_command_action"]).reshape(16, 3)
        actual = np.asarray(context["actual_executed_normalized_action"]).reshape(16, 3)
        self.stats["controlled"] += int(mask.sum())
        for prefix, action in (("actor", self.last_actor), ("command", command)):
            self.stats[prefix + "_positive"] += np.sum(action[mask] > .99, axis=0)
            self.stats[prefix + "_negative"] += np.sum(action[mask] < -.99, axis=0)
        speed = 5. * (command[:, 0] + 1.)
        actual_speed = 5. * (actual[:, 0] + 1.)
        self.stats["command_speed_sum"] += float(speed[mask].sum())
        self.stats["actual_speed_sum"] += float(actual_speed[mask].sum())
        self.stats["xy_truncated"] += int(np.count_nonzero(mask & (np.abs(speed - actual_speed) > 1e-6)))
        self.stats["z_truncated"] += int(np.count_nonzero(mask & (np.abs(command[:, 2] - actual[:, 2]) > 1e-6)))
        registry = context["rng_streams"]._numpy
        missing = EXOGENOUS_STREAMS.difference(registry)
        if missing:
            raise AssertionError("required common-exogenous stream is missing: " + repr(missing))
        states = {name: registry[name].bit_generator.state for name in sorted(EXOGENOUS_STREAMS)}
        self.episodes[self.current_episode]["exogenous_digests"].append(hashlib.sha256(json.dumps(states, sort_keys=True).encode()).hexdigest())
        if (int(context["interval"]) + 1) % 100 == 0:
            print(json.dumps(dict(phase="frozen_evaluation", scene=self.current_episode, completed_movement_interval=int(context["interval"]) + 1,
                                  branch_time=self.branch_time)), flush=True)

    def episode_summary(self):
        denominator = self.stats["controlled"]
        pairs = self.stats["pairs"]
        result = dict(fov_valid_fraction=self.stats["valid"] / pairs if pairs else None,
                      coverage_times_clip_I=self.stats["quality_sum"] / pairs if pairs else None,
                      population="assigned FOV UAV-task pairs at movement decision boundaries; not packet weighted",
                      policy_owned_uav_intervals=denominator,
                      mean_command_speed_mps=self.stats["command_speed_sum"] / denominator if denominator else None,
                      mean_actual_speed_mps=self.stats["actual_speed_sum"] / denominator if denominator else None,
                      xy_truncation_fraction=self.stats["xy_truncated"] / denominator if denominator else None,
                      altitude_truncation_fraction=self.stats["z_truncated"] / denominator if denominator else None)
        for prefix in ("actor", "command"):
            for sign in ("positive", "negative"):
                values = self.stats[prefix + "_" + sign]
                result[prefix + "_" + sign + "_saturation"] = dict(zip(("speed", "heading", "vertical"), (values / denominator).tolist() if denominator else [None] * 3))
        return result


def evaluate_job(plan_path, group, checkpoint_episode, *, branch_time=None, scene_indices=None):
    if torch.cuda._is_compiled():
        raise RuntimeError("use the verified isolated CPU launcher")
    torch.set_num_threads(1)
    plan = load_plan(plan_path)
    base = Path(plan_path).resolve().parent
    source = read_json(plan["configs"][group]["path"])
    expected_formal = effective_training_config(TrainingConfig(**source), MethodSpec.parse("td3_dinkelbach"))
    checkpoint = base / group / "checkpoints/models" / f"ep_{checkpoint_episode:04d}"
    models = checkpoint / "models.pt"
    if not models.exists():
        raise FileNotFoundError(models)
    scene_indices = tuple(scene_indices) if scene_indices is not None else tuple(plan["heldout_scene_indices"])
    name = "heldout" if branch_time is None else f"ranking_t{branch_time:04d}_uniform"
    output = base / group / "evaluations" / f"ep_{checkpoint_episode:04d}" / name
    result_path = output / "result.json"
    identity = dict(group=group, checkpoint_episode=checkpoint_episode, checkpoint_sha256=sha(models),
                    plan_sha256=sha(plan_path), scenes=list(scene_indices), branch_time=branch_time,
                    evaluation_contract=EVALUATION_CONTRACT, evaluation_source_sha256=sha(__file__))
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    if result_path.exists():
        cached = read_json(result_path)
        if cached.get("job_fingerprint") != fingerprint or cached.get("status") != "COMPLETED":
            raise ValueError("evaluation output exists with incompatible/incomplete identity")
        return cached
    output.mkdir(parents=True, exist_ok=True)
    source.update(total_episodes=3, mode="custom", run_directory=None, resume_dir=None,
                  enable_model_checkpoints=False, enable_full_resume=False, enable_plots=False, enable_csv=False,
                  replay_max_size=1, record_movement_diagnostics=False, routing_cost_audit=False, routing_training_diagnostics=False,
                  episode_rate_diagnostic_episodes=(1, 2, 3), episode_rate_diagnostic_max_records=500)
    config = TrainingConfig(**source)
    manifest = ScenarioManifest.load(plan["heldout_manifest"]["path"])
    training_manifest = ScenarioManifest.load(plan["train_manifest"]["path"])
    controller = EvaluationController(capture_times=plan["ranking"]["times_seconds"],
                                      candidate_seed=plan["ranking"]["candidate_seed"], branch_time=branch_time)
    rows = []

    def observe(row):
        compact = compact_metrics(row)
        compact["pilot_diagnostics"] = controller.episode_summary()
        rows.append(compact)

    kwargs = {}
    try:
        from routing_execution_summary import RoutingExecutionSummary
        kwargs["routing_execution_summary"] = RoutingExecutionSummary()
    except ImportError:
        pass
    started = time.monotonic()
    before = sha(models)
    with (output / "evaluation.log").open("w", encoding="utf-8") as log, contextlib.redirect_stdout(log):
        result = train(config, scenario_manifest=manifest, method_spec=MethodSpec.parse("td3_dinkelbach"), evaluation=True,
                       checkpoint_dir=str(checkpoint), expected_checkpoint_episodes=checkpoint_episode,
                       expected_checkpoint_formal_config=expected_formal,
                       expected_checkpoint_training_manifest=training_manifest,
                       evaluation_episode_indices=scene_indices, mutual_next_hop_guard=True,
                       diagnostic_controller=controller, reward_step_record_sink=controller.record_reward,
                       episode_observer=observe, **kwargs)
    if sha(models) != before or not all(result["evaluation_invariants"].values()):
        raise AssertionError("evaluation mutated checkpoint or training state")
    if any(module_modes(controller.agent).values()) or any(module_modes(controller.router).values()):
        raise AssertionError("evaluation modules are not frozen")
    if controller.frozen != dict(mu=controller.delay_state.current_mu_delay, lambda_cost=controller.router.lambda_cost,
                                 lambda_ee=controller.lambda_state.current_lambda, delay_update_count=controller.delay_state.update_count):
        raise AssertionError("frozen evaluation parameters changed")
    for scene, data in controller.episodes.items():
        records = data["reward_steps"]
        if len(records) != 500 or not records[-1]["terminal"]:
            raise AssertionError("evaluation must retain the true 500-second terminal")
        data["full_return"] = float(sum(r["final_training_reward"] for r in records))
        data["tail_returns"] = {str(t): float(sum(r["final_training_reward"] for r in records[t:])) for t in plan["ranking"]["times_seconds"]}
        write_json(output / f"scene_{scene:03d}_bounded_detail.json", data)
    payload = dict(status="COMPLETED", job_fingerprint=fingerprint, identity=identity, true_horizon_seconds=500,
                   learning_enabled=False, exploration_enabled=False, checkpoint_unchanged=True,
                   evaluation_invariants=result["evaluation_invariants"], frozen_parameters=controller.frozen,
                   physical_metrics=rows, details={str(k):str(output / f"scene_{k:03d}_bounded_detail.json") for k in controller.episodes},
                   wall_seconds=time.monotonic() - started,
                   delay_population="all system deadline-eligible packets including undelivered; no delivered-only latency percentile")
    write_json(result_path, payload)
    print(json.dumps(dict(status="COMPLETED", group=group, checkpoint_episode=checkpoint_episode, branch_time=branch_time)), flush=True)
    return payload


def evaluate_group(plan_path, group, checkpoint_episodes, *, ranking=False):
    plan = load_plan(plan_path)
    if any(ep not in plan["evaluation_checkpoint_episodes"] for ep in checkpoint_episodes):
        raise ValueError("checkpoint not in the pre-registered held-out evaluation design")
    for ep in checkpoint_episodes:
        evaluate_job(plan_path, group, ep)
    if ranking:
        ep = plan["ranking"]["checkpoint_episode"]
        base = evaluate_job(plan_path, group, ep)
        scene = plan["ranking"]["scene_index"]
        original = read_json(base["details"][str(scene)])
        rows = []
        for t in plan["ranking"]["times_seconds"]:
            alternative = evaluate_job(plan_path, group, ep, branch_time=t, scene_indices=(scene,))
            branch = read_json(alternative["details"][str(scene)])
            left = next(s for s in original["q_states"] if s["time_seconds"] == t)
            right = next(s for s in branch["q_states"] if s["time_seconds"] == t)
            if left != right or original["reward_steps"][:t] != branch["reward_steps"][:t]:
                raise AssertionError("candidate intervention did not share the exact same prefix/state/Q query")
            same_exogenous = original["exogenous_digests"] == branch["exogenous_digests"]
            if not same_exogenous:
                raise AssertionError("candidate pair does not share the required external random-event consumption")
            q1 = [c["q1"] for c in left["candidates"]]
            actual = [original["tail_returns"][str(t)], branch["tail_returns"][str(t)]]
            selected = int(np.argmax(q1)); best = int(np.argmax(actual))
            rows.append(dict(time_seconds=t, scenario_index=scene, state_sha256=left["state_sha256"],
                             active_uav_count=left["active_count"], q1=q1, empirical_full_terminal_returns=actual,
                             q_selected=selected, empirical_best=best, top1_correct=selected == best,
                             selection_regret=float(max(actual) - actual[selected]),
                             q1_absolute_errors=[abs(q - y) for q, y in zip(q1, actual)],
                             same_prefix_state_and_q_verified=True, exogenous_rng_consumption_exact=same_exogenous,
                             terminal=500, candidates=left["candidates"]))
        output = Path(plan_path).resolve().parent / group / "evaluations" / "ranking.json"
        write_json(output, dict(status="COMPLETED", group=group, checkpoint_episode=ep, pairs=rows,
                               continuation=plan["ranking"]["continuation"], limitation=plan["ranking"]["limitation"],
                               pair_count=len(rows), statistical_scope="two predeclared states; no population-wide accuracy claim"))
