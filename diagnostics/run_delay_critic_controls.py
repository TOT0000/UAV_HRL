"""Frozen-data, fixed-policy critic controls; never resume or edit a learner.

All continuations come from the previously verified full-500-second own-routing
rollouts. Experimental ratio/surplus objectives are hypotheses, NOT changes to
the production objective. No environment, actor or router is trained here.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["PYTORCH_NVML_BASED_CUDA_CHECK"] = "1"
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import numpy as np

SCHEMA = "delay-fixed-policy-critic-controls-v1"
CONDITIONS = ("td_fixed", "td_mu_sequence", "td_global_scale", "mc_episode_ratio", "mc_count_surplus", "mc_fixed")
TRAIN_SCENES = [0, 3, 6]
VALIDATION_SCENES = [1, 2, 4]
DEFAULT_SEEDS = [2026120901, 2026120902, 2026120903]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for attempt in range(6):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 5:
                raise
            time.sleep(.01 * 2 ** attempt)


def tail_sum(values):
    return np.cumsum(np.asarray(values, dtype=np.float64)[::-1], axis=0)[::-1].copy()


def delay_costs(v, n, *, prefix_v=0, prefix_n=0, n_reference=10.0, delta=.05):
    """Three distinct costs, all additive over the recorded tail.

    Ratio increments use cumulative deadline-window counts, NOT per-second
    ratios. Only interim empty populations map to zero; an empty FINAL episode
    is excluded because production skips its dual update.
    """
    v, n = np.asarray(v, dtype=np.int64), np.asarray(n, dtype=np.int64)
    if v.shape != n.shape or v.ndim != 1 or not len(v):
        raise ValueError("V/N must be nonempty aligned count vectors")
    if np.any(v < 0) or np.any(n < v) or not (0 <= prefix_v <= prefix_n):
        raise ValueError("invalid raw deadline-window counts")
    cv, cn = prefix_v + np.cumsum(v), prefix_n + np.cumsum(n)
    if cn[-1] <= 0:
        raise ValueError("N=0 final episodes require a separately declared objective")
    p = np.divide(cv, cn, out=np.zeros(len(v), dtype=np.float64), where=cn > 0)
    before = np.r_[prefix_v / prefix_n if prefix_n else 0., p[:-1]]
    ratio = (n_reference / 10.) * (p - before)
    ratio[-1] -= (n_reference / 10.) * delta
    return np.column_stack((v / 10., ratio, (v - delta * n) / 10.))


def mu_history(rows, eta=.05, initial=0.):
    used, after = [], []
    mu = float(initial)
    for row in rows:
        used.append(mu)
        n, v = int(row["system_eligible_packets"]), int(row["system_violated_packets"])
        if n:
            mu = max(0., mu + eta * (v / n - .05))
        after.append(mu)
    return np.asarray(used), np.asarray(after)


def scores(data, mu, condition, *, tails=False):
    cost_index = 1 if condition == "mc_episode_ratio" else 2 if condition == "mc_count_surplus" else 0
    prefix = "tail_" if tails else ""
    return data[prefix + "objective"] - float(mu) * data[prefix + "delay_costs"][:, cost_index]


def evaluate_predictions(predictions, labels, first_rows):
    from movement_diagnosis_analysis import spearman_with_reason
    result, grouped = [], {}
    for index, row in enumerate(first_rows):
        grouped.setdefault(row["snapshot_id"], []).append(index)
    for snapshot_id, indices in grouped.items():
        q, y = predictions[indices], labels[indices]
        selected, best = int(np.argmax(q)), int(np.argmax(y))
        rho, reason = spearman_with_reason(q, y)
        result.append(dict(snapshot_id=snapshot_id, scenario_index=first_rows[indices[0]]["scenario_index"],
                           spearman=rho, spearman_unavailable_reason=reason,
                           top1_correct=float(y[selected] == y[best]), selection_regret=float(y[best] - y[selected]),
                           selected_candidate=first_rows[indices[selected]]["candidate_id"],
                           best_candidate=first_rows[indices[best]]["candidate_id"]))
    return dict(snapshots=result, mean_spearman=float(np.mean([r["spearman"] for r in result if r["spearman"] is not None])),
                top1_accuracy=float(np.mean([r["top1_correct"] for r in result])),
                mean_regret=float(np.mean([r["selection_regret"] for r in result])),
                conditional_mc_mae=float(np.mean(np.abs(predictions - labels))),
                conditional_mc_rmse=float(np.sqrt(np.mean((predictions - labels) ** 2))))


def prepare(output, formal, *, steps=4000, seeds=DEFAULT_SEEDS):
    output, formal = Path(output).resolve(), Path(formal).resolve()
    if (output / "plan.json").exists():
        raise FileExistsError("Use an unused control directory; the saved plan is immutable")
    metadata = read_json(formal / "diagnosis_metadata.json")
    if metadata["execution_status"] != "COMPLETED" or not all(metadata["verification"].values()):
        raise ValueError("requires the verified complete formal dataset")
    sources = [json.loads(x) for x in (formal / "snapshot_source_results.jsonl").read_text(encoding="utf-8").splitlines()]
    candidates = [json.loads(x) for x in (formal / "candidate_results.jsonl").read_text(encoding="utf-8").splitlines()]
    output.mkdir(parents=True, exist_ok=True)
    source_inputs = {str(formal / f): sha(formal / f) for f in ("diagnosis_metadata.json", "snapshot_source_results.jsonl", "candidate_results.jsonl")}
    plan = dict(schema=SCHEMA, formal=str(formal), steps=steps, batch_size=64, seeds=list(seeds), conditions=list(CONDITIONS),
                train_scenes=TRAIN_SCENES, validation_scenes=VALIDATION_SCENES,
                continuation="frozen checkpoint online actor, no exploration, no smoothing; original own-used frozen greedy router",
                lambda_schedule="fixed at each checkpoint learner-used value", mu_sequence="actual episodes 181..200 learner-used values, saved before all training",
                estimator="conditional full-500-terminal path return; not exact expectation Q", groups={}, source_inputs=source_inputs,
                no_production_configuration_change=True, actor_training=False,
                optimizer_scope="new Adam on independent critic copies; not exact training resume",
                td_contract="original twin-min, gamma=1, tau/policy_delay/critic_lr; frozen reference continuation via verified next recorded command",
                h1_scope="episode_ratio and count_surplus are different declared research-target hypotheses; neither is an approved production correction",
                empty_final_population="excluded, no N=0 episodes in selected data",
                implicit_context_warning="original observation lacks mu/lambda and cumulative V/N; no architecture/features added",
                implementation_sha256={str(p): sha(p) for p in (Path(__file__).resolve(), REPO / "td3.py", REPO / "movement_action_encoding.py")},
                source_model_hashes=dict(metadata["checkpoint_sha256_before"]))
    for group in ("A", "D"):
        ck = Path(metadata["checkpoints"][group]["200"]["path"])
        ck_meta = read_json(ck / "metadata.json")
        config = ck_meta["movement_agent_configuration"]
        reference = metadata["checkpoints"][group]["200"]["last_update_reference"]
        if reference["cost_scale_packets"] != 10 or config["td3_delay_cost"]["system_dvp_target"] != .05:
            raise ValueError("this declared control is specific to the verified s=10, delta=.05 contract")
        group_sources = {r["scenario_index"]: r for r in sources if r["group"] == group}
        nref = float(np.median([group_sources[s]["system_eligible_packets"] for s in TRAIN_SCENES]))
        all_rows = [r for r in candidates if r["group"] == group]
        datasets, first_rows, trace_input_hashes = {"train": [], "validation": []}, {"train": [], "validation": []}, {}
        for row in all_rows:
            split = "train" if row["scenario_index"] in TRAIN_SCENES else "validation"
            if row["scenario_index"] not in TRAIN_SCENES + VALIDATION_SCENES:
                raise ValueError("unexpected source scene")
            if row["continuation_policy"] != "deterministic_actor":
                raise ValueError("unmatched continuation in source data")
            if row["reference"] != reference:
                # Dictionary annotations may differ; operative parameters may not.
                for key in ("lambda_ee", "mu_delay", "lambda_cost", "cost_scale_packets", "weights"):
                    if row["reference"][key] != reference[key]:
                        raise ValueError(f"unmatched reference {key}")
            path = Path(row["trajectory_path"])
            with np.load(path, allow_pickle=False) as z:
                z = {k: z[k] for k in z.files}
            trace_input_hashes[str(path)] = sha(path)
            start = int(z["interval"][0])
            if not np.array_equal(z["interval"], np.arange(start, 500)) or not row["terminal"]:
                raise ValueError("incomplete original horizon")
            if not np.array_equal(z["next_state"][:-1], z["state"][1:]):
                raise ValueError("recorded next-action alignment failed")
            source_path = Path(group_sources[row["scenario_index"]]["trajectory_path"])
            with np.load(source_path, allow_pickle=False) as src:
                prefix_v, prefix_n = int(src["violated"][:start].sum()), int(src["eligible"][:start].sum())
            trace_input_hashes[str(source_path)] = sha(source_path)
            if prefix_v + int(z["violated"].sum()) != row["system_violated_packets"] or prefix_n + int(z["eligible"].sum()) != row["system_eligible_packets"]:
                raise ValueError("prefix + suffix raw counts do not reconcile")
            reward_path = Path(row["job_directory"]) / "reward_steps.jsonl.gz"
            trace_input_hashes[str(reward_path)] = sha(reward_path)
            with __import__("gzip").open(reward_path, "rt", encoding="utf-8") as handle:
                records = [json.loads(x) for x in handle]
            # Persisted flat audited terms, not the incomplete base reward.
            geom = np.asarray([-r["c9_term"] - r["com_term"] for r in records])
            if any(r["c10_term"] != 0 or r["llm_term"] != 0 or r["potential_term"] != 0 or r["intrinsic_term"] != 0 for r in records):
                raise ValueError("unexpected additional reward components")
            objective = z["B_mbit"] - reference["lambda_ee"] * z["energy_j"] - geom
            costs = delay_costs(z["violated"], z["eligible"], prefix_v=prefix_v, prefix_n=prefix_n, n_reference=nref)
            done = np.zeros(len(objective), dtype=np.float32); done[-1] = 1
            next_action = np.concatenate((z["command"][1:], np.zeros((1, 48), dtype=np.float32)))
            data = dict(state=z["state"], action=z["command"], next_state=z["next_state"], next_action=next_action,
                        objective=objective, delay_costs=costs, tail_objective=tail_sum(objective), tail_delay_costs=tail_sum(costs), done=done)
            original_return = float(scores(data, reference["mu_delay"], "td_fixed", tails=True)[0])
            if abs(original_return - row["empirical_discounted_return"]) > .01:
                raise ValueError("unexplained original return reconstruction discrepancy")
            offset = sum(len(d["state"]) for d in datasets[split])
            first_rows[split].append(dict(index=offset, snapshot_id=row["snapshot_id"], candidate_id=row["candidate_id"],
                                           scenario_index=row["scenario_index"], source_job_directory=row["job_directory"],
                                           original_q1=row["q1"], original_empirical_return=row["empirical_discounted_return"],
                                           high_precision_minus_replay_return=original_return - row["empirical_discounted_return"]))
            datasets[split].append(data)
        group_plan = dict(checkpoint=str(ck), checkpoint_sha256={f: sha(ck / f) for f in ("models.pt", "metadata.json")},
                          reference=reference, n_reference=nref, configuration=config, first_rows=first_rows,
                          encoding=config.get("movement_critic_action_encoding", "raw_heading"), trajectory_sha256=trace_input_hashes)
        for split, chunks in datasets.items():
            merged = {k: np.concatenate([d[k] for d in chunks]) for k in chunks[0]}
            cache = output / f"data_{group}_{split}.npz"
            np.savez_compressed(cache, **merged)
            group_plan[split] = dict(path=str(cache), sha256=sha(cache), transition_count=len(merged["state"]), candidate_count=len(chunks))
            if split == "train":
                y = scores(merged, reference["mu_delay"], "td_fixed", tails=True)
                group_plan["global_scale"] = max(1., float(np.sqrt(np.mean(y ** 2))))
        # Freeze exactly the pre-checkpoint training prefix, without equating routing lambda and movement mu.
        history_path = Path(metadata["sources"][group]) / "training_history.csv"
        with history_path.open(encoding="utf-8-sig", newline="") as handle:
            history = [r for r in csv.DictReader(handle) if int(r["episode"]) <= 200]
        if len(history) != 200:
            raise ValueError("incomplete movement dual reconstruction prefix")
        eta = config["td3_delay_cost"]["eta_delay"]
        used, after = mu_history(history, eta=eta, initial=config["td3_delay_cost"]["initial_mu_delay"])
        if not np.isclose(used[-1], reference["mu_delay"], rtol=0, atol=1e-12):
            raise ValueError("reconstructed movement mu disagrees with frozen critic reference")
        group_plan["mu_episode_used_sequence"] = used[180:200].tolist()
        group_plan["history_prefix"] = history
        group_plan["history_prefix_sha256"] = hashlib.sha256(json.dumps(history, sort_keys=True).encode()).hexdigest()
        for seed in seeds:
            rng = np.random.default_rng(seed)
            indices = rng.integers(group_plan["train"]["transition_count"], size=(steps, 64), dtype=np.int32)
            sequence = np.asarray(group_plan["mu_episode_used_sequence"])[np.minimum(np.arange(steps) * 20 // steps, 19)]
            schedule_path = output / f"schedule_{group}_{seed}.npz"
            np.savez_compressed(schedule_path, indices=indices, mu=sequence)
            group_plan.setdefault("schedules", {})[str(seed)] = dict(path=str(schedule_path), sha256=sha(schedule_path))
        plan["groups"][group] = group_plan
    plan["created_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(output / "plan.json", plan)
    return plan


def train_job(output, group, seed, condition, *, limit=None):
    """One disposable critic pair; no actor/router/production optimizer update."""
    import torch
    from td3 import Critic
    torch.set_num_threads(1)
    torch.manual_seed(int(seed))
    output = Path(output).resolve()
    plan = read_json(output / "plan.json")
    gp = plan["groups"][group]
    for path, digest in plan["implementation_sha256"].items():
        if sha(path) != digest:
            raise ValueError("control implementation changed after plan freeze")
    job_dir = output / ("smoke" if limit is not None else "critics") / f"{group}_{seed}_{condition}"
    job_dir.mkdir(parents=True, exist_ok=True)
    if (job_dir / "result.json").exists():
        result = read_json(job_dir / "result.json")
        if result["plan_sha256"] != sha(output / "plan.json"):
            raise ValueError("cached critic result belongs to a different plan")
        return {k: result[k] for k in ("status", "group", "seed", "condition", "wall_seconds")}
    data = {}
    for split in ("train", "validation"):
        if sha(gp[split]["path"]) != gp[split]["sha256"]:
            raise ValueError("frozen dataset changed")
        with np.load(gp[split]["path"], allow_pickle=False) as z:
            data[split] = {k: z[k] for k in z.files}
    sp = gp["schedules"][str(seed)]
    if sha(sp["path"]) != sp["sha256"]:
        raise ValueError("saved paired schedule changed")
    with np.load(sp["path"], allow_pickle=False) as z:
        indices, mus = z["indices"], z["mu"]
    steps = int(limit or plan["steps"])
    ck = Path(gp["checkpoint"])
    for name, digest in gp["checkpoint_sha256"].items():
        if sha(ck / name) != digest:
            raise ValueError("original checkpoint changed")
    payload = torch.load(ck / "models.pt", map_location="cpu", weights_only=False)["td3"]
    critics = [Critic(619, 48, gp["encoding"]) for _ in range(2)]
    scale = gp["global_scale"] if condition == "td_global_scale" else 1.
    for index, critic in enumerate(critics, 1):
        critic.load_state_dict(payload[f"critic_{index}"])
        with torch.no_grad():
            critic.l5.weight.div_(scale); critic.l5.bias.div_(scale)
    targets = copy.deepcopy(critics)
    # Equal online/target initialization across all controls removes an unrelated
    # inherited target-lag transient; target actor is not used in fixed-policy evaluation.
    config = gp["configuration"]
    optimizers = [torch.optim.Adam(q.parameters(), lr=config["critic_learning_rate"]) for q in critics]
    tensors = {k: torch.as_tensor(data["train"][k], dtype=torch.float32) for k in ("state", "action", "next_state", "next_action", "done")}
    first = {s: np.asarray([r["index"] for r in gp["first_rows"][s]]) for s in ("train", "validation")}
    validation_s = torch.as_tensor(data["validation"]["state"][first["validation"]], dtype=torch.float32)
    validation_a = torch.as_tensor(data["validation"]["action"][first["validation"]], dtype=torch.float32)
    train_s = tensors["state"][first["train"]]; train_a = tensors["action"][first["train"]]
    final_mu = gp["reference"]["mu_delay"]
    started, observations, predictions = time.monotonic(), [], []
    objective = data["train"]["objective"]
    cost_idx = 1 if condition == "mc_episode_ratio" else 2 if condition == "mc_count_surplus" else 0
    loss_values, td_values = [], []
    progress = (job_dir / "progress.jsonl").open("w", encoding="utf-8", buffering=1)

    def observe(step, mu):
        with torch.no_grad():
            pv = critics[0](validation_s, validation_a).squeeze(-1).numpy() * scale
            pt = critics[0](train_s, train_a).squeeze(-1).numpy() * scale
        yv = scores(data["validation"], mu, condition, tails=True)[first["validation"]]
        yt = scores(data["train"], mu, condition, tails=True)[first["train"]]
        common = scores(data["validation"], final_mu, "td_fixed", tails=True)[first["validation"]]
        result = dict(step=step, mu=float(mu), validation=evaluate_predictions(pv, yv, gp["first_rows"]["validation"]),
                      train=evaluate_predictions(pt, yt, gp["first_rows"]["train"]),
                      validation_common_original_objective=evaluate_predictions(pv, common, gp["first_rows"]["validation"]),
                      recent_physical_target_mse=float(np.mean(loss_values)) if loss_values else None,
                      recent_physical_abs_td_error=float(np.mean(td_values)) if td_values else None,
                      wall_seconds=time.monotonic() - started)
        observations.append(result)
        for i, row in enumerate(gp["first_rows"]["validation"]):
            predictions.append(dict(**row, step=step, mu=float(mu), predicted_q1=float(pv[i]), return_own=float(yv[i]), return_common=float(common[i])))
        progress.write(json.dumps({k: result[k] for k in ("step", "mu", "wall_seconds")}) + "\n"); progress.flush()
        loss_values.clear(); td_values.clear()

    observe(0, float(mus[0]) if condition == "td_mu_sequence" else final_mu)
    for update in range(steps):
        ids = indices[update]
        mu = float(mus[update]) if condition == "td_mu_sequence" else final_mu
        immediate = (objective[ids] - mu * data["train"]["delay_costs"][ids, cost_idx]) / scale
        with torch.no_grad():
            if condition.startswith("mc_"):
                target = torch.as_tensor(scores(data["train"], mu, condition, tails=True)[ids] / scale, dtype=torch.float32).unsqueeze(-1)
            else:
                next_q = torch.minimum(*(q(tensors["next_state"][ids], tensors["next_action"][ids]) for q in targets))
                target = torch.as_tensor(immediate, dtype=torch.float32).unsqueeze(-1) + (1. - tensors["done"][ids].unsqueeze(-1)) * next_q
        for q, optimizer in zip(critics, optimizers):
            predicted = q(tensors["state"][ids], tensors["action"][ids])
            loss = torch.nn.functional.mse_loss(predicted, target)
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite diagnostic critic loss")
            td_values.append(float((predicted.detach() - target).abs().mean()) * scale)
            loss_values.append(float(loss.detach()) * scale ** 2)
            optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
        if (update + 1) % config["policy_delay"] == 0:
            with torch.no_grad():
                for q, target_q in zip(critics, targets):
                    for parameter, target_parameter in zip(q.parameters(), target_q.parameters()):
                        target_parameter.lerp_(parameter, config["tau"])
        if (update + 1) % 200 == 0 or update + 1 == steps:
            observe(update + 1, mu)
    progress.close()
    torch.save({f"critic_{i}": q.state_dict() for i, q in enumerate(critics, 1)}, job_dir / "critic_copies.pt")
    unchanged = all(sha(ck / name) == digest for name, digest in gp["checkpoint_sha256"].items())
    if not unchanged:
        raise AssertionError("original checkpoint modified")
    result = dict(schema=SCHEMA, status="COMPLETED", group=group, seed=seed, condition=condition, optimizer_steps=steps,
                  source_checkpoint_unchanged=unchanged, actor_updates=0, routing_updates=0, production_state_loaded_for_resume=False,
                  global_scale=scale, training_scene_count=3, validation_scene_count=3, observations=observations,
                  validation_predictions=predictions, wall_seconds=time.monotonic() - started,
                  plan_sha256=sha(output / "plan.json"), data_sha256={s: gp[s]["sha256"] for s in ("train", "validation")},
                  schedule_sha256=sp["sha256"], torch_version=torch.__version__, cpu_only=True,
                  target_initialization="copy of matching online critic, same for all conditions", actor_target_used=False,
                  continuation=plan["continuation"], finite_path_q_error_only=True)
    write_json(job_dir / "result.json", result)
    return {k: result[k] for k in ("status", "group", "seed", "condition", "wall_seconds")}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--formal-dir", type=Path)
    parser.add_argument("--phase", choices=("prepare", "smoke", "run", "job"), required=True)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--group", choices=("A", "D"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--condition", choices=CONDITIONS)
    args = parser.parse_args(argv)
    if args.phase == "prepare":
        if args.formal_dir is None or args.steps < 20:
            parser.error("prepare requires formal-dir and at least 20 updates")
        plan = prepare(args.output_dir, args.formal_dir, steps=args.steps)
        print(json.dumps({"status": "PREPARED", "groups": list(plan["groups"]), "steps": args.steps}), flush=True)
    elif args.phase == "job":
        if not all(x is not None for x in (args.group, args.seed, args.condition)):
            parser.error("job requires group, seed, condition")
        print(json.dumps(train_job(args.output_dir, args.group, args.seed, args.condition)), flush=True)
    else:
        plan = read_json(args.output_dir / "plan.json")
        jobs = [(g, s, c) for g in plan["groups"] for s in plan["seeds"] for c in plan["conditions"]]
        if args.phase == "smoke":
            jobs = [(g, plan["seeds"][0], c) for g in plan["groups"] for c in CONDITIONS]
        with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as pool:
            pending = {pool.submit(train_job, args.output_dir, *job, limit=20 if args.phase == "smoke" else None): job for job in jobs}
            for future in as_completed(pending):
                print(json.dumps(future.result()), flush=True)


if __name__ == "__main__":
    main()
