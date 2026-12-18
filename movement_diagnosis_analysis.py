"""Paired, scene-clustered analysis of frozen movement-policy diagnostics.

This module only reads diagnostic rows. It never loads a learner or runs an
environment. Random-action seeds are averaged within a scene before pairing.
Critic ranking is evaluated within each restored state, with Q1 primary.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import mean

import numpy as np


ANALYSIS_SCHEMA_VERSION = "movement-diagnosis-analysis-v1"
BOOTSTRAP_SEED = 20260817
BOOTSTRAP_REPLICATES = 4000
REWARD_TERMS = (
    "benefit_mbits", "energy_term", "c9_term", "c10_term", "com_term",
    "delay_term", "llm_term", "potential_term", "intrinsic_term",
)
METRICS = (
    "complete_ee_mbit_per_j", "B_mbit", "timely_mbit", "late_mbit", "energy_j",
    "dvp", "reward_sum", "discounted_return", "system_eligible_packets",
    "system_violated_packets", "fov_valid_fraction", "fov_quality",
    "actor_control_fraction",
) + tuple("reward_terms." + name for name in REWARD_TERMS)


def _number(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if math.isfinite(numeric) else None


def _value(row, key):
    value = row
    for part in key.split("."):
        if not isinstance(value, dict):
            return None
        value = value.get(part)
    return _number(value)


def _metric_mean(rows, key):
    values = [_value(row, key) for row in rows]
    if not values or any(value is None for value in values):
        return None
    return float(mean(values))


def average_ranks(values):
    """Ascending, one-based average ranks; exact ties share a rank."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("ranks require a finite one-dimensional array")
    order = np.argsort(values, kind="stable")
    result = np.empty(len(values), dtype=float)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        result[order[start:end]] = (start + 1 + end) / 2.0
        start = end
    return result


def spearman_with_reason(first, second):
    if len(first) != len(second) or len(first) < 3:
        return None, "fewer_than_three_paired_candidates"
    first, second = average_ranks(first), average_ranks(second)
    first, second = first - first.mean(), second - second.mean()
    denominator = float(np.linalg.norm(first) * np.linalg.norm(second))
    if denominator == 0:
        return None, "constant_Q_or_empirical_return_ranks"
    return float(np.clip(np.dot(first, second) / denominator, -1, 1)), None


def clustered_mean_interval(values, scene_ids, *, replicates=BOOTSTRAP_REPLICATES, seed=BOOTSTRAP_SEED):
    """Equal-weight scene means with scene-level percentile bootstrap CI."""
    by_scene = defaultdict(list)
    for value, scene in zip(values, scene_ids):
        numeric = _number(value)
        if numeric is not None:
            by_scene[str(scene)].append(numeric)
    scene_means = np.asarray([mean(by_scene[key]) for key in sorted(by_scene)], dtype=float)
    result = {"value": float(scene_means.mean()) if len(scene_means) else None,
              "ci95": None, "scene_count": len(scene_means),
              "observation_count": sum(map(len, by_scene.values())),
              "estimator": "equal_weight_mean_of_scene_means",
              "ci_method": "scene_cluster_percentile_bootstrap",
              "bootstrap_replicates": int(replicates), "bootstrap_seed": int(seed)}
    if len(scene_means) < 2:
        result["ci_unavailable_reason"] = "fewer_than_two_source_scenes"
        return result
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(scene_means), size=(replicates, len(scene_means)))
    estimates = scene_means[indices].mean(axis=1)
    result["ci95"] = np.quantile(estimates, [0.025, 0.975]).tolist()
    return result


def clustered_ratio_interval(numerators, denominators, scene_ids, *, replicates=BOOTSTRAP_REPLICATES, seed=BOOTSTRAP_SEED):
    by_scene = defaultdict(lambda: [0.0, 0.0])
    for numerator, denominator, scene in zip(numerators, denominators, scene_ids):
        if _number(numerator) is None or _number(denominator) is None:
            continue
        by_scene[str(scene)][0] += float(numerator)
        by_scene[str(scene)][1] += float(denominator)
    counts = np.asarray([by_scene[key] for key in sorted(by_scene)], dtype=float).reshape(-1, 2)
    total = counts.sum(axis=0)
    result = {"value": float(total[0] / total[1]) if total[1] else None,
              "numerator": float(total[0]), "denominator": float(total[1]),
              "scene_count": len(counts), "ci95": None,
              "estimator": "ratio_of_counts_with_scene_cluster_resampling",
              "ci_method": "scene_cluster_percentile_bootstrap"}
    if len(counts) < 2 or not total[1]:
        result["ci_unavailable_reason"] = "fewer_than_two_scenes_or_zero_denominator"
        return result
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(counts), size=(replicates, len(counts)))
    sums = counts[indices].sum(axis=1)
    estimates = sums[sums[:, 1] > 0, 0] / sums[sums[:, 1] > 0, 1]
    result["valid_bootstrap_replicates"] = len(estimates)
    result["ci95"] = np.quantile(estimates, [0.025, 0.975]).tolist() if len(estimates) else None
    return result


def _read_jsonl(path):
    if not path.is_file():
        return []
    rows = []
    with path.open(encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid completed diagnostic JSONL: {path}:{line_number}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"diagnostic row is not an object: {path}:{line_number}")
            rows.append(row)
    return rows


def _write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _write_csv(path, rows):
    fields = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _random_scene_aggregates(rows, warnings):
    by_scene = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if row.get("policy_id") == "random" or row.get("group") == "random":
            if row.get("scenario_id") is not None:
                by_scene[str(row["scenario_id"])][str(row.get("action_seed"))].append(row)
    result = {}
    for scene, seeds in by_scene.items():
        if "None" in seeds:
            warnings.append(f"random scene {scene}: action seed label unavailable")
        if any(len(replicates) > 1 for replicates in seeds.values()):
            warnings.append(f"random scene {scene}: repeated seed rows averaged within seed first")
        result[scene] = {}
        # Nested metric names are flattened only after reading each seed.
        for key in METRICS:
            values = [_metric_mean(replicates, key) for replicates in seeds.values()]
            result[scene][key] = float(mean(values)) if all(value is not None for value in values) else None
        result[scene]["random_seed_count"] = len(seeds)
    return result


def analyze_policy_rows(rows, warnings=None):
    warnings = [] if warnings is None else warnings
    random_scenes = _random_scene_aggregates(rows, warnings)
    policies = defaultdict(list)
    for row in rows:
        policy = row.get("policy_id")
        if policy is not None and policy != "random" and row.get("group") != "random":
            policies[str(policy)].append(row)
    summaries, paired_rows = {}, []
    for policy in sorted(policies):
        scene_rows = defaultdict(list)
        for row in policies[policy]:
            if row.get("scenario_id") is not None:
                scene_rows[str(row["scenario_id"])].append(row)
        pairs = []
        for scene in sorted(scene_rows.keys() & random_scenes.keys()):
            actor, random = scene_rows[scene], random_scenes[scene]
            pair = {"policy_id": policy, "group": actor[0].get("group"),
                    "checkpoint_episode": actor[0].get("checkpoint_episode"),
                    "scenario_id": scene, "roi_count": actor[0].get("roi_count"),
                    "random_seed_count": random["random_seed_count"]}
            for key in METRICS:
                a, r = _metric_mean(actor, key), random[key]
                pair["actor_" + key] = a
                pair["random_" + key] = r
                pair["delta_" + key] = a - r if a is not None and r is not None else None
            pairs.append(pair)
        if not pairs:
            warnings.append(f"{policy}: no paired actor/random source scenes yet")
        metrics = {}
        for key in METRICS:
            complete_pairs = [pair for pair in pairs if pair["delta_" + key] is not None]
            estimate = clustered_mean_interval(
                [pair["delta_" + key] for pair in complete_pairs],
                [pair["scenario_id"] for pair in complete_pairs],
            )
            estimate["actor_scene_mean"] = float(mean(pair["actor_" + key] for pair in complete_pairs)) if complete_pairs else None
            estimate["random_scene_mean"] = float(mean(pair["random_" + key] for pair in complete_pairs)) if complete_pairs else None
            metrics[key] = estimate
        pooled = {}
        for source in ("actor", "random"):
            complete = [pair for pair in pairs if pair[source + "_B_mbit"] is not None and pair[source + "_energy_j"] is not None]
            energy = sum(pair[source + "_energy_j"] for pair in complete)
            pooled[source + "_complete_ee_mbit_per_j"] = sum(pair[source + "_B_mbit"] for pair in complete) / energy if energy > 0 else None
            pooled[source + "_complete_ee_scene_count"] = len(complete)
            counts = [pair for pair in pairs if pair[source + "_system_eligible_packets"] is not None and pair[source + "_system_violated_packets"] is not None]
            eligible = sum(pair[source + "_system_eligible_packets"] for pair in counts)
            violated = sum(pair[source + "_system_violated_packets"] for pair in counts)
            pooled[source + "_dvp"] = violated / eligible if eligible > 0 else None
            pooled[source + "_system_eligible_packets"] = eligible if counts else None
            pooled[source + "_system_violated_packets"] = violated if counts else None
            pooled[source + "_dvp_scene_count"] = len(counts)
        tradeoff_pairs = [pair for pair in pairs if pair["delta_reward_sum"] is not None and pair["delta_complete_ee_mbit_per_j"] is not None]
        tradeoff = clustered_mean_interval(
            [float(pair["delta_reward_sum"] > 0 and pair["delta_complete_ee_mbit_per_j"] < 0) for pair in tradeoff_pairs],
            [pair["scenario_id"] for pair in tradeoff_pairs],
        )
        summaries[policy] = {"group": policies[policy][0].get("group"),
                             "checkpoint_episode": policies[policy][0].get("checkpoint_episode"),
                             "paired_scene_count": len(pairs),
                             "random_seed_counts": sorted({pair["random_seed_count"] for pair in pairs}),
                             "metrics": metrics, "pooled": pooled,
                             "reward_up_ee_down_scene_fraction": tradeoff}
        paired_rows.extend(pairs)
    return summaries, paired_rows


def _candidate_order(row):
    candidate = str(row.get("candidate_id", ""))
    return (0 if candidate == "actor" else 1, candidate)


def rank_snapshot(rows, *, q_key="q1"):
    candidates = sorted(
        [row for row in rows if _value(row, q_key) is not None and _value(row, "empirical_discounted_return") is not None],
        key=_candidate_order,
    )
    if not candidates:
        return None, []
    q = [_value(row, q_key) for row in candidates]
    empirical = [_value(row, "empirical_discounted_return") for row in candidates]
    correlation, reason = spearman_with_reason(q, empirical)
    selected = int(np.argmax(q))  # Stable actor-first tie-break, reported explicitly.
    q_best = [i for i, value in enumerate(q) if value == max(q)]
    empirical_best = [i for i, value in enumerate(empirical) if value == max(empirical)]
    result = {"candidate_count": len(candidates), "q_key": q_key,
              "spearman": correlation, "spearman_unavailable_reason": reason,
              "selected_candidate_id": candidates[selected].get("candidate_id"),
              "q_top_tie_count": len(q_best), "empirical_top_tie_count": len(empirical_best),
              "top1_correct": float(selected in empirical_best),
              "top1_fractional_tie_correct": mean(float(i in empirical_best) for i in q_best),
              "selection_regret": max(empirical) - empirical[selected],
              "q_tie_break": "actor_first_then_candidate_id_lexicographic",
              "actor_predicted_better_count": 0, "actor_reversal_count": 0,
              "actor_actual_tie_when_predicted_better_count": 0,
              "actor_q_tie_count": 0, "actor_random_pair_count": 0}
    actor_indices = [i for i, row in enumerate(candidates) if row.get("candidate_id") == "actor"]
    delta_pairs = []
    if len(actor_indices) == 1:
        actor = actor_indices[0]
        result["actor_q"] = q[actor]
        result["actor_empirical_return"] = empirical[actor]
        for i, candidate in enumerate(candidates):
            if i == actor:
                continue
            dq, dr = q[actor] - q[i], empirical[actor] - empirical[i]
            predicted_better = dq > 0
            result["actor_random_pair_count"] += 1
            result["actor_predicted_better_count"] += int(predicted_better)
            result["actor_reversal_count"] += int(predicted_better and dr < 0)
            result["actor_actual_tie_when_predicted_better_count"] += int(predicted_better and dr == 0)
            result["actor_q_tie_count"] += int(dq == 0)
            delta_pairs.append({"random_candidate_id": candidate.get("candidate_id"),
                                "delta_q": dq, "delta_empirical_return": dr,
                                "actor_predicted_better_but_return_worse": bool(predicted_better and dr < 0)})
    return result, delta_pairs


def analyze_candidate_rows(rows, warnings=None):
    warnings = [] if warnings is None else warnings
    snapshots = defaultdict(list)
    for row in rows:
        if row.get("scenario_id") is None or row.get("snapshot_id") is None:
            warnings.append("candidate row lacks source scenario or snapshot identity; excluded from clustered ranking")
            continue
        key = (str(row.get("group", "unknown")), row.get("checkpoint_episode"), str(row.get("scenario_id")), str(row.get("snapshot_id")))
        snapshots[key].append(row)
    by_policy, snapshot_rows, pair_rows = defaultdict(list), [], []
    for (group, episode, scene, snapshot), candidates in sorted(snapshots.items(), key=lambda item: str(item[0])):
        identity = {"group": group, "checkpoint_episode": episode, "scenario_id": scene,
                    "snapshot_id": snapshot, "branch_time_seconds": candidates[0].get("branch_time_seconds")}
        if any(row.get("snapshot_replay_verified") is False for row in candidates):
            warnings.append(f"excluded entire failed snapshot replay: {group}/{snapshot}")
            continue
        unique = {}
        for candidate in candidates:
            cid = str(candidate.get("candidate_id"))
            if cid in unique:
                raise ValueError(f"duplicate candidate in restored state: {group}/{snapshot}/{cid}")
            unique[cid] = candidate
        if set(unique) != {"actor", "random_1", "random_2", "random_3", "random_4"}:
            warnings.append(f"incomplete candidate set: {group}/{snapshot}: {sorted(unique)}")
            continue
        if any(_value(row, "q1") is None or _value(row, "empirical_discounted_return") is None for row in unique.values()):
            warnings.append(f"unavailable Q1/return in five-candidate set: {group}/{snapshot}")
            continue
        primary, deltas = rank_snapshot(list(unique.values()), q_key="q1")
        if primary is None:
            warnings.append(f"no finite Q1/return candidates: {group}/{snapshot}")
            continue
        row = {**identity, **primary}
        for key in ("q2", "q_min"):
            secondary = None
            if all(_value(candidate, key) is not None for candidate in unique.values()):
                secondary, _ = rank_snapshot(list(unique.values()), q_key=key)
            for metric in ("spearman", "top1_correct", "selection_regret"):
                row[key + "_" + metric] = secondary[metric] if secondary is not None else None
        snapshot_rows.append(row)
        by_policy[f"{group}_ep{int(episode):04d}" if episode is not None else group].append(row)
        pair_rows.extend({**identity, **delta} for delta in deltas)
    summaries = {}
    for policy, observations in sorted(by_policy.items()):
        scenes = [row["scenario_id"] for row in observations]
        statistics = {key: clustered_mean_interval([row.get(key) for row in observations], scenes)
                      for key in ("spearman", "top1_correct", "top1_fractional_tie_correct", "selection_regret",
                                  "q2_spearman", "q2_top1_correct", "q2_selection_regret",
                                  "q_min_spearman", "q_min_top1_correct", "q_min_selection_regret")}
        statistics["actor_advantage_reversal_fraction"] = clustered_ratio_interval(
            [row["actor_reversal_count"] for row in observations],
            [row["actor_predicted_better_count"] for row in observations], scenes,
        )
        cross_state = [(row.get("actor_q"), row.get("actor_empirical_return"))
                       for row in observations if row.get("actor_q") is not None]
        cross_correlation, cross_reason = spearman_with_reason(
            [pair[0] for pair in cross_state], [pair[1] for pair in cross_state]
        )
        summaries[policy] = {"primary_critic": "q1", "snapshot_count": len(observations),
                             "source_scene_count": len(set(scenes)), "statistics": statistics,
                             "q_top_tied_snapshots": sum(row["q_top_tie_count"] > 1 for row in observations),
                             "constant_rank_snapshots": sum(row["spearman"] is None for row in observations),
                             "actor_random_pair_count": sum(row["actor_random_pair_count"] for row in observations),
                             "cross_state_actor_q_return_spearman": cross_correlation,
                             "cross_state_correlation_unavailable_reason": cross_reason,
                             "cross_state_interpretation": "context only; mixes scene difficulty and episode time",
                             "absolute_q_error": None,
                             "absolute_q_error_reason": "deterministic continuation is not exact target-policy-smoothed Q ground truth"}
    return summaries, snapshot_rows, pair_rows


def _plot_axes(plt, title, nrows=1, ncols=1, figsize=None):
    figure, axes = plt.subplots(nrows, ncols, figsize=figsize or (11, 5), squeeze=False)
    figure.suptitle(title)
    return figure, axes


def _missing(axis, message="Not yet executed / diagnostic rows unavailable"):
    axis.text(.5, .5, message, ha="center", va="center", transform=axis.transAxes, wrap=True)
    axis.set_xticks([])
    axis.set_yticks([])


def _save_figure(figure, directory, name, plt):
    figure.tight_layout(rect=(0, 0, 1, .96))
    paths = []
    for suffix in ("png", "svg"):
        path = directory / f"{name}.{suffix}"
        figure.savefig(path, dpi=160)
        paths.append(str(path.name))
    plt.close(figure)
    return paths


def _draw_interval(axis, x, estimate, *, color="tab:blue", scale=1):
    value = estimate.get("value")
    if value is None:
        return
    interval = estimate.get("ci95")
    if interval is not None:
        axis.vlines(x, interval[0] * scale, interval[1] * scale, color=color, linewidth=2)
    axis.scatter([x], [value * scale], color=color, zorder=4)


def write_figures(output_dir, policy_summary, paired_rows, rank_summary, snapshot_rows, delta_rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    directory = Path(output_dir) / "figures"
    directory.mkdir(parents=True, exist_ok=True)
    figures = []
    policy_ids = sorted(policy_summary)
    paired_metrics = (
        ("complete_ee_mbit_per_j", 1e6, "Complete EE (bit/J)"),
        ("B_mbit", 1, "Complete useful delivery B (Mbit)"),
        ("energy_j", 1e-6, "Movement energy E (MJ)"),
        ("dvp", 100, "System deadline violation (%)"),
    )
    figure, axes = _plot_axes(plt, "Paired fixed scenes: actor vs mean of random-action seeds", 2, 2, (13, 8))
    for axis, (metric, scale, label) in zip(axes.flat, paired_metrics):
        available = False
        for index, policy in enumerate(policy_ids):
            pairs = [row for row in paired_rows if row["policy_id"] == policy and row["delta_" + metric] is not None]
            for row in pairs:
                available = True
                axis.plot([index - .16, index + .16], [row["random_" + metric] * scale, row["actor_" + metric] * scale], color=".7", alpha=.5, linewidth=.7)
                axis.scatter(index - .16, row["random_" + metric] * scale, color="tab:orange", s=10, alpha=.65)
                axis.scatter(index + .16, row["actor_" + metric] * scale, color="tab:blue", s=10, alpha=.65)
        if not available:
            _missing(axis)
        else:
            axis.set_xticks(range(len(policy_ids)), policy_ids, rotation=25, ha="right")
            axis.grid(axis="y", alpha=.2)
        axis.set_ylabel(label)
    axes[0, 0].plot([], [], color="tab:orange", marker="o", linestyle="", label="Random seed mean")
    axes[0, 0].plot([], [], color="tab:blue", marker="o", linestyle="", label="Deterministic actor")
    axes[0, 0].legend(fontsize=8)
    figures.extend(_save_figure(figure, directory, "01_paired_scene_outcomes", plt))

    figure, axes = _plot_axes(plt, "Actor - random: signed episode reward components", figsize=(13, 6))
    axis = axes[0, 0]
    if not paired_rows:
        _missing(axis)
    else:
        x = np.arange(len(policy_ids))
        positive, negative = np.zeros(len(x)), np.zeros(len(x))
        missing_terms = []
        for term in REWARD_TERMS:
            values = [policy_summary[policy]["metrics"]["reward_terms." + term]["value"] for policy in policy_ids]
            if any(value is None for value in values):
                missing_terms.append(term)
                continue
            values = np.asarray(values)
            bottom = np.where(values >= 0, positive, negative)
            axis.bar(x, values, bottom=bottom, label=term)
            positive += np.maximum(values, 0)
            negative += np.minimum(values, 0)
        for index, policy in enumerate(policy_ids):
            _draw_interval(axis, index, policy_summary[policy]["metrics"]["reward_sum"], color="black")
        axis.axhline(0, color=".4", linewidth=.8)
        axis.set_xticks(x, policy_ids, rotation=25, ha="right")
        axis.set_ylabel("Reward units; black point / interval = total paired difference / scene CI")
        axis.legend(fontsize=7, ncol=3)
        if missing_terms:
            axis.text(.01, .02, "Unavailable components: " + ", ".join(missing_terms), transform=axis.transAxes, fontsize=8)
    figures.extend(_save_figure(figure, directory, "02_reward_component_differences", plt))

    groups = sorted({row["group"] for row in delta_rows})
    figure, axes = _plot_axes(plt, "Within restored state: actor - random, Q1 vs empirical return", 1, max(len(groups), 1), (max(7, len(groups) * 6), 5))
    if not groups:
        _missing(axes[0, 0])
    for axis, group in zip(axes.flat, groups):
        rows = [row for row in delta_rows if row["group"] == group]
        x = [row["delta_q"] for row in rows]
        y = [row["delta_empirical_return"] for row in rows]
        colors = ["tab:red" if row["actor_predicted_better_but_return_worse"] else "tab:blue" for row in rows]
        axis.scatter(x, y, c=colors, alpha=.55, s=18)
        axis.axhline(0, color=".4", linewidth=.8)
        axis.axvline(0, color=".4", linewidth=.8)
        axis.set(title=group, xlabel="Q1(actor) - Q1(random)", ylabel="Empirical G(actor) - G(random)")
        axis.text(.02, .98, "Red: Q1 prefers actor, rollout return is worse", transform=axis.transAxes, va="top", fontsize=8)
    figures.extend(_save_figure(figure, directory, "03_within_state_delta_q_return", plt))

    figure, axes = _plot_axes(plt, "Q1 candidate ranking; confidence intervals cluster by source scene", 1, 3, (14, 5))
    rank_ids = sorted(rank_summary)
    for axis, metric, label in zip(axes.flat, ("top1_correct", "spearman", "selection_regret"), ("Top-1 correct fraction", "Within-state Spearman", "Selected-action return regret")):
        if not rank_ids:
            _missing(axis)
        for index, policy in enumerate(rank_ids):
            _draw_interval(axis, index, rank_summary[policy]["statistics"][metric])
        axis.set_xticks(range(len(rank_ids)), rank_ids, rotation=20, ha="right")
        axis.set_ylabel(label)
        axis.grid(axis="y", alpha=.2)
    figures.extend(_save_figure(figure, directory, "04_critic_ranking_summary", plt))

    figure, axes = _plot_axes(plt, "Fixed-validation performance across checkpoints", 2, 2, (12, 8))
    for axis, (metric, scale, label) in zip(axes.flat, paired_metrics):
        plotted = False
        groups = sorted({str(item["group"]) for item in policy_summary.values()})
        for group in groups:
            points = [item for item in policy_summary.values() if str(item["group"]) == group and item["checkpoint_episode"] is not None]
            points.sort(key=lambda item: int(item["checkpoint_episode"]))
            valid = [item for item in points if item["metrics"][metric]["actor_scene_mean"] is not None]
            if valid:
                plotted = True
                axis.plot([item["checkpoint_episode"] for item in valid], [item["metrics"][metric]["actor_scene_mean"] * scale for item in valid], marker="o", label=group + " actor")
                axis.plot([item["checkpoint_episode"] for item in valid], [item["metrics"][metric]["random_scene_mean"] * scale for item in valid], linestyle="--", alpha=.6, label=group + " paired random")
        if not plotted:
            _missing(axis)
        else:
            axis.legend(fontsize=8)
            axis.grid(alpha=.2)
        axis.set(xlabel="Checkpoint completed episodes", ylabel=label)
    figures.extend(_save_figure(figure, directory, "05_checkpoint_validation_comparison", plt))
    return figures


def _reward_audit(rows):
    residuals, missing_terms, failed_freeze = [], 0, 0
    reported_residuals = []
    for row in rows:
        terms = [_value(row, "reward_terms." + key) for key in REWARD_TERMS]
        total = _value(row, "reward_sum")
        if total is None or any(term is None for term in terms):
            missing_terms += 1
        else:
            residuals.append(abs(math.fsum(terms) - total))
        reported = _value(row, "reward_reconciliation_max_abs")
        if reported is not None:
            reported_residuals.append(reported)
        invariants = row.get("evaluation_invariants")
        if isinstance(invariants, dict) and any(value is False for value in invariants.values()):
            failed_freeze += 1
    return {"episode_component_audit_count": len(residuals),
            "rows_missing_complete_reward_components": missing_terms,
            "episode_sum_max_absolute_residual": max(residuals) if residuals else None,
            "step_max_absolute_residual_reported_by_runner": max(reported_residuals) if reported_residuals else None,
            "rows_with_failed_evaluation_invariant": failed_freeze,
            "interpretation": "missing components are unknown, never filled with zero"}


def _format_number(value, digits=3):
    return "未提供／不足" if value is None else f"{float(value):.{digits}f}"


def _format_estimate(estimate, scale=1, digits=3):
    value = estimate.get("value")
    if value is None:
        return "未提供／不足"
    result = _format_number(value * scale, digits)
    interval = estimate.get("ci95")
    return result + (f" [{interval[0] * scale:.{digits}f}, {interval[1] * scale:.{digits}f}]" if interval is not None else " [CI不足]")


def write_report(output_dir, summary):
    metadata = summary["metadata"]
    verification = metadata.get("verification") or {}
    policies = summary["policy_comparison"]
    ranking = summary["critic_ranking"]
    smoke = bool(metadata.get("smoke", False))
    completed = str(metadata.get("execution_status", "")).lower() in {"completed", "complete", "success", "finished"}
    audit = summary["reward_audit"]
    reconciliation_ok = (audit["episode_component_audit_count"] > 0
                         and audit["rows_missing_complete_reward_components"] == 0
                         and audit["episode_sum_max_absolute_residual"] <= 1e-6
                         and (audit["step_max_absolute_residual_reported_by_runner"] is None
                              or audit["step_max_absolute_residual_reported_by_runner"] <= 1e-6))
    policy_validated = (verification.get("no_training_updates") is True
                        and verification.get("reward_reconciled") is True
                        and not smoke and completed and reconciliation_ok
                        and summary["reward_audit"]["rows_with_failed_evaluation_invariant"] == 0)
    ranking_validated = policy_validated and verification.get("snapshot_replay") is True
    lines = ["# Movement actor／critic 固定條件診斷", "",
             f"執行狀態：`{metadata.get('execution_status', '未提供')}`；"
             f"{'這是 smoke 測試，不能代表完整正式診斷。' if smoke else '本報告只統計已實際寫出的原始結果。'}", "",
             f"已讀取 policy comparison {summary['input_counts']['episode_rows']} 列、candidate rollout "
             f"{summary['input_counts']['candidate_rows']} 列；無資料的測試與圖明確保留為尚未執行，沒有補造結果。", "",
             "## 已確認：比較與統計定義", "",
             "Complete EE 的分子是準時加逾時完整交付的 useful Mbit，分母是 UAV movement energy J。"
             "下表保留 ratio-of-sums 的 pooled EE；配對差異與 CI 則先在各場景內平均 random action seeds，"
             "再以場景為等權單位計算 actor−random，兩個估計量不可混稱。", "",
             "CI 是以來源 scenario 為群的 95% percentile bootstrap。同一場景的不同 random seeds、"
             "不同 snapshot 與候選不當作獨立場景。Spearman 使用 exact ties 的平均名次；候選不足三個或"
             "排名常數時回報不足。Q1 是 actor objective 的主要排序，Q2／min(Q1,Q2) 為次要診斷。", "",
             "資料、seeds、程式版本、來源 checkpoint、固定 routing 與 dual 參數見 "
             "[diagnosis_metadata.json](diagnosis_metadata.json)。逐場景配對見 "
             "[paired_scene_results.csv](paired_scene_results.csv)，逐 snapshot 與候選差異見 "
             "[snapshot_ranking_results.csv](snapshot_ranking_results.csv)、[actor_random_delta_results.csv](actor_random_delta_results.csv)。", "",
             "## 測試一：固定 routing、共同參考 reward 的 actor／random 比較", ""]
    if not policies:
        lines.append("尚無可配對的 actor／random episode 結果；目前無法判斷 deterministic actor 是否低於暖身 random 策略。")
    else:
        lines.extend(["| Policy | 場景數 | Random seeds／場景 | Actor pooled EE bit/J | Random pooled EE bit/J | 配對 EE 差 bit/J [95% CI] | 配對 reward 差 [95% CI] | 配對 DVP 差百分點 [95% CI] |",
                      "|---|---:|---|---:|---:|---|---|---|"])
        for policy, result in policies.items():
            pooled = result["pooled"]
            actor = pooled.get("actor_complete_ee_mbit_per_j")
            random = pooled.get("random_complete_ee_mbit_per_j")
            lines.append(f"| {policy} | {result['paired_scene_count']} | {result['random_seed_counts']} | "
                         f"{_format_number(actor * 1e6 if actor is not None else None)} | "
                         f"{_format_number(random * 1e6 if random is not None else None)} | "
                         f"{_format_estimate(result['metrics']['complete_ee_mbit_per_j'], 1e6)} | "
                         f"{_format_estimate(result['metrics']['reward_sum'])} | "
                         f"{_format_estimate(result['metrics']['dvp'], 100)} |")
        lines.extend(["", "各項 signed reward 的 actor−random 差如下；正值表示該項使 actor 的分數較高。"
                      "缺少的項目顯示未提供，不推定它等於零。", "",
                      "| Policy | B | −λE | C9 | C10 | COM | Delay | LLM | Potential | Intrinsic |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for policy, result in policies.items():
            terms = [_format_number(result["metrics"]["reward_terms." + name]["value"]) for name in REWARD_TERMS]
            lines.append("| " + policy + " | " + " | ".join(terms) + " |")
        lines.extend(["", "B、E、VS 有效性／品質、actor 控制比例及所有成本個別配對 CI 保存在 "
                      "[analysis_summary.json](analysis_summary.json) 與 [policy_summary.csv](policy_summary.csv)。"
                      "本分析沒有執行 penalty 移除後的重新訓練，也沒有把離線分數重算當作政策改善。"])
    lines.extend(["", "## 測試二：相同 snapshot、第一步候選不同、後續固定 actor", ""])
    if not ranking:
        lines.append("尚無完整且通過 replay 的五候選 snapshot 結果。不能拿整集 random return 與 Q(actor) 比較後宣稱 critic 判斷錯誤。")
    else:
        lines.extend(["| Policy | Snapshots／來源場景 | Q1同狀態Spearman [95% CI] | Q1第一名實測最佳比例 [95% CI] | Q1選擇regret [95% CI] | Q1預測actor較好卻實測較差比例 [95% CI] |",
                      "|---|---|---|---|---|---|"])
        for policy, result in ranking.items():
            stats = result["statistics"]
            lines.append(f"| {policy} | {result['snapshot_count']}/{result['source_scene_count']} | "
                         f"{_format_estimate(stats['spearman'])} | {_format_estimate(stats['top1_correct'])} | "
                         f"{_format_estimate(stats['selection_regret'])} | "
                         f"{_format_estimate(stats['actor_advantage_reversal_fraction'])} |")
        lines.extend(["", "錯序比例的分母僅含 Q1(actor)>Q1(random) 的候選配對；Q ties 不納入該分母，"
                      "empirical ties 不是錯序。Top-1 採穩定的 actor-first、再依 candidate ID 排序決定 Q tie，"
                      "並另存 Q tied-first 的 fractional correctness，避免把有利 tie 當成明確優勢。"
                      "Regret 是候選中實測最佳 return 減去 Q1 選中的 return，並非全連續動作空間的最優損失。", "",
                      "跨狀態 actor Q／return Spearman 另存於 summary，僅供背景，會混入場景與時間差異。"
                      "主要證據仍是同一狀態的候選排序。沒有用待檢驗 critic 的尾估值當唯一真值；"
                      "deterministic continuation 與 TD3 target-policy smoothing 仍有差異，故沒有把絕對 Q 誤差"
                      "報為精確 ground truth。時間上限／bootstrap 的其他限制以 runner metadata 為準。"])
    lines.extend(["", "## 較支持與尚無法判斷", ""])
    found_tradeoff, found_actor_better, found_rank_error = False, False, False
    for policy, result in policies.items():
        ee = result["metrics"]["complete_ee_mbit_per_j"]
        reward = result["metrics"]["reward_sum"]
        if policy_validated and ee.get("ci95") and reward.get("ci95") and ee["ci95"][1] < 0 < reward["ci95"][0]:
            found_tradeoff = True
            lines.append(f"- {policy}：共同參考 reward 的配對 CI 為正、EE 配對 CI 為負，較支持存在 reward／EE 的目標取捨。"
                         "必須結合上表的懲罰分項與 DVP／VS 品質判斷是否符合原本任務目標；這不等於 reward 一定設計錯誤。")
        if policy_validated and ee.get("ci95") and ee["ci95"][0] > 0:
            found_actor_better = True
            lines.append(f"- {policy}：固定條件下 actor 的 EE 配對 CI 高於 random；原訓練曲線不足以代表 deterministic actor 的品質。")
    for policy, result in ranking.items():
        stats = result["statistics"]
        reversal = stats["actor_advantage_reversal_fraction"]
        regret = stats["selection_regret"]
        if ranking_validated and reversal.get("ci95") and regret.get("ci95") and reversal["ci95"][0] > 0 and regret["ci95"][0] > 0:
            found_rank_error = True
            lines.append(f"- {policy}：跨來源場景可見正的錯序比例與候選 selection regret，較支持 deterministic-continuation 比較下存在 critic 排序誤判。"
                         "尚不能排除 target smoothing 差異，也不能單憑此認定它是暖機 EE 差距的唯一主因。")
    if found_tradeoff and found_rank_error:
        lines.append("- 兩類證據可以同時存在，這批資料不適合強迫二選一。")
    if not found_tradeoff and not found_rank_error and not found_actor_better:
        lines.append("目前未達到上述方向性 CI 與驗證條件，主要原因尚無法判斷。請依個別實測數值與 CI，避免把訓練前後的相關性當成因果。")
    if not policy_validated or not ranking_validated:
        lines.append("本批仍有 smoke、未完成或驗證未提供／未通過的部分；這些部分僅作流程診斷，不作正式原因結論。")
    lines.extend(["", "## 驗證、限制與重現", "",
                  "```json", json.dumps({"verification": verification, "reward_audit": summary["reward_audit"]}, ensure_ascii=False, indent=2), "```", ""])
    limitations = list(metadata.get("limitations") or []) + list(summary["warnings"])
    if limitations:
        lines.extend("- " + str(item).replace("\n", " ") for item in dict.fromkeys(limitations))
    else:
        lines.append("尚未提供額外 runner 限制；不代表所有混淆因素已排除。")
    lines.extend(["", "只重算現有診斷資料（不啟動環境或訓練）：", "", "```powershell",
                  f"python -X utf8 movement_diagnosis_analysis.py \"{Path(output_dir).resolve()}\"", "```", "",
                  "## 圖表", ""])
    for name, title in (
        ("01_paired_scene_outcomes", "配對場景 EE、B、E、DVP"),
        ("02_reward_component_differences", "Actor 相對 random 的 signed reward 分項差異"),
        ("03_within_state_delta_q_return", "同 snapshot ΔQ1 與 Δempirical return"),
        ("04_critic_ranking_summary", "Q1 排序正確率、相關性與候選 regret"),
        ("05_checkpoint_validation_comparison", "固定驗證場景的 checkpoint 比較"),
    ):
        lines.extend([f"### {title}", "", f"![{title}](figures/{name}.png)", ""])
    (Path(output_dir) / "report_zh_TW.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def analyze_diagnosis(output_dir):
    """Read raw rows and write summaries, five chart types, and a zh-TW report."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = output_dir / "diagnosis_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8-sig")) if metadata_path.is_file() else {}
    episode_rows = _read_jsonl(output_dir / "episode_results.jsonl")
    candidate_rows = _read_jsonl(output_dir / "candidate_results.jsonl")
    warnings = []
    if not metadata:
        warnings.append("diagnosis_metadata.json unavailable")
    policies, pairs = analyze_policy_rows(episode_rows, warnings)
    ranking, snapshots, deltas = analyze_candidate_rows(candidate_rows, warnings)
    audit = _reward_audit(episode_rows + candidate_rows)
    if audit["rows_missing_complete_reward_components"]:
        warnings.append("some raw rows lack complete reward components; reconciliation is unavailable for those rows")
    if audit["episode_sum_max_absolute_residual"] is not None and audit["episode_sum_max_absolute_residual"] > 1e-6:
        warnings.append("episode reward component reconciliation residual exceeds 1e-6 reward units")
    summary = {"schema_version": ANALYSIS_SCHEMA_VERSION, "metadata": metadata,
               "input_counts": {"episode_rows": len(episode_rows), "candidate_rows": len(candidate_rows)},
               "policy_comparison": policies, "critic_ranking": ranking,
               "reward_audit": audit, "warnings": list(dict.fromkeys(warnings)),
               "statistics_contract": {"random_seeds": "mean within action seed, then mean across seeds within scenario",
                                       "paired_difference": "actor minus within-scene random mean",
                                       "primary_critic": "q1", "ranking_ties": "average exact ranks; deterministic top1 plus fractional tie score",
                                       "bootstrap_unit": "source scenario, retaining all dependent snapshots/candidates",
                                       "bootstrap_replicates": BOOTSTRAP_REPLICATES, "bootstrap_seed": BOOTSTRAP_SEED}}
    policy_csv = []
    for policy, result in policies.items():
        for metric, estimate in result["metrics"].items():
            interval = estimate.get("ci95") or [None, None]
            policy_csv.append({"policy_id": policy, "metric": metric,
                               "paired_scene_count": estimate["scene_count"],
                               "actor_scene_mean": estimate["actor_scene_mean"],
                               "random_scene_mean": estimate["random_scene_mean"],
                               "delta_mean": estimate["value"], "ci95_low": interval[0], "ci95_high": interval[1]})
    _write_csv(output_dir / "policy_summary.csv", policy_csv)
    _write_csv(output_dir / "paired_scene_results.csv", pairs)
    _write_csv(output_dir / "snapshot_ranking_results.csv", snapshots)
    _write_csv(output_dir / "actor_random_delta_results.csv", deltas)
    summary["figures"] = write_figures(output_dir, policies, pairs, ranking, snapshots, deltas)
    _write_json(output_dir / "analysis_summary.json", summary)
    write_report(output_dir, summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path, help="directory containing raw diagnostic JSONL and metadata")
    args = parser.parse_args(argv)
    result = analyze_diagnosis(args.output_dir)
    print(json.dumps({"output_dir": str(args.output_dir.resolve()), "input_counts": result["input_counts"],
                      "policy_count": len(result["policy_comparison"]), "ranking_groups": len(result["critic_ranking"])}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
