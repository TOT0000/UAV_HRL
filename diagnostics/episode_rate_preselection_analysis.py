"""Create bounded pilot figures and paired physical-metric summaries."""
from __future__ import annotations

import csv
from pathlib import Path
import json
import re
import statistics

import numpy as np

from run_episode_rate_preselection_pilot import load_plan, read_json, sha, write_json


def common_reference(row, reference):
    b = float(row.get("delivered_mbits", row.get("total_all_useful_mbits", 0.)))
    energy = float(row.get("mobility_energy_j", row.get("total_mobility_energy_j", 0.)))
    penalty = float(row.get("actual_applied_constraint_penalty_sum", 0.))
    eligible = int(row["system_eligible_packets"])
    violated = int(row["system_violated_packets"])
    delay = reference["delay_effective_coefficient"] * (violated / eligible - .05) if eligible else 0.
    return b - reference["lambda_ee"] * energy - penalty - delay


def summarize_dvp_counts(rows):
    counts = [(int(r["system_violated_packets"]), int(r["system_eligible_packets"])) for r in rows]
    if any(not 0 <= v <= n for v, n in counts):
        raise ValueError("raw deadline V/N counts must satisfy 0 <= V <= N")
    ratios = [v / n for v, n in counts if n > 0]
    sum_n = sum(n for _, n in counts)
    return dict(system_violation_probability_mean=statistics.mean(ratios) if ratios else None,
                eligible_scene_count=len(ratios), zero_eligible_scene_count=len(counts) - len(ratios),
                physical_metric_scene_count=len(counts), DVP_mean_definition="equal-weight mean(V/N | N>0)",
                ratio_of_sum_V_to_sum_N=sum(v for v, _ in counts) / sum_n if sum_n else None)


def _write_csv(path, rows):
    keys = sorted({key for row in rows for key, value in row.items() if value is None or isinstance(value, (str, bool, float, int))})
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys, extrasaction="ignore")
        writer.writeheader(); writer.writerows(rows)


def diagnostic_columns(row, *, training=False):
    """Keep cost units explicit: raw count and signed rate are different."""
    rate = row.get("episode_rate_global")
    global_mode = isinstance(rate, dict)
    mu = float(row["mu_delay_used"])
    lam = float(row["lambda_cost_used"])
    scale = float(row["td3_delay_cost_scale_packets"])
    movement_k = float(rate["K_move"]) if global_mode else 1. / scale
    routing_k = float(rate["K_route"]) if global_mode else 1.
    movement_raw = float(rate["movement_raw_cost_sum"]) if global_mode else int(row["td3_delay_raw_violation_cost_sum"])
    routing_observed = global_mode or training
    routing_raw = float(rate["routing_raw_cost_sum"]) if global_mode else (float(row["routing_immediate_cost_sum"]) if training else None)
    routing_scaled = float(row["routing_immediate_cost_sum"]) if routing_observed else None
    eligible = int(row["system_eligible_packets"]); violated = int(row["system_violated_packets"])
    result = dict(cost_mode="episode_rate_global" if global_mode else "legacy",
        movement_raw_cost_unit="signed episode DVP residual" if global_mode else "first-violation packets",
        routing_raw_cost_unit="signed episode DVP residual, once per slot" if global_mode else "packet-path attributed violation cost units",
        system_V=violated, system_N=eligible,
        common_physical_shadow_DVP_residual=violated / eligible - .05 if eligible else 0.,
        movement_raw_cost_sum=movement_raw, movement_scaled_cost_sum=float(row["td3_delay_normalized_cost_sum"]),
        movement_weighted_cost_sum=float(row["td3_delay_weighted_cost_sum"]), movement_mu_used=mu,
        movement_mu_after=float(row["mu_delay_after_episode"]), movement_K=movement_k,
        movement_effective_coefficient_used=mu * movement_k,
        movement_effective_coefficient_after=float(row["mu_delay_after_episode"]) * movement_k,
        routing_raw_cost_sum=routing_raw, routing_scaled_cost_sum=routing_scaled,
        routing_weighted_cost_episode_sum=lam * routing_scaled if routing_scaled is not None else None,
        routing_learning_cost_observed=routing_observed,
        routing_cost_accounting_status="observed" if routing_observed else "NA: legacy evaluation does not finalize the training packet-path cost ledger; runtime zero is not an observed zero learning cost",
        routing_lambda_used=lam, routing_lambda_after=float(row["lambda_cost_after_episode"]), routing_K=routing_k,
        routing_effective_coefficient_used=lam * routing_k,
        routing_effective_coefficient_after=float(row["lambda_cost_after_episode"]) * routing_k,
        routing_weighted_cost_semantics="undiscounted sum of frozen lambda * accounted cost; not a Q prediction or a discounted legacy Qc return",
        lambda_EE=float(row["movement_reward_decomposition"]["lambda_EE"]),
        applied_constraint_penalty=float(row["actual_applied_constraint_penalty_sum"]))
    diagnostics = row["pilot_diagnostics"]
    result["actor_saturation_population"] = ("domain-projected deterministic actor; exact +1 heading can wrap to -1" if training else "raw actor_action before domain projection")
    result["saturation_denominator_policy_owned_uav_intervals"] = diagnostics["policy_owned_uav_intervals"]
    for prefix in ("actor", "command"):
        for sign in ("positive", "negative"):
            for axis, value in diagnostics[prefix + "_" + sign + "_saturation"].items():
                result[f"{prefix}_{axis}_{sign}_saturation_fraction"] = value
    for key in ("fov_valid_fraction", "coverage_times_clip_I", "mean_command_speed_mps", "mean_actual_speed_mps", "xy_truncation_fraction", "altitude_truncation_fraction"):
        result[key] = diagnostics.get(key)
    counts = row["routing_execution_summary"]["counts"]
    for name, value in counts.items():
        result["routing_" + name + "_count"] = value
    def ratio(name, numerator, denominator):
        n = int(counts.get(numerator, 0)); d = int(counts.get(denominator, 0))
        result[name] = n / d if d else None
        result[name + "_denominator"] = d
    ratio("empty_preselection_given_legal_empty_fraction", "empty_boundary_preselected_forward", "empty_boundary_with_legal_forwarding")
    ratio("actual_service_per_empty_preselection_fraction", "empty_boundary_with_actual_uav_service", "empty_boundary_preselected_forward")
    ratio("later_generated_hop_fraction", "slot_later_generated_packet_hop_starts", "started_uav_hop_attempts")
    ratio("same_slot_relay_forward_hop_fraction", "same_slot_uav_relay_forward_hop_starts", "started_uav_hop_attempts")
    ratio("empty_relay_same_slot_forward_hop_fraction", "empty_relay_same_slot_forward_hop_starts", "started_uav_hop_attempts")
    ratio("genuine_forced_wait_sender_slot_fraction", "genuine_forced_wait", "sender_decisions")
    return result


def analyze(plan_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plan = load_plan(plan_path)
    root = Path(plan_path).resolve().parent
    output = root / "analysis"
    output.mkdir(parents=True, exist_ok=True)
    training = {}; evaluation = {}; rankings = {}
    counter_audits = {}
    for group in plan["groups"]:
        summary = read_json(root / group / "training_summary.json")
        if summary.get("status") != "COMPLETED" or summary.get("joint_transitions") != 20000:
            raise ValueError("refuse to report an incomplete training group as complete")
        rows = [json.loads(line) for line in (root / group / "episode_metrics.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        if [r["episode"] for r in rows] != list(range(1, 41)):
            raise ValueError("training episode ledger has gaps/duplicates")
        training[group] = rows
        counters = {}
        for log_path in sorted((root / group).glob("execution_evidence*/stdout.log"), key=lambda p:p.stat().st_mtime_ns):
            for match in re.finditer(r"\[Episode (\d+)\].*?critic_updates=(\d+) actor_updates=(\d+)", log_path.read_text(encoding="utf-8")):
                ep, critic, actor = map(int, match.groups())
                counters[ep] = dict(episode=ep, movement_environment_steps=ep*500, critic_updates=critic, actor_updates=actor)
        if set(counters) != set(range(1, 41)):
            raise AssertionError("complete per-episode update counters are missing from original flushed logs")
        lifecycle = {}
        for ep in plan["model_checkpoint_episodes"]:
            metadata_path = root / group / "checkpoints/models" / f"ep_{ep:04d}" / "metadata.json"
            metadata = read_json(metadata_path)
            clock = metadata["experiment"]["movement_training_lifecycle"]
            if clock["movement_environment_steps"] != ep*500 or any(clock[k] != counters[ep][k] for k in ("critic_updates", "actor_updates")):
                raise AssertionError("checkpoint lifecycle disagrees with original per-episode counters")
            routing_clock = metadata["training_provenance"]["routing_lifecycle"]
            if routing_clock["routing_global_slot_count"] != ep*2000:
                raise AssertionError("routing lifecycle does not conserve full 500-second slot counts")
            lifecycle[str(ep)] = dict(metadata_path=str(metadata_path), metadata_sha256=sha(metadata_path), movement=clock,
                                      routing=routing_clock)
        if summary["critic_updates"] != counters[40]["critic_updates"] or summary["actor_updates"] != counters[40]["actor_updates"]:
            raise AssertionError("training summary counter mismatch")
        counter_audits[group] = dict(per_episode=list(counters.values()), checkpoints=lifecycle,
                                    source="original flushed stdout and immutable model metadata; training journal scalar counter omission is not reconstructed from assumptions")
        _write_csv(output / f"{group}_per_episode_update_counts.csv", list(counters.values()))
        evaluation[group] = {}
        for ep in plan["evaluation_checkpoint_episodes"]:
            path = root / group / "evaluations" / f"ep_{ep:04d}" / "heldout/result.json"
            result = read_json(path)
            if result.get("status") != "COMPLETED" or len(result["physical_metrics"]) != 3:
                raise ValueError("incomplete held-out evaluation")
            evaluation[group][ep] = result["physical_metrics"]
        ranking_path = root / group / "evaluations/ranking.json"
        rankings[group] = read_json(ranking_path) if ranking_path.exists() else None
        if not rankings[group] or rankings[group].get("status") != "COMPLETED" or len(rankings[group].get("pairs", [])) != 2:
            raise ValueError("required pre-registered two-state ranking diagnostic is incomplete")
        if rankings[group]:
            for pair in rankings[group]["pairs"]:
                empirical = pair["empirical_full_terminal_returns"]
                gap = abs(float(empirical[0]) - float(empirical[1]))
                pair["empirical_return_gap"] = gap
                pair["ranking_informative"] = pair["active_uav_count"] > 0 and gap > 1e-8
                pair["informativeness_tolerance_native_return_units"] = 1e-8
                pair["q1_tied_at_float_precision"] = abs(float(pair["q1"][0]) - float(pair["q1"][1])) <= 1e-8
    records = []; paired = []; aggregate = []; diagnostics_rows = []
    training_diagnostics = []
    for group, rows in training.items():
        for row in rows:
            training_diagnostics.append(dict(group=group, episode=row["episode"], **diagnostic_columns(row, training=True)))
    exogenous_checks = []
    physical_keys = ("complete_ee_mbit_per_j", "delivered_mbits", "mobility_energy_j", "system_violation_probability",
                     "system_violated_packets", "system_eligible_packets")
    for ep in plan["evaluation_checkpoint_episodes"]:
        for scene in range(3):
            pair = {}
            for group in plan["groups"]:
                row = evaluation[group][ep][scene]
                if int(row["episode"]) != scene + 1:
                    raise AssertionError("held-out scenario correspondence changed")
                pair[group] = row
                diagnostics = row["pilot_diagnostics"]
                diagnostics_rows.append(dict(group=group, checkpoint_episode=ep, heldout_scene=scene, **diagnostic_columns(row)))
                eligible = int(row["system_eligible_packets"]); violated = int(row["system_violated_packets"])
                if not 0 <= violated <= eligible:
                    raise AssertionError("held-out raw V/N counts are inconsistent")
                records.append(dict(group=group, checkpoint_episode=ep, heldout_scene=scene,
                    common_reference_reward=common_reference(row, plan["common_reward_reference"]),
                    **{key: row.get(key) for key in physical_keys if key != "system_violation_probability"},
                    system_violation_probability=violated / eligible if eligible else None,
                    included_in_DVP_episode_mean=eligible > 0,
                    fov_valid_fraction=diagnostics["fov_valid_fraction"],
                    coverage_times_clip_I=diagnostics["coverage_times_clip_I"]))
            left, right = pair["legacy"], pair["episode_rate_global"]
            detail_rows = []
            for group in plan["groups"]:
                detail_rows.append(read_json(root / group / "evaluations" / f"ep_{ep:04d}" / "heldout" / f"scene_{scene:03d}_bounded_detail.json"))
            common_exogenous = (len(detail_rows[0]["exogenous_digests"]) == 500 and
                                detail_rows[0]["exogenous_digests"] == detail_rows[1]["exogenous_digests"])
            if not common_exogenous:
                raise AssertionError("cross-group fixed-scene comparison lacks identical 500-step external random-event consumption")
            exogenous_checks.append(dict(checkpoint_episode=ep, scene=scene, complete_steps=500, exact=True))
            both_eligible = int(left["system_eligible_packets"]) > 0 and int(right["system_eligible_packets"]) > 0
            paired.append(dict(checkpoint_episode=ep, heldout_scene=scene,
                **{key + "_delta_global_minus_legacy": float(right[key]) - float(left[key]) for key in physical_keys if key != "system_violation_probability"},
                system_violation_probability_delta_global_minus_legacy=(int(right["system_violated_packets"]) / int(right["system_eligible_packets"]) -
                    int(left["system_violated_packets"]) / int(left["system_eligible_packets"])) if both_eligible else None,
                paired_DVP_eligible=both_eligible,
                fov_valid_delta=right["pilot_diagnostics"]["fov_valid_fraction"] - left["pilot_diagnostics"]["fov_valid_fraction"]
                    if left["pilot_diagnostics"]["fov_valid_fraction"] is not None and right["pilot_diagnostics"]["fov_valid_fraction"] is not None else None,
                quality_delta=right["pilot_diagnostics"]["coverage_times_clip_I"] - left["pilot_diagnostics"]["coverage_times_clip_I"]
                    if left["pilot_diagnostics"]["coverage_times_clip_I"] is not None and right["pilot_diagnostics"]["coverage_times_clip_I"] is not None else None,
                common_reference_reward_delta=common_reference(right, plan["common_reward_reference"]) - common_reference(left, plan["common_reward_reference"])))
        for group in plan["groups"]:
            subset = [r for r in records if r["group"] == group and r["checkpoint_episode"] == ep]
            aggregate.append(dict(group=group, checkpoint_episode=ep,
                **{key + "_mean": statistics.mean(float(r[key]) for r in subset) for key in physical_keys if key != "system_violation_probability"},
                **summarize_dvp_counts(subset),
                common_reference_reward_mean=statistics.mean(r["common_reference_reward"] for r in subset),
                ratio_of_sum_B_to_sum_E=sum(r["delivered_mbits"] for r in subset) / sum(r["mobility_energy_j"] for r in subset)))
    _write_csv(output / "heldout_physical_metrics.csv", records)
    _write_csv(output / "heldout_paired_differences.csv", paired)
    _write_csv(output / "heldout_aggregate.csv", aggregate)
    _write_csv(output / "heldout_diagnostics.csv", diagnostics_rows)
    _write_csv(output / "training_diagnostics_projected_actor.csv", training_diagnostics)
    ranking_rows = []
    for group, ranking in rankings.items():
        for pair in ranking["pairs"]:
            ranking_rows.append(dict(group=group, checkpoint_episode=ranking["checkpoint_episode"],
                scenario_index=pair["scenario_index"], time_seconds=pair["time_seconds"], state_sha256=pair["state_sha256"],
                active_uav_count=pair["active_uav_count"], actor_Q1=pair["q1"][0], candidate_Q1=pair["q1"][1],
                actor_native_full_terminal_return=pair["empirical_full_terminal_returns"][0],
                candidate_native_full_terminal_return=pair["empirical_full_terminal_returns"][1],
                empirical_return_gap=pair["empirical_return_gap"], ranking_informative=pair["ranking_informative"],
                top1_correct=pair["top1_correct"] if pair["ranking_informative"] else None,
                q1_tied_at_float_precision=pair["q1_tied_at_float_precision"], selection_regret=pair["selection_regret"],
                actor_Q1_absolute_error=pair["q1_absolute_errors"][0], candidate_Q1_absolute_error=pair["q1_absolute_errors"][1],
                external_rng_exact=pair["exogenous_rng_consumption_exact"], same_prefix_verified=pair["same_prefix_state_and_q_verified"],
                value_scope="native group objective/units; not comparable across groups"))
    _write_csv(output / "ranking_diagnostics.csv", ranking_rows)
    analysis_result = dict(status="ANALYZED_PENDING_ARTIFACTS", plan_sha256=sha(plan_path), training_seeds=1,
        true_horizon_seconds=500,
        analysis_contract="preselection-pilot-analysis-v2-conditional-DVP-observed-costs-informative-ranking",
        analysis_source_sha256=sha(__file__),
        validation_scene_count=3, paired_differences=paired, aggregates=aggregate, ranking=rankings,
        common_exogenous_checks=exogenous_checks,
        update_counter_audits=counter_audits,
        inference_scope="descriptive single paired training-seed exploratory pilot; scenes are not independent training seeds",
        common_reference=plan["common_reward_reference"], sensitivity_calibration_status="INSUFFICIENT")
    write_json(output / "results.json", analysis_result)
    colors = {"legacy":"#2563eb", "episode_rate_global":"#dc2626"}
    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    for group, rows in training.items():
        xs = np.arange(1, 41)
        for ax, key, factor in ((axes[0], "complete_ee_mbit_per_j", 1e6), (axes[1], "system_violation_probability", 100)):
            y = np.asarray([(int(r["system_violated_packets"]) / int(r["system_eligible_packets"]) if int(r["system_eligible_packets"]) else np.nan)
                            if key == "system_violation_probability" else r[key] for r in rows], dtype=float) * factor
            smooth = np.asarray([np.nanmean(y[max(0, i-4):i+1]) if np.isfinite(y[max(0, i-4):i+1]).any() else np.nan for i in range(len(y))])
            ax.plot(xs, y, color=colors[group], alpha=.2, linewidth=.9)
            ax.plot(xs, smooth, color=colors[group], linewidth=2, label=group + " (5-episode mean, min_periods=1)")
    for ax in axes:
        ax.axvline(20.5, color="black", linestyle="--", linewidth=1, label="actor behavior starts at episode 21")
        ax.grid(alpha=.2); ax.legend(fontsize=8)
    axes[0].set_ylabel("Complete EE (bit/J)")
    axes[1].axhline(5., color="gray", linestyle=":", linewidth=1., label="DVP target 5%")
    axes[1].set_ylim(bottom=0.); axes[1].legend(fontsize=8)
    axes[1].set_ylabel("System DVP (%)"); axes[1].set_xlabel("Training episode")
    fig.suptitle("40-episode exploratory pilot; one paired training seed")
    fig.tight_layout(); fig.savefig(output / "training_ee_dvp.png", dpi=180); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for group in plan["groups"]:
        subset = [r for r in aggregate if r["group"] == group]
        x = [r["checkpoint_episode"] for r in subset]
        axes[0].plot(x, [r["complete_ee_mbit_per_j_mean"] * 1e6 for r in subset], marker="o", label=group, color=colors[group])
        axes[1].plot(x, [r["system_violation_probability_mean"] * 100 if r["system_violation_probability_mean"] is not None else np.nan for r in subset], marker="o", label=group, color=colors[group])
    axes[0].set_ylabel("Held-out mean Complete EE (bit/J)"); axes[1].set_ylabel("Held-out mean system DVP (%)")
    axes[1].axhline(5., color="gray", linestyle=":", linewidth=1., label="DVP target 5%")
    axes[1].set_ylim(bottom=0.)
    for ax in axes:
        ax.set_xlabel("Checkpoint episode"); ax.set_xticks(plan["evaluation_checkpoint_episodes"]); ax.grid(alpha=.2); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(output / "heldout_ee_dvp.png", dpi=180); plt.close(fig)
    lines = ["# 恢復預選轉送能力後的有限預算對照", "", "本報告為一個配對 training seed、每組 40 個完整 500 秒回合的探索性結果。三個保留場景不代表三個訓練 seeds。", "",
             "兩組沿用 D 組正式 critic=2,000、actor/行為=10,000 movement steps 門檻。既有 Dinkelbach 每 50 回合更新，故本次 40 回合中 lambda_EE 保持 0。此限制保留原設定，不能把測試解讀為完整 EE 比率目標已收斂。", "",
             "Checkpoint 20 的固定驗證仍強制使用關閉探索的 actor；依正式 policy delay 時鐘，此時 actor 尚未有梯度更新。因此它是未訓練 actor 的接管前評估，不是暖機 uniform Random 政策的固定場景評估。", "",
             "原 routing 候選敏感度校準仍為 INSUFFICIENT；本次只使用明示接受的 predefined_experimental 尺度。恢復轉送能力與核帳通過本身不代表學習改善。", "",
             "| Checkpoint | 組別 | EE bit/J（場景平均） | DVP %（N>0回合等權） | DVP有效回合數 | B Mbit | E J |", "|---|---|---:|---:|---:|---:|---:|"]
    for row in aggregate:
        dvp_display = f"{row['system_violation_probability_mean']*100:.3f}" if row['system_violation_probability_mean'] is not None else "NA"
        lines.append(f"| {row['checkpoint_episode']} | {row['group']} | {row['complete_ee_mbit_per_j_mean']*1e6:.3f} | {dvp_display} | {row['eligible_scene_count']}/3 | {row['delivered_mbits_mean']:.3f} | {row['mobility_energy_j_mean']:.1f} |")
    lines.extend(["", "完整逐場景差異見 heldout_paired_differences.csv；主比較採物理指標。不同原生 reward 不直接跨組比較；共同參考式與固定係數保存在 plan.json/results.json。", "",
                  "Q1 排序使用 checkpoint 40、同一個保留場景的兩個預先指定時間；每組內各狀態比較 actor 與一個固定 uniform 候選，確保完全相同 prefix/state，再續跑到原 500 秒真終點。兩組 policy、軌跡及到達的 state 可能不同；native reward/return/Q 與 selection regret 的目標和尺度也不同，故僅作各組內診斷，不以絕對值跨組判斷 critic 是否改善。僅兩個狀態，且 deterministic continuation 與訓練 target smoothing/共同學習分布不同，因此不據此宣稱整體 critic 已學準或已解釋歷史 EE 落差。", "",
                  "主要 held-out DVP 採 N>0 完整回合 V/N 的等權條件平均，明列 eligible_scene_count；N=0 不以 0% 達標樣本納入。若全無 eligible 回合則 DVP=NA，sum(N)=0 時 sum(V)/sum(N) 亦為 NA。EE/B/E 等其他物理指標仍以所有三場景計算。CSV 另列 sum(V)/sum(N) 僅供描述，不把它當作同一估計量；逐場景 DVP 差亦只在兩組 N 都大於零時定義。", ""])
    lines.extend(["每個候選使用同一個已固定的外生未來事件實現；完整跑到 500 秒消除了 critic 尾估值與短 horizon 截斷，但單次 empirical return 仍不是對所有未來隨機事件取期望的精確 Q 真值。共同外生與完全相同 prefix 支持該場景內的動作反事實比較，不能單憑兩個狀態推論整體期望排序或歷史失敗根因。", ""])
    for group, ranking in rankings.items():
        if ranking:
            informative = [p for p in ranking["pairs"] if p["ranking_informative"]]
            score = f"{sum(p['top1_correct'] for p in informative)}/{len(informative)}" if informative else "NA（候選沒有可辨識的 return 差）"
            lines.append(f"{group}：可辨識 return 差的狀態 {len(informative)}/{len(ranking['pairs'])}，其中 Q1 top-1 {score}；全體 selection regret = {[p['selection_regret'] for p in ranking['pairs']]}。Q1 tie 另列旗標，不能把固定 tie-break 恰好選對當成已學會區分；零 return 差不計入排序成功。")
        else:
            lines.append(f"{group}：排序診斷尚未完成，不能視為已驗證。")
    lines.extend(["", "延遲母體為全系統 deadline-eligible packets，包含未送達者；本報告不輸出只涵蓋已送達封包的 P95/P99。感測有效率及 coverage×clip(I) 的母體為 movement 決策時的已指派 FOV UAV-task pairs，並非封包加權。", "",
                  "xy_truncation_fraction 比較指令水平速度與實際淨水平速度，僅為 motion-reduction proxy；場域邊界、FOV 物理限速及 gateway 投影等均可能影響，不把它解讀為只由場域邊界造成的比例。", "",
                  "heldout_diagnostics.csv 中 legacy routing 原生歸因成本為 NA（空值並附 accounting_status）：原 evaluation 不會完成訓練 packet-path ledger 結算，不能把 runtime 預設 0 認作觀測到的零學習成本。本次未改其歸因行為。另列 common_physical_shadow_DVP_residual=V/N-.05，僅作共同物理參考，沒有冒充 legacy routing 成本；global evaluation 的 signed slot ledger 成本則可直接核帳。", "",
                  "動作端點物理語意沿用原系統：speed -1/+1 對應 0/10 m/s；heading -1/+1 對應 -π/+π（同方向）；vertical -1/+1 對應 -2/+2 m/s（每個一秒 movement interval 指令升降 -2/+2 m，再受邊界限制）。固定驗證的 actor_* 飽和率使用投影前 actor_action，command_* 使用實際下達命令。訓練 journal 的 actor_* 沿已執行版本，實際是無探索的 domain-projected actor 輸出；heading 精確 +1 可 wrap 成 -1，故訓練 heading 正負端不可當作原始輸出飽和率。訓練載入的原碼與啟動 hash 已另存各 execution_evidence_v2/loaded_training_observer_source.py，未重啟或更改執行中的訓練。", ""])
    (output / "report_zh_TW.md").write_text("\n".join(lines), encoding="utf-8")
    artifacts = [p for p in output.iterdir() if p.suffix in {".csv", ".png", ".md"}]
    analysis_result.update(status="COMPLETED", artifact_sha256={str(p):sha(p) for p in artifacts})
    write_json(output / "results.json", analysis_result)
    print(json.dumps(dict(status="COMPLETED", output=str(output))), flush=True)
