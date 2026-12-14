"""Read-only physical execution and circular-heading supplement; no learners imported."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from movement_diagnosis_analysis import clustered_mean_interval
from movement_feature_schema import LOCAL_MOVEMENT_DIM, LOCAL_MOVEMENT_FEATURES, movement_state_dimension

BEGIN = "<!-- MOVEMENT_EXECUTION_SUPPLEMENT_BEGIN -->"
END = "<!-- MOVEMENT_EXECUTION_SUPPLEMENT_END -->"
ROLES = ("all_policy_owned", "FOV_only", "COM_only", "FOV_COM")
PHYSICAL = ("mean_commanded_speed_mps", "mean_actual_speed_mps",
            "movement_interval_xy_truncation_fraction", "movement_interval_altitude_truncation_fraction",
            "fov_valid_fraction", "fov_quality")


def circular_r(headings):
    """Unit-circle concentration, explicitly undefined with fewer than two observations."""
    x = np.asarray(headings, dtype=np.float64).reshape(-1)
    if not np.isfinite(x).all():
        raise ValueError("nonfinite heading")
    return float(abs(np.exp(1j * np.pi * x).mean())) if x.size >= 2 else None


def service_role_masks(state, mask):
    """Read roles from authoritative local state features, never infer roles from ownership."""
    state, mask = np.asarray(state), np.asarray(mask, dtype=bool)
    if state.shape != (mask.shape[0], movement_state_dimension(mask.shape[1])):
        raise ValueError("unrecognized movement feature dimension")
    local = state[:, :mask.shape[1] * LOCAL_MOVEMENT_DIM].reshape(*mask.shape, LOCAL_MOVEMENT_DIM)
    names = [x[0] for x in LOCAL_MOVEMENT_FEATURES]
    flags = local[:, :, [names.index("task_fov"), names.index("task_com")]]
    if not np.isin(flags, (0, 1)).all():
        raise ValueError("task flags are not binary")
    fov, com = flags[:, :, 0].astype(bool), flags[:, :, 1].astype(bool)
    if not np.array_equal(fov | com, mask):
        raise ValueError("pre-decision service flags do not match policy ownership mask")
    return {"all_policy_owned": mask, "FOV_only": mask & fov & ~com,
            "COM_only": mask & com & ~fov, "FOV_COM": mask & fov & com}


def heading_statistics(proposed, state, mask, *, command=None, actual=None):
    proposed, mask = np.asarray(proposed), np.asarray(mask, dtype=bool)
    blocks = proposed.reshape(*mask.shape, 3)
    if not np.isfinite(blocks).all():
        raise ValueError("nonfinite action")
    roles = service_role_masks(state, mask)
    motion = {}
    for name, values in (("command", command), ("actual", actual)):
        if values is not None:
            array = np.asarray(values).reshape(*mask.shape, 3)
            if not np.isfinite(array).all():
                raise ValueError("nonfinite physical action")
            motion[name] = array
    per_uav, result = [], {}
    for role, selected in roles.items():
        temporal = []
        for uid in range(mask.shape[1]):
            values = blocks[:, uid, 1][selected[:, uid]]
            value = circular_r(values)
            row = {"role": role, "uav_id": uid, "owned_interval_count": int(values.size), "temporal_R": value}
            per_uav.append(row)
            if value is not None:
                temporal.append(value)
        coherence = [circular_r(blocks[i, :, 1][s]) for i, s in enumerate(selected)]
        defined = [x for x in coherence if x is not None]
        moving = selected & (5.0 * (blocks[:, :, 0] + 1.0) > 0.1)
        moving_values = [circular_r(blocks[:, uid, 1][moving[:, uid]]) for uid in range(mask.shape[1])]
        moving_defined = [x for x in moving_values if x is not None]
        result[role] = {
            "temporal_R": float(np.mean(temporal)) if temporal else None,
            "within_interval_coherence_R": float(np.mean(defined)) if defined else None,
            "moving_temporal_R": float(np.mean(moving_defined)) if moving_defined else None,
            "temporal_defined_uav_count": len(temporal),
            "coherence_defined_interval_count": len(defined),
            "owned_uav_intervals": int(selected.sum()),
            "coherence_singleton_interval_count": int((selected.sum(axis=1) == 1).sum()),
            "proposed_moving_temporal_defined_uav_count": len(moving_defined),
        }
        for name, array in motion.items():
            moving = selected & (5.0 * (array[:, :, 0] + 1.0) > 0.1)
            temporal_motion = [circular_r(array[:, uid, 1][moving[:, uid]]) for uid in range(mask.shape[1])]
            coherent_motion = [circular_r(array[i, :, 1][s]) for i, s in enumerate(moving)]
            result[role][name+"_moving_temporal_R"] = _mean(temporal_motion)
            result[role][name+"_moving_within_interval_coherence_R"] = _mean(coherent_motion)
            result[role][name+"_moving_uav_intervals"] = int(moving.sum())
            result[role][name+"_moving_temporal_defined_uav_count"] = sum(x is not None for x in temporal_motion)
            result[role][name+"_moving_coherence_defined_interval_count"] = sum(x is not None for x in coherent_motion)
            for uid in range(mask.shape[1]):
                row = next(row for row in per_uav if row["role"] == role and row["uav_id"] == uid)
                row[name+"_moving_interval_count"] = int(moving[:,uid].sum())
                row[name+"_moving_temporal_R"] = temporal_motion[uid]
    return result, per_uav


def _mean(values):
    valid = [x for x in values if x is not None]
    return float(np.mean(valid)) if valid else None


def _write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, sorted({key for row in rows for key in row}))
        writer.writeheader()
        writer.writerows(rows)


def summarize(output, *, append_report=False):
    output = Path(output).resolve()
    raw = (output / "episode_results.jsonl").read_bytes()
    rows = [json.loads(x) for x in raw.decode("utf-8").splitlines() if x.strip()]
    metadata = json.loads((output / "diagnosis_metadata.json").read_text(encoding="utf-8"))
    selected_ids = [f"{group}_ep{max(r['checkpoint_episode'] for r in rows if r.get('group') == group):04d}" for group in ("A", "D")]
    selected = [r for r in rows if r.get("policy_id") in (*selected_ids, "random")]
    traces, per_uav_rows, trace_hashes = {}, [], {}
    for row in selected:
        path = Path(row["trajectory_path"])
        trace_hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        with np.load(path, allow_pickle=False) as trace:
            if len(trace["interval"]) != 500 or not np.array_equal(trace["interval"], np.arange(500)):
                raise ValueError("physical supplement requires complete 0..499 policy traces")
            stats, uavs = heading_statistics(trace["proposed"], trace["state"], trace["mask"], command=trace["command"], actual=trace["actual"])
        traces[row["job_directory"]] = stats
        for uav in uavs:
            per_uav_rows.append(dict(policy_id=row["policy_id"], scenario_id=row["scenario_id"],
                                     action_seed=row.get("action_seed"), **uav))
    random_scenes = defaultdict(list)
    for row in selected:
        if row["policy_id"] == "random":
            random_scenes[row["scenario_id"]].append(row)
    if len(random_scenes) != 20 or any(len(rs) != 3 for rs in random_scenes.values()):
        raise ValueError("expected twenty scenes with exactly three random action seeds")
    policies, scene_rows = {}, []
    circular_metrics = ("temporal_R", "within_interval_coherence_R", "moving_temporal_R",
                        "command_moving_temporal_R", "command_moving_within_interval_coherence_R",
                        "actual_moving_temporal_R", "actual_moving_within_interval_coherence_R")
    for policy in selected_ids:
        actor = [r for r in selected if r["policy_id"] == policy]
        if len(actor) != 20 or len({r["scenario_id"] for r in actor}) != 20:
            raise ValueError("expected twenty unique actor scenes")
        statistics = {}
        for row in actor:
            rs = random_scenes[row["scenario_id"]]
            for role in ROLES:
                for metric in circular_metrics:
                    a = traces[row["job_directory"]][role][metric]
                    random_values = [traces[q["job_directory"]][role][metric] for q in rs]
                    r = _mean(random_values) if all(x is not None for x in random_values) else None
                    count_key = {"temporal_R":"temporal_defined_uav_count", "within_interval_coherence_R":"coherence_defined_interval_count",
                                 "moving_temporal_R":"proposed_moving_temporal_defined_uav_count",
                                 "command_moving_temporal_R":"command_moving_temporal_defined_uav_count",
                                 "actual_moving_temporal_R":"actual_moving_temporal_defined_uav_count",
                                 "command_moving_within_interval_coherence_R":"command_moving_coherence_defined_interval_count",
                                 "actual_moving_within_interval_coherence_R":"actual_moving_coherence_defined_interval_count"}[metric]
                    scene_rows.append(dict(policy_id=policy, scenario_id=row["scenario_id"], role=role,
                                           metric=metric, actor=a, random=r,
                                           actor_eligible_n=traces[row['job_directory']][role][count_key],
                                           random_eligible_n_sum_across_3_seeds=sum(traces[q['job_directory']][role][count_key] for q in rs),
                                           delta=a-r if a is not None and r is not None else None))
        for role in ROLES:
            statistics[role] = {}
            for metric in circular_metrics:
                paired = [r for r in scene_rows if r["policy_id"] == policy and r["role"] == role and r["metric"] == metric and r["delta"] is not None]
                estimate = clustered_mean_interval([r["delta"] for r in paired], [r["scenario_id"] for r in paired])
                estimate.update(actor_scene_mean=_mean([r["actor"] for r in paired]), random_scene_mean=_mean([r["random"] for r in paired]))
                statistics[role][metric] = estimate
        physical = {key: {"actor_scene_mean": _mean([r[key] for r in actor]),
                          "random_scene_mean": _mean([_mean([q[key] for q in random_scenes[r['scenario_id']]]) for r in actor])} for key in PHYSICAL}
        counts = {}
        for source, source_rows in (("actor",actor),("random_all_60",[r for r in selected if r['policy_id']=='random'])):
            counts[source] = {role: {key: sum(traces[r['job_directory']][role][key] for r in source_rows)
                                   for key in ("owned_uav_intervals","command_moving_uav_intervals","actual_moving_uav_intervals",
                                               "temporal_defined_uav_count","coherence_defined_interval_count",
                                               "command_moving_temporal_defined_uav_count","actual_moving_temporal_defined_uav_count",
                                               "command_moving_coherence_defined_interval_count","actual_moving_coherence_defined_interval_count")}
                              for role in ROLES}
        policies[policy] = {"circular_heading": statistics, "physical": physical,"eligibility_counts":counts}
    supplement_path = output / "supplementary_summary.json"
    supplement = json.loads(supplement_path.read_text(encoding="utf-8")) if supplement_path.exists() else {}
    eligibility = supplement.get("inference_eligibility", {})
    audited_hashes = supplement.get("postprocess_provenance",{}).get("input_sha256",{})
    eligibility_inputs_match = all(audited_hashes.get(name) == hashlib.sha256((output/name).read_bytes()).hexdigest()
                                   for name in ("episode_results.jsonl","diagnosis_metadata.json"))
    final = metadata.get("execution_status") == "COMPLETED" and bool(eligibility.get("formal_descriptive_inference_permitted")) and eligibility_inputs_match
    result = {"schema_version": "movement-execution-supplement-v1", "status": "COMPLETE_DESCRIPTIVE" if final else "POLICY_PHASE_ONLY",
              "formal_descriptive_inference_permitted": final, "final_eligibility_inputs_match":eligibility_inputs_match, "critic_causality_inferred": False,
              "population": "Policy-owned mask=True UAV intervals; raw proposed heading theta=pi*h; role flags from authoritative state v8 local features. FOV-only means FOV=1 and COM=0; Search/Hover flags are not used as service-role labels.",
              "estimators": "Per-UAV temporal R=abs(mean(exp(i*pi*h))), then equal mean across defined UAVs within each scene. Coherence R first averages across UAVs inside each interval, then across intervals. R requires >=2 observations; singleton UAV sets are excluded. Random seeds averaged within scenes before actor-random pairing. command_moving and actual_moving use their own headings and horizontal speed >0.1 m/s, so zero displacement headings are excluded; these are different selected populations.",
              "limitations": ["R measures concentration of commanded directions, not causal failure or correct action value.",
                              "At zero speed heading has no physical displacement meaning; moving_temporal_R additionally restricts proposed horizontal speed >0.1 m/s.",
                              "Service-role memberships and available sample counts can change with the policy; these are observational groupings.",
                              "Twenty scene-cluster CIs are conditional on common fading, with only one training seed; no correction for multiple comparisons.",
                              "Physical speed/truncation statistics exclude Search/autonomous and inactive UAVs; FOV statistics are assigned-pair snapshots, not packet weighted.",
                              "A and D differ in both encoding and training timing, so an A-D difference cannot isolate either intervention."],
              "policies": policies, "provenance": {"source_file": str(Path(__file__).resolve()), "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  "episode_results_sha256": hashlib.sha256(raw).hexdigest(), "trajectory_sha256": trace_hashes,
                  "operation": "Read-only existing policy traces and scalar rows; no model import, training or rollout."}}
    if (output / "episode_results.jsonl").read_bytes() != raw:
        raise ValueError("policy input changed during postprocessing")
    _write_csv(output / "execution_per_uav_heading.csv", per_uav_rows)
    _write_csv(output / "execution_scene_heading_pairs.csv", scene_rows)
    result["figures"] = _figure(output, result)
    (output / "execution_supplement.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    text = _text(result)
    (output / "execution_supplement_zh_TW.md").write_text(text+"\n", encoding="utf-8")
    if append_report:
        if not final:
            raise ValueError("append requires completed main runner and successful final supplementary eligibility gate")
        report = output / "report_zh_TW.md"
        original = report.read_text(encoding="utf-8")
        if (BEGIN in original) != (END in original):
            raise ValueError("incomplete execution supplement markers")
        block = BEGIN+"\n"+text+"\n"+END
        if BEGIN in original:
            updated, count = re.subn(re.escape(BEGIN)+r".*?"+re.escape(END), lambda _: block, original, flags=re.S)
            if count != 1:
                raise ValueError("duplicate execution supplement blocks")
        else:
            updated = original.rstrip()+"\n\n"+block+"\n"
        report.write_text(updated, encoding="utf-8")
    return result


def _figure(output, result):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    policies = result["policies"]
    ids = list(policies)
    first = policies[ids[0]]
    labels = ["Random", *[p.replace("_ep", " ep") for p in ids]]
    def values(key):
        return [first["physical"][key]["random_scene_mean"], *[policies[p]["physical"][key]["actor_scene_mean"] for p in ids]]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    x = np.arange(3); width=.34
    panels = [
        (axes[0,0], values("mean_commanded_speed_mps"), values("mean_actual_speed_mps"), "Command", "Actual displacement", "Horizontal speed (m/s)", "Policy-owned horizontal motion", 1),
        (axes[0,1], values("movement_interval_xy_truncation_fraction"), values("movement_interval_altitude_truncation_fraction"), "XY command/actual mismatch", "Altitude command/actual mismatch", "Policy-owned intervals (%)", "Execution constraints", 100),
        (axes[1,0], values("fov_valid_fraction"), values("fov_quality"), "Sensing valid", "Coverage x clip(I)", "Fraction / dimensionless score", "Assigned FOV pairs at decision boundaries", 1),
    ]
    for ax, a, b, la, lb, ylabel, title, scale in panels:
        ax.bar(x-width/2, np.array(a)*scale, width, label=la, color="#3274A1")
        ax.bar(x+width/2, np.array(b)*scale, width, label=lb, color="#E1812C")
        ax.set_xticks(x, labels); ax.set_ylabel(ylabel); ax.set_title(title, fontsize=11); ax.legend(fontsize=8); ax.grid(axis="y", alpha=.2)
    ax=axes[1,1]
    for offset, metric, label, color in [(-width/2,"command_moving_temporal_R","Command-moving temporal R","#3274A1"),(width/2,"actual_moving_temporal_R","Actual-moving temporal R","#E1812C")]:
        data=[first["circular_heading"]["all_policy_owned"][metric]["random_scene_mean"], *[policies[p]["circular_heading"]["all_policy_owned"][metric]["actor_scene_mean"] for p in ids]]
        ax.bar(x+offset,data,width,label=label,color=color)
    ax.set_xticks(x,labels); ax.set_ylim(0,1.05); ax.set_ylabel("Circular concentration R (0 to 1)"); ax.set_title("Directions with speed >0.1 m/s; owned mask",fontsize=11); ax.legend(fontsize=8); ax.grid(axis="y",alpha=.2)
    phase="FINAL DESCRIPTIVE" if result["formal_descriptive_inference_permitted"] else "POLICY PHASE ONLY"
    fig.suptitle(f"{phase}: movement execution and sensing (20 scenes; one training seed)",fontsize=13)
    paths=[]
    for suffix in ("png","svg"):
        path=output/f"07_action_execution_and_sensing.{suffix}"
        fig.savefig(path,dpi=180); paths.append(str(path))
    plt.close(fig)
    return paths


def _text(result):
    lines=["### 動作執行與方向集中度（觀察性補充）", "", "方向集中度 R 使用圓周表示，因此 −π 與 +π 視為同一方向。每架 UAV 的跨時間 R 與同一 interval 的跨 UAV R 分開計算；R 高本身不等於策略錯誤，也不是 critic 根因證據。", "", "| 政策 | 跨時間 R（actor／random） | 同時方向一致性 R（actor／random） |", "|---|---:|---:|"]
    for policy, data in result["policies"].items():
        stats=data["circular_heading"]["all_policy_owned"]
        a=stats["temporal_R"]; b=stats["within_interval_coherence_R"]
        lines.append(f"| {policy} | {a['actor_scene_mean']:.3f}／{a['random_scene_mean']:.3f} | {b['actor_scene_mean']:.3f}／{b['random_scene_mean']:.3f} |")
    lines.extend(["", "完整逐 UAV、任務角色與 20 場景 paired CI 分別見 `execution_per_uav_heading.csv`、`execution_scene_heading_pairs.csv`、`execution_supplement.json`。角色由 state 中 FOV／COM flags 判定；單一觀測的 R 不列入平均。零速度時方向沒有實際位移意義，另提供指令速度 >0.1 m/s 的敏感度結果。", "", "![指令、實際執行、感測與方向集中度](07_action_execution_and_sensing.png)", "", "統計只涵蓋 policy-owned UAV intervals；FOV 指標為 movement 邊界的 assigned pairs，非封包權重。CI 條件於共同 fading，僅一個 training seed。A／D 同時改變方向表示及訓練時機，不能將差異單獨歸因於 sin/cos。"])
    if not result["formal_descriptive_inference_permitted"]:
        lines.extend(["", "本補充目前只有政策階段完成，正式完整性驗證與 critic 診斷尚未結束。"])
    return "\n".join(lines)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir",type=Path); parser.add_argument("--append-report",action="store_true")
    args=parser.parse_args(argv)
    result=summarize(args.output_dir,append_report=args.append_report)
    print(json.dumps({"status":result["status"],"policies":list(result["policies"]),"figures":result["figures"]},ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
