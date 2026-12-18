"""Inventory committed diagnostic results and write an honest execution handoff.

Only standard-library postprocessing is used. No simulation or analysis is run,
no model outcomes are summarized, and raw results/checkpoints remain untouched.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path


SCHEMA = "movement-diagnosis-execution-handoff-v1"
PLOTS = (
    ("01_paired_scene_outcomes", "配對場景 Complete EE、B、E、DVP"),
    ("02_reward_component_differences", "Actor相對random的reward分項"),
    ("03_within_state_delta_q_return", "同狀態ΔQ1與Δempirical return"),
    ("04_critic_ranking_summary", "同狀態排序、相關與selection regret"),
    ("05_checkpoint_validation_comparison", "固定驗證的checkpoint比較"),
)


def _sha(path):
    path = Path(path)
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read(path, issues):
    path = Path(path)
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, ValueError) as error:
        issues.append({"path": str(path), "error": type(error).__name__ + ": " + str(error)})
        return None


def _fingerprint(job):
    return hashlib.sha256(json.dumps(job, sort_keys=True).encode()).hexdigest()


def _branches(plan, sources, sensitivity=False):
    parents = {str(job["job_directory"]): job for job in plan.get("source_jobs", [])}
    jobs, chosen = [], set()
    for source in sources:
        parent = parents.get(str(source.get("job_directory")))
        if parent is None:
            continue
        for snapshot in source.get("snapshots", []):
            if sensitivity:
                times = parent.get("snapshot_times", [])
                if not times or snapshot.get("actual_time_seconds") != max(times) or source.get("group") in chosen:
                    continue
                chosen.add(source.get("group"))
            for seed in plan.get("smoothing_seeds", []) if sensitivity else [None]:
                for candidate in snapshot.get("candidates", []):
                    folder = f"{snapshot['snapshot_id']}_{candidate['candidate_id']}"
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


def _phase(jobs, results, full_count):
    wanted = {str(job["job_directory"]): job for job in jobs}
    accepted, missing, invalid = [], [], []
    for directory, job in wanted.items():
        entry = results.get(directory)
        if entry is None:
            missing.append(directory)
            continue
        row, path = entry
        reasons = []
        if row.get("job_fingerprint") != _fingerprint(job):
            reasons.append("job_fingerprint mismatch")
        if row.get("terminal") is not True or row.get("gamma") != 1:
            reasons.append("no verified gamma=1 true-terminal result")
        for field in ("policy_id", "group", "checkpoint_episode", "scenario_index", "snapshot_id", "candidate_id"):
            if field in job and row.get(field) != job[field]:
                reasons.append("identity mismatch: " + field)
        if reasons:
            invalid.append({"path": str(path), "reasons": reasons})
            continue
        accepted.append({"policy_id": row.get("policy_id"), "group": row.get("group"),
                         "checkpoint_episode": row.get("checkpoint_episode"), "scenario_id": row.get("scenario_id"),
                         "scenario_index": row.get("scenario_index"), "snapshot_id": row.get("snapshot_id"),
                         "candidate_id": row.get("candidate_id"), "job_directory": directory,
                         "result_path": str(path), "result_sha256": _sha(path), "job_fingerprint": row["job_fingerprint"],
                         "trajectory_path": row.get("trajectory_path")})
    return {"full_design_jobs": full_count, "instantiated_jobs": len(jobs), "committed_valid_jobs": len(accepted),
            "uninstantiated_jobs": max(0, full_count - len(jobs)), "missing_instantiated_jobs": sorted(missing),
            "invalid_committed_results": invalid, "completed_jobs": accepted,
            "complete": len(accepted) == full_count and len(jobs) == full_count and not missing and not invalid}


def build_execution_summary(output_dir, *, smoke_dir=None, execution_evidence=()):
    """Read existing artifacts only; return status/coverage without outcome values."""
    output = Path(output_dir).resolve()
    issues = []
    metadata = _read(output / "diagnosis_metadata.json", issues) or {}
    plan = _read(output / "diagnosis_plan.json", issues) or {}
    progress = _read(output / "dispatcher_progress.json", issues) or {}
    failure = _read(output / "dispatcher_failure.json", issues) or metadata.get("chunked_dispatcher", {}).get("failure")
    if not metadata or not plan:
        issues.append({"path": str(output), "error": "metadata or diagnosis plan is absent/unreadable"})
    results, duplicates = {}, []
    for path in sorted((output / "jobs").rglob("result.json")) if (output / "jobs").is_dir() else []:
        row = _read(path, issues)
        if not isinstance(row, dict):
            continue
        key = str(row.get("job_directory"))
        if key in results:
            duplicates.append(key)
        else:
            results[key] = (row, path)
    policy_jobs, source_jobs = plan.get("policy_jobs", []), plan.get("source_jobs", [])
    source_phase = _phase(source_jobs, results, len(source_jobs))
    accepted_source_directories = {row["job_directory"] for row in source_phase["completed_jobs"]}
    sources = [results[directory][0] for directory in sorted(accepted_source_directories)]
    snapshots = sum(len(job.get("snapshot_times", [])) for job in source_jobs)
    source_groups = {job.get("group") for job in source_jobs}
    phases = {"policy": _phase(policy_jobs, results, len(policy_jobs)), "sources": source_phase,
              "candidates": _phase(_branches(plan, sources), results, snapshots * 5),
              "sensitivity": _phase(_branches(plan, sources, True), results, len(source_groups) * 5 * len(plan.get("smoothing_seeds", [])))}
    expected_directories = {str(job["job_directory"]) for job in policy_jobs + source_jobs + _branches(plan, sources) + _branches(plan, sources, True)}
    unknown = sorted(set(results) - expected_directories)
    dispatcher = metadata.get("chunked_dispatcher", {})
    recoveries = dispatcher.get("native_recoveries") or progress.get("native_recoveries") or []
    recovery_counts = Counter(row.get("case", "unknown") for row in recoveries)
    golden_path = output / "chunk_equivalence_policy_00000.json"
    golden = _read(golden_path, issues) or {}
    golden_summary = {"verification_path": str(golden_path), "verification_sha256": _sha(golden_path),
                      "passed": golden.get("passed") is True, "verification_status": golden.get("verification_status"),
                      "actual_job_directory": golden.get("actual_job_directory"), "golden_job_directory": golden.get("golden_job_directory"),
                      "reward_record_structure": (golden.get("reward_records") or {}).get("actual"),
                      "reward_bytes_exact": ((golden.get("reward_records") or {}).get("decompressed_content") or {}).get("equal"),
                      "trajectory_exact": (golden.get("trajectory") or {}).get("passed"),
                      "interpretation": "one full-horizon engineering equivalence check; not the full policy or critic comparison"}
    smoke = None
    if smoke_dir is not None:
        smoke_path = Path(smoke_dir).resolve()
        sm = _read(smoke_path / "diagnosis_metadata.json", issues) or {}
        smoke = {"path": str(smoke_path), "metadata_sha256": _sha(smoke_path / "diagnosis_metadata.json"),
                 "execution_status": sm.get("execution_status"), "smoke": sm.get("smoke"),
                 "episode_seconds": sm.get("episode_seconds"), "scene_count": (sm.get("manifest") or {}).get("count"),
                 "verification": sm.get("verification"), "quality_inference_permitted": False}
    evidence = []
    for name in execution_evidence:
        path = Path(name).resolve()
        document = _read(path, issues)
        if isinstance(document, dict):
            # Whitelist execution facts; deliberately exclude model outcome values.
            fields = ("status", "execution_status", "verification_status", "passed", "terminal", "gamma", "start_interval", "episode_seconds", "next_interval", "simulation_code_fingerprint", "job_fingerprint", "error", "native_cause_fixed", "observer_record", "completed_movement_steps", "wall_seconds")
            evidence.append({"path": str(path), "sha256": _sha(path), "execution_fields": {key: document[key] for key in fields if key in document},
                             "scope": "additional execution/isolation evidence only; not a model-quality comparison"})
            observer = document.get("observer_record") or {}
            if observer.get("trace"):
                trace_path = path.parent / observer["trace"]
                evidence[-1]["trace_path"] = str(trace_path)
                evidence[-1]["trace_sha256"] = _sha(trace_path)
                if trace_path.is_file():
                    trace_lines = trace_path.read_text(encoding="utf-8", errors="replace").splitlines()
                    evidence[-1]["observed_trace_lines"] = [line for line in trace_lines if "Windows fatal exception:" in line or ('File "' in line and "line " in line)][:20]
        else:
            evidence.append({"path": str(path), "sha256": _sha(path), "execution_fields": {}, "scope": "absent/unreadable; no execution result inferred"})
    cohort = {}
    for job in policy_jobs:
        key = str(job.get("policy_id"))
        cohort.setdefault(key, {"planned_jobs": 0, "completed_jobs": 0, "planned_scene_indices": set(), "planned_action_seeds": set()})
        cohort[key]["planned_jobs"] += 1
        cohort[key]["planned_scene_indices"].add(job.get("scenario_index"))
        if job.get("policy") == "random":
            cohort[key]["planned_action_seeds"].add(job.get("action_seed"))
    for row in phases["policy"]["completed_jobs"]:
        cohort[row["policy_id"]]["completed_jobs"] += 1
    for row in cohort.values():
        row["planned_scene_indices"] = sorted(row["planned_scene_indices"])
        row["planned_action_seeds"] = sorted(row["planned_action_seeds"], key=str)
    plot_status = [{"title": title, "png_path": str(output / "figures" / (stem + ".png")),
                    "png_exists": (output / "figures" / (stem + ".png")).is_file(),
                    "svg_exists": (output / "figures" / (stem + ".svg")).is_file()} for stem, title in PLOTS]
    return {"schema": SCHEMA, "output_directory": str(output), "captured_at_utc": datetime.now(timezone.utc).isoformat(),
            "execution_status": metadata.get("execution_status", "UNKNOWN"), "smoke": bool(metadata.get("smoke")),
            "primary_cause": "尚無法判斷；此交接報告只盤點執行，未估計模型品質或因果主因。",
            "formal_comparison_complete": bool(policy_jobs) and bool(source_jobs) and not issues and not duplicates and all(phase["complete"] for phase in phases.values()) and metadata.get("execution_status") == "COMPLETED",
            "phases": phases, "policy_cohorts": cohort, "unmatched_result_directories": unknown,
            "requested_snapshot_count": snapshots, "captured_snapshot_count": sum(len(row.get("snapshots", [])) for row in sources),
            "duplicate_result_directories": duplicates, "missing_phases": [phase for phase, status in phases.items() if not status["complete"]],
            "dispatcher": {"execution_status": dispatcher.get("execution_status"), "elapsed_seconds": progress.get("elapsed_seconds"),
                           "parameters": dispatcher.get("parameters"), "failure": failure,
                           "native_recovery_records": len(recoveries), "native_recovery_counts_by_case": dict(sorted(recovery_counts.items())),
                           "native_recovery_limit_per_case": (dispatcher.get("parameters") or {}).get("native_access_violation_retries"),
                           "native_cause_fixed": False if failure and "0xC0000005" in str(failure) else None},
            "golden_equivalence": golden_summary, "smoke_evidence": smoke, "additional_execution_evidence": evidence,
            "plots": plot_status,
            "raw_artifact_paths": {name: {"path": str(output / name), "exists": (output / name).is_file(), "sha256": _sha(output / name)}
                                   for name in ("diagnosis_metadata.json", "diagnosis_plan.json", "scenario_manifest.json", "episode_results.jsonl", "snapshot_source_results.jsonl", "candidate_results.jsonl", "sensitivity_results.jsonl", "dispatcher_progress.json", "dispatcher_failure.json")},
            "read_issues": issues, "provenance": {"source_path": str(Path(__file__).resolve()), "source_sha256": _sha(__file__), "operation": "execution inventory only; no simulation, model-outcome analysis, empty charts, raw-result edits or checkpoint writes"}}


def _report(summary):
    status = summary["execution_status"]
    lines = ["# Movement診斷執行交接", "", "**主要原因：尚無法判斷。正式對照未完成時，不能用已完成的個別工作、smoke數值或程序崩潰判定critic／reward哪個是主因。**", "",
             f"資料擷取時間：`{summary['captured_at_utc']}`；metadata狀態：`{status}`；完整正式矩陣完成：`{summary['formal_comparison_complete']}`。", "",
             "## 計畫與已提交結果", "", "只把身分、job fingerprint及γ=1真正terminal均符合原計畫的result.json計入完成；部分chunk及快照不算完成rollout。未使用這些個別列計算EE、reward或critic排序。", "",
             "| 階段 | 完整設計jobs | 已具體展開jobs | 合法terminal results | 未完成的已展開jobs | 尚未展開jobs |",
             "|---|---:|---:|---:|---:|---:|"]
    for phase, row in summary["phases"].items():
        lines.append(f"| {phase} | {row['full_design_jobs']} | {row['instantiated_jobs']} | {row['committed_valid_jobs']} | {len(row['missing_instantiated_jobs']) + len(row['invalid_committed_results'])} | {row['uninstantiated_jobs']} |")
    lines.extend(["", f"完整設計snapshot={summary['requested_snapshot_count']}，已完成source內保存snapshot={summary['captured_snapshot_count']}。",
                  "Candidate的完整設計數依source要求時間×5計算；尚未完成的source沒有保存候選動作，因此不能捏造其candidate job身分。兩種缺少分別保留於JSON。", "",
                  "| Policy cohort | 計畫jobs | 已完成jobs | 計畫場景數 | Random action seeds |", "|---|---:|---:|---:|---|"])
    for policy, row in sorted(summary["policy_cohorts"].items()):
        lines.append(f"| {policy} | {row['planned_jobs']} | {row['completed_jobs']} | {len(row['planned_scene_indices'])} | {row['planned_action_seeds']} |")
    lines.extend(["", "正式比較以同場景的3個random action seeds先平均再配對；缺random或場景的個別actor rollout不能代替20場景配對。", "", "### 已完成的原始檔案", ""])
    for phase, row in summary["phases"].items():
        for result in row["completed_jobs"]:
            lines.append(f"- {phase}／{result['policy_id']}／scene index {result['scenario_index']}：`{result['result_path']}`；SHA256 `{result['result_sha256']}`。")
    if not any(row["committed_valid_jobs"] for row in summary["phases"].values()):
        lines.append("尚無通過核對的terminal result。")
    dispatcher = summary["dispatcher"]
    lines.extend(["", "## 執行狀態與失敗限制", "", f"最近dispatcher耗時：`{dispatcher['elapsed_seconds']}` 秒；native recovery紀錄：{dispatcher['native_recovery_records']}；每case上限：`{dispatcher['native_recovery_limit_per_case']}`。",
                  "Recovery計數是曾執行的恢復／重試紀錄，不是已修復native問題，也不是模型品質指標。", "", "```json", json.dumps({"failure": dispatcher["failure"], "native_recovery_counts_by_case": dispatcher["native_recovery_counts_by_case"]}, ensure_ascii=False, indent=2), "```", "",
                  "原生access violation或磁碟／程序執行失敗不能作為critic、reward或訓練劣化原因的實驗證據。已有有效提交結果會保留；後續重啟仍必須沿用原plan/fingerprint，避免混入不同版本或條件。", "",
                  "Native根因仍未確認，可能涉及環境、既有程式或新增診斷層。單一fresh source不經chunk restore仍失敗，只能描述該測試的失敗；它仍啟用診斷snapshot／觀測hooks，**不能證明未修改baseline也會失敗，也不能排除診斷程式的影響**。", "",
                  "## 已完成的工程驗證", ""])
    golden = summary["golden_equivalence"]
    records = golden.get("reward_record_structure") or {}
    lines.append(f"Chunked／golden獨立一致性紀錄：`{golden['verification_status']}`，passed=`{golden['passed']}`；reward records=`{records.get('records')}`、interval=`{records.get('first_interval')}–{records.get('last_interval')}`、terminal count=`{records.get('terminal_count')}`；reward解壓bytes完全相同=`{golden['reward_bytes_exact']}`，trajectory驗證=`{golden['trajectory_exact']}`。證據 `{golden['verification_path']}`。這只驗證該個案的執行一致性，不能替代完整A／D對照。")
    smoke = summary["smoke_evidence"]
    if smoke:
        lines.append(f"Smoke：`{smoke['path']}`，狀態 `{smoke['execution_status']}`，horizon={smoke['episode_seconds']}秒、場景={smoke['scene_count']}。其reward核帳、snapshot重播及無訓練更新僅作工程驗證，**不支持正式模型品質或主要原因結論**。")
    else:
        lines.append("本次未指定smoke證據，未自行推測其狀態。")
    if summary["additional_execution_evidence"]:
        lines.extend(["", "額外single-source／隔離測試證據（只列已記錄執行欄位）：", "", "```json", json.dumps(summary["additional_execution_evidence"], ensure_ascii=False, indent=2), "```"])
    else:
        lines.extend(["", "Single-source不中斷500秒隔離測試：本次尚未指定最終證據檔，**未宣稱通過或失敗**。"])
    lines.extend(["", "## 五類圖與正式推論交付狀態", "", "圖表程式已提供；此交接不以部分資料產生空白正式圖，不把smoke圖冒充正式結果。", "", "| 要求圖表 | 本正式目錄PNG／SVG存在 |", "|---|---|"])
    for row in summary["plots"]:
        lines.append(f"| {row['title']} | {row['png_exists']}／{row['svg_exists']} |")
    quote = lambda value: "'" + str(value).replace("'", "''") + "'"
    inventory_command = "python -X utf8 diagnostics/write_movement_diagnosis_handoff.py " + quote(summary["output_directory"])
    if smoke:
        inventory_command += " --smoke-dir " + quote(smoke["path"])
    for evidence in summary["additional_execution_evidence"]:
        inventory_command += " --execution-evidence " + quote(evidence["path"])
    source_count = summary["phases"]["sources"]["full_design_jobs"]
    isolation_command = ("python -X utf8 -X faulthandler run_movement_diagnosis_shard.py " + quote(summary["output_directory"])
                         + f" --phase sources --shard-index {min(2, max(0, source_count - 1))} --shard-count {max(1, source_count)}")
    lines.extend(["", "即使有圖檔存在，仍須通過完整coverage及freeze驗證後才能正式解讀。當前無法回答critic主因、reward／EE取捨主因或兩者兼有；不能以同場景的候選或snapshot數代替獨立場景數。",
                  "完整結果到齊後需以Q1為actor主排序、同狀態五候選、來源scene群集CI及signed reward分項／QoS配對差判讀。Frozen greedy routing與原本共同學習／探索routing的分布差異、target smoothing及A／D同時更動兩因子的限制仍須保留。", "",
                  "## 路徑與重複盤點", "", f"完整missing job清單、fingerprint不符及原始檔案SHA256見同目錄 `execution_summary.json`。輸出目錄：`{summary['output_directory']}`。", "",
                  "在UAV_HRL目錄執行：", "", "```powershell", inventory_command, "```", "",
                  "可在互動終端重跑單一既有source隔離case以蒐集錯誤；以下只提供重現方式，**未宣稱任何修復，也不保證可完成**：", "",
                  "```powershell", isolation_command, "```", "",
                  f"後處理程式SHA256：`{summary['provenance']['source_sha256']}`。本報告未修改simulation、訓練輸出、checkpoint或原始results。", ""])
    return "\n".join(lines)


def write_handoff(output_dir, *, smoke_dir=None, execution_evidence=()):
    summary = build_execution_summary(output_dir, smoke_dir=smoke_dir, execution_evidence=execution_evidence)
    output = Path(output_dir).resolve()
    for name, content in (("execution_summary.json", json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n"),
                          ("execution_report_zh_TW.md", _report(summary))):
        path = output / name
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(content, encoding="utf-8")
        temporary.replace(path)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--smoke-dir", type=Path)
    parser.add_argument("--execution-evidence", type=Path, action="append", default=[])
    args = parser.parse_args(argv)
    summary = write_handoff(args.output_dir, smoke_dir=args.smoke_dir, execution_evidence=args.execution_evidence)
    print(json.dumps({"execution_status": summary["execution_status"], "completed_jobs": {key: value["committed_valid_jobs"] for key, value in summary["phases"].items()}, "formal_comparison_complete": summary["formal_comparison_complete"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
