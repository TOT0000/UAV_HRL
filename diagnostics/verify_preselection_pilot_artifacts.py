"""Check complete pilot budgets, immutable inputs, and protected old artifacts."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from run_episode_rate_preselection_pilot import load_plan, read_json, sha, write_json

AUTHORIZED_PRODUCTION_CHANGES = {
    "HRL_task_aware.py", "episode_rate_global.py", "episode_rate_config.py",
    "training_checkpoint.py", "run_experiment.py",
}


def verify(root):
    root = Path(root).resolve()
    plan = load_plan(root / "plan.json")
    protected = read_json(root / "protected_inputs_prior_contract.json")
    unchanged, code_changes, unexpected = [], [], []
    for name, expected in protected["files"].items():
        path = Path(name)
        actual = sha(path) if path.is_file() else None
        entry = dict(path=name, before=expected["sha256"], after=actual)
        if actual == expected["sha256"]:
            unchanged.append(entry)
        elif path.parent == REPO and path.name in AUTHORIZED_PRODUCTION_CHANGES:
            code_changes.append(entry)
        else:
            unexpected.append(entry)
    if unexpected:
        raise AssertionError("protected original input changed unexpectedly: " + str(unexpected))
    calibration_path = REPO.parent / "results/episode_rate_global/calibration_20261209_fixed6_service_v2/calibration.json"
    calibration = read_json(calibration_path)
    if calibration.get("ready_for_training") is not False or calibration["layers"]["routing"]["status"] != "INSUFFICIENT":
        raise AssertionError("original insufficient calibration was altered")
    gate_path = Path(read_json(root / "legacy/execution_manifest.json")["physical_gate"]["path"])
    gate = read_json(gate_path)
    if not gate.get("physical_equivalence_passed") or gate["true_horizon_seconds"] != 500:
        raise AssertionError("full physical equivalence gate is missing")
    groups = {}
    for group in plan["groups"]:
        directory = root / group
        summary = read_json(directory / "training_summary.json")
        if summary.get("status") != "COMPLETED" or summary.get("joint_transitions") != 20000 or summary.get("episodes") != 40:
            raise AssertionError("incomplete registered training budget: " + group)
        rows = [json.loads(line) for line in (directory / "episode_metrics.jsonl").read_text(encoding="utf8").splitlines() if line.strip()]
        if [r["episode"] for r in rows] != list(range(1, 41)):
            raise AssertionError("episode journal has a gap or duplicate")
        config = read_json(plan["configs"][group]["path"])
        if any(config.get(k) for k in ("routing_cost_audit", "collect_packet_outcomes", "record_movement_diagnostics")):
            raise AssertionError("full-training packet logging must stay off")
        if config["episode_seconds"] != 500 or config["movement_critic_start_steps"] != 2000 or config["movement_actor_start_steps"] != 10000 or config["movement_behavior_start_steps"] != 10000:
            raise AssertionError("formal D thresholds or true horizon changed")
        if group == "episode_rate_global":
            for row in rows:
                data = row["episode_rate_global"]
                V, N = row["system_violated_packets"], row["system_eligible_packets"]
                expected = V / N - .05 if N else 0.
                if any(abs(data[k] - expected) > 1e-12 for k in ("movement_raw_cost_sum", "routing_raw_cost_sum")):
                    raise AssertionError("cost conservation failed")
                if data["routing_gamma"] != 1 or data["movement_gamma"] != 1 or data["routing_control_contract"] != "legacy-preselection-held-slot-v1":
                    raise AssertionError("version contract changed")
        evaluation_files = []
        for ep in plan["evaluation_checkpoint_episodes"]:
            result_path = directory / f"evaluations/ep_{ep:04d}/heldout/result.json"
            result = read_json(result_path)
            if result.get("status") != "COMPLETED" or len(result["physical_metrics"]) != 3 or result.get("true_horizon_seconds") != 500 or not result.get("checkpoint_unchanged"):
                raise AssertionError("incomplete/faulty held-out evaluation")
            if result["learning_enabled"] or result["exploration_enabled"] or not all(result["evaluation_invariants"].values()):
                raise AssertionError("evaluation altered learning state")
            evaluation_files.append(dict(path=str(result_path), sha256=sha(result_path)))
        ranking = read_json(directory / "evaluations/ranking.json")
        if ranking.get("status") != "COMPLETED" or len(ranking["pairs"]) != 2:
            raise AssertionError("bounded ranking diagnosis incomplete")
        inspector_path = root / "critic_bellman" / (group + "_ep0040") / "summary.json"
        inspector = read_json(inspector_path)
        if (inspector.get("status") != "COMPLETED" or inspector.get("checkpoint_episode") != 40
                or not inspector.get("checkpoint_files_unchanged")
                or inspector.get("gradient_updates") != 0 or inspector.get("backward_calls") != 0
                or inspector.get("environment_rollouts") != 0
                or not 1 <= inspector.get("sample_count", 0) <= 256):
            raise AssertionError("read-only bounded Bellman diagnostic incomplete")
        groups[group] = dict(training_summary=summary, evaluation_files=evaluation_files,
                             ranking_sha256=sha(directory / "evaluations/ranking.json"),
                             critic_bellman_sha256=sha(inspector_path),
                             packet_logging_disabled=True, journal_complete=True)
    analysis_path = root / "analysis/results.json"
    analysis = read_json(analysis_path)
    if analysis.get("status") != "COMPLETED" or not analysis.get("artifact_sha256"):
        raise AssertionError("analysis and figures are not complete")
    for artifact, expected in analysis["artifact_sha256"].items():
        if sha(artifact) != expected:
            raise AssertionError("analysis artifact checksum changed: " + artifact)
    return dict(status="PASSED", plan_sha256=sha(root / "plan.json"),
                physical_gate_sha256=sha(gate_path), groups=groups,
                analysis_sha256=sha(analysis_path), analysis_artifacts_verified=True,
                protected_files_checked=len(protected["files"]),
                protected_original_unchanged=unchanged,
                authorized_production_changes=code_changes,
                unexpected_original_changes=unexpected,
                original_calibration_status="INSUFFICIENT", ready_for_training=False,
                inference="engineering completeness/protection checks, not a learning improvement claim")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.output_dir)
    write_json(args.result, result)
    print(json.dumps(dict(status=result["status"], protected_files_checked=result["protected_files_checked"],
                          authorized_code_changes=len(result["authorized_production_changes"]))), flush=True)


if __name__ == "__main__":
    main()
