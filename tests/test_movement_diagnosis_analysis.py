import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from movement_diagnosis_analysis import (
    REWARD_TERMS,
    analyze_candidate_rows,
    analyze_diagnosis,
    analyze_policy_rows,
    average_ranks,
    clustered_mean_interval,
    rank_snapshot,
    spearman_with_reason,
)


def episode(policy, scene, seed, benefit, energy=1e6):
    terms = dict.fromkeys(REWARD_TERMS, 0.0)
    terms.update(benefit_mbits=benefit, energy_term=-10.0, delay_term=-2.0)
    return {"test": "policy_comparison", "policy_id": policy,
            "group": "random" if policy == "random" else policy[0],
            "checkpoint_episode": None if policy == "random" else 200,
            "scenario_id": scene, "roi_count": 4, "action_seed": seed,
            "B_mbit": benefit, "energy_j": energy,
            "complete_ee_mbit_per_j": benefit / energy,
            "timely_mbit": benefit - 1, "late_mbit": 1.0,
            "system_eligible_packets": 100, "system_violated_packets": 5,
            "dvp": .05, "reward_sum": sum(terms.values()),
            "discounted_return": sum(terms.values()), "reward_terms": terms,
            "evaluation_invariants": {"no_update": True},
            "reward_reconciliation_max_abs": 0.0}


def candidates(scene="scene0", snapshot="snap0"):
    result = []
    for index, (cid, q, empirical) in enumerate(zip(
        ["actor", "random_1", "random_2", "random_3", "random_4"],
        [5, 4, 3, 2, 1], [0, 4, 3, 2, 1],
    )):
        row = episode("A_ep0200", scene, None, empirical + 12)
        row.update(snapshot_id=snapshot, candidate_id=cid,
                   branch_time_seconds=150.0, q1=q, q2=empirical,
                   q_min=min(q, empirical), empirical_discounted_return=empirical,
                   snapshot_replay_verified=True)
        result.append(row)
    return result


class MovementDiagnosisStatisticsTest(unittest.TestCase):
    def test_average_rank_ties_and_constant_spearman(self):
        np.testing.assert_array_equal(average_ranks([3, 1, 1]), [3, 1.5, 1.5])
        rho, reason = spearman_with_reason([1, 1, 3], [2, 2, 1])
        self.assertAlmostEqual(rho, -1)
        self.assertIsNone(reason)
        rho, reason = spearman_with_reason([1, 1, 1], [1, 2, 3])
        self.assertIsNone(rho)
        self.assertIn("constant", reason)

    def test_scene_cluster_mean_does_not_treat_many_snapshots_as_independent_scenes(self):
        result = clustered_mean_interval([1] * 100 + [3], ["a"] * 100 + ["b"], replicates=500)
        self.assertEqual(result["scene_count"], 2)
        self.assertEqual(result["observation_count"], 101)
        self.assertEqual(result["value"], 2)
        self.assertEqual(result["ci95"], [1, 3])

    def test_random_seeds_average_within_scene_before_actor_pairing(self):
        rows = [episode("random", "scene0", 1, 2), episode("random", "scene0", 1, 2),
                episode("random", "scene0", 2, 8), episode("A_ep0200", "scene0", None, 7),
                episode("random", "scene1", 1, 3), episode("random", "scene1", 2, 9),
                episode("A_ep0200", "scene1", None, 8)]
        warnings = []
        summary, paired = analyze_policy_rows(rows, warnings)
        estimate = summary["A_ep0200"]["metrics"]["B_mbit"]
        self.assertEqual(estimate["random_scene_mean"], 5.5)
        self.assertEqual(estimate["value"], 2)
        self.assertEqual(estimate["ci95"], [2, 2])
        self.assertEqual(paired[0]["random_seed_count"], 2)
        self.assertTrue(warnings)

    def test_q1_primary_reversal_regret_and_secondary_q2(self):
        rows = candidates()
        primary, pairs = rank_snapshot(rows)
        self.assertEqual(primary["selected_candidate_id"], "actor")
        self.assertEqual(primary["top1_correct"], 0)
        self.assertEqual(primary["selection_regret"], 4)
        self.assertEqual(primary["actor_predicted_better_count"], 4)
        self.assertEqual(primary["actor_reversal_count"], 4)
        self.assertEqual(len(pairs), 4)
        summary, observations, deltas = analyze_candidate_rows(rows + candidates("scene1", "snap1"))
        stats = summary["A_ep0200"]["statistics"]
        self.assertEqual(stats["top1_correct"]["value"], 0)
        self.assertEqual(stats["q2_top1_correct"]["value"], 1)
        self.assertEqual(stats["actor_advantage_reversal_fraction"]["value"], 1)
        self.assertEqual(summary["A_ep0200"]["source_scene_count"], 2)

    def test_top_q_ties_have_deterministic_and_fractional_scores(self):
        rows = candidates()
        rows[1]["q1"] = rows[0]["q1"]
        primary, _ = rank_snapshot(rows)
        self.assertEqual(primary["q_top_tie_count"], 2)
        self.assertEqual(primary["top1_correct"], 0)
        self.assertEqual(primary["top1_fractional_tie_correct"], .5)
        self.assertEqual(primary["actor_q_tie_count"], 1)

    def test_failed_replay_and_incomplete_candidates_cannot_create_ranking_evidence(self):
        failed = candidates()
        failed[2]["snapshot_replay_verified"] = False
        warnings = []
        self.assertEqual(analyze_candidate_rows(failed, warnings)[0], {})
        self.assertIn("entire failed", warnings[0])
        self.assertEqual(analyze_candidate_rows(candidates()[:-1])[0], {})

    def test_missing_metric_is_unknown_not_zero(self):
        actor = episode("A_ep0200", "scene0", None, 7)
        actor.pop("reward_terms")
        summary, _ = analyze_policy_rows([actor, episode("random", "scene0", 1, 6)])
        self.assertIsNone(summary["A_ep0200"]["metrics"]["reward_terms.c9_term"]["value"])


class MovementDiagnosisArtifactTest(unittest.TestCase):
    def test_full_artifact_pipeline_and_empty_data_are_honest(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            metadata = {"smoke": True, "execution_status": "completed", "verification": {
                "no_training_updates": True, "reward_reconciled": True, "snapshot_replay": True}}
            (path / "diagnosis_metadata.json").write_text(json.dumps(metadata))
            rows = [episode("A_ep0200", f"scene{i}", None, 110 + i) for i in range(2)]
            rows += [episode("random", f"scene{i}", seed, 100 + i + seed) for i in range(2) for seed in range(3)]
            (path / "episode_results.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
            (path / "candidate_results.jsonl").write_text("".join(json.dumps(row) + "\n" for row in candidates()))
            summary = analyze_diagnosis(path)
            self.assertEqual(summary["input_counts"]["episode_rows"], 8)
            self.assertEqual(len(summary["figures"]), 10)
            self.assertEqual(summary["reward_audit"]["episode_sum_max_absolute_residual"], 0)
            report = (path / "report_zh_TW.md").read_text(encoding="utf-8")
            self.assertIn("這是 smoke", report)
            self.assertIn("不作正式原因結論", report)
            self.assertTrue((path / "paired_scene_results.csv").is_file())
        with tempfile.TemporaryDirectory() as directory:
            summary = analyze_diagnosis(directory)
            self.assertEqual(summary["policy_comparison"], {})
            self.assertEqual(summary["critic_ranking"], {})
            report = (Path(directory) / "report_zh_TW.md").read_text(encoding="utf-8")
            self.assertIn("尚無可配對", report)
            self.assertIn("尚無完整", report)


if __name__ == "__main__":
    unittest.main()
