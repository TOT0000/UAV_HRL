from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from diagnostics.complete_movement_diagnosis_report import (
    BEGIN_MARKER,
    STATUS_BEGIN,
    _expanded_branch_jobs,
    actor_training_status,
    audit_raw_files,
    complete_report,
    coverage_audit,
    data_dictionary,
    external_randomness_interpretation,
    factual_policy_tradeoffs,
    main_ranking_effect_sizes,
    parameter_table,
    sr_measurement_summary,
    summarize_sensitivity,
)
from movement_diagnosis_analysis import REWARD_TERMS


def candidate(cid, q, empirical, *, smoothing_seed=None):
    terms = dict.fromkeys(REWARD_TERMS, 0.0)
    terms.update(benefit_mbits=2.0, energy_term=-1.0, potential_term=empirical - 1.0)
    return {
        "group": "A", "checkpoint_episode": 200, "scenario_id": "scene0",
        "snapshot_id": "A_s000_t0450", "candidate_id": cid,
        "branch_time_seconds": 450, "q1": q, "q2": q, "q_min": q,
        "empirical_discounted_return": float(empirical),
        "reward_sum": float(empirical), "discounted_return": float(empirical),
        "reward_terms": terms, "B_mbit": 2.0, "energy_j": 20.0,
        "prefix_B_mbit": 1.0, "prefix_energy_j": 10.0, "prefix_reward": 3.0,
        "episode_B_mbit": 3.0, "episode_energy_j": 30.0,
        "timely_mbit": 2.5, "late_mbit": .5, "complete_ee_mbit_per_j": .1,
        "system_eligible_packets": 100, "system_violated_packets": 5, "dvp": .05,
        "snapshot_replay_verified": smoothing_seed is None,
        "snapshot_state_restored": True, "all_modules_eval": True,
        "reward_parameters_frozen": True,
        "evaluation_invariants": {"networks_frozen": True, "optimizers_frozen": True},
        "job_directory": "C:/diagnostic/" + cid + ("_smooth" + str(smoothing_seed) if smoothing_seed is not None else ""),
    }


def candidate_sets():
    ids = ["actor", "random_1", "random_2", "random_3", "random_4"]
    main = [candidate(cid, 5 - i, empirical) for i, (cid, empirical) in enumerate(zip(ids, [0, 4, 3, 2, 1]))]
    smooth = []
    for seed, actor_return in ((10, 0), (11, 10)):
        smooth += [candidate(cid, 5 - i, empirical, smoothing_seed=seed)
                   for i, (cid, empirical) in enumerate(zip(ids, [actor_return, 4, 3, 2, 1]))]
    return main, smooth


def coverage_fixture():
    manifest = {"episodes": [{"scenario_id": "scene0", "num_GT": 2}, {"scenario_id": "scene1", "num_GT": 3}]}
    manifest["content_hash"] = hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()
    metadata = {"smoke": True, "execution_status": "COMPLETED", "manifest": {"count": 2, "content_hash": manifest["content_hash"]},
                "checkpoints": {"A": {"200": {}}}, "reference": {"lambda_ee": 1}}
    jobs = []
    for index in range(2):
        for seed in (None, 10, 11, 12):
            random = seed is not None
            jobs.append({"kind": "policy", "policy": "random" if random else "actor",
                         "policy_id": "random" if random else "A_ep0200", "group": "random" if random else "A",
                         "checkpoint_episode": None if random else 200, "scenario_index": index,
                         "action_seed": seed, "reference": metadata["reference"],
                         "job_directory": f"C:/jobs/policy_{index}_{seed}"})
    parent = {"kind": "snapshot_source", "policy": "actor", "policy_id": "A_ep0200_own_routing", "group": "A",
              "checkpoint_episode": 200, "scenario_index": 0, "snapshot_times": [1],
              "reference": {"lambda_ee": 2}, "job_directory": "C:/jobs/source_A"}
    plan = {"policy_jobs": jobs, "source_jobs": [parent], "smoothing_seeds": []}

    def row_from_job(job):
        row = candidate("actor", 1, 1)
        for key in ("policy_id", "group", "checkpoint_episode", "scenario_index", "action_seed", "snapshot_id", "candidate_id", "reference", "job_directory"):
            if key in job:
                row[key] = job[key]
        row.update(scenario_id="scene" + str(job["scenario_index"]), roi_count=2 + job["scenario_index"], gamma=1, terminal=True,
                   job_fingerprint=hashlib.sha256(json.dumps(job, sort_keys=True).encode()).hexdigest())
        return row

    source = row_from_job(parent)
    source["snapshots"] = [{"snapshot_id": "A_s000_t0001", "snapshot_path": "C:/jobs/source_A/snapshot.pkl.gz",
                            "actual_time_seconds": 1, "requested_time_seconds": 1,
                            "candidates": [{"candidate_id": cid, "q1": 5 - i, "first_action": [i]}
                                           for i, cid in enumerate(("actor", "random_1", "random_2", "random_3", "random_4"))]}]
    sources = [source]
    files = {"episode_results.jsonl": [row_from_job(job) for job in jobs],
             "candidate_results.jsonl": [row_from_job(job) for job in _expanded_branch_jobs(plan, sources)],
             "sensitivity_results.jsonl": []}
    return metadata, plan, manifest, files, sources


class CompleteMovementDiagnosisReportTest(unittest.TestCase):
    def test_common_runtime_seed_conditions_ci_without_claiming_bad_pairing(self):
        metadata = {"exogenous_pairing_verification": {"external_rng_states_equal": True}}
        plan = {"policy_jobs": [{"scenario_index": scene, "training_seed": 20260817}
                                for scene in (0, 1)]}
        result = external_randomness_interpretation(metadata, plan)
        self.assertTrue(result["same_runtime_master_seed_across_scenes"])
        self.assertTrue(result["within_scene_external_rng_states_equal_observed"])
        self.assertIn("conditional", result["confidence_interval_scope"])
        self.assertIn("no stochastic", result["traffic_generation"])
        self.assertFalse(result["simulation_changed"])
        unknown = external_randomness_interpretation({}, {"policy_jobs": [{"scenario_index": 0}]})
        self.assertIsNone(unknown["same_runtime_master_seed_across_scenes"])

    def test_actor_training_counter_missing_is_not_zero_or_schedule_verification(self):
        with tempfile.TemporaryDirectory() as temporary:
            checkpoints = {}
            for episode, actual in ((50, None), (100, 0), (200, 45000)):
                checkpoint = Path(temporary) / f"ep_{episode:04d}"
                checkpoint.mkdir()
                experiment = {"formal_config": {"episode_seconds": 500,
                                                  "movement_actor_start_steps": 10000}}
                if actual is not None:
                    experiment["movement_training_lifecycle"] = {"actor_updates": actual,
                                                                 "critic_updates": 98001}
                (checkpoint / "metadata.json").write_text(json.dumps({"experiment": experiment}), encoding="utf-8")
                checkpoints[str(episode)] = {"path": str(checkpoint), "actor_had_controlled_environment": True}
            records = actor_training_status({"checkpoints": {"A": checkpoints}})
            self.assertEqual([row["actual_actor_updates"] for row in records], [None, 0, 45000])
            self.assertEqual([row["actor_has_gradient_updates_verified"] for row in records], [None, False, True])
            self.assertEqual([row["status"] for row in records], ["ACTUAL_COUNTER_UNAVAILABLE", "VERIFIED_NO_ACTOR_UPDATES", "VERIFIED_ACTOR_UPDATES"])
            self.assertTrue(all(row["inferred_past_actor_start_threshold"] for row in records))
            self.assertTrue(all(row["evidence_sha256"] for row in records))

    def test_complete_exact_plan_scene_seed_snapshot_coverage(self):
        result = coverage_audit(*coverage_fixture())
        self.assertTrue(result["all_required_coverage_verified"], result)
        self.assertEqual(result["phases"]["policy"]["planned_jobs"], 8)
        self.assertEqual(result["phases"]["candidate"]["actual_rows"], 5)
        self.assertEqual(result["policy_design"]["random"]["random_action_seed_counts_by_scene"], {"scene0": 3, "scene1": 3})

    def test_completed_flag_does_not_hide_missing_extra_duplicate_or_fingerprint_rows(self):
        mutations = {
            "missing": lambda files: files["episode_results.jsonl"].pop(),
            "extra": lambda files: files["candidate_results.jsonl"].append({**files["candidate_results.jsonl"][0], "job_directory": "unexpected"}),
            "duplicate": lambda files: files["candidate_results.jsonl"].append(deepcopy(files["candidate_results.jsonl"][0])),
            "fingerprint": lambda files: files["candidate_results.jsonl"][0].update(job_fingerprint="old-cache"),
            "wrong_scene": lambda files: files["episode_results.jsonl"][0].update(scenario_id="wrong-scene"),
            "wrong_reference": lambda files: files["candidate_results.jsonl"][0].update(reference={"lambda_ee": 999}),
        }
        for name, mutate in mutations.items():
            with self.subTest(name=name):
                metadata, plan, manifest, files, sources = coverage_fixture()
                mutate(files)
                result = coverage_audit(metadata, plan, manifest, files, sources)
                self.assertEqual(result["declared_execution_status"], "COMPLETED")
                self.assertFalse(result["all_required_coverage_verified"])

    def test_missing_source_snapshots_cannot_shrink_required_candidate_plan(self):
        metadata, plan, manifest, files, sources = coverage_fixture()
        sources[0]["snapshots"] = []
        files["candidate_results.jsonl"] = []
        result = coverage_audit(metadata, plan, manifest, files, sources)
        self.assertFalse(result["all_required_coverage_verified"])
        self.assertEqual(result["requested_snapshots"], 1)
        self.assertEqual(result["captured_snapshots"], 0)
        self.assertIn("requested source snapshot coverage is incomplete", result["issues"])

    def test_incomplete_three_seed_plan_cannot_be_certified_even_if_its_rows_match(self):
        metadata, plan, manifest, files, sources = coverage_fixture()
        plan["policy_jobs"] = [job for job in plan["policy_jobs"] if job.get("action_seed") != 12]
        files["episode_results.jsonl"] = [row for row in files["episode_results.jsonl"] if row.get("action_seed") != 12]
        result = coverage_audit(metadata, plan, manifest, files, sources)
        self.assertTrue(result["phases"]["policy"]["exact_coverage_verified"])
        self.assertFalse(result["all_required_coverage_verified"])
        self.assertIn("random policy requires 3 independent action seeds", result["issues"])

    def test_manifest_tampering_and_formal_design_shortfalls_are_flagged(self):
        metadata, plan, manifest, files, sources = coverage_fixture()
        manifest["episodes"][0]["num_GT"] = 6
        metadata["smoke"] = False
        result = coverage_audit(metadata, plan, manifest, files, sources)
        self.assertFalse(result["all_required_coverage_verified"])
        self.assertIn("manifest content hash does not match its actual contents", result["issues"])
        self.assertIn("formal design requires 20 validation scenes", result["issues"])
        self.assertIn("sensitivity", result["required_phases"])

    def test_signed_component_tradeoff_is_factual_and_scene_paired(self):
        rows = []
        for index in range(2):
            for seed in (None, 10, 11, 12):
                actor = seed is None
                row = candidate("actor", 1, 1)
                terms = dict.fromkeys(REWARD_TERMS, 0.0)
                terms.update(benefit_mbits=3.0 if actor else 4.0, energy_term=-1.0 if actor else -3.0)
                row.update(policy_id="A_ep0200" if actor else "random", group="A" if actor else "random", action_seed=seed,
                           scenario_id="scene" + str(index), B_mbit=3 if actor else 4, energy_j=60 if actor else 50,
                           complete_ee_mbit_per_j=.05 if actor else .08, dvp=.2 if actor else .1,
                           fov_valid_fraction=.4 if actor else .5, fov_quality=.8 if actor else .9,
                           reward_sum=2 if actor else 1, reward_terms=terms)
                rows.append(row)
        result = factual_policy_tradeoffs(rows)["A_ep0200"]
        metrics = result["metric_differences_actor_minus_random"]
        self.assertEqual(result["paired_scene_count"], 2)
        self.assertAlmostEqual(metrics["complete_ee_mbit_per_j"]["value"], -.03)
        self.assertEqual(metrics["energy_j"]["value"], 10)
        self.assertEqual(metrics["reward_sum"]["value"], 1)
        self.assertAlmostEqual(metrics["dvp"]["value"], .1)
        self.assertEqual(result["signed_reward_component_differences"]["energy_term"]["value"], 2)
        self.assertEqual(result["signed_delta_sum_residual"], 0)
        self.assertIn("not proof", result["interpretation"])
    def test_dictionary_separates_suffix_b_from_whole_timely_late_and_float32(self):
        fields = data_dictionary()["candidate_results.jsonl"]
        self.assertIn("prefix excluded", fields["B_mbit"]["population"])
        self.assertIn("prefix plus", fields["timely_mbit"]["population"])
        self.assertIn("float32", fields["empirical_discounted_return"]["precision"])
        self.assertIn("high-precision", fields["reward_sum"]["precision"])

    def test_used_after_parameters_are_distinct_and_missing_weights_not_zero(self):
        metadata = {"reference": {"lambda_ee": 9}, "checkpoints": {"A": {"200": {
            "last_update_reference": {"lambda_ee": 1, "mu_delay": 2},
            "after_reference": {"lambda_ee": 3, "mu_delay": 4},
            "movement_gamma": 1, "encoding": "raw_heading"}}}}
        rows = parameter_table(metadata)
        self.assertEqual([row["lambda_ee_mbit_per_j"] for row in rows], [9, 1, 3])
        self.assertEqual(rows[1]["mu_delay"], 2)
        self.assertIsNone(rows[1]["weight_c10"])

    def test_average_two_returns_per_candidate_before_ranking_and_no_single_scene_ci(self):
        main, smooth = candidate_sets()
        result = summarize_sensitivity(main, smooth, expected_seeds=[10, 11])
        group = result["groups"]["A_ep0200"]
        self.assertEqual(result["matched_snapshot_count"], 1)
        self.assertEqual(result["noise_seed_identity_sources"], ["job_directory_suffix"])
        self.assertEqual(group["main_deterministic_matched_only"]["top1_correct"]["value"], 0)
        # Top1 averaged per noise seed would be .5; ranking mean returns is 1.
        self.assertEqual(group["target_smoothed_mean2"]["top1_correct"]["value"], 1)
        self.assertAlmostEqual(group["target_smoothed_mean2"]["spearman"]["value"], 1)
        self.assertEqual(group["target_smoothed_mean2"]["selection_regret"]["value"], 0)
        self.assertEqual(group["target_smoothed_mean2"]["actor_advantage_reversal_fraction"]["value"], 0)
        self.assertFalse(group["confidence_intervals_permitted"])
        for kind in ("main_deterministic_matched_only", "target_smoothed_mean2"):
            self.assertTrue(all(estimate["ci95"] is None for estimate in group[kind].values()))

    def test_sensitivity_false_replay_flag_is_not_restore_failure(self):
        main, smooth = candidate_sets()
        self.assertTrue(all(not row["snapshot_replay_verified"] for row in smooth))
        result = summarize_sensitivity(main, smooth)
        self.assertEqual(result["status"], "COMPLETE_MATCHED_SUBSET")
        smooth[0]["snapshot_state_restored"] = False
        self.assertEqual(summarize_sensitivity(main, smooth)["status"], "NO_VALID_MATCHED_SUBSET")

    def test_incomplete_or_duplicate_noise_seed_cannot_be_used(self):
        main, smooth = candidate_sets()
        self.assertEqual(summarize_sensitivity(main, smooth[:-1])["matched_snapshot_count"], 0)
        self.assertEqual(summarize_sensitivity(main, smooth + [deepcopy(smooth[0])])["matched_snapshot_count"], 0)
        smooth[0]["q1"] += 1
        self.assertEqual(summarize_sensitivity(main, smooth)["matched_snapshot_count"], 0)

    def test_regret_scale_uses_absolute_suffix_return_and_marks_near_zero_unknown(self):
        main, _ = candidate_sets()
        result = main_ranking_effect_sizes(main)
        row = result["snapshot_results"][0]
        self.assertEqual(row["selection_regret"], 4)
        self.assertEqual(row["absolute_actor_suffix_return"], 0)
        self.assertIsNone(row["regret_over_abs_actor_suffix_return"])
        shifted = deepcopy(main)
        for candidate_row in shifted:
            candidate_row["empirical_discounted_return"] -= 100
        result = main_ranking_effect_sizes(shifted)
        row = result["snapshot_results"][0]
        self.assertEqual(row["absolute_actor_suffix_return"], 100)
        self.assertAlmostEqual(row["regret_over_abs_actor_suffix_return"], .04)
        self.assertIn("not an explained fraction", result["interpretation"])

    def test_scope_conservation_audit_uses_whole_episode_ee_and_timely_late(self):
        main, _ = candidate_sets()
        result = audit_raw_files({"candidate_results.jsonl": main})["candidate_results.jsonl"]
        self.assertEqual(result["max_absolute_residuals"]["whole_ee_residual_mbit_per_j"], 0)
        self.assertEqual(result["max_absolute_residuals"]["whole_timely_plus_late_residual_mbit"], 0)
        self.assertEqual(result["max_absolute_residuals"]["prefix_tail_B_residual_mbit"], 0)
        self.assertEqual(result["failed_invariant_counts"], {})

    def test_measured_sr_difference_is_reported_without_claiming_fixed_paths(self):
        result = sr_measurement_summary({"exogenous_pairing_verification": {
            "external_rng_states_equal": True, "sr_trajectories_equal": False,
            "paired_policy_rollouts_checked": 5, "sr_path_differences": [{
                "scenario_id": "scene0", "first_different_step": 42,
                "max_SR_position_difference_m": 12.5}]}})
        self.assertEqual(result["affected_scenarios"], 1)
        self.assertEqual(result["max_observed_SR_position_difference_m"], 12.5)
        self.assertIn("not a direct", result["interpretation"])

    def test_no_sensitivity_pipeline_is_honest_idempotent_and_raw_inputs_unchanged(self):
        main, _ = candidate_sets()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            metadata = {"smoke": True, "execution_status": "COMPLETED",
                        "verification": {"no_training_updates": True, "reward_reconciled": True, "snapshot_replay": True}}
            (path / "diagnosis_metadata.json").write_text(json.dumps(metadata))
            (path / "candidate_results.jsonl").write_text("".join(json.dumps(row) + "\n" for row in main))
            (path / "report_zh_TW.md").write_text("# Main report\nSmoke only.\n", encoding="utf-8")
            raw_path = path / "candidate_results.jsonl"
            original_hash = hashlib.sha256(raw_path.read_bytes()).hexdigest()
            first = complete_report(path)
            text = (path / "report_zh_TW.md").read_text(encoding="utf-8")
            second = complete_report(path)
            self.assertEqual(first, second)
            self.assertEqual(text, (path / "report_zh_TW.md").read_text(encoding="utf-8"))
            self.assertEqual(text.count(BEGIN_MARKER), 1)
            self.assertEqual(text.count(STATUS_BEGIN), 1)
            self.assertTrue(text.startswith(STATUS_BEGIN))
            self.assertFalse(first["inference_eligibility"]["formal_descriptive_inference_permitted"])
            self.assertIn("INCOMPLETE_OR_UNVERIFIED", text)
            self.assertIn("尚無有效完成的sensitivity資料", text)
            self.assertIn("不能據此判定模型品質", text)
            self.assertIn("float32", text)
            self.assertIn("data-policy mismatch", text)
            self.assertEqual(first["smoothing_sensitivity"]["status"], "NOT_EXECUTED")
            self.assertEqual(first["smoothing_sensitivity"]["groups"], {})
            self.assertEqual(hashlib.sha256(raw_path.read_bytes()).hexdigest(), original_hash)
            self.assertTrue((path / "data_dictionary.json").is_file())
            self.assertTrue((path / "figures/06_target_smoothing_sensitivity.svg").is_file())


if __name__ == "__main__":
    unittest.main()
