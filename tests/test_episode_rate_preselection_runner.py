"""Guardrails and scalar accounting for the bounded independent pilot."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "diagnostics"))
from run_episode_rate_preselection_pilot import compact_metrics, validate_gate
from episode_rate_preselection_analysis import common_reference, diagnostic_columns, summarize_dvp_counts


class PilotRunnerContractTests(unittest.TestCase):
    def test_dvp_conditional_episode_mean_is_not_pooled_ratio_or_nzero_success(self):
        rows = [dict(system_violated_packets=v, system_eligible_packets=n) for v, n in ((1, 10), (0, 0), (2, 4))]
        summary = summarize_dvp_counts(rows)
        self.assertAlmostEqual(summary["system_violation_probability_mean"], .3)
        self.assertAlmostEqual(summary["ratio_of_sum_V_to_sum_N"], 3/14)
        self.assertEqual(summary["eligible_scene_count"], 2)
        self.assertEqual(summary["zero_eligible_scene_count"], 1)
        self.assertEqual(summary["physical_metric_scene_count"], 3)
        empty = summarize_dvp_counts([rows[1]])
        self.assertIsNone(empty["system_violation_probability_mean"])
        self.assertIsNone(empty["ratio_of_sum_V_to_sum_N"])

    def test_legacy_evaluation_cost_zero_is_not_an_observed_learning_cost(self):
        diagnostic = {f"{prefix}_{sign}_saturation": {} for prefix in ("actor", "command") for sign in ("positive", "negative")}
        diagnostic["policy_owned_uav_intervals"] = 1
        row = dict(mu_delay_used=.5, mu_delay_after_episode=.5, lambda_cost_used=.3, lambda_cost_after_episode=.3,
                   td3_delay_cost_scale_packets=10., td3_delay_raw_violation_cost_sum=2,
                   td3_delay_normalized_cost_sum=.2, td3_delay_weighted_cost_sum=.1,
                   system_eligible_packets=10, system_violated_packets=2, routing_immediate_cost_sum=0.,
                   movement_reward_decomposition={"lambda_EE":0.}, actual_applied_constraint_penalty_sum=0.,
                   pilot_diagnostics=diagnostic, routing_execution_summary={"counts":{}})
        heldout = diagnostic_columns(row)
        self.assertIsNone(heldout["routing_raw_cost_sum"])
        self.assertIsNone(heldout["routing_weighted_cost_episode_sum"])
        self.assertFalse(heldout["routing_learning_cost_observed"])
        self.assertAlmostEqual(heldout["common_physical_shadow_DVP_residual"], .15)
        self.assertAlmostEqual(heldout["movement_weighted_cost_sum"], .1)
        training = diagnostic_columns(row, training=True)
        self.assertEqual(training["routing_raw_cost_sum"], 0.)
        self.assertTrue(training["routing_learning_cost_observed"])

    def test_frozen_evaluation_records_actor_before_heading_wrap(self):
        import numpy as np
        from types import SimpleNamespace
        from episode_rate_preselection_evaluation import EvaluationController
        raw = np.zeros(48, dtype=np.float32); raw[1::3] = 1.
        projected = raw.copy(); projected[1::3] = -1.
        class Agent:
            def select_action(self, state, *, add_noise, noise_std, return_diagnostics):
                assert return_diagnostics
                return projected.copy(), {"actor_action": raw.copy()}
        controller = EvaluationController()
        controller.agent = Agent()
        command = controller.select_action(dict(interval=0, episode=0, state=np.zeros(623), env=SimpleNamespace(num_UAV=0)))
        np.testing.assert_array_equal(controller.last_actor[:, 1], np.ones(16))
        np.testing.assert_array_equal(command[1::3], -np.ones(16))

    def test_training_observer_does_not_change_rng_weights_or_update_counts(self):
        import pickle
        import numpy as np
        import torch
        from td3 import TD3
        from episode_rate_preselection_evaluation import TrainingObserver
        agent = TD3(619, 48, 1., gamma=1., critic_action_encoding="sin_cos", master_seed=9831)
        observer = TrainingObserver()
        observer.configure_models(dict(movement_agent=agent, ddqn=object()))
        rng_before = pickle.dumps(agent.rng_streams.state_dict())
        torch_rng_before = torch.get_rng_state().clone()
        numpy_rng_before = pickle.dumps(np.random.get_state())
        weights = {name: tensor.clone() for name, tensor in agent.actor.state_dict().items()}
        row = dict(state=np.zeros(619, dtype=np.float32), current_movement_mask=np.ones(16, dtype=bool),
                   replay_policy_command_action=np.zeros(48, dtype=np.float32), action_source="warmup_random")
        for _ in range(70):
            observer.observe_transition(row)
        self.assertEqual(rng_before, pickle.dumps(agent.rng_streams.state_dict()))
        self.assertTrue(torch.equal(torch_rng_before, torch.get_rng_state()))
        self.assertEqual(numpy_rng_before, pickle.dumps(np.random.get_state()))
        self.assertTrue(all(torch.equal(tensor, agent.actor.state_dict()[name]) for name, tensor in weights.items()))
        self.assertEqual(agent.num_critic_update_iteration, 0)
        self.assertEqual(agent.num_actor_update_iteration, 0)
        summary = observer.finish_episode()
        self.assertEqual(summary["actor_behavior_uav_intervals"], 0)
        self.assertGreater(len(summary["bounded_q_samples"]), 0)

    def test_gate_requires_explicit_full_physical_equivalence(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "proof.json"
            for data in ({"status":"COMPLETED"},
                         {"status":"PASSED","physical_equivalence_passed":True,"true_horizon_seconds":50},
                         {"status":"FAILED","physical_equivalence_passed":True,"true_horizon_seconds":500}):
                path.write_text(json.dumps(data), encoding="utf-8")
                with self.assertRaises(ValueError):
                    validate_gate(path)
            path.write_text(json.dumps(dict(status="PASSED", physical_equivalence_passed=True, true_horizon_seconds=500)), encoding="utf-8")
            self.assertEqual(validate_gate(path)["true_horizon_seconds"], 500)

    def test_bounded_metrics_preserve_counts_not_packet_history(self):
        result = compact_metrics(dict(delivered_mbits=20., mobility_energy_j=100.,
            system_eligible_packets=13, system_violated_packets=7,
            task_assignment_history=[{"packet":"large"}],
            routing_execution_summary={"counts":{"empty_boundary_with_actual_uav_service":4}}))
        self.assertNotIn("task_assignment_history", result)
        self.assertEqual(result["complete_ee_mbit_per_j"], .2)
        self.assertEqual(result["system_violated_packets"], 7)
        self.assertIn("routing_execution_summary", result)

    def test_common_reward_uses_raw_counts_and_no_nzero_bonus(self):
        reference = dict(lambda_ee=.01, delay_effective_coefficient=20.)
        row = dict(delivered_mbits=10., mobility_energy_j=100., actual_applied_constraint_penalty_sum=2.,
                   system_eligible_packets=100, system_violated_packets=10,
                   system_violation_probability=.999)  # deliberately inconsistent rounded field is ignored
        self.assertAlmostEqual(common_reference(row, reference), 6.)
        row.update(system_eligible_packets=0, system_violated_packets=0)
        self.assertAlmostEqual(common_reference(row, reference), 7.)


if __name__ == "__main__":
    unittest.main()
