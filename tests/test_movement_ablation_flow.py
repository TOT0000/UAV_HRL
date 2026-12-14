"""Small real-loop checks for clocks, observational logging and exact resume."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import torch

from HRL_task_aware import TrainingConfig, train
from movement_diagnostics import MovementTrainingLifecycle


class MovementAblationFlowTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def run_training(self, **options):
        values = dict(
            total_episodes=2, episode_seconds=3, warmup_joint_transitions=4,
            batch_size=2, random_seed=20260817,
            enable_model_checkpoints=False, enable_full_resume=False,
            enable_csv=False, enable_plots=False,
        )
        values.update(options)
        with contextlib.redirect_stdout(io.StringIO()):
            return train(TrainingConfig(**values))

    def test_actor_source_switch_and_first_owned_control_are_distinct(self):
        lifecycle = MovementTrainingLifecycle()
        lifecycle.observe_control(10000, 20, 0, "actor", active_uav_count=0)
        self.assertEqual(lifecycle.data["first_actor_control"]["movement_step"], 10001)
        self.assertIsNone(lifecycle.data["first_actor_control_with_active_uav"])
        lifecycle.observe_control(10001, 20, 1, "actor", active_uav_count=2)
        self.assertEqual(lifecycle.data["first_actor_control_with_active_uav"]["movement_step"], 10002)

    def test_observers_preserve_real_training_and_clocks(self):
        plain = self.run_training()
        observed = self.run_training(record_movement_diagnostics=True, routing_cost_audit=True)
        for key in ("reward_log", "delivered_log", "energy_log", "td3_noise_log",
                    "routing_epsilon_log", "critic_updates", "actor_updates",
                    "channel_lifecycle_state"):
            if key == "channel_lifecycle_state":
                # The dedicated RNG tests compare nested arrays; here use the
                # exact observable trajectories and noise histories.
                continue
            self.assertEqual(plain[key], observed[key], key)
        clock = observed["movement_training_lifecycle"]
        self.assertEqual(clock["movement_environment_steps"], 6)
        self.assertEqual(clock["first_critic_update"]["completed_movement_steps"], 4)
        self.assertEqual(clock["first_actor_update"]["completed_movement_steps"], 5)
        self.assertEqual(clock["first_actor_control"]["movement_step"], 5)
        self.assertEqual(clock["behavior_source_counts"], {"random": 4, "actor": 2})

    def test_critic_only_global_phase_and_separate_behavior_threshold(self):
        result = self.run_training(
            movement_critic_action_encoding="sin_cos",
            movement_critic_start_steps=2, movement_actor_start_steps=5,
            movement_behavior_start_steps=4,
        )
        clock = result["movement_training_lifecycle"]
        self.assertEqual(clock["critic_updates"], 5)
        self.assertEqual(clock["actor_updates"], 1)
        self.assertEqual(clock["target_critic_updates"], 2)
        self.assertEqual(clock["target_actor_updates"], 1)
        self.assertEqual(clock["first_critic_update"]["completed_movement_steps"], 2)
        self.assertEqual(clock["first_actor_update"]["completed_movement_steps"], 5)
        self.assertEqual(clock["first_actor_control"]["movement_step"], 5)

    def test_full_resume_through_critic_only_phase_matches_uninterrupted(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            options = dict(
                total_episodes=2, episode_seconds=3, batch_size=2,
                movement_critic_action_encoding="sin_cos",
                movement_critic_start_steps=2, movement_actor_start_steps=5,
                movement_behavior_start_steps=5,
                enable_model_checkpoints=True, enable_full_resume=True,
                model_checkpoint_every=1, full_resume_every=1,
                checkpoint_root=str(path / "checkpoints"),
                record_movement_diagnostics=True, routing_cost_audit=True,
            )
            full = self.run_training(**options)
            resume_options = dict(options, checkpoint_root=str(path / "resumed_checkpoints"))
            resumed = self.run_training(
                **resume_options, resume_dir=str(path / "checkpoints" / "full" / "ep_0001")
            )
            for key in ("reward_log", "delivered_log", "energy_log", "td3_noise_log",
                        "routing_epsilon_log", "critic_updates", "actor_updates",
                        "movement_training_lifecycle"):
                self.assertEqual(full[key], resumed[key], key)
            self.assertEqual(
                full["routing_cost_audit_summaries"][-1],
                resumed["routing_cost_audit_summaries"][-1],
            )

    def test_evaluation_observations_do_not_create_training_history(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint_root = str(Path(directory) / "checkpoints")
            self.run_training(
                total_episodes=1, episode_seconds=2, warmup_joint_transitions=0,
                movement_critic_action_encoding="sin_cos",
                enable_model_checkpoints=True, checkpoint_root=checkpoint_root,
            )
            evaluation_directory = str(Path(directory) / "evaluation")
            config = TrainingConfig(
                total_episodes=1, episode_seconds=2, batch_size=2, mode="custom",
                warmup_joint_transitions=0,
                movement_critic_action_encoding="sin_cos",
                run_directory=evaluation_directory, record_movement_diagnostics=True,
                routing_cost_audit=True, random_seed=20260817,
                enable_model_checkpoints=False, enable_full_resume=False,
                enable_plots=False, enable_csv=False,
            )
            with contextlib.redirect_stdout(io.StringIO()):
                result = train(config, evaluation=True, checkpoint_dir=str(Path(checkpoint_root) / "models" / "ep_0001"))
            self.assertTrue(all(result["evaluation_invariants"].values()))
            self.assertTrue((Path(evaluation_directory) / "movement_diagnostics" / "ep_0001.json").is_file())
            self.assertFalse((Path(evaluation_directory) / "training_history.csv").exists())
            records = [json.loads(line) for line in
                       (Path(evaluation_directory) / "movement_diagnostics" / "ep_0001.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual({row["movement_step"] for row in records}, {1, 2})
            self.assertEqual(result["routing_cost_audit_summaries"][0]["operation"], "evaluation_without_training_cost_ledger")

    def test_actor_trains_during_random_behavior_and_resume_preserves_handover(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            options = dict(
                total_episodes=3, episode_seconds=3, batch_size=2,
                movement_critic_action_encoding="sin_cos",
                movement_critic_start_steps=2, movement_actor_start_steps=4,
                movement_behavior_start_steps=8,
                enable_model_checkpoints=True, enable_full_resume=True,
                model_checkpoint_every=1, full_resume_every=1,
                full_resume_keep_last=3,
                checkpoint_root=str(path / "checkpoints"),
                record_movement_diagnostics=True, routing_cost_audit=True,
            )
            full = self.run_training(**options)
            before_actor = torch.load(
                path / "checkpoints" / "full" / "ep_0001" / "training_state.pt",
                map_location="cpu", weights_only=False,
            )
            checkpoint = path / "checkpoints" / "full" / "ep_0002"
            while_random = torch.load(
                checkpoint / "training_state.pt", map_location="cpu", weights_only=False,
            )
            saved = while_random["training_state"]
            clock = saved["movement_training_lifecycle"]
            self.assertEqual(clock["behavior_source_counts"], {"random": 6})
            self.assertEqual(clock["first_actor_update"]["completed_movement_steps"], 5)
            self.assertIsNone(clock["first_actor_control"])
            self.assertEqual(clock["critic_updates"], 5)
            self.assertEqual(clock["actor_updates"], 1)
            self.assertEqual(clock["target_critic_updates"], 2)
            self.assertEqual(clock["target_actor_updates"], 1)
            self.assertEqual(saved["td3_post_warmup_transition"], 0)
            self.assertTrue(while_random["td3_optimizers"]["actor"]["state"])
            self.assertTrue(any(
                not torch.equal(value, while_random["networks"]["td3"]["actor"][key])
                for key, value in before_actor["networks"]["td3"]["actor"].items()
            ))
            resumed = self.run_training(
                **dict(options, checkpoint_root=str(path / "resumed_checkpoints")),
                resume_dir=str(checkpoint),
            )
            for key in ("reward_log", "delivered_log", "energy_log", "td3_noise_log",
                        "routing_epsilon_log", "critic_updates", "actor_updates",
                        "movement_training_lifecycle"):
                self.assertEqual(full[key], resumed[key], key)
            clock = resumed["movement_training_lifecycle"]
            self.assertEqual(clock["behavior_source_counts"], {"random": 8, "actor": 1})
            self.assertEqual(clock["first_actor_control"]["movement_step"], 9)
            self.assertEqual(clock["critic_updates"], 8)
            self.assertEqual(clock["actor_updates"], 3)
            self.assertEqual(clock["target_critic_updates"], 4)
            self.assertEqual(clock["target_actor_updates"], 3)


if __name__ == "__main__":
    unittest.main()
