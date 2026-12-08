import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from observation_strategy import MOVEMENT_TASK_ASSIGNMENT_INDICES
from evaluation_selection import resolve_training_run_checkpoint
from experiment_paths import read_run_status
from run_experiment import main
from scenario_manifest import ScenarioManifest, manifest_prefix
from Simulator import Simulator


class SimpleRunnerLifecycleIntegrationTest(unittest.TestCase):
    def test_pure_random_basic_evaluate_uses_no_checkpoint_path(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "results"
            self.assertEqual(
                main(
                    [
                        "kkm_random_action_random_routing",
                        "--smoke",
                        "--roi-count",
                        "2",
                        "--seed",
                        "20260817",
                        "--output-root",
                        str(output),
                    ]
                ),
                0,
            )
            run_dir = next(
                (output / "kkm_random_action_random_routing").iterdir()
            )
            resolved = json.loads(
                (run_dir / "resolved_config.json").read_text(encoding="utf-8")
            )
            self.assertEqual(
                resolved["movement_hyperparameters"]["state_dim"], 619
            )
            self.assertFalse((run_dir / "checkpoints" / "models").exists())

            with mock.patch(
                "run_experiment.inspect_model_checkpoint",
                side_effect=AssertionError("must not inspect a checkpoint"),
            ) as inspect_checkpoint, mock.patch(
                "HRL_task_aware.load_model_checkpoint",
                side_effect=AssertionError("must not load a checkpoint"),
            ) as load_checkpoint:
                self.assertEqual(main(["evaluate", str(run_dir), "--smoke"]), 0)
            inspect_checkpoint.assert_not_called()
            load_checkpoint.assert_not_called()

            evaluation_root = run_dir / "evaluation"
            self.assertFalse((evaluation_root / "ep_1500").exists())
            evaluation_dir = next((evaluation_root / "no_checkpoint").iterdir())
            metadata = json.loads(
                (evaluation_dir / "run_metadata.json").read_text(encoding="utf-8")
            )
            self.assertFalse(metadata["checkpoint_required"])
            self.assertEqual(metadata["source_run_directory"], str(run_dir))
            self.assertEqual(
                metadata["source_run_method_id"],
                "kkm_random_action_random_routing",
            )
            self.assertIsNone(metadata["checkpoint"])
            self.assertIsNone(metadata["checkpoint_path"])
            self.assertIsNone(metadata["checkpoint_episode"])
            self.assertIsNone(metadata["checkpoint_training_manifest_segment"])
            self.assertFalse(metadata["formal_evaluation"])
            self.assertEqual(
                metadata["evaluation_purpose"],
                "diagnostic_random_policy_baseline_evaluation",
            )
            self.assertIn("no neural checkpoint", metadata["no_checkpoint_reason"])

            with self.assertRaisesRegex(ValueError, "not applicable"):
                main(
                    [
                        "evaluate",
                        str(run_dir),
                        "--checkpoint-episode",
                        "1",
                        "--smoke",
                    ]
                )

    def test_partially_random_methods_still_require_checkpoints(self):
        from experiment_config import MethodSpec

        routing_learner = MethodSpec.parse("random_action")
        movement_learner = MethodSpec.parse("td3_dinkelbach_random_routing")
        self.assertFalse(routing_learner.learns_movement)
        self.assertTrue(routing_learner.learns_routing)
        self.assertTrue(movement_learner.learns_movement)
        self.assertFalse(movement_learner.learns_routing)
        for method in (routing_learner, movement_learner):
            self.assertTrue(method.learns_movement or method.learns_routing)

    def test_safe_ddqn_training_diagnostics_use_formal_warmups_and_resume(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "results"
            command = [
                "td3_dinkelbach",
                "--episodes", "1",
                "--episode-seconds", "2",
                "--checkpoint-interval", "1",
                "--roi-count", "8",
                "--seed", "20260817",
                "--output-root", str(output),
                "--routing-training-diagnostics",
            ]
            with mock.patch("HRL_task_aware.ROUTING_REPLAY_CAPACITY", 3):
                self.assertEqual(main(command), 0)
            run_dir = next((output / "td3_dinkelbach").iterdir())
            path = run_dir / "routing_training_diagnostics.jsonl"
            reassignment_path = run_dir / "task_reassignment_events.jsonl"
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rows), 1)
            row = rows[0]
            self.assertEqual(row["decision_count"], 128)
            self.assertEqual(row["slot_global_reward"]["count"], 8)
            self.assertEqual(row["routing_replay_transitions_added"], 128)
            self.assertEqual(row["routing_replay_transition_count"], 3)
            self.assertEqual(row["routing_cost_replay_transition_count"], 3)
            self.assertGreater(row["routing_cost_replay_transitions_added"], 3)
            self.assertEqual(row["routing_warmup_transition_threshold"], 1000)
            self.assertEqual(row["td3_warmup_transition_threshold"], 10000)
            self.assertFalse(row["routing_optimizer_warmup_complete"])
            self.assertFalse(row["td3_warmup_complete"])
            self.assertEqual(row["routing_reward_optimizer_updates"], 0)
            self.assertEqual(row["routing_cost_optimizer_updates"], 0)
            self.assertEqual(row["td3_actor_updates"], 0)
            self.assertEqual(row["td3_critic_updates"], 0)
            self.assertAlmostEqual(
                row["episode_global_routing_reward"] * 10_000.0,
                row["episode_complete_useful_bits"],
            )
            reassignment_rows = [
                json.loads(line)
                for line in reassignment_path.read_text(
                    encoding="utf-8"
                ).splitlines()
            ]
            self.assertTrue(reassignment_rows)
            self.assertEqual(
                {event["episode"] for event in reassignment_rows}, {1}
            )
            self.assertEqual(
                reassignment_rows[0]["performance_windows"]["status"],
                "insufficient_history",
            )

            with mock.patch("HRL_task_aware.ROUTING_REPLAY_CAPACITY", 3):
                self.assertEqual(
                    main(["resume", str(run_dir), "--target-episodes", "2"]), 0
                )
            resumed = [
                json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual([row["episode"] for row in resumed], [1, 2])
            self.assertEqual(
                [row["routing_replay_transitions_added"] for row in resumed],
                [128, 128],
            )
            self.assertEqual(
                [row["routing_replay_transition_count"] for row in resumed],
                [3, 3],
            )
            for resumed_row in resumed:
                self.assertEqual(
                    resumed_row["routing_cost_replay_transition_count"], 3
                )
                self.assertGreater(
                    resumed_row["routing_cost_replay_transitions_added"], 3
                )
            reassignment_rows = [
                json.loads(line)
                for line in reassignment_path.read_text(
                    encoding="utf-8"
                ).splitlines()
            ]
            self.assertEqual(
                {event["episode"] for event in reassignment_rows}, {1, 2}
            )
            self.assertEqual(
                len(
                    {
                        (event["episode"], event["assignment_invocation"])
                        for event in reassignment_rows
                    }
                ),
                len(reassignment_rows),
            )

    def test_pre_trigger_field_run_restores_sustained_mode_on_resume(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "results"
            self.assertEqual(
                main(
                    [
                        "td3_ratio",
                        "--episodes",
                        "1",
                        "--episode-seconds",
                        "1",
                        "--checkpoint-interval",
                        "1",
                        "--roi-count",
                        "2",
                        "--seed",
                        "20260817",
                        "--output-root",
                        str(output),
                        "--task-reassignment-trigger-mode",
                        "sustained_com_outage",
                    ]
                ),
                0,
            )
            run_dir = next((output / "td3_ratio").iterdir())
            resolved_path = run_dir / "resolved_config.json"
            resolved = json.loads(resolved_path.read_text(encoding="utf-8"))
            resolved.pop("task_reassignment_trigger_mode")
            resolved["training_config"].pop(
                "task_reassignment_trigger_mode"
            )
            resolved_path.write_text(
                json.dumps(resolved, indent=2) + "\n", encoding="utf-8"
            )

            self.assertEqual(
                main(["resume", str(run_dir), "--target-episodes", "2"]),
                0,
            )
            restored = json.loads(
                resolved_path.read_text(encoding="utf-8")
            )
            self.assertEqual(
                restored["task_reassignment_trigger_mode"],
                "sustained_com_outage",
            )
            self.assertEqual(
                restored["training_config"][
                    "task_reassignment_trigger_mode"
                ],
                "sustained_com_outage",
            )
            self.assertEqual(
                main(
                    [
                        "resume",
                        str(run_dir),
                        "--task-reassignment-trigger-mode",
                        "sustained_com_outage",
                    ]
                ),
                0,
            )
            with self.assertRaisesRegex(
                RuntimeError, "conflicts with the saved run"
            ):
                main(
                    [
                        "resume",
                        str(run_dir),
                        "--task-reassignment-trigger-mode",
                        "performance_degradation",
                    ]
                )

    def test_keyboard_interrupt_marks_new_and_resumed_run_interrupted(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "results"
            command = [
                "td3_ratio",
                "--episodes", "2",
                "--episode-seconds", "1",
                "--checkpoint-interval", "1",
                "--roi-count", "2",
                "--output-root", str(output),
            ]
            original_apply = Simulator.apply_scenario_entry
            calls = []

            def interrupt_second_episode(simulator, scenario_entry):
                calls.append(str(scenario_entry["scenario_id"]))
                if len(calls) == 2:
                    raise KeyboardInterrupt()
                return original_apply(simulator, scenario_entry)

            with mock.patch.object(
                Simulator,
                "apply_scenario_entry",
                new=interrupt_second_episode,
            ):
                with self.assertRaises(KeyboardInterrupt):
                    main(command)

            run_dir = next((output / "td3_ratio").iterdir())
            resolved_path = run_dir / "resolved_config.json"
            interrupted = json.loads(
                resolved_path.read_text(encoding="utf-8")
            )
            self.assertEqual(interrupted["status"], "INTERRUPTED")
            self.assertIn("interrupted_at", interrupted)
            self.assertNotIn("completed_at", interrupted)
            self.assertEqual(read_run_status(run_dir)["state"], "INTERRUPTED")
            self.assertEqual(
                [
                    transition["state"]
                    for transition in read_run_status(run_dir)["transitions"]
                ],
                ["PREPARING", "RUNNING", "INTERRUPTED"],
            )

            def interrupt_resume(_simulator, _scenario_entry):
                raise KeyboardInterrupt()

            with mock.patch.object(
                Simulator, "apply_scenario_entry", new=interrupt_resume
            ):
                with self.assertRaises(KeyboardInterrupt):
                    main(["resume", str(run_dir)])

            interrupted = json.loads(
                resolved_path.read_text(encoding="utf-8")
            )
            self.assertEqual(interrupted["status"], "INTERRUPTED")
            self.assertIn("interrupted_at", interrupted)
            self.assertNotIn("completed_at", interrupted)
            self.assertEqual(read_run_status(run_dir)["state"], "INTERRUPTED")
            self.assertEqual(
                [
                    transition["state"]
                    for transition in read_run_status(run_dir)["transitions"]
                ],
                [
                    "PREPARING",
                    "RUNNING",
                    "INTERRUPTED",
                    "RESUMING",
                    "RUNNING",
                    "INTERRUPTED",
                ],
            )

    def test_train_resume_and_evaluation_emit_no_task_role_diagnostics(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "results"
            self.assertEqual(main([
                "td3_ratio", "--episodes", "1", "--episode-seconds", "1",
                "--checkpoint-interval", "1", "--roi-count", "2",
                "--output-root", str(output),
            ]), 0)
            run_dir = next((output / "td3_ratio").iterdir())
            self.assertEqual(read_run_status(run_dir)["state"], "COMPLETED")
            metadata = json.loads((run_dir / "run_metadata.json").read_text(encoding="utf-8"))
            self.assertFalse((run_dir / "relay_diagnostics.json").exists())
            self.assertNotIn("relay_diagnostics_filename", metadata)

            self.assertEqual(main(["resume", str(run_dir), "--target-episodes", "2"]), 0)
            self.assertEqual(read_run_status(run_dir)["state"], "COMPLETED")
            self.assertFalse((run_dir / "relay_diagnostics.json").exists())

            self.assertEqual(main([
                "evaluate", str(run_dir), "--checkpoint-episode", "2", "--smoke",
            ]), 0)
            evaluation_dir = next((run_dir / "evaluation" / "ep_2").iterdir())
            evaluation_metadata = json.loads(
                (evaluation_dir / "run_metadata.json").read_text(encoding="utf-8")
            )
            self.assertFalse((evaluation_dir / "relay_diagnostics.json").exists())
            self.assertNotIn("relay_diagnostics_filename", evaluation_metadata)
    def test_explicit_horizon_extension_preserves_old_checkpoint_and_history(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "results"
            with mock.patch("run_experiment._git_short_sha", return_value="sha-A"):
                self.assertEqual(
                    main(
                        [
                            "td3_ratio",
                            "--episodes",
                            "1",
                            "--episode-seconds",
                            "1",
                            "--checkpoint-interval",
                            "1",
                            "--roi-count",
                            "2",
                            "--output-root",
                            str(output),
                        ]
                    ),
                    0,
                )
            run_dir = next((output / "td3_ratio").iterdir())
            original_manifest_path = run_dir / "scenario_manifest.json"
            original_manifest_bytes = original_manifest_path.read_bytes()
            original_manifest = ScenarioManifest.load(original_manifest_path)
            old_checkpoint = run_dir / "checkpoints" / "models" / "ep_0001"
            old_models_bytes = (old_checkpoint / "models.pt").read_bytes()
            old_metadata_bytes = (old_checkpoint / "metadata.json").read_bytes()
            history_before = [
                json.loads(line)
                for line in (run_dir / "training_history.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
                if line
            ]
            evaluation_marker = run_dir / "evaluation" / "existing.txt"
            evaluation_marker.parent.mkdir()
            evaluation_marker.write_text("preserve", encoding="utf-8")

            with mock.patch("run_experiment._git_short_sha", return_value="sha-B"):
                self.assertEqual(
                    main(["resume", str(run_dir), "--target-episodes", "3"]), 0
                )

            resolved = json.loads(
                (run_dir / "resolved_config.json").read_text(encoding="utf-8")
            )
            active_manifest = ScenarioManifest.load(
                run_dir / resolved["training_manifest_path"]
            )
            self.assertEqual(resolved["episodes"], 3)
            self.assertEqual(resolved["training_config"]["total_episodes"], 3)
            self.assertEqual(active_manifest.episode_count, 3)
            self.assertEqual(
                manifest_prefix(active_manifest, 1).content_hash,
                original_manifest.content_hash,
            )
            provenance = resolved["horizon_extension_provenance"]
            self.assertEqual(provenance["previous_total_episodes"], 1)
            self.assertEqual(provenance["target_total_episodes"], 3)
            self.assertEqual(provenance["preserved_prefix_length"], 1)
            self.assertEqual(provenance["extension_git_sha"], "sha-B")
            self.assertEqual(resolved["initial_training_git_sha"], "sha-A")
            self.assertEqual(resolved["latest_training_git_sha"], "sha-B")
            self.assertEqual(resolved["git_sha"], "sha-B")
            self.assertEqual(
                resolved["training_history_identity_manifest_hash"],
                original_manifest.content_hash,
            )
            self.assertEqual(
                resolved["training_history_manifest_hash"],
                resolved["training_history_identity_manifest_hash"],
            )
            self.assertIn(
                "not_active_manifest",
                resolved["training_history_manifest_hash_semantics"],
            )
            segments = resolved["training_manifest_segments"]
            self.assertEqual(
                [(item["episode_start"], item["episode_end"]) for item in segments],
                [(1, 1), (2, 3)],
            )
            self.assertEqual(segments[0]["manifest_hash"], original_manifest.content_hash)
            self.assertEqual(segments[1]["manifest_hash"], active_manifest.content_hash)
            self.assertEqual(
                segments[1]["parent_manifest_hash"], original_manifest.content_hash
            )
            self.assertEqual(original_manifest_path.read_bytes(), original_manifest_bytes)
            self.assertEqual((old_checkpoint / "models.pt").read_bytes(), old_models_bytes)
            self.assertEqual(
                (old_checkpoint / "metadata.json").read_bytes(), old_metadata_bytes
            )
            self.assertEqual(evaluation_marker.read_text(encoding="utf-8"), "preserve")
            self.assertTrue(
                (run_dir / "checkpoints" / "models" / "ep_0002").is_dir()
            )
            self.assertTrue(
                (run_dir / "checkpoints" / "models" / "ep_0003").is_dir()
            )
            self.assertTrue(
                (run_dir / "checkpoints" / "full" / "ep_0003").is_dir()
            )
            history_after = [
                json.loads(line)
                for line in (run_dir / "training_history.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
                if line
            ]
            self.assertEqual([row["episode"] for row in history_after], [1, 2, 3])
            self.assertEqual(history_after[0], history_before[0])
            self.assertEqual(
                {row["training_manifest_hash"] for row in history_after},
                {original_manifest.content_hash},
            )
            checkpoint_three_metadata = json.loads(
                (
                    run_dir
                    / "checkpoints"
                    / "full"
                    / "ep_0003"
                    / "metadata.json"
                ).read_text(encoding="utf-8")
            )
            self.assertEqual(
                checkpoint_three_metadata["experiment"]["latest_training_git_sha"],
                "sha-B",
            )
            self.assertEqual(
                checkpoint_three_metadata["training_provenance"]["training_git_sha"],
                "sha-B",
            )

            old_context = resolve_training_run_checkpoint(run_dir, 1)
            self.assertEqual(old_context["checkpoint_planned_total_episodes"], 1)
            self.assertEqual(old_context["current_training_run_total_episodes"], 3)
            self.assertTrue(old_context["horizon_extension_compatible"])
            self.assertEqual(
                old_context["allowed_horizon_differences"], ["total_episodes"]
            )
            self.assertTrue(old_context["manifest_prefix_compatible"])
            new_context = resolve_training_run_checkpoint(run_dir, 3)
            self.assertEqual(new_context["checkpoint_planned_total_episodes"], 3)
            self.assertFalse(new_context["horizon_extension_compatible"])
            self.assertEqual(new_context["allowed_horizon_differences"], [])

            self.assertEqual(
                main(
                    [
                        "evaluate",
                        str(run_dir),
                        "--checkpoint-episode",
                        "1",
                        "--smoke",
                    ]
                ),
                0,
            )
            evaluation_dir = next(
                (run_dir / "evaluation" / "ep_1").iterdir()
            )
            evaluation_metadata = json.loads(
                (evaluation_dir / "run_metadata.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(
                evaluation_metadata["checkpoint_planned_total_episodes"], 1
            )
            self.assertEqual(
                evaluation_metadata["current_training_run_total_episodes"], 3
            )
            self.assertTrue(
                evaluation_metadata["horizon_extension_compatible"]
            )
            self.assertTrue(evaluation_metadata["manifest_prefix_compatible"])

            with mock.patch("run_experiment._git_short_sha", return_value="sha-C"):
                self.assertEqual(
                    main(["resume", str(run_dir), "--target-episodes", "5"]), 0
                )
            repeated = json.loads(
                (run_dir / "resolved_config.json").read_text(encoding="utf-8")
            )
            self.assertEqual(repeated["initial_training_git_sha"], "sha-A")
            self.assertEqual(repeated["latest_training_git_sha"], "sha-C")
            self.assertEqual(repeated["git_sha"], "sha-C")
            repeated_run_metadata = json.loads(
                (run_dir / "run_metadata.json").read_text(encoding="utf-8")
            )
            self.assertEqual(
                repeated_run_metadata["initial_training_git_sha"], "sha-A"
            )
            self.assertEqual(
                repeated_run_metadata["latest_training_git_sha"], "sha-C"
            )
            self.assertEqual(repeated_run_metadata["git_sha"], "sha-C")
            self.assertEqual(
                [record["extension_git_sha"] for record in repeated["horizon_extension_history"]],
                ["sha-B", "sha-C"],
            )
            repeated_segments = repeated["training_manifest_segments"]
            self.assertEqual(
                [
                    (segment["episode_start"], segment["episode_end"])
                    for segment in repeated_segments
                ],
                [(1, 1), (2, 3), (4, 5)],
            )
            self.assertEqual(
                repeated_segments[2]["parent_manifest_hash"],
                repeated_segments[1]["manifest_hash"],
            )
            checkpoint_five_metadata = json.loads(
                (
                    run_dir
                    / "checkpoints"
                    / "full"
                    / "ep_0005"
                    / "metadata.json"
                ).read_text(encoding="utf-8")
            )
            self.assertEqual(
                checkpoint_five_metadata["experiment"]["initial_training_git_sha"],
                "sha-A",
            )
            self.assertEqual(
                checkpoint_five_metadata["experiment"]["latest_training_git_sha"],
                "sha-C",
            )
            self.assertEqual(
                [
                    record["extension_git_sha"]
                    for record in checkpoint_five_metadata["experiment"][
                        "horizon_extension_history"
                    ]
                ],
                ["sha-B", "sha-C"],
            )

            with self.assertRaisesRegex(ValueError, "planned training horizon"):
                main(["resume", str(run_dir), "--target-episodes", "5"])

    def test_masked_td3_exact_resume_preserves_true_projection_masks(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "results"
            command = [
                "td3_dinkelbach_wo_ta",
                "--episodes", "2",
                "--episode-seconds", "1",
                "--checkpoint-interval", "1",
                "--roi-count", "2",
                "--output-root", str(output),
            ]
            original_apply = Simulator.apply_scenario_entry
            calls = []

            def interrupt(simulator, scenario_entry):
                calls.append(str(scenario_entry["scenario_id"]))
                if len(calls) == 2:
                    raise RuntimeError("masked TD3 interruption")
                return original_apply(simulator, scenario_entry)

            with mock.patch.object(Simulator, "apply_scenario_entry", new=interrupt):
                with self.assertRaisesRegex(RuntimeError, "masked TD3 interruption"):
                    main(command)

            run_dir = next((output / "td3_dinkelbach_wo_ta").iterdir())
            first = run_dir / "checkpoints" / "full" / "ep_0001"
            with np.load(first / "joint_replay.npz", allow_pickle=False) as replay:
                self.assertEqual(replay["current_movement_mask"].shape, (1, 16))
                self.assertTrue(replay["movement_mask_valid"].all())
                first_current_mask = replay["current_movement_mask"].copy()
                np.testing.assert_array_equal(
                    replay["state"][:, list(MOVEMENT_TASK_ASSIGNMENT_INDICES)],
                    0.0,
                )

            self.assertEqual(main(["resume", str(run_dir)]), 0)
            final = run_dir / "checkpoints" / "full" / "ep_0002"
            with np.load(final / "joint_replay.npz", allow_pickle=False) as replay:
                self.assertEqual(replay["current_movement_mask"].shape, (2, 16))
                self.assertEqual(replay["next_movement_mask"].shape, (2, 16))
                self.assertTrue(replay["movement_mask_valid"].all())
                np.testing.assert_array_equal(
                    replay["current_movement_mask"][:1], first_current_mask
                )
                np.testing.assert_array_equal(
                    replay["state"][:, list(MOVEMENT_TASK_ASSIGNMENT_INDICES)],
                    0.0,
                )
            history = [
                json.loads(line)
                for line in (run_dir / "training_history.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
                if line
            ]
            self.assertEqual([row["episode"] for row in history], [1, 2])

    def test_td3_ratio_partial_resume_runs_remaining_episodes_exactly_once(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "results"
            command = [
                "td3_ratio",
                "--episodes",
                "3",
                "--episode-seconds",
                "2",
                "--checkpoint-interval",
                "1",
                "--roi-count",
                "2",
                "--output-root",
                str(output),
            ]
            original_apply = Simulator.apply_scenario_entry
            attempted_scenarios = []

            def interrupt_before_second_episode(simulator, scenario_entry):
                attempted_scenarios.append(str(scenario_entry["scenario_id"]))
                if len(attempted_scenarios) == 2:
                    raise RuntimeError("controlled interruption after episode 1")
                return original_apply(simulator, scenario_entry)

            with mock.patch.object(
                Simulator,
                "apply_scenario_entry",
                new=interrupt_before_second_episode,
            ):
                with self.assertRaisesRegex(
                    RuntimeError, "controlled interruption after episode 1"
                ):
                    main(command)

            run_dir = next((output / "td3_ratio").iterdir())
            manifest = json.loads(
                (run_dir / "scenario_manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(
                attempted_scenarios,
                [
                    manifest["episodes"][0]["scenario_id"],
                    manifest["episodes"][1]["scenario_id"],
                ],
            )
            ep1_checkpoint = run_dir / "checkpoints" / "full" / "ep_0001"
            self.assertTrue((ep1_checkpoint / "training_state.pt").is_file())
            ep1_payload = torch.load(
                ep1_checkpoint / "training_state.pt",
                map_location="cpu",
                weights_only=False,
            )
            ep1_state = ep1_payload["training_state"]
            ep1_constraint_state = ep1_payload["ddqn_state"][
                "constraint_state"
            ]
            self.assertEqual(ep1_state["next_episode_index"], 1)
            self.assertEqual(ep1_state["total_joint_transitions"], 2)
            self.assertEqual(ep1_state["global_routing_slot"], 8)
            self.assertEqual(len(ep1_state["routing_epsilon_log"]), 8)
            self.assertEqual(ep1_state["lambda_cost_used_log"], [0.0])
            self.assertEqual(len(ep1_state["lambda_cost_after_episode_log"]), 1)
            self.assertGreaterEqual(
                ep1_state["lambda_cost_after_episode_log"][0], 0.0
            )
            self.assertIn("fov_ema_state", ep1_state)
            self.assertEqual(ep1_state["td3_noise_log"], [])
            self.assertEqual(
                ep1_constraint_state["cost_multiplier_update_count"], 1
            )
            self.assertEqual(ep1_payload["replay_metadata"]["joint"]["size"], 2)
            with np.load(
                ep1_checkpoint / "joint_replay.npz", allow_pickle=False
            ) as ep1_replay:
                ep1_joint_replay = {
                    name: ep1_replay[name].copy() for name in ep1_replay.files
                }

            history_path = run_dir / "training_history.jsonl"
            history_before = [
                json.loads(line)
                for line in history_path.read_text(encoding="utf-8").splitlines()
                if line
            ]
            self.assertEqual([row["episode"] for row in history_before], [1])
            self.assertEqual(
                json.loads(
                    (run_dir / "resolved_config.json").read_text(encoding="utf-8")
                )["status"],
                "FAILED",
            )
            self.assertEqual(read_run_status(run_dir)["state"], "FAILED")

            resumed_scenarios = []

            def record_resumed_scenario(simulator, scenario_entry):
                resumed_scenarios.append(str(scenario_entry["scenario_id"]))
                return original_apply(simulator, scenario_entry)

            with mock.patch.object(
                Simulator,
                "apply_scenario_entry",
                new=record_resumed_scenario,
            ):
                self.assertEqual(main(["resume", str(run_dir)]), 0)

            self.assertEqual(
                resumed_scenarios,
                [
                    manifest["episodes"][1]["scenario_id"],
                    manifest["episodes"][2]["scenario_id"],
                ],
            )
            history = [
                json.loads(line)
                for line in history_path.read_text(encoding="utf-8").splitlines()
                if line
            ]
            self.assertEqual([row["episode"] for row in history], [1, 2, 3])
            self.assertEqual(history[0], history_before[0])
            self.assertTrue(
                all(row["dinkelbach_lambda_used"] is None for row in history)
            )
            self.assertTrue(
                all(
                    row["dinkelbach_lambda_after_episode"] is None
                    for row in history
                )
            )
            self.assertTrue(
                all(
                    row["dinkelbach_update_status"]
                    == "disabled_for_reward_mode"
                    for row in history
                )
            )

            final_checkpoint = run_dir / "checkpoints" / "full" / "ep_0003"
            final_payload = torch.load(
                final_checkpoint / "training_state.pt",
                map_location="cpu",
                weights_only=False,
            )
            final_state = final_payload["training_state"]
            self.assertEqual(final_state["next_episode_index"], 3)
            self.assertEqual(final_state["total_joint_transitions"], 6)
            self.assertEqual(final_state["global_routing_slot"], 24)
            self.assertEqual(final_state["ddqn_schedule_slot"], 24)
            self.assertEqual(final_state["td3_post_warmup_transition"], 0)
            self.assertEqual(len(final_state["routing_epsilon_log"]), 24)
            self.assertEqual(final_state["td3_noise_log"], [])
            self.assertEqual(len(final_state["lambda_cost_used_log"]), 3)
            self.assertEqual(len(final_state["lambda_cost_after_episode_log"]), 3)
            self.assertEqual(
                final_state["lambda_cost_used_log"][1],
                ep1_state["lambda_cost_after_episode_log"][0],
            )
            # Assigned FOV sources are immediately QoS eligible under the
            # current packet contract, so each resumed episode contributes a
            # valid constraint update instead of being skipped for lack of
            # full-coverage FOV packets.
            self.assertEqual(
                final_payload["ddqn_state"]["constraint_state"][
                    "cost_multiplier_update_count"
                ],
                3,
            )
            self.assertEqual(final_state["lambda_used_log"], [None, None, None])
            self.assertEqual(
                final_state["lambda_after_episode_log"], [None, None, None]
            )
            self.assertFalse(final_state["dinkelbach_active"])
            self.assertEqual(final_payload["replay_metadata"]["joint"]["size"], 6)
            self.assertEqual(final_payload["formal_config"]["total_episodes"], 3)

            with np.load(
                final_checkpoint / "joint_replay.npz", allow_pickle=False
            ) as replay:
                for name, values in ep1_joint_replay.items():
                    np.testing.assert_array_equal(replay[name][:2], values)
                not_done = replay["not_done"][:, 0]
                objectives = replay["ratio_objective_reward"][:, 0]
                delivered = replay["delivered_mbits"][:, 0]
                energy = replay["total_mobility_energy"][:, 0]
                constraint_reward = -(
                    replay["c9_penalty"][:, 0]
                    + replay["c10_penalty"][:, 0]
                    + replay["com_range_penalty"][:, 0]
                )
            np.testing.assert_array_equal(not_done, [1.0, 0.0] * 3)
            np.testing.assert_array_equal(objectives[::2], np.zeros(3))
            for episode_index, row in enumerate(history):
                start = episode_index * 2
                stop = start + 2
                expected_terminal_ratio = float(
                    delivered[start:stop].sum() * 1e6 / energy[start:stop].sum()
                )
                self.assertAlmostEqual(
                    float(objectives[stop - 1]),
                    expected_terminal_ratio,
                    places=6,
                )
                self.assertAlmostEqual(
                    float(
                        (objectives[start:stop] + constraint_reward[start:stop]).sum()
                    ),
                    row["reward"],
                    places=5,
                )

            metadata = json.loads(
                (run_dir / "run_metadata.json").read_text(encoding="utf-8")
            )
            self.assertEqual(Path(metadata["resume_checkpoint"]).name, "ep_0001")
            self.assertEqual(metadata["resume_episode"], 1)
            self.assertEqual(metadata["history_rows"], 3)
            self.assertEqual(metadata["dinkelbach_update_count"], 0)
            self.assertEqual(
                metadata["dinkelbach_state"],
                {"active": False, "update_count": 0},
            )
            self.assertIsNone(metadata["resume_reconciliation"])
            self.assertEqual(metadata["formal_config"]["total_episodes"], 3)
            self.assertEqual(metadata["training_config"]["total_episodes"], 3)

    def test_controlled_dqn_partial_resume_preserves_epsilon_and_target_counters(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "results"
            command = [
                "td3_dinkelbach_dqn",
                "--episodes", "3",
                "--episode-seconds", "1",
                "--checkpoint-interval", "1",
                "--roi-count", "2",
                "--output-root", str(output),
            ]
            original_apply = Simulator.apply_scenario_entry
            calls = []

            def interrupt(simulator, scenario_entry):
                calls.append(str(scenario_entry["scenario_id"]))
                if len(calls) == 2:
                    raise RuntimeError("controlled DQN interruption")
                return original_apply(simulator, scenario_entry)

            with mock.patch.object(
                Simulator, "apply_scenario_entry", new=interrupt
            ):
                with self.assertRaisesRegex(
                    RuntimeError, "controlled DQN interruption"
                ):
                    main(command)

            run_dir = next((output / "td3_dinkelbach_dqn").iterdir())
            ep1 = run_dir / "checkpoints" / "full" / "ep_0001"
            self.assertTrue(ep1.is_dir())
            payload1 = torch.load(
                ep1 / "training_state.pt", map_location="cpu", weights_only=False
            )
            routing1 = payload1["routing_agent_state"]
            self.assertEqual(routing1["kind"], "dqn")
            self.assertEqual(routing1["target_update_count"], 0)
            self.assertEqual(payload1["training_state"]["global_routing_slot"], 4)
            self.assertEqual(
                len(payload1["training_state"]["routing_epsilon_log"]), 4
            )

            resumed = []

            def record(simulator, scenario_entry):
                resumed.append(str(scenario_entry["scenario_id"]))
                return original_apply(simulator, scenario_entry)

            with mock.patch.object(
                Simulator, "apply_scenario_entry", new=record
            ):
                self.assertEqual(main(["resume", str(run_dir)]), 0)

            manifest = json.loads(
                (run_dir / "scenario_manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(
                resumed,
                [
                    manifest["episodes"][1]["scenario_id"],
                    manifest["episodes"][2]["scenario_id"],
                ],
            )
            final = run_dir / "checkpoints" / "full" / "ep_0003"
            payload3 = torch.load(
                final / "training_state.pt", map_location="cpu", weights_only=False
            )
            routing3 = payload3["routing_agent_state"]
            state3 = payload3["training_state"]
            self.assertEqual(routing3["kind"], "dqn")
            self.assertEqual(routing3["target_update_count"], 0)
            self.assertEqual(routing3["training_updates"], 0)
            self.assertEqual(state3["global_routing_slot"], 12)
            self.assertEqual(state3["ddqn_schedule_slot"], 12)
            self.assertEqual(len(state3["routing_epsilon_log"]), 12)
            self.assertEqual(state3["routing_epsilon_log"], [1.0] * 12)
            self.assertEqual(
                state3["routing_lifecycle_state"][
                    "routing_optimizer_update_count"
                ],
                0,
            )
            np.testing.assert_array_equal(
                state3["routing_epsilon_log"][:4],
                payload1["training_state"]["routing_epsilon_log"],
            )
            history = [
                json.loads(line)
                for line in (run_dir / "training_history.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
                if line
            ]
            self.assertEqual([row["episode"] for row in history], [1, 2, 3])
            metadata = json.loads(
                (run_dir / "run_metadata.json").read_text(encoding="utf-8")
            )
            self.assertEqual(metadata["routing_policy"], "dqn")
            self.assertEqual(Path(metadata["resume_checkpoint"]).name, "ep_0001")
            self.assertEqual(metadata["history_rows"], 3)
            self.assertEqual(metadata["training_config"]["total_episodes"], 3)

    def test_new_resume_and_collision_free_smoke_evaluations(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "results"
            self.assertEqual(
                main(
                    [
                        "ddpg_ratio",
                        "--episodes",
                        "1",
                        "--episode-seconds",
                        "1",
                        "--checkpoint-interval",
                        "1",
                        "--roi-count",
                        "2",
                        "--output-root",
                        str(output),
                    ]
                ),
                0,
            )
            runs = list((output / "ddpg_ratio").iterdir())
            self.assertEqual(len(runs), 1)
            run_dir = runs[0]
            history_before = (run_dir / "training_history.jsonl").read_text(
                encoding="utf-8"
            )
            self.assertEqual(len(history_before.splitlines()), 1)

            self.assertEqual(main(["resume", str(run_dir)]), 0)
            history_after = (run_dir / "training_history.jsonl").read_text(
                encoding="utf-8"
            )
            self.assertEqual(history_after, history_before)
            metadata = json.loads(
                (run_dir / "run_metadata.json").read_text(encoding="utf-8")
            )
            self.assertEqual(metadata["method"], "ddpg_ratio")
            self.assertEqual(metadata["agent"], "ddpg")
            self.assertEqual(metadata["reward_mode"], "ratio")
            self.assertEqual(metadata["history_rows"], 1)

            command = [
                "evaluate",
                str(run_dir),
                "--checkpoint-episode",
                "1",
                "--smoke",
            ]
            self.assertEqual(
                main(
                    command
                    + [
                        "--task-reassignment-trigger-mode",
                        "sustained_com_outage",
                    ]
                ),
                0,
            )
            self.assertEqual(
                main(
                    command
                    + [
                        "--task-reassignment-trigger-mode",
                        "performance_degradation",
                    ]
                ),
                0,
            )
            evaluations = list((run_dir / "evaluation" / "ep_1").iterdir())
            self.assertEqual(len(evaluations), 2)
            self.assertNotEqual(evaluations[0], evaluations[1])
            evaluation_modes = set()
            for evaluation in evaluations:
                self.assertTrue((evaluation / "per_episode.csv").is_file())
                self.assertTrue((evaluation / "per_episode.jsonl").is_file())
                self.assertTrue((evaluation / "run_metadata.json").is_file())
                self.assertEqual(len(list((evaluation / "plots").glob("*.png"))), 3)
                evaluation_metadata = json.loads(
                    (evaluation / "run_metadata.json").read_text(encoding="utf-8")
                )
                self.assertFalse(evaluation_metadata["formal_evaluation"])
                self.assertTrue(evaluation_metadata["smoke_evaluation"])
                evaluation_modes.add(
                    evaluation_metadata["task_reassignment_trigger_mode"]
                )
            self.assertEqual(
                evaluation_modes,
                {"sustained_com_outage", "performance_degradation"},
            )


if __name__ == "__main__":
    unittest.main()
