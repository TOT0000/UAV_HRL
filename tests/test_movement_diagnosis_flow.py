"""Read-only integration checks against an available existing checkpoint."""
import contextlib
import gzip
import io
import json
from pathlib import Path
import tempfile
import unittest

import torch

from HRL_task_aware import TrainingConfig, train
from experiment_config import MethodSpec
from movement_diagnosis_runner import _config, run_job
from run_movement_diagnosis import DEFAULT_RUNS, _reference
from scenario_manifest import generate_manifest


class MovementDiagnosisFlowTest(unittest.TestCase):
    def test_diagnostic_controls_are_rejected_before_any_training(self):
        config = TrainingConfig(total_episodes=1, enable_model_checkpoints=False,
                                enable_full_resume=False, enable_csv=False, enable_plots=False)
        with self.assertRaisesRegex(ValueError, "evaluation-only"):
            train(config, diagnostic_controller=object())

    def test_identity_actor_controller_preserves_the_original_evaluation(self):
        run = DEFAULT_RUNS["A"]
        checkpoint = run / "checkpoints/models/ep_0200"
        if not (checkpoint / "models.pt").exists():
            self.skipTest("existing A ep200 checkpoint is unavailable; no fixture training is performed")
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            manifest = generate_manifest("validation", 20260817, 2, balanced_num_gt=True)
            manifest.save_atomic(output / "manifest.json")
            reference = _reference(run, checkpoint)
            job = dict(kind="policy", policy="actor", group="A", policy_id="A_ep0200",
                       checkpoint_episode=200, movement_checkpoint=str(checkpoint),
                       routing_checkpoint=str(checkpoint), run_directory=str(run),
                       reference=reference, manifest_path=str(output / "manifest.json"),
                       scenario_count=2, scenario_index=1, episode_seconds=6,
                       training_seed=20260817, candidate_seed=2026081704,
                       job_directory=str(output / "controlled"))
            source = json.loads((run / "resolved_config.json").read_text(encoding="utf-8"))
            config = _config(job, source["training_config"])
            original_steps, original_episodes = [], []
            with contextlib.redirect_stdout(io.StringIO()):
                original = train(config, scenario_manifest=manifest, method_spec=MethodSpec(),
                                 evaluation=True, checkpoint_dir=str(checkpoint),
                                 evaluation_episode_indices=(1,), mutual_next_hop_guard=True,
                                 reward_step_record_sink=original_steps.append,
                                 episode_observer=original_episodes.append)
            controlled = run_job(job)
            for name, expected in (
                ("episode_B_mbit", original_episodes[0]["total_all_useful_bits"] / 1e6),
                ("episode_energy_j", original_episodes[0]["total_mobility_energy_j"]),
                ("dvp", original_episodes[0]["system_violation_probability"]),
            ):
                self.assertEqual(controlled[name], expected, name)
            with gzip.open(output / "controlled/reward_steps.jsonl.gz", "rt", encoding="utf-8") as handle:
                actual_steps = [json.loads(line) for line in handle]
            self.assertEqual([row["final_training_reward"] for row in original_steps],
                             [row["reward_actual"] for row in actual_steps])
            self.assertTrue(all(original["evaluation_invariants"].values()))
            self.assertTrue(all(controlled["evaluation_invariants"].values()))


if __name__ == "__main__":
    unittest.main()
