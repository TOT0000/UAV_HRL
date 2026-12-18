from copy import deepcopy
from types import SimpleNamespace
import unittest

from movement_ablation import (
    MOVEMENT_START_FIELDS,
    movement_ablation_provenance,
    movement_training_contract_metadata,
    resolve_movement_ablation_options,
    resolve_movement_training_timing,
)
from run_experiment import (
    _movement_cli_overrides,
    _restore_resume_movement_settings,
    build_parser,
)
from paper_evaluation import _evaluation_config
from td3 import TD3
from training_checkpoint import (
    _movement_training_payload,
    _restore_movement_training_payload,
    _validate_formal_config,
    _validate_movement_action_contract,
)


class MovementAblationContractTest(unittest.TestCase):
    def test_presets_cross_encoding_and_critic_start_without_behavior_shift(self):
        for preset, encoding, critic_start in (
            ("A", "raw_heading", 10000), ("B", "sin_cos", 10000),
            ("C", "raw_heading", 2000), ("D", "sin_cos", 2000),
        ):
            with self.subTest(preset=preset):
                resolved = resolve_movement_ablation_options(preset)
                contract = movement_training_contract_metadata(resolved)
                self.assertEqual(contract["movement_critic_action_encoding"], encoding)
                self.assertEqual(contract["movement_critic_start_steps"], critic_start)
                self.assertEqual(contract["movement_actor_start_steps"], 10000)
                self.assertEqual(contract["movement_behavior_start_steps"], 10000)
                self.assertEqual(contract["movement_critic_action_input_dim"], 64 if encoding == "sin_cos" else 48)

    def test_legacy_none_starts_fall_back_to_actual_warmup(self):
        config = {"warmup_joint_transitions": 7, **dict.fromkeys(MOVEMENT_START_FIELDS)}
        self.assertEqual(resolve_movement_training_timing(config), dict.fromkeys(MOVEMENT_START_FIELDS, 7))
        self.assertIsNone(config["movement_critic_start_steps"])
        with self.assertRaises(ValueError):
            resolve_movement_training_timing({"movement_critic_start_steps": 1.5})

    def test_e_delays_only_behavior_and_preserves_its_resume_contract(self):
        parser = build_parser()
        args = parser.parse_args(["td3_dinkelbach", "--movement-ablation", "E"])
        resolved = _movement_cli_overrides(args)
        baseline = resolve_movement_ablation_options("D")
        self.assertEqual(
            {key for key in resolved if resolved[key] != baseline[key]},
            {"movement_behavior_start_steps"},
        )
        self.assertEqual(resolved["movement_behavior_start_steps"], 20000)
        provenance = movement_ablation_provenance("E", resolved)
        self.assertTrue(provenance["formal_ablation"])
        self.assertFalse(provenance["preset_overridden"])
        self.assertEqual(provenance["resolved"]["movement_critic_action_input_dim"], 64)
        saved = {"training_config": resolved}
        restored = _restore_resume_movement_settings(
            saved, parser.parse_args(["resume", "example", "--movement-ablation", "E"])
        )
        self.assertEqual(restored, resolved)
        with self.assertRaisesRegex(RuntimeError, "conflicts"):
            _restore_resume_movement_settings(
                saved, parser.parse_args(["resume", "example", "--movement-ablation", "D"])
            )

    def test_smoke_keeps_preset_and_marks_explicit_shortened_override(self):
        parser = build_parser()
        args = parser.parse_args(["td3_dinkelbach", "--smoke", "--movement-ablation", "D"])
        config = {"warmup_joint_transitions": 0, **_movement_cli_overrides(args)}
        self.assertEqual(resolve_movement_training_timing(config)["movement_critic_start_steps"], 2000)
        self.assertFalse(movement_ablation_provenance("D", config, smoke=True)["formal_ablation"])
        args = parser.parse_args([
            "td3_dinkelbach", "--smoke", "--movement-ablation", "D",
            "--movement-critic-start-steps", "2", "--movement-actor-start-steps", "4",
            "--movement-behavior-start-steps", "4", "--record-movement-diagnostics",
            "--routing-cost-audit",
        ])
        config.update(_movement_cli_overrides(args))
        provenance = movement_ablation_provenance("D", config, smoke=True)
        self.assertTrue(provenance["preset_overridden"])
        self.assertTrue(args.record_movement_diagnostics)
        self.assertTrue(args.routing_cost_audit)

    def test_resume_legacy_raw_contract_is_restored_and_cannot_change(self):
        parser = build_parser()
        resolved = {"training_config": {"warmup_joint_transitions": 17}}
        saved = _restore_resume_movement_settings(resolved, parser.parse_args(["resume", "example"]))
        self.assertEqual(saved["movement_behavior_start_steps"], 17)
        self.assertEqual(saved["movement_critic_action_encoding"], "raw_heading")
        with self.assertRaisesRegex(RuntimeError, "conflicts"):
            _restore_resume_movement_settings(resolved, parser.parse_args([
                "resume", "example", "--movement-critic-action-encoding", "sin_cos",
            ]))

    def test_paper_and_roi_sweep_evaluation_keep_source_contract_with_runtime_warmup_zero(self):
        for preset, behavior_start in (("D", 10000), ("E", 20000)):
            with self.subTest(preset=preset):
                source = {"warmup_joint_transitions": 10000, **resolve_movement_ablation_options(preset)}
                config = _evaluation_config(1, 2, 17, source_training_config=source)
                self.assertEqual(config.warmup_joint_transitions, 0)
                self.assertEqual(config.movement_critic_action_encoding, "sin_cos")
                self.assertEqual(config.movement_critic_start_steps, 2000)
                self.assertEqual(config.movement_actor_start_steps, 10000)
                self.assertEqual(config.movement_behavior_start_steps, behavior_start)

    def test_old_checkpoint_formal_config_only_matches_raw_original_starts(self):
        actual = {"warmup_joint_transitions": 10000}
        expected = {**actual, **resolve_movement_ablation_options("A")}
        checked_fields = ("movement_critic_action_encoding", *MOVEMENT_START_FIELDS)
        _validate_formal_config(actual, expected, checked_fields)
        for preset in ("B", "C", "D", "E"):
            with self.subTest(preset=preset), self.assertRaises(RuntimeError):
                _validate_formal_config(actual, {**actual, **resolve_movement_ablation_options(preset)}, checked_fields)

    def test_old_model_encoding_is_raw_and_schema_mismatch_fails_preload(self):
        old = {"joint_action_dim": 48}
        _validate_movement_action_contract(old, SimpleNamespace(action_dim=48, critic_action_encoding="raw_heading"))
        with self.assertRaisesRegex(RuntimeError, "encoding is incompatible"):
            _validate_movement_action_contract(old, SimpleNamespace(action_dim=48, critic_action_encoding="sin_cos"))
        corrupted = {**old, "movement_critic_action_input_dim": 64}
        with self.assertRaisesRegex(RuntimeError, "contract is incompatible"):
            _validate_movement_action_contract(corrupted)

    def test_target_counters_restore_independently_and_legacy_defaults_match(self):
        original = TD3(4, 3, 1.0, critic_action_encoding="sin_cos")
        original.num_critic_update_iteration = 10
        original.num_actor_update_iteration = 2
        original.num_training = 10
        original.num_target_critic_update_iteration = 5
        original.num_target_actor_update_iteration = 2
        payload = _movement_training_payload(original)
        resumed = TD3(4, 3, 1.0, critic_action_encoding="sin_cos")
        _restore_movement_training_payload(resumed, payload)
        self.assertEqual(resumed.num_target_critic_update_iteration, 5)
        self.assertEqual(resumed.num_target_actor_update_iteration, 2)
        raw = TD3(4, 3, 1.0)
        raw.num_critic_update_iteration = 10
        raw.num_actor_update_iteration = 2
        raw.num_training = 10
        legacy = deepcopy(_movement_training_payload(raw))
        legacy["td3_counters"].pop("target_critic_updates")
        legacy["td3_counters"].pop("target_actor_updates")
        legacy["td3_hyperparameters"].pop("critic_action_encoding")
        _restore_movement_training_payload(raw, legacy)
        self.assertEqual(raw.num_target_critic_update_iteration, 2)
        self.assertEqual(raw.num_target_actor_update_iteration, 2)
        with self.assertRaisesRegex(RuntimeError, "encoding is incompatible"):
            _restore_movement_training_payload(resumed, legacy)


if __name__ == "__main__":
    unittest.main()
