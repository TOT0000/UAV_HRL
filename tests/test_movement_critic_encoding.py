import math
import tempfile
import unittest
from unittest import mock

import torch
from torch import nn
from torch.nn import functional as F

import td3 as td3_module
from centralized_movement import project_joint_action
from movement_action_encoding import (
    critic_action_encoding_metadata,
    critic_action_input_dim,
    encode_critic_action,
    probe_heading_seam,
)
from td3 import Critic, TD3


class LegacyRawCritic(nn.Module):
    """Frozen pre-encoding architecture for the raw baseline contract."""

    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.l1 = nn.Linear(state_dim + action_dim, 256)
        self.l2 = nn.Linear(256, 256)
        self.l3 = nn.Linear(256, 256)
        self.l4 = nn.Linear(256, 256)
        self.l5 = nn.Linear(256, 1)

    def forward(self, state, action):
        value = torch.cat([state, action], 1)
        for layer in (self.l1, self.l2, self.l3, self.l4):
            value = F.relu(layer(value))
        return self.l5(value)


class FixedReplay:
    def __init__(self):
        self.state = torch.linspace(-0.4, 0.7, 24).reshape(4, 6)
        self.action = torch.linspace(-0.8, 0.8, 192).reshape(4, 48)
        self.current_mask = torch.ones((4, 16), dtype=torch.bool)
        self.current_mask[:, 2] = False
        self.next_mask = self.current_mask.clone()
        self.next_mask[:, 3] = False
        self.action = project_joint_action(
            self.action, movement_mask=self.current_mask
        )

    def sample(self, **kwargs):
        return (
            self.state.clone(),
            self.action.clone(),
            self.state.clone() + 0.1,
            torch.tensor([[1.0], [-0.4], [0.8], [0.2]]),
            torch.tensor([[1.0], [1.0], [1.0], [0.0]]),
            self.current_mask.clone(),
            self.next_mask.clone(),
        )


def weights(module):
    return {key: value.detach().clone() for key, value in module.state_dict().items()}


class MovementCriticEncodingTest(unittest.TestCase):
    def setUp(self):
        self.device_patch = mock.patch.object(td3_module, "device", "cpu")
        self.device_patch.start()
        self.addCleanup(self.device_patch.stop)

    def test_raw_initialization_forward_and_gradients_match_legacy_exactly(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(71)
            old = LegacyRawCritic(6, 48)
            torch.manual_seed(71)
            new = Critic(6, 48, "raw_heading")
        for key, expected in old.state_dict().items():
            self.assertTrue(torch.equal(expected, new.state_dict()[key]), key)
        state = torch.linspace(-0.4, 0.7, 24).reshape(4, 6)
        old_action = torch.linspace(-0.8, 0.8, 192).reshape(4, 48).requires_grad_()
        new_action = old_action.detach().clone().requires_grad_()
        old_q, new_q = old(state, old_action), new(state, new_action)
        self.assertTrue(torch.equal(old_q, new_q))
        old_q.sum().backward()
        new_q.sum().backward()
        self.assertTrue(torch.equal(old_action.grad, new_action.grad))
        self.assertIs(encode_critic_action(new_action, "raw_heading"), new_action)

    def test_default_and_explicit_raw_update_identically(self):
        default = TD3(6, 48, 1.0, master_seed=14)
        explicit = TD3(6, 48, 1.0, master_seed=14, critic_action_encoding="raw_heading")
        replay = FixedReplay()
        for _ in range(3):
            left = default.update_joint(replay, current_lambda=0.1)
            right = explicit.update_joint(replay, current_lambda=0.1)
            self.assertEqual(left, right)
        for name in (
            "actor", "actor_target", "critic_1", "critic_1_target",
            "critic_2", "critic_2_target",
        ):
            for key, value in getattr(default, name).state_dict().items():
                self.assertTrue(torch.equal(value, getattr(explicit, name).state_dict()[key]))

    def test_periodic_features_metadata_shape_and_differentiability(self):
        self.assertEqual(critic_action_input_dim(48, "raw_heading"), 48)
        self.assertEqual(critic_action_input_dim(48, "sin_cos"), 64)
        # Legacy non-movement TD3 callers retain their raw action dimensions.
        self.assertEqual(critic_action_input_dim(2, "raw_heading"), 2)
        self.assertEqual(
            critic_action_encoding_metadata(48, "sin_cos")["movement_critic_action_input_dim"], 64
        )
        action = torch.tensor([[0.3, 0.2, -0.4]], dtype=torch.float64, requires_grad=True)
        encoded = encode_critic_action(action, "sin_cos")
        expected = torch.tensor([[0.3, math.sin(0.2 * math.pi), math.cos(0.2 * math.pi), -0.4]], dtype=torch.float64)
        torch.testing.assert_close(encoded, expected)
        encoded.sum().backward()
        expected_heading_gradient = math.pi * (math.cos(0.2 * math.pi) - math.sin(0.2 * math.pi))
        torch.testing.assert_close(
            action.grad, torch.tensor([[1.0, expected_heading_gradient, 1.0]], dtype=torch.float64)
        )
        with self.assertRaisesRegex(ValueError, "blocks"):
            critic_action_input_dim(2, "sin_cos")
        with self.assertRaisesRegex(ValueError, "raw_heading.*sin_cos"):
            critic_action_input_dim(48, "unknown")

    def test_q_is_periodic_and_legacy_weights_reject_other_encoding(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(19)
            critic = Critic(6, 48, "sin_cos").double()
        state = torch.linspace(-0.4, 0.7, 24, dtype=torch.float64).reshape(4, 6)
        action = torch.linspace(-0.7, 0.6, 192, dtype=torch.float64).reshape(4, 48)
        period_shift = action.clone()
        period_shift[:, 1::3] += 2.0
        torch.testing.assert_close(critic(state, action), critic(state, period_shift), atol=1e-12, rtol=0.0)
        with self.assertRaisesRegex(RuntimeError, "raw_heading and sin_cos.*not interchangeable"):
            critic.load_state_dict(Critic(6, 48).state_dict())
        with self.assertRaisesRegex(RuntimeError, "raw_heading and sin_cos.*not interchangeable"):
            Critic(6, 48).load_state_dict(critic.state_dict())

    def test_legacy_folder_rejects_encoding_before_changing_actor(self):
        raw = TD3(6, 48, 1.0, master_seed=18)
        periodic = TD3(6, 48, 1.0, master_seed=19, critic_action_encoding="sin_cos")
        before = weights(periodic.actor)
        with tempfile.TemporaryDirectory() as folder:
            raw.save(folder)
            with self.assertRaisesRegex(RuntimeError, "not interchangeable"):
                periodic.load(folder)
        for key, value in before.items():
            self.assertTrue(torch.equal(value, periodic.actor.state_dict()[key]))

    def test_replay_target_and_actor_paths_all_use_encoded_features(self):
        model = TD3(6, 48, 1.0, master_seed=23, policy_delay=1, critic_action_encoding="sin_cos")
        calls = {name: [] for name in ("critic_1", "critic_2", "critic_1_target", "critic_2_target")}
        hooks = []
        for name in calls:
            hooks.append(getattr(model, name).l1.register_forward_pre_hook(
                lambda module, args, key=name: calls[key].append(args[0].detach().clone())
            ))
        replay = FixedReplay()
        try:
            self.assertTrue(model.update_joint(replay, current_lambda=0.0))
        finally:
            for hook in hooks:
                hook.remove()
        update = model.last_joint_update
        for name, index, raw_action in (
            ("critic_1", 0, replay.action),
            ("critic_2", 0, replay.action),
            ("critic_1_target", 0, update["target_smoothed_action"]),
            ("critic_2_target", 0, update["target_smoothed_action"]),
            ("critic_1", 1, update["actor_action"]),
        ):
            self.assertEqual(calls[name][index].shape, (4, 70))
            torch.testing.assert_close(calls[name][index][:, 6:], encode_critic_action(raw_action, "sin_cos"))
        actor_gradient = sum(float(parameter.grad.abs().sum()) for parameter in model.actor.parameters() if parameter.grad is not None)
        self.assertGreater(actor_gradient, 0.0)

    def test_critic_only_updates_targets_on_cadence_and_freezes_actor(self):
        model = TD3(6, 48, 1.0, master_seed=31, policy_delay=2, tau=0.2, critic_action_encoding="sin_cos")
        before_actor, before_actor_target = weights(model.actor), weights(model.actor_target)
        before_critic, before_target = weights(model.critic_1), weights(model.critic_1_target)
        replay = FixedReplay()
        self.assertFalse(model.update_joint(replay, current_lambda=0.0, actor_enabled=False))
        for key, value in before_target.items():
            self.assertTrue(torch.equal(value, model.critic_1_target.state_dict()[key]))
        self.assertFalse(model.update_joint(replay, current_lambda=0.0, actor_enabled=False))
        self.assertTrue(any(not torch.equal(value, model.critic_1.state_dict()[key]) for key, value in before_critic.items()))
        for key, value in before_target.items():
            expected = value * 0.8 + model.critic_1.state_dict()[key] * 0.2
            torch.testing.assert_close(model.critic_1_target.state_dict()[key], expected)
        for key, value in before_actor.items():
            self.assertTrue(torch.equal(value, model.actor.state_dict()[key]))
        for key, value in before_actor_target.items():
            self.assertTrue(torch.equal(value, model.actor_target.state_dict()[key]))
        self.assertFalse(model.actor_optimizer.state)
        self.assertEqual(model.num_critic_update_iteration, 2)
        self.assertEqual(model.num_actor_update_iteration, 0)
        self.assertEqual(model.num_target_critic_update_iteration, 1)
        self.assertEqual(model.num_target_actor_update_iteration, 0)
        self.assertTrue(model.last_joint_update["target_critic_updated"])
        self.assertFalse(model.last_joint_update["target_actor_updated"])
        self.assertFalse(model.update_joint(replay, current_lambda=0.0, actor_enabled=True))
        self.assertTrue(model.update_joint(replay, current_lambda=0.0, actor_enabled=True))
        self.assertEqual(model.num_actor_update_iteration, 1)
        self.assertEqual(model.num_target_critic_update_iteration, 2)
        self.assertEqual(model.num_target_actor_update_iteration, 1)

    def test_legacy_objects_infer_missing_target_counters(self):
        model = TD3(6, 48, 1.0, master_seed=31, policy_delay=2)
        model.num_critic_update_iteration = 3
        model.num_actor_update_iteration = 1
        del model.num_target_critic_update_iteration
        del model.num_target_actor_update_iteration
        model.update_joint(FixedReplay(), current_lambda=0.0)
        self.assertEqual(model.num_target_critic_update_iteration, 2)
        self.assertEqual(model.num_target_actor_update_iteration, 2)

    def test_heading_probe_uses_equal_angle_changes_and_has_no_side_effects(self):
        class RawHeadingCritic(nn.Module):
            def forward(self, state, action):
                return action[:, 1:2]

        class PeriodicHeadingCritic(nn.Module):
            def forward(self, state, action):
                return encode_critic_action(action, "sin_cos")[:, 1:2]

        state = torch.zeros((2, 6))
        action = torch.zeros((2, 48), requires_grad=True)
        before_action = action.detach().clone()
        before_rng = torch.get_rng_state().clone()
        raw = probe_heading_seam(RawHeadingCritic(), state, action)
        periodic = probe_heading_seam(PeriodicHeadingCritic(), state, action)
        self.assertAlmostEqual(raw["angular_gap_radians"], math.pi * 0.002)
        self.assertAlmostEqual(raw["seam_mean_abs_q_gap"], 1.998, places=6)
        self.assertAlmostEqual(raw["interior_mean_abs_q_gap"], 0.002, places=6)
        self.assertAlmostEqual(periodic["seam_mean_abs_q_gap"], periodic["interior_mean_abs_q_gap"], places=6)
        self.assertTrue(torch.equal(action.detach(), before_action))
        self.assertTrue(torch.equal(torch.get_rng_state(), before_rng))
        self.assertIsNone(action.grad)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
