"""Routing-agent factory for safe-DDQN, controlled DQN/DDQN, and random routing."""

from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn.functional as F

from DDQN import (
    DDQN,
    QNetwork,
    device,
    forwarding_or_forced_wait_mask,
    routing_action_mask_from_state,
)
from experiment_config import ROUTING_GAMMA, ROUTING_LEARNING_RATE, ROUTING_TAU
from rng_contract import NamedRNGStreams, build_torch_module


class ControlledDQN:
    """Standard masked DQN with no cost critic and no Double-DQN target."""

    routing_agent_kind = "dqn"

    def __init__(
        self,
        state_dim,
        action_dim,
        hidden_dim=128,
        gamma=ROUTING_GAMMA,
        tau=ROUTING_TAU,
        lr=ROUTING_LEARNING_RATE,
        rng_streams=None,
        master_seed=0,
        double_dqn=False,
    ):
        self.rng_streams = rng_streams or NamedRNGStreams(master_seed)
        self.exploration_rng = self.rng_streams.numpy("standard_dqn_exploration")
        self.q_network = build_torch_module(
            lambda: QNetwork(action_dim, state_dim, hidden_dim),
            self.rng_streams.master_seed,
            "standard_dqn_network_init",
            device,
        )
        self.target_q_network = copy.deepcopy(self.q_network)
        self.optimizer = torch.optim.Adam(self.q_network.parameters(), lr=lr)
        self.gamma = float(gamma)
        self.tau = float(tau)
        self.learning_rate = float(lr)
        self.action_dim = int(action_dim)
        self.double_dqn = bool(double_dqn)
        self.loss_log = []
        self.num_training = 0
        self.target_update_count = 0
        self.reward_optimizer_update_count = 0
        self.reward_target_update_count = 0

    def select_action(
        self,
        state,
        uav_id,
        mask=None,
        visited_nodes=None,
        epsilon=0.5,
        logits_noise_std=0.0,
        eta=None,
    ):
        del visited_nodes, eta
        state_tensor = torch.as_tensor(
            np.asarray(state).reshape(1, -1), dtype=torch.float32, device=device
        )
        with torch.no_grad():
            q_values = self.q_network(state_tensor).cpu().numpy().reshape(-1)
        effective = np.ones(self.action_dim, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
        legal = forwarding_or_forced_wait_mask(
            effective, uav_id, self.action_dim
        )
        if legal.shape != (self.action_dim,):
            raise ValueError("routing mask shape does not match controlled DQN actions")
        if not legal.any():
            raise ValueError("routing action mask has no legal action")
        if float(epsilon) > 0.0 and self.exploration_rng.random() < float(epsilon):
            return int(self.exploration_rng.choice(np.flatnonzero(legal)))
        masked_values = q_values.copy()
        masked_values[~legal] = -np.inf
        if float(logits_noise_std) > 0.0:
            noise = self.exploration_rng.normal(
                0.0, float(logits_noise_std), q_values.shape
            )
            masked_values[legal] += noise[legal]
        return int(np.argmax(masked_values))

    def _routing_action_mask(self, next_state):
        return routing_action_mask_from_state(next_state, self.action_dim)

    @torch.no_grad()
    def _standard_targets(
        self, next_state, reward, not_done, next_action_mask=None
    ):
        legal = (
            self._routing_action_mask(next_state)
            if next_action_mask is None
            else next_action_mask.to(next_state.device).bool()
        )
        target_values = self.target_q_network(next_state)
        if getattr(self, "double_dqn", False):
            online_values = self.q_network(next_state).masked_fill(
                ~legal, float("-inf")
            )
            next_actions = online_values.argmax(dim=1, keepdim=True)
            next_values = target_values.gather(1, next_actions).squeeze(1)
        else:
            next_values = target_values.masked_fill(
                ~legal, float("-inf")
            ).max(dim=1).values
        return reward.squeeze(1) + not_done.squeeze(1) * self.gamma * next_values

    def train(self, replay_buffer, batch_size=64):
        (
            state, action, next_state, reward, _cost, not_done,
            _action_mask, next_action_mask,
        ) = replay_buffer.sample_with_masks(batch_size)
        values = self.q_network(state).gather(1, action.unsqueeze(1)).squeeze(1)
        targets = self._standard_targets(
            next_state, reward, not_done, next_action_mask
        )
        loss = F.mse_loss(values, targets)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self.loss_log.append(float(loss.item()))
        self.num_training += 1
        self.reward_optimizer_update_count += 1

    def update_target(self):
        for parameter, target_parameter in zip(
            self.q_network.parameters(), self.target_q_network.parameters()
        ):
            target_parameter.data.copy_(
                self.tau * parameter.data
                + (1.0 - self.tau) * target_parameter.data
            )
        self.target_update_count += 1
        self.reward_target_update_count += 1


class ControlledDDQN(ControlledDQN):
    """Vanilla masked Double DQN without safe-DDQN cost machinery."""

    routing_agent_kind = "ddqn"

    def __init__(self, *args, **kwargs):
        if "double_dqn" in kwargs:
            raise TypeError("ControlledDDQN fixes double_dqn=True")
        super().__init__(*args, double_dqn=True, **kwargs)


class RandomRoutingController:
    """Seed-controlled uniform sampling over the current effective mask."""

    routing_agent_kind = "random"

    def __init__(self, gamma=ROUTING_GAMMA, rng=None):
        self.gamma = float(gamma)
        self.tau = None
        self.num_training = 0
        self.target_update_count = 0
        self.loss_log = []
        self.rng = rng or np.random.default_rng(0)

    def select_action(
        self,
        state,
        uav_id,
        mask=None,
        visited_nodes=None,
        epsilon=0.0,
        logits_noise_std=0.0,
        eta=None,
    ):
        del state, visited_nodes, epsilon, logits_noise_std, eta
        legal = forwarding_or_forced_wait_mask(
            np.asarray(mask, dtype=bool), uav_id
        )
        if legal.ndim != 1 or not legal.any():
            raise ValueError("random routing requires at least one legal action")
        return int(self.rng.choice(np.flatnonzero(legal)))

    def train(self, replay_buffer, batch_size=64):
        del replay_buffer, batch_size

    def update_target(self):
        return None


def create_routing_agent(
    method_spec, state_dim, action_dim, rng_streams=None, evaluation=False,
    training_config=None,
):
    master_seed = getattr(rng_streams, "master_seed", 0)
    if method_spec.routing == "safe_ddqn":
        extra = {}
        if getattr(training_config, "delay_constraint_mode", "legacy") == "episode_rate_global":
            extra = dict(
                gamma=1.0, delay_constraint_mode="episode_rate_global",
                episode_rate_K_route=training_config.episode_rate_K_route,
                episode_rate_count_scale=training_config.episode_rate_count_scale,
                episode_rate_coefficient_scale=training_config.episode_rate_coefficient_scale,
                lambda_cost=training_config.episode_rate_initial_lambda,
                eta_c=training_config.episode_rate_eta_route,
            )
        return DDQN(
            state_dim, action_dim, rng_streams=rng_streams, master_seed=master_seed,
            **extra,
        )
    if method_spec.routing == "dqn":
        return ControlledDQN(
            state_dim, action_dim, rng_streams=rng_streams, master_seed=master_seed
        )
    if method_spec.routing == "ddqn":
        return ControlledDDQN(
            state_dim, action_dim, rng_streams=rng_streams, master_seed=master_seed
        )
    if method_spec.routing == "random":
        stream = "evaluation_random_routing" if evaluation else "random_routing"
        rng = (
            rng_streams.numpy(stream)
            if rng_streams is not None
            else np.random.default_rng(0)
        )
        return RandomRoutingController(rng=rng)
    raise ValueError(f"unsupported routing policy: {method_spec.routing}")
