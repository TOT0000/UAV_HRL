# import gym
import os
import torch
import copy
import numpy as np
from torch import nn
import random
import torch.nn.functional as F

from llm_explorer import masked_routing_exploration_distribution
import collections
from torch.optim.lr_scheduler import StepLR
import matplotlib.pyplot as plt

from experiment_config import (
    SAFE_DDQN_ETA_C,
    SAFE_DDQN_INITIAL_LAMBDA_COST,
    SAFE_DDQN_QOS_TARGET_PROBABILITY,
    ROUTING_ACTION_FEATURE_GROUPS,
    ROUTING_GAMMA,
    ROUTING_LEARNING_RATE,
    ROUTING_TAU,
)
from rng_contract import NamedRNGStreams, build_torch_module
from episode_rate_global import ROUTING_RATE_CONTEXT_DIM, ROUTING_RATE_CONTEXT_SCHEMA

"""
Implementation of Double DQN for gym environments with discrete action space.
"""

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def forwarding_or_forced_wait_mask(mask, sender_id, action_dim=None):
    """Return legal forwarding actions, or the sender WAIT action as fallback.

    ``mask`` is the scheduler's authoritative effective mask.  The sender
    column remains the internal WAIT representation, but it is selectable only
    when no legal forwarding destination exists.
    """

    legal = np.asarray(mask, dtype=bool).copy()
    expected = int(action_dim if action_dim is not None else legal.size)
    sender = int(sender_id)
    if legal.shape != (expected,):
        raise ValueError(
            f"routing mask shape {legal.shape} does not match ({expected},)"
        )
    if not 0 <= sender < expected - 1:
        raise ValueError(f"routing sender id {sender} is outside the UAV range")
    legal[sender] = False
    if legal.any():
        return legal
    legal[sender] = True
    return legal


def _bellman_target(immediate_value, next_value, not_done, discount):
    return immediate_value + not_done * discount * next_value


def routing_action_mask_from_state(next_state, action_dim):
    """Extract effective masks and enforce forwarding-or-forced-WAIT policy."""

    num_uav = int(action_dim) - 1
    state_dim = next_state.shape[1]
    # The opt-in global-rate schema appends context after the complete legacy
    # routing observation; action features and authoritative masks stay put.
    canonical_dim = num_uav + 25 + len(ROUTING_ACTION_FEATURE_GROUPS) * int(action_dim)
    if state_dim == canonical_dim + ROUTING_RATE_CONTEXT_DIM:
        state_dim = canonical_dim
    if state_dim == 5 * num_uav + 20:
        mask_start = num_uav + 7
    elif state_dim == 6 * num_uav + 30:
        mask_start = num_uav + 8
    elif state_dim == (
        num_uav
        + 25
        + len(ROUTING_ACTION_FEATURE_GROUPS) * int(action_dim)
    ):
        mask_start = num_uav + 8
    else:
        raise ValueError(
            f"Unsupported routing state layout: state_dim={state_dim}, "
            f"action_dim={action_dim}"
        )
    effective = next_state[:, mask_start : mask_start + int(action_dim)].bool()
    sender_one_hot = next_state[:, :num_uav]
    senders = sender_one_hot.argmax(dim=1)
    if (sender_one_hot.gather(1, senders.unsqueeze(1)).squeeze(1) <= 0).any():
        raise ValueError("routing target state does not identify its sender")
    selection = effective.clone()
    rows = torch.arange(selection.shape[0], device=selection.device)
    selection[rows, senders] = False
    has_forward = selection.any(dim=1)
    if (~has_forward).any():
        selection[~has_forward] = False
        selection[rows[~has_forward], senders[~has_forward]] = True
    return selection


"""
The Q-Network has as input a state s and outputs the state-action values q(s,a_1), ..., q(s,a_n) for all n actions.
"""

def _verify_route_cost_unit():
    """VERIFICATION-ONLY (P7): UAV_VERIFY_ROUTE_COST_UNIT (Mbit per violation, = b-bar) scales lambda_cost."""
    return float(os.environ.get("UAV_VERIFY_ROUTE_COST_UNIT", "1.0"))


class QNetwork(nn.Module):
    def __init__(self, action_dim, state_dim, hidden_dim):
        super(QNetwork, self).__init__()

        self.fc_1 = nn.Linear(state_dim, hidden_dim)
        self.fc_2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc_3 = nn.Linear(hidden_dim, action_dim)

    def forward(self, inp):

        x1 = F.leaky_relu(self.fc_1(inp))
        x1 = F.leaky_relu(self.fc_2(x1))
        x1 = self.fc_3(x1)

        return x1


"""
If the observations are images we use CNNs.
"""
class QNetworkCNN(nn.Module):
    def __init__(self, action_dim):
        super(QNetworkCNN, self).__init__()

        self.conv_1 = nn.Conv2d(3, 32, kernel_size=8, stride=4)
        self.conv_2 = nn.Conv2d(32, 64, kernel_size=4, stride=3)
        self.conv_3 = nn.Conv2d(64, 64, kernel_size=3, stride=1)
        self.fc_1 = nn.Linear(8960, 512)
        self.fc_2 = nn.Linear(512, action_dim)

    def forward(self, inp):
        inp = inp.view((1, 3, 210, 160))
        x1 = F.relu(self.conv_1(inp))
        x1 = F.relu(self.conv_2(x1))
        x1 = F.relu(self.conv_3(x1))
        x1 = torch.flatten(x1, 1)
        x1 = F.leaky_relu(self.fc_1(x1))
        x1 = self.fc_2(x1)

        return x1


class DDQN:
    routing_agent_kind = "safe_ddqn"

    def __init__(
        self,
        state_dim,
        action_dim,
        hidden_dim=128,
        gamma=ROUTING_GAMMA,
        tau=ROUTING_TAU,
        lr=ROUTING_LEARNING_RATE,
        lambda_cost=SAFE_DDQN_INITIAL_LAMBDA_COST,
        eta_c=SAFE_DDQN_ETA_C,
        qos_target_probability=SAFE_DDQN_QOS_TARGET_PROBABILITY,
        rng_streams=None,
        master_seed=0,
        *,
        delay_constraint_mode="legacy",
        episode_rate_K_route=None,
        episode_rate_count_scale=100000.0,
        episode_rate_coefficient_scale=10000.0,
    ):
        if delay_constraint_mode not in {"legacy", "episode_rate_global"}:
            raise ValueError("unsupported Safe-DDQN delay constraint mode")
        self.delay_constraint_mode = delay_constraint_mode
        self.episode_rate_K_route = episode_rate_K_route
        self.episode_rate_count_scale = float(episode_rate_count_scale)
        self.episode_rate_coefficient_scale = float(episode_rate_coefficient_scale)
        if delay_constraint_mode == "episode_rate_global":
            canonical_dim = int(action_dim) - 1 + 25 + len(ROUTING_ACTION_FEATURE_GROUPS) * int(action_dim)
            if int(state_dim) != canonical_dim + ROUTING_RATE_CONTEXT_DIM or float(gamma) != 1.0:
                raise ValueError("episode_rate_global requires context-augmented routing state and gamma=1")
            if any(value is None or not np.isfinite(value) or value <= 0 for value in
                   (episode_rate_K_route, self.episode_rate_count_scale,
                    self.episode_rate_coefficient_scale)):
                raise ValueError("episode_rate_global routing K/context scales must be positive")
            self.episode_rate_K_route = float(episode_rate_K_route)
        self.rng_streams = rng_streams or NamedRNGStreams(master_seed)
        init_seed = self.rng_streams.master_seed
        self.exploration_rng = self.rng_streams.numpy("safe_ddqn_exploration")
        self.q_network = build_torch_module(
            lambda: QNetwork(action_dim, state_dim, hidden_dim),
            init_seed,
            "safe_ddqn_network_init",
            device,
        )
        self.target_q_network = copy.deepcopy(self.q_network)
        self.optimizer = torch.optim.Adam(self.q_network.parameters(), lr=lr)

        self.cost_network = build_torch_module(
            lambda: QNetwork(action_dim, state_dim, hidden_dim),
            init_seed,
            "safe_ddqn_cost_network_init",
            device,
        )
        self.target_cost_network = copy.deepcopy(self.cost_network)
        self.cost_optimizer = torch.optim.Adam(self.cost_network.parameters(), lr=lr)


        self.gamma = gamma
        self.tau = tau
        self.learning_rate = float(lr)
        self.action_dim = action_dim
        self.lambda_cost = float(lambda_cost)
        self.initial_lambda_cost = float(lambda_cost if delay_constraint_mode == "episode_rate_global" else SAFE_DDQN_INITIAL_LAMBDA_COST)
        self.eta_c = float(eta_c)
        self.qos_target_probability = float(qos_target_probability)
        if (
            not np.isfinite(self.lambda_cost)
            or self.lambda_cost < 0.0
            or not np.isfinite(self.eta_c)
            or self.eta_c < 0.0
            or (self.eta_c == 0.0 and self.delay_constraint_mode == "legacy")
            or not np.isfinite(self.qos_target_probability)
            or not 0.0 <= self.qos_target_probability <= 1.0
        ):
            raise ValueError("safe-DDQN constraint parameters are invalid")
        self.cost_multiplier_update_count = 0
        self.last_episode_violation_count = None
        self.last_episode_eligible_packet_count = None
        self.last_episode_violation_probability = None
        self.last_lambda_cost_used = None
        self.last_lambda_cost_after = None
        self.last_lambda_update_status = None
        self.cost_multiplier_skipped_episode_count = 0

        self.loss_log = []
        self.cost_loss_log = []
        self.num_training = 0
        self.target_update_count = 0
        self.reward_optimizer_update_count = 0
        self.cost_optimizer_update_count = 0
        self.reward_target_update_count = 0
        self.cost_target_update_count = 0
        self.training_diagnostics_enabled = False
        self._training_diagnostic_events = []
        if self.delay_constraint_mode == "episode_rate_global":
            self.loss_log = collections.deque(maxlen=128)
            self.cost_loss_log = collections.deque(maxlen=128)
        self.last_training_summary = None
    def select_action(
        self,
        state,
        uav_id,
        mask=None,
        visited_nodes=None,
        epsilon=0.5,
        logits_noise_std=0.5,
        eta=None,
        exploration_prior=None,
        exploration_prior_weight=0.8,
        zero_prior_mass_callback=None,
        return_diagnostics=False,
    ):
        if eta is not None and not np.isclose(float(eta), self.lambda_cost):
            raise ValueError(
                "safe-DDQN action selection must use the episode lambda_cost"
            )
        state = self._current_constraint_observation(state)
        state_t = torch.FloatTensor(state.reshape(1, -1)).to(device)
        with torch.no_grad():
            q_r = self.q_network(state_t).cpu().numpy().flatten()      # reward Q
            q_c = self.cost_network(state_t).cpu().numpy().flatten()   # cost Q
        # if np.random.rand() < 0.001:  # 0.1% 機率印，避免爆log
        # Lagrangian 合成（越大越好，所以 cost 用減的）
        q_values = q_r - self.lambda_cost * _verify_route_cost_unit() * q_c
        # ----------  mask ----------
        # 1. 先從「外部傳入的 mask」開始，如果沒有就預設全 1
        if mask is None:
            effective_mask = np.ones_like(q_values, dtype=bool)
        else:
            effective_mask = np.array(mask, dtype=bool)

        final_mask = forwarding_or_forced_wait_mask(
            effective_mask, uav_id, self.action_dim
        )
        forwarding_mask = effective_mask.copy()
        forwarding_mask[int(uav_id)] = False
        forced_wait = not bool(forwarding_mask.any())

        if final_mask.shape != q_values.shape:
            raise ValueError(
                f"routing mask shape {final_mask.shape} does not match "
                f"action values {q_values.shape}"
            )
        if not final_mask.any():
            raise ValueError("routing action mask has no legal action")

        # ---------- 套用 mask 到 Q 值 ----------
        # 非法動作的 Q 值設成極小
        q_values_masked = q_values.copy()
        q_values_masked[~final_mask] = -np.inf

        zero_prior_mass = False
        exploration_distribution = None
        if forced_wait:
            # WAIT is a scheduler-mandated action, not an epsilon-exploration
            # outcome.  In particular, do not inspect an LLM prior whose
            # self-weight is intentionally zero or report a false fallback.
            action = int(uav_id)
            explored = False
            decision_branch = "forced_wait_no_legal_forwarding_action"
        else:
            # 加上 noise（可選）
            if logits_noise_std > 0:
                q_values_masked = q_values_masked + self.exploration_rng.normal(
                    0, logits_noise_std, size=q_values_masked.shape
                )

            # ---------- ε-greedy ----------
            explored = (
                float(epsilon) > 0.0
                and self.exploration_rng.random() < float(epsilon)
            )
            if explored:
                available_actions = np.where(final_mask)[0]
                if exploration_prior is None:
                    # Preserve the original path and RNG behavior for every
                    # existing comparison method.
                    action = int(self.exploration_rng.choice(available_actions))
                else:
                    exploration_distribution, zero_prior_mass = (
                        masked_routing_exploration_distribution(
                            exploration_prior,
                            final_mask,
                            prior_weight=exploration_prior_weight,
                        )
                    )
                    action = int(
                        self.exploration_rng.choice(
                            np.arange(self.action_dim),
                            p=exploration_distribution,
                        )
                    )
                    if zero_prior_mass and zero_prior_mass_callback is not None:
                        zero_prior_mass_callback()
                decision_branch = "epsilon_exploration"
            else:
                action = int(np.argmax(q_values_masked))
                decision_branch = "safe_q_greedy"

        if return_diagnostics:
            return action, {
                "decision_branch": decision_branch,
                "zero_legal_prior_mass_fallback": bool(zero_prior_mass),
                "exploration_distribution": (
                    None
                    if exploration_distribution is None
                    else exploration_distribution.tolist()
                ),
                "q_r": q_r.tolist(),
                "q_c": q_c.tolist(),
                "q_safe": q_values.tolist(),
                "legal_mask": final_mask.astype(bool).tolist(),
                "lambda_cost_used": float(self.lambda_cost),
                "reward_argmax_action": int(
                    np.argmax(np.where(final_mask, q_r, -np.inf))
                ),
                "safe_argmax_action": int(
                    np.argmax(np.where(final_mask, q_values, -np.inf))
                ),
            }
        return action

    def inspect_action_scores(self, state, mask=None, uav_id=None):
        """Read raw legal Q scores without touching selection or RNG state."""

        prohibited = (
            nn.modules.batchnorm._BatchNorm,
            nn.modules.dropout._DropoutNd,
        )
        for network_name, network in (
            ("reward", self.q_network),
            ("cost", self.cost_network),
        ):
            if any(isinstance(module, prohibited) for module in network.modules()):
                raise RuntimeError(
                    f"{network_name} Q-score diagnostics require a deterministic "
                    "stateless inference network"
                )
        training_modes = {
            id(module): bool(module.training)
            for network in (self.q_network, self.cost_network)
            for module in network.modules()
        }
        state = self._current_constraint_observation(state)
        state_t = torch.FloatTensor(np.asarray(state).reshape(1, -1)).to(device)
        with torch.no_grad():
            q_r = self.q_network(state_t).detach().cpu().numpy().flatten()
            q_c = self.cost_network(state_t).detach().cpu().numpy().flatten()
        if any(
            bool(module.training) != training_modes[id(module)]
            for network in (self.q_network, self.cost_network)
            for module in network.modules()
        ):
            raise AssertionError("Q-score inspection changed network module state")
        if q_r.shape != (self.action_dim,) or q_c.shape != (self.action_dim,):
            raise ValueError("Q-score inspection network output shape is invalid")
        effective_mask = (
            np.ones(self.action_dim, dtype=bool)
            if mask is None
            else np.asarray(mask, dtype=bool).copy()
        )
        if effective_mask.shape != q_r.shape:
            raise ValueError(
                f"routing mask shape {effective_mask.shape} does not match "
                f"action values {q_r.shape}"
            )
        if uav_id is None:
            # Diagnostic-only callers historically omitted the sender and used
            # UAV 0.  Production passes it explicitly because compact test
            # states need not contain the canonical one-hot prefix.
            sender = 0
        else:
            sender = int(uav_id)
        selection_mask = forwarding_or_forced_wait_mask(
            effective_mask, sender, self.action_dim
        )
        lambda_cost_used = float(self.lambda_cost)
        q_safe = q_r - lambda_cost_used * _verify_route_cost_unit() * q_c
        for name, values in (("Q_r", q_r), ("Q_c", q_c), ("Q_safe", q_safe)):
            if not np.all(np.isfinite(values[effective_mask])):
                raise ValueError(f"legal routing {name} values must be finite")
        masked_q_r = np.where(selection_mask, q_r, -np.inf)
        masked_q_safe = np.where(selection_mask, q_safe, -np.inf)
        return {
            "q_r": q_r.copy(),
            "q_c": q_c.copy(),
            "q_safe": q_safe.copy(),
            "legal_mask": effective_mask,
            "selection_mask": selection_mask,
            "lambda_cost_used": lambda_cost_used,
            "reward_argmax_action": int(np.argmax(masked_q_r)),
            "safe_argmax_action": int(np.argmax(masked_q_safe)),
        }

    def _current_constraint_observation(self, state):
        if getattr(self, "delay_constraint_mode", "legacy") == "episode_rate_global":
            from episode_rate_global import RateContextScales, rewrite_routing_context
            return rewrite_routing_context(
                state, self.lambda_cost * self.episode_rate_K_route,
                RateContextScales(self.episode_rate_count_scale, self.episode_rate_coefficient_scale))
        return state

    def _routing_action_mask(self, next_state):
        return routing_action_mask_from_state(next_state, self.action_dim)

    @torch.no_grad()
    def _safe_targets(
        self, next_state, reward, cost, not_done, next_action_mask=None
    ):
        next_q_online = self.q_network(next_state)
        next_c_online = self.cost_network(next_state)
        safe_scores = next_q_online - self.lambda_cost * _verify_route_cost_unit() * next_c_online

        action_mask = (
            self._routing_action_mask(next_state)
            if next_action_mask is None
            else next_action_mask.to(next_state.device).bool()
        )
        safe_scores = safe_scores.masked_fill(~action_mask, float("-inf"))
        next_actions = safe_scores.argmax(dim=1, keepdim=True)

        next_q_target = self.target_q_network(next_state).gather(
            1, next_actions
        ).squeeze(1)
        next_c_target = self.target_cost_network(next_state).gather(
            1, next_actions
        ).squeeze(1)

        target_q = _bellman_target(
            reward.squeeze(1), next_q_target, not_done.squeeze(1), self.gamma
        )
        target_c = _bellman_target(
            cost.squeeze(1), next_c_target, not_done.squeeze(1), self.gamma
        )
        return target_q, target_c, next_actions

    def update_cost_multiplier(
        self, episode_violation_count, episode_eligible_packet_count
    ):
        """Advance the network-wide QoS multiplier exactly once per episode."""

        violation_count = float(episode_violation_count)
        eligible_count = int(episode_eligible_packet_count)
        if not np.isfinite(violation_count) or violation_count < 0.0:
            raise ValueError("episode violation count must be finite and non-negative")
        if eligible_count < 0 or violation_count > eligible_count:
            raise ValueError("eligible-packet QoS counts are inconsistent")
        used = float(self.lambda_cost)
        self.last_episode_violation_count = violation_count
        self.last_episode_eligible_packet_count = eligible_count
        violation_probability = (
            violation_count / float(eligible_count)
            if eligible_count
            else None
        )
        if eligible_count == 0:
            updated = used
            self.cost_multiplier_skipped_episode_count += 1
            self.last_lambda_update_status = "skipped_no_eligible_packets"
        else:
            # UAV_VERIFY_ROUTE_DUAL_RELATIVE overrides for routing only; unset -> follow UAV_VERIFY_DUAL_RELATIVE.
            if os.environ.get("UAV_VERIFY_ROUTE_DUAL_RELATIVE", os.environ.get("UAV_VERIFY_DUAL_RELATIVE", "0")) == "1":
                # VERIFICATION-ONLY (P7): relative-error dual step, clipped to [-1, 3].
                relative = float(np.clip(
                    (violation_probability - self.qos_target_probability)
                    / self.qos_target_probability, -1.0, 3.0))
                updated = max(0.0, used + self.eta_c * relative)
            else:
                updated = max(
                    0.0,
                    used
                    + self.eta_c
                    * (violation_probability - self.qos_target_probability),
                )
            self.cost_multiplier_update_count += 1
            self.last_lambda_update_status = "updated_from_system_dvp"
        self.lambda_cost = float(updated)
        self.last_episode_violation_probability = violation_probability
        self.last_lambda_cost_used = used
        self.last_lambda_cost_after = float(updated)
        return float(updated)

    def constraint_state(self):
        state = {
            "lambda_cost": float(self.lambda_cost),
            "initial_lambda_cost": float(self.initial_lambda_cost),
            "normalized_eta_c": float(self.eta_c),
            "qos_target_probability": float(self.qos_target_probability),
            "system_dvp_target": float(self.qos_target_probability),
            "lambda_update_scope": "episode_end",
            "lambda_update_mode": "direct_episode_system_dvp",
            "cost_denominator": "episode_system_eligible_packets",
            "reference_packet_count": None,
            "cost_multiplier_update_count": int(
                self.cost_multiplier_update_count
            ),
            "episode_violation_accumulator": 0.0,
            "episode_eligible_packet_accumulator": 0,
            "mid_episode_checkpoint_supported": False,
            "last_episode_violation_count": self.last_episode_violation_count,
            "last_episode_eligible_packet_count": (
                self.last_episode_eligible_packet_count
            ),
            "last_episode_violation_probability": (
                self.last_episode_violation_probability
            ),
            "last_lambda_cost_used": self.last_lambda_cost_used,
            "last_lambda_cost_after": self.last_lambda_cost_after,
            "last_lambda_update_status": self.last_lambda_update_status,
            "cost_multiplier_skipped_episode_count": int(
                self.cost_multiplier_skipped_episode_count
            ),
        }
        if self.delay_constraint_mode == "episode_rate_global":
            state.update(
                delay_constraint_mode=self.delay_constraint_mode,
                constraint_schema_version="episode-rate-global-safe-ddqn-v2",
                routing_context_schema=ROUTING_RATE_CONTEXT_SCHEMA,
                routing_context_dimension=ROUTING_RATE_CONTEXT_DIM,
                cost_signal="K_route*(D_next-D_pre-target*terminal); signed",
                cost_denominator="episode_equal_deadline_window_rate",
                episode_rate_K_route=self.episode_rate_K_route,
                episode_rate_count_scale=self.episode_rate_count_scale,
                episode_rate_coefficient_scale=self.episode_rate_coefficient_scale,
                routing_gamma=float(self.gamma),
                effective_lambda_cost=float(self.lambda_cost * self.episode_rate_K_route),
                effective_eta=float(self.eta_c * self.episode_rate_K_route),
                last_effective_lambda_cost_used=(None if self.last_lambda_cost_used is None else self.last_lambda_cost_used * self.episode_rate_K_route),
                last_effective_lambda_cost_after=(None if self.last_lambda_cost_after is None else self.last_lambda_cost_after * self.episode_rate_K_route),
                last_effective_lambda_cost_delta=(None if self.last_lambda_cost_used is None else (self.last_lambda_cost_after - self.last_lambda_cost_used) * self.episode_rate_K_route),
                dual_warmup_policy="update_each_nonempty_episode_independent_of_optimizer_warmup",
            )
        return state

    def load_constraint_state(self, state, *, allow_hyperparameter_mismatch=False):
        checkpoint_mode = (state or {}).get("delay_constraint_mode", "legacy")
        if checkpoint_mode != self.delay_constraint_mode:
            raise RuntimeError("Safe-DDQN delay mode differs; legacy and episode_rate_global require separate training")
        if self.delay_constraint_mode == "episode_rate_global":
            self._load_episode_rate_constraint_state(state)
            return
        required = {
            "lambda_cost",
            "initial_lambda_cost",
            "normalized_eta_c",
            "qos_target_probability",
            "system_dvp_target",
            "lambda_update_scope",
            "lambda_update_mode",
            "cost_denominator",
            "reference_packet_count",
            "cost_multiplier_update_count",
            "episode_violation_accumulator",
            "episode_eligible_packet_accumulator",
            "mid_episode_checkpoint_supported",
        }
        missing = sorted(required.difference(state or {}))
        if missing:
            raise RuntimeError(
                f"safe-DDQN checkpoint constraint state is incomplete: {missing}"
            )
        hyperparameters_match = (
            float(state["initial_lambda_cost"])
            == SAFE_DDQN_INITIAL_LAMBDA_COST
            and float(state["normalized_eta_c"]) == SAFE_DDQN_ETA_C
            and float(state["qos_target_probability"])
            == SAFE_DDQN_QOS_TARGET_PROBABILITY
            and float(state["system_dvp_target"])
            == SAFE_DDQN_QOS_TARGET_PROBABILITY
        )
        if (
            (not hyperparameters_match and not allow_hyperparameter_mismatch)
            or state["lambda_update_scope"] != "episode_end"
            or state["lambda_update_mode"] != "direct_episode_system_dvp"
            or state["cost_denominator"] != "episode_system_eligible_packets"
            or state["reference_packet_count"] is not None
            or float(state["episode_violation_accumulator"]) != 0.0
            or int(state["episode_eligible_packet_accumulator"]) != 0
            or bool(state["mid_episode_checkpoint_supported"])
        ):
            raise RuntimeError(
                "safe-DDQN checkpoint constraint configuration is incompatible"
            )
        self.lambda_cost = float(state["lambda_cost"])
        if not np.isfinite(self.lambda_cost) or self.lambda_cost < 0.0:
            raise RuntimeError("safe-DDQN checkpoint lambda_cost is invalid")
        self.initial_lambda_cost = SAFE_DDQN_INITIAL_LAMBDA_COST
        self.eta_c = SAFE_DDQN_ETA_C
        self.qos_target_probability = SAFE_DDQN_QOS_TARGET_PROBABILITY
        self.cost_multiplier_update_count = int(
            state["cost_multiplier_update_count"]
        )
        for field in (
            "last_episode_violation_count",
            "last_episode_eligible_packet_count",
            "last_episode_violation_probability",
            "last_lambda_cost_used",
            "last_lambda_cost_after",
            "last_lambda_update_status",
        ):
            setattr(self, field, state.get(field))
        self.cost_multiplier_skipped_episode_count = int(
            state.get("cost_multiplier_skipped_episode_count", 0)
        )

    def _load_episode_rate_constraint_state(self, state):
        expected = {
            "constraint_schema_version": "episode-rate-global-safe-ddqn-v2",
            "routing_context_schema": ROUTING_RATE_CONTEXT_SCHEMA,
            "routing_context_dimension": ROUTING_RATE_CONTEXT_DIM,
            "episode_rate_K_route": self.episode_rate_K_route,
            "episode_rate_count_scale": self.episode_rate_count_scale,
            "episode_rate_coefficient_scale": self.episode_rate_coefficient_scale,
            "initial_lambda_cost": self.initial_lambda_cost,
            "normalized_eta_c": self.eta_c,
            "qos_target_probability": self.qos_target_probability,
            "system_dvp_target": self.qos_target_probability,
            "routing_gamma": 1.0,
            "lambda_update_scope": "episode_end",
            "lambda_update_mode": "direct_episode_system_dvp",
            "cost_denominator": "episode_equal_deadline_window_rate",
            "reference_packet_count": None,
            "episode_violation_accumulator": 0.0,
            "episode_eligible_packet_accumulator": 0,
            "mid_episode_checkpoint_supported": False,
            "dual_warmup_policy": "update_each_nonempty_episode_independent_of_optimizer_warmup",
        }
        required = set(self.constraint_state())
        if required.difference(state) or any(key not in state or state[key] != value for key, value in expected.items()):
            raise RuntimeError("episode_rate_global Safe-DDQN constraint configuration is incompatible")
        for field in ("lambda_cost", "cost_multiplier_update_count", "cost_multiplier_skipped_episode_count"):
            if field not in state or not np.isfinite(state[field]) or state[field] < 0:
                raise RuntimeError("episode_rate_global Safe-DDQN constraint state is incomplete or invalid")
            if field != "lambda_cost" and int(state[field]) != state[field]:
                raise RuntimeError("episode_rate_global Safe-DDQN update counters must be integers")
        value = float(state["lambda_cost"])
        if state.get("effective_lambda_cost") != value * self.episode_rate_K_route:
            raise RuntimeError("episode_rate_global effective routing multiplier is inconsistent")
        self.lambda_cost = value
        self.cost_multiplier_update_count = int(state["cost_multiplier_update_count"])
        self.cost_multiplier_skipped_episode_count = int(state["cost_multiplier_skipped_episode_count"])
        for field in ("last_episode_violation_count", "last_episode_eligible_packet_count",
                      "last_episode_violation_probability", "last_lambda_cost_used",
                      "last_lambda_cost_after", "last_lambda_update_status"):
            setattr(self, field, state.get(field))

    def train(self, replay_buffer, batch_size=64):

        if self.delay_constraint_mode == "episode_rate_global":
            if getattr(replay_buffer, "delay_cost_mode", None) != self.delay_constraint_mode or float(getattr(replay_buffer, "episode_rate_K", -1)) != self.episode_rate_K_route:
                raise ValueError("episode_rate_global requires its matching global-slot replay and K")
            scales = getattr(replay_buffer, "rate_context_scales", None)
            if scales is None or scales.count_scale != self.episode_rate_count_scale or scales.effective_cost_scale != self.episode_rate_coefficient_scale:
                raise ValueError("episode_rate_global routing replay context scales differ from online state scales")
            (state, action, next_state, reward, cost, not_done,
             _action_mask, next_action_mask) = replay_buffer.sample_with_masks(
                batch_size, current_lambda_cost=self.lambda_cost)
            cost_state, cost_action, cost_next_state = state, action, next_state
            cost_not_done, cost_next_action_mask = not_done, next_action_mask
        else:
            (
                state, action, next_state, reward, _unused_cost, not_done,
                _action_mask, next_action_mask,
            ) = replay_buffer.sample_with_masks(batch_size)
            (
                cost_state, cost_action, cost_next_state, cost, cost_not_done,
                _cost_action_mask, cost_next_action_mask,
            ) = replay_buffer.sample_cost_with_masks(batch_size)

        q_values = self.q_network(state)
        q_values = q_values.gather(1, action.unsqueeze(1)).squeeze(1)

        target_q, _, _ = self._safe_targets(
            next_state, reward, torch.zeros_like(reward), not_done,
            next_action_mask,
        )
        reward_td_error = target_q - q_values
        
        loss = F.mse_loss(q_values, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self.loss_log.append(loss.item())
        self.reward_optimizer_update_count += 1

        # === cost critic 訓練 ===
        c_values = self.cost_network(cost_state)
        c_values = c_values.gather(1, cost_action.unsqueeze(1)).squeeze(1)

        _, target_c, _ = self._safe_targets(
            cost_next_state,
            torch.zeros_like(cost),
            cost,
            cost_not_done,
            cost_next_action_mask,
        )
        cost_td_error = target_c - c_values

        cost_loss = F.mse_loss(c_values, target_c)
        self.cost_optimizer.zero_grad()
        cost_loss.backward()
        self.cost_optimizer.step()
        audit = getattr(replay_buffer, "routing_cost_audit_collector", None)
        audit_batch = getattr(replay_buffer, "_routing_cost_audit_last_batch", None)
        if audit is not None and audit_batch is not None:
            audit.observe_cost_batch(
                audit_batch, trained=True, gamma=self.gamma,
                bellman_targets=target_c.detach().cpu().tolist(),
            )
        self.cost_loss_log.append(cost_loss.item())
        self.cost_optimizer_update_count += 1
        self.num_training += 1
        if self.delay_constraint_mode == "episode_rate_global":
            self.last_training_summary = {
                "update": int(self.num_training), "batch_size": int(batch_size),
                "reward_loss": float(loss.item()), "cost_loss": float(cost_loss.item()),
                "signed_cost_min": float(cost.min().item()), "signed_cost_max": float(cost.max().item()),
                "cost_target_min": float(target_c.min().item()), "cost_target_max": float(target_c.max().item()),
                "lambda_cost": float(self.lambda_cost), "effective_lambda_cost": self.lambda_cost * self.episode_rate_K_route,
                "cost_context": "update-time lambda for same-slot reward/cost rows",
            }
        if self.training_diagnostics_enabled:
            self._training_diagnostic_events.append(
                {
                    "reward_bellman_target": target_q.detach().cpu().tolist(),
                    "reward_td_error": reward_td_error.detach().cpu().tolist(),
                    "cost_bellman_target": target_c.detach().cpu().tolist(),
                    "cost_td_error": cost_td_error.detach().cpu().tolist(),
                    "reward_loss": float(loss.item()),
                    "cost_loss": float(cost_loss.item()),
                }
            )
            if self.delay_constraint_mode == "episode_rate_global":
                del self._training_diagnostic_events[:-128]
        # print("q_values.shape =", q_values.shape)
        # print("target_q.shape =", target_q.shape)


    def update_target(self):
        """
        Runs a greedy policy with respect to the current Q-Network for "repeats" many episodes. Returns the average
        episode reward.
        """
        for param, target_param in zip(self.q_network.parameters(), self.target_q_network.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
        for param, target_param in zip(self.cost_network.parameters(), self.target_cost_network.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
        self.target_update_count += 1
        self.reward_target_update_count += 1
        self.cost_target_update_count += 1

    def drain_training_diagnostic_events(self):
        """Return optimizer diagnostics without retaining cross-episode tensors."""

        events = self._training_diagnostic_events
        self._training_diagnostic_events = []
        return events

    def set_training_diagnostics_enabled(self, enabled):
        """Enable bounded host-side optimizer summaries without changing learning."""

        self.training_diagnostics_enabled = bool(enabled)
        self._training_diagnostic_events = []

    def update_parameters(current_model, target_model):
        target_model.load_state_dict(current_model.state_dict())
    
    def save(self, load_dir="param"):
        torch.save(self.q_network.state_dict(), load_dir + "_qnet.pth")
        torch.save(self.optimizer.state_dict(), load_dir + "_opt.pth")

    def load(self, path_prefix):
        self.q_network.load_state_dict(torch.load(path_prefix + "_qnet.pth"))
        self.optimizer.load_state_dict(torch.load(path_prefix + "_opt.pth"))
        self.target_q_network = copy.deepcopy(self.q_network)

    def plot_loss(self):
        plt.plot(self.loss_log, label="DDQN Reward Training Loss", linewidth=1, color = 'red')
        plt.plot(self.cost_loss_log, label="DDQN Cost Training Loss", linewidth=1, color = 'black')
        plt.xlabel("Training Iterations")
        plt.ylabel("Loss (MSE)")
        plt.title("DDQN Loss Curve")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.show()


# def main(gamma=0.99, lr=1e-3, min_episodes=20, eps=1, eps_decay=0.998, eps_min=0.01, update_step=10, batch_size=64, update_repeats=50,
#          num_episodes=3000, seed=42, max_memory_size=5000, lr_gamma=1, lr_step=100, measure_step=100,
#          measure_repeats=100, hidden_dim=64, env_name='CartPole-v1', cnn=False, horizon=np.inf, render=True, render_step=50):
#     """
#     Remark: Convergence is slow. Wait until around episode 1500 to see good performance.

#     :param gamma: reward discount factor
#     :param lr: learning rate for the Q-Network
#     :param min_episodes: we wait "min_episodes" many episodes in order to aggregate enough data before starting to train
#     :param eps: probability to take a random action during training
#     :param eps_decay: after every episode "eps" is multiplied by "eps_decay" to reduces exploration over time
#     :param eps_min: minimal value of "eps"
#     :param update_step: after "update_step" many episodes the Q-Network is trained "update_repeats" many times with a
#     batch of size "batch_size" from the memory.
#     :param batch_size: see above
#     :param update_repeats: see above
#     :param num_episodes: the number of episodes played in total
#     :param seed: random seed for reproducibility
#     :param max_memory_size: size of the replay memory
#     :param lr_gamma: learning rate decay for the Q-Network
#     :param lr_step: every "lr_step" episodes we decay the learning rate
#     :param measure_step: every "measure_step" episode the performance is measured
#     :param measure_repeats: the amount of episodes played in to asses performance
#     :param hidden_dim: hidden dimensions for the Q_network
#     :param env_name: name of the gym environment
#     :param cnn: set to "True" when using environments with image observations like "Pong-v0"
#     :param horizon: number of steps taken in the environment before terminating the episode (prevents very long episodes)
#     :param render: if "True" renders the environment every "render_step" episodes
#     :param render_step: see above
#     :return: the trained Q-Network and the measured performances
#     """
#     env = gym.make(env_name)
#     env.seed(seed)

#     if cnn:
#         Q_1 = QNetworkCNN(action_dim=env.action_space.n).to(device)
#         Q_2 = QNetworkCNN(action_dim=env.action_space.n).to(device)
#     else:
#         Q_1 = QNetwork(action_dim=env.action_space.n, state_dim=env.observation_space.shape[0],
#                        hidden_dim=hidden_dim).to(device)
#         Q_2 = QNetwork(action_dim=env.action_space.n, state_dim=env.observation_space.shape[0],
#                        hidden_dim=hidden_dim).to(device)
#     # transfer parameters from Q_1 to Q_2
#     update_parameters(Q_1, Q_2)

#     # we only train Q_1
#     for param in Q_2.parameters():
#         param.requires_grad = False

#     optimizer = torch.optim.Adam(Q_1.parameters(), lr=lr)
#     scheduler = StepLR(optimizer, step_size=lr_step, gamma=lr_gamma)

#     memory = Memory(max_memory_size)
#     performance = []

#     for episode in range(num_episodes):
#         # display the performance
#         if (episode % measure_step == 0) and episode >= min_episodes:
#             performance.append([episode, evaluate(Q_1, env, measure_repeats)])
#             print("Episode: ", episode)
#             print("rewards: ", performance[-1][1])
#             print("lr: ", scheduler.get_last_lr()[0])
#             print("eps: ", eps)

#         state = env.reset()
#         memory.state.append(state)

#         done = False
#         i = 0
#         while not done:
#             i += 1
#             action = select_action(Q_2, env, state, eps)
#             state, reward, done, _ = env.step(action)

#             if i > horizon:
#                 done = True

#             # render the environment if render == True
#             if render and episode % render_step == 0:
#                 env.render()

#             # save state, action, reward sequence
#             memory.update(state, action, reward, done)

#         if episode >= min_episodes and episode % update_step == 0:
#             for _ in range(update_repeats):
#                 train(batch_size, Q_1, Q_2, optimizer, memory, gamma)

#             # transfer new parameter from Q_1 to Q_2
#             update_parameters(Q_1, Q_2)

#         # update learning rate and eps
#         scheduler.step()
#         eps = max(eps*eps_decay, eps_min)

#     return Q_1, performance


# if __name__ == '__main__':
#     main()
