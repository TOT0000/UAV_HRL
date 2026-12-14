import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import os
import copy
import json
from pathlib import Path

from centralized_movement import (
    project_action_domain,
    project_joint_action,
    project_local_action,
)
from experiment_config import (
    TASK_POTENTIAL_BETA_COM,
    TASK_POTENTIAL_BETA_SEARCH,
    TASK_POTENTIAL_BETA_VS,
)
from rng_contract import NamedRNGStreams, build_torch_module
from movement_action_encoding import (
    RAW_HEADING,
    critic_action_input_dim,
    encode_critic_action,
    normalize_critic_action_encoding,
)
from movement_control import (
    HEIGHT_FEASIBLE_ANTISAT,
    LEGACY_MOVEMENT_CONTROL,
    MAX_VERTICAL_SPEED_MPS,
    normalize_movement_control_config,
    movement_control_metadata,
    policy_to_feasible_command,
    validate_height_bounds,
    vertical_antisaturation_loss,
)

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(device)
print("CUDA available:", torch.cuda.is_available())
for i in range(torch.cuda.device_count()):
    print(f"Device {i}: {torch.cuda.get_device_name(i)}")


def _bellman_target(immediate_value, next_value, not_done, discount):
    return immediate_value + not_done * discount * next_value


class Actor(nn.Module):
	def __init__(self, state_dim, action_dim, max_action):
		super(Actor, self).__init__()

		self.l1 = nn.Linear(state_dim, 256)
		self.l2 = nn.Linear(256, 256)
		self.l3 = nn.Linear(256, 256)
		self.l4 = nn.Linear(256, 256)          
		self.l5 = nn.Linear(256, action_dim)
		
		self.max_action = max_action
		

	def forward(self, state, return_logits=False):
		a = F.relu(self.l1(state))
		a = F.relu(self.l2(a))
		a = F.relu(self.l3(a))
		a = F.relu(self.l4(a))          
		logits = self.l5(a)
		action = self.max_action * torch.tanh(logits)
		return (action, logits) if return_logits else action


class Critic(nn.Module):
    def __init__(self, state_dim, action_dim, critic_action_encoding=RAW_HEADING):
        super(Critic, self).__init__()
        self.critic_action_encoding = normalize_critic_action_encoding(
            critic_action_encoding
        )
        self.critic_action_input_dim = critic_action_input_dim(
            action_dim, self.critic_action_encoding
        )

        # Raw-heading initialization keeps the original layer order and shapes.
        self.l1 = nn.Linear(state_dim + self.critic_action_input_dim, 256)
        self.l2 = nn.Linear(256, 256)
        self.l3 = nn.Linear(256, 256)
        self.l4 = nn.Linear(256, 256)
        self.l5 = nn.Linear(256, 1)

    def forward(self, state, action):
        encoded_action = encode_critic_action(action, self.critic_action_encoding)
        sa = torch.cat([state, encoded_action], 1)
        q1 = F.relu(self.l1(sa))
        q1 = F.relu(self.l2(q1))
        q1 = F.relu(self.l3(q1))
        q1 = F.relu(self.l4(q1))
        return self.l5(q1)

    def validate_checkpoint_input(self, state_dict):
        first_weight = state_dict.get("l1.weight")
        if first_weight is not None and first_weight.shape != self.l1.weight.shape:
            raise RuntimeError(
                "critic input width is incompatible with "
                f"critic_action_encoding={self.critic_action_encoding!r}: "
                f"checkpoint {tuple(first_weight.shape)} versus "
                f"model {tuple(self.l1.weight.shape)}. raw_heading and sin_cos "
                "critic weights are not interchangeable; use the matching "
                "checkpoint encoding or start a fresh run."
            )

    def load_state_dict(self, state_dict, strict=True, assign=False):
        self.validate_checkpoint_input(state_dict)
        return super().load_state_dict(state_dict, strict=strict, assign=assign)


class TD3():
    agent_kind = "td3"

    def __init__(
        self, 
        state_dim,
        action_dim,
        max_action,
        gamma=0.99,
        tau=0.005,
        policy_noise=0.10,
        noise_clip=0.25,
        policy_delay=2,
        actor_lr=6e-5,
        critic_lr=2e-4,
        rng_streams=None,
        master_seed=0,
        critic_action_encoding=RAW_HEADING,
        movement_control_variant=LEGACY_MOVEMENT_CONTROL,
        movement_antisat_logit_limit=3.0,
        movement_antisat_beta=0.001,
        movement_height_bounds=None,
        movement_command_seconds=1.0,
        ):

        self.critic_action_encoding = normalize_critic_action_encoding(
            critic_action_encoding
        )
        self.critic_action_input_dim = critic_action_input_dim(
            action_dim, self.critic_action_encoding
        )
        control = normalize_movement_control_config({
            "movement_control_variant": movement_control_variant,
            "movement_antisat_logit_limit": movement_antisat_logit_limit,
            "movement_antisat_beta": movement_antisat_beta,
        })
        for name, value in control.items():
            setattr(self, name, value)
        if self.movement_control_variant == HEIGHT_FEASIBLE_ANTISAT:
            if int(state_dim) != 619 or int(action_dim) != 48 or self.critic_action_encoding != RAW_HEADING or float(gamma) != 1.0:
                raise ValueError("height_feasible_antisat requires the Legacy A TD3 raw-heading 619/48 gamma=1 combination")
        self.movement_height_bounds = None
        self.movement_command_seconds = float(movement_command_seconds)
        if not np.isfinite(self.movement_command_seconds) or self.movement_command_seconds <= 0:
            raise ValueError("movement command duration must be finite and positive")
        if movement_height_bounds is not None:
            self.configure_height_control(movement_height_bounds, command_seconds=movement_command_seconds)
        self.rng_streams = rng_streams or NamedRNGStreams(master_seed)
        init_seed = self.rng_streams.master_seed
        self.actor = build_torch_module(
            lambda: Actor(state_dim, action_dim, max_action),
            init_seed,
            "movement_actor_init",
            device,
        )
        self.critic_1 = build_torch_module(
            lambda: Critic(state_dim, action_dim, self.critic_action_encoding),
            init_seed,
            "movement_critic1_init",
            device,
        )
        self.critic_2 = build_torch_module(
            lambda: Critic(state_dim, action_dim, self.critic_action_encoding),
            init_seed,
            "movement_critic2_init",
            device,
        )
        self.actor_target = copy.deepcopy(self.actor)
        self.critic_1_target = copy.deepcopy(self.critic_1)
        self.critic_2_target = copy.deepcopy(self.critic_2)
        # self.cost_1 = Critic(state_dim, action_dim).to(device)
        # self.cost_1_target = Critic(state_dim, action_dim).to(device)
        # self.cost_2 = Critic(state_dim, action_dim).to(device)
        # self.cost_2_target = Critic(state_dim, action_dim).to(device)        

        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_1_optimizer = optim.Adam(self.critic_1.parameters(), lr=critic_lr)
        self.critic_2_optimizer = optim.Adam(self.critic_2.parameters(), lr=critic_lr)

        # self.cost_1_target.load_state_dict(self.cost_1.state_dict())
        # self.cost_2_target.load_state_dict(self.cost_2.state_dict())        

        # self.lambd_lr = 1e-2
        # self.C = 4e-2
        self.max_action = max_action
        self.gamma = gamma
        self.tau = tau
        self.policy_noise = policy_noise
        self.noise_clip = noise_clip
        self.policy_delay = policy_delay
        self.num_critic_update_iteration = 0
        self.num_actor_update_iteration = 0
        self.num_target_critic_update_iteration = 0
        self.num_target_actor_update_iteration = 0
        self.num_training = 0

    def configure_height_control(self, height_bounds, command_seconds=1.0):
        """Bind actual runtime UAV limits, or check the restored geometry."""
        bounds = validate_height_bounds(height_bounds)
        duration = float(command_seconds)
        if not np.isfinite(duration) or duration <= 0:
            raise ValueError("movement command duration must be finite and positive")
        previous = getattr(self, "movement_height_bounds", None)
        if previous is not None and validate_height_bounds(previous) != bounds:
            raise ValueError("runtime UAV height bounds conflict with the saved movement control geometry")
        saved_duration = getattr(self, "movement_command_seconds", duration)
        if float(saved_duration) != duration:
            raise ValueError("runtime movement duration conflicts with the movement control contract")
        self.movement_height_bounds = bounds
        self.movement_command_seconds = duration

    def policy_command_from_state(self, raw_policy_action, state, movement_mask):
        """Actor/target path only; replay commands are already mapped."""
        projected = project_joint_action(raw_policy_action, movement_mask=movement_mask)
        if getattr(self, "movement_control_variant", LEGACY_MOVEMENT_CONTROL) == LEGACY_MOVEMENT_CONTROL:
            return projected
        bounds = getattr(self, "movement_height_bounds", None)
        if bounds is None:
            raise RuntimeError("height_feasible_antisat requires actual runtime UAV height bounds before mapping")
        return policy_to_feasible_command(
            projected, state=state, movement_mask=movement_mask,
            height_bounds=bounds, command_seconds=self.movement_command_seconds,
            variant=self.movement_control_variant,
        )

    def select_action(
        self,
        state,
        episode=0,
        add_noise=True,
        noise_std=None,
        mean_bias=None,
        mean_bias_provider=None,
        mean_bias_bound=None,
        return_diagnostics=False,
    ):
        state = torch.FloatTensor(state.reshape(1, -1)).to(device)
        actor_logits = None
        with torch.no_grad():
            if return_diagnostics and getattr(self, "movement_control_variant", LEGACY_MOVEMENT_CONTROL) == HEIGHT_FEASIBLE_ANTISAT:
                output, logits = self.actor(state, return_logits=True)
                raw_action = output.cpu().numpy().flatten()
                actor_logits = logits.cpu().numpy().flatten()
            else:
                raw_action = self.actor(state).cpu().numpy().flatten()
        actor_action = raw_action.copy()

        if mean_bias is not None and mean_bias_provider is not None:
            raise ValueError("provide either mean_bias or mean_bias_provider, not both")
        if mean_bias_provider is not None:
            if not callable(mean_bias_provider):
                raise TypeError("mean_bias_provider must be callable")
            # The provider sees the exact Actor output before either exploration
            # source is applied.  It is invoked inside this one action-selection
            # call, so Actor evaluation and Gaussian RNG consumption stay single.
            mean_bias = mean_bias_provider(actor_action.copy())

        if mean_bias is not None:
            bias = np.asarray(mean_bias, dtype=np.float32).reshape(-1)
            if bias.shape != raw_action.shape or not np.isfinite(bias).all():
                raise ValueError(
                    "TD3 exploration mean bias must be finite and match the joint action"
                )
            bound = noise_std if mean_bias_bound is None else mean_bias_bound
            if bound is None or not np.isfinite(float(bound)) or float(bound) < 0.0:
                raise ValueError(
                    "TD3 exploration mean bias requires a finite non-negative "
                    "episode-start bound"
                )
            tolerance = max(
                1e-7,
                4.0 * np.finfo(np.float32).eps * max(1.0, abs(float(bound))),
            )
            if np.any(np.abs(bias.astype(np.float64)) > float(bound) + tolerance):
                raise ValueError(
                    "TD3 exploration mean bias exceeds the episode-start bound"
                )
            # The fixed episode bias is an actual normalized-action offset.  It
            # is deliberately added before fieldwise action projection and is
            # not multiplied by sigma.
            raw_action = raw_action + bias
        else:
            bias = np.zeros_like(raw_action)

        if add_noise:
            # Active centralized training supplies an explicit transition-based
            # schedule. Retain the legacy fallback for inactive entry points.
            if noise_std is None:
                noise_std = max(0.1, 0.5 * (1 - episode / 4000))
            if float(noise_std) < 0.0:
                raise ValueError(f"noise_std must be non-negative, got {noise_std}")
            noise = self.rng_streams.numpy("movement_exploration").normal(
                0, noise_std, size=raw_action.shape
            )
            raw_action = raw_action + noise
        else:
            noise = np.zeros_like(raw_action)

        raw_action = raw_action.astype(np.float32, copy=False)
        projected = (
            project_action_domain(raw_action)
            if raw_action.shape[-1] % 3 == 0
            else raw_action
        )
        if return_diagnostics:
            diagnostics = {
                "actor_action": actor_action.astype(np.float32, copy=False),
                "mean_bias": bias.astype(np.float32, copy=False),
                "mean_bias_bound": None if mean_bias is None else float(bound),
                "gaussian_noise": np.asarray(noise, dtype=np.float32),
                "pre_projection_action": raw_action.copy(),
            }
            if actor_logits is not None:
                diagnostics["actor_logits"] = actor_logits.astype(np.float32, copy=False)
            return projected, diagnostics
        return projected


    def decode_action(self, raw_action):
        v_scalar, theta_scalar, phi_scalar = project_local_action(raw_action)

        max_speed_xy = 10.0
        max_dz = MAX_VERTICAL_SPEED_MPS

        v_xy = (v_scalar + 1.0) / 2.0 * max_speed_xy
        theta = theta_scalar * np.pi

        dx = v_xy * np.cos(theta)
        dy = v_xy * np.sin(theta)
        dz = phi_scalar * max_dz

        return np.array([dx, dy, dz], dtype=np.float32)


    def Testing_action(self, state):
        state = torch.FloatTensor(state.reshape(1, -1)).to(device)
        with torch.no_grad():
            raw_action = self.actor(state).cpu().numpy().flatten()

        return self.decode_action(raw_action)

    def update(self,replay_memory, num_GT, batch_size=64):

        raise RuntimeError(
            "legacy per-tag TD3.update is disabled; use canonical update_joint"
        )

        # if self.num_training % 500 == 0:
        #     print("====================================")
        #     print("model has been trained for {} times...".format(self.num_training))
        #     print("====================================")

        x, y, u, r, d, ng = replay_memory.sample_by_tag(batch_size, curr_tag=num_GT, p_same=0.6, p_neighbor=0.2)
        state = x.to(device)
        action = y.to(device)
        next_state = u.to(device)
        reward = r.to(device)
        not_done = d.to(device)
        num_gt = ng.to(device)
        # cost = c.to(device)

        # Select next action according to target policy:
        noise = torch.randn(
            action.shape,
            dtype=action.dtype,
            device=action.device,
            generator=self.rng_streams.torch(
                "td3_target_policy_noise", device=action.device
            ),
        ) * self.policy_noise
        noise = noise.clamp(-self.noise_clip, self.noise_clip)

        next_action = (self.actor_target(next_state) + noise)
        next_action = next_action.clamp(-self.max_action, self.max_action)

        # Compute target Q-value:
        target_Q1 = self.critic_1_target(next_state, next_action)
        target_Q2 = self.critic_2_target(next_state, next_action)
        target_Q = torch.min(target_Q1, target_Q2)
        target_Q = _bellman_target(reward, target_Q, not_done, self.gamma).detach()

        # Optimize Critic 1:
        current_Q1 = self.critic_1(state, action)
        loss_Q1 = F.mse_loss(current_Q1, target_Q)
        self.critic_1_optimizer.zero_grad()
        loss_Q1.backward()
        self.critic_1_optimizer.step()

        # Optimize Critic 2:
        current_Q2 = self.critic_2(state, action)
        loss_Q2 = F.mse_loss(current_Q2, target_Q)
        self.critic_2_optimizer.zero_grad()
        loss_Q2.backward()
        self.critic_2_optimizer.step()

        # # Compute target cost Q-value:
        # target_C1 = self.cost_1_target(next_state, next_action)
        # target_C2 = self.cost_2_target(next_state, next_action)
        # target_C = torch.min(target_C1, target_C2)
        # target_C = cost + ((1 - done) * self.gamma * target_C).detach()

        # # Optimize Cost 1:
        # current_C1 = self.cost_1(state, action)
        # loss_C1 = F.mse_loss(current_C1, target_C)
        # self.cost_1_optimizer.zero_grad()
        # loss_C1.backward()
        # self.cost_1_optimizer.step()
        # # Optimize Cost 2:
        # current_C2 = self.cost_2(state, action)
        # loss_C2 = F.mse_loss(current_C2, target_C)
        # self.cost_2_optimizer.zero_grad()
        # loss_C2.backward()
        # self.cost_2_optimizer.step()

        # Delayed policy updates:
        if self.num_training % self.policy_delay == 0:
            actor_loss = -self.critic_1(state, self.actor(state)).mean()

            self.actor_optimizer.zero_grad(set_to_none=True)
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 5.0)
            self.actor_optimizer.step()

            # Polyak update
            with torch.no_grad():
                for param, target_param in zip(self.actor.parameters(), self.actor_target.parameters()):
                    target_param.data.mul_(1.0 - self.tau).add_(self.tau * param.data)
                for param, target_param in zip(self.critic_1.parameters(), self.critic_1_target.parameters()):
                    target_param.data.mul_(1.0 - self.tau).add_(self.tau * param.data)
                for param, target_param in zip(self.critic_2.parameters(), self.critic_2_target.parameters()):
                    target_param.data.mul_(1.0 - self.tau).add_(self.tau * param.data)

            self.num_actor_update_iteration += 1

        self.num_critic_update_iteration += 1
        self.num_training += 1

    def update_joint(
        self,
        replay_memory,
        current_lambda,
        batch_size=64,
        beta_search=TASK_POTENTIAL_BETA_SEARCH,
        beta_vs=TASK_POTENTIAL_BETA_VS,
        beta_com=TASK_POTENTIAL_BETA_COM,
        reward_mode="dinkelbach",
        task_potential_enabled=True,
        c10_penalty_enabled=False,
        llm_reward_beta=0.0,
        potential_shaping_enabled=False,
        intrinsic_reward_fn=None,
        intrinsic_eta=0.0,
        td3_delay_cost_enabled=False,
        mu_delay=0.0,
        delay_cost_scale_packets=1.0,
        actor_enabled=True,
    ):
        if type(actor_enabled) is not bool:
            raise TypeError("actor_enabled must be boolean")
        (
            state,
            action,
            next_state,
            reward,
            not_done,
            current_movement_mask,
            next_movement_mask,
        ) = replay_memory.sample(
            batch_size=batch_size,
            current_lambda=current_lambda,
            gamma=self.gamma,
            beta_search=beta_search,
            beta_vs=beta_vs,
            beta_com=beta_com,
            reward_mode=reward_mode,
            task_potential_enabled=task_potential_enabled,
            c10_penalty_enabled=c10_penalty_enabled,
            include_movement_masks=True,
            llm_reward_beta=llm_reward_beta,
            potential_shaping_enabled=potential_shaping_enabled,
            td3_delay_cost_enabled=td3_delay_cost_enabled,
            mu_delay=mu_delay,
            delay_cost_scale_packets=delay_cost_scale_packets,
        )
        state = state.to(device)
        action = action.to(device)
        next_state = next_state.to(device)
        reward = reward.to(device)
        not_done = not_done.to(device)
        current_movement_mask = current_movement_mask.to(device)
        next_movement_mask = next_movement_mask.to(device)

        original_reward = reward.detach().clone()
        intrinsic_reward = None
        if intrinsic_reward_fn is not None:
            with torch.no_grad():
                intrinsic_reward = intrinsic_reward_fn(next_state)
                if intrinsic_reward.shape != reward.shape:
                    raise RuntimeError(
                        "intrinsic reward shape disagrees with TD3 reward batch: "
                        f"{tuple(intrinsic_reward.shape)} != {tuple(reward.shape)}"
                    )
                if not torch.isfinite(intrinsic_reward).all():
                    raise RuntimeError("intrinsic reward batch contains NaN or Inf")
                reward = reward + float(intrinsic_eta) * intrinsic_reward

        with torch.no_grad():
            raw_target_action = self.actor_target(next_state)
            noise = torch.randn(
                action.shape,
                dtype=action.dtype,
                device=action.device,
                generator=self.rng_streams.torch(
                    "td3_target_policy_noise", device=action.device
                ),
            ) * self.policy_noise
            noise = noise.clamp(-self.noise_clip, self.noise_clip)
            expanded_mask = next_movement_mask.unsqueeze(-1).expand(
                *next_movement_mask.shape, 3
            ).reshape_as(noise)
            noise = noise * expanded_mask.to(dtype=noise.dtype)
            next_action = self.policy_command_from_state(
                raw_target_action + noise, next_state, next_movement_mask
            )
            target_actor_action = self.policy_command_from_state(
                raw_target_action, next_state, next_movement_mask
            )
            target_q = torch.min(
                self.critic_1_target(next_state, next_action),
                self.critic_2_target(next_state, next_action),
            )
            target_q = _bellman_target(
                reward, target_q, not_done, self.gamma
            )

        current_q1 = self.critic_1(state, action)
        current_q2 = self.critic_2(state, action)
        critic_1_loss = F.mse_loss(current_q1, target_q)
        critic_2_loss = F.mse_loss(current_q2, target_q)

        self.critic_1_optimizer.zero_grad(set_to_none=True)
        critic_1_loss.backward()
        self.critic_1_optimizer.step()
        self.critic_2_optimizer.zero_grad(set_to_none=True)
        critic_2_loss.backward()
        self.critic_2_optimizer.step()

        self.num_critic_update_iteration += 1
        self.num_training += 1
        actor_updated = False
        target_critic_updated = False
        target_actor_updated = False
        actor_action = None
        actor_loss_value = None
        actor_q_loss_value = None
        actor_saturation_loss_value = None
        actor_saturation_weighted_loss_value = None
        active_vertical_logit_exceed_fraction = None
        active_vertical_raw_saturation_fraction = None
        active_vertical_logit_max_abs = None
        active_vertical_count = 0
        actor_gradient_norm_before_clip = None
        control_variant = getattr(self, "movement_control_variant", LEGACY_MOVEMENT_CONTROL)
        if self.num_critic_update_iteration % self.policy_delay == 0:
            # Historical raw checkpoints updated all targets with each actor
            # event. Infer that cadence if an older object lacks these counters.
            if not hasattr(self, "num_target_critic_update_iteration"):
                self.num_target_critic_update_iteration = (
                    self.num_actor_update_iteration
                )
            if not hasattr(self, "num_target_actor_update_iteration"):
                self.num_target_actor_update_iteration = (
                    self.num_actor_update_iteration
                )
            if actor_enabled:
                if control_variant == HEIGHT_FEASIBLE_ANTISAT:
                    raw_actor_action, actor_logits = self.actor(state, return_logits=True)
                    actor_action = self.policy_command_from_state(
                        raw_actor_action, state, current_movement_mask
                    )
                    actor_q_loss = -self.critic_1(state, actor_action).mean()
                    saturation_loss = vertical_antisaturation_loss(
                        actor_logits, current_movement_mask,
                        self.movement_antisat_logit_limit,
                    )
                    weighted_saturation = self.movement_antisat_beta * saturation_loss
                    actor_loss = actor_q_loss + weighted_saturation
                else:
                    # VERIFICATION-ONLY: optional pre-tanh anti-saturation on all
                    # three components (speed, heading, vertical) of active UAVs.
                    # Default beta 0 keeps the original legacy actor loss exactly.
                    verify_beta = float(os.environ.get("UAV_VERIFY_ANTISAT_ALL_BETA", "0") or 0.0)
                    if verify_beta > 0.0:
                        verify_limit = float(os.environ.get("UAV_VERIFY_ANTISAT_ALL_LIMIT", "3.0"))
                        raw_actor_action, actor_logits = self.actor(state, return_logits=True)
                        actor_action = self.policy_command_from_state(
                            raw_actor_action, state, current_movement_mask
                        )
                        actor_q_loss = -self.critic_1(state, actor_action).mean()
                        active = current_movement_mask.to(actor_logits.dtype).unsqueeze(-1).expand(-1, 16, 3)
                        excess = torch.relu(actor_logits.reshape(-1, 16, 3).abs() - verify_limit)
                        saturation_loss = (active * excess.pow(2)).sum() / torch.clamp(active.sum(), min=1.0)
                        actor_loss = actor_q_loss + verify_beta * saturation_loss
                    else:
                        actor_action = self.policy_command_from_state(
                            self.actor(state), state, current_movement_mask
                        )
                        actor_loss = -self.critic_1(state, actor_action).mean()
                self.actor_optimizer.zero_grad(set_to_none=True)
                actor_loss.backward()
                gradient_norm = torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 5.0)
                self.actor_optimizer.step()
                actor_loss_value = float(actor_loss.detach().cpu())
                if control_variant == HEIGHT_FEASIBLE_ANTISAT:
                    actor_q_loss_value = float(actor_q_loss.detach().cpu())
                    actor_saturation_loss_value = float(saturation_loss.detach().cpu())
                    actor_saturation_weighted_loss_value = float(weighted_saturation.detach().cpu())
                    vertical_logits = actor_logits.detach().reshape(-1, 16, 3)[..., 2]
                    vertical_raw = raw_actor_action.detach().reshape(-1, 16, 3)[..., 2]
                    active = current_movement_mask.bool()
                    active_vertical_count = int(active.sum().cpu())
                    denominator = max(1, active_vertical_count)
                    active_vertical_logit_exceed_fraction = float(
                        ((vertical_logits.abs() > self.movement_antisat_logit_limit) & active).sum().cpu()
                    ) / denominator
                    active_vertical_raw_saturation_fraction = float(
                        ((vertical_raw.abs() > 0.99) & active).sum().cpu()
                    ) / denominator
                    active_vertical_logit_max_abs = float(vertical_logits[active].abs().max().cpu()) if active_vertical_count else 0.0
                    actor_gradient_norm_before_clip = float(gradient_norm.detach().cpu())
                actor_updated = True

            with torch.no_grad():
                if actor_enabled:
                    for param, target_param in zip(self.actor.parameters(), self.actor_target.parameters()):
                        target_param.data.mul_(1.0 - self.tau).add_(self.tau * param.data)
                    self.num_target_actor_update_iteration += 1
                    target_actor_updated = True
                for param, target_param in zip(self.critic_1.parameters(), self.critic_1_target.parameters()):
                    target_param.data.mul_(1.0 - self.tau).add_(self.tau * param.data)
                for param, target_param in zip(self.critic_2.parameters(), self.critic_2_target.parameters()):
                    target_param.data.mul_(1.0 - self.tau).add_(self.tau * param.data)
                self.num_target_critic_update_iteration += 1
                target_critic_updated = True

            if actor_updated:
                self.num_actor_update_iteration += 1

        self.last_joint_update = {
            "state": state.detach().cpu(),
            "next_state": next_state.detach().cpu(),
            "target_actor_action": target_actor_action.detach().cpu(),
            "target_smoothed_action": next_action.detach().cpu(),
            "target_policy_noise": noise.detach().cpu(),
            "actor_action": None if actor_action is None else actor_action.detach().cpu(),
            "critic_1_loss": float(critic_1_loss.detach().cpu()),
            "critic_2_loss": float(critic_2_loss.detach().cpu()),
            "actor_loss": actor_loss_value,
            "actor_q_loss": actor_q_loss_value,
            "actor_saturation_loss": actor_saturation_loss_value,
            "actor_saturation_weighted_loss": actor_saturation_weighted_loss_value,
            "active_vertical_logit_exceed_fraction": active_vertical_logit_exceed_fraction,
            "active_vertical_raw_saturation_fraction": active_vertical_raw_saturation_fraction,
            "active_vertical_logit_max_abs": active_vertical_logit_max_abs,
            "active_vertical_count": active_vertical_count,
            "actor_gradient_norm_before_clip": actor_gradient_norm_before_clip,
            "movement_control_variant": control_variant,
            "actor_enabled": actor_enabled,
            "actor_updated": actor_updated,
            "target_critic_updated": target_critic_updated,
            "target_actor_updated": target_actor_updated,
            "current_movement_mask": current_movement_mask.detach().cpu(),
            "next_movement_mask": next_movement_mask.detach().cpu(),
            "original_reward": original_reward.detach().cpu(),
            "intrinsic_reward": (
                None
                if intrinsic_reward is None
                else intrinsic_reward.detach().cpu()
            ),
            "training_reward": reward.detach().cpu(),
        }
        return actor_updated

    def save(self, save_dir="param"):
        sidecar = Path(save_dir) / "movement_control.json"
        variant = getattr(self, "movement_control_variant", LEGACY_MOVEMENT_CONTROL)
        if sidecar.exists():
            saved = json.loads(sidecar.read_text(encoding="utf-8"))
            if normalize_movement_control_config(saved)["movement_control_variant"] != variant:
                raise ValueError("cannot overwrite a model directory with a different movement control variant")
        elif variant != LEGACY_MOVEMENT_CONTROL and (Path(save_dir) / "actor.pth").exists():
            raise ValueError("cannot overwrite an unversioned legacy model directory with height_feasible_antisat")
        if variant != LEGACY_MOVEMENT_CONTROL and getattr(self, "movement_height_bounds", None) is None:
            raise ValueError("configure actual UAV height bounds before saving height_feasible_antisat")
        os.makedirs(save_dir, exist_ok=True) #建立資料夾
        if variant != LEGACY_MOVEMENT_CONTROL:
            sidecar.write_text(json.dumps(movement_control_metadata(self), indent=2) + "\n", encoding="utf-8")
        torch.save(self.actor.state_dict(), f'{save_dir}/actor.pth')
        torch.save(self.actor_target.state_dict(), f'{save_dir}/actor_target.pth')
        torch.save(self.critic_1.state_dict(), f'{save_dir}/critic_1.pth')
        torch.save(self.critic_1_target.state_dict(), f'{save_dir}/critic_1_target.pth')
        torch.save(self.critic_2.state_dict(), f'{save_dir}/critic_2.pth')
        torch.save(self.critic_2_target.state_dict(), f'{save_dir}/critic_2_target.pth')
        print("====================================")
        print(f"Model has been saved to [{save_dir}]...")
        print("====================================")

    def load(self, load_dir="param"):
        sidecar = Path(load_dir) / "movement_control.json"
        saved_control = json.loads(sidecar.read_text(encoding="utf-8")) if sidecar.exists() else {}
        live_control = normalize_movement_control_config(self)
        loaded_control = normalize_movement_control_config(saved_control)
        if live_control["movement_control_variant"] != loaded_control["movement_control_variant"]:
            raise ValueError("model movement control variant is incompatible; original A is legacy, not an exact height_feasible_antisat resume")
        if live_control["movement_control_variant"] != LEGACY_MOVEMENT_CONTROL:
            if (live_control != loaded_control or "movement_height_bounds" not in saved_control
                    or saved_control.get("movement_control_contract_version") != movement_control_metadata(self)["movement_control_contract_version"]):
                raise ValueError("model anti-saturation settings or actual height-bound contract is incompatible")
            self.configure_height_control(saved_control["movement_height_bounds"], saved_control["movement_command_seconds"])
        # Check every critic width before changing any live network, including
        # legacy directories without formal checkpoint encoding metadata.
        names = (
            "actor", "actor_target", "critic_1", "critic_1_target",
            "critic_2", "critic_2_target",
        )
        payloads = {
            name: torch.load(
                f'{load_dir}/{name}.pth', map_location='cpu', weights_only=True
            )
            for name in names
        }
        for name in names[2:]:
            getattr(self, name).validate_checkpoint_input(payloads[name])
        for name in names:
            getattr(self, name).load_state_dict(payloads[name])
        print("====================================")
        print(f"Model has been loaded from [{load_dir}]...")
        print("====================================")

