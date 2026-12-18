"""VERIFICATION-ONLY prototype: factored, parameter-shared per-UAV TD3 (enabled by UAV_VERIFY_FACTORED=1).

Purpose: test whether per-UAV credit (local Dinkelbach reward + shared per-UAV critic on
relative features) lets the critic identify movement value that the centralized team-reward
critic could not. It is NOT a final design: delivery/routing and delay attribution are omitted.

Structure
  o_i  = per-UAV observation built from the existing 619-d global state (replay unchanged):
         own 17-d block, relative vector/distance to FOV target and COM target, relative
         vectors/distances of the 3 nearest UAVs, 3 global scalars  -> 35 dims
  pi_phi(o_i) -> (speed, direction vector u,w, vertical); heading = atan2(w,u)/pi (no seam)
  Q_theta(o_i, a_i) with a_i features (speed, v*cos, v*sin, vertical), twin + targets,
  shared over all 16 UAVs. Per-UAV TD target:
      y_i = r_i + gamma * next_active_i * not_done * min Q'(o_i', pi'(o_i') + clipped noise)
  r_i = useful-bit rate_i - COM penalty_i - lambda * E_i   (Dinkelbach-local, from replay)
  Losses average over UAVs active at time t.
"""
import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from centralized_movement import project_action_domain
from movement_feature_schema import LOCAL_MOVEMENT_DIM
from td3 import TD3, device

NUM = 16
K_NEIGH = 3
# UAV_VERIFY_CONN_OBS=1 appends connectivity features computed from the same global state.
CONN_OBS = os.environ.get("UAV_VERIFY_CONN_OBS") == "1"
OBS_DIM = LOCAL_MOVEMENT_DIM + 6 + 3 * K_NEIGH + 3 + (10 if CONN_OBS else 0)
ACT_FEAT = 4


def per_uav_obs(state):
    """(B, 619) -> (B, 16, OBS_DIM)."""
    b = state.shape[0]
    local = state[:, : NUM * LOCAL_MOVEMENT_DIM].reshape(b, NUM, LOCAL_MOVEMENT_DIM)
    pos = local[..., 4:6]
    fov_flag = local[..., 1:2]
    com_flag = local[..., 2:3]
    rel_fov = (local[..., 10:12] - pos) * fov_flag
    rel_com = (local[..., 13:15] - pos) * com_flag
    d_fov = rel_fov.norm(dim=-1, keepdim=True)
    d_com = rel_com.norm(dim=-1, keepdim=True)
    diff = pos[:, None, :, :] - pos[:, :, None, :]          # [b, i, j] = pos_j - pos_i
    dist = diff.norm(dim=-1) + torch.eye(NUM, device=state.device) * 1e3
    nd, ni = dist.topk(K_NEIGH, dim=-1, largest=False)
    nrel = torch.gather(diff, 2, ni.unsqueeze(-1).expand(-1, -1, -1, 2)).reshape(b, NUM, 2 * K_NEIGH)
    glob = state[:, -3:].unsqueeze(1).expand(b, NUM, 3)
    parts = [local, rel_fov, d_fov, rel_com, d_com, nrel, nd, glob]
    if CONN_OBS:
        parts.append(connectivity_features(local))
    return torch.cat(parts, dim=-1)


def connectivity_inputs(local):
    """Positions in metres (GS at the origin) and role masks recovered from the 17-d local blocks."""
    from experiment_config import ENVIRONMENT_HEIGHT_M, ENVIRONMENT_WIDTH_M, UAV_MAX_ALTITUDE_M
    low = 50.0
    metres = torch.stack((local[..., 4] * float(ENVIRONMENT_WIDTH_M), local[..., 5] * float(ENVIRONMENT_HEIGHT_M),
                          low + local[..., 6] * (float(UAV_MAX_ALTITUDE_M) - low)), dim=-1)
    served = (local[..., 1] > 0.5) | (local[..., 2] > 0.5)
    idle = (local[..., 3] > 0.5) & ~served
    not_gateway = torch.ones_like(served)
    not_gateway[..., 0] = False
    return metres, served & not_gateway, idle & not_gateway, (served | idle) & not_gateway


def connectivity_features(local):
    from verify_connectivity import connectivity, observation
    metres, holder, idle, movable = connectivity_inputs(local)
    with torch.no_grad():
        return observation(metres, connectivity(metres, holder, idle, movable))


def action_features_from_joint(action):
    """Stored joint command (B, 48) -> (B, 16, 4): speed, v*cos, v*sin, vertical."""
    blocks = action.reshape(action.shape[0], NUM, 3)
    s = blocks[..., 0]
    v = (s + 1.0) / 2.0
    ang = blocks[..., 1] * math.pi
    return torch.stack((s, v * torch.cos(ang), v * torch.sin(ang), blocks[..., 2]), dim=-1)


class SharedActor(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = nn.Linear(OBS_DIM, 256)
        self.l2 = nn.Linear(256, 256)
        self.l3 = nn.Linear(256, 4)

    def forward(self, obs):
        """Returns (features (..., 4), heading scalar in [-1, 1))."""
        x = F.relu(self.l2(F.relu(self.l1(obs))))
        out = self.l3(x)
        s = torch.tanh(out[..., 0])
        direction = out[..., 1:3]
        unit = direction / (direction.norm(dim=-1, keepdim=True) + 1e-6)
        vz = torch.tanh(out[..., 3])
        v = (s + 1.0) / 2.0
        feats = torch.stack((s, v * unit[..., 0], v * unit[..., 1], vz), dim=-1)
        heading = torch.atan2(unit[..., 1], unit[..., 0]) / math.pi
        return feats, s, heading, vz


class SharedCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = nn.Linear(OBS_DIM + ACT_FEAT, 256)
        self.l2 = nn.Linear(256, 256)
        self.l3 = nn.Linear(256, 1)

    def forward(self, obs, act_feat):
        x = F.relu(self.l1(torch.cat([obs, act_feat], dim=-1)))
        return self.l3(F.relu(self.l2(x)))[..., 0]


class FactoredTD3(TD3):
    agent_kind = "td3"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # gamma comes from the formal config (set UAV_VERIFY_MOVEMENT_GAMMA, e.g. 0.95).
        torch.manual_seed(int(self.rng_streams.master_seed) % (2**31))
        self.actor = SharedActor().to(device)
        self.critic_1 = SharedCritic().to(device)
        self.critic_2 = SharedCritic().to(device)
        import copy
        self.actor_target = copy.deepcopy(self.actor)
        self.critic_1_target = copy.deepcopy(self.critic_1)
        self.critic_2_target = copy.deepcopy(self.critic_2)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=1e-4)
        self.critic_1_optimizer = torch.optim.Adam(self.critic_1.parameters(), lr=3e-4)
        self.critic_2_optimizer = torch.optim.Adam(self.critic_2.parameters(), lr=3e-4)
        self.verify_factored = True

    # ----- acting -----
    def select_action(self, state, episode=0, add_noise=True, noise_std=None, mean_bias=None,
                      mean_bias_provider=None, mean_bias_bound=None, return_diagnostics=False):
        if mean_bias is not None or mean_bias_provider is not None:
            raise ValueError("factored prototype does not support exploration mean bias")
        st = torch.as_tensor(np.asarray(state, dtype=np.float32).reshape(1, -1), device=device)
        with torch.no_grad():
            _, s, heading, vz = self.actor(per_uav_obs(st))
        actor_action = torch.stack((s, heading, vz), dim=-1).reshape(-1).cpu().numpy().astype(np.float32)
        raw = actor_action.copy()
        if add_noise:
            std = 0.1 if noise_std is None else float(noise_std)
            noise = self.rng_streams.numpy("movement_exploration").normal(0, std, size=raw.shape)
            raw = raw + noise
        else:
            noise = np.zeros_like(raw)
        projected = project_action_domain(raw.astype(np.float32))
        if return_diagnostics:
            return projected, {"actor_action": actor_action, "mean_bias": np.zeros_like(raw),
                               "mean_bias_bound": None, "gaussian_noise": noise.astype(np.float32),
                               "pre_projection_action": raw.astype(np.float32)}
        return projected

    # ----- learning -----
    def update_joint(self, replay_memory, current_lambda, batch_size=64, actor_enabled=True,
                     td3_delay_cost_enabled=False, mu_delay=0.0, delay_cost_scale_packets=10.0, **_ignored):
        (state, action, next_state, not_done, cur_mask, next_mask, r_local,
         phi_pre, phi_post) = replay_memory.sample_factored(
            batch_size, current_lambda,
            mu_delay=(float(mu_delay) if td3_delay_cost_enabled else 0.0),
            delay_cost_scale_packets=delay_cost_scale_packets)
        obs = per_uav_obs(state)
        nobs = per_uav_obs(next_state)
        cur = cur_mask.to(torch.float32)
        cont = next_mask.to(torch.float32) * not_done            # (B,16) * (B,1)
        # P3 potential-based shaping F = gamma*Phi(s') - Phi(s), Phi(s') := 0 when the UAV's
        # local episode ends (same `cont` as bootstrapping) -> optimal policy unchanged.
        # Phi arrays are zero unless UAV_VERIFY_PBRS=1 was used when collecting data.
        r_local = r_local + self.gamma * cont * phi_post - phi_pre
        with torch.no_grad():
            _, s2, h2, v2 = self.actor_target(nobs)
            noise = (torch.randn((*s2.shape, 3), device=s2.device) * self.policy_noise).clamp(
                -self.noise_clip, self.noise_clip)
            s2 = (s2 + noise[..., 0]).clamp(-1, 1)
            h2 = torch.remainder(h2 + noise[..., 1] + 1.0, 2.0) - 1.0
            v2 = (v2 + noise[..., 2]).clamp(-1, 1)
            joint2 = torch.stack((s2, h2, v2), dim=-1).reshape(s2.shape[0], -1)
            a2 = action_features_from_joint(joint2)
            tq = torch.min(self.critic_1_target(nobs, a2), self.critic_2_target(nobs, a2))
            y = r_local + self.gamma * cont * tq
        af = action_features_from_joint(action)
        q1 = self.critic_1(obs, af)
        q2 = self.critic_2(obs, af)
        denom = cur.sum().clamp(min=1.0)
        loss1 = (cur * (q1 - y) ** 2).sum() / denom
        loss2 = (cur * (q2 - y) ** 2).sum() / denom
        self.critic_1_optimizer.zero_grad(set_to_none=True)
        loss1.backward()
        self.critic_1_optimizer.step()
        self.critic_2_optimizer.zero_grad(set_to_none=True)
        loss2.backward()
        self.critic_2_optimizer.step()
        self.num_critic_update_iteration += 1
        self.num_training += 1
        actor_updated = False
        actor_loss_value = None
        if self.num_critic_update_iteration % self.policy_delay == 0:
            if actor_enabled:
                feats, _, _, _ = self.actor(obs)
                actor_loss = -(cur * self.critic_1(obs, feats)).sum() / denom
                self.actor_optimizer.zero_grad(set_to_none=True)
                actor_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 5.0)
                self.actor_optimizer.step()
                actor_loss_value = float(actor_loss.detach().cpu())
                with torch.no_grad():
                    for p, tp in zip(self.actor.parameters(), self.actor_target.parameters()):
                        tp.data.mul_(1.0 - self.tau).add_(self.tau * p.data)
                self.num_target_actor_update_iteration += 1
                self.num_actor_update_iteration += 1
                actor_updated = True
            with torch.no_grad():
                for net, tnet in ((self.critic_1, self.critic_1_target), (self.critic_2, self.critic_2_target)):
                    for p, tp in zip(net.parameters(), tnet.parameters()):
                        tp.data.mul_(1.0 - self.tau).add_(self.tau * p.data)
            self.num_target_critic_update_iteration += 1
        self.last_joint_update = {
            "critic_1_loss": float(loss1.detach().cpu()),
            "critic_2_loss": float(loss2.detach().cpu()),
            "actor_loss": actor_loss_value,
            "actor_updated": actor_updated,
            "mean_local_reward_active": float(((cur * r_local).sum() / denom).detach().cpu()),
        }
        return actor_updated


# ---------------------------------------------------------------------------------------------
# VERIFICATION-ONLY baseline: conventional MARL (MADDPG-style, TD3 variant = MATD3).
# Enabled by UAV_VERIFY_MARL=matd3 (independent of UAV_VERIFY_FACTORED).
#   actor  : the same shared per-UAV actor pi(o_i) as the factored prototype (decentralized)
#   critic : centralized twin critics Q(s, a_1..a_16) over the 619-d global state and all
#            16 UAVs' action features (16 x 4 = 64), trained on the TEAM reward
#            (original Dinkelbach - penalties - mu*V/10, reconstructed by replay.sample)
#   actor update (MADDPG): for each active UAV i, replace only a_i by pi(o_i), keep the other
#            UAVs' replayed actions, maximize Q.
# ---------------------------------------------------------------------------------------------
HOVER_FEAT = (-1.0, 0.0, 0.0, 0.0)


class CentralCritic(nn.Module):
    def __init__(self, state_dim=619):
        super().__init__()
        self.l1 = nn.Linear(state_dim + NUM * ACT_FEAT, 256)
        self.l2 = nn.Linear(256, 256)
        self.l3 = nn.Linear(256, 256)
        self.l4 = nn.Linear(256, 256)
        self.l5 = nn.Linear(256, 1)

    def forward(self, state, joint_feat):
        x = torch.cat([state, joint_feat.reshape(joint_feat.shape[0], -1)], dim=-1)
        for layer in (self.l1, self.l2, self.l3, self.l4):
            x = F.relu(layer(x))
        return self.l5(x)[..., 0]


def _mask_feats(feats, mask):
    hover = torch.tensor(HOVER_FEAT, device=feats.device, dtype=feats.dtype)
    return torch.where(mask.unsqueeze(-1), feats, hover)


class MATD3(FactoredTD3):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        import copy
        self.critic_1 = CentralCritic().to(device)
        self.critic_2 = CentralCritic().to(device)
        self.critic_1_target = copy.deepcopy(self.critic_1)
        self.critic_2_target = copy.deepcopy(self.critic_2)
        self.critic_1_optimizer = torch.optim.Adam(self.critic_1.parameters(), lr=3e-4)
        self.critic_2_optimizer = torch.optim.Adam(self.critic_2.parameters(), lr=3e-4)
        self.verify_factored = False
        self.verify_marl = "matd3"

    def update_joint(self, replay_memory, current_lambda, batch_size=64, actor_enabled=True, **kwargs):
        names = ("beta_search", "beta_vs", "beta_com", "reward_mode", "task_potential_enabled",
                 "c10_penalty_enabled", "td3_delay_cost_enabled", "mu_delay", "delay_cost_scale_packets")
        state, action, next_state, reward, not_done, cur_mask, next_mask = replay_memory.sample(
            batch_size=batch_size, current_lambda=current_lambda, gamma=self.gamma,
            include_movement_masks=True, **{k: kwargs[k] for k in names if k in kwargs})
        reward = reward[:, 0]
        nd = not_done[:, 0]
        cur_mask = cur_mask.bool()
        next_mask = next_mask.bool()
        obs = per_uav_obs(state)
        nobs = per_uav_obs(next_state)
        with torch.no_grad():
            _, s2, h2, v2 = self.actor_target(nobs)
            noise = (torch.randn((*s2.shape, 3), device=s2.device) * self.policy_noise).clamp(
                -self.noise_clip, self.noise_clip)
            s2 = (s2 + noise[..., 0]).clamp(-1, 1)
            h2 = torch.remainder(h2 + noise[..., 1] + 1.0, 2.0) - 1.0
            v2 = (v2 + noise[..., 2]).clamp(-1, 1)
            a2 = _mask_feats(action_features_from_joint(
                torch.stack((s2, h2, v2), -1).reshape(s2.shape[0], -1)), next_mask)
            tq = torch.min(self.critic_1_target(next_state, a2), self.critic_2_target(next_state, a2))
            y = reward + self.gamma * nd * tq
        af = action_features_from_joint(action)        # replay actions are already masked to hover
        loss1 = F.mse_loss(self.critic_1(state, af), y)
        loss2 = F.mse_loss(self.critic_2(state, af), y)
        self.critic_1_optimizer.zero_grad(set_to_none=True)
        loss1.backward()
        self.critic_1_optimizer.step()
        self.critic_2_optimizer.zero_grad(set_to_none=True)
        loss2.backward()
        self.critic_2_optimizer.step()
        self.num_critic_update_iteration += 1
        self.num_training += 1
        actor_updated = False
        actor_loss_value = None
        if self.num_critic_update_iteration % self.policy_delay == 0:
            if actor_enabled:
                feats, _, _, _ = self.actor(obs)                      # (B, 16, 4)
                b = feats.shape[0]
                eye = torch.eye(NUM, device=feats.device, dtype=torch.bool)          # (16, 16)
                # joint[b, i] = replayed joint action with UAV i's slot replaced by pi(o_i)
                joint = torch.where(eye.view(1, NUM, NUM, 1), feats.unsqueeze(1),
                                    af.detach().unsqueeze(1).expand(b, NUM, NUM, ACT_FEAT))
                q = self.critic_1(state.repeat_interleave(NUM, dim=0),
                                  joint.reshape(b * NUM, NUM, ACT_FEAT)).reshape(b, NUM)
                m = cur_mask.to(q.dtype)
                actor_loss = -(m * q).sum() / m.sum().clamp(min=1.0)
                self.actor_optimizer.zero_grad(set_to_none=True)
                actor_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 5.0)
                self.actor_optimizer.step()
                actor_loss_value = float(actor_loss.detach().cpu())
                with torch.no_grad():
                    for p, tp in zip(self.actor.parameters(), self.actor_target.parameters()):
                        tp.data.mul_(1.0 - self.tau).add_(self.tau * p.data)
                self.num_target_actor_update_iteration += 1
                self.num_actor_update_iteration += 1
                actor_updated = True
            with torch.no_grad():
                for net, tnet in ((self.critic_1, self.critic_1_target), (self.critic_2, self.critic_2_target)):
                    for p, tp in zip(net.parameters(), tnet.parameters()):
                        tp.data.mul_(1.0 - self.tau).add_(self.tau * p.data)
            self.num_target_critic_update_iteration += 1
        self.last_joint_update = {"critic_1_loss": float(loss1.detach().cpu()),
                                  "critic_2_loss": float(loss2.detach().cpu()),
                                  "actor_loss": actor_loss_value, "actor_updated": actor_updated}
        return actor_updated


# ---------------------------------------------------------------------------------------------
# VERIFICATION-ONLY baseline: MATD3 with INDIVIDUAL rewards (UAV_VERIFY_MARL=matd3_local together with
# UAV_VERIFY_FACTORED=1). Same shared actor, per-UAV local rewards, shaping, masks, targets, learning rates and
# network width as FactoredTD3. The only difference is what each UAV's twin critics see:
#   FactoredTD3 : Q(o_i, a_i)
#   this class  : Q(o_i, a_i, s, a_1..a_16)   (global state and the actions of all UAVs)
# Critic parameters are shared over the UAVs; (o_i, a_i) tells the critic whose value it estimates. As in
# MADDPG/MATD3 the actor update replaces only a_i by pi(o_i) and keeps the other UAVs' replayed actions.
# ---------------------------------------------------------------------------------------------
GLOBAL_STATE_DIM = 619


class AgentCentralCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = nn.Linear(OBS_DIM + ACT_FEAT + GLOBAL_STATE_DIM + NUM * ACT_FEAT, 256)
        self.l2 = nn.Linear(256, 256)
        self.l3 = nn.Linear(256, 1)

    def forward(self, obs, own_action, state, joint):
        """obs (B,16,OBS_DIM), own_action (B,16,4), state (B,619), joint (B,16,16,4): the joint action seen by
        each UAV's critic. Returns (B,16)."""
        b = obs.shape[0]
        x = torch.cat([obs, own_action, state.unsqueeze(1).expand(b, NUM, GLOBAL_STATE_DIM),
                       joint.reshape(b, NUM, NUM * ACT_FEAT)], dim=-1)
        x = F.relu(self.l1(x))
        return self.l3(F.relu(self.l2(x)))[..., 0]


def _same_joint(feats):
    """The same joint action (B,16,4) for every UAV's critic -> (B,16,16,4)."""
    return feats.unsqueeze(1).expand(feats.shape[0], NUM, NUM, ACT_FEAT)


class LocalRewardMATD3(FactoredTD3):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        import copy
        self.critic_1 = AgentCentralCritic().to(device)
        self.critic_2 = AgentCentralCritic().to(device)
        self.critic_1_target = copy.deepcopy(self.critic_1)
        self.critic_2_target = copy.deepcopy(self.critic_2)
        self.critic_1_optimizer = torch.optim.Adam(self.critic_1.parameters(), lr=3e-4)
        self.critic_2_optimizer = torch.optim.Adam(self.critic_2.parameters(), lr=3e-4)
        self.verify_marl = "matd3_local"

    def update_joint(self, replay_memory, current_lambda, batch_size=64, actor_enabled=True,
                     td3_delay_cost_enabled=False, mu_delay=0.0, delay_cost_scale_packets=10.0, **_ignored):
        (state, action, next_state, not_done, cur_mask, next_mask, r_local,
         phi_pre, phi_post) = replay_memory.sample_factored(
            batch_size, current_lambda,
            mu_delay=(float(mu_delay) if td3_delay_cost_enabled else 0.0),
            delay_cost_scale_packets=delay_cost_scale_packets)
        obs = per_uav_obs(state)
        nobs = per_uav_obs(next_state)
        cur = cur_mask.to(torch.float32)
        cont = next_mask.to(torch.float32) * not_done
        r_local = r_local + self.gamma * cont * phi_post - phi_pre
        with torch.no_grad():
            _, s2, h2, v2 = self.actor_target(nobs)
            noise = (torch.randn((*s2.shape, 3), device=s2.device) * self.policy_noise).clamp(
                -self.noise_clip, self.noise_clip)
            s2 = (s2 + noise[..., 0]).clamp(-1, 1)
            h2 = torch.remainder(h2 + noise[..., 1] + 1.0, 2.0) - 1.0
            v2 = (v2 + noise[..., 2]).clamp(-1, 1)
            joint2 = torch.stack((s2, h2, v2), dim=-1).reshape(s2.shape[0], -1)
            # UAVs outside the policy (Search, gateway) appear as hovering, exactly as in the replayed actions
            a2 = _mask_feats(action_features_from_joint(joint2), next_mask.bool())
            all2 = _same_joint(a2)
            tq = torch.min(self.critic_1_target(nobs, a2, next_state, all2),
                           self.critic_2_target(nobs, a2, next_state, all2))
            y = r_local + self.gamma * cont * tq
        af = action_features_from_joint(action)
        all_af = _same_joint(af)
        denom = cur.sum().clamp(min=1.0)
        loss1 = (cur * (self.critic_1(obs, af, state, all_af) - y) ** 2).sum() / denom
        loss2 = (cur * (self.critic_2(obs, af, state, all_af) - y) ** 2).sum() / denom
        self.critic_1_optimizer.zero_grad(set_to_none=True)
        loss1.backward()
        self.critic_1_optimizer.step()
        self.critic_2_optimizer.zero_grad(set_to_none=True)
        loss2.backward()
        self.critic_2_optimizer.step()
        self.num_critic_update_iteration += 1
        self.num_training += 1
        actor_updated = False
        actor_loss_value = None
        if self.num_critic_update_iteration % self.policy_delay == 0:
            if actor_enabled:
                feats, _, _, _ = self.actor(obs)
                own = torch.eye(NUM, device=feats.device, dtype=torch.bool).view(1, NUM, NUM, 1)
                # joint[b, i] = replayed joint action with UAV i's slot replaced by pi(o_i)
                joint = torch.where(own, feats.unsqueeze(1), all_af.detach())
                actor_loss = -(cur * self.critic_1(obs, feats, state, joint)).sum() / denom
                self.actor_optimizer.zero_grad(set_to_none=True)
                actor_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 5.0)
                self.actor_optimizer.step()
                actor_loss_value = float(actor_loss.detach().cpu())
                with torch.no_grad():
                    for p, tp in zip(self.actor.parameters(), self.actor_target.parameters()):
                        tp.data.mul_(1.0 - self.tau).add_(self.tau * p.data)
                self.num_target_actor_update_iteration += 1
                self.num_actor_update_iteration += 1
                actor_updated = True
            with torch.no_grad():
                for net, tnet in ((self.critic_1, self.critic_1_target), (self.critic_2, self.critic_2_target)):
                    for p, tp in zip(net.parameters(), tnet.parameters()):
                        tp.data.mul_(1.0 - self.tau).add_(self.tau * p.data)
            self.num_target_critic_update_iteration += 1
        self.last_joint_update = {
            "critic_1_loss": float(loss1.detach().cpu()),
            "critic_2_loss": float(loss2.detach().cpu()),
            "actor_loss": actor_loss_value,
            "actor_updated": actor_updated,
            "mean_local_reward_active": float(((cur * r_local).sum() / denom).detach().cpu()),
        }
        return actor_updated


# ---------------------------------------------------------------------------------------------
# VERIFICATION-ONLY ablation: conventional independent learning with the TEAM reward.
# Enabled by UAV_VERIFY_MARL=itd3_team. Identical to FactoredTD3 (shared per-UAV actor and
# critic on o_i, per-UAV TD, same masks and gamma) except that every active UAV's critic is
# trained on the same team reward R (original Dinkelbach - penalties - mu*V/10); no attribution,
# no shaping. Implemented as an adapter so FactoredTD3.update_joint itself is unchanged.
# ---------------------------------------------------------------------------------------------
class _TeamRewardAdapter:
    _NAMES = ("beta_search", "beta_vs", "beta_com", "reward_mode", "task_potential_enabled",
              "c10_penalty_enabled", "td3_delay_cost_enabled", "mu_delay", "delay_cost_scale_packets")

    def __init__(self, replay, gamma, kwargs):
        self.replay = replay
        self.gamma = gamma
        self.kwargs = {k: kwargs[k] for k in self._NAMES if k in kwargs}

    def sample_factored(self, batch_size, current_lambda, mu_delay=0.0, delay_cost_scale_packets=10.0):
        state, action, next_state, reward, not_done, cur_mask, next_mask = self.replay.sample(
            batch_size=batch_size, current_lambda=current_lambda, gamma=self.gamma,
            include_movement_masks=True, **self.kwargs)
        team = reward.expand(-1, NUM).contiguous()          # (B,1) -> same R for every UAV
        zeros = torch.zeros_like(team)
        return state, action, next_state, not_done, cur_mask, next_mask, team, zeros, zeros


class IndependentTeamTD3(FactoredTD3):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.verify_factored = False
        self.verify_marl = "itd3_team"

    def update_joint(self, replay_memory, current_lambda, batch_size=64, actor_enabled=True, **kwargs):
        adapter = _TeamRewardAdapter(replay_memory, self.gamma, kwargs)
        return super().update_joint(adapter, current_lambda, batch_size=batch_size,
                                    actor_enabled=actor_enabled, **kwargs)
