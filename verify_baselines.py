"""VERIFICATION-ONLY movement-layer baselines that replace only the learning architecture of the final version.

Both receive the same per-UAV local rewards, penalties, delay dual and Dinkelbach lambda as FactoredTD3 and are
selected with UAV_VERIFY_MARL (UAV_VERIFY_FACTORED=1 must stay on so the replay keeps the per-UAV rewards).

central_td3 (UAV_VERIFY_MARL=central_td3) -- single-agent TD3
    One actor maps the global state (619) plus the connectivity features of all 16 UAVs (160) to the joint
    action of all UAVs; one pair of critics Q(s, a_1..a_16) is trained on the team reward, i.e. the sum of the
    16 per-UAV rewards. Networks use the 4 x 256 layout of the project's original centralized TD3.

mappo (UAV_VERIFY_MARL=mappo) -- MAPPO
    Shared Gaussian actor pi(a_i | o_i) on the same 45-d observation as FactoredTD3 and a shared value function
    V(o_i, s) on the UAV's observation plus the global state (agent-specific global state). One on-policy update
    per episode with GAE, the PPO clipped objective, value normalisation and the MAPPO default hyperparameters.
    Each UAV's trajectory ends when it leaves the policy (role change), as in the TD3 targets.
"""
import copy
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from centralized_movement import project_action_domain
from factored_td3 import (
    ACT_FEAT, NUM, OBS_DIM, FactoredTD3, SharedActor, _mask_feats, action_features_from_joint,
    connectivity_features, per_uav_obs,
)
from movement_feature_schema import LOCAL_MOVEMENT_DIM
from td3 import device

GLOBAL_STATE_DIM = 619
CENTRAL_INPUT_DIM = GLOBAL_STATE_DIM + NUM * 10


def _mlp(inputs, outputs, layers, width=256):
    sizes = [inputs] + [width] * layers
    blocks = []
    for a, b in zip(sizes, sizes[1:]):
        blocks += [nn.Linear(a, b), nn.ReLU()]
    return nn.Sequential(*blocks, nn.Linear(sizes[-1], outputs))


def _heads(out):
    """(..., 4) raw outputs -> the same (features, speed, heading, vertical) as SharedActor."""
    s = torch.tanh(out[..., 0])
    direction = out[..., 1:3]
    unit = direction / (direction.norm(dim=-1, keepdim=True) + 1e-6)
    vz = torch.tanh(out[..., 3])
    v = (s + 1.0) / 2.0
    feats = torch.stack((s, v * unit[..., 0], v * unit[..., 1], vz), dim=-1)
    heading = torch.atan2(unit[..., 1], unit[..., 0]) / math.pi
    return feats, s, heading, vz


def central_input(state):
    local = state[:, : NUM * LOCAL_MOVEMENT_DIM].reshape(state.shape[0], NUM, LOCAL_MOVEMENT_DIM)
    return torch.cat([state, connectivity_features(local).reshape(state.shape[0], -1)], dim=-1)


class CentralActor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = _mlp(CENTRAL_INPUT_DIM, NUM * 4, layers=4)

    def forward(self, x):
        return _heads(self.net(x).reshape(x.shape[0], NUM, 4))


class CentralCriticQ(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = _mlp(CENTRAL_INPUT_DIM + NUM * ACT_FEAT, 1, layers=4)

    def forward(self, x, joint_feats):
        return self.net(torch.cat([x, joint_feats.reshape(x.shape[0], -1)], dim=-1))[..., 0]


def _explore(agent, actor_action, add_noise, noise_std):
    raw = actor_action.copy()
    if add_noise:
        std = 0.1 if noise_std is None else float(noise_std)
        noise = agent.rng_streams.numpy("movement_exploration").normal(0, std, size=raw.shape)
        raw = raw + noise
    else:
        noise = np.zeros_like(raw)
    return raw, noise


class CentralTD3(FactoredTD3):
    """Single-agent TD3 over the joint action of all UAVs (team reward = sum of the per-UAV rewards)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.actor = CentralActor().to(device)
        self.critic_1 = CentralCriticQ().to(device)
        self.critic_2 = CentralCriticQ().to(device)
        self.actor_target = copy.deepcopy(self.actor)
        self.critic_1_target = copy.deepcopy(self.critic_1)
        self.critic_2_target = copy.deepcopy(self.critic_2)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=1e-4)
        self.critic_1_optimizer = torch.optim.Adam(self.critic_1.parameters(), lr=3e-4)
        self.critic_2_optimizer = torch.optim.Adam(self.critic_2.parameters(), lr=3e-4)
        self.verify_marl = "central_td3"

    def select_action(self, state, episode=0, add_noise=True, noise_std=None, mean_bias=None,
                      mean_bias_provider=None, mean_bias_bound=None, return_diagnostics=False):
        if mean_bias is not None or mean_bias_provider is not None:
            raise ValueError("central TD3 baseline does not support exploration mean bias")
        st = torch.as_tensor(np.asarray(state, dtype=np.float32).reshape(1, -1), device=device)
        with torch.no_grad():
            _, s, heading, vz = self.actor(central_input(st))
        actor_action = torch.stack((s, heading, vz), dim=-1).reshape(-1).cpu().numpy().astype(np.float32)
        raw, noise = _explore(self, actor_action, add_noise, noise_std)
        projected = project_action_domain(raw.astype(np.float32))
        if return_diagnostics:
            return projected, {"actor_action": actor_action, "mean_bias": np.zeros_like(raw),
                               "mean_bias_bound": None, "gaussian_noise": noise.astype(np.float32),
                               "pre_projection_action": raw.astype(np.float32)}
        return projected

    def update_joint(self, replay_memory, current_lambda, batch_size=64, actor_enabled=True,
                     td3_delay_cost_enabled=False, mu_delay=0.0, delay_cost_scale_packets=10.0, **_ignored):
        (state, action, next_state, not_done, cur_mask, next_mask, r_local,
         phi_pre, phi_post) = replay_memory.sample_factored(
            batch_size, current_lambda,
            mu_delay=(float(mu_delay) if td3_delay_cost_enabled else 0.0),
            delay_cost_scale_packets=delay_cost_scale_packets)
        cont = next_mask.to(torch.float32) * not_done
        team = (r_local + self.gamma * cont * phi_post - phi_pre).sum(dim=1)     # team reward
        nd = not_done[:, 0]
        x, nx = central_input(state), central_input(next_state)
        with torch.no_grad():
            _, s2, h2, v2 = self.actor_target(nx)
            noise = (torch.randn((*s2.shape, 3), device=s2.device) * self.policy_noise).clamp(
                -self.noise_clip, self.noise_clip)
            s2 = (s2 + noise[..., 0]).clamp(-1, 1)
            h2 = torch.remainder(h2 + noise[..., 1] + 1.0, 2.0) - 1.0
            v2 = (v2 + noise[..., 2]).clamp(-1, 1)
            a2 = _mask_feats(action_features_from_joint(
                torch.stack((s2, h2, v2), dim=-1).reshape(s2.shape[0], -1)), next_mask.bool())
            tq = torch.min(self.critic_1_target(nx, a2), self.critic_2_target(nx, a2))
            y = team + self.gamma * nd * tq
        af = action_features_from_joint(action)        # replayed actions are already hover for inactive UAVs
        loss1 = F.mse_loss(self.critic_1(x, af), y)
        loss2 = F.mse_loss(self.critic_2(x, af), y)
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
                feats = _mask_feats(self.actor(x)[0], cur_mask.bool())
                actor_loss = -self.critic_1(x, feats).mean()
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
                                  "actor_loss": actor_loss_value, "actor_updated": actor_updated,
                                  "mean_team_reward": float(team.mean().detach().cpu())}
        return actor_updated


# ---------------------------------------------------------------------------------------------------------------
# MAPPO
# ---------------------------------------------------------------------------------------------------------------
MAPPO_LR = 5e-4
MAPPO_CLIP = 0.2
MAPPO_EPOCHS = 10
MAPPO_MINIBATCHES = 1
MAPPO_ENTROPY = 0.01
MAPPO_VALUE_COEF = 1.0
MAPPO_HUBER_DELTA = 10.0
MAPPO_GAE_LAMBDA = 0.95
MAPPO_MAX_GRAD_NORM = 10.0
EPISODE_STEPS = 500


class GaussianActor(nn.Module):
    """SharedActor mean (speed, heading, vertical) with a state-independent learned log standard deviation."""

    def __init__(self):
        super().__init__()
        self.net = SharedActor()
        # UAV_VERIFY_MAPPO_INIT_STD (default 1.0, the MAPPO default) sets the initial standard deviation.
        import os
        init_std = float(os.environ.get("UAV_VERIFY_MAPPO_INIT_STD", "1.0"))
        self.log_std = nn.Parameter(torch.full((3,), math.log(init_std)))

    def forward(self, obs):
        return self.net(obs)

    def mean(self, obs):
        _, s, heading, vz = self.net(obs)
        return torch.stack((s, heading, vz), dim=-1)

    def distribution(self, obs):
        return torch.distributions.Normal(self.mean(obs), self.log_std.exp().expand(3))


class AgentValue(nn.Module):
    """V(o_i, s) with running value normalisation (MAPPO ValueNorm)."""

    def __init__(self):
        super().__init__()
        self.net = _mlp(OBS_DIM + GLOBAL_STATE_DIM, 1, layers=2)
        self.register_buffer("ret_mean", torch.zeros(()))
        self.register_buffer("ret_sq", torch.ones(()))
        self.register_buffer("ret_debias", torch.zeros(()))

    def forward(self, obs, state):
        b = obs.shape[0]
        return self.net(torch.cat([obs, state.unsqueeze(1).expand(b, NUM, GLOBAL_STATE_DIM)], dim=-1))[..., 0]

    def stats(self):
        d = self.ret_debias.clamp(min=1e-5)
        mean, sq = self.ret_mean / d, self.ret_sq / d
        return mean, (sq - mean ** 2).clamp(min=1e-2).sqrt()

    def update_stats(self, returns, beta=0.99999):
        with torch.no_grad():
            self.ret_mean.mul_(beta).add_((1 - beta) * returns.mean())
            self.ret_sq.mul_(beta).add_((1 - beta) * (returns ** 2).mean())
            self.ret_debias.mul_(beta).add_(1 - beta)

    def denormalize(self, values):
        mean, std = self.stats()
        return values * std + mean

    def normalize(self, values):
        mean, std = self.stats()
        return (values - mean) / std


class MAPPO(FactoredTD3):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.actor = GaussianActor().to(device)
        self.critic_1 = AgentValue().to(device)
        self.critic_2 = copy.deepcopy(self.critic_1)            # unused; kept for the checkpoint layout
        self.actor_target = copy.deepcopy(self.actor)
        self.critic_1_target = copy.deepcopy(self.critic_1)
        self.critic_2_target = copy.deepcopy(self.critic_2)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=MAPPO_LR, eps=1e-5)
        self.critic_1_optimizer = torch.optim.Adam(self.critic_1.parameters(), lr=MAPPO_LR, eps=1e-5)
        self.critic_2_optimizer = torch.optim.Adam(self.critic_2.parameters(), lr=MAPPO_LR, eps=1e-5)
        self.verify_marl = "mappo"
        self.rollout_raw = []        # pre-projection sampled actions of the current episode, one per step
        self.ppo_updates = 0
        import os
        # UAV_VERIFY_MAPPO_ENTROPY (default 0.01, the MAPPO default) sets the entropy coefficient.
        self.entropy_coef = float(os.environ.get("UAV_VERIFY_MAPPO_ENTROPY", str(MAPPO_ENTROPY)))
        self.skipped_rollouts = 0

    def select_action(self, state, episode=0, add_noise=True, noise_std=None, mean_bias=None,
                      mean_bias_provider=None, mean_bias_bound=None, return_diagnostics=False):
        """Training: sample from the policy and remember the raw sample for the update. Evaluation: the mean.
        The TD3 exploration schedule (noise_std) is not used: MAPPO explores with its learned std."""
        if mean_bias is not None or mean_bias_provider is not None:
            raise ValueError("MAPPO baseline does not support exploration mean bias")
        st = torch.as_tensor(np.asarray(state, dtype=np.float32).reshape(1, -1), device=device)
        with torch.no_grad():
            obs = per_uav_obs(st)
            mean = self.actor.mean(obs)[0]
            raw = (self.actor.distribution(obs).sample()[0] if add_noise else mean)
        mean_np = mean.reshape(-1).cpu().numpy().astype(np.float32)
        raw_np = raw.reshape(-1).cpu().numpy().astype(np.float32)
        if add_noise:
            self.rollout_raw.append(raw_np.copy())
        projected = project_action_domain(raw_np)
        if return_diagnostics:
            return projected, {"actor_action": mean_np, "mean_bias": np.zeros_like(raw_np),
                               "mean_bias_bound": None, "gaussian_noise": (raw_np - mean_np),
                               "pre_projection_action": raw_np}
        return projected

    def _episode_rows(self, replay):
        size = int(replay.size)
        last = (int(replay.ptr) - 1) % int(replay.max_size)
        if size < EPISODE_STEPS or float(replay.not_done[last, 0]) != 0.0:
            return None
        rows = (np.arange(last - EPISODE_STEPS + 1, last + 1)) % int(replay.max_size)
        steps = replay.td3_step[rows, 0] if hasattr(replay, "td3_step") else None
        episodes = replay.episode_id[rows, 0] if hasattr(replay, "episode_id") else None
        if steps is not None and not (np.array_equal(steps, np.arange(EPISODE_STEPS))
                                      and len(set(episodes.tolist())) == 1):
            raise RuntimeError("MAPPO rollout rows are not one complete episode in order")
        return rows

    def update_joint(self, replay_memory, current_lambda, batch_size=64, actor_enabled=True,
                     td3_delay_cost_enabled=False, mu_delay=0.0, delay_cost_scale_packets=10.0, **_ignored):
        rows = self._episode_rows(replay_memory)
        if rows is None:
            return False
        raw_actions = self.rollout_raw
        self.rollout_raw = []
        if len(raw_actions) != EPISODE_STEPS:
            # the episode was (partly) collected by the warm-up random behaviour, not by this policy
            self.skipped_rollouts += 1
            return False
        r = replay_memory
        mu = float(mu_delay) if td3_delay_cost_enabled else 0.0
        reward = (r.verify_local_bits[rows] - r.verify_local_com_pen[rows]
                  - float(current_lambda) * r.verify_local_energy[rows]
                  - mu * r.verify_local_viol[rows] / float(delay_cost_scale_packets)).astype(np.float32)
        to = lambda a: torch.as_tensor(np.ascontiguousarray(a), device=device)
        state, next_state = to(r.state[rows]), to(r.next_state[rows])
        cur = to(r.current_movement_mask[rows]).to(torch.float32)
        cont = to(r.next_movement_mask[rows]).to(torch.float32) * to(r.not_done[rows])
        reward = to(reward) + self.gamma * cont * to(r.verify_phi_post[rows]) - to(r.verify_phi_pre[rows])
        raw = to(np.stack(raw_actions)).reshape(EPISODE_STEPS, NUM, 3)
        obs, next_obs = per_uav_obs(state), per_uav_obs(next_state)
        with torch.no_grad():
            old_logp = self.actor.distribution(obs).log_prob(raw).sum(-1)
            value = self.critic_1.denormalize(self.critic_1(obs, state))
            next_value = self.critic_1.denormalize(self.critic_1(next_obs, next_state))
            delta = reward + self.gamma * cont * next_value - value
            adv = torch.zeros_like(delta)
            running = torch.zeros(NUM, device=device)
            for t in range(EPISODE_STEPS - 1, -1, -1):
                running = delta[t] + self.gamma * MAPPO_GAE_LAMBDA * cont[t] * running
                adv[t] = running
            returns = adv + value
            active = cur > 0
            self.critic_1.update_stats(returns[active])
            target = self.critic_1.normalize(returns)
            a_mean, a_std = adv[active].mean(), adv[active].std().clamp(min=1e-5)
            adv = (adv - a_mean) / a_std
        index = torch.nonzero(active.reshape(-1))[:, 0]
        flat = lambda x: x.reshape(EPISODE_STEPS * NUM, *x.shape[2:])
        obs_f, raw_f, oldlp_f, adv_f, tgt_f = (flat(obs), flat(raw), flat(old_logp), flat(adv), flat(target))
        state_rep = state.repeat_interleave(NUM, dim=0)
        stats = []
        for _ in range(MAPPO_EPOCHS):
            perm = index[torch.randperm(index.numel(), device=device)]
            for chunk in perm.chunk(MAPPO_MINIBATCHES):
                dist = self.actor.distribution(obs_f[chunk])
                logp = dist.log_prob(raw_f[chunk]).sum(-1)
                ratio = (logp - oldlp_f[chunk]).exp()
                a = adv_f[chunk]
                policy_loss = -torch.min(ratio * a, ratio.clamp(1 - MAPPO_CLIP, 1 + MAPPO_CLIP) * a).mean()
                entropy = dist.entropy().sum(-1).mean()
                self.actor_optimizer.zero_grad(set_to_none=True)
                (policy_loss - self.entropy_coef * entropy).backward()
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), MAPPO_MAX_GRAD_NORM)
                self.actor_optimizer.step()
                v = self.critic_1.net(torch.cat([obs_f[chunk], state_rep[chunk]], dim=-1))[..., 0]
                value_loss = F.huber_loss(v, tgt_f[chunk], delta=MAPPO_HUBER_DELTA)
                self.critic_1_optimizer.zero_grad(set_to_none=True)
                (MAPPO_VALUE_COEF * value_loss).backward()
                torch.nn.utils.clip_grad_norm_(self.critic_1.parameters(), MAPPO_MAX_GRAD_NORM)
                self.critic_1_optimizer.step()
                stats.append((policy_loss.item(), value_loss.item(), entropy.item(),
                              float(((ratio - 1).abs() > MAPPO_CLIP).float().mean())))
                self.num_critic_update_iteration += 1
                self.num_actor_update_iteration += 1
                self.num_training += 1
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.critic_1_target.load_state_dict(self.critic_1.state_dict())
        self.num_target_actor_update_iteration += 1
        self.num_target_critic_update_iteration += 1
        self.ppo_updates += 1
        s = np.mean(stats, axis=0)
        self.last_joint_update = {"critic_1_loss": float(s[1]), "critic_2_loss": float(s[1]),
                                  "actor_loss": float(s[0]), "actor_updated": True, "entropy": float(s[2]),
                                  "clip_fraction": float(s[3]), "policy_std": self.actor.log_std.exp().tolist(),
                                  "active_samples": int(index.numel())}
        return True
