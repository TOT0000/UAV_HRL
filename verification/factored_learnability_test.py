"""Sanity check (run with cwd = UAV_HRL_verify): can the shared per-UAV critic architecture learn
a target-direction effect from per-UAV rewards, and does the probe detect it?

Real replay states; uniform random actions (as in warmup); synthetic per-UAV reward:
    r_i = -(|p_i + v_i*1s - target_i| - |p_i - target_i|) / 10 m   + N(0, sigma)
for active FOV/COM UAVs. One-step (gamma=0) critic regression, then the same probes:
    target sensitivity = corr(dQ/dheading, sin(bearing - heading))
    toward > away fraction.
usage: python factored_learnability_test.py REPLAY_NPZ [noise_sigma]
"""
import math
import sys

import numpy as np
import torch

from factored_td3 import SharedCritic, action_features_from_joint, per_uav_obs

npz, sigma = sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
dev = "cuda" if torch.cuda.is_available() else "cpu"
z = np.load(npz)
S = torch.from_numpy(z["state"]).to(dev)
M = torch.from_numpy(z["current_movement_mask"].astype(np.float32)).to(dev)
L = 17
loc = S[:, :16 * L].reshape(-1, 16, L)
fov = loc[..., 1:2]
pos = loc[..., 4:6] * 1000
tgt = torch.where(fov > 0.5, loc[..., 10:12], loc[..., 13:15]) * 1000
g = torch.Generator(device=dev).manual_seed(0)
critic = SharedCritic().to(dev)
opt = torch.optim.Adam(critic.parameters(), lr=3e-4)
n = S.shape[0]


def reward(idx, a):
    blocks = a.reshape(-1, 16, 3)
    v = (blocks[..., 0] + 1) / 2 * 10
    ang = blocks[..., 1] * math.pi
    newpos = pos[idx] + torch.stack((v * torch.cos(ang), v * torch.sin(ang)), -1)
    gain = (newpos - tgt[idx]).norm(dim=-1) - (pos[idx] - tgt[idx]).norm(dim=-1)
    return -gain / 10.0 + sigma * torch.randn(gain.shape, device=dev, generator=g)


for step in range(4000):
    idx = torch.randint(0, n, (64,), device=dev, generator=g)
    a = torch.rand((64, 48), device=dev, generator=g) * 2 - 1
    q = critic(per_uav_obs(S[idx]), action_features_from_joint(a))
    m = M[idx]
    loss = (m * (q - reward(idx, a)) ** 2).sum() / m.sum().clamp(min=1)
    opt.zero_grad()
    loss.backward()
    opt.step()

idx = torch.randint(0, n, (3000,), device=dev, generator=g)
a = (torch.rand((3000, 48), device=dev, generator=g) * 2 - 1).requires_grad_(True)
critic(per_uav_obs(S[idx]), action_features_from_joint(a)).sum().backward()
grad_h = a.grad.reshape(-1, 16, 3)[..., 1]
theta = a.detach().reshape(-1, 16, 3)[..., 1] * math.pi
d = tgt[idx] - pos[idx]
bearing = torch.atan2(d[..., 1], d[..., 0])
act = (M[idx] > 0.5) & (d.norm(dim=-1) > 30)
sens = np.corrcoef(grad_h[act].cpu().numpy(), torch.sin(bearing - theta)[act].cpu().numpy())[0, 1]
with torch.no_grad():
    base = torch.zeros((3000, 16, 3), device=dev)
    base[..., 0] = 0.0
    toward = base.clone()
    toward[..., 1] = bearing / math.pi
    away = base.clone()
    away[..., 1] = torch.remainder(bearing / math.pi + 2.0, 2.0) - 1.0
    obs = per_uav_obs(S[idx])
    qt = critic(obs, action_features_from_joint(toward.reshape(3000, -1)))
    qa = critic(obs, action_features_from_joint(away.reshape(3000, -1)))
frac = (qt > qa)[act].float().mean().item()
print(f"noise sigma={sigma}: final loss {loss.item():.3f} | target sensitivity {sens:+.3f} | toward>away {frac:.2f}")
