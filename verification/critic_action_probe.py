"""Read-only probe: is the critic's action dependence state-specific, and does it rank actions correctly?

usage: python critic_action_probe.py RUN_DIR EPISODE [sin_cos]
Uses replay states from checkpoints/full/ep_XXXX and critic_1/actor from checkpoints/models/ep_XXXX.

1) Gradient structure: g(s) = dQ1/da at a = pi(s), active-UAV heading components.
   state_independence = ||mean_s g|| / mean_s ||g||   (1.0 => same gradient in every state)
   target_sensitivity = corr( dQ/dtheta_i , sin(bearing_i - theta_i) ) over active UAVs
       (> 0 means the critic believes turning toward the UAV's own target raises Q)
2) Action ranking in the same states. Ground truth from fixed evaluations:
       goto150 (~216 bit/J) > hover (~193-199) ~= random (~187-193) > actor (~133-137)
"""
import math
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

run, ep = sys.argv[1], int(sys.argv[2])
encoding = sys.argv[3] if len(sys.argv) > 3 else "raw_heading"
z = np.load(os.path.join(run, "checkpoints", "full", f"ep_{ep:04d}", "joint_replay.npz"))
rng = np.random.default_rng(0)
idx = np.sort(rng.choice(z["state"].shape[0], size=3000, replace=False))
S = torch.from_numpy(z["state"][idx])
mask = torch.from_numpy(z["current_movement_mask"][idx].astype(bool))
L = 17
loc = z["state"][idx][:, :16 * L].reshape(-1, 16, L)
fov = loc[..., 1] > 0.5
pos = loc[..., 4:6] * 1000
tgt = np.where(fov[..., None], loc[..., 10:12], loc[..., 13:15]) * 1000
bearing = np.arctan2(tgt[..., 1] - pos[..., 1], tgt[..., 0] - pos[..., 0])
dist = np.linalg.norm(tgt - pos, axis=-1)


class MLP(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.l1, self.l2, self.l3, self.l4, self.l5 = (nn.Linear(i, 256), nn.Linear(256, 256), nn.Linear(256, 256),
                                                       nn.Linear(256, 256), nn.Linear(256, o))

    def forward(self, x):
        for layer in (self.l1, self.l2, self.l3, self.l4):
            x = F.relu(layer(x))
        return self.l5(x)


def enc(a):
    if encoding != "sin_cos":
        return a
    b = a.reshape(*a.shape[:-1], -1, 3)
    ang = b[..., 1] * math.pi
    return torch.stack((b[..., 0], torch.sin(ang), torch.cos(ang), b[..., 2]), -1).reshape(*a.shape[:-1], -1)


m = torch.load(os.path.join(run, "checkpoints", "models", f"ep_{ep:04d}", "models.pt"), map_location="cpu",
               weights_only=False)["td3"]
critic = MLP(619 + (64 if encoding == "sin_cos" else 48), 1)
critic.load_state_dict(m["critic_1"])
actor = MLP(619, 48)
actor.load_state_dict(m["actor"])
hover = torch.tensor([-1.0, 0.0, 0.0])


def masked(a):
    b = a.reshape(-1, 16, 3).clone()
    b[~mask] = hover
    return b.reshape(-1, 48)


def q(a):
    with torch.no_grad():
        return critic(torch.cat([S, enc(a)], 1))[:, 0].numpy()


with torch.no_grad():
    a_pi = masked(torch.tanh(actor(S)))

# 1) gradient structure
a = a_pi.clone().requires_grad_(True)
critic(torch.cat([S, enc(a)], 1)).sum().backward()
g = a.grad.reshape(-1, 16, 3).numpy()
act = mask.numpy() & (dist > 30)
gh = np.where(act, g[..., 1], 0.0).reshape(len(idx), -1)
state_independence = np.linalg.norm(gh.mean(0)) / np.mean(np.linalg.norm(gh, axis=1))
theta = a_pi.reshape(-1, 16, 3)[..., 1].numpy() * np.pi
target_sensitivity = np.corrcoef(g[..., 1][act], np.sin(bearing - theta)[act])[0, 1]
gs = np.where(act, g[..., 0], 0.0).reshape(len(idx), -1)
print(f"heading-gradient state independence {state_independence:.3f} (1=identical in all states) | "
      f"speed-gradient state independence {np.linalg.norm(gs.mean(0)) / np.mean(np.linalg.norm(gs, axis=1)):.3f}")
print(f"target sensitivity corr(dQ/dheading, sin(bearing-heading)) = {target_sensitivity:+.3f} (>0: critic favors turning toward own target)")

# 2) action ranking
goto = np.tile(np.array([-1.0, 0.0, 0.0], dtype=np.float32), (len(idx), 16, 1))
far = act & (dist > 150)
goto[..., 0] = np.where(far, 0.0, -1.0)        # 5 m/s toward target if farther than 150 m
h = bearing / np.pi
h = np.where(h >= 1.0, h - 2.0, h)
goto[..., 1] = np.where(far, h, 0.0)
away = goto.copy()
away[..., 1] = np.where(far, ((h + 2.0) % 2.0) - 1.0, 0.0)   # same speed, opposite direction
candidates = {
    "actor pi(s)": a_pi,
    "hover": masked(torch.tensor(np.tile(np.array([-1.0, 0.0, 0.0], np.float32), (len(idx), 16, 1)).reshape(-1, 48))),
    "uniform random": masked(torch.from_numpy(rng.uniform(-1, 1, (len(idx), 48)).astype(np.float32))),
    "goto150 (toward target)": masked(torch.from_numpy(goto.reshape(-1, 48))),
    "same speed, away from target": masked(torch.from_numpy(away.reshape(-1, 48))),
}
qs = {k: q(v) for k, v in candidates.items()}
base = qs["actor pi(s)"]
print("critic mean Q per candidate (and fraction of states where it beats actor):")
for k, v in qs.items():
    print(f"   {k:<30s} Q {v.mean():10.2f}   beats actor in {np.mean(v > base):.2f}")
print(f"   goto150 > away-from-target in {np.mean(qs['goto150 (toward target)'] > qs['same speed, away from target']):.2f} of states")

# Per-UAV, distance-binned comparison (same definition as the factored probe): move ONE FOV UAV
# at 5 m/s toward vs away from its ROI, every other UAV keeps the actor action.
rows = []
base_pi = a_pi.reshape(-1, 16, 3).numpy()
for u in range(16):
    sel_states = np.flatnonzero(act[:, u] & fov[:, u])
    if len(sel_states) == 0:
        continue
    tw = base_pi[sel_states].copy()
    aw = base_pi[sel_states].copy()
    hb = bearing[sel_states, u] / np.pi
    tw[:, u, 0] = aw[:, u, 0] = 0.0          # 5 m/s
    tw[:, u, 2] = aw[:, u, 2] = 0.0          # no climb
    tw[:, u, 1] = np.where(hb >= 1.0, hb - 2.0, hb)
    aw[:, u, 1] = ((hb + 2.0) % 2.0) - 1.0
    st = S[sel_states]
    with torch.no_grad():
        qt = critic(torch.cat([st, enc(torch.from_numpy(tw.reshape(len(sel_states), -1)))], 1))[:, 0].numpy()
        qa = critic(torch.cat([st, enc(torch.from_numpy(aw.reshape(len(sel_states), -1)))], 1))[:, 0].numpy()
    for k, s_idx in enumerate(sel_states):
        rows.append((dist[s_idx, u], qt[k] > qa[k], np.cos(np.pi * base_pi[s_idx, u, 1] - bearing[s_idx, u])))
rows = np.asarray(rows, dtype=float)
for lo, hi in ((0, 80), (80, 200), (200, 300), (300, 2000)):
    sel = (rows[:, 0] >= lo) & (rows[:, 0] < hi)
    if sel.sum() >= 30:
        print(f"   FOV UAVs {lo:4d}-{hi:4d} m from ROI (n={int(sel.sum())}): toward>away {rows[sel, 1].mean():.2f} | "
              f"actor toward-cos {rows[sel, 2].mean():+.3f}")
