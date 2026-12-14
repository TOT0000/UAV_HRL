"""Read-only checkpoint diagnostics, identical metrics for every run.

usage: python checkpoint_diagnostics.py RUN_DIR EPISODE
Needs checkpoints/full/ep_XXXX/{joint_replay.npz,metadata.json} and checkpoints/models/ep_XXXX/models.pt.
Reports: reward composition, actor saturation, critic calibration vs realized return
(discounted with the run's own gamma), corr(Q, EE-only return), FOV/COM target distance trend.
"""
import json
import math
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

run, episode = sys.argv[1], int(sys.argv[2])
full = os.path.join(run, "checkpoints", "full", f"ep_{episode:04d}")
models = os.path.join(run, "checkpoints", "models", f"ep_{episode:04d}", "models.pt")
meta = json.load(open(os.path.join(full, "metadata.json"), encoding="utf-8"))


def find(d, key):
    if isinstance(d, dict):
        if key in d:
            return d[key]
        for v in d.values():
            r = find(v, key)
            if r is not None:
                return r
    return None


lam = float(find(meta, "current_dinkelbach_lambda"))
delay = find(meta, "td3_delay_cost_state") or {}
mu = float(delay.get("current_mu_delay", 0.0)) if delay.get("enabled", True) else 0.0
delay_enabled = bool(find(meta, "td3_delay_cost_enabled")) if find(meta, "td3_delay_cost_enabled") is not None else bool(delay.get("enabled", True))
if not delay_enabled:
    mu = 0.0
gamma = float(find(meta, "movement_agent_gamma"))
encoding = find(meta, "movement_critic_action_encoding") or "raw_heading"
print(f"run={os.path.basename(run)} ep={episode} gamma={gamma} lambda={lam:.4e} mu_used={mu:.4f} "
      f"delay_enabled={delay_enabled} encoding={encoding}")

z = np.load(os.path.join(full, "joint_replay.npz"))
size = z["state"].shape[0]
total = episode * 500
ptr = total % size if total >= size else 0
order = np.concatenate([np.arange(ptr, size), np.arange(0, ptr)]) if total >= size else np.arange(size)
S = z["state"][order]
A = z["action"][order]
mask = z["current_movement_mask"][order].astype(bool)
nd = z["not_done"][order, 0]
mbit = z["delivered_mbits"][order, 0].astype(np.float64)
energy = z["total_mobility_energy"][order, 0].astype(np.float64)
dink = mbit - lam * energy
delay_term = mu * z["deadline_violated_count"][order, 0].astype(np.float64) / 10.0
pen = z["c9_penalty"][order, 0].astype(np.float64) + z["com_range_penalty"][order, 0].astype(np.float64)
reward = dink - pen - delay_term
var = {"EE(dinkelbach)": dink.var(), "penalties": pen.var(), "delay": delay_term.var()}
tot = sum(var.values())
print("reward variance share:", {k: round(v / tot, 3) for k, v in var.items()},
      f"| mean reward {reward.mean():.3f}")

rtg = np.zeros(size)
rtg_d = np.zeros(size)
acc = acc_d = 0.0
for i in range(size - 1, -1, -1):
    if nd[i] == 0:
        acc = acc_d = 0.0
    acc = reward[i] + gamma * acc
    acc_d = dink[i] + gamma * acc_d
    rtg[i], rtg_d[i] = acc, acc_d


class MLP(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.l1, self.l2, self.l3, self.l4, self.l5 = (nn.Linear(i, 256), nn.Linear(256, 256),
                                                       nn.Linear(256, 256), nn.Linear(256, 256), nn.Linear(256, o))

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


m = torch.load(models, map_location="cpu", weights_only=False)["td3"]
adim = 64 if encoding == "sin_cos" else 48
critic = MLP(619 + adim, 1)
critic.load_state_dict(m["critic_1"])
actor = MLP(619, 48)
actor.load_state_dict(m["actor"])
start = int(np.argmax(nd == 0)) + 1
sl = slice(start, size)
with torch.no_grad():
    q = np.concatenate([critic(torch.cat([torch.from_numpy(S[i:i + 4096]), enc(torch.from_numpy(A[i:i + 4096]))], 1)).numpy()[:, 0]
                        for i in range(0, size, 4096)])
    logits = np.concatenate([actor(torch.from_numpy(S[i:i + 4096])).numpy() for i in range(0, size, 4096)])
rem = S[:, -1]
print(f"critic: Q mean {q[sl].mean():.1f} vs realized return {rtg[sl].mean():.1f}; "
      f"corr(Q,return)={np.corrcoef(q[sl], rtg[sl])[0, 1]:.3f}; corr(Q,EE-only return)={np.corrcoef(q[sl], rtg_d[sl])[0, 1]:.3f}")
for lo, hi in ((0.9, 1.01), (0.5, 0.6), (0.0, 0.05)):
    s = (rem[sl] >= lo) & (rem[sl] < hi)
    print(f"   remaining [{lo},{hi}): Q {q[sl][s].mean():8.1f}  realized {rtg[sl][s].mean():8.1f}")

act = np.tanh(logits).reshape(-1, 16, 3)
for c, name in enumerate(("speed", "heading", "vertical")):
    v = act[..., c][mask]
    print(f"actor {name:>8s}: saturated(|a|>0.95) {np.mean(np.abs(v) > 0.95):.3f}  mean {v.mean():+.3f}")
rep = A.reshape(-1, 16, 3)
print("replay actions saturated:", {n: round(float(np.mean(np.abs(rep[..., c][mask]) > 0.95)), 3)
                                    for c, n in enumerate(("speed", "heading", "vertical"))})

L = 17
loc = S[:, :16 * L].reshape(-1, 16, L)
nxt = z["next_state"][order][:, :16 * L].reshape(-1, 16, L)
fov = loc[..., 1] > 0.5
com = loc[..., 2] > 0.5
pos = loc[..., 4:6] * 1000
npos = nxt[..., 4:6] * 1000
d_f = np.linalg.norm(pos - loc[..., 10:12] * 1000, axis=-1)
d_c = np.linalg.norm(pos - loc[..., 13:15] * 1000, axis=-1)
same_f = fov & (nxt[..., 1] > 0.5) & np.all(np.isclose(nxt[..., 10:12], loc[..., 10:12]), axis=-1)
same_c = com & (nxt[..., 2] > 0.5) & np.all(np.isclose(nxt[..., 13:15], loc[..., 13:15], atol=0.01), axis=-1)
dd_f = np.linalg.norm(npos - loc[..., 10:12] * 1000, axis=-1) - d_f
dd_c = np.linalg.norm(npos - nxt[..., 13:15] * 1000, axis=-1) - d_c
early = rem > 0.9
late = rem < 0.1
print(f"FOV-ROI distance: early {d_f[fov & early[:, None]].mean():.0f} m -> late {d_f[fov & late[:, None]].mean():.0f} m; "
      f"per-step {dd_f[same_f].mean():+.2f} m (approach {np.mean(dd_f[same_f] < -0.5):.2f} / recede {np.mean(dd_f[same_f] > 0.5):.2f})")
print(f"COM-SR distance : early {d_c[com & early[:, None]].mean():.0f} m -> late {d_c[com & late[:, None]].mean():.0f} m; "
      f"per-step {dd_c[same_c].mean():+.2f} m (approach {np.mean(dd_c[same_c] < -0.5):.2f} / recede {np.mean(dd_c[same_c] > 0.5):.2f})")
act_x = pos[..., 0][(fov | com) & late[:, None]]
print(f"active UAVs at x<50 m late in episode: {np.mean(act_x < 50):.3f}")
