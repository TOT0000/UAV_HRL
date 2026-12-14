"""Read-only probe for the MATD3 baseline (run with PYTHONPATH = UAV_HRL_verify). Same criteria as
factored_probe.py, applied to the centralized critic Q(s, a_1..a_16):
for each active FOV UAV i, compare Q with UAV i flying 5 m/s toward vs away from its ROI while every
other UAV keeps the actor's action; report by distance bin, plus the actor's toward-target alignment.
usage: python matd3_probe.py RUN_DIR EPISODE
"""
import math
import os
import sys

import numpy as np
import torch

from factored_td3 import CentralCritic, SharedActor, _mask_feats, action_features_from_joint, per_uav_obs

run, ep = sys.argv[1], int(sys.argv[2])
z = np.load(os.path.join(run, "checkpoints", "full", f"ep_{ep:04d}", "joint_replay.npz"))
m = torch.load(os.path.join(run, "checkpoints", "models", f"ep_{ep:04d}", "models.pt"), map_location="cpu",
               weights_only=False)["td3"]
actor, critic = SharedActor(), CentralCritic()
actor.load_state_dict(m["actor"])
critic.load_state_dict(m["critic_1"])
rng = np.random.default_rng(0)
idx = np.sort(rng.choice(z["state"].shape[0], size=min(3000, z["state"].shape[0]), replace=False))
S = torch.from_numpy(z["state"][idx])
mask = torch.from_numpy(z["current_movement_mask"][idx].astype(bool))
L = 17
loc = S[:, :16 * L].reshape(-1, 16, L)
fov = loc[..., 1] > 0.5
pos = loc[..., 4:6] * 1000
tgt = torch.where(loc[..., 1:2] > 0.5, loc[..., 10:12], loc[..., 13:15]) * 1000
d = tgt - pos
bearing = torch.atan2(d[..., 1], d[..., 0])
dist = d.norm(dim=-1)
act = mask & (dist > 30)


def one_feat(sh):
    """(n, 3) single-UAV (speed, heading, vertical) -> (n, 4) critic action features."""
    s, h, vz = sh[:, 0], sh[:, 1], sh[:, 2]
    v = (s + 1.0) / 2.0
    return torch.stack((s, v * torch.cos(h * math.pi), v * torch.sin(h * math.pi), vz), -1)


with torch.no_grad():
    feats_pi, s_pi, h_pi, v_pi = actor(per_uav_obs(S))
    base = _mask_feats(feats_pi, mask)                       # (B,16,4)
    rows = []
    for u in range(16):
        sel = torch.nonzero(act[:, u] & fov[:, u]).flatten()
        if len(sel) == 0:
            continue
        hb = bearing[sel, u] / math.pi
        tw = torch.stack((torch.zeros_like(hb), hb, torch.zeros_like(hb)), -1)
        aw = torch.stack((torch.zeros_like(hb), torch.remainder(hb + 2.0, 2.0) - 1.0, torch.zeros_like(hb)), -1)
        jt, ja = base[sel].clone(), base[sel].clone()
        jt[:, u] = one_feat(tw)
        ja[:, u] = one_feat(aw)
        qt, qa = critic(S[sel], jt), critic(S[sel], ja)
        cosv = torch.cos(h_pi[sel, u] * math.pi - bearing[sel, u])
        for k in range(len(sel)):
            rows.append((float(dist[sel[k], u]), bool(qt[k] > qa[k]), float(cosv[k])))
rows = np.asarray(rows, dtype=float)
print(f"[ep{ep}] MATD3 centralized critic, per-UAV toward vs away (others keep actor actions):")
for lo, hi in ((0, 80), (80, 200), (200, 300), (300, 2000)):
    sel = (rows[:, 0] >= lo) & (rows[:, 0] < hi)
    if sel.sum() >= 30:
        print(f"[ep{ep}]   FOV UAVs {lo:4d}-{hi:4d} m (n={int(sel.sum())}): toward>away {rows[sel, 1].mean():.2f} | "
              f"actor toward-cos {rows[sel, 2].mean():+.3f}")
theta = h_pi * math.pi
moving = act & ((s_pi + 1) / 2 * 10 > 1.0)
conc = abs(torch.exp(1j * theta[moving].to(torch.complex64)).mean().item())
print(f"[ep{ep}] actor: moving {moving.sum().item() / max(act.sum().item(), 1):.2f} | toward-target cos "
      f"{torch.cos(theta - bearing)[moving].mean().item():+.3f} | heading concentration {conc:.3f}")
