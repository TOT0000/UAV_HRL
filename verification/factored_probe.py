"""Read-only probe for the factored prototype (run with PYTHONPATH = UAV_HRL_verify).

usage: python factored_probe.py RUN_DIR EPISODE
Same criteria as the centralized probes:
  critic target sensitivity = corr(dQ_i/dheading_i, sin(bearing_i - heading_i)) at the actor action
  toward > away fraction     = Q_i(o_i, 5 m/s toward target) > Q_i(o_i, 5 m/s away), active UAVs
  actor alignment            = mean cos(actor heading - bearing), moving active UAVs; heading concentration
  critic calibration         = corr(Q_i(o_i, a_i), realized discounted local return), active UAVs
"""
import glob
import math
import os
import sys

import numpy as np
import torch

from factored_td3 import SharedActor, SharedCritic, action_features_from_joint, per_uav_obs

run, ep = sys.argv[1], int(sys.argv[2])
gamma = float(os.environ.get("UAV_VERIFY_MOVEMENT_GAMMA", "0.95"))
z = np.load(os.path.join(run, "checkpoints", "full", f"ep_{ep:04d}", "joint_replay.npz"))
dump_path = os.path.join(run, f"verify_factored_local_ep{ep:04d}.npz")
loc_dump = np.load(dump_path) if os.path.exists(dump_path) else None
m = torch.load(os.path.join(run, "checkpoints", "models", f"ep_{ep:04d}", "models.pt"), map_location="cpu",
               weights_only=False)["td3"]
actor, critic = SharedActor(), SharedCritic()
actor.load_state_dict(m["actor"])
critic.load_state_dict(m["critic_1"])
S_all = torch.from_numpy(z["state"])
n = S_all.shape[0]
mask_all = z["current_movement_mask"].astype(bool)

if loc_dump is not None:
    # ---- critic calibration vs realized discounted local return (chronological replay) ----
    total = int(loc_dump["total_added"])
    ptr = int(loc_dump["ptr"])
    order = np.concatenate([np.arange(ptr, n), np.arange(0, ptr)]) if total > n else np.arange(n)
    lam = float(loc_dump["lambda_ee"])
    r_loc = loc_dump["local_bits"] - loc_dump["local_com_pen"] - lam * loc_dump["local_energy"]
    if "local_viol" in loc_dump.files:   # P2: include the attributed delay cost
        r_loc = r_loc - float(loc_dump["mu_delay"]) * loc_dump["local_viol"] / 10.0
    r_loc = r_loc[order]
    nd = z["not_done"][order, 0]
    nmask = z["next_movement_mask"][order].astype(bool)
    if "phi_pre" in loc_dump.files:      # P3: add the potential-based shaping used in training
        cont_mask = (nd[:, None] == 1) & nmask
        r_loc = r_loc + gamma * cont_mask * loc_dump["phi_post"][order] - loc_dump["phi_pre"][order]
    G = np.zeros_like(r_loc)
    acc = np.zeros(16)
    for t in range(n - 1, -1, -1):
        cont = (nd[t] == 1) & nmask[t]
        acc = r_loc[t] + gamma * np.where(cont, acc, 0.0)
        G[t] = acc
    with torch.no_grad():
        q_rep = torch.cat([critic(per_uav_obs(S_all[order][i:i + 4096]),
                                  action_features_from_joint(torch.from_numpy(z["action"][order][i:i + 4096])))
                           for i in range(0, n, 4096)]).numpy()
    act_mask = mask_all[order]
    print(f"[ep{ep}] critic calibration: corr(Q_i, realized local return) = "
          f"{np.corrcoef(q_rep[act_mask], G[act_mask])[0, 1]:+.3f} | mean Q {q_rep[act_mask].mean():.3f} vs return {G[act_mask].mean():.3f}")
else:
    print(f"[ep{ep}] critic calibration skipped (no per-UAV local reward dump for this run)")

# ---- probes on a random state subset ----
rng = np.random.default_rng(0)
idx = np.sort(rng.choice(n, size=min(4000, n), replace=False))
S = S_all[idx]
mask = torch.from_numpy(mask_all[idx])
obs = per_uav_obs(S)
L = 17
loc = S[:, :16 * L].reshape(-1, 16, L)
pos = loc[..., 4:6] * 1000
tgt = torch.where(loc[..., 1:2] > 0.5, loc[..., 10:12], loc[..., 13:15]) * 1000
d = tgt - pos
bearing = torch.atan2(d[..., 1], d[..., 0])
dist = d.norm(dim=-1)
act = mask & (dist > 30)

with torch.no_grad():
    _, s_pi, h_pi, v_pi = actor(obs)
a = torch.stack((s_pi, h_pi, v_pi), -1).reshape(len(idx), -1).clone().requires_grad_(True)
critic(obs, action_features_from_joint(a)).sum().backward()
gh = a.grad.reshape(-1, 16, 3)[..., 1]
theta = h_pi * math.pi
sens = np.corrcoef(gh[act].numpy(), torch.sin(bearing - theta)[act].numpy())[0, 1]

base = torch.zeros((len(idx), 16, 3))
toward = base.clone()
toward[..., 1] = bearing / math.pi
away = base.clone()
away[..., 1] = torch.remainder(bearing / math.pi + 2.0, 2.0) - 1.0
with torch.no_grad():
    qt = critic(obs, action_features_from_joint(toward.reshape(len(idx), -1)))
    qa = critic(obs, action_features_from_joint(away.reshape(len(idx), -1)))
frac = (qt > qa)[act].float().mean().item()

moving = act & ((s_pi + 1) / 2 * 10 > 1.0)
align = torch.cos(theta - bearing)[moving].mean().item()
conc = abs(torch.exp(1j * theta[moving].to(torch.complex64)).mean().item())
far = act & (dist > 200)
near = act & (dist < 100)
print(f"[ep{ep}] critic target sensitivity {sens:+.3f} | toward>away {frac:.2f}")
fov_mask = loc[..., 1] > 0.5
for lo, hi in ((0, 80), (80, 200), (200, 300), (300, 2000)):
    sel = act & fov_mask & (dist >= lo) & (dist < hi)
    if sel.sum() < 30:
        continue
    s_bin = np.corrcoef(gh[sel].numpy(), torch.sin(bearing - theta)[sel].numpy())[0, 1]
    print(f"[ep{ep}]   FOV UAVs {lo:4d}-{hi:4d} m from ROI (n={int(sel.sum())}): toward>away {(qt > qa)[sel].float().mean().item():.2f} | "
          f"sensitivity {s_bin:+.3f} | actor toward-cos {torch.cos(theta - bearing)[sel].mean().item():+.3f}")
print(f"[ep{ep}] actor: moving {moving.sum().item() / max(act.sum().item(), 1):.2f} | toward-target cos {align:+.3f} | "
      f"heading concentration {conc:.3f} | speed m/s far(>200m) {((s_pi + 1) / 2 * 10)[far].mean():.1f} "
      f"near(<100m) {((s_pi + 1) / 2 * 10)[near].mean():.1f}")
