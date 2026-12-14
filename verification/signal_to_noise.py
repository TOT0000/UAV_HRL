"""Read-only: how large is one UAV's one-step movement effect on the shaped C9 term, versus reward noise?

usage: RUN_DIR EPISODE  (run trained with UAV_VERIFY_C9_MODE=utility)
Per transition we know each active FOV UAV's distance change; the C9 utility-deficit term is a
mean over FOV pairs. We regress the one-step change of the C9 term on the per-UAV distance
changes (same targets, same FOV count) to get the empirical effect of 1 m of motion, then
compare a typical one-step, one-UAV effect with the per-step std of the full reward.
"""
import json
import os
import sys

import numpy as np

run, ep = sys.argv[1], int(sys.argv[2])
full = os.path.join(run, "checkpoints", "full", f"ep_{ep:04d}")
z = np.load(os.path.join(full, "joint_replay.npz"))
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
mu = float((find(meta, "td3_delay_cost_state") or {}).get("current_mu_delay", 0.0))
S, NS = z["state"], z["next_state"]
n = S.shape[0]
L = 17
loc = S[:, :16 * L].reshape(-1, 16, L)
nxt = NS[:, :16 * L].reshape(-1, 16, L)
c9 = z["c9_penalty"][:, 0].astype(np.float64)
reward = (z["delivered_mbits"][:, 0] - lam * z["total_mobility_energy"][:, 0] - c9
          - z["com_range_penalty"][:, 0] - mu * z["deadline_violated_count"][:, 0] / 10.0)
nd = z["not_done"][:, 0]

# consecutive transitions t-1 -> t inside an episode with identical FOV assignment
fov_t = loc[..., 1] > 0.5
same = np.zeros(n, bool)
same[1:] = (nd[:-1] == 1) & np.all(fov_t[1:] == fov_t[:-1], axis=1) & np.all(
    np.isclose(loc[1:, :, 10:12], loc[:-1, :, 10:12]), axis=(1, 2)) & (fov_t[1:].sum(1) > 0)
# per-UAV distance change during transition t (pre -> post), FOV UAVs only
pos, npos, tgt = loc[..., 4:6] * 1000, nxt[..., 4:6] * 1000, loc[..., 10:12] * 1000
dd = np.where(fov_t, np.linalg.norm(npos - tgt, axis=-1) - np.linalg.norm(pos - tgt, axis=-1), 0.0)
dist = np.where(fov_t, np.linalg.norm(pos - tgt, axis=-1), np.nan)
k = fov_t.sum(1).clip(min=1)
# c9[t] is post-action of transition t; c9[t-1] is post-action of t-1 = pre-action state of t
idx = np.flatnonzero(same)
dc9 = c9[idx] - c9[idx - 1]
x = (dd[idx] / k[idx, None]).sum(1)   # mean distance change over FOV pairs
far = np.nanmean(dist[idx], axis=1) > 150
slope = np.polyfit(x[far], dc9[far], 1)[0]
print(f"transitions used {len(idx)} (mean FOV-pair dist > 150 m: {far.sum()})")
print(f"empirical d(C9 term)/d(mean FOV distance) = {slope:+.5f} per m (positive: moving away raises the penalty)")
nfov = k[idx].mean()
one_uav_one_step = abs(slope) * 5.0 / nfov
print(f"mean FOV pairs per step {nfov:.1f} -> one UAV moving 5 m changes the reward by ~{one_uav_one_step:.5f}")
print(f"per-step reward std {reward.std():.3f}; std of C9 term {c9.std():.4f}; std of delay term {(mu * z['deadline_violated_count'][:, 0] / 10).std():.3f}; "
      f"std of delivered Mbit {z['delivered_mbits'][:, 0].std():.3f}")
snr = one_uav_one_step / reward.std()
print(f"one-UAV one-step signal / reward noise = {snr:.5f}  -> ~{1 / snr ** 2:,.0f} samples to resolve its sign at 1 sigma")
