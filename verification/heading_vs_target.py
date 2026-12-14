"""Read-only: does the actor's commanded heading point at each UAV's assigned target?

usage: RUN_DIR EPISODE  (uses replay states and the actor from checkpoints/models/ep_XXXX)
alignment = mean cos(commanded heading - bearing to target), moving active UAVs only.
concentration = resultant length of all moving active UAV headings (1 = all same direction).
"""
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

run, ep = sys.argv[1], int(sys.argv[2])
z = np.load(os.path.join(run, "checkpoints", "full", f"ep_{ep:04d}", "joint_replay.npz"))
S = z["state"]
A = z["action"].reshape(-1, 16, 3)
L = 17
loc = S[:, :16 * L].reshape(-1, 16, L)
fov = loc[..., 1] > 0.5
com = loc[..., 2] > 0.5
pos = loc[..., 4:6] * 1000
tgt = np.where(fov[..., None], loc[..., 10:12], loc[..., 13:15]) * 1000
bearing = np.arctan2(tgt[..., 1] - pos[..., 1], tgt[..., 0] - pos[..., 0])
dist = np.linalg.norm(tgt - pos, axis=-1)
active = (fov | com) & (dist > 30)


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1, self.l2, self.l3, self.l4, self.l5 = (nn.Linear(619, 256), nn.Linear(256, 256), nn.Linear(256, 256),
                                                       nn.Linear(256, 256), nn.Linear(256, 48))

    def forward(self, x):
        for layer in (self.l1, self.l2, self.l3, self.l4):
            x = F.relu(layer(x))
        return torch.tanh(self.l5(x))


actor = Actor()
actor.load_state_dict(torch.load(os.path.join(run, "checkpoints", "models", f"ep_{ep:04d}", "models.pt"),
                                 map_location="cpu", weights_only=False)["td3"]["actor"])
with torch.no_grad():
    pi = np.concatenate([actor(torch.from_numpy(S[i:i + 4096])).numpy() for i in range(0, len(S), 4096)]).reshape(-1, 16, 3)


def report(name, act, sel):
    moving = sel & ((act[..., 0] + 1) / 2 * 10 > 1.0)
    theta = act[..., 1] * np.pi
    align = np.cos(theta - bearing)[moving]
    conc = np.abs(np.exp(1j * theta[moving]).mean())
    mean_dir = np.degrees(np.angle(np.exp(1j * theta[moving]).mean()))
    print(f"{name:<34s} moving {moving.sum() / max(sel.sum(), 1):.2f} | toward-target cos {align.mean():+.3f} | "
          f"heading concentration {conc:.3f} (mean dir {mean_dir:+.0f} deg)")


n = len(S)
warm = np.zeros(n, bool)
if n == ep * 500 and ep * 500 <= 50000:
    warm[:10000] = True
    report("replay warmup (uniform random)", A, active & warm[:, None])
    report("replay actor behavior (+noise)", A, active & ~warm[:, None])
else:
    report("replay behavior (+noise)", A, active)
report("checkpoint actor, deterministic", pi, active & ~warm[:, None])
