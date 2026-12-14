"""Read-only: commanded vs actual horizontal speed and energy, warmup vs actor, from an unwrapped replay."""
import os
import sys

import numpy as np

run, ep = sys.argv[1], int(sys.argv[2])
z = np.load(os.path.join(run, "checkpoints", "full", f"ep_{ep:04d}", "joint_replay.npz"))
S, NS, A = z["state"], z["next_state"], z["action"].reshape(-1, 16, 3)
L = 17
loc = S[:, :16 * L].reshape(-1, 16, L)
nxt = NS[:, :16 * L].reshape(-1, 16, L)
active = z["current_movement_mask"].astype(bool)
cmd = (A[..., 0] + 1) / 2 * 10
actual = np.linalg.norm((nxt[..., 4:6] - loc[..., 4:6]) * 1000, axis=-1)
edge = np.any((loc[..., 4:6] < 0.02) | (loc[..., 4:6] > 0.98), axis=-1)
energy = z["total_mobility_energy"][:, 0]
warm = np.zeros(S.shape[0], bool)
warm[:10000] = True
for name, sel in (("warmup", warm), ("actor", ~warm)):
    a = active & sel[:, None]
    blocked = a & (cmd > 5) & (actual < 1)
    print(f"{name:<7s} cmd {cmd[a].mean():4.1f} m/s | actual {actual[a].mean():4.1f} m/s | "
          f"cmd>5 but moved<1 m: {blocked.sum() / a.sum():.3f} | at map edge: {edge[a].mean():.3f} | "
          f"energy/step {energy[sel].mean():7.1f} J")
