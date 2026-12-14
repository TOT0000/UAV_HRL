"""Read-only: within one replay that still holds warmup data, compare target approach for
warmup (uniform random) transitions vs actor transitions. usage: RUN_DIR EPISODE (EPISODE*500 <= capacity)."""
import os
import sys

import numpy as np

run, ep = sys.argv[1], int(sys.argv[2])
z = np.load(os.path.join(run, "checkpoints", "full", f"ep_{ep:04d}", "joint_replay.npz"))
S, NS = z["state"], z["next_state"]
assert S.shape[0] == ep * 500, "replay must be unwrapped (chronological from episode 1)"
L = 17
loc = S[:, :16 * L].reshape(-1, 16, L)
nxt = NS[:, :16 * L].reshape(-1, 16, L)
fov = (loc[..., 1] > 0.5) & (nxt[..., 1] > 0.5) & np.all(np.isclose(nxt[..., 10:12], loc[..., 10:12]), axis=-1)
pos, npos = loc[..., 4:6] * 1000, nxt[..., 4:6] * 1000
tgt = loc[..., 10:12] * 1000
dd = np.linalg.norm(npos - tgt, axis=-1) - np.linalg.norm(pos - tgt, axis=-1)
d = np.linalg.norm(pos - tgt, axis=-1)
mbit = z["delivered_mbits"][:, 0]
phase = np.zeros(S.shape[0], dtype=bool)
phase[:10000] = True
for name, sel in (("warmup random (ep1-20)", phase), (f"actor (ep21-{ep})", ~phase)):
    f = fov & sel[:, None]
    print(f"{name:<24s} FOV dist {d[f].mean():6.1f} m | per-step {dd[f].mean():+.2f} m | "
          f"approach {np.mean(dd[f] < -0.5):.2f} recede {np.mean(dd[f] > 0.5):.2f} | delivered {mbit[sel].mean():.3f} Mbit/s")
