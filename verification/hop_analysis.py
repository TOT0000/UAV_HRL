"""Read-only analysis of per-hop timing logs (hops_ep*.npz written with UAV_VERIFY_HOP_LOG_DIR).

usage: python hop_analysis.py LABEL=DIR [LABEL=DIR ...]
Per task type (FOV, COM):
  * delivered packets: e2e median / p90 / p95 / mean (ms), on-time vs late share
  * hops per delivered packet (UAV hops = U2U + U2G; COM also has one S2U or S2G first hop)
  * per hop, by link type: tx time (service start -> completion) and queue time, median / mean / p95 (ms)
"""
import glob
import os
import sys

import numpy as np

LINK = {0: "S2U", 1: "U2U", 2: "U2G", 3: "S2G", 4: "other"}


def q(x, p):
    return float(np.percentile(x, p)) if len(x) else float("nan")


for arg in sys.argv[1:]:
    label, d = arg.split("=", 1)
    files = sorted(glob.glob(os.path.join(d, "hops_ep*.npz")))
    P = np.concatenate([np.load(f)["packets"] for f in files])
    offsets = np.cumsum([0] + [len(np.load(f)["packets"]) for f in files[:-1]])
    H = np.concatenate([np.load(f)["hops"] + np.array([[o, 0, 0, 0, 0, 0]]) for f, o in zip(files, offsets)])
    print(f"==================== {label}  ({len(files)} episodes, {len(P):,} packets, {len(H):,} hops)")
    for t, name in ((0, "FOV"), (1, "COM")):
        pm = (P[:, 0] == t) & (P[:, 5] == 1)
        delivered = pm & np.isin(P[:, 1], (0, 1))
        e2e = P[delivered, 3] * 1000
        late = pm & (P[:, 1] == 1)
        print(f"--- {name}: eligible {pm.sum():,} | delivered {delivered.sum():,} (on-time {np.mean(P[pm, 1] == 0) * 100:.1f}%, "
              f"late {late.sum() / pm.sum() * 100:.1f}%, dropped {np.mean(P[pm, 1] == 2) * 100:.1f}%) | mean size {P[pm, 2].mean():,.0f} bits")
        print(f"    e2e of delivered (ms): median {q(e2e, 50):.2f} | p90 {q(e2e, 90):.1f} | p95 {q(e2e, 95):.1f} | mean {e2e.mean():.1f}")
        print(f"    e2e of on-time (ms): median {q(P[pm & (P[:, 1] == 0), 3] * 1000, 50):.2f} | late packets' e2e median {q(P[late, 3] * 1000, 50):,.0f} ms")
        hm = (H[:, 1] == t) & np.isin(H[:, 0].astype(int), np.flatnonzero(delivered))
        uav_hops = np.bincount(H[hm & np.isin(H[:, 2], (1, 2)), 0].astype(int), minlength=len(P))[delivered]
        print(f"    UAV hops (U2U+U2G) per delivered packet: mean {uav_hops.mean():.2f} | distribution "
              + ", ".join(f"{k}:{np.mean(uav_hops == k) * 100:.0f}%" for k in range(0, 6)))
        for code in (0, 3, 1, 2):
            sel = hm & (H[:, 2] == code)
            if sel.sum() < 50:
                continue
            tx, qu = H[sel, 4] * 1000, H[sel, 3] * 1000
            print(f"    {LINK[code]:>3s} hops {sel.sum():>9,}: tx median {q(tx, 50):6.3f} mean {tx.mean():8.2f} p95 {q(tx, 95):8.2f} ms | "
                  f"queue median {q(qu, 50):6.3f} mean {qu.mean():8.2f} p95 {q(qu, 95):8.2f} ms | tx>deadline {np.mean(tx > (15 if t == 0 else 10)) * 100:.1f}%")
