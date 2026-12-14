"""Read-only end-to-end delay percentiles from per-packet hop logs (UAV_VERIFY_HOP_LOG_DIR npz files).

usage: python e2e_percentiles.py LABEL=HOPLOG_DIR [LABEL=HOPLOG_DIR ...]

Only QoS-eligible packets are used (deadline-tracked FOV/COM; SR admission drops excluded).
  delivered : packets that reached the GS (on time or late); e2e = finish - generation.
  all       : delivered packets plus packets still undelivered at episode end, entered at their
              age at episode end (right-censored: the true delay is at least that long). A percentile
              that falls among censored packets is therefore a lower bound.
Older logs without the censored-age column report 'all' as unavailable.
"""
import glob
import sys

import numpy as np

DEADLINE_MS = {0: 15.0, 1: 10.0}
NAMES = {0: "FOV", 1: "COM"}


def pct(values, q):
    return float(np.percentile(values, q)) if len(values) else float("nan")


def fmt(ms):
    if not np.isfinite(ms):
        return "      -"
    if ms < 10:
        return f"{ms:7.3f}"
    return f"{ms:7.1f}" if ms < 1000 else f"{ms / 1000:6.1f}s"


for arg in sys.argv[1:]:
    label, directory = arg.split("=", 1)
    files = sorted(glob.glob(directory + "/hops_ep*.npz"))
    packets = np.concatenate([np.load(f)["packets"] for f in files])
    has_censor = packets.shape[1] >= 7
    print(f"==== {label}: {len(files)} episodes, {len(packets):,} packets logged")
    print(f"     {'':4s} {'n':>9s} | delivered only: {'median':>7s} {'p95':>7s} {'p99':>7s} | "
          f"incl. undelivered: {'median':>7s} {'p95':>7s} {'p99':>7s} | undelivered")
    for task in (0, 1):
        eligible = (packets[:, 0] == task) & (packets[:, 5] == 1)
        delivered = eligible & np.isin(packets[:, 1], (0, 1))
        e2e_ms = packets[delivered, 3] * 1000.0
        undelivered = eligible & ~np.isin(packets[:, 1], (0, 1))
        if has_censor:
            censored_ms = packets[undelivered, 6] * 1000.0
            censored_ms = censored_ms[np.isfinite(censored_ms)]
            combined = np.concatenate([e2e_ms, censored_ms])
            all_cells = f"{fmt(pct(combined, 50))} {fmt(pct(combined, 95))} {fmt(pct(combined, 99))}"
        else:
            all_cells = f"{'n/a':>7s} {'n/a':>7s} {'n/a':>7s}"
        print(f"     {NAMES[task]:4s} {int(eligible.sum()):9,d} | {'':15s} {fmt(pct(e2e_ms, 50))} {fmt(pct(e2e_ms, 95))} "
              f"{fmt(pct(e2e_ms, 99))} | {'':18s} {all_cells} | {int(undelivered.sum()):,} "
              f"({100 * undelivered.sum() / max(eligible.sum(), 1):.2f}%)  deadline {DEADLINE_MS[task]:.0f} ms")
