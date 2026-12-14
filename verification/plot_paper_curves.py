"""Paper-style training curves (EE and DVP) in the style of the reference figure.

Per-episode values as faint thin lines, a trailing moving average as the solid line (expanding mean
for the first WINDOW-1 episodes), boxed axes with a light grid, legend at the upper left.
Read-only on each run's training_history.jsonl. Writes PNG (300 dpi) and PDF.

usage: python plot_paper_curves.py OUT_DIR FILE_PREFIX WINDOW DVP_TARGET_PERCENT LABEL=RUN_DIR [LABEL=RUN_DIR ...]
       DVP_TARGET_PERCENT may be "none".
"""
import json
import math
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

out_dir, prefix, window = sys.argv[1], sys.argv[2], int(sys.argv[3])
target = None if sys.argv[4].lower() == "none" else float(sys.argv[4])
runs = [arg.split("=", 1) for arg in sys.argv[5:]]
os.makedirs(out_dir, exist_ok=True)

# Same hue order as the reference figure: Ours, KM, w/o Task-aware, DDPG, DDQN, ...
COLORS = ["#0072B2", "#009E73", "#E69F00", "#CC79A7", "#D62728", "#56B4E9", "#7F7F7F"]
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 20,
    "axes.linewidth": 1.6,
    "xtick.major.width": 1.4,
    "ytick.major.width": 1.4,
    "xtick.major.size": 6,
    "ytick.major.size": 6,
})


def load(run):
    rows = {}
    with open(os.path.join(run, "training_history.jsonl"), encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                r = json.loads(line)
                rows[int(r["episode"])] = r
    eps = np.array(sorted(rows))
    ee = np.array([rows[e]["energy_efficiency_mbit_per_j"] * 1e6 for e in eps])
    dvp = np.array([rows[e]["system_violation_probability"] * 100 for e in eps])
    return eps, ee, dvp


def moving(y):
    return np.array([y[max(0, i - window + 1): i + 1].mean() for i in range(len(y))])


def nice_upper(value):
    """Round an axis maximum up to a clean value (1, 2, 2.5 or 5 times a power of ten)."""
    if value <= 0:
        return 1.0
    exp = 10 ** math.floor(math.log10(value))
    for step in (1, 2, 2.5, 5, 10):
        if value <= step * exp:
            return step * exp
    return 10 * exp


data = [(label, *load(run)) for label, run in runs]
max_ep = max(int(d[1][-1]) for d in data)


def draw(kind, ylabel, fname):
    fig, ax = plt.subplots(figsize=(9.6, 5.8), dpi=300)
    raw_all = []
    for k, (label, eps, ee, dvp) in enumerate(data):
        y = ee if kind == "ee" else dvp
        color = COLORS[k % len(COLORS)]
        ax.plot(eps, y, color=color, lw=0.7, alpha=0.18, zorder=2)
        ax.plot(eps, moving(y), color=color, lw=2.2, zorder=3, label=label)
        raw_all.append(y)
    raw = np.concatenate(raw_all)
    if kind == "dvp" and target is not None:
        ax.axhline(target, color="black", lw=1.6, ls=(0, (6, 4)), zorder=4, label=f"Target ({target:g}%)")
    if kind == "ee":
        top = nice_upper(float(np.percentile(raw, 99)) * 1.05)
    else:
        # DVP: frame the moving average and the target; rare spikes may run off the top, as in the reference.
        top = nice_upper(float(np.percentile(raw, 95)) * 1.2)
        if target is not None:
            top = max(top, nice_upper(target * 3))
    ax.set_ylim(0, top)
    ax.set_xlim(0, max_ep + max(2, round(0.02 * max_ep)))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=True, steps=[1, 2, 2.5, 5, 10]))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
    ax.grid(True, color="#d9d9d9", lw=0.9)
    ax.set_axisbelow(True)
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_color("black")
    ax.set_xlabel("Episode", fontsize=28)
    ax.set_ylabel(ylabel, fontsize=26)
    ax.tick_params(labelsize=22)
    legend = ax.legend(loc="upper left", fontsize=22, frameon=True, fancybox=True, framealpha=1.0,
                       edgecolor="#bfbfbf", handlelength=2.6)
    legend.get_frame().set_linewidth(1.2)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        path = os.path.join(out_dir, f"{fname}.{ext}")
        fig.savefig(path, facecolor="white")
        print(path)
    plt.close(fig)


draw("ee", "Energy efficiency (bit/J)", f"{prefix}_ee")
draw("dvp", "Delay violation prob. (%)", f"{prefix}_dvp")
