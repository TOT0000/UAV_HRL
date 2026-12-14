"""Overlay training curves of several runs (trailing moving average only), one figure for EE and one for DVP.

Read-only on each run's training_history.jsonl.
usage: python plot_compare_curves.py OUT_DIR FILE_PREFIX WINDOW DVP_YMAX "DVP_REFS" LABEL=RUN_DIR [LABEL=RUN_DIR ...]
DVP_REFS e.g. "1:目標 1%;8:目標 8%" (empty string for none). Colors follow the fixed categorical order.
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

out_dir, prefix, window, dvp_ymax, refs_arg = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
runs = [arg.split("=", 1) for arg in sys.argv[6:]]
refs = [(float(v), t) for v, t in (item.split(":", 1) for item in refs_arg.split(";"))] if refs_arg else []
os.makedirs(out_dir, exist_ok=True)

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]   # categorical slots 1-4, fixed order
TEXT, TEXT2, GRID, REF = "#191919", "#666666", "#e6e6e6", "#8a8a8a"
WARM = 20
MIN_N = max(5, window // 5)
plt.rcParams.update({
    "font.sans-serif": ["Microsoft JhengHei", "Microsoft YaHei", "Noto Sans TC", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "font.size": 10,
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


def trailing(y):
    out = np.full(len(y), np.nan)
    for i in range(len(y)):
        seg = y[max(0, i - window + 1): i + 1]
        if len(seg) >= MIN_N:
            out[i] = seg.mean()
    return out


data = [(label, *load(run)) for label, run in runs]
max_ep = max(int(d[1][-1]) for d in data)


def draw(kind, title, ylabel, fname, ymax, unit, ref_lines):
    fig, ax = plt.subplots(figsize=(7.4, 4.1), dpi=160)
    fig.patch.set_facecolor("white")
    ax.axvspan(0.5, WARM + 0.5, color="#f2f2f2", zorder=0, lw=0)
    x_span = max(max_ep, 150)
    if WARM / x_span >= 0.12:
        ax.text(WARM / 2 + 0.5, 0.97, "隨機暖身", transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontsize=9, color=TEXT2)
    else:  # band too narrow for the label: put it just right of the band
        ax.text(WARM + 1.5, 0.97, "← 隨機暖身", transform=ax.get_xaxis_transform(), ha="left", va="top",
                fontsize=9, color=TEXT2)
    for value, _ in ref_lines:
        ax.axhline(value, color=REF, lw=1.0, ls=(0, (4, 3)), zorder=1)
    ends = []
    for k, (label, eps, ee, dvp) in enumerate(data):
        y = trailing(ee if kind == "ee" else dvp)
        color = SERIES[k % len(SERIES)]
        ax.plot(eps, y, color=color, lw=2.2, zorder=3, solid_capstyle="round", label=label)
        last = int(np.flatnonzero(~np.isnan(y))[-1])
        ax.plot([eps[last]], [y[last]], marker="o", ms=8, color=color, mec="white", mew=2, zorder=4)
        ends.append((y[last], f"{label}  {y[last]:.1f}{unit}(第 {int(eps[last])} 集)", TEXT, color))
    labels = ends + [(v, t, TEXT2, None) for v, t in ref_lines]
    labels.sort(key=lambda t: t[0])
    gap, placed = 0.075 * ymax, []
    for value, text, color, mark in labels:
        pos = value if not placed else max(value, placed[-1] + gap)
        placed.append(pos)
        x_span = max(max_ep, 150)
        x_text = x_span + 0.035 * x_span
        if mark is not None:
            ax.plot([x_text], [pos], marker="s", ms=6, color=mark, clip_on=False, zorder=5)
            x_text += 0.03 * x_span
        ax.text(x_text, pos, text, va="center", ha="left", fontsize=8.5, color=color)
    ax.set_xlim(0.5, max(max_ep, 150) + 0.5)
    ax.set_ylim(0, ymax)
    ax.set_xlabel("訓練集數", color=TEXT2)
    ax.set_ylabel(ylabel, color=TEXT2)
    ax.set_title(title, loc="left", fontsize=12, color=TEXT, pad=26, fontweight="bold")
    ax.text(0, 1.03, f"{window} 集移動平均(往前回溯,至少 {MIN_N} 集才開始畫)", transform=ax.transAxes,
            fontsize=8.5, color=TEXT2)
    leg = ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=len(data), frameon=False, fontsize=8.5)
    for text in leg.get_texts():
        text.set_color(TEXT)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bdbdbd")
    ax.tick_params(colors=TEXT2, length=3)
    fig.text(0.01, 0.01, "含探索噪聲的訓練數據;單一訓練 seed;各組每集使用相同的訓練場景。", fontsize=8, color=TEXT2)
    fig.subplots_adjust(left=0.10, right=0.64, top=0.84, bottom=0.25)
    path = os.path.join(out_dir, fname)
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    print(path)


ee_top = max(np.nanmax(trailing(d[2])) for d in data) * 1.25
draw("ee", "Complete EE 訓練曲線比較", "Complete EE(bit/J)", f"{prefix}_ee_compare.png", ee_top, "", [])
draw("dvp", "系統延遲違反機率(DVP)訓練曲線比較", "DVP(%)", f"{prefix}_dvp_compare.png", dvp_ymax, "%", refs)
