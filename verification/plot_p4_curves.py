"""Plot P4 training curves: Complete EE and system DVP (two separate figures).

Read-only on the run's training_history.jsonl. Per-episode values as a thin faded line, a
trailing 10-episode moving average as the main line, the random-warmup span shaded, and
reference lines (warmup mean; DVP target 5%).
usage: python plot_p4_curves.py RUN_DIR OUT_DIR [LABEL] [FILE_PREFIX] [DVP_REFS e.g. "5:目標 5%;8:對偶目標 8%"] [DVP_YMAX] [MA_WINDOW]
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

run, out_dir = sys.argv[1], sys.argv[2]
LABEL = sys.argv[3] if len(sys.argv) > 3 else "P4(逐台 critic + 逐台 reward + shaping + 連線位勢)"
PREFIX = sys.argv[4] if len(sys.argv) > 4 else "P4"
DVP_REFS = [(float(v), t) for v, t in (item.split(":", 1) for item in sys.argv[5].split(";"))] if len(sys.argv) > 5 else [(5.0, "目標 5%")]
DVP_YMAX = float(sys.argv[6]) if len(sys.argv) > 6 else 45.0
MA_WINDOW = int(sys.argv[7]) if len(sys.argv) > 7 else 10
MA_MIN_N = max(5, MA_WINDOW // 5)
os.makedirs(out_dir, exist_ok=True)
rows = {}
with open(os.path.join(run, "training_history.jsonl"), encoding="utf-8") as handle:
    for line in handle:
        if line.strip():
            r = json.loads(line)
            rows[int(r["episode"])] = r
eps = np.array(sorted(rows))
ee = np.array([rows[e]["energy_efficiency_mbit_per_j"] * 1e6 for e in eps])
dvp = np.array([rows[e]["system_violation_probability"] * 100 for e in eps])
WARM = 20


def trailing_mean(y, w=10, min_n=5):
    out = np.full_like(y, np.nan, dtype=float)
    for i in range(len(y)):
        seg = y[max(0, i - w + 1): i + 1]
        if len(seg) >= min_n:
            out[i] = seg.mean()
    return out


plt.rcParams.update({
    "font.sans-serif": ["Microsoft JhengHei", "Microsoft YaHei", "Noto Sans TC", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "font.size": 10,
})
BLUE = "#257de0"
TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#e6e6e6"
REF = "#8a8a8a"


def draw(y, title, ylabel, fname, refs, ymax=None, unit="", warm_label_y=0.97):
    ma = trailing_mean(y, w=MA_WINDOW, min_n=MA_MIN_N)
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=160)
    fig.patch.set_facecolor("white")
    ax.axvspan(0.5, WARM + 0.5, color="#f2f2f2", zorder=0, lw=0)
    ax.text(WARM / 2 + 0.5, warm_label_y, "隨機暖身", transform=ax.get_xaxis_transform(), ha="center", va="top",
            fontsize=9, color=TEXT2)
    ax.plot(eps, y, color=BLUE, lw=1.0, alpha=0.30, zorder=2)
    ax.plot(eps, ma, color=BLUE, lw=2.2, zorder=3, solid_capstyle="round")
    top = ymax if ymax is not None else max(y) * 1.08
    clipped = y > top
    if clipped.any():
        ax.plot(eps[clipped], np.full(clipped.sum(), top * 0.985), ls="none", marker="^", ms=6,
                color=BLUE, alpha=0.55, zorder=4, clip_on=False)

    for value, _ in refs:
        ax.axhline(value, color=REF, lw=1.0, ls=(0, (4, 3)), zorder=1)
    last = int(np.flatnonzero(~np.isnan(ma))[-1])
    # right-edge labels: nudge apart so none overlap (min gap = 9% of the y range)
    labels = [(value, label, TEXT2) for value, label in refs]
    labels.append((ma[last], f"{MA_WINDOW} 集移動平均\n{ma[last]:.1f}{unit}", TEXT))
    labels.sort(key=lambda t: t[0])
    gap = 0.09 * top
    placed = []
    for value, label, color in labels:
        pos = value if not placed else max(value, placed[-1] + gap)
        placed.append(pos)
        ax.text(eps[-1] + 2, pos, label, va="center", ha="left", fontsize=8.5, color=color)
    after = np.flatnonzero((eps > WARM + 3) & (eps < eps[-1] - 20) & ~clipped)
    peak = int(after[np.argmax(y[after])])
    ax.annotate("每集數值", xy=(eps[peak], y[peak]), xytext=(eps[peak] + 3, y[peak]),
                fontsize=8.5, color=TEXT2, va="center", ha="left")
    ax.set_xlim(0.5, eps[-1] + 0.5)
    ax.set_ylim(0, top)
    ax.set_xlabel("訓練集數", color=TEXT2)
    ax.set_ylabel(ylabel, color=TEXT2)
    ax.set_title(title, loc="left", fontsize=12, color=TEXT, pad=22, fontweight="bold")
    ax.text(0, 1.02, f"{LABEL},第 1~{eps[-1]} 集",
            transform=ax.transAxes, fontsize=8.5, color=TEXT2)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bdbdbd")
    ax.tick_params(colors=TEXT2, length=3)
    note = "含探索噪聲的訓練數據;單一訓練 seed;每集場景不同。"
    if clipped.any():
        note += f"▲ 為超出 {top:.0f}{unit} 的單集({int(clipped.sum())} 集,最高 {y.max():.0f}{unit})。"
    fig.text(0.01, 0.01, note, fontsize=8, color=TEXT2)
    fig.subplots_adjust(left=0.11, right=0.80, top=0.84, bottom=0.16)
    path = os.path.join(out_dir, fname)
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    print(path)


warm_ee = ee[eps <= WARM].mean()
warm_dvp = dvp[eps <= WARM].mean()
draw(ee, "Complete EE 訓練曲線", "Complete EE(bit/J)", f"{PREFIX}_ee_training_curve.png",
     [(warm_ee, f"暖身平均 {warm_ee:.1f}")], unit="")
draw(dvp, "系統延遲違反機率(DVP)訓練曲線", "DVP(%)", f"{PREFIX}_dvp_training_curve.png",
     [(warm_dvp, f"暖身平均 {warm_dvp:.1f}%")] + DVP_REFS, ymax=DVP_YMAX, unit="%", warm_label_y=0.86)
