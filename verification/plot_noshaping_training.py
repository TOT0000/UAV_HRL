"""Plot the NoShaping run's per-episode EE and system DVP training curves."""

import csv
import json
import math
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter


PAPER_CODE = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("UAV_WORKSPACE_ROOT", PAPER_CODE.parents[1]))
RESULTS = Path(os.environ.get("UAV_RESULTS_ROOT", ROOT / "results/verification_20261210"))
EXPERIMENT = RESULTS / "NoShaping_e300"
RUN = EXPERIMENT / (
    "td3_dinkelbach/"
    "run-seed20260817-4352410-20261217T054952997437Z-67df63c8"
)
OUTPUT = EXPERIMENT / "plots"
WINDOW = 20


def load_history():
    source = RUN / "training_history.jsonl"
    rows = [
        json.loads(line)
        for line in source.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rows.sort(key=lambda row: int(row["episode"]))
    episodes = np.array([int(row["episode"]) for row in rows])
    if episodes.tolist() != list(range(1, 301)):
        raise ValueError("Expected exactly one training record for each episode 1..300")
    ee = np.array([float(row["energy_efficiency_mbit_per_j"]) * 1e6 for row in rows])
    dvp = np.array([float(row["delay_violation_probability"]) * 100 for row in rows])
    if not np.isfinite(ee).all() or not np.isfinite(dvp).all():
        raise ValueError("Training curves contain non-finite values")
    if (ee < 0).any() or (dvp < 0).any() or (dvp > 100).any():
        raise ValueError("Training metrics are outside their valid ranges")
    for row in rows:
        expected_ee = float(row["total_all_useful_mbits"]) / float(row["mobility_energy_j"])
        expected_dvp = int(row["system_violated_packets"]) / int(row["system_eligible_packets"])
        if not math.isclose(float(row["energy_efficiency_mbit_per_j"]), expected_ee, rel_tol=1e-10):
            raise ValueError("EE does not match complete useful data / mobility energy")
        if not math.isclose(float(row["delay_violation_probability"]), expected_dvp, abs_tol=1e-12):
            raise ValueError("DVP does not match the system packet violation ratio")
    return source, rows, episodes, ee, dvp


def trailing_average(values):
    result = np.full(len(values), np.nan)
    result[WINDOW - 1:] = np.convolve(values, np.ones(WINDOW) / WINDOW, mode="valid")
    return result


def draw_axis(ax, episodes, values, average, title, ylabel, color, percent=False):
    ax.plot(episodes, values, color=color, alpha=0.24, linewidth=0.85, zorder=2)
    ax.plot(episodes, average, color=color, linewidth=2.5, zorder=3)
    ax.set_title(title, loc="left", fontsize=14, fontweight="bold", pad=13)
    ax.set_xlabel("Training episode")
    ax.set_ylabel(ylabel)
    ax.set_xlim(0, 300)
    ax.set_ylim(bottom=0, top=float(np.max(values)) * 1.08)
    ax.set_xticks(np.arange(0, 301, 50))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6, min_n_ticks=4))
    if percent:
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    ax.grid(axis="y", color="#DCE2E8", linewidth=0.7)
    ax.set_axisbelow(True)
    for name in ("top", "right"):
        ax.spines[name].set_visible(False)
    for name in ("bottom", "left"):
        ax.spines[name].set_color("#A8B0BB")
    ax.tick_params(colors="#46505C", length=4)
    ax.legend(
        handles=[
            Line2D([], [], color=color, alpha=0.28, linewidth=1.2, label="Per episode"),
            Line2D([], [], color=color, linewidth=2.5, label=f"{WINDOW}-episode moving average"),
        ],
        loc="upper right",
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=0.94,
        fontsize=9.5,
    )
    if percent:
        # Keep the full-range curve while making the low-DVP training trend readable.
        detail = ax.inset_axes([0.36, 0.34, 0.60, 0.40])
        detail.plot(episodes, values, color=color, alpha=0.23, linewidth=0.6)
        detail.plot(episodes, average, color=color, linewidth=1.6)
        detail.set_xlim(0, 300)
        detail.set_ylim(0, 6)
        detail.set_xticks([0, 100, 200, 300])
        detail.set_yticks([0, 2, 4, 6])
        detail.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
        detail.set_title("Detail: 0-6%", loc="left", fontsize=9, color="#637080", pad=5)
        detail.tick_params(labelsize=8, length=3, colors="#637080")
        detail.grid(axis="y", color="#E8ECF0", linewidth=0.6)
        detail.set_axisbelow(True)
        for spine in detail.spines.values():
            spine.set_color("#B6BEC8")
            spine.set_linewidth(0.7)


def save_figure(fig, filename):
    for extension in ("png", "pdf"):
        path = OUTPUT / f"{filename}.{extension}"
        fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
        print(path)
    plt.close(fig)


def main():
    source, rows, episodes, ee, dvp = load_history()
    ee_average = trailing_average(ee)
    dvp_average = trailing_average(dvp)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.labelsize": 11.5,
        "axes.labelcolor": "#253140",
        "text.color": "#172332",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    metrics = [
        (ee, ee_average, "Energy efficiency", "EE (bit/J)", "#1765A3", False, "ee"),
        (dvp, dvp_average, "Delay violation probability", "DVP", "#C45C24", True, "dvp"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.1))
    for ax, (values, average, title, ylabel, color, percent, _) in zip(axes, metrics):
        draw_axis(ax, episodes, values, average, title, ylabel, color, percent)
    fig.suptitle("No Shaping | Training curves", fontsize=20, fontweight="bold", x=0.06, ha="left", y=0.99)
    fig.text(0.06, 0.90, "Episodes 1-300  |  Training seed 20260817", fontsize=10.5, color="#637080")
    fig.subplots_adjust(left=0.06, right=0.985, bottom=0.14, top=0.79, wspace=0.25)
    save_figure(fig, "noshaping_training_curves")

    for values, average, title, ylabel, color, percent, name in metrics:
        fig, ax = plt.subplots(figsize=(8.0, 4.9))
        draw_axis(ax, episodes, values, average, f"No Shaping | {title}", ylabel, color, percent)
        fig.tight_layout(pad=1.6)
        save_figure(fig, f"noshaping_training_{name}")

    with (OUTPUT / "noshaping_training_curve_data.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["episode", "ee_bit_per_j", "dvp_percent", "ee_trailing20_bit_per_j", "dvp_trailing20_percent"])
        for ep, energy_efficiency, probability, smoothed_ee, smoothed_dvp in zip(episodes, ee, dvp, ee_average, dvp_average):
            writer.writerow([int(ep), energy_efficiency, probability,
                             "" if np.isnan(smoothed_ee) else smoothed_ee,
                             "" if np.isnan(smoothed_dvp) else smoothed_dvp])

    summary = {
        "source": str(source),
        "training_seed": int(rows[0]["training_seed"]),
        "episode_count": len(rows),
        "moving_average": {"window": WINDOW, "alignment": "trailing", "minimum_periods": WINDOW, "aggregation": "arithmetic_mean_of_episode_metrics"},
        "ee_definition": "complete useful bits (timely + late) / UAV mobility energy, bit/J",
        "dvp_definition": "system violated packets / system eligible packets, percent",
        "axis_policy": "linear, zero-based; main axes include all per-episode extrema; DVP inset shows 0-6% detail",
        "first20_mean": {"ee_bit_per_j": float(ee[:20].mean()), "dvp_percent": float(dvp[:20].mean())},
        "last20_mean": {"ee_bit_per_j": float(ee[-20:].mean()), "dvp_percent": float(dvp[-20:].mean())},
        "last_episode": {"ee_bit_per_j": float(ee[-1]), "dvp_percent": float(dvp[-1])},
    }
    (OUTPUT / "noshaping_training_curve_metadata.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
