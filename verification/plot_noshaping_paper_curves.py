"""Draw NoShaping training curves in the supplied P5C1 reference-image style.

Uses the metric helpers from build_paper_figures.py and the visual settings
from verification_20261210/plot_paper_curves.py, which produced the reference.
"""

import csv
import json
import math
import os
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


PAPER_CODE = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("UAV_WORKSPACE_ROOT", PAPER_CODE.parents[1]))
sys.path.insert(0, str(PAPER_CODE))

from paper_metrics import causal_trailing_average, normalize_episode_ee


RESULTS = Path(os.environ.get("UAV_RESULTS_ROOT", ROOT / "results/verification_20261210"))
EXPERIMENT = RESULTS / "NoShaping_e300"
RUN = EXPERIMENT / (
    "td3_dinkelbach/"
    "run-seed20260817-4352410-20261217T054952997437Z-67df63c8"
)
OUTPUT = EXPERIMENT / "plots/reference_style"
WINDOW = 50
LABEL = "ours"
STYLE = {"label": LABEL, "color": "#0072B2", "raw_color": "#0072B2", "raw_alpha": 0.18}


def save_curve(episodes, raw, averaged, ylabel, stem, metric):
    style = STYLE
    is_dvp = "DVP" in stem
    upper = 10.0 if is_dvp else math.ceil(max(raw) / 100) * 100.0
    settings = dict(matplotlib.rcParamsDefault)
    settings.update({
        "font.family": "DejaVu Sans", "font.size": 20, "axes.linewidth": 1.6,
        "xtick.major.width": 1.4, "ytick.major.width": 1.4,
        "xtick.major.size": 6, "ytick.major.size": 6,
    })
    with plt.rc_context(settings):
        figure, axis = plt.subplots(figsize=(9.6, 5.8), dpi=300)
        axis.plot(
            episodes, raw, color=style["raw_color"], linewidth=0.7,
            alpha=style["raw_alpha"], label="_nolegend_", zorder=2,
        )
        axis.plot(episodes, averaged, color=style["color"], linewidth=2.2, label=LABEL, zorder=3)
        if is_dvp:
            axis.axhline(1, color="black", linewidth=1.6, linestyle=(0, (6, 4)), zorder=4, label="Target (1%)")
        axis.set_ylim(0, upper)
        axis.set_xlim(0, episodes[-1] + max(2, round(0.02 * episodes[-1])))
        axis.set_xticks(list(range(0, episodes[-1] + 1, 50)))
        axis.set_yticks(list(range(0, int(upper) + 1, 2 if is_dvp else 100)))
        axis.set_xlabel("Episode", fontsize=28)
        axis.set_ylabel(ylabel, fontsize=26)
        axis.tick_params(labelsize=22)
        axis.grid(True, color="#d9d9d9", linewidth=0.9)
        axis.set_axisbelow(True)
        for side in ("top", "right", "bottom", "left"):
            axis.spines[side].set_visible(True)
            axis.spines[side].set_color("black")
        legend = axis.legend(
            loc="upper left", fontsize=22, frameon=True, fancybox=True,
            framealpha=1.0, edgecolor="#bfbfbf", handlelength=2.6,
        )
        legend.get_frame().set_linewidth(1.2)
        figure.tight_layout()
        if len(figure.axes) != 1:
            raise ValueError("Paper-style training outputs must have exactly one axes")
        for extension in ("png", "pdf"):
            path = OUTPUT / f"{stem}.{extension}"
            figure.savefig(path, dpi=300, facecolor="white")
            print(path)
        plt.close(figure)

    data = [
        {"episode": ep, "raw_value": value, "trailing_50_mean": average}
        for ep, value, average in zip(episodes, raw, averaged)
    ]
    with (OUTPUT / f"{stem}.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    (OUTPUT / f"{stem}.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    resolved = {
        "figure_kind": "diagnostic_training_curve_using_supplied_reference_style",
        "experiment": "NoShaping_e300",
        "formal_paper_build": False,
        "source_history": str(RUN / "training_history.jsonl"),
        "style_reference": str(Path(__file__).with_name("plot_paper_curves.py")),
        "reference_images": ["P5C1_ours_ee.png", "P5C1_ours_dvp.png"],
        "metric_helper_reference": str(PAPER_CODE / "paper_metrics.py"),
        "style": {**style, "label": LABEL},
        "axes_count": 1,
        "figsize_inches": [9.6, 5.8],
        "png_pixels": [2880, 1740],
        "display_y_range": [0, upper],
        "raw_values_above_display_range": [
            {"episode": ep, "value": value}
            for ep, value in zip(episodes, raw) if value > upper
        ],
        "metric": metric,
        "ylabel": ylabel,
        "smoothing": "causal mean over episodes max(1,e-49)..e; expanding first49",
        "training_seed": 20260817,
        "episode_count": len(episodes),
        "last_episode": {"raw": raw[-1], "trailing_50_mean": averaged[-1]},
    }
    (OUTPUT / f"{stem}_resolved_spec.json").write_text(
        json.dumps(resolved, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({"metric": metric, **resolved["last_episode"]}))


def main():
    rows = [
        json.loads(line)
        for line in (RUN / "training_history.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rows.sort(key=lambda row: int(row["episode"]))
    episodes = [int(row["episode"]) for row in rows]
    if episodes != list(range(1, 301)):
        raise ValueError("Expected exactly episodes 1..300")
    normalized = normalize_episode_ee("td3_dinkelbach", rows)
    ee_raw = [row["raw_energy_efficiency_bit_per_j"] for row in normalized]
    ee_average = [row["trailing_50_energy_efficiency_bit_per_j"] for row in normalized]
    dvp_raw = []
    for row, ee in zip(rows, ee_raw):
        if not math.isclose(ee, float(row["energy_efficiency_mbit_per_j"]) * 1e6, rel_tol=1e-10):
            raise ValueError("Paper EE helper and recorded training EE disagree")
        probability = float(row["system_violation_probability"])
        expected = int(row["system_violated_packets"]) / int(row["system_eligible_packets"])
        if not math.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError("Invalid system DVP")
        if not math.isclose(probability, expected, abs_tol=1e-12):
            raise ValueError("DVP disagrees with the system packet counts")
        dvp_raw.append(probability * 100)
    dvp_average = causal_trailing_average(dvp_raw, window=WINDOW)
    # Check the shared smoothing helper at every episode, including the initial partial windows.
    for series, smoothed in ((ee_raw, ee_average), (dvp_raw, dvp_average)):
        for index, actual in enumerate(smoothed):
            window_values = series[max(0, index - WINDOW + 1):index + 1]
            expected = math.fsum(window_values) / len(window_values)
            if not math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError("Paper moving average differs from the causal 50-episode mean")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    save_curve(
        episodes, ee_raw, ee_average, "Energy efficiency (bit/J)",
        "NoShaping_EE", "complete useful bits / mobility energy, bit/J",
    )
    save_curve(
        episodes, dvp_raw, dvp_average, "Delay violation prob. (%)",
        "NoShaping_DVP", "system violated packets / eligible packets, percent",
    )


if __name__ == "__main__":
    main()
