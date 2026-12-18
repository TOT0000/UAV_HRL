"""Overlay no-shaping Ours and centralized MATD3 in the P5C1 paper style."""

import csv
import hashlib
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
OUTPUT = RESULTS / "plots/critic_comparison"
WINDOW = 50
RUNS = (
    {
        "label": "Ours",
        "critic": "local",
        "shaping_enabled": False,
        "color": "#0072B2",
        "run": RESULTS / "NoShaping_e300/td3_dinkelbach/run-seed20260817-4352410-20261217T054952997437Z-67df63c8",
    },
    {
        "label": "MATD3",
        "critic": "centralized",
        "shaping_enabled": True,
        "color": "#009E73",
        "run": RESULTS / "MATD3_local_e300/td3_dinkelbach/run-seed20260817-4352410-20261217T054952908438Z-5a01fb9d",
    },
)


def load_run(spec):
    path = spec["run"] / "training_history.jsonl"
    source = path.read_bytes()
    commit = json.loads((spec["run"] / "training_history_commit.json").read_text(encoding="utf-8"))
    if hashlib.sha256(source).hexdigest() != commit["jsonl_sha256"]:
        raise ValueError(f"Training history hash differs from committed history: {path}")
    rows = [json.loads(line) for line in source.decode("utf-8").splitlines() if line.strip()]
    rows.sort(key=lambda row: int(row["episode"]))
    episodes = [int(row["episode"]) for row in rows]
    if episodes != list(range(1, 301)):
        raise ValueError(f"Expected complete episodes 1..300: {path}")
    normalized = normalize_episode_ee("td3_dinkelbach", rows, window=WINDOW)
    ee = [row["raw_energy_efficiency_bit_per_j"] for row in normalized]
    ee_mean = [row["trailing_50_energy_efficiency_bit_per_j"] for row in normalized]
    dvp = []
    for row, energy_efficiency in zip(rows, ee):
        if not math.isclose(energy_efficiency, float(row["energy_efficiency_mbit_per_j"]) * 1e6, rel_tol=1e-10):
            raise ValueError("Recorded EE does not match complete-useful-bit / mobility-energy EE")
        probability = float(row["system_violation_probability"])
        if not math.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError("Invalid training system DVP")
        expected = int(row["system_violated_packets"]) / int(row["system_eligible_packets"])
        if not math.isclose(probability, expected, abs_tol=1e-12):
            raise ValueError("DVP differs from the system packet-count ratio")
        dvp.append(probability * 100)
    settings = json.loads((spec["run"].parent.parent / "verification_settings.json").read_text(encoding="utf-8"))
    expected_shaping = "1" if spec["shaping_enabled"] else "0"
    if settings["UAV_VERIFY_PBRS"] != expected_shaping or settings["UAV_VERIFY_PBRS_CONN"] != expected_shaping:
        raise ValueError(f"Shaping settings do not match the plotted label: {spec['label']}")
    expected_marl = "matd3_local" if spec["critic"] == "centralized" else "none"
    if settings["UAV_VERIFY_MARL"] != expected_marl:
        raise ValueError(f"Critic settings do not match the plotted label: {spec['label']}")
    if float(settings["UAV_VERIFY_MU_TARGET"]) != 0.01 or float(settings["UAV_VERIFY_ROUTE_TARGET"]) != 0.01:
        raise ValueError("All compared runs must use 1% movement/routing targets")
    return {
        **spec, "source": str(path), "source_sha256": commit["jsonl_sha256"],
        "training_seed": commit["training_seed"],
        "training_manifest_hash": commit["training_manifest_hash"],
        "episodes": episodes, "ee": ee, "ee_mean": ee_mean,
        "dvp": dvp, "dvp_mean": causal_trailing_average(dvp, window=WINDOW),
    }


def draw(data, metric, upper, ylabel):
    settings = dict(matplotlib.rcParamsDefault)
    settings.update({
        "font.family": "DejaVu Sans", "font.size": 20, "axes.linewidth": 1.6,
        "xtick.major.width": 1.4, "ytick.major.width": 1.4,
        "xtick.major.size": 6, "ytick.major.size": 6,
    })
    with plt.rc_context(settings):
        figure, axis = plt.subplots(figsize=(9.6, 5.8), dpi=300)
        for run in data:
            axis.plot(run["episodes"], run[metric], color=run["color"], linewidth=0.7, alpha=0.18, zorder=2)
        for run in data:
            axis.plot(run["episodes"], run[f"{metric}_mean"], color=run["color"], linewidth=2.2, label=run["label"], zorder=3)
        if metric == "dvp":
            axis.axhline(1, color="black", linewidth=1.6, linestyle=(0, (6, 4)), label="Target (1%)", zorder=4)
        axis.set_xlim(0, 306)
        axis.set_ylim(0, upper)
        axis.set_xticks(range(0, 301, 50))
        axis.set_yticks(range(0, int(upper) + 1, 100 if metric == "ee" else 2))
        axis.grid(True, color="#d9d9d9", linewidth=0.9)
        axis.set_axisbelow(True)
        for side in ("top", "right", "bottom", "left"):
            axis.spines[side].set_visible(True)
            axis.spines[side].set_color("black")
        axis.set_xlabel("Episode", fontsize=28)
        axis.set_ylabel(ylabel, fontsize=26)
        axis.tick_params(labelsize=22)
        legend = axis.legend(loc="upper right" if metric == "dvp" else "upper left", fontsize=22, frameon=True, fancybox=True,
                             framealpha=1.0, edgecolor="#bfbfbf", handlelength=2.6)
        legend.get_frame().set_linewidth(1.2)
        figure.tight_layout()
        for extension in ("png", "pdf"):
            path = OUTPUT / f"critic_comparison_{metric}.{extension}"
            figure.savefig(path, dpi=300, facecolor="white")
            print(path)
        plt.close(figure)


def main():
    data = [load_run(spec) for spec in RUNS]
    if len({run["training_seed"] for run in data}) != 1 or len({run["training_manifest_hash"] for run in data}) != 1:
        raise ValueError("The compared runs must share training seed and manifest")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    ee_upper = math.ceil(max(max(run["ee"]) for run in data) / 100) * 100
    dvp_upper = max(10, math.ceil(max(max(run["dvp_mean"]) for run in data) * 1.05 / 2) * 2)
    draw(data, "ee", ee_upper, "Energy efficiency (bit/J)")
    draw(data, "dvp", dvp_upper, "Delay violation prob. (%)")
    with (OUTPUT / "critic_comparison_data.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["label", "critic", "shaping_enabled", "episode", "ee_bit_per_j", "ee_trailing50_bit_per_j", "dvp_percent", "dvp_trailing50_percent"])
        for run in data:
            for index, episode in enumerate(run["episodes"]):
                writer.writerow([run["label"], run["critic"], run["shaping_enabled"], episode, run["ee"][index], run["ee_mean"][index], run["dvp"][index], run["dvp_mean"][index]])
    metadata = {
        "style_reference": str(Path(__file__).with_name("plot_paper_curves.py")),
        "reference_images": ["P5C1_ours_ee.png", "P5C1_ours_dvp.png"],
        "data_kind": "training episodes with exploration, not deterministic checkpoint evaluations",
        "episode_range": [1, 300], "smoothing": "causal 50-episode arithmetic mean; expanding first49",
        "ee_definition": "complete useful bits (timely plus late) / mobility energy, bit/J",
        "dvp_definition": "system violated packets / eligible packets, percent",
        "axes": {"ee_y_range": [0, ee_upper], "dvp_y_range": [0, dvp_upper], "dvp_target_percent": 1,
                 "dvp_upper_definition": "includes every smoothed value with headroom; some raw spikes exceed the visible range",
                 "dvp_legend_position": "upper right, avoiding the early moving-average peak"},
        "runs": [
            {
                key: run[key]
                for key in ("label", "critic", "shaping_enabled", "color", "source", "source_sha256", "training_seed", "training_manifest_hash")
            } | {
                "last50_mean_ee_bit_per_j": run["ee_mean"][-1],
                "last50_mean_dvp_percent": run["dvp_mean"][-1],
                "maximum_smoothed_dvp_percent": max(run["dvp_mean"]),
                "raw_dvp_above_display": [
                    {"episode": ep, "dvp_percent": value}
                    for ep, value in zip(run["episodes"], run["dvp"]) if value > dvp_upper
                ],
            }
            for run in data
        ],
    }
    (OUTPUT / "critic_comparison_metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
