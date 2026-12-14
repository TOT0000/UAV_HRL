"""Paired comparison of noise-free evaluations on the same test scenarios.

usage: python compare_eval.py LABEL=EVAL_DIR [LABEL=EVAL_DIR ...]
EVAL_DIR is an evaluation leaf containing per_episode.csv.
"""
import csv
import statistics as st
import sys


def load(path):
    with open(path + "/per_episode.csv", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return {r["scenario_id"]: r for r in rows}


data = {}
for arg in sys.argv[1:]:
    label, path = arg.split("=", 1)
    data[label] = load(path)

common = sorted(set.intersection(*(set(v) for v in data.values())))
print(f"paired test scenarios: {len(common)}")
print(f"{'label':<16s} {'EE bit/J':>9s} {'DVP %':>7s} {'Mbit':>8s} {'Energy MJ':>10s}   per-scenario EE")
summary = {}
for label, rows in data.items():
    ee = [float(rows[s]["energy_efficiency_mbit_per_j"]) * 1e6 for s in common]
    dvp = [float(rows[s]["delay_violation_probability"]) * 100 for s in common]
    mbit = [float(rows[s]["total_all_useful_mbits"]) for s in common]
    energy = [float(rows[s]["total_mobility_energy_j"]) / 1e6 for s in common]
    summary[label] = ee
    print(f"{label:<16s} {st.mean(ee):9.1f} {st.mean(dvp):7.2f} {st.mean(mbit):8.1f} {st.mean(energy):10.3f}   "
          + " ".join(f"{x:4.0f}" for x in ee))

labels = list(summary)
for i, a in enumerate(labels):
    for b in labels[i + 1:]:
        diff = [x - y for x, y in zip(summary[a], summary[b])]
        wins = sum(d > 0 for d in diff)
        sd = st.stdev(diff) if len(diff) > 1 else float("nan")
        se = sd / len(diff) ** 0.5
        print(f"{a} - {b}: mean EE diff {st.mean(diff):+7.1f} (SE {se:5.1f}), {a} higher in {wins}/{len(diff)}")
