"""Read-only summary of noise-free evaluations for several groups and checkpoints.

usage: python compare_groups.py PREFIX[:LABEL] [PREFIX[:LABEL] ...]
For each PREFIX it looks for eval_logs/{PREFIX}_ep{50,100,150}_{actor,random}_diag.log, reads the
evaluation directory printed in each log, and reports per checkpoint: EE, mean DVP, pooled FOV/COM
violation rates, seconds stuck with no physical GS path (HOL events > 0.25 s), and the paired
difference against the same checkpoint's random-movement baseline (same routing / triggers).
"""
import csv
import json
import os
import re
import statistics as st
import sys

LOGS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_logs")


def eval_dir(log_name):
    path = os.path.join(LOGS, log_name + ".log")
    if not os.path.exists(path):
        return None
    text = open(path, encoding="utf-8", errors="replace").read()
    match = re.findall(r'"evaluation_directory": "([^"]+)"', text)
    return json.loads('"' + match[-1] + '"').removeprefix("\\\\?\\") if match else None


def load(directory):
    rows = {r["scenario_id"]: r for r in csv.DictReader(open(os.path.join(directory, "per_episode.csv"), encoding="utf-8"))}
    stuck = 0.0
    events_path = os.path.join(directory, "hol_blocking_events.csv")
    if os.path.exists(events_path):
        for e in csv.DictReader(open(events_path, encoding="utf-8")):
            if float(e["duration_seconds"]) > 0.25 and e["no_physical_gs_path"] == "True":
                stuck += float(e["duration_seconds"])
    return rows, stuck


def pooled(rows, task):
    return 100.0 * sum(float(r[f"{task}_violation_packets"]) for r in rows.values()) / sum(
        float(r[f"{task}_eligible_packets"]) for r in rows.values())


def paired(a, b, field, scale):
    common = sorted(set(a) & set(b))
    d = [(float(a[s][field]) - float(b[s][field])) * scale for s in common]
    return st.mean(d), st.stdev(d) / len(d) ** 0.5, d


print(f"{'group':<22s}{'ckpt':>5s} {'EE':>7s} {'DVP%':>6s} {'FOV%':>6s} {'COM%':>6s} {'noPath s':>9s} | "
      f"{'EE-rand (SE, wins)':>22s} {'DVP-rand pp (SE, lower)':>25s}")
for arg in sys.argv[1:]:
    prefix, _, label = arg.partition(":")
    label = label or prefix
    for ep in (50, 100, 110, 120, 130, 140, 150, 200, 250, 260, 270, 280, 290, 300):
        actor_dir = eval_dir(f"{prefix}_ep{ep}_actor_diag")
        random_dir = eval_dir(f"{prefix}_ep{ep}_random_diag")
        if actor_dir is None:
            continue
        rows, stuck = load(actor_dir)
        ee = st.mean(float(r["energy_efficiency_mbit_per_j"]) * 1e6 for r in rows.values())
        dvp = st.mean(float(r["delay_violation_probability"]) * 100 for r in rows.values())
        cells = ""
        if random_dir is not None:
            rand_rows, _ = load(random_dir)
            m_ee, se_ee, d_ee = paired(rows, rand_rows, "energy_efficiency_mbit_per_j", 1e6)
            m_dv, se_dv, d_dv = paired(rows, rand_rows, "delay_violation_probability", 100)
            cells = (f"{m_ee:+7.1f} ({se_ee:4.1f}, {sum(x > 0 for x in d_ee):2d}/10) "
                     f"{m_dv:+8.2f} ({se_dv:4.2f}, {sum(x < 0 for x in d_dv):2d}/10)")
        print(f"{label:<22s}{ep:>5d} {ee:7.1f} {dvp:6.2f} {pooled(rows, 'fov'):6.2f} {pooled(rows, 'com'):6.2f} "
              f"{stuck:9.0f} | {cells}")
