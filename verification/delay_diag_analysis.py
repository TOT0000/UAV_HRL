"""Read-only breakdown of delay diagnostics (delay_diagnostic_summary.json, violated_packet_context.csv,
hol_blocking_events.csv) by task type.

usage: python delay_diag_analysis.py LABEL=EVAL_DIR [LABEL=EVAL_DIR ...]
Categories are observational exposure flags from the simulator's own diagnostics (not causal proof).
"""
import csv
import json
import statistics as st
import sys

CATS = (
    ("behind_locked_receiver_out_of_range_hol", "排在「鎖定接收端已飛出範圍」的封包後面"),
    ("direct_locked_receiver_out_of_range", "自己鎖定的接收端飛出範圍"),
    ("lost_mode_route_while_queued", "排隊時失去合法路由"),
    ("no_physical_gs_path_at_first_violation", "違規當下沒有實體路徑到 GS"),
    ("physical_path_but_mode_excluded_at_first_violation", "有實體路徑但被路由規則排除"),
)


def pct(x, n):
    return 100.0 * x / n if n else float("nan")


for arg in sys.argv[1:]:
    label, d = arg.split("=", 1)
    s = json.load(open(d + "/delay_diagnostic_summary.json", encoding="utf-8"))
    pk = list(csv.DictReader(open(d + "/violated_packet_context.csv", encoding="utf-8")))
    ev = list(csv.DictReader(open(d + "/hol_blocking_events.csv", encoding="utf-8")))
    print(f"==================== {label}  ({s['episode_count']} episodes, {s['blocking_event_count']} HOL blocking events)")
    for task in ("FOV", "COM"):
        t = s["by_task"][task]
        n = t["violated_packet_count"]
        print(f"--- {task}: violated {n:,} / eligible {t['eligible_packet_count']:,} ({pct(n, t['eligible_packet_count']):.2f}%) | "
              f"first violation at stage: " + ", ".join(f"{k} {pct(v, n):.1f}%" for k, v in t["first_violation_stage_distribution"].items()))
        cats = t["categories"]
        for key, zh in CATS:
            if key in cats:
                print(f"    {zh:<26s}: {pct(cats[key]['packet_count'], n):5.1f}%")
        none = t["category_overlap_distribution"].get("none", 0)
        print(f"    {'以上皆無(其他原因)':<26s}: {pct(none, n):5.1f}%")
        rows = [r for r in pk if r["task_type"] == task and r["first_violation_stage"] == "UAV"]
        if rows:
            hol = sum(r["was_uav_hol"] == "True" for r in rows)
            ahead = [int(float(r["packets_ahead"])) for r in rows if r["packets_ahead"] not in ("", None)]
            hol_lock = sum(r["hol_partial_hop_started"] == "True" for r in rows)
            print(f"    違規當下自己就在佇列最前面: {pct(hol, len(rows)):.1f}% | 前面排的封包數 中位數 {st.median(ahead) if ahead else float('nan'):.0f}"
                  f"、p90 {sorted(ahead)[int(0.9 * (len(ahead) - 1))] if ahead else float('nan')} | 最前面的封包已傳到一半: {pct(hol_lock, len(rows)):.1f}%")
    print("--- HOL blocking events (one packet stuck at the head of a UAV queue):")
    for task in ("FOV", "COM"):
        es = [e for e in ev if e["hol_task_type"] == task]
        if not es:
            print(f"    HOL={task}: 0 events")
            continue
        dur = sorted(float(e["duration_seconds"]) for e in es)
        out = sum(e["locked_receiver_out_of_range"] == "True" for e in es)
        behind = [int(float(e["behind_packet_count"] or 0)) for e in es]
        dfov = sum(int(float(e["downstream_violated_fov_count"] or 0)) for e in es)
        dcom = sum(int(float(e["downstream_violated_com_count"] or 0)) for e in es)
        print(f"    HOL={task}: {len(es)} events | duration median {st.median(dur):.2f} s, p90 {dur[int(0.9 * (len(dur) - 1))]:.1f} s, max {dur[-1]:.1f} s | "
              f"locked receiver out of range {pct(out, len(es)):.0f}% | packets stuck behind: median {st.median(behind):.0f}, total {sum(behind):,} | "
              f"downstream violations caused: FOV {dfov:,}, COM {dcom:,}")
