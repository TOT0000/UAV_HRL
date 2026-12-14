"""Read-only: split HOL blocking events by whether a slot-boundary lock release (option A) could act on them.

usage: python hol_lock_breakdown.py LABEL=EVAL_DIR [LABEL=EVAL_DIR ...]

Positions only change at routing-slot boundaries (0.25 s substeps applied before each routing decision),
and every HOL event's conditions are evaluated at a slot boundary, so each event is classified by what the
routing layer saw at the decision point.
"""
import csv
import sys
from collections import defaultdict


def b(x):
    return str(x).strip() == "True"


def classify(e):
    lock = str(e["receiver_lock"]).strip() not in ("", "None")
    if lock:
        if b(e["locked_receiver_out_of_range"]):
            return "L1 鎖定接收端在決策點已超出範圍"
        if b(e["physical_path_but_mode_excluded"]) or b(e["receiver_lock_excluded_actions"]):
            return "L2 鎖定接收端仍在範圍內，但被路由規則排除"
        if b(e["no_physical_gs_path"]):
            return "L3 鎖定接收端在範圍內，但沒有實體路徑到 GS"
        return "L4 鎖定接收端在範圍內且可選，仍沒進度"
    if b(e["no_physical_gs_path"]):
        return "N1 未鎖定：沒有實體路徑到 GS"
    if b(e["physical_path_but_mode_excluded"]):
        return "N2 未鎖定：有實體路徑，但被路由規則排除"
    return "N3 未鎖定：其他"


for arg in sys.argv[1:]:
    label, d = arg.split("=", 1)
    ev = list(csv.DictReader(open(d + "/hol_blocking_events.csv", encoding="utf-8")))
    agg = defaultdict(lambda: [0, 0.0, 0, 0, 0])
    for e in ev:
        k = classify(e)
        a = agg[k]
        a[0] += 1
        a[1] += float(e["duration_seconds"] or 0)
        a[2] += int(float(e["downstream_violated_fov_count"] or 0))
        a[3] += int(float(e["downstream_violated_com_count"] or 0))
        a[4] += b(e["partial_hop_started"])
    n = sum(v[0] for v in agg.values())
    dur = sum(v[1] for v in agg.values())
    fov = sum(v[2] for v in agg.values())
    com = sum(v[3] for v in agg.values())
    print(f"==== {label}: {n} events, total stuck {dur:,.0f} s, downstream violations FOV {fov:,} COM {com:,}")
    print(f"{'類別':<34s} {'事件':>9s} {'卡住秒數':>12s} {'下游FOV違規':>12s} {'下游COM違規':>12s} {'已傳一半':>6s}")
    for k in sorted(agg):
        c, s, f, m, p = agg[k]
        print(f"{k:<34s} {c:4d} ({100*c/n:4.1f}%) {s:7.0f} ({100*s/dur:4.1f}%) {f:6d} ({100*f/max(fov,1):4.1f}%) "
              f"{m:6d} ({100*m/max(com,1):4.1f}%) {p:4d}")
    # Distance of locked receivers for in-range lock cases
    inr = [float(e["locked_receiver_distance_m"]) for e in ev
           if str(e["receiver_lock"]).strip() not in ("", "None") and not b(e["locked_receiver_out_of_range"])
           and e["locked_receiver_distance_m"] not in ("", "None")]
    if inr:
        inr.sort()
        print(f"  在範圍內的鎖定接收端距離：中位數 {inr[len(inr)//2]:.0f} m，最小 {inr[0]:.0f} m，最大 {inr[-1]:.0f} m (n={len(inr)})")
