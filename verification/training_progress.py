"""Read-only progress table for verification runs vs. baselines (same TRAIN scenarios, paired by episode)."""
import glob
import json
import os
import statistics as st

ROOT = r"C:\Users\admin\Desktop\112503003\results"
BASELINES = {
    "A_legacy(base)": os.path.join(ROOT, r"periodic_20s\td3_dinkelbach\run-seed20260817-7fbf264-20261208T142204737628Z-8fcc0686"),
    "HF_antisat": os.path.join(ROOT, r"height_feasible_antisat\A\td3_dinkelbach\run-seed20260817-7fbf264-20261209T221523603005Z-8fbfffa8"),
}
VERIFY = ("V1_delay_off", "V2_gamma099", "V3_sincos_antisat", "V4_combined",
          "W1_utility_c9", "W2_mucap_gamma099", "W3_utility_mucap_gamma099", "P1_factored", "P2_factored_attrib", "P3_attrib_pbrs", "P4_attrib_pbrs_conn", "M1_matd3", "I1_indep_team", "P5_target8", "P6_bits_cost")
WINDOWS = ((1, 20), (21, 60), (61, 100), (101, 150))


def load(run):
    path = os.path.join(run, "training_history.jsonl")
    if not os.path.exists(path):
        return {}
    rows = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                row = json.loads(line)
                rows[int(row["episode"])] = row
    return rows


runs = dict(BASELINES)
for name in VERIFY:
    found = sorted(glob.glob(os.path.join(ROOT, "verification_20261210", name, "td3_dinkelbach", "run-*")))
    if found:
        runs[name] = found[-1]
data = {label: load(path) for label, path in runs.items()}
base = data["A_legacy(base)"]

print(f"{'run':<20s}{'done':>5s}" + "".join(f"{f'ep {a}-{b}':>22s}" for a, b in WINDOWS) + f"{'last20':>22s}")
for label, rows in data.items():
    done = max(rows) if rows else 0
    cells = []
    windows = list(WINDOWS) + [(max(1, min(done, 150) - 19), min(done, 150))]
    for a, b in windows:
        eps = [e for e in range(a, b + 1) if e in rows]
        if not eps:
            cells.append(f"{'-':>22s}")
            continue
        ee = st.mean(rows[e]["energy_efficiency_mbit_per_j"] * 1e6 for e in eps)
        dvp = st.mean(rows[e]["system_violation_probability"] * 100 for e in eps)
        cells.append(f"{ee:6.1f} /{dvp:5.1f}% (n={len(eps):2d})".rjust(22))
    print(f"{label:<20s}{done:>5d}" + "".join(cells))

print("\nPaired EE difference vs A_legacy on identical episodes (post-warmup ep>=21):")
for label, rows in data.items():
    if label == "A_legacy(base)":
        continue
    eps = [e for e in rows if e >= 21 and e in base and e <= 150]
    if len(eps) < 2:
        continue
    diff = [(rows[e]["energy_efficiency_mbit_per_j"] - base[e]["energy_efficiency_mbit_per_j"]) * 1e6 for e in eps]
    se = st.stdev(diff) / len(diff) ** 0.5
    wins = sum(d > 0 for d in diff)
    print(f"  {label:<20s} n={len(eps):3d}  mean diff {st.mean(diff):+7.1f} bit/J (SE {se:4.1f})  higher in {wins}/{len(eps)}")

print("\nWarmup sanity (ep 1-20 should match A_legacy when RNG streams are shared):")
for label, rows in data.items():
    eps = [e for e in range(1, 21) if e in rows]
    if eps:
        print(f"  {label:<20s} warmup mean EE {st.mean(rows[e]['energy_efficiency_mbit_per_j'] * 1e6 for e in eps):7.2f} (n={len(eps)})")
print("\nWarmup reference: ep 1-20 uniform random movement ~= 179.5 bit/J.")
