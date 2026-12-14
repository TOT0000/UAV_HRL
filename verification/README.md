# Verification experiment scripts

Launch, evaluation and analysis scripts for the verification runs (December 2026).
All verification behaviour in the code is behind `UAV_VERIFY_*` environment switches that are
**off by default**, so the default code path is unchanged unless an env file below is sourced.

> The scripts use absolute paths (`C:/Users/admin/Desktop/112503003/...`, Git Bash `/c/...`).
> Edit them before running on another machine.

## How a run is launched

```bash
source verification/<env file>.sh
bash verification/launch_train.sh <RUN_NAME> A on 0.95 0
# auto-evaluate model snapshots (actor + random-movement baseline, 10 noise-free test scenarios)
bash verification/auto_eval_generic.sh <RUN_NAME> <EVAL_PREFIX> <env file> <LAST_EP> "50 100 110 120 130 140 150 ..."
```

`launch_train.sh` writes every switch it was run with to `verification_settings.json` in the run folder.

## Run name -> env file

| Run | Env file | What it changes |
|---|---|---|
| P5C1_explore300 | `p5c1_e300_env.sh` | factored TD3 + attribution + PBRS (FOV/COM/conn), sub-bit lock fix (C), TD3 DVP target 1%, 300-episode exploration decay, 300 episodes |
| P5C1e300_route1 | `p5c1_e300_route1_env.sh` | P5C1_explore300 + routing DVP target 1%, relative lambda update (eta 0.13, cap 3), routing reward in Mbit, cost scaled by b-bar |
| P5C1e300_idle | `p5c1_e300_idle_env.sh` | P5C1_explore300 + idle UAVs controlled by the agent (UAV 0 stays at the GS) |
| P5C1e300_idle_route1 | `p5c1_e300_idle_route1_env.sh` | idle + route1 combined |
| P7_full | `p7_env.sh` | P7 package: degradation-triggered reassignment, no C9/COM penalty, relative dual updates on both layers, 1% targets |
| P7_unified1 | `p7_env.sh` | same as P7_full but trained before the trigger-(b) fix; evaluated with `UAV_VERIFY_P7_NO_DELIVERY=1` |
| P8_periodic | `p8_env.sh` | P7 with periodic reassignment instead of the P7 trigger |
| P9_mucap9 | `p9_env.sh` | P8 + mu capped at 9 |
| P10_explore300 | `p10_env.sh` | P8 + 300-episode exploration decay, 300 episodes |
| P8_directpen | `p8_directpen_env.sh` | P8 with shaping off and direct C9/COM/connectivity penalties |
| P8_pen_pbrs | `p8_pen_pbrs_env.sh` | P8 with direct penalties and shaping kept |

`p7_PBRS05_env.sh`, `p7_noPBRS_env.sh` and `p7_noPBRS_conn_env.sh` were prepared but their runs were stopped.
Earlier runs (P1-P6, V*, W*, M1, I1) were launched with inline `export` lines, not env files; their
`verification_settings.json` holds the switches.

## Results so far (noise-free evaluation, 10 test scenarios, mean of 5 model snapshots)

| Run | Episodes averaged | EE | DVP |
|---|---|---|---|
| P5C1e300_idle | 260-300 | 259.7 | 0.73% |
| P5C1e300_route1 | 260-300 | 247.6 | 0.79% |
| P5C1_explore300 | 260-300 | 240.2 | 1.05% |
| P10_explore300 | 260-300 | 225.9 | 1.97% |
| P9_mucap9 | 110-150 | 221.8 | 1.39% |
| P8_periodic | 110-150 | 214.0 | 1.30% |
| P8_pen_pbrs | 110-150 | 210.2 | 1.91% |
| P8_directpen | 110-150 | 180.0 | 1.46% |

## Analysis and plotting scripts

- `compare_groups.py`: snapshot-averaged EE/DVP and paired per-scenario comparisons between runs
- `e2e_percentiles.py`, `hol_lock_breakdown.py`, `hop_analysis.py`, `delay_diag_analysis.py`: end-to-end delay and head-of-line stall analysis
- `plot_paper_curves.py`, `plot_compare_curves.py`, `plot_p4_curves.py`: training curves
- the remaining `*.py` files are one-off probes used while diagnosing the movement layer
