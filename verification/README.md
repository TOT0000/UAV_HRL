# Verification experiment scripts

Launch, evaluation and analysis scripts for the verification runs (December 2026).
All verification behaviour in the code is behind `UAV_VERIFY_*` environment switches that are
**off by default**, so the default code path is unchanged unless an env file below is sourced.

> The scripts use absolute paths (`C:/Users/admin/Desktop/112503003/...`, Git Bash `/c/...`).
> Edit them before running on another machine.

## Named final version

`FINAL_VERSION/` gives the final method (`Ours`), the movement-layer baselines (`MATD3`, `MAPPO`,
`SingleAgentTD3`, `Random`) and the ablations (`Ablation/A1`-`A9`) readable names; see `FINAL_VERSION/README.md`.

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
| **Final_e300** | `final_env.sh` | **final version (Ours)**: NoShaping_e300 + per-UAV routing reward (bits delivered in a slot split over the UAVs that handled each packet; `UAV_VERIFY_ROUTE_LOCAL_REWARD=1`) |
| NoShaping_e300 | `noshaping_env.sh` | P5C1e300_idle_route1_c9util_conn with all reward shaping off |
| FinalRel_e300 | `final_rel_env.sh` | Final_e300 with the movement delay dual unified with the routing one (relative-error update, eta 0.13, cost mu * b-bar per violation) |
| MATD3_final_e300 | `matd3_final_env.sh` | Final_e300 with an MATD3 movement layer (individual rewards, centralized twin critics on the global state and all actions) |
| Central_e300 | `central_final_env.sh` | Final_e300 with a single-agent TD3 movement layer (one actor/critic over the joint action, team reward) |
| MAPPO_e300 | `mappo_final_env.sh` | Final_e300 with a MAPPO movement layer, MAPPO default exploration (initial std 1.0, entropy 0.01) |
| MAPPO2_e300 | `mappo2_final_env.sh` | MAPPO_e300 with initial std 0.2 and no entropy bonus |
| RandMove_e300 | `randmove_final_env.sh` | Final_e300 with uniform random movement for the whole run (routing still trained) |
| P5C1e300_idle_route1_c9util_conn | `p5c1_e300_idle_route1_c9util_conn_env.sh` | idle + route1 + quality-based C9 penalty (weight 1.0) + shared direct connectivity penalty (weight 2) + connectivity observation |
| P5C1e300_idle_c9util | `p5c1_e300_idle_c9util_env.sh` | idle + quality-based C9 penalty, `1 - coverage * image quality` averaged over FOV UAVs (weight 1.0) |
| P5C1e300_idle_route1_c9w05 | `p5c1_e300_idle_route1_c9w05_env.sh` | idle + route1 + quality-based C9 penalty with weight 0.5 |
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
| **Final_e300 (Ours)** | 260-300 | **310.8** | 0.69% |
| FinalRel_e300 | 260-300 | 307.6 | **0.50%** |
| NoShaping_e300 | 260-300 | 306.1 | 0.67% |
| P5C1e300_idle_route1_c9util_conn | 260-300 | 302.5 | 0.61% |
| P5C1e300_idle_c9util | 260-300 | 288.8 | 1.67% |
| P5C1e300_idle_route1_c9w05 | 260-300 | 279.6 | 1.67% |
| P5C1e300_idle | 260-300 | 259.7 | 0.73% |
| P5C1e300_route1 | 260-300 | 247.6 | 0.79% |
| P5C1_explore300 | 260-300 | 240.2 | 1.05% |
| P5C1e300_idle_route1 | 260-300 | 234.4 | 1.18% |
| P10_explore300 | 260-300 | 225.9 | 1.97% |
| P9_mucap9 | 110-150 | 221.8 | 1.39% |
| P8_periodic | 110-150 | 214.0 | 1.30% |
| P8_pen_pbrs | 110-150 | 210.2 | 1.91% |
| P8_directpen | 110-150 | 180.0 | 1.46% |

Movement-layer architectures on the final version (same rewards, routing and task assignment):

| Movement layer | Run | EE | DVP |
|---|---|---|---|
| **Ours** (parameter-shared TD3, per-UAV reward, local critic) | Final_e300 | **310.8** | **0.69%** |
| MATD3 (per-UAV reward, centralized critic) | MATD3_final_e300 | 211.9 | 1.71% |
| Random movement | RandMove_e300 | 208.4 | 3.79% |
| Single-agent TD3 (team reward) | Central_e300 | 147.3 | 16.30% |
| MAPPO (std 0.2, no entropy bonus) | MAPPO2_e300 | 95.2 | 12.19% |
| MAPPO (defaults) | MAPPO_e300 | 37.9 | 76.72% |

All results come from a single training seed (20260817), with the same 300-episode budget and no extra tuning of
the baselines.

## Resuming and running detached

- `launch_resume.sh <RUN_NAME> <env file> 0.95 0` resumes a run from its latest full checkpoint. Trim `train.log` to the
  checkpoint episode first. The per-UAV local rewards are restored from `verify_factored_local_epNNNN.npz`; a missing or
  mismatching dump aborts the resume.
- `run_detached.py <LOG> <SCRIPT> [ARGS...]` starts a launcher outside the editor's process tree, so closing the editor
  does not stop training.

## Analysis and plotting scripts

The latest comparison uses `NoShaping_e300` as **Ours** (blue) and
`MATD3_local_e300` as **MATD3** (green). Ours has both PBRS switches disabled;
the MATD3 run has shaping enabled, so the plotted comparison changes both
the critic input and shaping. Both runs use 1% movement and routing DVP targets.
Use `noshaping_env.sh` and `matd3_local_env.sh` for these configurations.

Run the following from the repository root using the environment with
Matplotlib and NumPy installed:

```bash
python verification/plot_critic_comparison.py
python verification/plot_noshaping_paper_curves.py
python verification/plot_noshaping_training.py
```

The scripts read the existing experiment histories; they do not start training.
Their default results directory matches the local layout
`<workspace>/verification_20261210/UAV_HRL_verify` and
`<workspace>/results/verification_20261210`. On another machine, set
`UAV_RESULTS_ROOT` to the directory containing `NoShaping_e300` and
`MATD3_local_e300` before running. `UAV_WORKSPACE_ROOT` can instead override
the workspace used for the default results path. Histories, model checkpoints
and generated plots remain outside Git.

- `c9util_compare.py "260 270 280 290 300" NEW_PREFIX OTHER_PREFIX...`: paired comparison averaged over model snapshots
- `geom_eval.py`: noise-free flights that log FOV altitude, distance and sensing quality

- `compare_groups.py`: snapshot-averaged EE/DVP and paired per-scenario comparisons between runs
- `e2e_percentiles.py`, `hol_lock_breakdown.py`, `hop_analysis.py`, `delay_diag_analysis.py`: end-to-end delay and head-of-line stall analysis
- `plot_paper_curves.py`, `plot_compare_curves.py`, `plot_p4_curves.py`: training curves
- the remaining `*.py` files are one-off probes used while diagnosing the movement layer
