# FINAL_VERSION

Named view of the final method, the movement-layer baselines and the ablations.

- `results/FINAL_VERSION/<name>` is a directory junction to the original run folder in
  `results/verification_20261210/`, so every recorded path stays valid.
- `verification/FINAL_VERSION/<name>_env.sh` sources the original env file, so the switches are identical.

Launch any of them exactly like the original runs:

```bash
source verification/FINAL_VERSION/Ours_env.sh
bash verification/launch_train.sh <RUN_NAME> A on 0.95 0
```

All results below: noise-free evaluation on 10 test scenarios, mean of the model snapshots at episodes
260, 270, 280, 290 and 300, a single training seed (20260817), the same 300-episode budget, and no extra tuning of
the baselines.

## Final method and movement-layer baselines

Every row uses the same rewards, routing layer (Safe-DDQN, per-UAV reward), task assignment (K-KM) and
training budget. Only the trajectory-planning (movement) layer changes.

| Name | Original run | Movement layer | EE (Mbit/MJ) | DVP |
|---|---|---|---|---|
| **Ours** | Final_e300 | Parameter-shared TD3, per-UAV reward, critic on the UAV's own observation | **310.8** | **0.69%** |
| MATD3 | MATD3_final_e300 | Per-UAV reward, centralized twin critics on the global state and all actions | 211.9 | 1.71% |
| Random | RandMove_e300 | Uniform random actions for the whole run (routing still trained) | 208.4 | 3.79% |
| SingleAgentTD3 | Central_e300 | One actor and critic over the joint action of all UAVs, team reward | 147.3 | 16.30% |
| MAPPO | MAPPO2_e300 | Shared Gaussian actor, V(o_i, s) critic, on-policy; initial std 0.2, no entropy bonus | 95.2 | 12.19% |
| MAPPO_default | MAPPO_e300 | As MAPPO with the MAPPO defaults (initial std 1.0, entropy 0.01) | 37.9 | 76.72% |

Ours = P5C target 1% (factored TD3, per-UAV attribution, sub-bit lock fix, 300-episode exploration decay) +
idle UAVs controlled by the agent + routing DVP target 1% + quality-based C9 penalty + shared connectivity
penalty with connectivity observation + no reward shaping + per-UAV routing reward.

## Ablations

Each step adds one change to the step it builds on.

| Name | Original run | Builds on | Change | EE (Mbit/MJ) | DVP |
|---|---|---|---|---|---|
| A1_P5C_target1 | P5C1_explore300 | - | Factored TD3 with attribution and shaping, TD3 DVP target 1% | 240.2 | 1.05% |
| A2_IdleAgent | P5C1e300_idle | A1 | Idle UAVs controlled by the agent | 259.7 | 0.73% |
| A3_Route1 | P5C1e300_route1 | A1 | Routing DVP target 1% (relative-error dual, Mbit reward) | 247.6 | 0.79% |
| A4_Idle_Route1 | P5C1e300_idle_route1 | A2 | Routing DVP target 1% | 234.4 | 1.18% |
| A5_QualityC9 | P5C1e300_idle_c9util | A2 | C9 penalty = 1 - coverage x image quality | 288.8 | 1.67% |
| A6_QualityC9_w05 | P5C1e300_idle_route1_c9w05 | A4 | Quality-based C9 penalty with weight 0.5 | 279.6 | 1.67% |
| A7_Connectivity | P5C1e300_idle_route1_c9util_conn | A4 | Quality-based C9 (weight 1) + shared connectivity penalty + connectivity observation | 302.5 | 0.61% |
| A8_NoShaping | NoShaping_e300 | A7 | All reward shaping removed | 306.1 | 0.67% |
| **Ours** | Final_e300 | A8 | Per-UAV routing reward | **310.8** | 0.69% |
| A9_UnifiedDelayDual | FinalRel_e300 | Ours | Movement delay dual uses the routing rule (relative error, cost mu x b-bar) | 307.6 | 0.50% |
| MATD3_on_A7 | MATD3_local_e300 | A7 | MATD3 movement layer (per-UAV reward, centralized critic) | 239.6 | 1.32% |
