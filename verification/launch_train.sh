#!/usr/bin/env bash
# Verification training launcher (uses the isolated copy UAV_HRL_verify, never the original UAV_HRL).
# usage: launch_train.sh NAME ABLATION(A|B) DELAY(on|off) GAMMA ANTISAT_ALL_BETA
set -euo pipefail
# Many tiny CPU tensor operations: extra threads only spin and slow everything down (results are identical).
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
NAME=$1; ABL=$2; DELAY=$3; GAMMA=$4; BETA=$5
ROOT=/c/Users/admin/Desktop/112503003
WIN_ROOT='C:/Users/admin/Desktop/112503003'
OUT=$ROOT/results/verification_20261210/$NAME
mkdir -p "$OUT"
export UAV_VERIFY_MOVEMENT_GAMMA=$GAMMA
export UAV_VERIFY_ANTISAT_ALL_BETA=$BETA
export UAV_VERIFY_ANTISAT_ALL_LIMIT=2.0
TRIGGER=${UAV_VERIFY_TRIGGER_MODE:-new_roi_periodic}
TD3_ETA=${UAV_VERIFY_TD3_ETA:-0.05}
TD3_SCALE=${UAV_VERIFY_TD3_SCALE:-10}
# Model checkpoints every 10 episodes by default (full resume checkpoints stay every 50).
export UAV_VERIFY_MODEL_CKPT_EVERY=${UAV_VERIFY_MODEL_CKPT_EVERY:-10}
EPISODES=${UAV_VERIFY_EPISODES:-150}
if [ "$TRIGGER" = "new_roi_periodic" ]; then
    TRIGGER_ARGS=(--task-reassignment-trigger-mode new_roi_periodic --task-reassignment-interval-seconds 20)
else
    TRIGGER_ARGS=(--task-reassignment-trigger-mode "$TRIGGER")
fi
cat > "$OUT/verification_settings.json" <<JSON
{
  "name": "$NAME",
  "code": "$WIN_ROOT/verification_20261210/UAV_HRL_verify (copy of UAV_HRL working tree + verification-only env switches)",
  "movement_ablation": "$ABL",
  "movement_control_variant": "legacy",
  "td3_delay_cost": "$DELAY",
  "UAV_VERIFY_MOVEMENT_GAMMA": $GAMMA,
  "UAV_VERIFY_ANTISAT_ALL_BETA": $BETA,
  "UAV_VERIFY_ANTISAT_ALL_LIMIT": 2.0,
  "UAV_VERIFY_C9_MODE": "${UAV_VERIFY_C9_MODE:-original}",
  "UAV_VERIFY_C9_WEIGHT": "${UAV_VERIFY_C9_WEIGHT:-1.0}",
  "UAV_VERIFY_MU_MAX": "${UAV_VERIFY_MU_MAX:-none}",
  "UAV_VERIFY_MARL": "${UAV_VERIFY_MARL:-none}",
  "UAV_VERIFY_FACTORED": "${UAV_VERIFY_FACTORED:-0}",
  "UAV_VERIFY_FACTORED_ATTRIB": "${UAV_VERIFY_FACTORED_ATTRIB:-0}",
  "UAV_VERIFY_PBRS": "${UAV_VERIFY_PBRS:-0}",
  "UAV_VERIFY_PBRS_FOV_SCALE": "${UAV_VERIFY_PBRS_FOV_SCALE:-5}",
  "UAV_VERIFY_PBRS_COM_SCALE": "${UAV_VERIFY_PBRS_COM_SCALE:-5}",
  "UAV_VERIFY_PBRS_CONN": "${UAV_VERIFY_PBRS_CONN:-0}",
  "UAV_VERIFY_PBRS_CONN_SCALE": "${UAV_VERIFY_PBRS_CONN_SCALE:-5}",
  "UAV_VERIFY_MU_TARGET": "${UAV_VERIFY_MU_TARGET:-0.05 (formal)}",
  "UAV_VERIFY_VIOL_BITS": "${UAV_VERIFY_VIOL_BITS:-0}",
  "UAV_VERIFY_LOCK_MIN_BITS": "${UAV_VERIFY_LOCK_MIN_BITS:-0}",
  "UAV_VERIFY_LOCK_RELEASE": "${UAV_VERIFY_LOCK_RELEASE:-0}",
  "UAV_VERIFY_FIT_IN_SLOT": "${UAV_VERIFY_FIT_IN_SLOT:-0}",
  "task_reassignment_trigger_mode": "$TRIGGER",
  "td3_delay_cost_eta": $TD3_ETA,
  "td3_delay_cost_scale_packets": $TD3_SCALE,
  "model_checkpoint_every": $UAV_VERIFY_MODEL_CKPT_EVERY,
  "full_checkpoint_every": 50,
  "UAV_VERIFY_P7_TRIGGER": "${UAV_VERIFY_P7_TRIGGER:-0}",
  "UAV_VERIFY_P7_NO_DELIVERY": "${UAV_VERIFY_P7_NO_DELIVERY:-0}",
  "UAV_VERIFY_IDLE_AGENT": "${UAV_VERIFY_IDLE_AGENT:-0}",
  "UAV_VERIFY_NO_PENALTY": "${UAV_VERIFY_NO_PENALTY:-0}",
  "UAV_VERIFY_CONN_PENALTY": "${UAV_VERIFY_CONN_PENALTY:-0}",
  "UAV_VERIFY_CONN_WEIGHT": "${UAV_VERIFY_CONN_WEIGHT:-2.0 (used only with CONN_PENALTY=shared)}",
  "UAV_VERIFY_CONN_OBS": "${UAV_VERIFY_CONN_OBS:-0}",
  "UAV_VERIFY_ROUTE_LOCAL_REWARD": "${UAV_VERIFY_ROUTE_LOCAL_REWARD:-0}",
  "UAV_VERIFY_TRAIN_RANDOM_MOVEMENT": "${UAV_VERIFY_TRAIN_RANDOM_MOVEMENT:-0}",
  "UAV_VERIFY_MAPPO_INIT_STD": "${UAV_VERIFY_MAPPO_INIT_STD:-1.0}",
  "UAV_VERIFY_MAPPO_ENTROPY": "${UAV_VERIFY_MAPPO_ENTROPY:-0.01}",
  "UAV_VERIFY_DUAL_RELATIVE": "${UAV_VERIFY_DUAL_RELATIVE:-0}",
  "UAV_VERIFY_ROUTE_DUAL_RELATIVE": "${UAV_VERIFY_ROUTE_DUAL_RELATIVE:-follows DUAL_RELATIVE}",
  "UAV_VERIFY_ROUTE_TARGET": "${UAV_VERIFY_ROUTE_TARGET:-0.05 (formal)}",
  "UAV_VERIFY_ROUTE_ETA": "${UAV_VERIFY_ROUTE_ETA:-0.05 (formal)}",
  "UAV_VERIFY_ROUTE_COST_UNIT": "${UAV_VERIFY_ROUTE_COST_UNIT:-1.0}",
  "UAV_VERIFY_ROUTING_REWARD_BITS_PER_UNIT": "${UAV_VERIFY_ROUTING_REWARD_BITS_PER_UNIT:-10000}",
  "episodes": $EPISODES,
  "UAV_VERIFY_EXPLORATION_DECAY_EPISODES": "${UAV_VERIFY_EXPLORATION_DECAY_EPISODES:-1000 (formal)}",
  "scenarios": "identical to the first $EPISODES episodes of the formal 1500-episode TRAIN manifest",
  "started_utc": "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
}
JSON
cd "$ROOT/verification_20261210/UAV_HRL_verify"
exec "$ROOT/envs/uav_hrl/python.exe" -u -X utf8 run_experiment.py td3_dinkelbach \
    --episodes "$EPISODES" \
    --episode-seconds 500 \
    --seed 20260817 \
    --checkpoint-interval 50 \
    --movement-ablation "$ABL" \
    --movement-control-variant legacy \
    "${TRIGGER_ARGS[@]}" \
    --routing-mode gs_reachable \
    --mutual-next-hop-guard on \
    --td3-delay-cost "$DELAY" \
    --td3-delay-cost-scale-packets "$TD3_SCALE" \
    --td3-delay-cost-eta "$TD3_ETA" \
    --output-root "$WIN_ROOT/results/verification_20261210/$NAME" \
    > "$OUT/train.log" 2>&1
