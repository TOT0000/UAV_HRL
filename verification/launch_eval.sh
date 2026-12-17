#!/usr/bin/env bash
# Noise-free evaluation on the copied checkpoint (never writes into the original run directories).
# usage: launch_eval.sh NAME RUN_DIR(windows path) CHECKPOINT_EPISODE MOVEMENT(0=actor|1=random|goto|hover) [GAMMA]
set -euo pipefail
# Many tiny CPU tensor operations: extra threads only spin and slow everything down (results are identical).
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
NAME=$1; RUN=$2; CKPT=$3; RANDOM_MOVE=$4; GAMMA=${5:-1.0}
ROOT=/c/Users/admin/Desktop/112503003
LOG=$ROOT/verification_20261210/eval_logs
mkdir -p "$LOG"
export UAV_VERIFY_MOVEMENT_GAMMA=$GAMMA
if [ "$RANDOM_MOVE" = "1" ]; then export UAV_VERIFY_EVAL_RANDOM_MOVEMENT=1; fi
if [ "$RANDOM_MOVE" = "goto" ] || [ "$RANDOM_MOVE" = "hover" ]; then export UAV_VERIFY_EVAL_HEURISTIC_MOVEMENT=$RANDOM_MOVE; fi
cd "$ROOT/verification_20261210/UAV_HRL_verify"
exec "$ROOT/envs/uav_hrl/python.exe" -u -X utf8 run_experiment.py evaluate "$RUN" \
    --checkpoint-episode "$CKPT" --episodes 10 --split test > "$LOG/$NAME.log" 2>&1
