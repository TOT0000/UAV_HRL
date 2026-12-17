#!/usr/bin/env bash
# Resume an interrupted verification run from its latest full checkpoint.
# usage: launch_resume.sh NAME ENV_FILE GAMMA ANTISAT_ALL_BETA   (same GAMMA/BETA as launch_train.sh)
# train.log must already be trimmed to the episodes kept by the checkpoint; output is appended.
set -euo pipefail
# Many tiny CPU tensor operations: extra threads only spin and slow everything down (results are identical).
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
NAME=$1; ENVF=$2; GAMMA=$3; BETA=$4
ROOT=/c/Users/admin/Desktop/112503003
OUT=$ROOT/results/verification_20261210/$NAME
RUN=$(ls -d "$OUT"/td3_dinkelbach/run-*)
source "$ENVF"
export UAV_VERIFY_MOVEMENT_GAMMA=$GAMMA
export UAV_VERIFY_ANTISAT_ALL_BETA=$BETA
export UAV_VERIFY_ANTISAT_ALL_LIMIT=2.0
export UAV_VERIFY_MODEL_CKPT_EVERY=${UAV_VERIFY_MODEL_CKPT_EVERY:-10}
cd "$ROOT/verification_20261210/UAV_HRL_verify"
exec "$ROOT/envs/uav_hrl/python.exe" -u -X utf8 run_experiment.py resume "$(cygpath -m "$RUN")" >> "$OUT/train.log" 2>&1
