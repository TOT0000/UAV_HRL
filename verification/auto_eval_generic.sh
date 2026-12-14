#!/usr/bin/env bash
# usage: auto_eval_generic.sh RUN_NAME EVAL_PREFIX ENV_FILE LAST_EPISODE "EP1 EP2 ..."
NAME=$1; PREFIX=$2; ENVF=$3; LAST=$4; EPS=$5
D=/c/Users/admin/Desktop/112503003/results/verification_20261210/$NAME
until ls -d $D/td3_dinkelbach/run-* >/dev/null 2>&1; do sleep 15; done
RUND=$(ls -d $D/td3_dinkelbach/run-*); RUN=$(cygpath -m "$RUND")
source "$ENVF"
export UAV_VERIFY_DELAY_DIAG=1
for EP in $EPS; do
  CK=$RUND/checkpoints/models/ep_$(printf %04d $EP)/metadata.json
  until [ -f "$CK" ] && { [ "$(grep -c '^\[Episode' $D/train.log)" -ge $((EP+1)) ] || [ $EP -eq $LAST ]; }; do
    if grep -q "Traceback" $D/train.log; then echo "$NAME training error before ep$EP"; exit 1; fi
    sleep 30
  done
  [ $EP -eq $LAST ] && sleep 60
  echo "$NAME ep$EP checkpoint ready: $(date +%H:%M:%S)"
  bash /c/Users/admin/Desktop/112503003/verification_20261210/launch_eval.sh ${PREFIX}_ep${EP}_actor_diag "$RUN" $EP 0 0.95 & p1=$!
  bash /c/Users/admin/Desktop/112503003/verification_20261210/launch_eval.sh ${PREFIX}_ep${EP}_random_diag "$RUN" $EP 1 0.95 & p2=$!
  wait $p1; e1=$?; wait $p2; e2=$?
  echo "$NAME ep$EP evals done $(date +%H:%M:%S): actor exit=$e1 random exit=$e2"
done
