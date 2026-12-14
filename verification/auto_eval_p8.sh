#!/usr/bin/env bash
# Wait for a P7-family run's ep50/100/150 checkpoints and evaluate actor + random movement (delay diagnostics on).
# usage: auto_eval_p8.sh RUN_NAME EVAL_PREFIX NO_DELIVERY(unused, pass 0)
NAME=$1; PREFIX=$2; NODELIV=$3
D=/c/Users/admin/Desktop/112503003/results/verification_20261210/$NAME
until ls -d $D/td3_dinkelbach/run-* >/dev/null 2>&1; do sleep 15; done
RUND=$(ls -d $D/td3_dinkelbach/run-*); RUN=$(cygpath -m "$RUND")
source /c/Users/admin/Desktop/112503003/verification_20261210/p8_env.sh
export UAV_VERIFY_DELAY_DIAG=1
[ "$NODELIV" = "1" ] && export UAV_VERIFY_P7_NO_DELIVERY=1
for EP in 50 100 110 120 130 140 150; do
  CK=$RUND/checkpoints/models/ep_$(printf %04d $EP)/metadata.json
  until [ -f "$CK" ] && { [ "$(grep -c '^\[Episode' $D/train.log)" -ge $((EP+1)) ] || [ $EP -eq 150 ]; }; do
    if grep -q "Traceback" $D/train.log; then echo "$NAME training error before ep$EP"; exit 1; fi
    sleep 30
  done
  [ $EP -eq 150 ] && sleep 60
  echo "$NAME ep$EP checkpoint ready: $(date +%H:%M:%S)"
  bash /c/Users/admin/Desktop/112503003/verification_20261210/launch_eval.sh ${PREFIX}_ep${EP}_actor_diag "$RUN" $EP 0 0.95 & p1=$!
  bash /c/Users/admin/Desktop/112503003/verification_20261210/launch_eval.sh ${PREFIX}_ep${EP}_random_diag "$RUN" $EP 1 0.95 & p2=$!
  wait $p1; e1=$?; wait $p2; e2=$?
  echo "$NAME ep$EP evals done $(date +%H:%M:%S): actor exit=$e1 random exit=$e2"
done
