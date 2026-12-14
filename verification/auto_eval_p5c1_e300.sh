#!/usr/bin/env bash
# Wait for P5C1_explore300 checkpoints and evaluate actor + random movement (delay diagnostics on).
NAME=P5C1_explore300; PREFIX=P5C1e300; LAST=300
D=/c/Users/admin/Desktop/112503003/results/verification_20261210/$NAME
until ls -d $D/td3_dinkelbach/run-* >/dev/null 2>&1; do sleep 15; done
RUND=$(ls -d $D/td3_dinkelbach/run-*); RUN=$(cygpath -m "$RUND")
source /c/Users/admin/Desktop/112503003/verification_20261210/p5c1_e300_env.sh
export UAV_VERIFY_DELAY_DIAG=1
for EP in 50 100 110 120 130 140 150 200 250 260 270 280 290 300; do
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
