#!/usr/bin/env bash
# THE FROZEN RECIPE (fixed 2026-12-23, before any look at the open benchmark with weights of this kind).
#   Both lip models, each on its own: only the encoder's input projection (393,984 numbers) and its normalisation layers
#   (112,128): 'norms' in r6_opentrain_train.py, 506,112 numbers a model, rate 3e-4,
#   1,800 clip passes, running average .99, then 75% of the way from the original weights to the trained ones.
#   Data: every FOSDEM 2021/2022 training clip left after all exclusions (reserved and held speakers, look-alikes, drop list, lag check).
#   Read with both models voting, language model 0.15, CTC 0.1, beam 20, 8-bit, one thread.
# Nothing here is changed after the benchmark has been seen. Resumable.
set -o pipefail; cd "$(dirname "$0")/.."; OT=${OT:-/home/user/data/ot}; PY=.venv/bin/python; export GOMP_SPINCOUNT=0
[ ! -e "$OT/idx/sweep_frozen" ] || { echo "sweep_frozen is still there: the drop list would be ignored"; exit 1; }
for m in main second; do n=final_$m; echo "== $n"
  [ -f "$OT/runs/$n/finished" ] || { $PY eval/r6_opentrain_train.py --name "$n" --model $m --layers norms --lr 3e-4 --clips 1800 --evals 1800 2>&1 | grep -v INFO && touch "$OT/runs/$n/finished" || { echo "FAILED $n"; exit 1; }; }
done
echo "FINAL DONE: apply at --alpha 0.75"
