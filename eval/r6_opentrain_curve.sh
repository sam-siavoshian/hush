#!/usr/bin/env bash
# After the recipes, on the same frozen clips, for the norm layers alone, in this order: how much the CTC read-out should count, loss and
# words against hours, the second model (alone and both trained), averaging with the original weights. Resumable.
set -o pipefail; cd "$(dirname "$0")/.."; OT=${OT:-/home/user/data/ot}; PY=.venv/bin/python; export GOMP_SPINCOUNT=0
touch $OT/idx/sweep_frozen      # these runs must see the same clips as the recipes
t() { n=$1; shift; echo "== $n $*"; [ -f "$OT/runs/$n/finished" ] || { $PY eval/r6_opentrain_train.py --name "$n" --clips 1800 --evals 1800 "$@" 2>&1 | grep -v INFO && touch "$OT/runs/$n/finished" || echo "FAILED $n"; }; }
words() { RUNS="$1" VOTE=1 LM=0.15 CTC="${2:-0.1}" $PY eval/r6_opentrain_words.py decode 2>&1 | grep -v INFO; RUNS="$1" VOTE=1 LM=0.15 CTC="${2:-0.1}" $PY eval/r6_opentrain_words.py report; }
N=s_norms_3e4; M=m2_norms_3e4
words "$N" "0.1 0.2 0.3 0.5"
for h in 0.5 1 2; do t "h_norms_$h" --layers norms --lr 3e-4 --hours $h; done
t $M --model second --layers norms --lr 3e-4
$PY eval/r6_opentrain_loss.py table 2>&1 | grep -v INFO
words "h_norms_0.5 h_norms_1 h_norms_2 $N"
words "$N +$M $N+$M"
words "$N+$M $N+$M@0.75 $N+$M@0.5"
echo "ALL DONE"
