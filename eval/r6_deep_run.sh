#!/usr/bin/env bash
# All training of docs/research/r6_deep.md, one after the other. Resumable. Run in a checkout that has r6/opentrain's files (fee5a25).
set -o pipefail; cd "$(dirname "$0")/.."; export OT=${OT:-/home/user/data/ot} GOMP_SPINCOUNT=0; PY=.venv/bin/python
t() { n=$1; shift; echo "== $n $*"; [ -f "$OT/runs/$n/finished" ] || { $PY eval/r6_deep_train.py --name "$n" --model main --evals 1800 "$@" 2>&1 | grep -v INFO && touch "$OT/runs/$n/finished" || echo "FAILED $n"; }; }
if [ "$1" = check ]; then t check --layers norms --lr 3e-4 --clips 1800; exit; fi
t norms_long --layers norms   --lr 3e-4 --clips 5400
t enc_3e5    --layers encoder --lr 3e-5 --clips 5400
t top_3e5    --layers top     --lr 3e-5 --clips 5400
t enc_1e4    --layers encoder --lr 1e-4 --clips 5400
echo "ALL DONE"
