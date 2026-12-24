#!/usr/bin/env bash
# Webcam clips: the list of the first weights (4.7 h), which read the own webcam clips better than 7.2 h did.
# The three variants of docs/research/r6_opentrain_variants.md (fixed there before the first run), both models each. Resumable.
#   bash eval/r6_opentrain_clear.sh c25|c50|c25h ...
set -o pipefail; cd "$(dirname "$0")/.."; OT=${OT:-/home/user/data/ot}; PY=.venv/bin/python; export GOMP_SPINCOUNT=0
for v in "$@"; do
  case $v in c25) x="--clear 0.25 --clips 2400";; c50) x="--clear 0.5 --clips 3600";; c25h) x="--clear 0.25 --hold 1 --clips 2400";; *) echo "no such variant: $v"; exit 1;; esac
  for m in main second; do n=${v}_$m; echo "== $n"
    [ -f "$OT/runs/$n/finished" ] || { $PY eval/r6_opentrain_train.py --name "$n" --model $m --layers norms --lr 3e-4 $x --list ${LISTED:-eval/r6_opentrain_shared.jsonl} --evals 1200 2>&1 | grep -v INFO && touch "$OT/runs/$n/finished" || { echo "FAILED $n"; exit 1; }; }
  done
done
echo "VARIANTS DONE"
