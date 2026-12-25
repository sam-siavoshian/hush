#!/usr/bin/env bash
# Round 8 (docs/research/r8_norm.md): trainings and readings, resumable. Finished runs and clips are kept.
#   bash eval/r8_norm.sh short | full SEED ... | read NAME ... | all    # ARMS=self for the third arm     # NAME: r8_plain_s0, r8_own5_s0, ...
set -o pipefail; cd "$(dirname "$0")/.."; export OT=${OT:-/home/user/data/ot} GOMP_SPINCOUNT=0; PY=.venv/bin/python; step=$1; shift
train() { [ -f "$OT/runs/$1/finished" ] && return; $PY eval/r6_opentrain_train.py --name "$1" --own "$2" --seed "$3" --clips "$4" --warm "$5" --evals "$6" --model main --layers norms --lr 3e-4 --clear 0.25 --list eval/r6_opentrain_shared.jsonl 2>&1 | grep -v "INFO\|WARN" && touch "$OT/runs/$1/finished" || { echo "FAILED $1"; exit 1; }; }
case $step in
  short) train r8_short_plain plain 0 240 15 240; train r8_short_own5 own5 0 240 15 240
         $PY eval/r8_norm.py read r8_short_plain:plain r8_short_own5:own5 2>&1 | grep -v "INFO\|WARN"; $PY eval/r8_norm.py gate r8_short_plain r8_short_own5;;
  full) for s in "$@"; do for o in ${ARMS:-plain own5}; do train "r8_${o}_s$s" "$o" "$s" 2400 60 600; done; done; echo "TRAINED $*";;
  all)  bash eval/r8_norm.sh full 0 1 2 && bash eval/r8_norm.sh read r8_plain_s0 r8_plain_s1 r8_plain_s2 && $PY eval/r8_norm.py spread r8_plain_s0,r8_plain_s1,r8_plain_s2;;
  read) $PY eval/r8_norm.py read "$@" 2>&1 | grep -v "INFO\|WARN"; echo "READ $*";;
esac
