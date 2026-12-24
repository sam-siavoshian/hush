#!/usr/bin/env bash
# Harvest until N talks are done, then compare training recipes on the same data and seed (resumable).
#   bash eval/r6_opentrain_sweep.sh 480 1800
set -o pipefail; cd "$(dirname "$0")/.."; OT=${OT:-/home/user/data/ot}; PY=.venv/bin/python; export GOMP_SPINCOUNT=0
N=$1; C=$2; H=eval/r6_opentrain_harvest.py
stop() { pkill -CONT -f "$H"; pkill -f "$H" || true; sleep 2; }
if [ "$(ls $OT/done | wc -l)" -lt "$N" ]; then
  pgrep -f "$H run" > /dev/null || { stop; $PY $H run --workers 5 > $OT/run.log 2>&1 & }
  while [ "$(ls $OT/done | wc -l)" -lt "$N" ]; do sleep 20; done
fi
stop; bash eval/r6_opentrain_reserved.sh
# (openbench dev is fetched by hand for the finalists, never beside the harvest: both together run out of memory)
for k in 1 2 3; do $PY eval/r6_opentrain_data.py match 2>&1 | grep 'clips scored' && break; done
$PY eval/r6_opentrain_lag.py measure --per-talk 5 2>&1 | grep -v INFO; $PY eval/r6_opentrain_lag.py report
$PY eval/r6_opentrain_data.py stats
t() { n=$1; shift; echo "== $n $*"; [ -f "$OT/runs/$n/finished" ] || { $PY eval/r6_opentrain_train.py --name "$n" --clips "$C" --evals $C "$@" 2>&1 | grep -v INFO && touch "$OT/runs/$n/finished" || echo "FAILED $n"; }; }
$PY eval/r6_opentrain_faces.py embed && $PY eval/r6_opentrain_faces.py leaks
t s_fn_1e4    --layers frontend+norms --lr 1e-4
t s_fn_3e4    --layers frontend+norms --lr 3e-4
t s_fn_dmg    --layers frontend+norms --lr 1e-4 --damage 0.5 --geom 0.5
t s_norms_3e4 --layers norms --lr 3e-4
t s_low_1e4   --layers frontend+low --lr 1e-4
t s_enc_3e5   --layers encoder --lr 3e-5
t s_fn_3e5    --layers frontend+norms --lr 3e-5

t s_fn_teach  --layers frontend+norms --lr 1e-4 --teach 0.5
t s_fn_hard   --layers frontend+norms --lr 1e-4 --hard 1
$PY eval/r6_opentrain_loss.py table 2>&1 | grep -v INFO; $PY eval/r6_opentrain_loss.py sharp 2>&1 | grep -v INFO
rm -f $OT/idx/sweep_frozen      # from here on the clips named in r6_opentrain_drop.json are out
