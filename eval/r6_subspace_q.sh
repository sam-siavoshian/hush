#!/usr/bin/env bash
# The whole study in order; safe to run again (finished parts are skipped).   bash eval/r6_subspace_q.sh
cd "$(dirname "$0")/.."; L=${HUSH_DATA:-/home/user/data}/logs; mkdir -p "$L"; export OMP_NUM_THREADS=1
four() { local n=$1; shift; for k in 0 1 2 3; do .venv/bin/python "$@" >> "$L/$n$k.log" 2>&1 & done; wait; }
for k in 0 1 2 3; do .venv/bin/python eval/r6_subspace_prep.py lombard --shard $k/4 >> "$L/prep_l$k.log" 2>&1 & done; wait
four train eval/r6_subspace_train.py --set lombard --n 30 --mixed 12
