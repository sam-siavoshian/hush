#!/bin/sh
# Re-run a resumable silent_run.py command until it exits cleanly (the machine's OOM killer takes processes at random).
# usage: eval/silent_loop.sh <args to silent_run.py>
cd "$(dirname "$0")/.."
export ONEDNN_PRIMITIVE_CACHE_CAPACITY=4 DNNL_PRIMITIVE_CACHE_CAPACITY=4 MALLOC_ARENA_MAX=2 OMP_NUM_THREADS=1
for i in 1 2 3 4 5 6 7 8 9 10 11 12; do
  .venv/bin/python eval/silent_run.py "$@" >> eval/silent_results.log 2>&1 && exit 0
  echo "restart $i ($*)" >> /home/user/data/silent/restarts.log; sleep 20
done
