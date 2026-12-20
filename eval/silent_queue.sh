#!/bin/sh
# One job at a time (private lock), light settings. Every step is resumable.
cd "$(dirname "$0")/.."
export ONEDNN_PRIMITIVE_CACHE_CAPACITY=4 MALLOC_ARENA_MAX=2 OMP_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
PY=.venv/bin/python
run() { for i in 1 2 3 4 5 6; do flock /home/user/data/locks/silent.lock "$@" >> eval/silent_results.raw 2>&1 && return 0; sleep 30; done; }
heavy() { for i in 1 2 3 4; do flock /home/user/data/locks/heavy.lock "$@" >> eval/silent_results.raw 2>&1 && return 0; sleep 30; done; }
R="$PY eval/silent_run.py"; P="$PY eval/silent_pair.py"
run $R --set lrs3_B --n 100 --mode beam --conds "none;fb:0.5;flowm:1.3;ratenn:1.2"
run $P lrs3_B "fb:0.5+ratenn:0.8" --fit 30 --n 100 --kinds linear --beam
run $P lrs3_B "flow:0.7" --fit 30 --kinds linear
run $R --set lrs3_B --mode ctc --conds "ratemc:0.75;fb:0.5|eul:2"
