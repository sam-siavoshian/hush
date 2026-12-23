#!/usr/bin/env bash
# Run r6_objective_run.py jobs over 4 one-thread processes (1.5x the throughput of one 4-thread process).
#   bash eval/r6_objective_queue.sh --corpus lombard --spk s2,s10 --variants none,base --seeds 0,1 --n 20
cd "$(dirname "$0")/.."; K=${K:-4}
for i in $(seq 0 $((K-1))); do OMP_NUM_THREADS=1 .venv/bin/python -u eval/r6_objective_run.py "$@" --part $i/$K 2>&1 | grep --line-buffered -v -i warn & done; wait
