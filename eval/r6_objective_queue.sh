#!/usr/bin/env bash
# Run r6_objective_run.py jobs over K one-thread processes (4 give 1.5x the throughput of one 4-thread process, but clips
# of 9 seconds need up to 5 GB each while training: 3 fit in 15 GB). Fails if a process dies; finished jobs are kept.
#   bash eval/r6_objective_queue.sh --corpus lombard --spk s2,s10 --variants none,base --seeds 0,1 --n 20
set -o pipefail
cd "$(dirname "$0")/.."; K=${K:-3}; export OMP_NUM_THREADS=1 MALLOC_TRIM_THRESHOLD_=100000000 MALLOC_MMAP_THRESHOLD_=1000000
pids=(); bad=0
for i in $(seq 0 $((K-1))); do (.venv/bin/python -u eval/r6_objective_run.py "$@" --part $i/$K 2>&1 | { grep --line-buffered -v -i warn || true; }) & pids+=($!); done
for i in "${!pids[@]}"; do wait "${pids[$i]}" || { echo "WORKER $i DIED (exit $?): its jobs are not finished"; bad=1; }; done
exit $bad
