#!/bin/bash
# The whole third-model measurement, one Python process at a time (shared 4-core machine). Every step resumes.
#   eval/third_run.sh braven visper
cd "$(dirname "$0")/.."
export OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0 MALLOC_ARENA_MAX=2
PY=.venv/bin/python; L=/home/user/data/models3/scores/run.log
for m in "$@"; do
  if [ "$m" = simon ]; then $PY -u eval/third_sanity.py simon --n 20 >> $L 2>&1; continue; fi
  for s in A B; do $PY -u eval/third_score.py third --model $m --split $s --threads 2 >> $L 2>&1; done
  for s in A B; do $PY -u eval/third_score.py hush --model $m --split $s --threads 1 >> $L 2>&1; done
done
echo ALLDONE >> $L
