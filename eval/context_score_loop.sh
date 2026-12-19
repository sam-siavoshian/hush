#!/bin/bash
# keep the (resumable) scoring job going on a machine where other jobs sometimes use up the shared memory
cd "$(dirname "$0")/.."
for try in $(seq 1 40); do
  .venv/bin/python -u eval/context_score.py "$@" 2>&1 | grep --line-buffered -v -E "Loading weights|deprecated|forward_call"
  [ "${PIPESTATUS[0]}" = 0 ] && exit 0
  echo "killed or failed, retry $try"; sleep 20
done
