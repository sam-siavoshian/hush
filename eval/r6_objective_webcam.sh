#!/usr/bin/env bash
# One seed of the webcam comparison (today's recipe against halfway) on any machine that has a working Hush checkout.
#   bash r6_objective_webcam.sh SEED COMMIT        COMMIT: of r6/objective, the same on every machine
# Uses its own folders ($WORK), leaves the checkout alone, and may be started again: finished clips and runs are kept.
# First repeats one person (W03) with seed 0, to see whether this machine gives the same numbers as the first one.
# Result: $WORK/r6_objective_webcam_s$SEED.json: errors, words and losses per clip; no texts.
set -euo pipefail
SEED=$1; COMMIT=$2; ROOT=${ROOT:-/home/user/hush}; WORK=${WORK:-/home/user/data/r6obj_web}; COHORT=45e853f; K=${K:-3}
mkdir -p "$WORK"; cd "$ROOT"; git fetch -q origin r6/cohort r6/objective
for x in coh:$COHORT run:$COMMIT; do d=$WORK/${x%%:*}
  [ -e "$d/.git" ] || git worktree add -q --detach "$d" "${x#*:}"
  ln -sfn "$ROOT/.venv" "$d/.venv"; [ -e "$d/benchmarks" ] || ln -s "$ROOT/benchmarks" "$d/benchmarks"
  if [ -d "$d/models" ]; then cp -asn "$ROOT/models/." "$d/models/"; else ln -sfn "$ROOT/models" "$d/models"; fi
done
cp "$WORK"/coh/eval/cohort.py "$WORK"/coh/eval/r6_cohort_*.json "$WORK/run/eval/"
export HUSH_COHORT=${HUSH_COHORT:-$WORK/cohort} R6_OUT=${R6_OUT:-$WORK/runs} R6_BEAM=20 R6_LM=0.15 K OMP_NUM_THREADS=1
cd "$WORK/coh"; .venv/bin/python eval/cohort.py build webcam-tune --workers 4 > "$WORK/build.log" 2>&1 || { tail -5 "$WORK/build.log"; exit 1; }
.venv/bin/python eval/cohort.py check webcam-tune 2>/dev/null | tail -1; cd "$WORK/run"
.venv/bin/python - <<'P'
import sys; sys.path.insert(0, 'eval')
import r6_objective_lib as L
r = L.recognizer(); f = L.fast_reader(r); print('ready: beam', f.beam_search.beam_size, 'language model', f.beam_search.weights['lm'], 'both models', r.voting)
P
[ -n "${SETUP_ONLY:-}" ] && { echo "set-up only"; exit 0; }
Q="bash eval/r6_objective_queue.sh --corpus cohort --n 20"; ALL="--spk W01,W02,W03,W04"
$Q $ALL --variants none,base --seeds "$SEED"; $Q $ALL --variants blend50 --seeds "$SEED"
[ "$SEED" = 0 ] || { $Q --spk W03 --variants base --seeds 0; $Q --spk W03 --variants blend50 --seeds 0; }
.venv/bin/python eval/r6_objective_webcam.py pack "$SEED" "$COMMIT" "$WORK/r6_objective_webcam_s$SEED.json"
