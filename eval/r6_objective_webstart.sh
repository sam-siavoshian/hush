#!/usr/bin/env bash
# Personal training from other starting weights (docs/research/r6_webstart.md), on the machine that has those weights.
#   bash r6_objective_webstart.sh COMMIT START.pt SHA256 [SEEDS=0,1,2]     START.pt: made by eval/r6_opentrain_pack.py
# Uses the set-up of r6_objective_webcam.sh. May be started again: finished runs are kept. The weights are only read, never copied.
# Result: $WORK/r6_objective_webstart_s$SEEDS.json: errors, words and losses per clip; no texts.
set -euo pipefail
COMMIT=$1; START=$(realpath "$2"); SHA=$3; SEEDS=${4:-0,1,2}; ROOT=${ROOT:-/home/user/hush}; export WORK=${WORK:-/home/user/data/r6obj_web} ROOT
[ "$(sha256sum "$START" | cut -d' ' -f1)" = "$SHA" ] || { echo "START is not the file that was agreed on"; exit 1; }
unset HUSH_BASE_ADAPTER R6_START
export HUSH_COHORT=${HUSH_COHORT:-$WORK/cohort} R6_OUT=${R6_OUT:-$WORK/runs_start} K=${K:-3}
cd "$ROOT"; git fetch -q origin r6/objective; git show "$COMMIT:eval/r6_objective_webcam.sh" > "$WORK.setup.sh" 
[ ! -e "$WORK/run/.git" ] || git -C "$WORK/run" checkout -q -f --detach "$COMMIT"
SETUP_ONLY=1 bash "$WORK.setup.sh" 0 "$COMMIT"
export R6_BEAM=20 R6_LM=0.15; cd "$WORK/run"; Q="bash eval/r6_objective_queue.sh --corpus cohort --n 20"
$Q --spk W03 --variants none,base --seeds 0                                    # machine check: today's weights, must equal the first machine
R6_START="$START" $Q --spk W01,W02,W03,W04 --variants s_none,s_base --seeds "$SEEDS"
.venv/bin/python eval/r6_objective_webcam.py pack 0 "$COMMIT" "$WORK/r6_objective_webstart_s${SEEDS//,/}.json"
