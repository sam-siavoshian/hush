#!/bin/bash
# Personal training of webcam people, every arm of docs/research/r6_flare.md. Safe to stop and run again: what is done is skipped.
#   bash eval/r6_flare_people.sh RUN_NAME FINGERPRINT "ARMS or all" W05 W06 ...
# Results in ~/data/run_RUN_NAME (readings, private) and ~/data/counts_RUN_NAME.json (wrong words per clip, no text).
set -e; cd "$(dirname "$0")/.."; export PYTHONPATH=$PWD LM=0.15; NAME=$1 PRINT=$2 ARMS=$3; shift 3; D=/home/user/data; export OUT=$D/store_$NAME; R=$D/run_$NAME; PY=.venv/bin/python; P=$OUT/people_$(echo "$@" | tr ' ' _).json
[ "$ARMS" = all ] && ARMS="hush0 large:0:lip:lip hush large:enc:lip:lip hush@1 large:enc:lip:lip:1e-4:0:1"
mkdir -p "$D"; if [ ! -f "$P" ]; then
  $PY eval/cohort.py build "$@" > "$D/build_$NAME.log" 2>&1 || true
  $PY eval/cohort.py check "$@" | tee "$D/check_$NAME.log" | tail -1; grep -q "$PRINT.* OK$" "$D/check_$NAME.log"; ! grep -q "NOT OK" "$D/check_$NAME.log"
  $PY eval/r6_flare_cohort.py "$@" > "$D/store_$NAME.log" 2>&1
fi
$PY eval/r6_flare_personal.py run "$P" "$OUT" "$R" $ARMS >> "$D/train_$NAME.log" 2>&1
COUNTS=$D/counts_$NAME.json WORKERS=2 $PY eval/r6_flare_personal.py report "$P" "$R" > "$D/report_$NAME.log" 2>"$D/report_$NAME.err"
echo "done: $D/counts_$NAME.json"
