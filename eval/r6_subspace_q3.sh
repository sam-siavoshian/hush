#!/usr/bin/env bash
# The queue, most urgent first (all steps resumable): the app's check with both models, the cross-check of the install rule, the rest of the
# overfitting curves, then one common start, the mean of runs on mixed people, against none (cohort tuning people).
cd "$(dirname "$0")/.."; L=${HUSH_DATA:-/home/user/data}/logs; export OMP_NUM_THREADS=1 MALLOC_MMAP_THRESHOLD_=1048576 MALLOC_TRIM_THRESHOLD_=1048576; PY=.venv/bin/python; E=eval/r6_subspace
for p in S02,S03 S04,S06; do $PY $E"_two.py" run --people $p >> "$L/two_$p.log" 2>&1 & done; wait
$PY $E"_two.py" report > $L/two_report.log 2>&1
for s in S02 S03 S04 S06; do $PY $E"_guard.py" cross --people $s >> "$L/cross_$s.log" 2>&1 & done; wait
$PY $E"_guard.py" report > $L/guard_report.log 2>&1
for s in S02 S03 S04 S06; do $PY $E"_curve.py" run --people $s >> "$L/curve_$s.log" 2>&1 & done; wait
for s in S02 S03 S04 S06; do $PY $E"_curve.py" run --people $s --start dirs_mix --tag _mix >> "$L/start_$s.log" 2>&1 & done; wait
$PY $E"_curve.py" report > $L/curve_report.log 2>&1
