#!/bin/bash
# Every beam-search run of the personal language model experiment, in the order it was made; one locked run per arm,
# so other jobs can take the lock in between. Finished runs are skipped. Results: /home/user/data/plm/run_*.jsonl
# usage: eval/plm_queue.sh <stage> ...   stages: A B C B2 ctx speed
cd "$(dirname "$0")/.."; export OMP_WAIT_POLICY=PASSIVE
C1='{"order":4,"alpha1":500,"cap1":0.3,"alpha":2,"cap":0.3,"gain":1}'     # picked on A by eval/plm_tune.py
S1='{"order":1,"alpha1":500,"cap1":0.3}'                                  # safer try 1: single pieces only (a plain cache)
S2='{"order":4,"alpha1":500,"cap1":0.3,"alpha":32,"cap":0.3,"gain":1}'    # safer try 2: sequences count only when repeated
L="flock /home/user/data/locks/heavy.lock"
run() {   # split arm settings-name [clips]
  local t; t=$(echo "$3" | tr 'CS' 'cs'); local f=/home/user/data/plm/run_$1_$2_$t.jsonl; [ "$2" = base ] && f=/home/user/data/plm/run_$1_base.jsonl
  [ -f "$f" ] && [ "$(wc -l < "$f")" -ge "${4:-200}" ] && return
  $L .venv/bin/python eval/plm_run.py --split "$1" --arms "$2" --cfg "${!3}" --tag "$t" >> /home/user/data/plm/run_$1.log 2>&1
}
for stage in "$@"; do case $stage in
  A) run A base C1; run A w300 C1; run A rest C1;;               # confirm the picked settings in the beam (tuning split)
  B) for arm in base w300 rest restx w300x w300n25 vocab-w300; do run B $arm C1; done;;     # the report
  C) [ -f /home/user/data/plm/enc2_C.pt ] || $L .venv/bin/python eval/plm_enc.py >> /home/user/data/plm/run_C.log 2>&1
     for arm in base rest restx; do run C $arm C1 261; done;;    # second test split
  A2) run A restx C1;;                                           # the control on the tuning split, run after B
  B2) run B restD C1;;                                           # a big, mostly off-topic folder
  ctx) $L .venv/bin/python eval/plm_context.py B base rest_c1 w300_c1 >> /home/user/data/plm/run_B.log 2>&1;;   # --context on top
  speed) $L .venv/bin/python eval/plm_speed.py --decode 30 --reps 2 >> /home/user/data/plm/speed.log 2>&1;;
  # not run (the lock was shared with other jobs): S1 / S2 on A with the unrelated-talk control, w100 / w500 / before on B
esac; done
