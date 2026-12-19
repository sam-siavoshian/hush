#!/bin/bash
# Full USR 2.0 experiment for one model size, once its checkpoint is on disk:
#   eval/usr_run.sh baseplus /path/to/baseplus_high_resource_lrs3vox2.pth
# Strips it to fp16 model weights (deletes the original), checks USR alone, scores both LRS3 splits, tunes, and
# applies the tuned weights zero-shot to ~/.hush/calib. Every step resumes after a crash. 2 threads (shared CPU).
set -e
size=$1; src=$2; D=/home/user/data/usr; ck=$D/ckpt/${size}_fp16.pth
cd "$(dirname "$0")/.."
PY=.venv/bin/python
if [ ! -f "$ck" ]; then
  $PY -c "import sys; sys.path.insert(0,'.'); from eval.usr2_model import strip_checkpoint as s; m,u=s('$src','$ck','$size'); print('missing',len(m),[k for k in m][:8],'unexpected',len(u))"
  [ -f "$ck" ] && rm -f "$src"
fi
$PY -u eval/usr_rescore.py sanity --size $size --ckpt $ck --n 30
for d in A B; do $PY -u eval/usr_rescore.py usr --data $d --size $size --ckpt $ck; done
for d in A B; do $PY -u eval/usr_rescore.py hushtf --data $d --size $size; done
$PY -u eval/usr_rescore.py tune --size $size
[ -d ~/.hush/calib ] && $PY -u eval/usr_rescore.py apply --data ~/.hush/calib --size $size --ckpt $ck || true
