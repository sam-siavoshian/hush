#!/bin/bash
# Job helpers for the label-free personalization study. Heavy steps (training, two-model decoding) take the
# machine-wide lock one at a time; every step skips work that is already done, so the queue can be re-run.
cd /home/user/hush/eval
export OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0; TH=${TH:-1}
PY=../.venv/bin/python; LOCK=/home/user/data/locks/heavy.lock; L=/home/user/data/selfadapt/logs
MYLIGHT=${MYLIGHT:-/home/user/data/selfadapt/light.lock}   # my own light jobs also run one at a time: the 14 GB are shared
memwait() { while [ $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) -lt $1 ]; do sleep 20; done; }
train() {  # actor out [train args...]
  local a=$1 o=$2; shift 2
  [ -f /home/user/data/selfadapt/adapters/${a}_${o}.pt ] && return 0
  for i in $(seq 1 30); do
    memwait 3; MALLOC_ARENA_MAX=2 flock $LOCK $PY -u selfadapt_train.py --threads $TH --actor $a --out $o "$@" >> $L/train_${a}_${o}.log 2>&1 && return 0
    echo "train $a $o attempt $i failed" >> $L/q.log; sleep 30
  done
}
heavy_dec() { for i in $(seq 1 20); do memwait 4; MALLOC_ARENA_MAX=2 flock $LOCK $PY -u selfadapt_decode.py --threads 1 "$@" >> $L/dec.log 2>&1 && return 0; sleep 30; done; }
light_dec() { for i in $(seq 1 20); do memwait 2; MALLOC_ARENA_MAX=2 nice -n 10 flock $MYLIGHT $PY -u selfadapt_decode.py --threads 1 "$@" >> $L/dec.log 2>&1 && return 0; sleep 30; done; }
light() { for i in $(seq 1 20); do memwait 2; MALLOC_ARENA_MAX=2 nice -n 10 flock $MYLIGHT $PY -u "$@" >> $L/dec.log 2>&1 && return 0; sleep 30; done; }
