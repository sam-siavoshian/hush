#!/bin/bash
# Job helpers for the augmentation study. Every training or decoding job takes the machine-wide heavy lock for
# itself and releases it when done; finished work is skipped, so a queue can be re-run.
cd /home/user/hush/eval
export OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0 MALLOC_ARENA_MAX=2 LRU_CACHE_CAPACITY=1; TH=${TH:-3}
PY=../.venv/bin/python; LOCK=/home/user/data/locks/heavy.lock; A=/home/user/data/aug
FL="flock $LOCK"; [ -n "$NOLOCK" ] && FL=   # NOLOCK: the caller already holds the lock (see hold)
hold() { flock $LOCK env NOLOCK=1 bash -c "source /home/user/hush/eval/aug_q.sh; $*"; }   # several short jobs in one lock hold
memwait() { while [ $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) -lt $1 ]; do sleep 20; done; }
train() {  # actor out [train args...]
  local a=$1 o=$2; shift 2
  [ -f $A/adapters/${a}_${o}.pt ] && return 0
  for i in 1 2 3 4 5; do
    memwait 4; $FL $PY -u aug_train.py --threads $TH --actor $a --out $o "$@" >> $A/logs/train_${a}_${o}.log 2>&1 && return 0
    echo "train $a $o attempt $i failed" >> $A/logs/q.log; sleep 30
  done
}
dec() {  # actor tag [decode args...]
  local a=$1 t=$2; shift 2
  [ -f $A/dec/${a}_test_${t}.jsonl ] && [ $(wc -l < $A/dec/${a}_test_${t}.jsonl) -ge 50 ] && return 0
  for i in 1 2 3 4 5; do
    memwait 4; $FL $PY -u aug_decode.py --threads $TH --actors $a --tag $t "$@" >> $A/logs/dec.log 2>&1 && return 0
    echo "dec $a $t attempt $i failed" >> $A/logs/q.log; sleep 30
  done
}
have_dec() { [ -f $A/dec/${1}_test_${2}.jsonl ] && [ $(wc -l < $A/dec/${1}_test_${2}.jsonl) -ge 50 ]; }
arm1() {  # one arm, main model alone: name actors [train args...]. Training and decoding of a speaker share one lock hold.
  local name=$1 actors=$2; shift 2
  for a in $actors; do
    have_dec $a $name && continue
    for i in 1 2 3; do
      memwait 4; $FL bash -c "$PY -u aug_train.py --threads $TH --actor $a --out $name --model m1 $* >> $A/logs/train_${a}_${name}.log 2>&1 &&
        $PY -u aug_decode.py --threads $TH --actors $a --tag $name --mode m1 --adapter $name >> $A/logs/dec.log 2>&1" && break
      echo "arm1 $a $name attempt $i failed" >> $A/logs/q.log; sleep 30
    done
  done
}
arm2() {  # one arm, both models, the app's decoding: name actors [train args...]
  local name=$1 actors=$2; shift 2
  for a in $actors; do
    have_dec $a ens_$name && continue
    for i in 1 2 3; do
      memwait 4; $FL bash -c "$PY -u aug_train.py --threads $TH --actor $a --out $name --model m1 $* >> $A/logs/train_${a}_${name}.log 2>&1 &&
        $PY -u aug_train.py --threads $TH --actor $a --out ${name}_m2 --model m2 $* >> $A/logs/train_${a}_${name}_m2.log 2>&1" && break
      echo "arm2 train $a $name attempt $i failed" >> $A/logs/q.log; sleep 30
    done
    dec $a ens_$name --mode ens --adapter $name --adapter2 ${name}_m2
  done
}
