#!/bin/bash
# Job helpers for the voice-label study: every heavy step takes the machine-wide lock for one job at a time and
# skips work that is done, so a queue can be re-run.   source eval/voice_q.sh; train M007 m1 c150 --labels w150
cd /home/user/hush/eval
export OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0 MALLOC_ARENA_MAX=2 LRU_CACHE_CAPACITY=1; TH=${TH:-3}
PY=../.venv/bin/python; LOCK=/home/user/data/locks/heavy.lock; V=/home/user/data/voice; L=$V/logs
FL() { if [ -n "$NOLOCK" ]; then "$@"; else flock $LOCK "$@"; fi; }   # NOLOCK=1: the caller already holds the lock for a short chain of steps
memwait() { while [ $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) -lt $1 ]; do sleep 20; done; }
asr() { for i in 1 2 3; do memwait 3; FL $PY -u voice_asr.py --threads $TH --actors $1 >> $L/asr.log 2>&1 && return 0; sleep 30; done; }
train() {  # actor model out [train args...]; m2 adapters get the suffix _m2
  local a=$1 m=$2 o=$3; shift 3; [ $m = m2 ] && o=${o}_m2
  [ -f $V/adapters/${a}_${o}.pt ] && return 0
  for i in $(seq 1 20); do
    memwait 4; FL $PY -u voice_train.py --threads $TH --actor $a --model $m --out $o "$@" >> $L/train_${a}_${o}.log 2>&1 && return 0
    echo "train $a $o attempt $i failed" >> $L/q.log; sleep 30
  done
}
dec() {  # actor mode adapter tag
  [ $(cat $V/dec/${1}_${4}.jsonl 2>/dev/null | wc -l) -ge 50 ] && return 0
  for i in $(seq 1 10); do
    memwait 4; FL $PY -u voice_decode.py --threads $TH --actors $1 --mode $2 ${3:+--adapter $3} --tag $4 >> $L/dec.log 2>&1 && return 0
    echo "dec $1 $4 attempt $i failed" >> $L/q.log; sleep 30
  done
}
