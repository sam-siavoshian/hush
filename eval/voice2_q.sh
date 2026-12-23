#!/bin/bash
# Job helpers for the second voice study: each heavy step is one turn in the machine's shared queue
# (/home/user/data/locks/lane.sh long: the heavy lock, 3 threads, at most 45 minutes) and is skipped when its output exists, so a queue can be re-run.   source eval/voice2_q.sh; train M007 m1 c150e2 --labels w150 --epochs 2
cd /home/user/hush/eval
export OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0 MALLOC_ARENA_MAX=2 LRU_CACHE_CAPACITY=1; TH=${TH:-3}
PY=../.venv/bin/python; LANE=/home/user/data/locks/lane.sh; V=/home/user/data/voice; V2=/home/user/data/voice2; L=$V2/logs
memwait() { while [ $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) -lt $1 ]; do sleep 20; done; }
train() {  # actor model out [train args...]; m2 adapters get the suffix _m2
  local a=$1 m=$2 o=$3; shift 3; [ $m = m2 ] && o=${o}_m2
  [ -f $V2/adapters/${a}_${o}.pt ] || [ -f $V/adapters/${a}_${o}.pt ] && return 0
  for i in 1 2 3 4 5; do
    memwait 4; $LANE long $PY -u voice2_train.py --threads $TH --actor $a --model $m --out $o "$@" >> $L/train_${a}_${o}.log 2>&1 && return 0
    echo "train $a $o attempt $i failed" >> $L/q.log; sleep 30
  done
}
dec() {  # actor mode tag main-adapter [second-adapter]
  [ $(cat $V2/dec/${1}_${3}.jsonl $V/dec/${1}_${3}.jsonl 2>/dev/null | wc -l) -ge 50 ] && return 0
  for i in 1 2 3 4 5; do
    memwait 4; $LANE long $PY -u voice2_decode.py --actors $1 --mode $2 --tag $3 ${4:+--main $4} ${5:+--second $5} >> $L/dec.log 2>&1 && return 0
    echo "dec $1 $3 attempt $i failed" >> $L/q.log; sleep 30
  done
}
