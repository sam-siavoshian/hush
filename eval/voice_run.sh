#!/bin/bash
# The study's queue (see docs/research/voice_labels.md). Each step is skipped when its output exists.
#   bash eval/voice_run.sh m1 150 M009 W036      main model alone at one N: no training, 20 recorded, N voiced, two stages
#   bash eval/voice_run.sh tune          main model alone, the three tune speakers: 20 recorded, 50/150/300 voiced, two stages
#   bash eval/voice_run.sh variants      tune speakers: fewer passes and a higher learning rate at 150 voiced clips
#   bash eval/voice_run.sh final N       all six speakers, both models, the chosen N: arms a-d with the app's decoding
#   bash eval/voice_run.sh filter | small        150 voiced clips: only those the app would keep | labelled by Whisper small.en
#   bash eval/voice_run.sh truth N       all six, main model: the same clips with true text instead of Whisper's
source "$(dirname "$0")/voice_q.sh"
TUNE="M007 W040 M005"; ALL="M007 W040 M005 M009 W036 W038"
one() {  # actor model N-list: b20, cN, dN (+ decodes for the main model)
  local a=$1 m=$2; shift 2; local s=""; [ $m = m2 ] && s=_m2
  train $a $m b20 --labels rec20; [ $m = m1 ] && dec $a m1 b20 b20
  for n in "$@"; do
    train $a $m c$n --labels w$n; [ $m = m1 ] && dec $a m1 c$n c$n
    train $a $m d$n --labels rec20 --init c$n$s; [ $m = m1 ] && dec $a m1 d$n d$n
  done
}
case $1 in
  m1) n=$2; shift 2; for a in "$@"; do dec $a m1 "" a; one $a m1 $n; done ;;   # main model alone: baseline, b20, cN, dN
  tune) for n in 50 150 300; do for a in $TUNE; do one $a m1 $n; done; done ;;
  variants) for a in $TUNE; do
      train $a m1 c150e3 --labels w150 --epochs 3; dec $a m1 c150e3 c150e3
      train $a m1 c150lr2 --labels w150 --lr 2e-4; dec $a m1 c150lr2 c150lr2
    done ;;
  final) for a in ${ACTORS:-$ALL}; do
      one $a m1 $2; one $a m2 $2
      for t in b20 c$2 d$2; do dec $a ens $t ens_$t; done
    done ;;
  truth) for a in ${ACTORS:-$ALL}; do
      train $a m1 ct$2 --labels t$2; dec $a m1 ct$2 ct$2
      train $a m1 dt$2 --labels rec20 --init ct$2; dec $a m1 dt$2 dt$2
    done ;;
  filter) for a in ${ACTORS:-$ALL}; do   # arm (f): only the clips the app feature would keep (eval/voice_filter.py)
      train $a m1 f150 --labels f150; dec $a m1 f150 f150
    done ;;
  small) for a in ${ACTORS:-$TUNE}; do   # the same 150 clips labelled by Whisper small.en (earlier transcripts; tune speakers only)
      train $a m1 s150 --labels s150; dec $a m1 s150 s150
    done ;;
esac
