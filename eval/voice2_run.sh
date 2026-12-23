#!/bin/bash
# The second study's queue (docs/research/voice_labels.md, "Faster training and better labels").
#   bash eval/voice2_run.sh split M009 W036 W038     both models voting; voice clips for the main model only (existing adapters)
#   bash eval/voice2_run.sh passes K M007 ...        main model: K passes over the 150 voice clips, then the 20 recorded
#   bash eval/voice2_run.sh both K M009 ...          the same for both models, decoded as the app does
#   bash eval/voice2_run.sh labels X M007 ...        main model: the 150 voice clips with label file X (s150, m150...), then the 20 recorded
source "$(dirname "$0")/voice2_q.sh"
case $1 in
  split) shift; for a in "$@"; do train $a m2 b20 --labels rec20; dec $a ens ens_split d150 b20_m2; done ;;
  passes) k=$2; shift 2; for a in "$@"; do
      train $a m1 c150e$k --labels w150 --epochs $k
      train $a m1 d150e$k --labels rec20 --init c150e$k; dec $a m1 d150e$k d150e$k
    done ;;
  both) k=$2; shift 2; for a in "$@"; do
      train $a m1 c150e$k --labels w150 --epochs $k; train $a m1 d150e$k --labels rec20 --init c150e$k
      train $a m2 c150e$k --labels w150 --epochs $k; train $a m2 d150e$k --labels rec20 --init c150e${k}_m2
      dec $a ens ens_d150e$k d150e$k d150e${k}_m2
    done ;;
  labels) x=$2; shift 2; for a in "$@"; do
      train $a m1 c$x --labels $x; dec $a m1 c$x c$x
      train $a m1 d$x --labels rec20 --init c$x; dec $a m1 d$x d$x
    done ;;
esac
