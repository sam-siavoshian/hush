#!/bin/bash
# The augmentation study, in the order it was run (see docs/research/augmentation.md). Every step skips work that
# is already done. `bash eval/aug_run.sh stats` only rewrites the result lines of eval/aug_results.log from the
# cached decodes (light, no lock).
source /home/user/hush/eval/aug_q.sh
T="M007 W040 M005"; S="M009 W036 W038"; ALL="M007,W040,M005,M009,W036,W038"
if [ "$1" != stats ]; then
  flock $LOCK $PY -u aug_align.py spans          # CTC word positions of the 20 recorded clips, both models
  OMP_NUM_THREADS=1 $PY aug_align.py check       # boundary rules against Whisper word times (tune speakers)
  # main model alone, 20 recorded clips (the baseline is the earlier study's 'sup20' adapter and decode)
  arm1 sp1 "$T" --splice 1                       # 1 spliced clip per real clip (twice the steps)
  arm1 rp50 "$T" --replace 0.5                   # half of the steps on spliced clips (same steps)
  arm1 speed "$T" --speed 0.1                    # speaking-rate change 0.9-1.1x
  arm1 sp1 "$S" --splice 1
  # main model alone, 10 recorded clips
  for G in "$T" "$S"; do
    arm1 b10 "$G" --n 10; arm1 sp1_10 "$G" --n 10 --splice 1; arm1 ep10_10 "$G" --n 10 --epochs 10
  done
  # both models, the app's decoding, 10 recorded clips
  for G in "$S" "$T"; do arm2 b10 "$G" --n 10; arm2 sp1_10 "$G" --n 10 --splice 1; done
fi
grep -v '"step": "result"' aug_results.log > aug_results.log.tmp; mv aug_results.log.tmp aug_results.log
st() { OMP_NUM_THREADS=1 $PY aug_stats.py --log --tags $1 --base $2 --actors $3 --note "$4" 2>&1 | grep -v Warn | grep -v '^{'; }
for G in "tune:M007,W040,M005" "test:M009,W036,W038" "all six:$ALL"; do
  g=${G%%:*}; a=${G##*:}
  st sp1 self:sup20 $a "$g, main model, 20 clips: +1 spliced clip per real clip vs current recipe"
  st b10 self:m1 $a "$g, main model, 10 clips: current recipe vs no training"
  st sp1_10 b10 $a "$g, main model, 10 clips: +1 spliced clip per real clip vs current recipe"
  st ep10_10 b10 $a "$g, main model, 10 clips: 10 passes (same steps as splicing) vs current recipe"
  st sp1_10 ep10_10 $a "$g, main model, 10 clips: splicing vs the same number of steps on real clips"
  st ens_b10 self:ens $a "$g, both models, 10 clips: current recipe vs no training"
  st ens_sp1_10 ens_b10 $a "$g, both models, 10 clips: +1 spliced clip per real clip vs current recipe"
done
st rp50 self:sup20 M007,W040,M005 "tune, main model, 20 clips: half of the steps on spliced clips vs current recipe"
st speed self:sup20 M007,W040,M005 "tune, main model, 20 clips: + speaking-rate change 0.9-1.1x vs current recipe"
