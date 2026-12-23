# Does training for what is measured get more out of 20 clips?

(Round 6, branch `r6/objective`. The study is still running; this first part was written and pushed before any result on the webcam speakers was read.)

## Rule for the webcam speakers, fixed 2026-12-23 before any of their results were read

- **People:** W01 to W04 (r6/cohort 45e853f, list a1bca289bb42), 20 recorded clips, their frozen test clips.
- **Two arms, nothing else:** *full* = today's recipe (`hush.adapt` defaults); *halfway* = original weights + 0.5 x (full - original), from the same
  training run. The share of one half is fixed. Untrained is read as the reference. Seeds 0, 1, 2, paired.
- **Reading:** both models voting, 8-bit decoder, one thread, beam 20, language-model weight 0.15 (the app's present values). Halfway was
  chosen on S02 S03 S04 S06 at beam 10 and weight 0.3, after contrastive training and 12 passes had been tried there.
- **Each result twice:** all test clips, and only those whose text both speech recognizers heard alike (`cohort.identical`).
- **Main number:** change in word errors, full -> halfway, with a 95% interval over clips and speakers. Test loss is reported next to it.
  - Interval wholly below zero: halfway is better on these people.
  - Interval wholly above zero: full is better on these people.
  - Otherwise: not decided; the size of the interval is the result.
- **Known tilt:** training and test clips of a webcam speaker come from one recording. Full training can learn that day's light, camera and
  position, so it will look better here than on another day. A win of full over halfway is therefore weaker evidence than a win of
  halfway over full.
- No default of the app is changed on the strength of this alone: these are 20 spoken clips, the app is used silently with 40 to 160.
