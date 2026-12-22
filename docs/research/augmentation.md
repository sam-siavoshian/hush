# Augmentation for 10-20 recorded clips: word splicing, speed, longer training (2026-12-22)

Lane: get more out of a handful of recorded clips by augmenting them, at equal recorded data. Code: `eval/aug_*.py`
(`bash eval/aug_run.sh` is the whole study in order); every number is in `eval/aug_results.log`; caches are in
`/home/user/data/aug` (word positions, decodes, logs; the trained adapters were deleted to save disk). Proxy, speakers and frozen splits are those of `label_free_personalization.md`: per MEAD
actor the first 10 or 20 clips of the pool are the "recorded" clips, 50 test sentences share no sentence with them.
Tune speakers M007, W040, M005; test speakers M009, W036, W038. WER = words wrong; changes are paired-bootstrap 95%
intervals over test sentences (resampled within each speaker, 5000 draws). The baseline is the current recipe of
`hush/adapt.py` (front end + norms, lr 1e-4, 5 passes).

## Bottom line

**No arm beat the current recipe with an interval that excludes zero on the test speakers, which was the bar for
changing the app, so `hush/adapt.py` is unchanged.** One arm came close: word splicing with 10 recorded clips.

1. **Word splicing with 20 recorded clips does nothing**: -0.5 [-2.3, +1.4] on six speakers (main model alone;
   test speakers -0.5 [-3.1, +2.3]), at twice the training time. Two speakers got clearly better, the other four
   were flat or worse.
2. **With 10 recorded clips splicing is probably worth about 2 points; the test speakers alone do not settle it.**
   Both models voting (the app's decoding): 44.8% -> 42.7%, -2.1 [-3.9, -0.1] on six speakers; test speakers
   -1.5 [-4.2, +1.1], tune speakers -2.6 [-5.3, +0.1]; 4 speakers better, 1 tied, 1 slightly worse. Main model
   alone: -2.5 [-4.5, -0.5] on six, -2.6 [-5.8, +0.4] on the test speakers. The six-speaker intervals exclude
   zero, barely; nothing was chosen on anyone's error rate at 10 clips (the splicing settings were fixed before
   the first 10-clip run), but the bar was set on the test speakers and they miss it.
   More than half of the single-model gain is matched by the extra training steps alone (10 passes over the real
   clips: -1.5 [-3.0, +0.1]); splicing against the same number of steps on real clips is -1.0 [-3.0, +1.0].
3. **Speaking-rate change (0.9-1.1x)** on top of the default augmentation: -1.0 [-2.9, +0.9] (tune speakers, main
   model, 20 clips; one speaker clearly better, one 3 points worse). Not a gain we can claim.
4. The other standard augmentations the task listed are already in the default recipe (see "What already existed").

What to do with it: nothing in the app for now. The case is narrow (`python -m hush.adapt` starts at 10 recorded
clips and training mode asks for 30; at 20 clips splicing is flat), and recording 10 more clips is the certain
route: 10 -> 20 clips is worth 2.5 points in the app's decoding (44.8% -> 42.3%) and 3.0 with the main model
alone (48.5% -> 45.5%). If the 10-clip gain is real, splicing recovers most of that for 2 extra minutes of
training per model. Confirming it needs more test speakers, see the last section; adding it would then be a
small change (`eval/aug_splice.py` is self-contained and has unit tests).

## What already existed

`hush.adapt.augment` (default, `strong=False`) + `to_input` + `time_mask` already apply, per clip: brightness and
contrast (gain 0.85-1.15, offset +-12), mirror, a random 88x88 crop out of the 96x96 mouth crop (a shift of up to
+-4 pixels), and two time masks of up to 8% of the frames each. The `--strong-aug` option adds rotation, scale,
gamma and a 0.85-1.15x speed change together; it was measured worse earlier (README, "Personalization works").
So of the standard list only the speed change was untested on its own; it is arm 3 above.

## Word splicing: how

- **Alignment.** One encoder pass per recorded clip, then a Viterbi path of the true text through the model's own
  CTC outputs (`eval/aug_splice.py`, numpy; checked against `torchaudio.functional.forced_align` on random
  inputs). No download, under a second per clip.
- **Where the boundary is.** The CTC head fires early in a word: the emission sits a median 20-25% of the way
  into the word's audio interval (Whisper word times, 527 words of the tune speakers). So the boundary between
  two words is put 75% of the way from the last emission of one to the first emission of the next. Against the
  midpoint between Whisper's word end and next word start (471 boundaries): median error 1.5-2 frames (60-80 ms),
  58-62% within 2 frames, 85-88% within 4. Whisper's own word times are only good to about 100 ms. The first
  rule tried, "the stillest frame between the two emissions", was worse (median 2.5 frames, 72-77% within 4, and
  1.2-1.7 frames early on average): the stillest frame is usually right after the first emission. The median word is 9
  frames long, so a typical boundary error is a fifth of a word.
- **Splicing.** A new clip = the first word of one clip, single words from random clips, the last word of another
  (so it opens and closes like a real take), with as many words as a randomly chosen real clip; joins are
  cross-faded over 2 frames; the label is the spliced words. New spliced clips are drawn every pass. The default
  augmentation is then applied to the whole clip as usual. Each model aligns with its own CTC head.
- **Arms.** `sp1`: one spliced clip per real clip per pass (twice the steps). `rp50`: every step uses a spliced
  clip with probability 0.5 (same steps as the baseline). `ep10`: no splicing, 10 passes (the control for `sp1`'s
  extra steps).

## Numbers

Main model alone, beam 10. "Change" is against the current recipe on the same clips.

**20 recorded clips** (current recipe: tune 42.4%, test 48.5%, six 45.5%; no training: 48.1 / 58.3 / 53.2):

| Arm | Speakers | WER | Change | Per speaker (change) | Training, one model |
|---|---|---|---|---|---|
| + 1 spliced per real clip | tune | 41.9% | -0.5 [-2.9, +2.0] | M007 +3.5, W040 -0.5, M005 -4.5 | 2x frames |
| | test | 48.1% | -0.5 [-3.1, +2.3] | M009 +0.9, W036 -4.1, W038 +1.8 | |
| | six | 45.0% | -0.5 [-2.3, +1.4] | 86 sentences better, 73 worse | |
| half of the steps spliced | tune | 43.0% | +0.5 [-1.8, +3.0] | M007 +4.3, W040 -1.6, M005 -1.1 | 1x |
| + speed change 0.9-1.1x | tune | 41.4% | -1.0 [-2.9, +0.9] | M007 +3.0, W040 -3.7, M005 -2.3 | 1x |

Per-speaker intervals that exclude zero: M005 -4.5 [-7.7, -1.5] and W036 -4.1 [-7.3, -1.1] for splicing, W040 -3.7
[-6.8, -0.5] for the speed change. With 12 per-speaker comparisons in this table one or two such intervals are
expected by chance, and M007 moves 3-4 points the other way in all three arms.

**10 recorded clips** (no training: tune 48.1%, test 58.3%):

| Arm | Speakers | WER | Change vs current recipe | Per speaker (change) |
|---|---|---|---|---|
| current recipe (5 passes) | tune / test / six | 46.2% / 50.7% / 48.5% | | |
| + 1 spliced per real clip | tune | 43.8% | -2.4 [-5.2, +0.3] | M007 -1.9, W040 -4.6, M005 -0.6 |
| | test | 48.2% | -2.6 [-5.8, +0.4] | M009 -2.3, W036 +0.2, W038 -5.6 |
| | six | 46.0% | -2.5 [-4.5, -0.5] | |
| 10 passes, no splicing | tune | 44.2% | -2.0 [-4.1, -0.0] | M007 -0.7, W040 -3.2, M005 -2.1 |
| | test | 49.8% | -0.9 [-3.1, +1.2] | M009 -3.4, W036 +1.3, W038 -0.6 |
| | six | 47.0% | -1.5 [-3.0, +0.1] | |

Splicing against 10 passes (same number of steps): tune -0.4 [-3.1, +2.4], test -1.6 [-4.8, +1.2], six -1.0
[-3.0, +1.0]. No per-speaker interval excludes zero in this table. Against no training, 10 clips with the current
recipe are worth -4.7 [-6.8, -2.8] on six speakers (tune -1.9, test -7.6).

**10 recorded clips, both models trained, both voting in one beam search (the app's decoding):**

| Training (both models) | Speakers | WER | Change vs current recipe | Per speaker (change) |
|---|---|---|---|---|
| none | test | 51.4% | | |
| current recipe | test | 46.3% | | M009 59.6, W036 39.5, W038 39.7 |
| + 1 spliced per real clip | test | 44.7% | -1.5 [-4.2, +1.1] | M009 +0.4, W036 -1.5, W038 -3.5 |
| current recipe | tune | 43.3% | | M007 40.7, W040 56.4, M005 32.7 (none: 44.8%) |
| + 1 spliced per real clip | tune | 40.6% | -2.6 [-5.3, +0.1] | M007 -0.7, W040 -7.2, M005 0.0 |
| current recipe | six | 44.8% | | (none: 48.1%; 20 clips, current recipe: 42.3%) |
| + 1 spliced per real clip | six | 42.7% | -2.1 [-3.9, -0.1] | 87 sentences better, 65 worse |

The only per-speaker interval that excludes zero is W040's (-7.2 [-12.6, -2.1]).

The 20-clip arms were not run with both models: with the main model alone, where training effects have been
larger in every earlier comparison, splicing was flat.

## Training time

One model, 3 CPU threads on the shared 4-core machine (other jobs were running, so minutes are noisy; frames
processed is the stable measure). Peak memory 3.1-4.2 GB (one run 5.0).

| Arm | Frames trained on | Minutes, one model |
|---|---|---|
| 20 clips, current recipe | 10,600 | 3.8 |
| 20 clips + 1 spliced per real | 20,500 | 6.1 (4.3-9.1) |
| 20 clips, half of the steps spliced | 10,700 | 3.4 |
| 20 clips + speed change | 10,300 | 2.5 |
| 10 clips, current recipe | 4,800 | 1.7 (1.1-2.4) |
| 10 clips + 1 spliced per real | 10,300 | 3.5 (2.3-4.8) |
| 10 clips, 10 passes | 9,700 | 2.9 (2.4-3.3) |

The alignment adds about a second per clip. Both models: twice these. All arms would stay within a few minutes on
an M4 laptop; cost is not what rules splicing out.

## Negatives and what was not run

- Splicing at 20 clips: no gain, either as extra steps or at equal steps.
- "Cut at the stillest frame" as the boundary rule: worse boundaries than a fixed position between emissions.
- Not run: more than one spliced clip per real clip, runs of several words instead of single words ("phrase"
  splicing: `--phrase 3` in `eval/aug_train.py`), and mixing in clips of other speakers (CREMA-D, ODbL:
  `--generic`). The heavy lock was shared with long jobs of other work and these were the lowest-value arms once
  the headline arm was flat at 20 clips. The code paths exist and are covered by the script's options.
- Not run: 10 passes with 20 clips. Earlier measurements (README) had 8 passes worse than 5 at 31 clips and 10
  passes about one point better at 150; the 20-clip splicing arm, which also doubles the steps, was flat.

## Limits

- MEAD is voiced, acted speech in 8 emotions, read by actors; the user's clips are silent mouthing. Splicing joins
  words spoken in different emotions and head positions, which a user's calmer recordings would not have; on the
  other hand silent speech is slower and less distinct, and its word boundaries will be harder to align (the
  alignment here was checked against audio, which silent clips do not have). Treat sizes as rough.
- 50 test sentences per speaker: per-speaker differences under about 5 points are noise, and the pooled
  intervals are 4-6 points wide on three speakers. An effect of 1-2 points cannot be confirmed or excluded here.
- The boundary rule (75% of the way to the next emission) was set on the tune speakers' audio; nothing else was
  tuned. The spliced-clip count (1 per real clip) and the cross-fade (2 frames) were fixed in advance.
- One seed per arm. Training on 10-20 clips has run-to-run variation that this study does not separate from the
  arm's effect.
- The 10-clip case matters little in the app as it stands: `python -m hush.adapt` needs 10 recorded clips and
  training mode asks for 30.

## If someone picks this up

The one open lead is splicing at 10 clips (and how much of it is just 10 passes; the 10-pass arm was not run
with both models). To settle it: more speakers (MEAD has more actors; each adds 50 test sentences) and 2-3 seeds
per arm, both models, the app's decoding, plus 12 and 15 clips to see where the gain fades. Three fresh speakers
with the same -2 points would give an interval about as wide as the test one here (5 points), so plan for six or
more. To add it to the app: build the word bank in `hush.adapt.adapt` from the recorded clips before training
(one encoder pass each), add the spliced clips per pass in `train`, and leave the use-clip stage of
`adapt_models` unspliced (its labels are Hush's own readings, and alignments on wrong text are not to be trusted).
