# Does training more of the lip model, for longer, beat the frozen recipe?

(Scripts and logs named below are on branch r6/frames.)

**Result: promising, not proven.** Training the whole encoder three times as long gives 47.4% wrong words on 22 talks nobody tuned on;
the short recipe gives 47.8%. The difference, -0.4 points [-1.0, +0.3], includes zero. Its loss is lower by 0.018 [0.001, 0.037].
Keep the short recipe. The second lip model was not trained, as the plan said for this case.

The plan (down to "two machines") was committed before any training and is unchanged. Results follow it.

## Question

r6/opentrain trains 506,112 numbers of each lip model (the encoder's input projection and its normalisation layers) on 4.3 hours of
openly licensed talks, for 1,800 clip passes. More hours stopped helping after 1 to 2. Is that because so little is trained, for
so short a time?

Known before (r6/opentrain's log): the whole encoder at 1,800 passes and rate 3e-5 gave -3.3 points [-5.9, -0.9] on its 137 clips,
the frozen recipe for the main model -2.9 [-5.1, -0.7]. The two are level.

## Data

r6/opentrain's shared list at fee5a25: 2,757 training clips from FOSDEM 2021 and 2022 (CC BY 2.0 BE), cut again on this machine from
FOSDEM's own server. Held out: its 36 talks in rooms never trained on, 559 clips. Never used: the 12 talks kept for r6/cohort, State
of the Map, DebConf, the open benchmark. Weights stay on this machine.

The 137 clips on which r6/opentrain chose its recipe are part of the 559. The 36 talks are split by a hash of their name:
**half A (14 talks, 218 clips) to choose, half B (22 talks, 341 clips, 4,968 words) to judge.** Nobody speaks in both halves.

## Step 1: repeat the frozen recipe

`check`: main model, norm layers, rate 3e-4, 1,800 passes, on the 137 clips. It counts as repeated if the change in loss is between
-0.12 and -0.20 (theirs: -0.159) and the change in WER, both models voting, lies inside their interval [-5.1, -0.7]. Otherwise I
look for the reason before going on.

## Step 2: four variants, main model only, 5,400 passes each

| Name | Trained | Numbers | Rate | What it answers |
|---|---|---|---|---|
| norms_long | as the recipe | 0.5 million | 3e-4 | do more passes help by themselves? |
| enc_3e5 | whole encoder | 182 million | 3e-5 | more layers and more passes |
| top_3e5 | upper 6 of 12 encoder layers | 85 million | 3e-5 | are the upper layers enough? |
| enc_1e4 | whole encoder | 182 million | 1e-4 | was the rate too careful? |

Everything else as in the recipe (running average 0.99, batches, light augmentation, seed 0). The last saved point is used; the
points at 1,800 and 3,600 passes are shown but never chosen.

## Step 3: averaging and choice, on half A only

Each variant is read at 50, 75 and 100% of the way from the original weights to the trained ones: 12 candidates. Chosen is the one
with the lowest loss per word piece on half A, among those whose loss on ordinary video (CREMA-D, 60 clips) is at most
0.02 above `check` at 75%.

## Step 4: one judgement, on half B

The chosen candidate against `check` at 75% (the frozen recipe): words wrong with both models voting (second model untrained), beam
20, language model 0.15, CTC 0.1, one thread; intervals over talks.

- **It wins** if the whole 95% interval of the WER change is below zero.
- **Promising, not proven** if only the loss interval is below zero.
- **No gain** otherwise.

The other three variants at the same share are shown for information, by loss. They cannot replace the chosen one.
Only if it wins is the second model trained the same way.

## Added before any training: two machines

r6/activity trains enc_1e4 and top_3e5, this machine enc_3e5 and norms_long. Both first train `check`. They agree if the untrained
loss differs by less than 0.002 and the trained loss by less than 0.01, on held-out clips and on ordinary video. Otherwise all
four are trained on one machine. Choice and judgement are made once, by this study, with the losses per clip from both. The rules
above are unchanged.

## Results

**Step 1.** The recipe repeats: loss -0.170 [-0.215, -0.127] and WER -2.1 [-4.6, +0.1] on the 137 clips, both inside the limits set
above. The WER interval by itself just includes zero.
**Two machines.** They agree exactly: the untrained model and `check` at all three shares give the same loss on every one of the 559 + 60 clips.

**Choice, half A** (loss against `check` at 75%, 95% intervals over talks):

| Variant | 50% | 75% | 100% |
|---|---|---|---|
| norms_long | +0.019 | -0.015 | -0.026 [-0.043, -0.008] |
| **enc_3e5** | +0.029 | -0.010 | **-0.029 [-0.047, -0.009]** |
| top_3e5 | +0.056 | +0.016 | -0.008 [-0.024, +0.005] |
| enc_1e4 | +0.016 | -0.006 [-0.029, +0.015] | +0.001 |

All 12 pass the ordinary-video limit. Chosen: enc_3e5 at 100%, that is without averaging. norms_long is only 0.003 behind.
The choice was pushed (64f79b7) before half B was read.

**Judgement, half B** (22 talks, 341 clips, 4,968 words):

| | Wrong words | Against untrained | Against the recipe | Loss against the recipe |
|---|---|---|---|---|
| Untrained | 49.6% | | | |
| Recipe (`check` at 75%) | 47.8% | -1.8 [-2.9, -0.8] | | |
| **enc_3e5 at 100%** | 47.4% | -2.2 [-3.3, -1.1] | **-0.4 [-1.0, +0.3]** | -0.018 [-0.037, -0.001] |
| norms_long at 100% | not read | | | -0.006 [-0.023, +0.010] |
| top_3e5 at 100% | not read | | | -0.012 [-0.026, +0.003] |
| enc_1e4 at 100% | not read | | | +0.016 [-0.006, +0.037] |

Against the recipe, 69 clips got better, 56 worse, 216 have as many errors as before. Ordinary video (CREMA-D): no clear change in loss for any.

**After the judgement, not in the plan:** the recipe was compared at 75%, the chosen model at 100%. Against the recipe at 100% its loss is lower by 0.015
[0.002, 0.030], so most of the small lead in loss is not just a matter of the share. Words were not read for that.

I read the six clips that changed most each way. Neither model fails in a new way; both write fluent, wrong sentences when unsure, and
the gains and losses look alike.

## Meaning

- 360 times as many trained numbers and three times the passes buy at most about one point here. The recipe's 0.5 million numbers already give most of the gain.
- Averaging with the original weights did not help the choice: 100% was best for three of the four variants. Only the fast one (1e-4) did
  best at 75%. Its training loss kept falling (1.24) while its held-out loss stood still, a sign of overfitting.
- r6/opentrain reports that more video (7.2 h) does not help the short recipe either. Untested: a deeper variant with more video.

## Limits

- The interval is about 0.65 points wide on each side, so a true gain of half a point could easily be missed.
- The training clips add up to 4.7 hours by the training log; the plan above says 4.3.
- One seed, main model only, one kind of video (conference talks). Four variants at three shares were tried, one was judged.
- The 137 clips of the training logs lie in both halves, and I saw those logs before choosing. The rule was fixed earlier and used half A only.
- enc_3e5 was stopped twice (a time limit, then memory) and resumed from 3,601 passes. The order of the clips is kept over a resume;
  the state of the random dropout is not, so an uninterrupted run would differ slightly.
- One word-reading process was stopped for lack of memory; the 164 missing readings were made afterwards by the same command.

## Cost

Four cores, no graphics card. Training: check 17 min, norms_long 58, enc_3e5 130, top_3e5 57, enc_1e4 118. Loss of one model at one share: 5 min.
Words, three models on 559 clips: about 1 h 45. Whole-encoder training used 11.4 GB ten minutes after a resume, and was killed at 13.9 GB
before the fix below. The trained part is 364 MB in half precision for the whole encoder, 1 MB for the recipe.

## Reproduce

Files of r6/opentrain at fee5a25 plus `eval/r6_deep_train.py`, `eval/r6_deep_score.py`, `eval/r6_deep_run.sh`; clips cut as in its write-up.
In its `r6_opentrain_train.py` add `del z` after the resume block, or a resumed whole-encoder run keeps a second copy of the weights and
can run out of 16 GB.

    python eval/r6_deep_score.py loss check norms_long enc_3e5 top_3e5 enc_1e4
    python eval/r6_deep_score.py choose check norms_long enc_3e5 top_3e5 enc_1e4
    RUNS="check@0.75 enc_3e5@1.0" python eval/r6_deep_score.py words        # WORKERS=2 on 16 GB
    python eval/r6_deep_score.py judge check@0.75 enc_3e5@1.0 norms_long@1.0 top_3e5@1.0 enc_1e4@1.0

Numbers: `eval/r6_deep_results.log`. Losses per clip of enc_1e4 and top_3e5: r6/activity 63a15e8.

Licences: FOSDEM recordings CC BY 2.0 BE (training and test); CREMA-D ODbL (test only); YuNet face finder MIT. No weights are published.

## Proposed line for the plan

> Training the whole encoder for 5,400 passes instead of the small recipe for 1,800: 47.4% against 47.8% wrong words on 22 unseen talks,
> -0.4 [-1.0, +0.3]. Not proven; the small recipe stays.
