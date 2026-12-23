# How much should the search's language model count? (round 6)

**Result.** With two models voting, 0.15 instead of 0.3. Webcam talks get fewer words wrong, studio video and TED talks stay about the
same. With one model the weight stays 0.3: there 0.15 was worse on TED talks (25.6% against 24.3%), and nobody has tested it on webcams.

**Why.** The attention decoder already carries a language model of its own. The external one, trained on TED-like text, adds a second vote
for fluent phrasing. When the lips are hard to see, that vote writes sentences that were not said.

## The test, fixed before its result

r6/speed picked 0.15 as the best of 32 settings on open webcam clips. The value, the pooling (mean of three sets, speakers resampled) and the
rule were then fixed: change the default if the open benchmark's report part shows a drop and the pooled interval is below zero.

| Set | Speakers | Change in points of WER | 95% interval |
|---|---|---|---|
| Open benchmark, report part (189 clips) | 42 | -2.2 (42.6 -> 40.4) | -3.6 to -0.8 |
| - webcams | 26 | -3.4 (61.2 -> 57.8) | -5.2 to -1.4 |
| - studio | 16 | 0.0 (9.7 -> 9.7) | -0.8 to +0.7 |
| r6/speed's 38 clips from speakers not in its tuning | 8 | -2.8 | -5.5 to -0.3 |
| MEAD, 40 sentences per actor | 6 | -1.5 | -3.0 to -0.3 (speakers only) |
| **Pooled** | | **-2.17** | **-3.27 to -1.09** |

It was the second look at this question on the report part: r6/corrector had tried weight 0 there first. That result did not enter the decision.

Later, 4 clips left the report part because the spoken words name a person. Recomputed from the same readings on 185 clips and 41 speakers:
42.7 -> 40.6, -2.1 (-3.6 to -0.7); pooled -2.16 (-3.27 to -1.08). The decision stands.

## Other values

| | 0.3 | 0.15 | 0.1 | 0 |
|---|---|---|---|---|
| Benchmark, 143 dev clips of new speakers | 40.6 | 37.8 | 37.4 | 38.2 |
| MEAD, 6 actors x 50 sentences | 46.9 | 45.9 | 45.3 | 46.8 |
| LRS3 test rows 300-499 (change) | 22.1 | -0.4 | -0.3 | +0.5 |

- On MEAD with 50 instead of 40 sentences per actor the gain is smaller, -1.0 (-3.1 to +1.1, speakers and sentences resampled).
- A weight chosen per clip from the confidence of the CTC output (114 rules tried) was no better than a constant (-0.1, -1.5 to +1.4).
- Without the language model a bonus per word made things worse (38.2 -> 41.8 at bonus 1).
- Hush does not simply write less: as many words, fewer substitutions and insertions.

## What was rechecked at 0.15

- **Word list** (LRS3 rows 300-499, `eval/r6_lm_weight_words.py`): rare words right 77.4% with the list at both weights, 69.3% without; words
  wrong 21.7% with it. A list of words nobody says does no harm.
- **"Not sure"**: 11.0% of sentences are held back instead of 11.5%, with 77% of their words wrong at both weights.
- **`--context`** (true text before, benchmark dev, 273 clips): -1.2 points at both weights. The two gains add up.
- **Depth limit of the search**: same best sentence in 31 of 31 clips. Joining two takes (r6/activity, not merged): its rule holds.
- **`--repeats`** was not rechecked. Its detector scores without the language model, but on candidate lists that change a little.
- **Rare words** without a list: +2.1 (-1.2 to +6.5) on the report part, -3.4 (-7.1 to -0.2) on dev. Neither harm nor benefit is shown.
- **Personal training** (r6/memory: four people speaking aloud in good video, trained on 20 clips each, one seed, 200 test sentences): trained
  models 11.6 -> 11.1 (-0.5, -1.3 to +0.4 over sentences), untrained 13.1 -> 12.2. No clear harm; two of the four trained models get one word
  more wrong. Four people can show a harm, not prove a gain. Training itself probably gains less than before (1.0 point instead of 1.5;
  difference +0.5, -0.7 to +1.6 over sentences), because the untrained models improve more. Not tested: silent mouthing, and training on webcam video.

Scripts: `eval/r6_lm_weight.py`, `eval/r6_lm_weight_words.py`; benchmark numbers are in `eval/openbench/report_log.md` and `r6_openbench.md`. The SoniSpeech scripts keep 0.3,
so that their arms stay comparable with the first run.

**Older numbers.** Everything measured with two models before 2026-12-23 13:00 UTC used 0.3. The eval scripts take the app's default, so to
reproduce such a number pass `lm_weight=0.3` to `Recognizer`.
