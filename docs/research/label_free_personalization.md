# Personalization without labels: what unlabelled clips of one user are worth (2026-12-21)

Lane: adapt to one user from clips with no true text, alone or next to a few recorded sentences. Code:
`eval/selfadapt_*.py`; every number is in `eval/selfadapt_results.log`. Proxy: MEAD actors (research-only data, kept
outside the repo), per speaker 150 "use" clips and 50 test sentences that share no sentence with them. Six speakers
for the headline rows, three (M007, W040, M005) for the rest. WER = words wrong; differences are paired-bootstrap
95% intervals over test sentences. Training recipe = `hush/adapt.py` defaults (front end + norms, lr 1e-4, 5 epochs).
MEAD speech is voiced and acted, so treat sizes as upper bounds for silent mouthing. "Unlabelled" clips are
labelled with what the two models read (37-60% of the words wrong).

## Bottom line

1. **Unlabelled clips alone give a small, real gain.** Both models trained on their joint readings of 150 clips,
   decoded as the app does (both voting in one beam search): 48.1% -> 45.8% (-2.3 [-4.3, -0.5], six speakers, three
   clearly better, three flat, none worse). The main model alone gains more (53.2 -> 48.3, -5.0 [-7.1, -2.8]),
   mostly because the second model's knowledge moves into it through the labels.
2. **Twenty recorded sentences beat 150 unlabelled clips**: 42.3% vs 45.8% (-3.5 [-5.7, -1.2], six speakers, app
   decoding), in 4 minutes of training per model instead of 28.
3. **Unlabelled clips first, recorded sentences second, beats mixing the two in one run**: 40.6% vs 42.8%
   (-2.2 [-4.1, -0.5], six speakers, both models, app decoding; 5 speakers better, 1 tied, none worse; 70 test
   sentences better, 55 worse). It held on the three speakers added to test it (-2.8 [-5.4, -0.2]), after
   -1.7 [-4.3, +0.7] on the first three. Against the 20 recorded sentences alone (42.3%) two stages is -1.7
   [-3.7, +0.3] (4 speakers better, 2 worse): likely a gain, not settled. Mixing, what `hush/adapt.py` did, gains
   nothing over the 20 alone (+0.6 [-1.4, +2.5], 2 speakers better, 4 worse), so the order matters more than the
   extra clips.
4. **With 50 recorded sentences the unlabelled clips stop mattering** (single model: 40.5% vs 40.9% with 100 added).
5. **Nothing without true text can tell a slightly worse model from a better one.** A collapse is easy to catch
   (confidence falls 0.10-0.19 and under 15% of earlier words survive); a mild loss is not: entropy training made
   one speaker worse while raising its confidence.

Change in the app: `python -m hush.adapt` with fewer than 10 recorded clips used to stop. With 60 or more clips kept
from normal use it now trains on those (`fit_from_use`), checks only for a collapse on 1 clip in 10, and says that
recording 20 sentences helps more. Second change, after the six-speaker result in point 3: wherever
`python -m hush.adapt` trains on recorded clips and kept use clips together (60+ recorded clips with the held-out
check, or under 10 recorded clips next to 60+ use clips), each model now trains on the use clips first and then on
the recorded clips alone, instead of one mixed run (`adapt_models(..., first=use clips)`). The held-out check and
the rule for when use clips are used are unchanged; with 10-59 recorded clips the use clips still wait. Not measured:
the two stages with under 10 or over 20 recorded clips (with 50, unlabelled clips stopped mattering, point 4).

A caution on method: re-scoring each model's list with the other model (a cheap stand-in for the app's joint beam
search, used for the label step) understates these gains: it shows -1.6 [-4.2, +1.2] for unlabelled training of the
pair and -1.0 [-3.4, +1.4] for two stages vs 20 alone. The joint search numbers are the ones that describe the app.

## Numbers

Main model alone, beam 10, six speakers (M007 W040 M005 M009 W036 W038):

| Training data | avg WER | change vs none | per speaker |
|---|---|---|---|
| none | 53.2% | | 44.2 59.2 41.0 68.3 56.4 50.2 |
| 150 unlabelled (two-model readings) | 48.3% | -5.0 [-7.1, -2.8] | 38.5 56.6 35.7 64.5 49.8 44.4 |
| 20 recorded | 45.5% | -7.7 [-10.0, -5.4] | 37.0 50.6 39.7 61.9 41.7 42.0 |
| 150 unlabelled, then 20 recorded | 44.1% | -9.1 [-11.5, -6.7] | 36.8 50.8 34.4 61.5 41.2 39.7 |

Two stages vs 20 recorded alone: -1.4 [-3.1, +0.2].

Three speakers (M007 W040 M005), main model alone, none = 48.1%:

| Method | avg WER | change | per speaker |
|---|---|---|---|
| 150 unlabelled, all clips | 43.6% | -4.5 [-7.3, -1.9] | 38.5 56.6 35.7 |
| ... only clips the app would keep (confidence >= -0.87; 70% of clips) | 43.5% | -4.6 [-7.2, -2.3] | 40.3 53.8 36.3 |
| ... only confident clips (>= -0.48; 14-45 clips, labels 16-26% wrong) | 44.2% | -3.9 [-6.9, -1.3] | 39.0 56.6 36.9 |
| ... second round (relabel with the adapted model, retrain) | 45.0% | -3.1 [-6.2, -0.1] | 38.5 58.9 37.6 |
| entropy minimisation, one pass, no decoding (5 min) | 45.3% | -2.8 [-5.5, -0.1] | 41.8 56.8 37.2 |
| 20 recorded | 42.4% | -5.7 [-9.0, -2.5] | 37.0 50.6 39.7 |
| 20 recorded + 130 unlabelled mixed | 41.5% | -6.6 [-9.7, -3.6] | 38.5 52.2 33.8 |
| 50 recorded | 40.5% | -7.6 [-10.8, -4.7] | 38.1 50.6 32.7 |
| 50 recorded + 100 unlabelled mixed | 40.9% | -7.2 [-10.2, -4.6] | 38.7 50.1 33.8 |
| 150 recorded (earlier run, `adapt_many`) | 35.9% | | 32.5 45.5 29.7 |

Both models trained, both voting in one beam search (the app's decoding), six speakers:

| Training data (both models) | avg WER | change vs none | per speaker |
|---|---|---|---|
| none | 48.1% | | 41.8 56.4 36.3 62.3 48.1 43.8 |
| 150 unlabelled | 45.8% | -2.3 [-4.3, -0.5] | 40.3 52.2 31.8 61.9 44.9 43.6 |
| 20 recorded | 42.3% | -5.8 [-8.0, -3.6] | 36.4 49.4 35.5 59.6 37.6 35.2 |
| 20 recorded + 130 unlabelled mixed | 42.8% | -5.3 [-7.5, -3.1] | 33.5 54.5 29.9 60.9 39.3 38.9 |
| 150 unlabelled, then 20 recorded | 40.6% | -7.5 [-10.0, -5.2] | 33.3 49.7 29.9 58.3 38.0 34.4 |

Paired, six speakers: two stages vs mixed -2.2 [-4.1, -0.5] (speakers 5 better / 0 worse, sentences 70 / 55, 175
the same); two stages vs 20 alone -1.7 [-3.7, +0.3] (4 / 2, sentences 84 / 65); mixed vs 20 alone +0.6
[-1.4, +2.5] (2 / 4, sentences 83 / 81). The mixed run has 126 unlabelled clips for W036 (its pool has 146).

Same, first three speakers only (none = 44.8%):

| Training data (both models) | avg WER | change vs none | per speaker |
|---|---|---|---|
| 150 unlabelled | 41.4% | -3.4 [-5.8, -1.1] | 40.3 52.2 31.8 |
| 20 recorded | 40.4% | -4.4 [-7.5, -1.6] | 36.4 49.4 35.5 |
| 20 recorded + 130 unlabelled mixed | 39.3% | -5.5 [-8.5, -2.8] | 33.5 54.5 29.9 |
| 150 unlabelled, then 20 recorded | 37.6% | -7.2 [-10.2, -4.5] | 33.3 49.7 29.9 |

The same four by cross re-scoring instead of joint search (none = 44.0%): 42.5%, 39.3%, 39.1%, 38.3%.

Other people (30 LRS3 clips, unadapted 20.3%): every personal model is 3-8 points worse there (150 unlabelled 26.2%,
20 recorded 25.2%, two stages 28.4%, entropy 23.1%). Expected for a personal model; it is not a shared one.

## What did not work

- **Re-estimating batch-norm statistics on the user's clips** (AdaBN): destroys the model (87-97% WER); a mild blend
  changes nothing (+0.2).
- **More rounds**: relabelling with the adapted model and retraining is no better than one round, slightly worse.
- **Confidence filtering**: no threshold beats keeping everything. The app's threshold keeps 70% of clips and gives
  the same result as all clips; a strict one keeps 14-45 clips and gets most of it (-3.9) in a third of the time.
  Fewer, cleaner labels and more, noisier ones trade about evenly; the current rule is fine.
- **Trusting only words both models agree on, masking sentence ends** (wildcard CTC loss): no better than plain
  labels on the one speaker tried (40.5% vs 38.5%).
- **More unlabelled clips** (one speaker, 349 instead of 150): worse, not better (42.2% vs 38.5%; the extra clips'
  readings were noisier). Entropy minimisation on the 349 was worse than no training (46.5% vs 44.2%) while its
  confidence rose. Cheap, sometimes useful, not safe.
- **Consensus over repeated sentences**: clips of the same sentence can be grouped without text (94-96% pure), and a
  word-by-word vote over a group's takes cuts label errors by about 15% in groups of 3 or more (38.6 -> 32.7%,
  44.1 -> 36.9%, 30.1 -> 25.8%). MEAD repeats every sentence several times; real use repeats far less.
  Training on the voted labels (M007 only, main model alone, all 349 clips, labels 41.5% wrong instead of 45.1%):
  40.0% against 42.2% for the same clips with plain labels (-2.2 [-5.7, +1.4]; 15 sentences better, 11 worse),
  and no better than plain labels on the first 150 clips alone (38.5%; +1.5 [-2.2, +5.5]). Cleaner labels help a
  little, not enough to make up for the noisier extra clips, at 60 minutes of training per model. Not worth building.

Failure pattern of training on readings: substitutions fall (pair: 35.1 -> 31.7 per 100 words) but dropped words
rise (8.0 -> 10.4), mostly first and last words, because the readings themselves drop them. Twenty recorded
sentences after it give the best of both (26.5 substitutions, 8.1 dropped).

## Cost

One model, 2 CPU threads: 150 clips x 5 epochs = 25-30 minutes, about 4 GB; 20 clips = 3-4 minutes. Reading 150
clips with both models first: about 25 minutes more.

## For the app

- Keep the recorded-sentence session as the main way to personalize: 20 sentences beat 150 unlabelled clips.
- Training from use clips alone is now possible for people who never record (see the change above). It is worth
  about 2 points here and cannot be checked on true text, so the app should keep nudging toward recording.
- Train on the use clips first and on the recorded sentences alone afterwards, never mixed (done in `hush/adapt.py`:
  40.6% vs 42.8% on six speakers). Whether use clips should also be trained on with 10-59 recorded clips, where
  the app still holds them back, is open: two stages vs 20 alone is -1.7 [-3.7, +0.3], a likely gain at seven times
  the training time, and there are too few held-out clips there for the before/after check.
- The confidence rule for keeping use clips (>= -0.87) is fine as it is; a cap on how many are used would bound
  training time (150 clips already cost 28 minutes per model) at no measured loss.
- Do not retrain repeatedly from use clips alone expecting more: a second round did not help.
- If the second model is ever dropped for speed, training the main model on the pair's readings keeps most of the
  pair's accuracy: the trained single model reads 48.3% against 48.1% for the untrained pair, at half the cost.
