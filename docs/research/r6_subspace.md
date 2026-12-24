# How do people differ? Learning the personal model's directions from many people

Personal training starts from the same weights for everybody and changes 11.7 million numbers with some 20 clips. Can Hush learn from many people how people
differ, so that a new user needs fewer clips?

**Answer (23 December): no, in none of the ways tried.** Each person's change is large and stable, but it lies almost entirely outside the directions learned
from others, and starting everybody from what people have in common makes personal training worse. There is no file to ship and no hook in `hush/adapt.py`.
What helps is more clips of the person (section 5). On the way: holding 6 of 20 clips back as a check does not pay, and the app's tracker could leave the
mouth ([r6_face_jump.md](r6_face_jump.md), fixed on main). Numbers: `eval/r6_subspace_results.log`.

## Results

### 1. No few directions

Two adapters each for 54 Lombard Grid people (about 30 clips per run, no shared sentence), main model, and 12 pairs of runs on mixed people as control.

| Of the squared length of a personal change | |
|---|---|
| common to everybody | 16% |
| the person (found again in a run on other clips) | 27% |
| this run only | 57% |

- Two runs of one person: cosine 0.43. Two people: 0.16. The other run identifies the person in 100% of cases (chance 2%).
- 16 directions learned from other people hold **2.3%** of a new person's change; 16 from mixed-people runs hold 2.2%. From the *same* people's other
  clips: 8.1%. So what others teach is no more than chance runs teach. The spectrum is nearly flat (first direction 3.3%, flat would be 1.9%).
- Normalisation layers alone share more (common part 46%), but directions hold little there too (6.1% against 4.7% from mixed runs).
- Predicted from silent video without labels: cosine 0.14 with the true change (shuffled: at most 0.02). Real, but it explains 2% of it.

Training only coefficients along such directions, or predicting them, can therefore not carry a new person. Those arms were not run on accuracy. The common
part is the only thing left to use; section 6 tests it. Limits: one recipe, one model, one corpus with 51 words; directions of weights
are not the only way to share between people.

### 2. Holding 6 of 20 clips back to check the new model does not pay (withdrawn)

Below about 60 clips the app usually installs a new model unchecked. Tried: from 20 clips on always hold 6 back, train on 14, install if words wrong rise by at most 0.5
points. S02 S03 S04 S06, two seeds, both models voting, beam 10, 50 test clips from other recordings (`eval/r6_subspace_two.py`). Change against, 95% over
people and sentences:

| | untrained, WER points | 20 clips unchecked, WER points |
|---|---|---|
| 20 clips, no check (today) | -0.51 [-2.45, +1.31] | |
| 14 clips, no check | +0.13 [-1.74, +1.80] | +0.64 [-0.82, +1.79] |
| check, install the 14 | +0.26 [-0.84, +1.63] | +0.77 [-0.83, +2.17] |
| check, then train on all 20 | -0.16 [-1.52, +1.27] | +0.35 [-0.23, +1.43] |

Loss per token: 14 clips are worse than 20 in 7 of 8 pairs, +0.011 [-0.002, +0.025]. The check installed six models, of which four read other days
worse than the original, and rejected two, of which one was better. Held clips come from the days trained on; harm on other days does not show there. No
interval excludes zero: there is no reason to add the rule, not a proof that it harms. The app keeps its present rule.

**A cross-check instead** (train on each half of the clips, test on the other half, then install a model trained on all; no clip is given up, training
takes twice as long). By loss it was right about S02 at 20 clips (+0.016, and S02 did get worse on other days), wrong about S06 (+0.008, both full runs were better) and
near zero for S04. At 50 clips it called S02 unchanged. Three people are too few to rate it, but nothing here recommends it.

**No rule on held clips stands out** (S02 S04 S06, main model, 12 models). With 20 training clips and 6 held, today's rule keeps 12% worse models and drops 24% better ones, by
loss; without a check 33% and 0%. With 50 training clips and 6 held: 27% and 16%, against 33% and 0%. Even 40 held clips of the training days do not
see S02's harm at 50 clips.

### 3. Does today's recipe help at all from 20 clips?

By loss not on average, on these four: +0.003 per token [-0.020, +0.030], both models. S02 gets worse, S03 and S06 better. In WER -0.5 points, unsettled. On CREMA-D (8 people,
main model, same-session clips) loss falls by 0.036 [0.010, 0.063]. S02's harm is not explained by its clips that may be out of
sync: without them the loss rises as much as without as many ordinary clips (0.515 to 0.553 and 0.552, mean per clip, three seeds; measured by r6/objective).

### 4. Averaging runs or passes: no gain

20 clips, S02 S04 S06, main model, against today's recipe, WER points: mean of two runs -0.3 [-1.7, +1.6], ten passes -0.5 [-2.6, +1.5], mean of the last passes +0.4 [0.0, +0.9].
Halfway back to the original weights is r6/objective's subject; here it reduced S02's harm in loss and gave up part of the gain elsewhere.

### 5. Does the recipe overfit? No: it needs more clips

Main model alone, loss per token on test clips of other recordings (195 clips), change against the untrained model, 95% over people and sentences. 5, 20 and 50
clips are part of each other; from 20 on they come from the same recordings of a person, so only the number changes (`eval/r6_subspace_curve.py compare`).

| clips, learning rate | all four | S02 | S03 | S04 | S06 |
|---|---|---|---|---|---|
| 5, 1e-4 (one seed) | +0.006 [-0.013, +0.032] | +0.042 | -0.004 | -0.003 | -0.016 |
| 20, 1e-4 (today) | -0.010 [-0.040, +0.022] | +0.035 | -0.040 | -0.014 | -0.024 |
| 20, 3e-5 | -0.009 [-0.018, -0.000] | +0.001 | -0.013 | -0.010 | -0.016 |
| 50, 1e-4 (today) | -0.038 [-0.087, +0.002] | +0.007 | -0.096 | -0.017 | -0.041 |
| 50, 3e-5 | -0.021 [-0.034, -0.008] | -0.011 | -0.034 | -0.014 | -0.023 |
| all, 1e-4 (today, one seed) | **-0.057 [-0.084, -0.033]** | -0.039 | -0.061 | -0.041 | -0.087 |
| all, 3e-5 (one seed) | -0.031 [-0.050, -0.016] | -0.027 | -0.026 | -0.017 | -0.056 |

"All" is 77, 53, 128 and 129 clips (40 more per person are held back).

- 50 clips against 20: -0.028 [-0.054, -0.006], better for all four. All against 50: -0.018 [-0.051, +0.025], **not settled**. S02, S04 and S06 gain (-0.046,
  -0.024, -0.046); S03, who has only three clips more than 50, loses 0.035. That is the scatter of single runs: one test sentence
  makes up a third of S03's gain at 50. S02, harmed by 5 and 20 clips, gains from 77.
- A third of the learning rate prevents S02's harm at 20 clips and gives up gain elsewhere: no difference at 20 (+0.001 [-0.024, +0.025]), worse with all
  clips (+0.025 [+0.010, +0.039]). Keep 1e-4.
- Halfway back to the original weights is worse with all clips (+0.016 [+0.002, +0.030]) and no different at 20 and 50.
- Later passes do not undo earlier ones: the loss after pass 5 is about that after pass 4. S02's harm at 20 clips is there after pass 2 or 3.
- Words point the same way without settling it: WER -1.0 [-2.5, +0.7] with 20 clips, -1.5 [-3.4, +0.4] with 50. Words were not read for 5 and all clips here;
  r6/cohort measured them with both models on five people nobody tuned on: -2.6 points [-4.6, -0.8] with all clips ([r6_cohort.md](r6_cohort.md)).
- Cost on one core: about 5 minutes for 20 clips, 12 for 50, 40 for 128.

### 6. One common start: worse

The start is the mean change of 12 pairs of runs on clips of mixed Lombard Grid people (CC BY 4.0): what the recipe learns from anybody. Training then goes on as today.
Same people, seeds and test clips; main model.

| | against | loss per token | S02 | S03 | S04 | S06 |
|---|---|---|---|---|---|---|
| the start alone, 0 clips | untrained | +0.069 [+0.049, +0.095] | +0.092 | +0.073 | +0.054 | +0.052 |
| half of the start, 0 clips | untrained | +0.017 [+0.009, +0.026] | +0.022 | +0.021 | +0.017 | +0.007 |
| start, then 5 clips | 5 clips | +0.036 [+0.018, +0.055] | +0.040 | +0.040 | +0.054 | +0.011 |
| start, then 20 clips | 20 clips | +0.022 [+0.012, +0.034] | +0.031 | +0.016 | +0.022 | +0.019 |

Worse for every person at every step; words after 20 clips -0.2 points [-1.1, +0.7], no difference. The likely reason, not tested apart: the common part holds the
corpus (51 words, one sentence pattern, one studio) more than anything about people.

**Not run, and why.** *Coefficients along learned directions, with or without freeing the rest:* section 1 shows the directions hold no more than chance.
*Reptile / FOMAML:* the code is there (`eval/r6_subspace_reptile.py`), but it would learn from the same corpus that made the common start harmful; it needs many
people speaking freely, under a licence that allows shipping, which we do not have. So a learned start is ruled out for this corpus, not in general. *The mean of the 54
personal models* instead of mixed runs: same corpus, same reason. *10 clips:* not measured. *S07:* not used, there was no winner to confirm.

**Variants tried on accuracy: 8** (three above in 4, their one-seed control, two versions of the check, the lower learning rate, the common start). Clip numbers are conditions, not variants. Settings were chosen on tuning speakers only. S07 has not been touched. Limits of 5 and 6: four people, so intervals over people are rough; one seed for 5 and all clips and for the start with 5; everybody
speaks aloud, nobody mouths silently.

**Data fault.** S03's crops showed an object in 3 of 20 recorded clips until 23 December, 14:20 UTC. S03 rows in the log above that line are affected; tables here use the repaired crops.

**List of clips.** All runs used list 6a090578e159. The present one, 3465f0f48d70, leaves out clips with personal content. Sections 5 and 6 are counted without the five test clips
concerned (this moved no value by more than 0.007); of a person's training clips 0 to 2 of 20, 1 to 7 of 50 and 1 to 23 of all were concerned and were not trained again, nor were sections 2 to 4. A rebuild today gives slightly different runs.

## Reproduce

    python eval/r6_subspace_prep.py lombard ; python eval/r6_subspace_train.py ; python eval/r6_subspace_spectrum.py ; python eval/r6_subspace_hyper.py   # 1
    python eval/cohort.py build S02 S03 S04 S06
    python eval/r6_subspace_two.py run ; python eval/r6_subspace_two.py report                                                                  # 2, 3
    python eval/r6_subspace_eval.py --help                                                                                                       # 4
    python eval/r6_subspace_curve.py run ; python eval/r6_subspace_curve.py compare                                                              # 5
    python eval/r6_subspace_dirs.py --prefix mix --out dirs_mix ; python eval/r6_subspace_curve.py run --start dirs_mix --tag _mix
    python eval/r6_subspace_curve.py compare --tag _mix                                                                                          # 6

## Proposed text for README and plan (not applied)

- README, personal training: "More clips help more than any setting we tried. On four people, 50 clips lowered the error measure (loss) further than 20; go on recording after the first 20 and train again."
- Plan, 2.3: "Learning across people from Lombard Grid: closed. Directions learned from 53 people hold 2.3% of a new person's change, as much as chance; a common start
  raises the loss for 4 of 4 people, before training and after 20 clips. Open again only with many people speaking freely under a licence that allows shipping."

## Design, as planned

- Per person two adapters trained with today's recipe on different clips (no shared sentence). What the two share, beyond
  what everybody shares, is the person; the rest is the run. Controls: the same recipe on clips of mixed people.
- Mean, directions and learned start (Reptile) come from Lombard Grid (54 people, CC BY 4.0), later from the cohort's
  background speakers. They are tested on people and free sentences that took no part.
- Trap: Lombard Grid has 51 words and one sentence pattern. A gain counts only on free sentences of other people.
- Controls for the comparison: today's recipe, today's recipe with a plain pull toward its start, a low-rank encoder adapter.

- Rights: directions that could ship come only from data that clearly allows it (Lombard Grid, CC BY 4.0). Directions from
  the cohort's background speakers are named `research_only_*`, kept apart and reported separately. CREMA-D is used only
  for testing. Whether anything trained on cohort faces ships is the user's decision.

## Prior work

| Work | Learned across speakers | Result | How we read it |
|---|---|---|---|
| Visual identity vectors (Interspeech 2019, 10.21437/Interspeech.2019-3237) | 10-number speaker space from 29 GRID speakers, fed to the network, no labels needed | GRID, 4 unseen speakers: 8.6 -> 7.3% WER | method and tables |
| Separable hidden-unit contributions (arXiv 2310.05058) | speaker encoder that generates scaling weights | GRID zero-shot 10.62 -> 9.59% WER | extracted numbers |
| Park et al. (arXiv 2609.28988), Korean, from an Auto-AVSR checkpoint | nothing: one adapter per person | CER -1.32 / -1.60 / -2.11 / -2.96 points at 4 / 7 / 14 / 29 minutes (6 people). Their stronger baseline freezes the front end; Hush trains it | paper body |
| MAML for speaker adaptation, audio (arXiv 1910.10605) | start and learning rates, 881 speakers | almost no gain over plain adaptation (12.5 vs 12.6% at 10 s) | method and tables |
| Bayesian adaptation, audio (arXiv 2012.07460) | prior from training speakers | hardly better than a generic prior (17.5 vs 17.6%) | extracted numbers |
| Hypernetwork for atypical speech, audio (arXiv 2406.04240) | features -> low-rank weights | combined median 16.2 -> 4.3% WER without the person's data; worse than own training for dysarthria | extracted numbers |

A low-dimensional speaker space for lip reading is therefore not new. In 11 searches we found no lip-reading work that takes
the directions from the weights of personal models, or that learns the start by meta-learning; that is not proof there is none.
