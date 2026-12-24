# Does personal training end lower when it starts from webcam-trained weights?

(Round 6, branch `r6/objective`. Plan, written before anybody was read with the webcam-trained weights in this study.)

## Result (2026-12-24, read once)

**Not decided by the rule, and close to nothing: a trained user ends at 34.3% instead of 34.4% of words wrong, -0.2 points [-1.7, +1.3].** The webcam weights help somebody who does not train
Hush; 20 clips of one's own bring at least as much and leave no visible gain from the webcam weights.

| Words wrong, 167 clips, 4 people | W01 | W02 | W03 | W04 | All words | Mean of people |
|---|---|---|---|---|---|---|
| A today's weights, untrained | 57.5 | 71.6 | 85.6 | 13.0 | 50.3 | 56.9 |
| C webcam weights, untrained | 55.4 | 60.3 | 66.1 | 13.1 | 44.4 | 48.7 |
| B today's weights + personal training (3 seeds) | 31.9 | 54.1 | 59.7 | 12.1 | 34.4 | 39.4 |
| D webcam weights + personal training (3 seeds) | 33.0 | 52.6 | 59.4 | 11.6 | 34.3 | 39.2 |

| Change | All clips | Sure texts only (132 clips) |
|---|---|---|
| **B -> D, the main number** | **-0.2 [-1.7, +1.3]** | +0.2 [-1.5, +1.7] |
| A -> C, without personal training | -5.9 [-15.3, -0.7] | -5.8 [-16.8, -0.4] |
| C -> D, personal training on webcam weights | -10.1 [-19.6, -2.3] | -10.5 [-21.5, -1.2] |

- By seed, B -> D is -1.1, +0.2 and +0.4 points. Three people end 0.3 to 1.5 points lower, one 1.1 higher. Test loss 1.096/2.318 -> 1.076/2.309 (attention/CTC), hardly lower.
- The interval is narrower than I expected. On these four people it leaves room for a gain of up to 1.7 points and a loss of up to 1.3. With four people it says little about others.
- Of the 5.9 points gained without personal training, 0.2 are left after it. Only described, as planned.
- The known tilt (same event as the training talks) works in favour of C and D, so for a user's own camera the gain may be smaller still.
- For the app: a possible better start for people who have not trained yet; no reason here to change what happens after personal training. The gain of C comes almost wholly from W02 and W03;
  W01 gains 2.1 points and W04 nothing.
- Checks: the untrained and the trained machine check on W03 give the same errors here and there in all 30 clips; the file holds no texts; one comparison, no variants, one version of the
  weights. On r6/opentrain's machine two copies ran at once for eight minutes and one worker was repeated; the times in the file are not usable, the readings are not touched by it.
- Data: `eval/r6_objective_webstart_s012.json`, commit 950555d on r6/opentrain. Again: unpack it with `eval/r6_objective_webcam.py unpack`, then `eval/r6_objective_report.py --corpus cohort
  --spk W01,W02,W03,W04 --a base --b s_base` (and `--same`).

## Question

`r6/opentrain` trains part of both lip models on open webcam talks. A user who trains Hush on their own clips may not need that: the 20 clips may
teach the same thing. So the useful question is not whether the new weights read better before personal training, but whether a trained
user ends lower.

## Plan, fixed in advance

- **People:** W01 to W04 (r6/cohort 45e853f, list a1bca289bb42): 20 recorded clips, 167 test clips.
- **Start weights:** the version that r6/opentrain itself calls final, named here by commit and sha256 before any reading. One version only. If
  another one follows later, it is a new comparison and is reported as such.
- **If no version passes r6/opentrain's own rule** (added 2026-12-23 20:07 UTC, decided by the coordinator, still before any reading): the comparison is run
  once, on the frozen version with the lowest webcam error on r6/opentrain's *own* held-out clips and new clear set, not chosen by the look at the
  benchmark's dev part. It is then labelled **exploratory**: it can justify further work, not a change of the app. Reason: a user always sits
  at a webcam, so a small loss on studio video matters less to a trained user than this question.
- **No overlap:** none of the four talks, and no other talk by the four speakers, may be in the training clips (by talk, by named speaker, and by
  face). If one is found, that person is left out of the main number, before reading.
  By face, r6/opentrain leaves out every training person above 0.45 similarity to any face in the four talks (its general limit is 0.50; known repeats score
  0.70 or more, and 1 in 100 pairs of different people reaches 0.42). The closest people left in the final set are recorded here before the run.
- **Four arms:** (A) today's weights, untrained; (B) today's weights + personal training; (C) webcam weights, untrained; (D) webcam weights +
  personal training. A and B are finished runs of `r6_objective.md` and are not repeated, except as a machine check. C and D are new.
- Personal training is today's recipe in every detail (`hush.adapt` defaults: front-end and normalisation layers, 5 passes, 1e-4). Seeds 0, 1, 2, paired
  between B and D (same order of clips, same augmentation).
- **Reading:** both models voting, 8-bit decoder, one thread, beam 20, language-model weight 0.15. All test clips, and sure texts only.
- **Main number:** B -> D, change in word errors pooled over words, 95% bootstrap over clips and people, seeds averaged per clip. Mean of people, every
  person alone and the test loss are given next to it.
  - Wholly below zero: webcam-trained weights help a trained user on these people.
  - Wholly above zero: they hurt one.
  - Otherwise: not decided. B -> halfway had an interval about 6 points wide, so a true gain under about 3 points will probably end here.
- **Second number, only described:** how much of the gain without personal training is left after it, (B -> D) against (A -> C).
- **What it cannot show:** W04 is the only person read well already. Harm to such people (r6/opentrain saw +1.2 points on studio clips, not
  proven) cannot be excluded by one person.
- **Known tilt:** the webcam weights learned from the same event (FOSDEM 2021: same kind of calls and video files) as W01 to W04. That flatters C
  and D against a user's own camera. Training and test clips of a person come from one recording, which flatters B and D alike.

## The version, recorded before anybody was read (2026-12-24 05:23 UTC)

- r6/opentrain's **final** version *c25*: frozen at 5883d0f, code 3893ded, packed file sha256 3b6cd80828c8a27b5b770a5d71ecc902c6e643e0aa1854f014020150054bf51f (2,119,245 bytes), 506,112
  numbers a model, 75% of the way from the published to the trained weights. It passed r6/opentrain's own rule on the benchmark's dev part, so this comparison is the main one, not the
  exploratory fallback.
- **Closest face similarity** of anybody left in its training clips: W01 0.44, W02 0.40, W03 0.45, W04 0.44 (limit 0.45; known repeats 0.70 or more; checked on a limited number of
  pictures).
- It is run on r6/opentrain's machine with `eval/r6_objective_webstart.sh` of commit 285b5f6, seeds 0, 1, 2, after that session has read its own two final sets.
