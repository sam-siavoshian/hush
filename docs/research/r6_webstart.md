# Does personal training end lower when it starts from webcam-trained weights?

(Round 6, branch `r6/objective`. Plan, written before anybody was read with the webcam-trained weights in this study.)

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
