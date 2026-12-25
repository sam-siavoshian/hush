# Trained to expect a person's own numbers: does that help Hush's main model at a webcam?

*Code, tests and the log named here are on the branch `r6/opentrain`. The attack before training: [r8_scout_norm.md](r8_scout_norm.md).*

**Result (25 December 2026): no.** Trained and read with the numbers of five other clips of the person, Hush's main model gets 57.9% of the words wrong; the same training without them 56.8%: **+1.05 points (-0.16 to +2.27)**, 54 webcam people, three seeds.
A gain of 1 point or more is outside the interval. Details under *Result*; everything above it there is the plan as it stood before.

Plan, pushed before any training or reading of this study. What is already known here: only how many clips and people there are. Code: `eval/r8_norm.py`, `eval/r6_opentrain_train.py --own`, tests `tests/test_r8_norm.py`.

## Question

In a small world (Lombard Grid, `r7_opponents.md`) a reader *trained* on features normalised with each person's own mean and spread read new people 1.9 points better (0.4 to 3.5) from five clips without text.
Does the same help Hush's main model on webcam video? The clips need no text, so the app could collect them by itself.

**A warning from the same small world.** On its tuning people most of that gain was there with *no* clip of the person: words wrong 9.5% (plain reader), 8.1% (trained so, no clip), 8.0% (trained so, five clips). In a second table 9.8, 9.0 and 7.7%.
So "trained so" and "the person's clips" are two things, and this study reads them apart.

## What is done

**Place, one.** Between the picture front end (512 numbers a frame) and the encoder's input projection. The front end is never trained in the c25 recipe, so the numbers can be worked out once, and the first thing after them, the projection, is trained and can use them.
z = (f - m) / s x S + M. m and s: mean and spread over all frames of the person's clips. M and S: the same for the training people, each counted once. Without a clip of the person m = M and s = S, and nothing changes; so the published weights still get numbers of the size they know.
A number that hardly moves in the few clips is stretched ten times at most.

**Clips.** Five of the person give m and s, never the clip being trained on or scored. In training they are drawn anew each time; training mirrors half of the clips, and then the five are taken mirrored too. In reading they are fixed by a hash. Described only: 1 and 20 (or as many as there are).

**A person** is a group of clips of one recording whose faces are alike. So the five come from the same recording, camera and hour: *person and session cannot be told apart here.* In the small world neither. A gain means "this person at this camera today", which is also what the app would have.

**Trainings.** The c25 recipe for the main model: input projection and normalisation layers, rate 3e-4, 2,400 clip passes, a quarter clear clips, running average, read at 75% of the way. Both arms get the same clips in the same order with the same changes to the pictures and the same dropout; the only difference is z.
Clips of people with fewer than two other clips are left out of both (2,498 of 2,563 webcam clips and 741 of 870 clear ones stay). So the comparison is between these two arms, not with c25.

**Read** by the main model alone as in the app: 8-bit decoder, beam 20, language model 0.15.

**People.** Outside training, used for tuning before: 54 webcam people with at least 6 clips, at most 8 of each by hash: 423 clips, 6,255 words (list a36a88d4e555); r6/memory's people are not in it. Clear video: 25 people, 150 clips, 2,596 words (7566c6e4c65b).
The published weights, c25 and its recipe were chosen partly on these webcam people. That favours neither arm.

**Not read:** the report and sealed parts of the open benchmark, WildVSR, W05 to W12, r6/memory's 15 people. Nothing of `eval/openbench/reserved.txt` and no test-only event is in the training; the lists are those of c25.

## Order, with a gate

1. **Short pair**, 240 passes each (a tenth), full rate after 15 steps instead of 60, seed 0. A check for breakage: *closed* only if the arm trained and read with own numbers has more than 3 points more words wrong and the whole 95% interval over people is above zero.
2. **Full pair, seeds 0, 1 and 2** (six trainings), each clip averaged over seeds. All are trained before anything is counted. The *plain* seeds are read first and their spread is printed: if two arms of three seeds would differ by more than 6 points a person from the seeds alone,
   seeds 3 and 4 are added to both arms before the other arm is read.
3. **Only if MAIN lies wholly below zero: a third arm, "self"**, trained and read with *each clip's own* mean and spread; same seeds, clips and order. In training the numbers come from the clip as it is seen, after the change of light, without blanked frames (nor the 2 beside them).
   The same person, camera and light, and nothing to collect: if it does as well, five clips are an unnecessary feature.

## Numbers and rule

Difference of the people's own error rates, each person counting once, 95% interval over people (10,000 draws), a sign-flip test beside it.

- **MAIN:** trained and read with own five, against trained and read without.
- **Stranger, hides exactly the claim:** the same trained weights with the numbers of five clips of *one other person*. An easy control: these weights were taught to expect a turned input, so a stranger's numbers may do harm. It can never carry a yes alone. "No clip of the person" has the same flaw and is only described.
- **Self:** the third arm, the real rival.

| Verdict | When |
|---|---|
| **training this way helps, and it is the five clips** | MAIN wholly below zero, clear video within its limit, own five wholly below *self* and wholly below a stranger's numbers |
| **normalising helps, no clips needed** | MAIN wholly below zero, clear video within its limit, *self* wholly below "without", and a lead of own five over *self* of 1 point or more is outside the interval |
| training this way helps, source not shown | MAIN wholly below zero, clear video within its limit, neither of the two |
| better on webcams, worse on clear video | MAIN wholly below zero, clear video worse by more than 2 points (point value; its interval is printed) |
| **no** | MAIN not wholly below zero, and a gain of 1 point or more is outside its interval |
| **not shown** | everything else |

**What the rule can see**, on invented scores (54 people, three seeds, two arms differing by about 4.6 points a person; 100 draws each):

| True gain: own five / self / stranger | the five clips | no clips needed | helps, source not shown | no | not shown |
|---|---|---|---|---|---|
| 0 / 0 / 0 | 1 | 0 | 2 | 35 | 62 |
| 1 / 0 / 0 | 20 | 0 | 26 | 5 | 49 |
| 2 / 0 / 0 | 83 | 0 | 9 | 0 | 8 |
| 2 / 2 / 0 | 2 | 25 | 65 | 0 | 8 |
| 4 / 0 / 0 | 100 | 0 | 0 | 0 | 0 |
| 4 / 2 / 0 | 85 | 1 | 14 | 0 | 0 |
| 4 / 4 / 0 | 1 | 32 | 67 | 0 | 0 |
| 4 / 0 / 4 | 1 | 0 | 99 | 0 | 0 |

So a gain of 1 point would mostly be missed, and where the clip itself does as well, the rule says so in only a third of the draws, else "source not shown". The noise is a guess: in old readings two single trainings differed by 5 to 12 points a person on half the words. At 9 or 12, r6/scout works out,
a true 2 points would be found in 68 or 44 of 100. So the 83 in the table holds only if two arms differ by about 4 points a person after three seeds; if by clearly more, 2 points are often missed too.

**Described, deciding nothing:** no clip of the person with the trained weights; own numbers only at reading time (as round 3 tried on features, without gain); 1 and 20 clips; the five clips farthest away in the recording; each seed; loss.

**Variants:** one place, one formula, one recipe. Trained arms: without, own five, and self if it comes to that: 3.

*To save time, fixed while the short pair was being read and before any number was seen:* the described ways of reading are read for seed 0 only and not on clear video. What decides is read for every seed.

## Attacked before training

By r6/scout (`docs/research/r8_scout_norm.md` on its branch, 7b1192b). Its three needed changes are taken: the gate, the *self* arm in place of one trained on strangers' numbers, and the verdict table, in which "yes" no longer rests on easy controls.
The coordinator asked that the gate stop only at more than 3 points; r6/scout, only at an interval wholly above zero. Both must hold.

- *Does the change of light in training spoil the match?* Measured on 120 training clips: light and crop move a clip's mean by 0.22 of the spread of means between people (middle of the 512 numbers; 0.32 for nine in ten). Under the half that would have needed a correction.
- One clip's own mean lies 0.51 of that spread away from the mean of five others of the same person. So a single clip's numbers are noisy: *self* starts with a handicap, and five clips have something to offer.
- Not taken: a stranger filmed alike. The stranger decides less now.
- *Published:* taking off each speaker's mean is an old step in lip reading (Almajai and others, 2016). Nothing here is a first. Speaker against single clip for a finished end-to-end reader: r6/scout found no table in four short searches.
- *Its guess:* a gain between 0 and 1.5 points, most likely "not shown".
- The limit on clear video was set from 1 to 2 points while the rule was tested on invented scores, before any reading, because 25 people cannot carry a limit of 1.

## If MAIN is a gain

It would be a result on people used for tuning. A final look needs unread people with at least six clips each: the 313 FOSDEM talks of r6/openbench's second list (its commit 85f559d; checked for leaks, never downloaded here, read by nobody as far as I know). About 60 of them would do. The arm that won would be read. They are asked for before, not taken.
The same event as the training, so a second set from elsewhere would still be missing.

## Time, measured before any training that counts (fa3a975 was pushed first)

- The numbers of all 4,390 clips, both ways round: 18 minutes, once.
- 43 passes of each arm: about 0.55 s a pass on 4 cores, the same for both, plus 10 s to start. So the short pair takes about 5 minutes and its reading (573 clips, one way for each arm) by estimate 5 to 10. The full pair with three seeds: about 2.5 hours, and its reading in five ways by estimate 1.5.
- Checked: both arms get equal pictures and texts; "no clip of the person" is exactly the published path; stored numbers equal fresh ones to 0.003; the encoder fed from outside gives the same output to the last digit.
- These 43 passes printed a loss on their own *training* clips (1.45 without, 1.50 with own numbers), over ten or so batches at the start of the learning rate. It was not looked for and decides nothing. No person outside training was read.

## Result

Read once by the rule above, 25 December, 15:49 to 16:41 UTC. All lines: `eval/r8_norm_results.log`. Points of words wrong, each person counting once, 95% over people.

| | Without | With | Change |
|---|---|---|---|
| **MAIN: trained and read with own five** | 56.8% | 57.9% | **+1.05 (-0.16 to +2.27)**, sign-flip p 0.10 |
| the same, loss per word piece | 1.310 | 1.345 | +0.034 (+0.019 to +0.051) |
| clear video | 24.7% | 25.9% | +1.2 (-0.1 to +2.5) |
| seeds 0, 1, 2 | | | +1.0, +1.8, +0.3 |

**Verdict: no.** All three seeds point to slight harm, and the loss is clearly worse. The third arm was to be trained only after a gain, so it was not. No unread person was used.

Described, with the weights trained on own numbers:

| | Change |
|---|---|
| own five against a stranger's five | -3.5 (-5.1 to -1.9) |
| own five against no clip of the person (seed 0) | +0.1 (-1.3 to +1.6) |
| 1 clip, 20 clips, the five farthest away, against five (seed 0) | +0.1, -0.2, +0.1, all within 1.3 |
| weights trained *without*, own five only at reading time (seed 0) | +1.3 (-0.1 to +2.8), as in round 3 no gain |

- **The control did what r6/scout foretold.** Own numbers beat a stranger's by 3.5 points, wholly below zero, although there is no gain at all: wrong numbers do harm. With the first version of the rule that line would have looked like support.
- **The person's numbers bring nothing that no numbers at all would not.** How many clips and from where makes no difference either.
- *Why not, when it helped in the small world?* Not tested, so only a guess: there a small reader was trained from the start on such features with 51 words; here a finished model already copes with many people, and only its projection and normalisation layers were trained, for 25 minutes. The mean of a face's features may
  also say something useful (light, angle, how far the mouth opens) that is thrown away.

**How sure.** The spread between seeds was as hoped (4.4 points a person between two single trainings), so half the interval is 1.2 points and a gain of 2 would have been seen. It holds for this place, this formula, this recipe and FOSDEM webcams; not for a model trained from the start this way, and not for silent mouthing.
Trained arms: 2. Ways of reading: 6 for one, 2 for the other. One place, one formula.
