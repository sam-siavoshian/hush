# Trained to expect a person's own numbers: does that help Hush's main model at a webcam?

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

1. **Short pair**, 240 passes each (a tenth), full rate after 15 steps instead of 60, seed 0. A check for breakage: *open* unless the arm trained and read with own numbers has more than 3 points more words wrong (mean over people). Then stop and report.
   (Changed at the coordinator's word before anything was trained or read. It first asked for a lead in words and loss; but the arm with own numbers meets a changed input and has little time to get used to it, so chance could have closed it.)
2. **Full pair, seeds 0, 1 and 2** (six trainings), each clip averaged over seeds. All three seeds are run before anything is counted.
3. **Only if the rule says yes: a third arm**, trained with a *stranger's* numbers and read without. Such training shakes the features about without telling anything of the person. If it does as well, the gain is the shaking.

## Numbers and rule

Difference of the people's own error rates, each person counting once, 95% interval over people (10,000 draws), a sign-flip test beside it.

- **MAIN:** trained and read with own five, against trained and read without.
- **CONTROL, hides exactly the claim:** the same trained weights, with the numbers of five clips of *one other person*.

| Verdict | When |
|---|---|
| **yes** | MAIN and own minus stranger both wholly below zero, and clear video not worse by more than 2 points |
| better, but not shown to be the person | MAIN wholly below zero, own minus stranger not |
| better on webcams, worse on clear video | MAIN wholly below zero, clear video worse by more than 2 points |
| **no** | MAIN not below zero, and a gain of 1 point or more is outside its interval |
| **not shown** | everything else |

The control is an easy one: a stranger's numbers may do active harm, so that anything beats them. Therefore a "yes" may be worded "the person's clips help" only if, with the same weights, own five also beat *no clip of the person* with the whole interval. Otherwise the wording is "training this way helps".

**What the rule can see**, on invented scores (54 people, three seeds, noise of a person of about 4.6 points; 100 draws each). The noise is a guess: in old readings, one seed and half the words, two trainings differ by 5 to 12 points a person.

| True gain | yes | better, not the person | no | not shown |
|---|---|---|---|---|
| none | 3 | 3 | 45 | 49 |
| 1 point | 23 | 13 | 0 | 63 |
| 2 points | 91 | 2 | 0 | 5 |
| 3 points | 98 | 0 | 0 | 0 |
| 5, a stranger's numbers give the same | 4 | 94 | 0 | 0 |

(What is missing to 100 is "worse on clear video".) Half an interval would be about 1.1 points. A gain of 1 point would most likely be missed.

**Described, deciding nothing:** no clip of the person with the trained weights; a stranger's numbers against no training; own numbers only at reading time (as round 3 tried on features, without gain); 1 and 20 clips; each seed; loss.

**Variants:** one place, one formula, one recipe. Trained arms: without, with own, and the stranger's arm if it comes to that: 3. The limit on clear video was set from 1 to 2 points while testing the rule on invented scores, because 25 people cannot carry a limit of 1.

## If the answer is yes

It would be a result on people used for tuning. A final look needs unread people with at least six clips each: the 313 FOSDEM talks of r6/openbench's second list (its commit 85f559d; checked for leaks, never downloaded here, read by nobody as far as I know). About 60 of them would do. They are asked for before, not taken.
The same event as the training, so a second set from elsewhere would still be missing.

## Time, measured before any training that counts (fa3a975 was pushed first)

- The numbers of all 4,390 clips, both ways round: 18 minutes, once.
- 43 passes of each arm: about 0.55 s a pass on 4 cores, the same for both, plus 10 s to start. So the short pair takes about 5 minutes and its reading (573 clips, one way for each arm) by estimate 5 to 10. The full pair with three seeds: about 2.5 hours, and its reading in five ways by estimate 1.5.
- Checked: both arms get equal pictures and texts; "no clip of the person" is exactly the published path; stored numbers equal fresh ones to 0.003; the encoder fed from outside gives the same output to the last digit.
- These 43 passes printed a loss on their own *training* clips (1.45 without, 1.50 with own numbers), over ten or so batches at the start of the learning rate. It was not looked for and decides nothing. No person outside training was read.
