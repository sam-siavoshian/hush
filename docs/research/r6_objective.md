# Does training for what is measured get more out of 20 clips?

(Round 6, branch `r6/objective`.)

## In short

- **Today's recipe stays.** Nothing tried beat it. On four webcam speakers, three of whom the models read badly, 20 clips of it take word errors from
  50.3% to 34.4% (all words pooled), or from 56.9% to 39.4% (mean of the four people): -15.8 [-26.8, -4.6] pooled.
- The one alternative that looked better on easy speakers, going only halfway to the trained weights, **lost by a rule fixed in advance**:
  +3.4 points [+0.4, +6.6].
- How much personal training gives depends on the person: 0.7 points on people read with 13.5% errors, 26 points on two people at 58% and 86%.
- Contrastive training gave nothing on real speech (one seed). Word-error (MWER) training and training the two models as a team were only
  tried on Lombard Grid, without gain; on real speech they are untested.
- All of this is 20 *spoken* clips. Hush is used silently, with 40 to 160.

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

## Result on the webcam speakers

Three machines, one seed each; both others repeated 6 of our runs and gave the same error count on every clip (0 of 227 differ). 167 test clips.

| Words wrong, 3 seeds | Untrained | Today's recipe (full) | Halfway | Full -> halfway |
|---|---|---|---|---|
| W01 | 57.5% | **31.9%** | 37.7% | +5.8 [+2.6, +9.3] |
| W02 | 71.6% | **54.1%** | 58.5% | +4.4 [+0.5, +8.4] |
| W03 | 85.6% | **59.7%** | 65.1% | +5.4 [+1.0, +9.9] |
| W04 | 13.0% | 12.1% | **11.5%** | -0.6 [-1.6, +0.3] |
| **All words pooled** | 50.3% | **34.4%** | 37.8% | **+3.4 [+0.4, +6.6]** |
| Mean of the four people | 56.9% | **39.4%** | 43.2% | +3.8 [+0.8, +6.7] |
| Pooled, sure texts only (132 clips) | 48.3% | **31.8%** | 35.1% | +3.3 [+0.0, +6.9] |
| Test loss, attention / CTC | 1.413 / 2.930 | **1.096 / 2.318** | 1.144 / 2.411 | |

- **By the rule: full is better on these people.** The interval lies wholly above zero. On the sure texts alone its lower end is at zero.
- The interval for one person covers clips only. The rows "mean of the four people" were added afterwards; they were not part of the rule.
- Spread between seeds: 1.6 points per person (full).
- Full was read with 32-bit encoder weights, halfway from a 16-bit copy of them. Rounding alone changed 4 of 30 clips of W03 (59.6% -> 58.8%, one
  run tested): noise, not a tilt, and small against the difference.
- **The known tilt applies:** training and test clips share one recording. That flatters training as a whole and full over halfway, so this is
  the weaker of the two possible outcomes, as written in the rule. It is reason enough not to change the recipe, not proof that full is always best.
- **Pattern, seen afterwards:** halfway is a little better for people whom training hardly helps (W04; S02 and S04) and clearly worse where it
  helps much. The README's earlier test fits that too.
- **A 6-clip check** (as below, 6 test clips choose, the others judge, mean of people): always full 39.4%, choosing between untrained and full 39.6%,
  choosing between all three 40.2%. So today's held-out check costs almost nothing where training helps, and a choice with halfway in it is not
  worth having.

## Question

`hush.adapt` trains the front-end and the normalisation layers of each lip model on a user's 20 or more clips, to predict the next word piece.
What counts for the user is wrong words, after two models vote in a beam search with a language model. Does training for that get more out
of the same clips? And is there anything simple in today's recipe that costs accuracy?

## Set-up

- **Cohort speakers** S02 S03 S04 S06 (r6/cohort, list 407bc77eb6e0; NASA interviews, public domain in general): 20 training clips, 50 test
  clips from other recordings, spoken aloud. Settings were chosen here only. S07 was never read.
- **Lombard Grid** (Zenodo 3736465, CC BY 4.0): 6 people, only to check the code and its speed; its sentences follow one fixed grammar.
- Both models trained apart, as in the app; error with both voting. 8-bit decoder, one thread, beam 10, language-model weight 0.3. The same
  reading twice gave the same text (40 of 40).
- `eval/r6_objective_lib.py:fit` with default settings gives the same weights as `hush.adapt` (difference 0.0).
- Intervals: 95%, bootstrap over clips and speakers, seeds averaged per clip, always the same clips and seeds on both sides.

## Results on the cohort speakers

| | Words wrong | Change against today's recipe | Test loss, attention / CTC | Training, min* |
|---|---|---|---|---|
| Untrained | 13.5% | | 0.413 / 0.809 | |
| Today's recipe, 3 seeds | 12.7% | | 0.420 / 0.834 | 16 |
| **Halfway, 3 seeds** | **12.3%** | -0.4 [-1.3, +0.3] | 0.405 / 0.788 | 16 |
| Today's recipe, seed 0 | 12.5% | | 0.428 / 0.846 | 16 |
| Contrastive (truth against 8 beam sentences), seed 0 | 12.5% | 0.0 [-1.8, +1.5] | 0.434 / 0.877 | 23 |
| Today's recipe for 12 passes, seed 0 | 12.4% | -0.1 [-1.5, +1.4] | 0.427 / 0.852 | 38 |

*Both models, one thread, three or four jobs at once: not what a user sees.

- **Today's recipe gains little here:** untrained -> trained -0.7 [-1.9, +0.4]. Untrained -> halfway -1.2 [-2.3, -0.1].
- **Spread between seeds:** 0.8 points per speaker (standard deviation), as large as the gain. One seed says almost nothing on these speakers.
- **What happens inside** (mean of 4 speakers, 2 seeds): test loss 0.413 untrained, then 0.427, 0.426, 0.423, 0.420, 0.418 after passes 1 to 5,
  while the training clips' loss falls by about half. The harm is done in the first pass, so stopping early would be the wrong cure. A running
  average equals the last pass (0.419), because the learning rate is near zero by then. Three quarters of the way: 0.408, halfway: 0.405,
  mean of two seeds: 0.409 at twice the time.
- **Loss and words can disagree:** S02's test loss rises with every seed (0.515 -> 0.563), its word errors do not (145 -> 133, 136, 145).

### Suspect training clips

Three of S03's 20 clips showed a background object instead of the mouth for part of the sentence (found by `eval/r6_objective_crops.py`, since
repaired by r6/cohort); three of S02's and two of S03's come from recordings whose sound and picture may be apart. Today's recipe, 3 seeds, S02 and S03:
all 20 clips 15.3%; suspect ones removed 14.9%; as many ordinary ones removed 15.7%. Ordinary -> suspect removed: -0.8 [-2.3, +0.4], test loss the
same. Not decided, and it does not explain S02's rising loss.

S03 again with r6/cohort's repaired crops (list 098fac2bd890), today's recipe, seeds 0/1/2: 11.5 / 12.0 / 11.3%, against 11.6 / 11.5 / 11.6% with the
faulty ones. Halfway on the repaired crops: 11.4% against 11.6% for full, -0.2 [-1.5, +1.2]. Three faulty clips of 20 made no visible difference to today's recipe.

### Can a few held-back clips choose?

From the 12 trained models, no new decoding (`eval/r6_objective_check.py`): 6 test clips choose, the others judge.

| | Words wrong | Worse than untrained |
|---|---|---|
| Untrained | 13.3% | |
| Always full | 12.6% | 23% |
| Always halfway | 12.2% | 9% |
| 6 clips choose untrained, full or halfway | 12.6% | 14% |
| 6 clips choose untrained or full | 12.9% | 17% |
| Perfect choice | 11.9% | 0% |

20 clips choose hardly better (12.6%). This favours "always halfway", which was picked on these same runs.

## Lombard Grid (code check, 20 clips)

72.3% -> 32.3% with today's recipe (6 people, 2 seeds). Against today's recipe (33.3%; 4 people, one seed): word-error training (MWER, lists made
once) -0.1 [-2.7, +2.7]; both models trained together -0.5 [-5.3, +4.3]; contrastive -3.0 [-6.1, +0.1]. The contrastive gain did not carry over
to the cohort speakers.

## An earlier test that points the other way

README.md reports halfway and three-quarter blends on 3 people with 31 clips of 6 sentences: 18.7% untrained, 14.3% full, 15.6% halfway, 15.9% three
quarters. There training gained 4.4 points, here 0.7. That fits "hold back when training gains little", but two data sets do not show it.

## Not tested on real speech

Word-error training, training the models as a team, refreshing the lists during training, training only some layers, other CTC shares, which training
clips help or hurt one by one, and which prompts to record next. The code for them exists (`eval/r6_objective_run.py`, `eval/r6_objective_select.py`). They are open, not refuted.

## How to reproduce

    bash eval/remote_setup.sh
    python eval/cohort.py build tune                                        # eval/cohort.py and its list from r6/cohort, f72c868 for the old crops
    bash eval/r6_objective_queue.sh --corpus cohort --spk S02,S03,S04,S06 --variants none,base --seeds 0,1,2 --n 20
    bash eval/r6_objective_queue.sh --corpus cohort --spk S02,S03,S04,S06 --variants blend50 --seeds 0,1,2 --n 20
    python eval/r6_objective_report.py --spk S02,S03,S04,S06 --a base --b blend50
    bash eval/r6_objective_webcam.sh SEED COMMIT                            # webcam speakers, one seed

All numbers: `eval/r6_objective_results.log`.
