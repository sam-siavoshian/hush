# Round 7, T2: the strongest discriminative readers we can build

*Code, tests, logs and the values per recording named here are on the branch `r6/subspace` (`r6/silent` for test b on pixels). The other side: [r7_generative.md](r7_generative.md).*

*Times in this plan* were first written by hand and lay up to eight minutes off, mostly ahead (the freeze said 01:25). On 25 December each was replaced by its commit and that commit's time; nothing else in the text was changed. Times marked † (and the 07:40:43 one) are older than 2058f74, 24 December, 09:31:44 UTC,
in which this branch was replaced by a clean copy in one commit. Their commits are only on the machine of this session, so GitHub alone proves no more than "before 09:31:44". The order holds with the exact times: first result file of a 04:53:25, of b 08:48:48, of c 12:41:08 (dates of the files here).
A comment in the frozen `eval/r7_opponents_run.py` still says 05:35 for 05:30:14; frozen code is left alone.

## Result (25 December, both sides read once and pushed before either was opened)

**The generative reader wins neither b nor c, on neither kind of features.** Two programs, written apart, give the same averages in every cell compared and the same outcome. This one: `eval/r7_compare.py`, run on d92421d and 6c57802
before r6/objective's report (be0ab7b) was opened. All variants and readings: `eval/r7_opponents_results.log`. Ten test people; points, [95% interval over people and sentences], sign-flip p; differences are generative minus ours.

**a. Words wrong, a new person without any recording**

| | Our reader | Our HMM | Generative | Generative minus our reader |
|---|---|---|---|---|
| Front end | 10.9% | 18.6% | 27.7% | +16.8 [+11.0, +22.9] |
| Pixels | 25.3% | 41.8% | 60.7% | +35.4 [+27.9, +42.5] |

(On the recordings of c, plain reading. The separate reading for a, all recordings kept for testing: 11.0% [7.4, 15.0] and 25.1% [15.5, 36.5].)

**b. The planted rule at 90%, preposition where the rule is broken.** Ours is the reader named beforehand: whole sentence in view, trained with the prior.

| | Rise, generative | Rise, ours (R) | D | Plain error, generative / ours | Difference | Outcome |
|---|---|---|---|---|---|---|
| Front end | +0.1 [-1.8, +2.0] | +3.6 [+0.3, +6.7] | -3.4 [-7.3, +0.6] p 0.090 | 27.2 / 21.6% | +5.6 [-0.2, +12.4] | not shown |
| Pixels | -0.7 [-3.1, +1.6] | +4.2 [+1.0, +7.3] | -4.9 [-8.6, -0.9] p 0.012 | 57.0 / 42.2% | +14.8 [+7.6, +22.4] | falls less, from a lower height: does not count |

- Point 2, use, is lost clearly: against our best of all, the short view, +10.0 [+4.1, +16.3] and +20.2 [+12.6, +28.1].
- The one place where the two computations differ: r6/objective draws people only and finds D on the front end just below zero (upper end -0.1); drawing sentences too, it is not (+0.6). The difference is a matter of how the interval is drawn. "It takes up less of the rule" is shown on pixels and
  only suggested on the front end. The outcome is the same either way.

**c. Words wrong with recordings of the new person** (method per cell named beforehand)

| | Front end: reader / HMM / generative | Pixels: reader / HMM / generative |
|---|---|---|
| none | 10.9 / 18.6 / 27.7% | 25.3 / 41.8 / 60.7% |
| 5 with text | 9.4 / 13.3 / 17.7% | 21.7 / 37.6 / 50.3% |
| 50 without text | 8.8 / 11.4 / 17.8% | 22.5 / 37.1 / 49.3% |

- Theirs is higher in all 40 comparisons (10 cells, two opponents, two kinds of features). It gains more than our reader (front end, 5 with text: 8.5 [3.3, 14.5] points more), but from a much worse start, and ends behind what our reader does with no recording at all.

**What our own readers show on the test people.** None of this is part of the verdict.

*Named beforehand* (reader, setting and method frozen in b5f30c3; our reader with three seeds, the HMM has none). Many looks, no correction for their number:

- Under the planted rule at 90%, rise on the preposition: whole view, trained with the prior +3.6 [+0.3, +6.7], pixels +4.2 [+1.0, +7.3]; short view (7 frames) -1.1 [-3.4, +1.1], pixels +1.7 [-1.5, +4.7]. Plain errors 21.6 and 17.2%, pixels 42.2 and 36.8%.
- A new person, change against no recording, our reader, front end. Without text (features normalised by the person's own mean and spread, reader trained on such features): 5 recordings -1.9 [-3.5, -0.4], 50 recordings -2.1 [-3.6, -0.7].
  With text: 10 sentences -2.9 [-5.3, -0.8], 5 -1.5 [-3.5, +0.1], 2 -0.8 [-2.5, +0.7], 1 +1.0 [-0.5, +2.7].
  On pixels another method had been named, not normalisation: 5 silent recordings -0.8 [-2.6, +1.0], 50 -2.8 [-4.5, -1.4] (weights adjusted without text by information maximisation); with text 10 sentences -5.8 [-10.6, -1.9].
- The HMM with its transform per person, change against no recording: front end 5 without text -4.1 [-8.1, -0.4], 50 without -7.2 [-11.6, -3.2], 5 with text -5.3 [-9.6, -1.3]; pixels 5 without text -2.6 [-5.0, -0.3], 50 without -4.7 [-9.4, +0.6], 5 with text -4.2 [-8.2, -0.1].

*Only described* (read in the same single reading, but not named for any claim; seed 0 alone, four rules):

- The plain reader with the whole view falls for the rule: +12.5 [+8.1, +17.2], pixels +13.0 [+7.6, +18.1]; at 100% +24.9 [+19.4, +30.5] and +19.6 [+13.0, +25.9]. The plain short view does not: -0.6 [-3.2, +1.7], pixels -0.2 [-3.9, +3.1]; at 100% +0.0 and +0.8.
  So the shortcut is real and has a cheap cure, and a generative model is not needed for it. The other five words cost next to nothing more: 17.9 against 16.9%, pixels 33.5 against 37.4%. Real sentences may need a longer view than this corpus does; not tested.
- The HMM under the rule at 90%: +2.2 [-0.7, +4.9], pixels +1.6 [-2.3, +5.3]; its states cannot see the command. Plain errors 25.8 and 51.8%.

**What limits this**

- *Size is not equal.* Our named readers have 554,000 (whole view) and 482,000 trained numbers, the generative one 101,000; the plan had expected 200,000 to 500,000 for it. On tuning people our reader with 318,000 was as good (9.6 against 9.5% words wrong), so size hardly explains a gap of 17 points, but a reader of 100,000 was not tried. The HMM has 317,000.
- Ten people, one corpus, a clean studio, 51 words. A new person cannot be told from a new recording session. This generative reader loses; that is not a proof about all of them.
- Test b on pixels: our planted readers were trained and read on a second machine; the HMM's on the first.

**Variants.** Main reader: 19 trained on the front end, 4 on pixels (steps on the pixel numbers), plus 2 seeds each for the chosen one. Test b: 104 trainings on each kind of features, and two more widths of the short view on the front end. HMM: 40 readings on each kind.
New person: 54 settings of the reader on the front end, 30 repeated on pixels, 61 of the HMM on each.
**Not done:** the second planted rule (letters; 8 of 72 trainings when the main question was settled, stopped, not read) and the reader with its own eyes. Two errors of ours were corrected before anything was named, one more in the rehearsal; none touched a test number.

## The plan and its history

Plan, written on 2026-12-24 before any model of this part was trained. The question and the three tests: [r7_explain.md](r7_explain.md). The other side, a generative reader, is
built by another session; its results are not looked at until the ones here are frozen.

**Aim.** If the generative reader wins, it must be because these could not stop it.

## Shared ground

- `eval/r7_grid.py`, split c9b0030aecbb: 34 training, 10 tuning, 10 test people of Lombard Grid (CC BY 4.0). Features: frozen front end of the main lip model, 512 numbers a frame, or
  64 after whitening. The front end was trained by reading speech, for both sides alike.
- Six-word sentences, 4 x 4 x 4 x 25 x 10 x 4. Every reader gives log p for all 64,000 sentences by exact sums over alignments; the best one is the answer. Test prior: uniform.
- Main comparison: about as many trained numbers as the generative reader (it expects 0.2 to 0.5 million), person vectors not counted. Larger readers, up to 2 million, are reported beside it.
- Main number: words wrong of six, mean over people, 95% interval over people and sentences; three seeds.

## a. Matched

CTC over the 51 words or over phones. Choices, made on tuning people only, by loss first and words wrong second:

| Step | Variants |
|---|---|
| network | convolutions over time, two-way GRU, small Conformer: 3 |
| input and units | 64 or 512 numbers; words or phones: 4 |
| size and dropout | 3 x 2 = 6 |
| masking of time and features, change of speed, noise | 4 |
| training goal | CTC; the same score normalised over all 64,000 sentences (what a discriminative reader ought to maximise): 2 |

At most **19** variants, one seed each; the best is trained with three seeds.

**What was changed on 24 December, 05:30:14 UTC†, after six variants had been read on tuning people:**

- *Words wrong decide, not the loss.* By loss the search took the GRU over words (20.2% wrong) before the GRU over phones (13.7%), because a CTC reader is far too sure of itself. Words wrong is the number that counts.
- *New order:* the training goal comes third, then the network again under that goal, then size and dropout, changes to the input, and 30 or 60 passes. Still 19 variants; three runs of the old order were stopped unread.
- *A natural link in the corpus* (r6/activity): the first word tells 0.33 bits about the letter (0.361 against 0.032 by chance on our training people; no other two words are linked, so both planted rules are clean).
  A reader that sees the whole sentence can use it, one with a uniform grammar cannot. Treatment: p(letter | first word) is counted on the training people. With the goal "all sentences" it stands inside the training, so the reader is not
  rewarded for it. Everybody is read twice, with uniform words (this counts) and with that prior; a reader trained by plain CTC also with it divided out. The letter is always shown apart from the other five words.

## b. Planted shortcut (`eval/r7_shortcut.py`)

Changed on 24 December, 04:03:48 UTC†, after r6/objective's proposal and before any training: its stronger one-to-one rule is the main test, the letter pairs come second.

**Main rule.** The command (1st word) decides the preposition (3rd word), one to one, in a share of the training sentences: **90% and 50% count**, 100% is shown beside them. (A rule that never fails cannot be told
from the truth by any reader that sees the whole sentence: the sceptic's toy, r6/scout 6e42c3c. Accepted before any result.) Control: as many sentences drawn at random. 398 each, four rotations averaged.
Test: the sentences of the test people that break the rule, 351 to 383 of 500. Main number: errors on the preposition, planted minus control; beside it the five other words.
Command, not the neighbouring colour, so that a reader with a short view cannot reach the rule.

**Second rule: do the lips matter?** Colour tells which of two letters comes; the same eight letters paired alike (B/P D/T Q/U S/X) or unlike (B/T P/S D/Q X/U). s = 0, 0.9, 1; 1,397 sentences each.
Test: 74 and 78 of 500 sentences break it. Numbers: letters right where the rule is broken and where it holds, and the choice inside the pair alone.

Letter rule, exactly (07:47:55 UTC†): 6 trainings for every view, pairing and seed, 72 in all: plain at s = 0, 0.9, 1; trained with the prior at 0.9 and 1; balanced at 0.9. Three seeds for the second rule; for the main rule the four rotations take the place of seeds.

Seeds for the main rule (24 December, ce9fe77, 10:44:51 UTC, at r6/objective's request; the only results seen are the three widths of the short view on tuning people): the best reader with the whole view and the best with the short view,
chosen with seed 0 as below, and the control of each, are trained again with seeds 1 and 2 at 90%: 32 more trainings, no new variant. The test uses the mean of the three seeds. The short view chosen is 7 frames (0.28 s) to each side,
plus the 2 of the front end; one seed, the three widths were close, so the choice between them is loose (numbers after both sides are frozen).

Every opponent is built **twice: with a view of the whole sentence, and with a short view** (0.2 to 0.4 s to each side, tuned). The generative reader is compared with those of the same view.

| Opponent | What it does |
|---|---|
| plain | the best of a |
| prior divided out | log p(sentence given video) - w log p(planted prior), w = 1 and w tuned; no training of its own |
| trained with the prior | trained as evidence x planted prior, normalised over all 64,000 sentences, so it is rewarded only for what the prior cannot tell; read without the prior (product of experts) |
| balanced | broken sentences weighted up so that the relation vanishes (impossible at 100%) |

**4** opponents x 2 views = 8. That is 72 trainings for the main rule. The planted prior is given exactly. Settings (w, width of view) are chosen on all sentences of the tuning people, where the rule is broken as often as in free speech
(3 in 4). That tells the opponents how the test differs from their training, which favours them.
*A slip in our code, found 24 December, 585d577, 11:38:19 UTC, before anything was named or tested:* it chose w and the width of the view by errors on the rule-breaking sentences alone. That rewards never answering what the rule says, right or wrong. It now uses all
sentences, as written above, and the two best readers are named by the same number. The width stays the same (7 frames), and so does the best reader with the whole view among those finished; w changes. The planted-rule numbers of the tuning people were
already seen when this was corrected.

Every reader is read twice, with the uniform prior (the one that counts) and with the planted prior, as r6/objective does.

**Verdict, fixed before any training** (second wording, 04:14:15 UTC†. The first asked the generative reader to beat the short view on planted minus control; r6/objective pointed out that this is zero by construction for a reader
that cannot see the rule, so nobody could win). b counts for the generative reader only if both hold at 90%, on test sentences that break the rule, interval over people without zero:

1. *Principle.* Planted minus control on the preposition: its best reader that can learn the rule is better than our best reader that can learn it, "trained with the prior" included.
   *And* its plain error after planted training is not higher than that opponent's (point estimate, same people). Otherwise a poor reader would win, because it has less to lose: guessing among four gives 75% errors.
   In that case the sentence is "it falls less, from a lower height", and b does not count. (Added 04:19:25 UTC†, r6/scout, before any training.)
2. *Use.* Plain error on the preposition after planted training: its best reader is better than our best of all, the short view included.

Wording of point 1 since 24 December, 0b31ead, 10:45:19 UTC (r6/objective fa747ac, the coordinator's correction, no test result seen): D = rise of the generative reader minus rise of ours, R = rise of ours. *Yes*: interval of D wholly below zero and
its plain error not higher. *Not there*: the interval includes or lies above zero and its lower end is above -R/2. *Not shown*: everything else.

If only 1 holds: a generative reader resists the shortcut, but looking less far does as well. The best of each side, long view and any view, are chosen on tuning people by *plain error after planted training at 90%*, not by the difference,
and named in a push before the test people are read. The control error of every reader stands beside its rise.
Beside every interval: the difference of each person and a sign-flip test, because ten people make a bootstrap interval somewhat too narrow.

## c. A new person

Test part of tuning and test people (15 sentences, two voices). Starting from the best of a.

- With text, 0, 1, 2, 5, 10 known sentences: normalisation layers; a learned person vector added to the input; all weights. 3 methods, 3 step sizes x 2 lengths each on tuning people.
- Known sentences are the first of the 'known' part, plain voice; recordings without text the first of the 'silent' part, both voices.
- Without text, 0, 5, 10, 25, 50 recordings: mean and spread of the person's features; self-training on confident readings; lower entropy over all 64,000 sentences. 3 methods, up to 6 settings each.
  Added on 24 December before any training, as r6/objective suggested: a reader *trained* on features normalised with each person's own mean and spread (or covariance), so that the
  new person's silent recordings are enough and nothing is trained; and self-training that uses the probabilities of all 64,000 sentences instead of one guess, repeated.
  After the sceptic's note, also before any training: lower entropy per sentence *together with* average predictions per word slot near uniform, since the generative reader is told that prior too; and a person vector that
  needs no text, computed from the mean and spread of the silent recordings and given to the reader as input (the idea of Kandala et al., Interspeech 2019, in a simple form). Last addition (04:18:48 UTC†, r6/scout, still before training):
  a reader *taught to use* a stranger's silent recordings. It trains on episodes: 0 to 50 recordings of a person without text, loss on other recordings of that person. Its extra input is the mean and spread of the
  features and the mean feature of each word, weighted by the reader's own first guess (its own in training too, never the true text). It separates "likelihood learns a person better" from "nobody taught the other side". **8** methods in all. Not built: training with a
  text-to-lips model (DualLip).
- Both together: 2 known sentences and 50 recordings, the best of each. Exactly (07:47:55 UTC†, before any reading of c): the best setting for 2 sentences on tuning people, followed by each of the four ways of learning
  without text at its best setting for 50, or applied to each of the three readers whose training knows about people: 7 combinations. The HMM adds up both kinds of recordings: 24 settings.

For each number of sentences the best method on tuning people is named, then test people are read **once**.

## The same again on features that never saw text

The front end was itself trained as p(text | video). So b and c are repeated on the crop's pixels (PCA from the training people, built by r6/objective), with the settings chosen above. Beside it one reader of my own that
starts from the pixels with a small convolutional network within the same number of parameters, sizes 2, chosen on tuning people. If the two inputs disagree, the pixels count for the claim and the front end for usefulness.

Exactly (07:47:55 UTC†, before any reading): the repeat on pixels uses 64 numbers a frame, the chosen reader, view, step sizes and lengths, all trained again; the HMM is chosen anew there. My own reader looks at the 48 x 48 crop with
four small convolution layers (first layer 8 or 16 wide), shifted by up to 3 pixels in training, followed by the chosen reader.

If time is left: five splits, so that every person is a test person once. 

Order and a gate, 24 December, aec5354, 16:12:37 UTC, on the coordinator's advice, before any reader of ours was trained on pixel numbers: r6/objective reports readers on them close to guessing. So first **one** plain reader (the chosen one, seed 0) is trained on the
64 pixel numbers. Guessing gets 81% of the words wrong. If ours removes less than a quarter of that (more than 61% wrong on the tuning people), the control on pixels is *not possible*: it is dropped for a, b, c and the HMM, and it is **not** counted as passed.
The front end was trained to read text, so then nothing here says whether a result would hold on features that never saw text.
*Outcome, 2051902, 16:37:40 UTC: far inside the limit, so the control on pixels is possible and is done in full* (numbers after both sides are frozen). To save time b on pixels is trained on a second machine (r6/silent's) from the same pushed code and features computed anew there; the numbers of
one training on both machines are compared first.
*A step on the pixel numbers, fixed 24 December, 92a7621, 16:49:35 UTC, before any reader of ours saw one of them:* r6/objective offers three steps that need no text (`eval/r7_pixels.py`, its c466e08): clip mean taken out (pxclip), the same with a new whitening (pxwhite), half of it
motion (pxmotion). Ours: the chosen reader, seed 0, is trained once on each, **3** more variants. Of the four kinds, the raw 64 numbers included, the one with the fewest words wrong on the tuning people is used for everything of ours on pixels, HMM included. Each side
uses the step that suits it best. *Chosen, 0c17e33, 17:13:29 UTC: pxclip*, the clip mean taken out. Both sides start from the same crops and the same 128 pixel numbers (check sums compared: equal).
*Two machines:* crops, recordings and first weights have equal check sums; the PCA directions differ in the last digits, the features are equal to three decimals. The same training still ends a little differently (0.3 points of words wrong apart, control reader of b). Checked: the same training twice on one machine gives the same numbers exactly;
with its features changed by one part in ten million it also moves by 0.3 points. So rounding alone makes differences of this size, and one training cannot carry a difference that small.
Planted readers and their controls on pixels all come from the second machine, so they are compared with each other; nothing trained here enters a planted-minus-control number on pixels, except the HMM's, whose own controls are trained here too.
What is left on the front end's features runs in this order: c; seeds 1 and 2 of b; the HMM in b; the second rule; the reader with its own eyes. If the last two are not done when the rest is, the freeze goes ahead without them and says so.

## The older generative baseline (`eval/r7_hmm.py`)

A Gaussian-mixture HMM with one affine transform of the features per person, fitted by likelihood (fMLLR), as in Almajai et al. 2016 and Thangthai 2018. It is generative, but it is the published method the new reader has to beat,
so the coordinator asked for it from this side. Same split and features, front end and pixels.

- Trained without the corpus's time marks. 8 trainings on tuning people: 16, 32 or 64 numbers a frame, with or without their change over time (6); then whole words (6 states each) instead of phones, and 3 states on features interpolated to 50 frames a second (2).
  Two states per phone, not three as first written: at 25 frames a second 300 of 3,320 training recordings are too short for three (seen before any reading, the training gave no numbers). Each read with 1, 2, 4, 8,
  16 Gaussians per state: 40 readings. Chosen by words wrong.
  *An error of ours, found 07:40:43 UTC:* the first reading of all 40 gave no numbers (nan), because the sum over all sentences did not allow for frames in which nothing is possible yet, and the test for it skipped itself in just that case.
  Scoring and test are corrected, the trained models were right and are read again. The last two trainings had been started from a winner without meaning, which turned out to be the real one, so nothing was trained again.
- c: shift only, scale and shift, or full transform; pull towards no change worth 30, 100, 300 or 1,000 frames: 12 settings. Fitted with the known text; and without text from its own first reading, repeated, once with the best sentence and once
  with the probabilities of all sentences (in practice the likeliest 20, or as many as hold 99%), three rounds each. The two settings with and without text are chosen apart.
- In b it is read like the others. Its size is reported; it is not held to the parameter budget.

## Naming and reading (`eval/r7_opponents_test.py`, 24 December, before anything was named)

- The names are made by the program from the tuning results: a, the chosen reader with three seeds; b, least preposition errors after planting at 90% on all sentences; c, for every number of recordings the method with the fewest words wrong, *not learning at all* included.
- The test people are read once with everything trained for the test (all methods of b, all chosen settings of c), only the named ones count, the others stand beside them.
- For the paired comparison both sides exchange values per recording with sentences numbered, not spelled.
- Rehearsed on tuning people: readings through the new program are equal to the stored ones for a, b and the HMM's c (one reading each).

**FROZEN, 25 December, b5f30c3, 01:17:59 UTC**, for both kinds of features together: `docs/research/r7_opponents_named.json` (sha256 starts a76ba9e7e422feab). Nobody has read a test person. r6/objective's plan, code of its reader and results were not looked at.

- Not in it, because not done: the second rule (letters) and the reader with its own eyes. They have no part in the verdict. If they finish later, they are reported as extras on tuning people only.
- Test b, main rule at 90%. Reader that can learn the rule (whole sentence in view): "trained with the prior", on both kinds of features. Best of all: the short view, on the front end with the prior divided out at the tuned weight, on pixels plain
  (there the tuning gave weight 0). Four rules, three seeds each, the controls too.
- Rehearsed once more on tuning people with exactly this list and this program: the HMM in b (16 models) and c (10 people), the main reader (3 seeds) and c of one person, on both kinds of features. No recording read differently from the stored readings.
  It found one error, corrected before the freeze (240c6db): the list sorts its settings and the program then did not find the main reader's file. Nothing trained or chosen was touched by it.
- Trained files, sha256 over all of a part in sorted order, first 16 digits. Front end: a e04576f4099f4e6b (3), b 58c149de40d1517a (104), c 2c3a1699b15bc26a (15), HMM 5392fd9f82a02488 (18).
  Pixels: a 3d2137e18be4c78f (3), b 82fbad542e869569 (104, r6/silent's machine), c 61f7965afe001362 (15), HMM 05da0fdf2d3f12f9 (18).
- Next: r6/objective freezes; both frozen commits are exchanged; then the test people are read once.

**READ ONCE, 25 December, 02:45:53 to 06:46:55 UTC**, after r6/objective's freeze (d5e12f5, 02:22:31 UTC); test b on pixels on r6/silent's machine (02:47 to 02:54 UTC, its 43cbf13). Values per recording, sentences numbered:
`r7_opponents_values_net.json` (sha256 75f7a75aad106e15...) and `r7_opponents_values_pixels.json` (01cfd5f4587f2ea0...). They were pushed before anything of the other side was opened.

- Noted 24 December, 08b788b, 16:42:59 UTC, by r6/silent: the report of test T1 gives results of Hush's main model, another reader, on all 54 people of this corpus together, the ten test people among them, as averages and ranges without names.
  Nothing here was chosen with it. The test people are unread by every reader of this test, but not by every model.

## What will be reported

Every variant, failed ones too. Counts only: no video, no features. All models are for research.

## What would mean what

- b: a plain reader that falls while the short view, "trained with the prior" or "prior divided out" does not: then the shortcut is real but has a cheap cure, and a generative model is not needed for it.
- For pairs that look alike no reader can be right much more than half of the time without the prior. Being near half there is the correct result, not a failure.
