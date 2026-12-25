# T2: a lip reader that has to explain the video

*Code, tests, logs and the values per recording named here are on the branch `r6/objective`. The other side: [r7_opponents.md](r7_opponents.md).*

(Round 7, plan of the generative side, pushed before any model was trained. The opponents: `docs/research/r7_opponents.md` on r6/subspace. Both plans share
`eval/r7_grid.py`, split c9b0030aecbb.)

## Result on the test people (one reading, 25 December 2026)

**It wins neither b nor c, on neither kind of features. By the rule written before training, the idea ends here.** The reason is the same everywhere: it reads much worse than a discriminative reader. Fitted to a new person
it still makes more errors than the opponent makes with no recording of that person at all (17.7% against 10.9%; pixels 49.3% against 25.3%).

Ten people never used for a choice, 295 clips for a and c, 973 clips for b; three seeds; 95% bootstrap over people. Words wrong of six; in b the preposition wrong. Readings of this side: d92421d (sha256 5e09aa71da189479...), pushed before the
opponents' were opened (6c57802). Differences are mine minus theirs. Guessing gives about 81% (six words) and 75% (preposition).

**a. No recording of the person**

| | Mine | Their reader | Classic HMM (1990s) | Mine minus their reader | Mine minus HMM |
|---|---|---|---|---|---|
| Network's features | 27.7% | **10.9%** | 18.6% | +16.7 [+11.8, +21.7] | +9.1 [+4.8, +13.4] |
| Pixels | 60.7% | **25.3%** | 41.8% | +35.6 [+28.9, +41.7] | +18.9 [+14.1, +23.7] |

It loses to the 1990s method too. (The differences to their reader use its file for test a: 11.0 and 25.1%.)

**b. Planted shortcut, 90%** (the opponent named beforehand: whole view, trained with the exact prior)

| | My rise | Their rise | D | My error, planted | Theirs | Difference | Outcome |
|---|---|---|---|---|---|---|---|
| Network's features | +0.1 [-1.1, +1.3] | +3.6 [+0.9, +6.1] | -3.4 [-6.6, -0.1] | 27.2% | 21.6% | +5.6 [+0.4, +11.7] | **not shown** |
| Pixels | -0.7 [-2.0, +0.7] | +4.2 [+1.9, +6.4] | -4.9 [-7.1, -2.2] | 57.0% | 42.2% | +14.8 [+8.0, +21.6] | **not shown** |

- D is below zero on both kinds of features: my reader takes up less of the planted rule. On the network's features this is not firm: r6/subspace, drawing sentences as well as people, gets [-7.3, +0.6] (p 0.09); on pixels it stays below zero, [-8.6, -0.9]. It does not count either way, because it falls less from a worse place; that was fixed before training. The largest advantage the intervals still allow is 6.6 and 7.1 points.
- **Looking less far does as well, and reads better.** Their short view rises by -1.1 [-2.9, +0.7] with 17.2% errors (pixels +1.7 [-0.7, +3.9], 36.8%). My best reader of all makes 10.0 [+4.8, +15.4] and 20.2 [+13.4, +27.4] points more errors, so the part "use" is lost clearly.
  Short against short on the network's features: D +0.5 [-1.5, +2.2], no difference, and mine has 10.8 [+6.4, +15.2] points more errors.
- **"Immune by construction": not decided on the test people** (rise +0.1 [-1.1, +1.3]). On the tuning people it was refuted (+1.3 [+0.2, +2.3]). Not decided is not a proof of immunity.
- Against their other whole-view readers (seed 0 alone on their side, three seeds on mine), without a verdict: D -12.4 (plain), -7.2 (prior divided out), -9.6 (balanced); pixels -13.7, -7.4, -13.1, all intervals below zero. Against the classic HMM -2.0 [-4.1, +0.0]; pixels -2.3 [-4.5, +0.2].
  Only against the plain whole view on the network's features is my mean error lower, 2.6 points, interval [-9.0, +4.7].
- The other five words, planted: mine 35.3%, theirs 16.8%; pixels 62.3 and 37.6%. The letter link changes nothing for the preposition.

**c. A new person** (four looks: two cells on two kinds of features, each against two opponents)

| | My error | My change | Their reader: error, change | HMM: error, change | Change, mine minus reader's | Change, mine minus HMM's | Outcome |
|---|---|---|---|---|---|---|---|
| Network, 5 with text | 17.7% | -10.1 | 9.4%, -1.5 | 13.3%, -5.3 | -8.5 [-13.8, -3.7] | -4.7 [-8.6, -0.7] | **not shown** |
| Network, 50 without | 17.8% | -9.9 | 8.8%, -2.1 | 11.4%, -7.2 | -7.9 [-12.2, -3.8] | -2.7 [-5.7, +0.5] | **not shown** |
| Pixels, 5 with text | 50.3% | -10.4 | 21.7%, -3.6 | 37.6%, -4.2 | -6.8 [-12.4, -1.5] | -6.2 [-11.7, -1.5] | **not shown** |
| Pixels, 50 without | 49.3% | -11.4 | 22.5%, -2.8 | 37.1%, -4.7 | -8.6 [-13.0, -4.1] | -6.7 [-11.0, -2.4] | **not shown** |

My reader gains more points in all four, but its error stays higher in all four, by 8.3, 9.0, 28.6 and 26.8 points against their reader and 4.4, 6.4, 12.7 and 12.2 against the HMM, every interval above zero. This is what was expected under "Where I
expect to be wrong", point 1: who starts lower has more to gain.

The whole plan, words wrong (mine / their reader / HMM):

| Recordings | Network's features | Pixels |
|---|---|---|
| none | 27.7 / 10.9 / 18.6 | 60.7 / 25.3 / 41.8 |
| 1 with text | 18.2 / 11.9 / 15.4 | 53.1 / 26.0 / 39.5 |
| 2 with text | 17.8 / 10.1 / 13.6 | 51.4 / 23.6 / 39.3 |
| 5 with text | 17.7 / 9.4 / 13.3 | 50.3 / 21.7 / 37.6 |
| 10 with text | 17.2 / 8.0 / 13.1 | 49.6 / 19.5 / 35.3 |
| 5 without text | 18.0 / 9.0 / 14.5 | 50.8 / 24.5 / 39.2 |
| 10 without | 17.7 / 8.7 / 12.8 | 50.2 / 24.6 / 39.3 |
| 25 without | 17.7 / 8.9 / 12.5 | 49.5 / 22.9 / 38.5 |
| 50 without | 17.8 / 8.8 / 11.4 | 49.3 / 22.5 / 37.1 |
| 2 with, 50 without | 17.9 / 8.8 / 11.0 | 49.3 / 20.9 / 36.0 |

**What can be kept, as an observation and not as a win:** one sentence with text takes 9.6 [5.0, 14.5] points off my reader's error, more than off either opponent's; after that, more recordings add next to nothing. It repairs a weakness the opponents mostly do not have.

**Limits.** Ten test people, one corpus, clean studio, 51 words; the test people were harder for my reader than the tuning people (27.7 against 20.6%). This is one small generative reader (101,283 trained numbers), chosen among 12 variants of the reader (10 read), 5 kinds of
pixel numbers, 3 arms of b and 6 ways of fitting a person. It shows that this one loses, not that every generative reader must. It is also the smallest: by r6/subspace's count its named readers have 554,000 and 482,000 trained numbers and the HMM 317,000. Their reader with 318,000 was as good as the one with 554,000 on tuning people, but none near 100,000 was tried, so a part of the gap may be size. The person cannot be told from the recording session here. The outcome was computed three times from the two value files, by three programs: mine, the coordinator's and r6/subspace's (before it opened this text). The means agree, and nobody finds a win. With sentences drawn as well as people, r6/subspace's intervals are wider: on the network's features my higher error in b is then no longer certain (+5.6 [-0.2, +12.4]); in c my error stays higher in all eight main comparisons.

**The reading itself.** 72 readings for b and 600 for c, 02:45 to 12:14 UTC, stopped four times by a two-hour limit and taken up again; a reading cut short had left no result and was made again from the start. No error, no change of code, all 78 trained files with the sums of the freeze.

To repeat: `eval/r7_generative_test.py values --group test --out FILE`, then `compare --mine FILE --theirs docs/research/r7_opponents_values_net.json --kind net --rival "NAMED whole view: whole, trained with the prior, 0.9"` for b, without `--rival` for c; the same with `pixels`.

## Findings on the tuning people, before the freeze

**1. The model that explains the video best reads worst.** (Test a, 10 tuning people never seen in training, 291 clips; one seed, the first 4 variants. Not a final result.)

| Emission | Words wrong of six | Nats a frame, true text |
|---|---|---|
| No past: every frame counted as independent | **21.9%** | -84.7 |
| 5 past frames, 32 numbers a frame | 28.7% | (-21.8, other scale) |
| 5 past frames, shared full covariance | 35.5% | -40.7 |
| 5 past frames | 36.0% | **-53.0** |

Guessing gives about 81%. This contradicts the thought behind the round, that explaining better means reading better.

**Why, measured** (`eval/r7_generative_past.py`, 97 clips, 5,755 frames, at the true state): seeing five past frames makes a frame 32.5 nats easier to explain, and the gain of the average state is
35.1 nats. **So the whole gain is common to all states and none of it tells sounds apart.** What a frame says about the sound even gets lost: without the past, the true state
is on average 1.3 nats above the average of all states and below it in 31% of the frames; with the past it is 1.3 nats *below* and below it in 51%. A frame looks like the one before; a model with a small
hidden layer spends itself on that. This does not show that every model with a past must read worse, only that this one does and that likelihood is no guide for choosing among them.

**2. The sums are right, the model is too simple.** Each variant reads features it has drawn itself with 0.3 to 1.9% errors and real clips of the same sentences with 23 to 38% (60 clips each). On real
clips the true word gets 2^-4 to 2^-8 on (geometric) average: far too sure of itself.

**3. Chosen by test a: no past, four Gaussians a state (`w0mix4`), 19.6% of words wrong.** (Tuning people, one seed; two more seeds before it meets the opponents.) All twelve allowed variants
are used; ten were read, two stopped unread because they share the full covariance that hurt.

| No past, and | Words wrong of six |
|---|---|
| **4 Gaussians a state** | **19.6%** |
| 32 numbers a frame | 21.1% |
| (nothing else) | 21.9% |
| hidden layer of 256 (run name `w0drop`, a wrong name) | 23.1% |
| 128 numbers a frame | 27.4% |
| shared full covariance | 35.4% |
| shared full covariance, 1 state per phone | 44.4% |

The lead of the first over the third is not certain: -2.3 points, 95% interval over the ten people [-5.6, +0.2]; over the second -1.5 [-4.6, +1.6]. As the best of twelve on these same people, 19.6% is
flattering: seeds 1 and 2 gave 21.8% and 20.3%, **mean of the three seeds 20.6%** (one Gaussian, one seed: 21.9%). No thirteenth variant (4 Gaussians on 32 numbers) will be tried on the main features.

The arms of b are therefore: *short* `window=0 mix=4`, *long* `window=16 mix=4`, *far* `window=0 mix=4 far=0`; everything else as in test a, the same 30 passes over the 398 sentences.

**4. A generative reader that can learn the planted rule does learn some of it.** (Test b, tuning people, one seed, rule true in 90% of the training sentences, clips that break it, read with the true
uniform prior.)

| Arm | Preposition wrong, control | Planted | Rise [95%, over people] |
|---|---|---|---|
| *short* (cannot learn it) | 24.7% | 24.2% | -0.5 [-2.1, +1.0] |
| *far* (every state knows the command) | 21.6% | 23.8% | **+2.3 [+0.4, +4.4]** |
| *long* (16 past frames; 2 of 4 rules) | 37.4% | 39.1% | +1.7 [-2.7, +5.6] |

**All three seeds (17:34 UTC, four rules each, tuning people):** *far* 22.4 to 23.7%, **+1.3 [+0.2, +2.3]**; the four rules give +1.5, +1.4, +1.4 and +0.9. The first seed alone (+2.3) had shown too much. Read with the planted prior +3.5 [+2.5, +4.5]. *short*, three seeds: 23.1 to 23.8%, +0.7 [-0.4, +1.5], though it cannot learn the rule: part of the rise of *far* may be the other mix of sentences, or chance.

**My best reader of all, by the agreed way (20:23 UTC; preposition after planted training at 90%, ALL sentences of the tuning people, four rules, three seeds):** *far* 23.47%, *short* 23.64%, difference -0.17 [-0.83, +0.66]. So *far* is named, by a lead that means nothing.

So the strong claim, immune by construction, is refuted on tuning people for a reader that can hold the rule (a likely reason is point 2 below; not tested). Whether it falls *less* than the opponents
is open; their numbers are not looked at before the freeze. On tuning people *far* has the lowest plain error after planted training, by 0.4 points over *short*, which is nothing. Read with the
planted prior every arm is worse (*far* 26.1%), as it should be on clips that break the rule.

**What b still asks, fixed 2026-12-24 10:43 UTC, before any opponent's number was seen (with the coordinator):**

- **The one main comparison:** the rise of *far* (planted minus control, preposition, rule-breaking clips, share 90%, true uniform prior, four rules and three seeds averaged per person) minus the same rise
  of the opponent that can learn the rule and is best on tuning people by plain error after planted training, named by r6/subspace; paired over the ten test people, 95% bootstrap over people.
  The same difference is shown for every other opponent that can learn the rule, without a verdict of its own.
- **Outcomes** (corrected 10:44 UTC, still before any opponent's number: ten people are few, so "no" needs evidence too). D = rise of *far* minus rise of the opponent, R = the opponent's rise (its mean):
  - **yes:** the interval of D lies wholly below zero, and the plain error of *far* after planted training is not higher than the opponent's;
  - **not there:** the interval of D includes zero, or lies above it, and its lower end is above -R/2, so an advantage of half the opponent's rise or more is excluded;
  - **not shown:** everything else, with the largest advantage the interval still allows. This includes D below zero with a higher plain error, and an opponent that does not rise (R at or below zero).
- **"Immune by construction" is judged apart from that, by *far*'s own rise on the test people:** interval wholly above zero = refuted there too; otherwise not decided there, with the interval.
- ***short* is no evidence for the generative idea.** A reader that cannot learn the rule is immune for a trivial reason. Its fair partner is an equally short-sighted opponent; the two are shown side by
  side. The part "use" of the verdict (plain error of the best reader of each side) stays, but if *short* wins it, that is a statement about short views.
- **Same way of choosing on both sides** (agreed with r6/subspace 11:43 UTC, after I had seen my own rule-breaking tuning numbers, no opponent's): the best readers are named by preposition errors at 90%
  on ALL sentences of the tuning people, not only the rule-breaking ones. For *far* against *long* it cannot matter; my best of all (*far* or *short*, a near tie) is named this way.
- **The outcomes as a program, written before the freeze and before any reading of a test person** (`eval/r7_generative_test.py`, with tests): it lists the readings, writes the exchange file and gives the outcome of D and R by the rules above. One detail it fixes: errors are averaged over the rules a clip
  breaks and the seeds first, then over a person's clips, then over people, as r6/subspace does; averaging the four rules per person first, as in the tables here, can differ in the last digit.
- **Exchange after both have read the test people:** one value per recording, key person_voice_number (place in the sorted list of the person's codes), never the code itself.
- My arms are final: *far* `window=0 mix=4 far=0`, *short* `window=0 mix=4`. *long* reads too badly to compete; its last runs are finished only for the table. **No new variants of b.** What
  is still added: seeds 1 and 2 of *far* and *short* at 90% and their controls, and shares 50% and 100% with one seed.

**How c is chosen on tuning people (written 2026-12-24 10:30 UTC, before any reading of c).** Reader: seed 0 of the chosen one. Ways 1 to 3: `z`, `zb`, `affine`, each with 30 steps, step size 0.1, pull 10. Each is read at
two points only, K=5 without silent clips and N=50 without known ones. The way with the lowest mean of the two errors is kept; ways 4 to 6 change only its steps or its pull. The best of the six is then
read on the whole plan (K = 0, 1, 2, 5, 10; N = 5, 10, 25, 50; K=2 with N=50) with all three seeds, and that is what is frozen. The error without adaptation stands beside it.

**5. Fitting a new person, first three ways** (tuning people, seed 0, words wrong of six; 19.6% without adaptation; 95% intervals over the ten people):

| Way (30 steps) | 5 known sentences | 50 clips without text | Mean of the two |
|---|---|---|---|
| **`zb`: z, a shift and a scale per number** | 17.0%, -2.7 [-5.0, -0.6] | 17.7%, -2.0 [-4.8, +0.6] | **17.3%** |
| `z` alone | 19.2%, -0.5 [-3.1, +1.9] | 18.9%, -0.8 [-3.4, +1.9] | 19.0% |
| `affine`: full matrix and shift | 17.1%, -2.5 [-5.5, +0.1] | 21.3%, +1.7 [-2.5, +5.8] | 19.2% |

The full matrix raises the likelihood of the silent clips by far the most and makes the reading worse for 7 of 10 people. `zb` is kept. **Ways 4 to 6, named 12:17 UTC before running:** `zb` with pull 100, with pull 1000,
and with 10 steps instead of 30.
Way 4, 10 steps: 19.14 (K=5) and 19.36 (N=50), mean 19.3. Way 5, pull 1000: 18.68 and 17.96, mean 18.3. Both behind `zb` with 30 steps and pull 10 (17.3). Way 6, pull 100: 17.23 and 17.73, mean 17.5. **Chosen by the rule written before: `zb`, 30 steps, pull 10** (six ways tried; pull 10 and 100 are as good as equal). It is now read on the whole plan with three seeds.

**6. On pixel features the generative reader hardly reads new people.** The chosen reader on features straight from pixels (PCA, no network that ever saw text): 78.6% wrong with 64 numbers (`px64`), 78.8% with 32 (`px32`); guessing is about 81%.
*Corrected 24 December 2026, 16:40 UTC:* until then this place said that the control was not possible and that the features hold almost nothing about the words of a new person. That was wrong. A plain discriminative reader of r6/subspace reads new people from the same 64 numbers
far better than a limit it had fixed beforehand (its number stays with it until both sides are frozen). So the near-guessing is a fact about this reader and not about the features. The control is open again: first a search for a plain mistake, then at most three named changes, then b and c on pixels.

*The search (16:47 UTC, training and tuning people).* No plain mistake: features have the frames of the network's, and the reader learns. On clips of six of its own training people (clips it was trained on) it reads 40.3% of the words wrong when it is told whose vector to use, and 79.6% when it is not (vector 0,
as for a new person); on the network's features the same two numbers are 9.0% and 23.8%. So it breaks where it does not know the person, not only where the person is new. The features say why: of the variance of the pixel numbers 47% lies between training people and another 20% between clips of one person, 33% inside clips
(tuning people: 65, 15, 21%); of the network's numbers 28, 3 and 69%. A model that must explain every number explains mostly the face; a discriminative one may ignore it.

**Three named changes, written before any was run** (`eval/r7_pixels.py`; no text, statistics from training people only; the reader itself stays `w0mix4`): `pxclip`, each number minus its mean over the clip, divided by its spread inside clips; `pxwhite`, 128 numbers minus their clip means and a new whitened PCA of what is left, 64 numbers;
`pxmotion`, 32 numbers of `pxwhite` and 32 of the same step on the motion over five frames. One run each, seed 0, tuning people. The one with the fewest words wrong is taken. If it is at 61% or below (the limit r6/subspace had fixed for its own reader), b and c follow on it with three seeds; above that, the sentence is: *on features that never saw text
the generative reader hardly reads new people, while a discriminative one does*, a result against the idea. In b on pixels only `far` is trained, because the main comparison is about it. Where pixels and network features disagree, the pixels count for the claim. One freeze for both kinds of features, on both sides.

*Result (18:58 UTC, tuning people, one seed each):* `pxclip` 57.5%, `pxwhite` 71.8%, `pxmotion` **56.3%** (raw numbers 78.6%). By the rule above `pxmotion` is taken; its lead over `pxclip` is within chance. It is below 61%, so b (*far* only) and c follow on it with three seeds, with nothing else changed: the same reader, steps and way of fitting a person.
It is still nearly three times the error on the network's features (20.6%). r6/subspace confirmed that crops and pixel numbers are the same on both machines, uses the raw numbers and tries the same three steps for its own reader; each side takes the step that suits it best.

*Times (corrected 25 December 2026, text only):* ten times in this file had been rounded up and lay one to twelve minutes after the commit that brought them in. They now say the time of that commit. No content and no order of events changed.

**7. A new person: one sentence is nearly as good as ten, and clips without text help too** (test c, whole plan, tuning people, three seeds averaged per person, words wrong, 95% over people; way `zb`, 30 steps, pull 10; ways were chosen on seed 0 of the same people, so these are a little flattering):

| Recordings | Network's features | Change | Pixels (`pxmotion`) | Change |
|---|---|---|---|---|
| none | 20.6% | | 57.7% | |
| 1 with text | 17.0% | -3.6 [-5.4, -2.1] | 48.4% | -9.3 [-12.7, -5.9] |
| 2 with text | 17.3% | -3.3 [-5.5, -1.3] | 48.5% | -9.2 [-12.6, -5.5] |
| **5 with text** | 17.1% | **-3.5 [-5.6, -1.7]** | 47.4% | **-10.3 [-14.0, -6.3]** |
| 10 with text | 17.2% | -3.4 [-5.4, -1.7] | 47.6% | -10.0 [-13.6, -6.3] |
| 5 without text | 17.2% | -3.4 [-5.6, -1.3] | 48.4% | -9.3 [-12.8, -5.9] |
| 10 without text | 17.5% | -3.1 [-5.4, -1.0] | not finished | |
| 25 without text | 17.7% | -2.8 [-5.3, -0.7] | not finished | |
| **50 without text** | 17.8% | **-2.7 [-5.0, -0.9]** | 47.8% | **-9.9 [-13.5, -6.4]** |
| 2 with, 50 without | 17.8% | -2.8 [-5.1, -0.8] | not finished | |

More recordings bring nothing after the first few: this way of fitting learns quickly and then stops. An opponent that goes on learning can pass it.

**8. Test b on pixels** (*far*, tuning people, four rules, three seeds): 55.3 to 54.6%, **-0.7 [-2.1, +0.6]**; by rule +4.8, -2.9, -2.3, -2.2. No rise is seen, but a reader that gets more than half of the word wrong may simply read too badly to pick the rule up.

**What is frozen** (`r7_generative_named.json`, 78 trained files with check sums): a: `w0mix4` and `pxmotion`; b: *far* and *short* on the network's features, *far* on pixels, 90% and control; c: way `zb` on the whole plan; all with three seeds. My best reader of all in b is *far*. **Left out, because not done or not competing:** *long*,
shares 50% and 100% (tuning people only, one seed, not complete), *short* on pixels, the other pixel steps, 128 raw pixel numbers.

## The model

p(video features | text, person), a neural hidden Markov model with exact likelihood (`eval/r7_generative.py`). A few states per phone, each knowing its phone, the
neighbours inside the word and the place in the phone; optional silence between words; per frame stay, step or skip. A frame is explained by its
state, the last W observed frames and a person vector z: a Gaussian (or several) whose mean and spread come from one hidden layer. The sum over all 64,000
sentences and all alignments is exact, because the words of a slot run side by side. Reading takes the likeliest word in every slot, from the exact
posterior with the true, uniform p(text). No weight between p(video | text) and p(text) is tuned: a proper model needs none.
Checked against counting every sentence and every path by hand, against the integral of the density, and for looking ahead (`tests/test_r7_generative.py`).

- **Person in training:** one z per training person with a normal prior, its uncertainty learned (variational). New person: z = 0.
- **K known sentences:** z that maximises log p(video | text, z) + log p(z).
- **N sentences without text:** z that maximises log sum over the grammar of p(text) p(video | text, z), + log p(z). The model's own likelihood; no guesses are
  written down.

## What I fix now

- **Data:** the frozen features of `r7_grid.py`. Choices on the 10 tuning people only. The 10 test people are read once, after the opponents and this side are
  both frozen and pushed.
- **a. Matched.** Trained on all 34 people, both voices. Words wrong of six on the 'test' part.
- **b. Planted shortcut.** `eval/r7_shortcut.py` of r6/subspace (4ce5557): in training, the command decides the preposition (four one-to-one rules; q = 1.0 and 0.9),
  control of the same size (398 sentences). Test: all sentences of the test people that break the rule. Main number: errors on the preposition, planted minus control,
  mean of the four rules. **Also with a history long enough to reach back to the command**: that shows whether the generative form protects, or only the short view.
- **c. New person.** K = 0, 1, 2, 5, 10; N = 0, 5, 10, 25, 50; and K=2 with N=50. Main numbers: the gain from N=50 at K=0, and the gain from K=5.
- **Intervals:** bootstrap over people (10), seeds averaged per person; 3 seeds for what goes to the test people.
- **Variants I may try on tuning people for (a), at most 12:** states per phone 1/2; numbers a frame 32/64/128; window 0/3/5/10; Gaussians 1/4; one learned square matrix;
  hidden 128/256; dropout. Chosen by words wrong, likelihood per frame given next to it.
- **For (c), at most 6:** which numbers may move (z alone; z and a shift per feature; everything with a pull to the start), step count, strength of the prior. Chosen on tuning people.
- **Outcome of c, fixed 25 December 2026, 01:18 UTC, after my own tuning numbers for c were known, before any opponent's number and before any test person was read.** The plan above named the main numbers but not what winning means. Two cells: K=5, and N=50 without text. In each, my change from no recording minus the opponent's, paired over the ten test people, 95% bootstrap
  over people. **yes:** the interval lies wholly below zero (I gain more) and my error with those recordings is not higher; **no, they gain more:** wholly above zero; **not shown:** everything else. The opponent uses the way it named for that cell. There are two opponents, the reader and the classic HMM; a cell counts as yes only against both.
  Two cells on two kinds of features are four looks, and the result will say so. Within one kind of features, if only one cell is a yes, it is reported as one of two. A lower error without a larger gain is not a win of c, it is said under "use".
- **What I had seen of r6/subspace's branch before my freeze:** on 24 December, 16:38 UTC, parts of its reader's code; at about 23:40 UTC its test program; on 25 December, 01:18 UTC, its list of named readers (b5f30c3) and three lines of its plan about the verdict. Names, settings, code and rules, no results.
- **Two kinds of features:** where they disagree, the pixels count for the claim. The claim stands only where the network's features and the pixels do not disagree; a yes on the network's features and none on the pixels is reported as "only on features trained on text".
- **Ends the idea** (from the round's plan): it wins neither b nor c against the best opponent with an interval over people that excludes zero.

## Added before any training (2026-12-24 04:15 UTC), after r6/scout's and the coordinator's criticism

- **b needs a generative reader that *can* fall for the rule.** A state that sees only its own word and a few past frames cannot learn command -> preposition at all, and neither can
  a short-sighted discriminative reader (r6/scout's toy: at 100% only the short view protects). So b has three generative arms: *short* (the main model), *long
  history* (window reaching the command), and *far* (every state knows the command; the sum stays exact, one pass per command). **Only if *far* or *long* resists better than the
  best long-sighted opponent is b credited to p(video | text).** If only *short* resists, b is a result about short views, and I say so.
- **90% is the main case of b.** At 100% the exceptions have planted probability zero, so dividing the prior out is undefined for the opponents. 100% is reported next to it.
- **Verdict for b, agreed with r6/subspace (their plan: 71fda7c), both needed, both at 90%, interval over people without zero:** (i) *principle*: planted minus control on the
  preposition, my best reader that can learn the rule against their best that can, the one trained with the exact prior included; (ii) *use*: plain error on the
  preposition after planted training, on clips that break the rule, my best reader against their best of all, short view included. The best ones are chosen on tuning people by
  these numbers and named in a push before the test people are read. If only (i) holds, the finding is that looking less far does as well.
  Tightened before any training (r6/scout): a bad reader has less room to rise, since guessing among four prepositions gives 75% errors. So (i) counts only if my reader's plain error
  after planted training is also not higher than that of the opponent it is compared with (same people); each side's reader that can learn the rule is chosen on tuning people by plain
  error after planted training, not by the difference; and every control error stands beside its rise. Difference won but plain error lost means: it falls less, from a lower
  height, and b does not count. Shares 50% and 100% are shown next to it.
- **Both priors for both sides:** every reader in b is read with the true uniform prior and with the planted one.
- **The whole curve in c** (0, 5, 10, 25, 50), not its best point: likelihood training without text can make a wrong model worse (Merialdo 1994). Steps are chosen on tuning people.
- **The 1990s method as a baseline in c** (built by r6/subspace, decided 04:20 UTC, so that it is independent of my reader)**:** no past (window 0) and one affine transform of the features per person, fitted by the same likelihood (constrained MLLR). If the
  neural model with z does not beat it, the result is the old method again. A person vector for a new speaker fitted by a generative model of lip features also exists
  already (Kandala et al., Interspeech 2019, read in full by r6/scout, not by me: four unseen GRID speakers, 8.6 to 7.3% words wrong at best).
- **Control on features that never saw text:** `r7_grid.py pixels`: the crop at 48 x 48, PCA from the training people, 64 numbers, no network. Only b and c, with the
  settings chosen on the main features, plus at most 3 variants (32/64/128 numbers) chosen by test a on tuning people.
- **The corpus is not random** (found by r6/activity; agreed with r6/subspace 05:32 UTC, after test a began, before b and c): the first word tells about the letter, 0.35 bits (chance level 0.02 to 0.03),
  the only such pair among the six slots; LAY goes with T, SET with D. **My language part is the uniform grammar and is never fitted**, and the main model's states know only their own word; the
  *far* arm of b knows the command and can learn the link. Treatment, the same on both sides (r6/subspace's proposal): every reader is read twice, with uniform words (this one counts) and with
  p(letter | first word) added, counted on the training sentences plus 1 in every cell; the letter is always shown apart, and beside the six-word error stands the one of the five other words.
  My own first idea, weighting the clips (`r7_grid.letter_weight`), leaves an effective 46% of them and is not used.
- **Samples:** the trained model draws features for a sentence and reads them back. If it cannot read its own samples, something is wrong. If it reads them far better than real
  video, the model is too simple, and the gap in bits says by how much.
- **Why 64 numbers:** a guess, nothing more; 32 and 128 are among the variants. Whitening gives light and identity the same weight as speech.
- **"The person" may be "the recording":** the unlabelled and the test clips of a person come from one session, one camera, one light. Lombard Grid cannot
  separate the two. The claim will be worded so.

## Where I expect to be wrong, written before the numbers

1. **It may read much worse in (a).** Most of the 64 numbers per frame describe skin, light and pose. A generative model pays for them all; a discriminative one ignores
   them. If (a) is lost by a wide margin, gains in (c) can come simply from having more to gain. So (c) is also reported as the final error, not only the gain.
2. **"Free of the shortcut" is not automatic.** Through its view of the past, the state of the preposition learns only from frames that follow *one* command; after
   another command it must extrapolate. The variant with the long history tests this.
3. **Dividing out the prior is cheap for the opponent.** Where the rule holds in 90% of the clips, a discriminative reader that divides by the planted prior may be just as
   immune. Then b shows a property of training data, not of the form.
4. **Learning a speaker from unlabelled signal by its likelihood is not new.** Speech recognisers with Gaussian mixtures did it in the 1990s (maximum likelihood linear
   regression, with and without text). New at most: for lip reading, with a neural model and the exact sum over texts. To be checked in the literature part of the round.
5. **Simple normalisation may do the same.** Taking a new person's own mean and spread from the same silent clips needs no text either. r6/subspace should have it as an opponent, and I test my
   model with it too.
6. **The features were trained to read.** Both sides use a front end that already learned p(text | video) on other data. "No shortcut" can only be claimed for what is learned on top.
7. **54 people, clean studio, 51 words.** A win here says that the principle can work, not that it does for open speech.
