# Why do whole stretches of words go wrong?

Scripts and outputs (`eval/r7_long_*.py`, `eval/r7_long/`) are on branch r6/activity.

## Result, 2026-12-24

**The reader sees too little there, and what it lacks it fills with wrong words that pull others along.** Of 524 errors in 68 long stretches (benchmark dev part, 64 clips, 22 of 55 people):

| Flagged group | errors in flagged stretches (95%, people) | the same flag where reading is right | beyond that | half B alone: errors / controls |
|---|---|---|---|---|
| Picture (small, turned, blurred, dark, jumping, repeated, covered) | 245 = 47% (21 to 73) | 21% | 33% | 39% / 38% |
| Little lip movement | 229 = 44% (22 to 60) | 7% | 40% | 8% / 3% |
| Speed | 5 = 1% (0 to 3) | 9% | none | 0% / 8% |
| Words nobody expects (surprise, rare words, names, codes) | 135 = 26% (14 to 41) | 9% | 19% | 39% / 8% |
| Labels (text doubtful, or picture out of step) | 22 = 4% (0 to 10) | 3% | 1% | 8% / 3% |
| **Nothing we measured** | **68 = 13%** | 59% | | 22% / 53% |

Exactly one group: 281 errors (54%); two or more: 175 (33%). Overlap, errors flagged by both: picture and movement 84, picture and words 50, movement and words 36, picture and labels 5, movement and speed 5, speed and words 5, all others 0. (A stretch flagged by three groups counts in three pairs.)

A flag is not a cause. The groups were set to flag 10% of half A's correct windows, so "beyond that" is the column to read. **Only the words group holds clearly in half B.** The picture group does not hold there at all, and movement hardly at the fixed cut-off, though its median differs in both halves
(below). With 22 stretches in half B this is a weak check, not a refutation.

## 1. Where they sit: in clips and people, the same for all readers

- Five people hold 56% of the 524 errors. 48% of the difference between clips goes with the person (21% if clips are dealt out at random). *(Afterwards, not planned.)*
- 65% of FLARE's long-stretch words lie in one of Hush's too; 13% by chance, 53% by chance *inside the same clips*. So mostly the clip fails, and only a little the exact place. The readers share training data and are not independent.
- Of the true words in the vote's long stretches, 83% are right in neither FLARE nor Hush alone. Voting cannot win them.

## 2. What is different there

- **The lips move less.** Range of opening 0.10 mouth widths against 0.19 at right words, speed 0.51 against 0.88 per second. Same direction in both halves (0.07 against 0.19, 0.15 against 0.19), inside the 14 clips that have both (-0.6 spreads, -0.9 to -0.2), and over people
  (rank correlation of opening speed with their share of long-stretch words -0.45, -0.65 to -0.21; -0.50 and -0.44 in the halves, *not planned*).
- **Blur and repeated pictures** go with it over people (sharpness -0.40, repeated pictures +0.47, both halves alike, *not planned*). Held together, only repeated pictures stay clear (+0.34, +0.08 to +0.58); movement -0.25 (-0.49 to +0.01) and sharpness -0.20 (-0.45 to +0.03) cannot be told apart. **Blur also makes the
  measured movement smaller**, since the lip points come from the same picture. So "little movement" may partly be "badly seen movement".
- Not mouth size, light or head turn. (Mouths are, if anything, larger in long stretches.)
- **Not speed:** people talk *slower* there (3.0 against 3.9 words a second).
- **Something before the mouth**, by eye: 11 of 68 long stretches, 1 of 68 controls; from very few people. One rater, labels written before the key was opened. Only 68 of the 292 control windows were looked at, so the picture group's share among the controls is slightly too low.
- **Not the labels:** in 433 true words, two recognizers that did not build the benchmark never heard the same other thing (0; 0 of 1,460 at right words); in 6 both differ, but not alike. **No benchmark error was found.** 3 of 64 clips look out of step, 6 of 162 with controls: no difference.

## 3. Lost or misled? Both, but first of all lost

Both Hush models, own long stretches (85, 521 true words, 25 people; 8-bit models here, so 53 of 218 free readings differ from the stored ones, and all numbers use the readings made here).

| True words given | Words in the stretch that come out right |
|---|---|
| up to the stretch | 5.0% (2.9 to 7.5) |
| and the first wrong word put right, the others | 15.4% (10.0 to 21.1); 4.4% before, so +11.0 (+5.1 to +17.4) |
| all words before each word | **33.8%** (29.9 to 37.9) |
| the same with a foreign person's video | 7.0% (4.6 to 9.2); own video at the same words 36.1% |
| *for comparison, words read right:* own video / foreign video | 96.4% / 6.8% |

- **Lost:** even with every word before it given, two of three words stay wrong. The video still helps (36% against 7%), but far less than elsewhere (96%).
- **Misled:** a stretch is not hopeless throughout. With the truth before them a third of its words are readable, and freely read they are lost because the words before are wrong.
- **Agreement with r6/speed** (one wrong word makes 0.03 further ones, -0.10 to +0.17): at *single* wrong words we find +0.10 (-0.05 to +0.27), 99 places: agrees. At the first word of a *long* stretch it is **+0.69** (+0.45 to +0.95), 85 places. So their number holds for the places it was measured at, not for long stretches. **Our 0.69 is
  an upper limit:** these places were picked *because* wrong words followed, so any second reading would look better.

## What follows

- Most to win lies in better evidence at these people and clips: a picture without repeated or blurred frames, larger movements, and training on that person. More voting and better labels win nothing here.
- An error chain costs something in long stretches, at most about 0.7 words each: some 60 of this reader's roughly 1,300 errors, if every first error could be found and put right. Finding it is the unsolved part.
- Untested: whether people with little lip movement read better when asked to move more. The "causes" session of `hush/study.py` asks that.

**Limits.** 22 people, five of them more than half of it. Observations, not experiments: only part 3 changes something and looks what happens. Everybody speaks aloud. Clips are those on whose text recognizers agreed, which leaves out rare words, so the words group is probably underrated. No variants were tuned; cut-offs from half A.
`eval/r7_long_*.py`, outputs `eval/r7_long/`.

My guesses beforehand: readers fail together (yes, but mostly by clip), labels under 5% (yes), nothing measured the largest share (**wrong**, 13%), far fewer words right with all true words than at single errors (**wrong**: 34% against 10%; a single error is a word the reader misses in spite of good
surroundings, so it is the harder word).

---

## Plan, written 2026-12-24 before anything but the number and length of the stretches was counted

Analysis only, on the open benchmark's dev part (258 clips, 55 people). Nothing is tuned, nothing is chosen for the app. No sentences and no looks are reported, only counts.

**Stretch.** True text and reading are lined up at the lowest cost (`eval/r7_signal_worth.py`). A stretch of errors is *long* if it has five words or more on either side. In the best reading (both Hush models + FLARE, 33.8% wrong) there are 68, with
524 errors over 433 true words, in 64 clips by 22 people; 11 of them are the whole clip. FLARE alone has 75, both Hush models 83.

**Control.** Every run of five or more words read right, cut into windows of five. Compared (a) with all long stretches and (b) inside clips that have both.

**Halves.** People are split in two by hash. Cut-offs come from the controls of half A only. The table is given for all, and for half B alone as a check. With 22 people the numbers are rough; intervals draw people anew.

**1. Where they sit.** Clips and people; overlap between the three readers: share of the vote's stretch words that lie in a long stretch of FLARE alone and of Hush alone, against what independent failures would give (the same stretches put at random places, clip lengths kept), and against
failures that depend only on the clip (put at random inside the *same* clips). The readers share training data and the vote is made of the other two, so FLARE against Hush is the cleaner comparison.

**2. Measured causes.** Word times come from the clip's own sound: the true text is aligned with wav2vec2. Each group gets cut-offs such that it flags **10% of half A's control windows**; what counts is how much more it flags in the long stretches.
- *Picture:* mouth width in source pixels, sharpness, light, head turn, repeated pictures, frames without a face, jumps of the crop, and something before the mouth (by eye: stretches and controls mixed, shuffled, without text or result in view).
- *Little movement:* how far the lips open and move, in mouth widths.
- *Speed:* words and sounds per second.
- *Words nobody expects:* surprise per word for Qwen2.5-0.5B with the true words of the clip before it; share of words under 10 uses per million; names and codes (capitals or mixed letters in the written form).
- *Labels:* two recognizers that did not make the benchmark (Whisper large-v3-turbo, wav2vec2 large) hear the clip. A word is a **label error** if both hear the same other thing there, *doubtful* if both differ from the text but not alike. Picture against sound: shift between lips and loudness (`r6_openbench_lag.py`),
  counted if over 0.2 s and clear.
- Group measures of a stretch are the mean over its time; worst single value for jumps.

**The table:** of the 524 errors, how many lie in stretches flagged by each group, by several, by none; beside it the same for the controls, and the excess over them. A flag is not a proof of cause.

**3. Lost or misled?** Reader: both Hush models with the app's search (`read_on`), on *its own* 83 long stretches, so that nothing has to be translated between readers. Of the true words in the stretch, how many come out right
(a) reading freely, (b) with the true words up to the stretch, (c) with the true words up to and including the first wrong one, (d) every word with all true words before it. For comparison (d) at the reader's single wrong words and at words it reads right.
(e) The test of r6/speed (`r7_idea_time.md`: one wrong word makes 0.03 further ones, measured at 95 *single* wrong words) repeated here: the reader's own first wrong word against the true one, then free reading; how many later words does the wrong one cost?
If (c) minus (b) is near 0, long stretches are many separate failures at one place, not a chain. If large, r6/speed's number does not hold for long stretches.

**Expected.** I guess: the readers fail at the same places far more than by chance; labels under 5%; nothing measured explains the largest share; (d) far below what single errors get.
