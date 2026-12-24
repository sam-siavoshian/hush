# T1, "Bits": how much do lip readers see, and how much do they guess?

*The scripts, the log and the sums per clip (`eval/r7_bits*`) are on the branch `r6/silent`; so are the files of other studies named here on their branches.*

Test T1 of `r7_explain.md`. **The outcome is under "Report".** Everything above it was written and pushed on 2026-12-24 before any model had read a clip for it.

## What arXiv 2606.07435 already shows, read in full

Jain and Harte, "The Lipreading Gap" (June 2026). Three systems (Auto-AVSR in two sizes, AV-HuBERT, VSP-LLM) and people read 2,189 **single words** (MaFI).

- Errors go with training frequency more than with how clearly a word shows: |rho| 0.35 against 0.22 on average. Both are weak; the paper says so.
- A text-only n-gram given a word's first three phonemes gets 41% right, more than people (17%) and than the best model (35%). It is given true phonemes, so it
  shows how far language *could* go, not how far a model goes on it.
- Models and people fail on different words; models gain most on lip shapes people find hardest.
- Their own limits: single words only, no running speech. **They never take the video away from a model**, never measure information, and give no intervals.

So "errors follow frequency" is theirs. New here, if it holds: a measurement per word in running speech, inside the model; its change from studio to webcam; and a bound in
bits on texts of known randomness. I have not searched the wider literature; that search belongs to the round.

## Part A. Running speech: open benchmark, dev part

258 clips, 55 people (20 at studio or field cameras, 35 at webcams), about 3,300 words. Report, outside and sealed parts are not touched.

**Models:** Hush's main model, Hush's second model, FLARE Large (lips only). Each alone, attention decoder, 32-bit, no language model.

**A word's probability.** Every word is scored after the *true* words before it. A word is its pieces as the model's own tokenizer cuts it, plus "a new word starts
here"; the next word is taken given that. So the numbers are proper probabilities of the word in that spelling.

**With the video taken away,** four ways, because a model that never saw blank video may behave oddly there:

| Name | What the model gets instead |
|---|---|
| **mixture (the one that counts)** | 16 clips of other people, nearest in length. Their predictions are averaged, each weighted by how well it explained the words before. By the rules of probability this is the model's *own* belief about the next word when it does not know which video it has |
| foreign | the nearest of these 16 alone |
| still | the clip's middle picture, repeated |
| blank | plain grey |

For the two Hush models the app's own language model is given beside them as a reference; it never had a video.

**Bits seen** = log2 p(word | video, words before) - log2 p(word | video taken away, words before). It can be negative: then the video misled.

**Right, seen, guessed.** *Right*: after the true words before it, the model's first choice (greedy) is the word that was said. For right words:

- **Guessable share** = the average probability the model gives these words *without* the video. It is the share it would be expected to get by drawing from its language alone. It is an upper
  limit on what was really guessed: a word can be both predictable and seen. This is the main number.
- *Hard version:* the share whose first choice without the video is already the word.
- *In bits:* bits seen / bits needed (minus log2 of the probability without the video), summed over right words. The rest was supplied by language.

**Errors, split likewise.** The model's first choice h is not the word w. Compare the bits seen for each:

- *Language error:* the video spoke more for w than for h, and language turned it over. Reading by the lips alone would have had it right against h.
- *Sight error:* the video spoke more for h, or equally.

**Does it grow?** Guessable share of right words, webcam minus studio. The texts differ, and easier texts would look like more guessing, so next to it: the same share over *all* words, and
the **lift**, right words minus all words. A model that falls back on language when it sees less should show a growing lift.

**What explains errors?** For each model a logistic regression of "wrong" on five measures, standardised: how common the word is (wordfreq), how predictable it is (bits needed, mixture),
the share of its sounds that show on the lips (classes P F TH W U CH of `eval/r6_lattice_words.py`), how many dictionary words look the same (log2), its number of sounds. Each measure is
judged by what is lost in fit without it. Also the plain rank correlations, to stand beside the paper's.

**CTC separately.** Hush's two models also have a CTC head, which has no language of its own by design. Same bits, from CTC prefix probabilities; no first choice, so only bits are given.

**Left out beforehand:** number words (FLARE writes digits) and words without a dictionary pronunciation, the latter only from the regression.

**Intervals:** 95%, people drawn anew, 2,000 times.

**It ends the claim if**, for at least two of the three models, by the mixture: the guessable share of right words is under 10% at webcams, or the webcam-minus-studio change of the lift has an interval
that includes zero or lies below it. If the four ways of taking the video away disagree on this, the claim is called open, not shown.

**Number of variants:** 3 models x 4 ways, all reported; one definition each as above.

## Part B. Known randomness: Lombard Grid

54 people say six-word commands (CC BY 4.0, Zenodo 3736465): "bin blue at f two now". Front camera, plain voice, 24 sentences per person drawn with a fixed seed among those marked correct.

**The texts are not as random as the grammar suggests.** I checked the lists of all 2,691 correct sentences (text only, no model):

- Each slot alone is even: 2, 2, 2, 4.64, 3.32 and 2 bits, together 15.97.
- But the command and the letter depend on each other: 0.35 bits (by chance 0.02). Two other pairs are just over chance (0.07 and 0.01).
- So 15.97 would make the bound too high. Used instead: *strict*, 15.97 less the measured dependence of all fifteen pairs, chance part included; *likely*, 15.97 less only those three.
  What neither covers is a dependence of three or more slots at once that shows in no pair; the script tests this for the four small slots.

*Changed before any clip was read:* the first version of this plan took the entropy from how often two people got the same sentence. That is invalid here. Two pairs of people were given identical lists
of 50, and otherwise the corpus avoids repeats on purpose (1 other match, where chance alone would give dozens).

**The bound.** Information from the video about the text is at least H(text) minus the model's average surprise, -log2 q(sentence | video), for *any* q that sums to one over the
grammar. Here q is made slot by slot: after the true words before, the model's scores of the slot's 4, 4, 4, 25, 10 or 4 words are divided by their sum. A product of such steps sums
to one over all 64,000 sentences by construction. For FLARE a digit counts in both spellings ("two" and "2"), added up.

**Variants, all reported:** (1) raw scores; (2) **main:** score = a x log p(with video) - b x log p(without, mixture), a and b fitted on other people; (3) as 2 plus one offset per word, fitted on other
people. Fitting never sees the person tested, so each stays a valid bound; a better q only makes it tighter. In 2 the language can be taken out, which matters
because these texts are nothing like normal English.

**Reported:** bits per sentence of 15.97, per person, per slot (letter given the command counts 4.64 - 0.35), beside words right in the slot; models ranked by bits and by words right. The bits are
"from the video", which includes its length and timing, not only lip shapes.

## Changes before any result, 2026-12-24 04:30 UTC

After a review by the r7 sceptic (`r7_related.md` on r6/scout) and the coordinator. The first run of part A was stopped after its start and its files were deleted unread.

1. **The replacement clips are the same mix for everybody:** the 8 nearest in length from studio and the 8 nearest from webcams, always of other people. Else webcam clips would get weaker replacements,
   which disturb the language less, and "more guessing at webcams" could follow from that alone. Also reported: the 8 studio ones only and the 8 webcam ones only.
2. **A guessable share is not a fault.** A perfect reader guesses too when it sees little. The fault would be *more* trust in language than the evidence supports. So the deciding number is now
   **b**: rank words by a x log p(with video) - b x log p(without), a and b fitted. b = 0: language is used as it should be. b above 0: too much trust in language. Fitted for all, studio and webcam,
   intervals over people.
3. **The end criterion was too easy to pass** (any language model guesses more than 10%). New: *the shortcut is shown* only if b is above zero, interval included, at webcams for at least two of three models,
   and stays so with studio-only and webcam-only replacements. The app's language model's share on the same words stands beside the guessable share.
4. **Language errors get an expected value:** the share that would come out if the model's own probabilities were right. Only the excess counts.
5. "First choice without the video" is taken from the common word list below, not from a free search.
6. Part B also gets a reader that knows only the number of pictures, to show how much of the bits is length.

## Part C. One yardstick for different systems: bits beyond a common language model

### Definition

For each word i of a true sentence, with the true words before it:

- **L**, an outside language model, the same for all systems. It fixes the **list**: its 100 likeliest next words, plus one entry *anything else* that holds the rest. The list depends only on the words
  before, never on a system or on the true word. A true word that is not in the list counts as *anything else*.
- For each system m the probability of every entry with the video and without it (the 16-clip mixture of part A, the system's own belief). A word is all its pieces and its end, in the system's own
  spelling, so the size of the pieces does not matter. *Anything else* is one minus the sum.
- **Evidence** e(w) = log p_m(w | video, before) - log p_m(w | no video, before).
- q(w) proportional to L(w)^a x exp(b x e(w)), times c for *anything else*; a, b, c fitted on other people. The reference L' is the same without evidence: L(w)^a', times c', fitted on the same people.
- **Score = log2 q(true) - log2 L'(true)**, averaged over words. Unit: bits per word. Because the words before are always the true ones, the scores of a sentence add up to that of the whole sentence.

### Why this one

- *The plain mix* (system x L) credits a system for its own language model: 1.16 bits where the truth is 0.38 in the sceptic's toy. It is reported as a warning, not as the measure.
- *Whole sentences over a common list of candidates* would avoid word boundaries. But the true sentence is mostly not in any list, the list's length caps the bits, and whoever makes the list favours itself.
  Word by word, the list comes from L alone and the truth is always in it, if only as *anything else*.

### My own attack on it

1. **It is not purely "information in the video".** On average the score is what the video tells, plus what the system corrects in L', minus what is lost by a poor q. Dividing by the system's own belief and
   fitting L' the same way should remove the middle part; check 2 below tests that.
2. **The belief without video is an estimate** from 16 clips, and no system was trained for it. An error there enters as noise or as language. Checked with 8 studio, 8 webcam, still and blank.
3. **Anything else** hides which rare word was seen. All systems lose there, but one that is good at rare words loses more. Reported: the share of true words in the list, and the score on listed words alone.
4. **A lower bound only.** A badly calibrated system gets fewer bits than it sees. One a, b, c per system repairs scale, not shape.
5. **The words before are given.** Real reading has to live with its own mistakes. That is left out on purpose: it is what words wrong measures.
6. **Few people:** 55. Everything is paired and drawn over people.

### Checks, in this order, before any comparison of systems

| | Check | Passes if |
|---|---|---|
| 1 | another person's clip, a still picture or blank instead of the video | bits at most 0.05 and interval not above 0.1 |
| 2 | a stronger language model G inside the system: p_m x G^0.5 with and without video, L being weaker than G | bits move by at most 5%; the plain mix is shown beside it |
| 3 | video blurred with 1.5, 3 and 6 pixels (of 96) | bits fall at every step, interval of each difference below zero |
| 4 | Lombard Grid | bits stay under the entropy, on the same kind of q |
| 5 | outside model of three strengths: word frequencies alone, Qwen2.5-0.5B, Qwen2.5-1.5B (Apache-2.0) | bits may fall, the order of the systems stays |

L is Qwen2.5-1.5B where nothing else is said; in check 2 it is the 0.5B one and G the 1.5B one. The list is always that of the 1.5B model. L's words are those it writes as one piece, plus common short forms
(it's, don't); others are *anything else*. That makes L a little weaker than it could be, the same for all.

If check 1 or 2 fails, no systems are compared.

**Added at 04:35 UTC, before any result,** after the sceptic showed on invented data (`r7_scout_mix_toy.py`, r6/scout) that the 16-clip estimate can favour a system: too few clips punish
systems that see well (bits too low), and a bonus for language of 12 to 22% can return where the view is poor.

- Every system also gets its bits with 4 and 8 of the 16 clips, and the number of clips that really count (1 / sum of squared weights). **Nothing is said about two systems that differ by less than either
  one changes from 8 to 16 clips.**
- Check 2 is repeated on video blurred with 3 pixels, with the same pass mark. A pass on sharp clips alone does not count.
- Check 1 shows that nothing leaks in, not that the estimate is good: the fitted weight can go to zero.

### Then the deciding question

Do bits predict something words wrong cannot? The plan's test is the order of systems on Grid's unusual texts. With three to five systems that is an anecdote, and it cannot be done per person: Grid's people
and the benchmark's people are different. It is shown as such. **The deciding test uses the same people** (changed at 04:35 UTC, before any result):

- Every person's words are split by L into expected and unexpected, at the middle of all words. People with at least 10 words on each side count, for each system.
- **To predict:** the share of wrong words among a person's *unexpected* words, for that system. *Wrong* is counted after the true words before, so that both sides see the same situation; once more with free
  reading.
- **From the expected words only:** (i) words wrong; (ii) bits; (iii) words wrong and bits; (iv) words wrong and the system's plain log-probability of the true words with video. (iv) is the real opponent: it
  is as fine a number as bits and needs no outside model.
- Straight-line fits on all people but one, tested on that one, all systems together, weighted by words. Score: share of the variance explained on left-out people.
- **Bits are worth something only if (iii) explains at least 0.03 more than (i) and than (iv), with both intervals (people drawn anew) above zero.** Otherwise bits measure nothing useful that a simpler number
  does not, and that will be the result.
- The split uses the same L that is inside the bits. So it is repeated with a split by word frequency alone; if that changes the answer, the answer is "open".

## Report (24 December 2026, five systems)

**Bits per word do not earn a place as a yardstick for lip readers.** With five systems they fail the test fixed beforehand in all four versions, and they cannot rank systems a few percent apart. **No shortcut at webcams in the three
models tested for it.** 258 clips of the open benchmark's dev part, 55 people, 3,297 words, people speaking aloud. Intervals are 95%, people drawn anew. Details and history are under "Results, in the order they came".

### 1. The yardstick: bits per word beyond an outside language model

| System | Outside: word frequencies | Qwen2.5-0.5B | Qwen2.5-1.5B | Words wrong, true words before | Words wrong, free reading |
|---|---|---|---|---|---|
| Hush main | 3.39 | 2.68 | 2.59 [2.37, 2.79] | 28.0% [24.1, 32.2] | 37.8% [32.3, 43.9] |
| Hush second | 3.32 | 2.74 | 2.65 [2.42, 2.86] | 25.8% [22.0, 30.2] | 35.2% [30.1, 40.6] |
| FLARE Large, lips only | 3.46 | 2.79 | 2.70 [2.47, 2.92] | 25.4% [20.8, 30.4] | 32.4% [26.2, 38.6] |
| ViSpeR | 3.17 | 2.49 | 2.41 [2.17, 2.64] | 35.3% [30.6, 40.6] | 47.7% [41.3, 54.4] |
| BRAVEn | 3.04 | 2.50 | 2.41 [2.18, 2.60] | 29.4% [25.5, 33.9] | 38.3% [32.7, 44.3] |

ViSpeR and BRAVEn were read on another machine; only sums per clip came here. ViSpeR's weights are for research only: they are neither shipped with Hush nor stored in this repository. Neither are BRAVEn's.

- **It fails its own fifth check: the order of the systems turns with the outside model.** Hush's two models change places when it is plain word frequencies. ViSpeR and BRAVEn do so as well, though their differences are within
  chance. So bits seen must not be used to compare systems whose gap is a few percent; under 5%, nothing was to be claimed, and that covers every gap among Hush main, Hush second and FLARE.
- **Larger gaps hold.** Hush's two models and FLARE are above ViSpeR and BRAVEn with every outside model, by 0.15 to 0.41 bits, all six intervals above zero each time (one gap, second - ViSpeR with word frequencies, is 4.5% and
  so under the limit). It is no surprise that better readers come out on top; words wrong says the same in five of the six pairs, and nearly so for main - BRAVEn (1.4 points fewer [0.0, 2.9]).
- **It misses a difference that plain counting sees.** BRAVEn gets 5.9 [3.6, 8.6] points fewer words wrong than ViSpeR, with the same number of bits (difference 0.006 [-0.089, 0.098]).
- It passes the others: no bits without a real video, at most 4.3% gained from a strong language model hidden inside a system, and fewer bits with every step of blur. On Lombard Grid, where the randomness of the texts is
  known, the main model reads 13.2 [12.9, 13.5] of 15.4 bits, under the ceiling as it must be. Only the main model's Grid is given here. These
  other checks were run for Hush's two models and FLARE (Grid: main only), not for ViSpeR and BRAVEn.
- **It fails the deciding test.** Do bits on a person's expected words help to predict that person's errors on unexpected ones? Needed: 0.03 more explained variance than *both* opponents, intervals above zero.

| Errors counted | Expected words chosen by | Gain over words wrong | Gain over words wrong + the system's own log-probability |
|---|---|---|---|
| true words before | outside model | 0.064 [0.003, 0.121] | 0.020 [-0.052, 0.099] |
| true words before | word frequency | 0.006 [-0.016, 0.027] | -0.028 [-0.067, 0.006] |
| free reading | outside model | -0.001 [-0.027, 0.014] | -0.002 [-0.030, 0.021] |
| free reading | word frequency | -0.002 [-0.005, 0.001] | -0.012 [-0.040, 0.008] |

**Verdict, five systems together: it fails, in all four versions.** The last column is under 0.03 and its interval includes zero every time. Nor does any system pass by itself in any version (all in the log). Bits do add something
to words wrong alone in the first row, where the same outside model picks the expected words and is inside the bits; that is gone in the other three. The intervals are wide (43 or 44 people), so a small use of bits is not disproved;
it is just not shown. So: count words wrong, and add the system's own log-probability if one number more is wanted. Both are cheaper.

### 2. Seen or guessed

| | Hush main | Hush second | FLARE Large |
|---|---|---|---|
| Bits that right words needed and got from the video | 94.5% [93.6, 95.2] | 94.7% [93.9, 95.4] | 94.1% [93.2, 94.8] |
| Guessable share of right words, all | 9.8% [8.9, 10.7] | 11.5% [10.4, 12.6] | 10.0% [9.1, 10.9] |
| the same at webcams | 10.4% | 11.9% | 10.7% |
| b at webcams: too much trust in language (0 = none) | 0.01 [-0.03, 0.05] | -0.01 [-0.06, 0.04] | 0.05 [-0.01, 0.10] |

- **No shortcut at webcams in three models**, measured with the true earlier words given, and for models whose training by likelihood itself pushes b towards 0. The test can find the fault: with 10% extra language planted,
  b is 0.11, 0.09 and 0.15 on all clips.
- "Seen" means what the video adds to the system's own language belief. The guessable share is an upper limit on guessing, not proof of it: a word can be both predictable and seen.
- The share rises a little faster for right words than for all words at webcams (lift +1.6 to +1.8 points, all intervals above zero). An ideal reader does that too when it sees less, so it is no fault.
- **Unplanned finding, against the claim, not a new claim:** FLARE trusts language slightly too much over all clips (b 0.07 [0.03, 0.13]), and it does so in *studio* clips (0.19 [0.07, 0.33]), where it sees most.

### 3. What goes with errors

"The Lipreading Gap" (arXiv 2606.07435) found on single words that errors follow how common a word is more than how visible it is. In running speech, for all three models:

- How common a word is goes with errors on its own (rank correlation -0.13 to -0.15), but **adds nothing once it is known how predictable the word was there** (at most 0.05% of the deviance lost without it).
- Predictability by the model's own language is the strongest of the five (4.5 to 5.7% lost without it). It comes from the same model whose errors it explains, so part of the link is built in.
- The share of sounds that show on the lips still counts (0.8 to 1.1%). The number of look-alike words does not (0.00 to 0.01%).
- All five together explain only about 10%. Most of what makes a word go wrong is not in this list.

This does not contradict the paper: its words stood alone, where being common and being predictable are nearly the same thing.

### 4. Limits

- 55 people, speaking aloud, English, clips whose text speech recognizers agree on. Nothing here is about silent speech.
- The true words before are given everywhere except in free reading. Free reading is a bare decoder; it is not the app's accuracy.
- "Without video" is a mix of 16 other people's clips, of which only 3 to 4 carry the weight. From 8 to 16 clips the bits change by 0.02 to 0.03.
- Two machines built slightly different word lists. It does not matter: the main model on the same 40 clips (513 words) with either list gives the same words wrong, and bits that differ by less than 0.0001 per word
  ([-0.0001, 0.0001]; at most 0.02 in any clip). Every gap between systems above is far larger.
- Five systems is few, and they differ in size and training. What makes one better than another was not studied here.

### Not done

Lombard Grid for Hush's second model and FLARE was planned. The second model's reading was stopped at 401 of 1,291 sentences and nothing of it has been looked at; FLARE's has not started. It changes no verdict.

## Results, in the order they came

**Interim, 2026-12-24 06:48 UTC: Hush's main model only. Two models are still being read, so nothing is concluded yet.** All numbers: `eval/r7_bits_results.log`.

| Hush's main model | All | Studio | Webcam |
|---|---|---|---|
| Right after the true words before | 72.0% | 86.0% | 66.1% |
| Bits right words needed that came from the video | 94.5% [93.6, 95.2] | 96.8% | 93.0% |
| Guessable share of right words | 9.8% [8.9, 10.7] | 8.9% | 10.4% |
| the same for the app's language model | 10.5% | 9.2% | 11.2% |
| **b, too much trust in language (0 = none)** | **0.02 [-0.01, 0.06]** | 0.06 [-0.03, 0.14] | 0.01 [-0.03, 0.05] |
| Errors where language overturned the lips, beyond an ideal reader | -0.3 points [-2.5, 1.6] | 1.8 [-3.1, 6.8] | -0.6 [-3.0, 1.4] |

**This model shows no language shortcut: b = 0.02 [-0.01, 0.06], measured with the true earlier words given, and for a model whose training by likelihood itself pushes b towards 0.** It leans on language as
much as the evidence calls for, at webcams too. The lift does grow at webcams (+1.6 points [0.8, 2.4]), but an ideal reader does that as well.

**Could the test have failed? Yes.** *Added after the result, at the coordinator's request:* the fault was planted into this model's stored answers, by multiplying in extra language with every video, and its
belief without video was then estimated anew from the planted answers.

| Planted | b, all | b, webcam | Errors where language overturned the lips, beyond an ideal reader |
|---|---|---|---|
| nothing | 0.03 [-0.01, 0.06] | 0.01 [-0.03, 0.05] | -2.5 [-6.5, 0.8] |
| 10% more of its own language | **0.11 [0.07, 0.15]** | 0.09 [0.05, 0.13] | 0.8 [-2.7, 4.0] |
| 30% | **0.24 [0.20, 0.27]** | 0.22 [0.18, 0.25] | 3.7 [1.0, 6.4] |
| 50% | **0.33 [0.30, 0.37]** | 0.31 [0.28, 0.35] | 9.0 [5.9, 11.9] |
| 30% of the outside 1.5B model | 0.12 [0.09, 0.15] | 0.11 [0.08, 0.14] | 0.6 [-2.6, 3.6] |

Arithmetic says b should be x / (1 + x) for a planted share x: 0.09, 0.23, 0.33. So b finds a fault of 10%. The count of overturned errors is much blunter: it needs 30% of the model's own language, and it misses
foreign language of that size. (Here the first choice is taken from the list, not from a free search, which is why the first row differs a little from the table above.)

**Checks for the yardstick, main model**

| Check | Result | Passed |
|---|---|---|
| 1. Other person's clip, still, blank | 0.00 bits each, largest upper limit 0.001 | yes |
| 2. Stronger language model inside, sharp / blurred | +0.9% / +1.0% at G^0.5 | yes, but too easily: the plain mix hardly moved either |
| 2, harder, *added after seeing that*: word frequencies outside, the 1.5B model inside | +2.2% sharp, +2.4% and +3.4% blurred; at most +4.3% for G^1 | yes, with a small bonus for language left |
| 3. Blur 1.5, 3, 6 pixels | 2.59, 2.53, 2.34, 1.66 bits, every step down | yes |
| 4. Lombard Grid | 13.2 [12.9, 13.5] of 15.4 bits | yes |
| 5. Outside models | 3.39 (word frequencies), 2.68 (0.5B), 2.59 (1.5B) | order needs a second system |

Bits beyond the outside model: 2.59 [2.37, 2.79] per word, of 3.91 that the outside model still needs; studio 3.15, webcam 2.35. With 4, 8, 16 clips: 2.53, 2.57, 2.59, though only 3.1 of the 16 clips carry
the weight on average. The plain mix would say more: 4.38 instead of 3.39 with word frequencies outside.

**Two machines, two word lists (24 December, 07:59 UTC, before any second system).** BRAVEn and ViSpeR are read on another machine, where the outside model gives slightly different lists. The true word is in the list
equally often (2,621 of 3,320), and the outside models need the same number of bits to two decimals, but the lists are not identical. The likely cause is rounding at half precision on another processor; that is not proven.
Each machine therefore computes the bits with its own lists, and only sums per clip travel (`r7_bits.py sums`, then `compare` and `decide`; no texts). Before systems from two machines are compared, 40 clips of the main
model are to be read with the other list as well: a difference between systems smaller than that change is not claimed.

**Seen early.** While checking that the deciding test gives the same output from these sums, I saw it for the main model alone (43 and 44 people). The rule was fixed beforehand and stays as it is. With expected words chosen by
the outside model, words wrong plus bits explain 0.171 [0.048, 0.300] more than words wrong alone, and 0.080 [-0.089, 0.280] more than words wrong plus the model's own log-probability. Chosen by word frequency: 0.023
[-0.014, 0.066] and -0.040 [-0.103, 0.014]. So this model alone does not pass. The verdict waits for all systems.

**Free reading, fixed at 08:01 UTC before any such run.** The plan left open what "free reading" is. It is this, for every system alike: the system's own attention decoder, without CTC head, app language model or beam. It picks
the likeliest next word (piece by piece, the same routine as "right after the true words before"), adds it to what it has read, and goes on until it chooses the end, or until it has one word per 5 pictures (5 words a second).
The reading is lined up with the true words with the fewest changes; on ties a replaced word comes before a missing one, and that before an extra one. A true word is wrong if it is replaced or missing. Extra words are
reported, not used. In the repeat of the deciding test, words wrong come from the free reading on both sides, in (i), (iii), (iv) and in what is predicted; bits and log-probability stay as they are. The pass mark is the same.
This is not the app's accuracy, which has a beam, two models and a language model.

### Second model, 2026-12-24 09:00 UTC (two of my three models; FLARE is still being read)

**1. The shortcut claim ends here.** It needed b above zero at webcams, interval included, for at least two of three models. Two have now missed it, so FLARE cannot change that.

| b at webcams (0 = no fault) | Mixture | Studio clips only | Webcam clips only |
|---|---|---|---|
| Hush second | -0.01 [-0.06, 0.04] | -0.03 [-0.07, 0.02] | -0.01 [-0.06, 0.04] |
| Hush main | 0.01 [-0.03, 0.05] | -0.01 [-0.04, 0.02] | 0.01 [-0.03, 0.06] |

As for the main model, this holds with the true earlier words given, and training by likelihood itself pushes b towards 0. On all clips the second model has b = 0.00 [-0.04, 0.05]; with 10%, 30%, 50% more of its own language
planted, the test finds 0.09 [0.05, 0.14], 0.22 [0.19, 0.26], 0.32 [0.29, 0.36]. The second model is right after the true words at 74.2% (studio 88.6, webcam 68.0); the guessable share of its right words is 11.5% [10.4, 12.6]
(app's language model 10.4%); 94.7% [93.9, 95.4] of the bits its right words needed came from the video.

**2. The yardstick cannot rank these two models.** Bits per word beyond the outside model, main minus second, on the same words:

| Outside model | Main | Second | Main - second |
|---|---|---|---|
| Word frequencies | 3.388 | 3.322 | +0.065 [-0.004, 0.129] |
| Qwen2.5-0.5B | 2.683 | 2.736 | -0.053 [-0.095, -0.006] |
| Qwen2.5-1.5B | 2.591 | 2.654 | -0.063 [-0.105, -0.016] |

The order turns with the outside model, so **check 5 fails** as written, though the first interval includes zero. The difference (2.4%) is also below the 5% under which nothing was to be claimed. Plain words wrong does tell them
apart: the main model makes 2.2 [1.1, 3.2] points more errors after the true words. Checks 1 to 3 pass for the second model (0.00 bits without real video; +0.9% and +1.1%, harder at most +3.1%; 2.65, 2.58, 2.39, 1.74 bits
with blur). Check 4 waits for its Grid reading. With 4, 8, 16 clips: 2.63, 2.63, 2.65.

**3. The deciding test, both models together (interim).** Extra share of the variance explained on left-out people; needed: at least 0.03 in both columns, both intervals above zero.

| Errors counted | Expected words chosen by | Bits + words wrong, over words wrong | over words wrong + own log-probability |
|---|---|---|---|
| after the true words | outside model | 0.153 [0.051, 0.273] | 0.045 [-0.105, 0.217] |
| after the true words | word frequency | 0.007 [-0.017, 0.034] | -0.042 [-0.105, 0.006] |
| free reading | outside model | 0.004 [-0.040, 0.036] | -0.009 [-0.065, 0.039] |
| free reading | word frequency | -0.002 [-0.009, 0.004] | -0.027 [-0.079, 0.013] |

It passes in none of the four. Bits do beat words wrong alone in the first row, where the same outside model picks the expected words and is inside the bits; that gain is gone in the other three. The verdict still waits for FLARE,
BRAVEn and ViSpeR. In free reading, main gets 37.8% of the true words wrong (10.5 extra words per 100), second 35.2% (9.1); not the app's accuracy.

### All three of my models, 2026-12-24 10:40 UTC (BRAVEn and ViSpeR still to come)

**1. The yardstick does not rank systems whose gap is a few percent.** Bits per word beyond the outside model, same 3,297 words, 55 people:

| Outside model | Hush main | Hush second | FLARE Large | Main - FLARE | Second - FLARE |
|---|---|---|---|---|---|
| Word frequencies | 3.388 | 3.322 | 3.458 | -0.071 [-0.159, 0.021] | -0.136 [-0.244, -0.028] |
| Qwen2.5-0.5B | 2.683 | 2.736 | 2.787 | -0.105 [-0.178, -0.028] | -0.052 [-0.136, 0.042] |
| Qwen2.5-1.5B | 2.591 | 2.654 | 2.703 | -0.112 [-0.185, -0.037] | -0.049 [-0.126, 0.039] |
| Words wrong after the true words | 28.0% | 25.8% | 25.4% | 2.6 [0.9, 4.3] points | 0.5 [-1.1, 2.0] points |

FLARE is first with every outside model, but the two Hush models change places, so check 5 stays failed. Every gap is under the 5% below which nothing is claimed. Which pairs come out as different also depends on the outside
model. FLARE passes checks 1 to 3 (at most 0.006 bits without real video; +0.5% and +0.6%, harder at most +2.6%; 2.70, 2.65, 2.47, 1.83 bits with blur).

**2. The deciding test, my three models together.** Needed: at least 0.03 in both columns, both intervals above zero.

| Errors counted | Expected words chosen by | Bits + words wrong, over words wrong | over words wrong + own log-probability |
|---|---|---|---|
| after the true words | outside model | 0.085 [0.014, 0.158] | 0.005 [-0.100, 0.121] |
| after the true words | word frequency | 0.010 [-0.017, 0.040] | -0.031 [-0.075, 0.006] |
| free reading | outside model | -0.002 [-0.033, 0.018] | -0.011 [-0.052, 0.026] |
| free reading | word frequency | 0.000 [-0.007, 0.008] | -0.024 [-0.069, 0.006] |

It passes in none of the four. The verdict waits for the other two systems, as written. In free reading FLARE gets 32.4% of the true words wrong (9.2 extra words per 100), against 35.2% and 37.8%.

**3. FLARE does lean a little too much on language, about as much as 7% planted extra would look.** b on all clips: **0.07 [0.03, 0.13]** (8 webcam clips as the replacement 0.08 [0.04, 0.13], 8 studio clips 0.04 [0.00, 0.09]).
It sits mostly in studio clips, 0.19 [0.07, 0.33], the opposite of "language takes over when little is seen". At webcams it is 0.05 [-0.01, 0.10] with the mixture (1,000 draws; 200 draws gave 0.00 as lower end), and with studio clips alone the interval includes zero (0.02 [-0.03, 0.07]). So FLARE does not meet the rule for the shortcut at webcams either,
and the claim stays closed: none of the three models shows it there. The count of overturned errors shows no excess (-0.2 points [-2.6, 2.2]), but that count is blunt. The Hush models have b = 0.02 and 0.00 on all clips.
With 10%, 30%, 50% more of its own language planted, FLARE's b is 0.15, 0.29, 0.38. The limits are as before: true earlier words given; training by likelihood pushes b towards 0.

### Five systems, 2026-12-24 14:55 UTC

The sums for ViSpeR and BRAVEn arrived. First the machine check, then the comparison, then the deciding test, with nothing changed in the rules. The numbers are in the report above; every pair and every system alone is in the log.
