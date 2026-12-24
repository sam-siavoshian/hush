# T3: does a model that explains the video know something the vote does not? (open vocabulary)

Status: plan, written on 2026-12-24 before any model of this study was trained. Part of `r7_explain.md`.

## Question

When the vote (both Hush models + FLARE) picks a wrong sentence and a better one is in its list: how often does a generative model give
the video a higher probability under the better sentence? 50% is chance. If it is not clearly over 50%, this part ends.

## Model

p(features | phonemes, person), a hidden Markov model with neural parts and an exact sum over all alignments:

- **Features:** main model's front-end (before any context over time), frozen; 512 numbers a frame, minus the clip's mean; the first K
  principal components of the training talks, scaled to variance 1.
- **Text:** phonemes from CMUdict (BSD licence), letter rules for other words; an optional pause between words. A small network over neighbouring phonemes gives each state.
- **Moves:** each frame stays or goes 1, 2 or 3 states on; the chances depend on the state. (At 25 pictures a second many phonemes last one picture or none.)
- **Emission:** Gaussian, each component by itself; mean and variance from the state, the two previous observed frames and the person.
  It looks back at observed frames only, never at the alignment, so the forward algorithm stays exact.
- **Person:** a vector from the mean and spread of the clip's own features. It needs no text and is the same for both sentences.

## Data

- **Training:** the 2,757 clips (4.7 h, 192 talks) of `r6_deep.md`, nothing else. Reserved people, test events, r6/cohort's talks stay out.
- **Tuning:** r6/opentrain's held-out rooms, 36 talks, 559 clips. For 535 of them the reading of both untrained Hush models (r6_deep) has
  an error. Pair: the true text against that reading. All choices (stopping, variant) are made here.
- **The question itself:** open benchmark, dev part (258 clips, 55 speakers). Read once, with the one chosen variant. Its lists come from `eval/r6_judge.py lists`.

## Variants, six in all, each changing one thing

| | |
|---|---|
| base | K = 32 |
| k64 | K = 64 |
| noar | without the previous frames |
| noperson | without the person vector |
| two | two states a phoneme |
| lda | 32 directions that best separate the phonemes (linear discriminant analysis on base's own alignments of the training clips) in place of the principal components |

Each is trained until its likelihood on the tuning clips stops rising. **Chosen: the highest share of tuning pairs in which the true text wins** (mean over clips).
For comparison only: a discriminative phoneme reader (CTC) of about the same size on the same features, on the same pairs.

## Reading the question (open benchmark dev, once)

- **Pair:** the vote's sentence and the one with the fewest wrong words in its list, if that has fewer (the vote's own order decides between equals).
  Pairs with the same phonemes are left out and counted.
- **Raw share:** how often log p(video | better) > log p(video | chosen).
- **Corrected share:** the same after taking off the mean difference on the eight foreign videos nearest in length, by other speakers. It
  removes what the model likes about a sentence whatever the video shows, such as its length. On foreign videos alone the share is given too.
- **Control:** clips where the vote is right, against its best rival with an error: how often does the model prefer the right one?
- Shares by difference in the number of phonemes (better one shorter, equal, longer).
- 95% intervals over speakers.

**Rule.** Go on only if the raw and the corrected share both have their whole interval above 50%. Otherwise the open-vocabulary part ends here.
**Then:** vote + w x log p per frame, corrected and raw, w from 0 (the vote) and six values; chosen on nine tenths of the speakers, read on the rest,
as in `r6_judge.md`. It counts as a gain if the interval of the change lies below zero.

## Checks before anything is trained

Forward sum against brute force over all alignments; gradients finite; on made-up data from a known model the true text must win.

## Added on 2026-12-24, still before any result (from r6/scout's and r6/objective's comments)

The pairs are picked where the vote is wrong, so *any* second scorer with some independent knowledge will be right on more than half of them.
Over 50% is needed, but it does not show that the generative model is special. On the same pairs, both on tuning and on the open benchmark, these are therefore read too:

- **the phoneme reader (CTC)**: discriminative, about the same size, same features, same training clips;
- **what Hush already has:** each part of the vote's own score by itself (decoders, CTC, FLARE, language model), and the vote's score without the language model (open benchmark only);
- **duration alone:** a Gaussian for frames per phoneme from the training clips, nothing about the picture. Pairs of equal length are also given by themselves.

**What may be claimed.** Rule as above for going on. "Its evidence is of another kind" is only said if the generative model also beats the
phoneme reader on the same pairs (paired interval over speakers above zero), or, in the last step, still lowers the errors of the vote
when the phoneme reader is already in it: vote + v x reader + w x generative against vote + v x reader, all weights (six values and 0 each)
chosen on nine tenths of the speakers and read on the rest, on **all** clips, so harm on right clips counts.

Also counted: how often the best path skips a phoneme in which the two sentences differ (with one state a phoneme, a move of 2 or 3 can
jump over just the sound that matters).

Two things to keep in mind when reading the result: the front-end was itself trained as p(text | video), though it sees only five frames;
and with the person vector taken from the clip itself, log p is not an exact likelihood of the clip, which does not matter for comparing two texts on one clip.
r6/objective has a tested core of its own (`eval/r7_generative.py`, f307bed); the two are compared on random cases before results count.

## Changed on 2026-12-24, after the first tuning result, before the open benchmark was read

**The first model failed, and not because of the idea.** `base`, trained from a flat start, prefers the true text to the vote's wrong reading in 46.4% of
the 535 tuning pairs (raw; corrected 46.7%): chance. But it also hardly prefers the true text to an unrelated sentence of the same length by
someone else: 60.2% [55.5, 64.9], where the phoneme reader on the same features has 99.3% [98.4, 99.9]. So the features carry the sounds and the model does not use them.
Its alignments are broken: on 69 tuning clips its best path lies 5.0 states (median over frames) from the phoneme reader's, further than a straight line
through the sentence does (3.4). (An earlier version of this page gave long stays on one sound as the evidence. That was wrong: the reader's path has equally long ones, they are the speakers' pauses.)

**Repair (`--guide 8`).** In the first 8 passes the exact sum runs only over alignments within 3.5 phonemes of the phoneme reader's best path; after
that it is free. The reader serves training only; scoring a sentence stays the plain sum over all alignments, without the reader.

- `base`'s flat start is stopped as a variant. The five others are trained from the guided start, so six variants plus the failed one: **seven**.
- **New condition before the open benchmark may be read:** the chosen variant must prefer the true text to strangers' sentences of equal length in at least
  95% of the tuning pairs. If none does, the result is "could not train such a model here", not "its evidence is not new", and the benchmark stays unread.
- The way of choosing and the rule stay as they were.

## Second change on 2026-12-24, open benchmark still unread

The guided start helps at first (strangers: 77.4% after 4 passes) and is lost again: 64.7% [60.6, 68.6] at the end, while the likelihood of the tuning clips rises the whole time.
Against the vote's wrong readings: raw 51.6% [45.8, 56.9], corrected 51.6% [48.0, 55.6], no evidence either way. The condition (95%) is not met.
**Reason: learned by heart.** On *training* clips the same model prefers the true text to strangers' in 100% of 994 pairs. Its text network sees up to four states on
each side; such a stretch of sounds is nearly unique, so it can store the clip instead of the sounds.

**Repair:** a state sees only its own phoneme (`--context 0`) or also its direct neighbours (`--context 1`); 8 guided passes as before. The pass that is kept is the one with the
highest share against strangers' sentences (tuning, every fifth clip), not the highest likelihood; training ends after five passes without a better one.
The better of the two (tuning pairs, as before) becomes the new base for the other five variants. With the two failed ones: **nine variants**.

## Third and last change on 2026-12-24, open benchmark still unread

| tuning clips | strangers' sentences | vote's wrong reading, raw | corrected |
|---|---|---|---|
| `ctx0` | 66.7% [62.9, 70.1] | 46.7% [41.5, 51.8] | 49.9% [46.6, 53.1] |
| `ctx1` | 76.4% [72.1, 80.2] | 49.9% [44.1, 56.0] | 53.8% [49.9, 57.8] |

With the guide `ctx1` learns to hear pass by pass (62 to 82% on every fifth clip). In the first pass without it the share falls to 65% while the likelihood of
the tuning clips makes its largest jump. So the free sum finds alignments that explain the video better *without* the sounds: most of what changes in these features is not speech.
That is a property of the goal (likelihood of all features), not a fault of the program.

**Last round:** the guide stays on for the whole training (12 passes, `--context 1`); scoring stays free of it. On this base (`g12`) the five planned variants `k64`, `noar`,
`noperson`, `two`, `lda`; `lda` takes the phoneme reader's alignments, since the model's own are poor. **Ten variants with g12's five and the failed four.**
The condition of 95% against strangers stays. If none meets it this part ends here, with the benchmark unread. No further repairs.

## Last round on the tuning clips, and the choice (2026-12-24, open benchmark still unread)

Ten variants, 535 pairs (true text against the vote's wrong reading), intervals over 36 talks:

| variant | against strangers' sentences | raw | corrected |
|---|---|---|---|
| flat start | 60.2% [55.5, 64.9]* | 46.4% [41.5, 51.1] | 46.7% [43.1, 50.8] |
| guided start | 64.7% [60.6, 68.6] | 51.6% [45.8, 56.9] | 51.6% [48.0, 55.6] |
| `ctx0` | 66.7% [62.9, 70.1] | 46.7% [41.5, 51.8] | 49.9% [46.6, 53.1] |
| `ctx1` | 76.4% [72.1, 80.2] | 49.9% [44.1, 56.0] | 53.8% [49.9, 57.8] |
| `g12` (guide throughout) | 77.2% [72.4, 81.3] | 46.7% [41.4, 52.3] | 51.0% [46.5, 55.8] |
| **`noar`** | **95.9% [93.5, 97.7]** | 48.0% [43.5, 52.6] | 46.9% [42.9, 51.2] |
| `noperson` | 76.2% [72.1, 79.9] | 49.2% [44.6, 53.5] | 50.8% [46.8, 54.9] |
| `k64` | 69.8% [65.7, 73.7] | 50.1% [45.1, 54.8] | 52.9% [48.2, 57.6] |
| `two` | 77.3% [72.7, 81.5] | 47.5% [42.7, 52.0] | 49.2% [46.0, 52.1] |
| `lda` | 82.4% [78.7, 86.0] | 49.7% [44.9, 54.6] | 52.7% [48.5, 57.1] |

\* on 250 random clips, 969 pairs; the others on every second clip, 1,085 pairs.

Only `noar` meets the condition: looking back at the previous frames was what drowned the sounds. **Choice: `noar`.** The two rules
("highest raw share" and "at least 95%") would pick different models; read together they can only mean the highest raw share *among those that meet the
condition*, because a model that does not hear cannot answer the question. Written before the benchmark is opened. The tuning pairs give no reason to expect
more than 50% from it.
