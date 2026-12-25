# Round 7: do lip readers read lips?

## How the round ended, 2026-12-25

| Question | Rule fixed beforehand | Outcome |
|---|---|---|
| **A reader that explains the video** (T2, `r7_generative.md`, `r7_opponents.md`) | wins on a planted shortcut or on new people, against the best opponent | **No.** Ten test people read once by both sides, the outcome computed by three programs. It wins neither. 27.7% of words wrong for a new person against 10.9% for a discriminative reader and 18.6% for a method of the 1990s. The idea ends. (Its reader is smaller, 101,000 trained numbers against 554,000; how much of the gap is size was not tested.) |
| The same on open vocabulary (T3) | prefers the better sentence clearly more often than chance | **No.** 49.7%, chance is 50%. |
| **Bits seen instead of words wrong** (T1, `r7_bits.md`) | passes its checks, and ranks systems otherwise than words wrong | **No.** It fails its own fifth check: the order of systems changes with the outside language model. |
| **Twelve ideas for a new principle** (second line, below) | survives a test and a search | **No**, none. |
| **Are look-alike letters alike?** (`r7_alike.md`, `r7_alike_grid.md`, `r7_halves_grid.md`) | above chance over people; the film that decides is found by swapping it | **They are not.** FLARE orders B/P and D/T rightly in 82.5% of pairs on GRID (33 people). For B and P, two readers follow the film just after the lips close, nearly all of it in the first 160 ms, and not merely the letter's length. Mouth and jaw together turn the answer, the mouth alone does not. |

**What can be kept.**
1. Finished lip readers tell B from P by sight, though textbooks call them alike on the lips; when and roughly where they see it is now known. *Limits:* letter names, spoken aloud and clearly, two corpora, readers that share training data. Whether GRID was among FLARE's training videos is not known. That P and B differ on the lips was measured before (Abel et al. 2011).
2. In the small world of T2 a planted language shortcut is real and cheap to cure: a reader that sees the whole sentence makes 12.5 points more errors where the rule is broken (8.1 to 17.2), one that sees 0.28 s to each side none (-0.6, -3.2 to +1.7), at nearly no cost on the other words. *Described, not a verdict: one seed for these two (the short view named beforehand, three seeds: -1.1, -3.4 to +1.1); fluent sentences may need the longer view.*
3. A discriminative reader trained on features normalised per person gains 1.9 points (0.4 to 3.5) from five silent clips of a new person without text; on pixels another method had been named, and five clips showed nothing with it. **It does not carry over to Hush's main model at webcams:** +1.05 points, slightly worse (-0.16 to +2.27; 54 people, three seeds, `r8_norm.md`).

**What was not found:** a new architecture or a new principle. The first bet lost, plainly.


## Change of course, 2026-12-24, before any result

**The model below is a revival, not a new principle.** Almajai, Cox, Harvey and Lan (ICASSP 2016) read lips by p(lip features | phoneme, person) with Gaussian HMMs times a language model, with a linear transform per person
fitted by likelihood. Thangthai's thesis (University of East Anglia, 2018) fits that transform for new speakers from the first reading, without text. Links and what was read: `r7_related.md` on r6/scout. A neural version may still
be useful, and its comparison goes on in the small (T2, with Gaussian HMM + fMLLR as a required opponent), but it does not carry the round any more.

**What carries it now: has lip reading become better at reading lips?** On the standard test (LRS3) the error of published systems fell to 12.8% within a few years. Part of that may be better sight and part better guessing: larger
language models, more text, longer context. The usual number, words wrong, cannot tell the two apart. Our own hint: FLARE with a 7B language model is far better alone in its paper (13.2 against 15.9%), but beside a vote that
has language already we could not find any gain (`r6_judge.md`).

*The measure.* Give every system the same strong outside language model and ask how much the system's evidence from the video still lowers that model's uncertainty about the true words, in bits per word.
What language could supply is then worth nothing; only sight counts. To be defined exactly, and tested on cases with a known answer, before any comparison:
- a system fed with foreign or blank video must score about 0 bits;
- a system with a stronger language model bolted on must not score more;
- blurring the video step by step must lower the score step by step;
- on random sentences with known entropy (Lombard Grid) it must respect the strict bound.

*The comparison.* Open lip readers of several years and families, on the same clips: words wrong beside bits seen. Then per condition (studio, webcam, unfamiliar people) and per sound.

*What would be known afterwards that is not known now:* how much of the progress is sight; how many bits the lips give at best so far, and how many a sentence needs; and whether the field's number rewards guessing.
The measure is not tied to lips: speech in noise and image-language models have the same problem.

*It fails if* the measure does not pass its four checks; or if bits and words wrong rank systems and conditions alike everywhere: then the old number was good enough, and we say so.

*What exists already (sceptic's search, 2026-12-24; what was read in full is marked in `r7_related.md`):*
- "Gains from large language models in lip reading are mostly language" is published: Jain and Harte, ICASSP 2026 (arXiv 2509.14880), inferred from words wrong with a frozen encoder.
- The headline exists for images: more accurate image-question models use the image less (Perceptual Score, NeurIPS 2021, arXiv 2110.14375).
- The nearest measure exists for sound, two months old: how much a word's probability falls when its stretch of sound is removed (arXiv 2610.33077). The formula "language bits minus system bits" is from translation (arXiv 2005.02354).
- **Left for us:** bits per word from the lips in running speech beyond a common language model; systems of several years on the same clips; the strict bound on Lombard Grid; and that the obvious definition is wrong.

*The obvious definition is wrong.* On invented data with a known answer, mixing a system with the outside language model credits it for its own language model: 1.16 bits reported where the video holds 0.38. Dividing out the system's own
belief without video first gave the right value in all 12 cases (`eval/r7_scout_bits_toy.py`, r6/scout).

*A trap:* later systems also saw more video. Hours of training stand beside every system, and "more bits" is not called "a better method" unless the hours are equal.

*How much this can be worth:* a careful measurement with a possibly surprising answer. It is not a new architecture and not a new formula.

**A second line, started now:** four sessions look, independently and from different sides, for a principle that is really new. Each idea comes with its nearest relatives, read, and with an experiment of at most three hours
that can kill it.

**Outcome of the second line, 2026-12-24 05:55 UTC: no new principle.** Twelve ideas from four sides; none survived both a test and a search of what is published. Two of them were not tested here: one was already published, the other mostly published and without data here. Each report names its limits; the searches were short.

| Side | Report (branch) | What is worth keeping |
|---|---|---|
| Time and computation | `r7_idea_time.md` (r6/speed) | Errors stay local: a wrong word makes 0.03 further ones. Most of what waiting brings is there 0.4 s after a word's end. |
| The signal | `r7_idea_signal.md` (r6/activity) | Lombard Grid's first word gives the letter away. Lip colour does not tell P from B. |
| People | `r7_idea_people.md` (r6/cohort) | Badly read people are also the badly filmed ones; a test decides between filming and mouth. |
| Human and machine together | `r7_idea_together.md` (r6/flare) | Under noise people move their lips clearly more, and three readers gain almost nothing. |

**What Round 7 stands on now:** look-alike sounds are told apart by finished lip readers (`r7_alike.md`: 69 to 74% where 50% is chance; other people, fluent speech and silent mouthing are open), the measure of how much is seen
(`r7_bits.md` on r6/silent, checks not finished), and the finding that for small generative readers a better explanation of the video goes with worse reading (`r7_generative.md` on r6/objective, one seed).

---

*Below: the first plan as it was written, with its corrections. Read it as history where it disagrees with the above.*

# First plan: a lip reader that has to explain what it sees

Written on 2026-12-24 before any number of this round exists. This is a bet on a new kind of model, not another vote.

## Where we stand, honestly

Rounds 1 to 6 made a better system from known parts: three published models vote, small fine-tuning adapts them to a person. WildVSR 31.7% is a good measurement of a combination. It is
engineering. No new architecture, no new principle. A reviewer would say so, and would be right.

## The question

A recent study (arXiv 2606.07435, read in full by the T1 team) reports that lip readers' errors on single words follow how frequent a word was in training (rank correlation up to 0.35) more than how visible it is
(0.22). That is indirect: it tests isolated words and never takes the video away from a model. So it suggests a reliance on language and does not measure it in running speech; T1 does. Our own results point
the same way: a language model with seven billion parameters adds nothing to the vote (`r6_judge.md`); untrained models fail on webcams and on silent mouthing.
Every strong lip reader today learns p(text | video). Such a model may ignore the video wherever language alone predicts the text. Nothing in its training forbids that.

**The idea: turn it round.** Learn p(video | text, person): how this mouth moves when it says these words. Read by asking which sentence explains the video best: p(video | text, person) x p(text).
- It cannot take the language shortcut: language is a separate factor, and every frame must be paid for.
- The person is a variable of the model, not a retraining: a few known sentences fix it.
- **Unlabelled silent video becomes usable by its own likelihood**, summed over what may have been said. p(text | video) has no such objective: a video without text says nothing about its weights.
  We tried the usual stand-ins (entropy, normalisation statistics) and they brought nothing.

## What is old in it

Reading by p(signal | text) is the classical noisy channel; hidden Markov lip readers of the 1990s and 2000s worked so and lost to discriminative networks. Exact-likelihood neural models of this kind exist for
speech synthesis (neural HMMs, OverFlow, arXiv 2211.06892). "Generative classifiers avoid shortcut solutions" (Li et al., ICLR 2025, arXiv 2512.25034) showed the principle for images and text classes.
New would be: that the language shortcut in reading speech is measurable, that a modern generative reader is free of it, and that it learns a new person from silent, unlabelled video. A first search
found no such lip reader. That is one search, not proof; a full one is part of the round.

Two limits, raised by the T2 team before any result:
- *Learning a new speaker from unlabelled signal by likelihood is old* in speech recognition: maximum likelihood linear regression did it for Gaussian-mixture HMMs in the 1990s, also without text (from memory;
  the sources are being collected). New can only be: for lips, with a neural model, summed exactly over texts, and against today's discriminative adaptation. The wording above claims no more than that.
- *The frozen front-end was itself trained as p(text | video).* So "cannot take the shortcut" holds only for what is learned on top of it. T2 therefore repeats its deciding test on features that never saw text
  (the mouth crop's own pixels, reduced by PCA). If the two disagree, the pixels count for the claim and the front-end for usefulness.

**Correction after the sceptic's first findings (still before any result; sources in `r7_related.md` on r6/scout).**
- *Parts called new above exist.* A person vector for unseen speakers learned from lip video by a generative model's likelihood (Kandala et al., Interspeech 2019), then given to a discriminative reader. Unlabelled lip video used
  through a text-to-lips model (DualLip, arXiv 2009.05784). A neural recogniser of sounds with exact likelihood (arXiv 2107.00730; single phones). Adapting without text by summing over it (Berg-Kirkpatrick et al.,
  ACL 2013, for old printed fonts). Nobody was found so far who reads lips by a modern p(video | text) x p(text), and adapts it so.
- *The shortcut argument is weaker than it was written.* The published result on shortcuts is about misleading features inside the input. Ours sits in the order of the words, which is the prior, and a wrong prior can be
  divided out of a discriminative reader. On invented data the generative reader falls just as deep when a planted rule never fails and both readers see the whole sentence. It helped only when the rule had
  exceptions (16% errors against 20% for the best opponent).
- *So the claim is now this, in order of weight:* (1) today's lip readers rely on language to a degree that can be measured in bits (T1); (2) a generative reader can learn a new mouth from silent video without text, better
  than today's adaptation (T2c); (3) it resists a language shortcut that has exceptions better than opponents that know the cure (T2b). If only (1) holds, the round yields a measurement, not a model.
- T2b compares both kinds of reader with the same view, once over the whole sentence and once over a short stretch. One more opponent: a discriminative reader trained together with a fixed language model,
  so that it is only rewarded for what language cannot tell it.

## Three tests, each able to end it

**T1. Bits (is there a shortcut, and how large?).** For each model and word: how much does the video change its belief, log p(word | video, words before) - log p(word | empty or foreign video, words before)?
Split every correct word into seen and guessed. On Lombard Grid the texts are random with known entropy, so there the information read from the lips has a strict lower bound in bits.
*Ends the claim if* the guessed share is small, or does not grow from studio to webcam to unfamiliar people.

**T2. Small world, everything controlled (Lombard Grid, 54 people, six-word sentences, exact grammar).** The same frozen features, the same people and about the same number of parameters for a
discriminative and a generative reader; people for training, tuning and testing are disjoint.
 a. *Matched:* who reads better? Expected: the discriminative one.
 b. *Planted shortcut:* training sentences in which some words predict others; test sentences where that is broken. Expected: the discriminative one falls, the generative one hardly.
 c. *New person:* 0, 1, 2, 5, 10 known sentences, and 0 to 50 sentences **without text**. Expected: the generative one gains more, and gains without text.
 Baselines must be the strongest we can build: for b, dividing by the training prior and balanced batches; for c, fine-tuning and self-training on its own confident readings.
*Ends the idea if* the generative reader wins neither b nor c against the best baseline, with an interval over people that excludes zero.

**T3. Open vocabulary.** A generative model of lip features given phonemes and person, trained on the open webcam video. Is its evidence new? On pairs of candidate sentences where the vote is wrong and
a better one is in its list (open benchmark, dev): how often does it prefer the better one? Chance is 50%. Then its value added to the vote, chosen and read on different speakers.
*Ends the open-vocabulary part if* the preference is not clearly over 50%.

T1 and T2 start now. T3 starts with a small model at once, because it is the likeliest to fail.

## Rules

- Each team works on its own branch (r6/objective, r6/subspace, r6/silent, r6/frames, r6/scout), in files named r7_*.
- Each test's plan, splits, baselines and number of variants are pushed before its results. Tuning people never appear in a test. Every failed variant is reported.
- A result counts only if a second session reproduces it with its own code.
- Data rules of round 6 stay: nothing licensed or spoken on GitHub, only counts. All weights of this round are for research.
- If T2 succeeds, a full-size model needs graphics cards. That is asked of the owner with the numbers in hand; nothing is rented before.

## What would make it serious

Not a lower number by itself. A claim others can use: *recognisers trained as p(text | signal) learn to guess, here is how much, and here is a model that cannot.* It would have to hold for three
model families, on public data, with strong baselines, and ideally in a second field (speech in noise, handwriting). Most such bets fail. A clean failure is published here like everything else.

**Two rules learned the hard way on 2026-12-24.** Three corrections by a fitted slope failed in one day, each because noise flattens the slope and the rest shows up as an effect. So: (1) choose a comparison that needs no correction (the same texts scored on both kinds of clips, so that language drops out);
(2) keep a control in every test that hides exactly the thing claimed, and try the calculation beforehand on invented scores with realistic noise, once with nothing to find and once with something planted.
