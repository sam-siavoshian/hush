# T1, "Bits": how much do lip readers see, and how much do they guess?

Test T1 of `r7_explain.md`. Everything down to "Results" was written and pushed on 2026-12-24 before any model had read a clip for it.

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

## Results

None yet.
