# A corrector trained on how lip reading goes wrong (round 6, r6/corrector)

Status: in progress. Numbers below are filled in as they are measured; see `eval/r6_corrector_results.log`.

## Question

About half of the sounds of English share their lip shape with another, so language knowledge has to fill in what
the camera cannot see. Today that knowledge is the beam search's language model (trained on TED-style text) and, with
`--context`, an untrained Qwen2.5-0.5B that re-ranks the 10 best sentences. An untrained general LLM "fixing" sentences
did nothing. Does a small model trained on how lip reading goes wrong do better? And is the beam's language model wrong
for dictation?

## Data

- **Dictation-style text** (`eval/r6_corrector_text.py`), split by document (2% dev, 2% test, `eval/r6_corrector_split.py`):
  SODA social chat (CC BY 4.0, 1.58M sentences), WildChat user turns (ODC-BY, English, non-toxic, 267k), OpenAssistant
  prompts (Apache 2.0, 30k), Dolly (CC BY-SA 3.0, 45k). Upper case, words and apostrophes, 3-20 words. No real e-mail
  corpus with a clear licence was used; SODA stands in for messages, WildChat/OASST for questions and technical chat.
- **Real video**: the open benchmark's dev part (`eval/openbench.py`, branch r6/openbench): 92 clips, 15 speakers,
  1200 words, 73 from FOSDEM 2021 talks (CC BY 2.0 BE, webcams) and 19 NASA (public domain). 87 clips have the true text
  before them. It is small: a change has to be about 2-3 points to be seen.
- **Leak check** (`eval/r6_corrector_leak.py`): no dev sentence is in the training text; the 6-word runs they share are
  stock phrases ("THANK YOU SO MUCH FOR INVITING").

## Q3: is the beam's language model wrong for dictation?

The beam adds a 16-layer word-piece language model (Auto-AVSR `lm_en_subword`) at weight 0.3.

**Text loss.** On held-out dictation-style sentences it scores 4.53 nats per word on chat (SODA), 6.37 on assistant
prompts (OASST), 7.02 on WildChat, 6.40 on Dolly. Continuing its training on the training part of the same text
(`eval/r6_corrector_lmtune.py`: Adam, learning rate 5e-5, 48 sentences a step, 500 steps = 24k sentences, 18 CPU
minutes) lowers that by 0.35 / 0.51 / 0.59 / 0.31 nats per word (intervals ±0.03-0.05). So the text is clearly out of
its domain, and a CPU-sized fine-tune moves it. The model used below ran 1500 steps (72k sentences, about 1.5 CPU hours).

**In the beam, on real video** (`eval/r6_corrector_redecode.py`: openbench dev, the same encoder outputs decoded again,
only the LM and its weight changed; `eval/r6_corrector_score.py`). Base = the app (shipped LM, weight 0.3), 46.58%.

| LM in the beam | weight | WER | change | 95% interval (sentences) | 95% interval (speakers) | fluent-but-wrong | better / worse |
|---|---|---|---|---|---|---|---|
| shipped | 0.4 | 49.42 | +2.83 | +0.52 to +5.33 | -0.36 to +5.27 | 40.75 | 10 / 23 |
| shipped (app) | 0.3 | 46.58 | | | | 38.00 | |
| shipped | 0.2 | 43.58 | -3.00 | -5.69 to -0.92 | -4.88 to -1.30 | 35.67 | 24 / 9 |
| shipped | 0.1 | 42.83 | -3.75 | -7.73 to -0.50 | -7.73 to -0.21 | 34.42 | 27 / 15 |
| none | 0.0 | 42.08 | -4.50 | -8.42 to -1.27 | -8.17 to -1.41 | 34.17 | 32 / 17 |
| fine-tuned | 0.4 | 46.17 | -0.42 | -2.44 to +1.61 | -3.49 to +1.60 | 37.25 | 17 / 18 |
| fine-tuned | 0.3 | 45.33 | -1.25 | -3.43 to +0.62 | -2.52 to -0.25 | 36.50 | 15 / 11 |
| fine-tuned | 0.2 | 43.33 | -3.25 | -6.35 to -0.83 | -6.73 to -0.51 | 34.75 | 23 / 12 |
| fine-tuned | 0.1 | 42.25 | -4.33 | -8.33 to -1.08 | -7.80 to -1.43 | 34.25 | 29 / 15 |
| half shipped, half fine-tuned | 0.3 | 45.83 | -0.75 | -2.71 to +0.87 | -2.60 to +0.93 | 37.08 | 11 / 14 |

Ten variants, all on dev. Fluent-but-wrong: wrong or added words that do not look like the word mouthed, per 100
reference words (a word "looks like" another if their mouth-shape strings differ in at most one shape in three).

What it says: on this video (technical talks from webcams, NASA interviews) the external language model does harm at the
app's weight; less is better, and none at all is best. Training it on dictation text helps a little at a fixed
weight (-1.25 at 0.3), but much less than turning it down, and at low weight the two are the same. The attention
decoder already carries a language model of its own (trained on the same kind of text), so the external one mostly adds
a second vote for TED phrasing; when the lips are poorly seen that vote writes fluent sentences that were not said
(fluent-but-wrong 38.0 → 34.2 per 100 words without it).

Caveat: weight 0.3 was chosen on LRS3 (TED), where the language model matches the test text. Lowering it may cost
there; `--lrs3 300` of `eval/r6_corrector_redecode.py` measures that on the coordinator's machine.

## Q1: a synthetic lip channel (making training pairs without video)

`eval/r6_corrector_channel.py`. The real decoder's errors come from its language prior filling in what the lips do not
show, so the channel imitates that mechanism instead of copying error tables:

1. Truth → phonemes (CMU pronouncing dictionary, BSD licence; stress removed). Sentences with a word it lacks are
   skipped (16% of dictation sentences: mostly names and typos), which biases the training text against names.
2. What the camera saw: each phoneme is swapped with a probability that depends on how alike the two look (15 mouth-shape
   classes: same class likely, neighbouring classes less, others rare), dropped or inserted (tongue and throat sounds
   more often than lip sounds), scaled by a per-sentence difficulty (Gamma distributed) and, in some sentences, a badly
   seen stretch of several words. Two independent views of the same sentence stand for the two lip models.
3. A decoder finds word sequences whose pronunciation matches the first view: weighted edit distance at phoneme level
   (look-alike swaps cheap), a word bigram prior from the training text, a word bonus. Its candidates are scored against
   both views, then by the beam's own language model at 0.3, as in the app, and sorted.

About 0.16 s per sentence in Python. **Fitting** (`eval/r6_corrector_fit.py`): 17 settings (two rounds) on 150 dictation
dev sentences each, compared with the real n-best lists of openbench dev (92 clips) on nine statistics. Chosen and used:
noise 0.16, difficulty shape 2, prior weight 0.8, word bonus 2, same-shape cost 1.6.

| statistic | real (openbench dev, 92 clips) | synthetic, fitted (2000 training lists) | synthetic, untuned start |
|---|---|---|---|
| WER of the first guess | 46.5% | 42.7% | 42.5% |
| best of 10 (oracle) | 39.9% | 37.1% | 33.9% |
| sentences fully right | 10.9% | 17.3% | 15.0% |
| sentences more than half wrong | 35.9% | 37.1% | 37.1% |
| wrong words inside multi-word rewrites | 91.9% | 92.8% | 91.2% |
| error regions that are one word for one word | 28.3% | 21.2% | 26.0% |
| ... of which exact look-alikes (same mouth shapes) | 2.3% | 5.6% | 10.9% |
| n-best diversity (mean WER of candidates 2-10 against the first) | 0.27 | 0.30 | 0.41 |
| length of first guess / truth | 1.06 | 0.99 | 0.92 |

The fitted channel is close on what matters for a corrector: how wrong, how often wholly wrong, whole-phrase
rewrites, how different the alternatives are. It is a little too easy (more sentences fully right) and its single-word
swaps are more often pure look-alikes than real ones: real errors are less tied to mouth shapes than a viseme model
assumes (only 2% of real one-for-one swaps are exact look-alikes). Real dev is 92 clips, so the real column itself is
uncertain by a few points.

**Volume.** 12k lists with channel settings drawn at random over a wide range, plus 15k with the fitted settings
(jittered ±30% noise), each with up to 3 sentences of preceding text: 27k examples, not millions. On 4 cores the
decoder makes about 25k lists an hour, and scoring their candidates with the beam LM took as long again. That, not the
idea, limited this study.
