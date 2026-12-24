# Round 7, computation and time: no idea survived

Question: is there a new principle in *where and when a reader should look, think again, remember or stop*? Asked 2026-12-24; three ideas, each searched for and each given a test that could kill it.

**Answer: no.** All three are dead, by published work and by our own numbers. I do not propose to build any of them. Two of the measurements are useful to others; they are at the end.

| Idea | Published before? | Our number | |
|---|---|---|---|
| 1. Time is a leak: a slow word is a surprising word | yes, the principle in 2001 and 2012 | 0.03 to 0.04 bits per word; the limit fixed before was 0.1 | dead |
| 2. Errors feed on each other, so find the first one | in parts | one wrong word makes 0.03 further ones (-0.10 to +0.17) | dead |
| 3. The speaker answers one bit where the reader doubts | yes, for brain interfaces and dialogue | choosing the question well is no better than drawing one by lot | dead |

Data for all numbers: the open benchmark's dev part, 258 clips, 55 people, 3,320 words; Hush's two models, language model 0.15. The outside webcam set was not touched. Intervals are 95%, over people.

## 1. Time is a leak

**Principle.** A speaker's brain is a language model that runs in real time, and an unexpected word costs it time; so the clock on the lips tells how unexpected the word is, whatever its shape.
Then the usual split p(video | text) x p(text) is wrong, because the channel itself depends on the prior.

**Why today's systems cannot do it.** Wherever a separate language model is added to a lip model, the sum assumes that a word looks the same whether it was expected or not.

**Nearest relatives, read:**
- [Jurafsky, Bell, Gregory, Raymond, ICASSP 2001](https://web.stanford.edu/~jurafsky/icasspfinb.pdf): probable words are shorter; "pronunciation models in speech recognition and synthesis should take into account word probability".
  That is the principle, for sound.
- [Ward, Vega, Baumann, Speech Communication 2012](https://www.cs.utep.edu/nigel/papers/prosody-lm11.pdf): name the same wrong assumption (timing matters "only to the acoustic model") and let timing change the language model.
  The duration of the word before lowers perplexity by 3.2%, which is 0.05 bits per word; everything together by 8.4% (0.13 bits); words wrong fall by 0.3 points at best.
- [Demberg et al., EMNLP 2012](https://aclanthology.org/D12-1033.pdf): 7 ms per unit of syntactic surprise. [Pate and Goldwater 2015](https://homepages.inf.ed.ac.uk/sgwater/papers/jml15-predictability.pdf): the effect changes when the listener can see the speaker.
- [Cole and Reitter, NAACL 2018](https://aclanthology.org/N18-1183.pdf): speech slows down before a word that is hard to retrieve.
- [Jennequin and Gauvain 2007](https://www.vocapia.com/publim/0400641.pdf): duration models alone gain 0.5 points in telephone speech.

**What is left after them:** only the use on lips, and one number (surprise from a modern language model) in place of tables. That is an application.

**The test, done** (`eval/r7_time_leak.py`). The limit, 0.1 bit per word, was committed before the result (0608ec2). 2,434 words, timed from the sound:

| What the surprise of a word (Qwen2.5-0.5B, text before) adds | Bits per word | Partial correlation |
|---|---|---|
| to its own time, beyond length and how common it is | 0.032 (0.020 to 0.044) | 0.21 |
| to its own time, beyond length only | 0.038 (0.024 to 0.051) | 0.22 |
| to the time of the word before | 0.006 (0.000 to 0.012) | 0.10 |

The effect is real and useless for reading: under half a bit in a sentence of ten words. Timings by a speech recogniser are rough, and that hides part of it. If half of the unexplained spread were timing error, it would be
0.06 to 0.07 bits, still under the limit. Timings from silent lips would be rougher.

## 2. Errors feed on each other

**Principle.** Words in a sentence hold each other up, so errors should spread like a chain reaction, with a critical point beyond which language stops helping and starts to mislead.
Then thinking again belongs at the word that moves the others most (the first cause), and not at the most doubtful one.

**Why today's systems cannot do it.** They spend equal work on every word and look at doubt one word at a time.

**Nearest relatives:**
- [Wu et al., EMNLP 2018](https://arxiv.org/abs/1809.00120), abstract and introduction read: in translation, the role of error propagation "is overstated in the literature".
- [Bigelow et al. 2024](https://arxiv.org/abs/2412.07961), abstract and introduction read: single "forking tokens" that change everything after them, found by drawing the text again.
- [Petrova and Vejsiu 2026](https://arxiv.org/abs/2607.09803), first pages read: a threshold for self-correction in models that write word by word. Preprint; not checked.
- Starting from islands of certainty is as old as the speech systems of the 1970s (from memory, not looked up).

**What is left after them:** the number for lip reading, and choosing the word from the spread of the reader's own list without drawing again.

**The tests, done.** Every one says that errors stay where they are:
- *One error makes how many?* (`eval/r7_time_cascade.py`) At 95 places where Hush put one wrong word for one right one, its word was set into the true sentence. Later words then went wrong 0.03 times more per error
  (-0.10 to +0.17). A chain reaction needs 1.
- *A tipping point?* (`eval/r7_time_tipping.py`) 1,888 places, the same video, once after the true words and once after Hush's own: 11.2% against 13.5% of words begin wrong. Only where over two thirds of the last five words
  are wrong does its own past do real harm: 35.6 against 23.6%, +12 points (+3 to +21). The slope is 0.11 (0.02 to 0.19); a tipping point needs over 1.
- *Is the word that moves the others the better one to settle?* Told the truth about one word a clip, chosen from the list of ten: 34.7% of words wrong with the word that promises most for the sentence, 35.0% with the most
  doubtful one. In the same trial a word known to be wrong took 7.4 points with it, and the rest of the sentence only 0.5 more. (A trial script, not kept; three weightings of the list, all alike.)

*Limits:* only errors of one word for one word, only words that come later, and only places where the reading and the truth line up. Long stretches of nonsense are not covered. `r6_lattice.md` found the same from the other side:
reading on after a fix saves 13% of the keys.

## 3. One bit from the speaker, where the reader doubts

**Principle.** p, b and m look the same, so no amount of thinking recovers them; the missing bit can only come from the speaker. With a way back, a channel needs time only where doubt is left, so the reader should ask for
exactly that bit (a nod, a glance) and spend nothing where it is sure.

**Why today's systems cannot do it.** They read a finished video; nothing goes back to the speaker while it matters.

**Nearest relatives:**
- [Horvitz and Paek, DeepListener](https://microsoft.com/en-us/research/wp-content/uploads/2016/11/deeplistener.pdf), abstract and introduction read: asks back when the expected cost of a mistake is higher than that of the question.
- [Omar et al. 2011](https://informahealthcare.com/doi/abs/10.1080/10447318.2011.535749), abstract only: the theory of channels with a way back, used to type by brain signals.
- [Silent-speech text entry, 2025](https://dl.acm.org/doi/10.1145/3719160.3736612), search summary only: the user picks a wrong word and gets candidates, and typed first letters steer the reading.
- Cued speech, where the hand shows what the lips cannot, dates from the 1960s (from memory).

**What is left after them:** asking while the sentence is still being mouthed. That is a way to use the app, not a principle.

**The test, done** (`eval/r7_time_ask.py`), on Hush's lists of ten: true answers to "did you say W?".

| Questions per clip | 0 | 1 | 2 | 4 | 6 |
|---|---|---|---|---|---|
| Chosen to save most errors | 40.8% | 38.7 | 37.5 | 36.6 | 36.3 |
| Nearest to an even chance | 40.8% | 39.2 | 38.7 | 36.9 | 36.5 |
| By lot among the doubtful words | 40.8% | 39.2 | 38.1 | 36.7 | 36.1 |

Six questions a sentence save 4 to 5 points, and the clever choice is no better than the lot. The bits help and the *principle*, asking the right one, does not. One reason: the true sentence is in the list for only 61 of 258 clips.
The "even chance" row was added after seeing the first two. Lists of 10 only; with better or longer lists the choice might matter.

## Looked at and dropped before a test

- *A second look with a tool made for the two words in doubt:* [Venkataramani and Byrne, ICASSP 2005](https://malach.umiacs.umd.edu/pubs/VV_05_Lat_Seg.pdf) ("acoustic code-breaking"). Small gains there, and `word_correction.md` is our own version.
- *Keep the doubt until a later word settles it:* people do ([Gwilliams et al. 2018](https://www.jneurosci.org/content/38/35/7585), abstract only), and beam search does it within a sentence. Measured below.
- *The same rare word returns, so add up its sightings:* recurring unknown words in speech recognition (from memory), and `r6_memory.md`.

## What the numbers are good for

**When is a word settled?** (`eval/r7_time_settle.py`; one word a clip, all words before it given, 247 words, 55 people)

| Video shown up to the end of the word plus | 0 s | 0.2 s | 0.4 s | 0.8 s | the whole clip |
|---|---|---|---|---|---|
| Bits still missing for the true word, mean | 3.91 | 2.64 | 2.20 | 1.94 | 1.70 |
| ... median | 2.87 | 1.02 | 0.67 | 0.47 | 0.27 |

| True word against its 20 strongest rivals, whole clip | Bits missing | True word first |
|---|---|---|
| Knowing only the words before | 1.51 | 72.5% |
| Knowing the later words too | 0.69 | 90.7%, +18.2 points (+12.6 to +24.7) |

- **The lips are done with a word soon after it ends.** Of the 2.21 bits (1.70 to 2.75) that waiting brings, 77% are there after 0.4 s and 89% after 0.8 s. The first 0.2 s hold most, but part of that is only the rough word times and the cut in the video.
- **Later words settle half of the doubt that is left.** They take away 0.81 of the 1.51 bits left (0.51 to 1.17).
  This is an upper limit: the later words were the true ones, and part of the gain is only seeing where the word stops. Beam search already uses its own later words.

**The errors are local.** After a wrong word, the video puts the reader back on track almost at once. So methods that only repair consequences (reading again from a better start, breaking chains of errors) have little to win here;
what is missing is evidence at the word itself. That agrees with `r6_judge.md` and `r6_five.md`, where more language and more votes gave nothing.

## How to repeat it

`eval/r7_time_*.py`, each with its call at the top; tests in `tests/test_r7_time.py`. Counts without texts: `eval/r7_time_cascade_counts.json`, `eval/r7_time_tipping_counts.json`, `eval/r7_time_settle_counts.json`. Word times came from
faster-whisper small.en on the clips' sound; Hush's readings are the ten best sentences of beam search. Machine: 4 cores, 15 GB; about 45 minutes for everything, several scripts side by side.
