# Round 6: better sentences from the word network, a new judge, and reading on after a fix

Scripts: `eval/r6_lattice_*.py`. All output: `eval/r6_lattice_results.log`. In the app: on, `--no-reread` turns it off (`hush/refix.py`, `hush/rescore.py`).

## Summary

| Question | Answer |
|---|---|
| Can we build sentences the search missed that score higher? | Hardly. A: 23.94 -> 23.26% of words wrong; first 100 clips of C: 30.47 -> 30.90. Costs 3.6 s a sentence. Dropped. |
| Does a new judge pick better among today's first 10? | No new evidence helps beyond a plain re-weighting (-0.79 points [-1.45, -0.11]). Dropped. |
| After you fix one word, does reading the rest again help? | Yes. On B, 13.4% fewer key presses (-0.145 per word [-0.236, -0.069]) and no word changes behind your back. On by default. |

## Data

LRS3 test clips, encoder outputs and 40-best lists of earlier studies (`eval/mbr_nbest.py`). A: clips 0-199 (1,621 words). C: 261 clips
(1,919 words). B: clips 300-499 (1,478 words), looked at once, for the last question only. Intervals are 95%, paired bootstrap over
clips. Weights are always chosen on other talks. Two models vote as in the app; decoders and language model in 8-bit.

## 1. Is it the search or the score?

Every sentence can be scored exactly in one parallel pass (`hush/rescore.py`, 16 ms a sentence, same numbers as the search up to 8-bit noise of about 0.55).

| Where the errors come from | A | C |
|---|---|---|
| the truth scores higher than the winner: the search missed it | 3 clips, 0.56% of words | 5 clips, 1.20% |
| the truth is listed but scores lower | 42 clips, 4.63% | 69 clips, 6.57% |
| the truth is not listed and scores lower | 66 clips, 18.63% | 87 clips, 17.98% |

A better search can win about one point. On wrong clips the winner beats the truth by 3.9 to 4.2 (median, log-probability).

## 2. Building sentences

Take the best sentence, replace one differing stretch by what another listed sentence has there, or one word by a dictionary word that looks the
same on the lips (viseme index over CMUdict); score exactly; repeat from the best.

| | beam's list | + spliced | + look-alikes |
|---|---|---|---|
| best sentence in the list, A | 15.92 | 15.11 | 13.70 |
| best sentence in the list, C (first 100) | 17.60 | 16.88 | 14.88 |

The right words get into the list, but the score does not choose them: A 23.94 -> 23.26 (9 clips better, 4 worse), C 30.47 -> 30.90 (1 better, 2
worse). C was stopped after 100 of 261 clips. 2 s a sentence for building and 1.5 s for scoring the list exactly.

## 3. A better judge

Today's first 10 sentences on A and C: 24.80% wrong; a perfect pick would have 15.88%. One number at a time was added to today's score:

| Number | Change in points |
|---|---|
| **control: both decoders count more (nothing new)** | **-0.79 [-1.45, -0.11]** |
| the lower of the two decoders, per word | -1.07 [-1.72, -0.45] |
| number of word pieces | -0.88 [-1.44, -0.33] |
| the two halves of the video judged apart | -0.59 [-1.10, -0.11] |
| phoneme reader trained on the encoders' output | -0.59 [-1.04, -0.17] |
| worst word | -0.54 [-1.00, -0.08] |
| language model counts less | -0.45 [-1.19, +0.31] |
| only the word's own frames | -0.28 [-0.86, +0.28] |
| what the decoders say without video | -0.23 [-1.12, +0.70] |
| what the video adds to that | -0.11 [-0.77, +0.61] |
| word lengths, frames without a word, CTC fit, disagreement, word count | +0.03 to +0.56 |
| everything together, trained for expected word errors | -0.40 [-0.98, +0.26] |

With the control in, the new numbers get weight 0. They re-weight what the decoders already say. The control (decoders up from 0.45 to 0.77
each) costs nothing, and agrees with the lower language-model weight that `r6_speed.md` found on webcam clips. It was **not** checked on B here.

The phoneme reader is weak: 55 to 66% of phonemes wrong on unseen talks. It had 461 clips to learn from. A larger one learned those by
heart (63%). Not tried: phoneme readers on earlier encoder layers, a language model with context, one that reads right to left.

Tried in all: about 20 single numbers, 20 combinations, 5 ways to cut the video on A. No correction for that many tries.

## 4. Reading on after a fix

When you fix a word, everything up to it is known to be right. The search starts again from there, on the stored encoder outputs. A
simulated user (`eval/wc_sim.py`: same keys, same costs) makes the leftmost fix of the cheapest plan, sees the new guesses, and goes on.
The comparison is the app today.

| After a fix | A, 200 clips | C, 261 clips | **B, 200 clips, once** | fixes that put a new error elsewhere, A / C / B |
|---|---|---|---|---|
| the app before: keys per word | 1.177 | 1.259 | 1.084 | none |
| **new guesses, nothing changes on the screen (chosen)** | -0.123 [-0.185, -0.063] | -0.149 [-0.216, -0.088] | **-0.145 [-0.236, -0.069]** | **none** |
| the best new sentence replaces the rest | -0.117 [-0.189, -0.050] | -0.183 [-0.262, -0.113] | -0.153 [-0.252, -0.065] | 13% / 15% / 15% |
| only if it scores 2 better | -0.129 [-0.199, -0.062] | -0.179 [-0.258, -0.107] | -0.157 [-0.255, -0.070] | 9% / 11% / 11% |
| only if 2 better and only words in doubt differ | -0.122 [-0.188, -0.058] | -0.169 [-0.244, -0.103] | -0.181 [-0.277, -0.101] | 2% / 5% / 4% |
| the old list sorted again, no models | +0.084 [+0.022, +0.150] | +0.070 [+0.013, +0.132] | +0.114 [+0.036, +0.195] | 3% / 5% / 6% |

In sentences: with the chosen rule 30 sentences of B need fewer keys and 10 need more (A 35/5, C 53/8). Per cent of all keys: A -10.4, C -11.8, B -13.4.

- **Offering is as good as changing.** On A and C together, letting Hush change the words saves 1.3 points more keys (3,783 against 3,840 of 4,324 today), and in 13 to 15% of fixes it puts a new error
  somewhere the user is not looking. So the app changes nothing: the words you see stay, and the guesses behind them and the three sentences
  on keys 1-3 are the new ones.
- Sorting the old list again without the models costs keys on all three splits: too few listed sentences start with the right words.
- Changing only doubtful words when the new sentence is clearly better was the best rule on B (-16.7% of keys, 4 of 107 fixes add an error). It was
  not the frozen choice, and on A and C together it saves 39 of 4,324 keys more than offering. If a user test shows people like it, it is in `eval/r6_lattice_fix.py`.
- Beam 10 is enough. With changes allowed, beam 20 needs 1,681 keys on A and 2,076 on C, beam 10 1,718 and 2,065.
- If the fix is made out of order, an error still stands before it and the search is told something wrong. On the second fix first, changing
  still removed more errors than it added (A 187 -> 172, C 207 -> 183 words wrong in the rest). With offers only, nothing on the screen can go wrong.

Eight rules (margins 0, 1, 2, 4; doubtful words only with 0, 1, 2; never) for when the screen may change, two beam widths. The rule and the beam were fixed on A and C before B was run.

### Time

From the key press to the new guesses, through the app's own code, 29 fixes on A, one thread (`eval/r6_lattice_time.py`):

| | median | mean | 90th percentile | under 1 s |
|---|---|---|---|---|
| `hush/beam.py` | 0.73 s | 0.91 s | 1.39 s | 59% |
| the same while the shared machine had 3 times more work than cores | 1.13 s | 1.44 s | 2.13 s | 28% |
| espnet's search, in that same crowded run | 1.79 s | 2.33 s | 4.03 s | 3% |

The fixed word itself appears at once. So the goal of 1 s is met for the typical fix, not for every one. Not measured: several threads, a Mac, the
camera running. Not done: reading the settled words in one pass instead of one step each.

### In the app

On by default; `--no-reread` turns it off. It works in the preview window and in the app window (`python -m hush.ui`). The fixed word is typed at once; the reading
runs behind it. These hold, with tests that need no downloads (`tests/test_rescore.py`, `tests/test_ui.py`):

- Hush never changes a word on its own: not the ones you fixed, not the others.
- If you already chose a later word, even the first guess again, the rest is not read again.
- The result is dropped if you started a new take, another sentence, or are choosing or typing a word at that moment.
- The window says which word you saw when you pick a guess. If another stands there by now, Hush refuses instead of changing the wrong one.

## Limits

- No person has tried it. The user is a cost model that always picks the cheapest fix and always waits for the new guesses.
- The clips are professional recordings of people speaking aloud. Not measured on silently mouthed webcam speech.
- One wrong "fix" by the user is taken as true.
- Long takes read in pieces are not read again. Memory: the two encoder outputs of a sentence (6 KB a frame) for as long as it can be fixed.

## Reproduce

    .venv/bin/python eval/r6_lattice_diag.py --split A          # then _diag_report.py
    .venv/bin/python eval/r6_lattice_gen.py --split A --tag full   # then _gen_report.py full A
    .venv/bin/python eval/r6_lattice_verify.py --split A ; .venv/bin/python eval/r6_lattice_phone.py ; .venv/bin/python eval/r6_lattice_judge.py
    .venv/bin/python eval/r6_lattice_fix.py --splits AC --beams 10,20 --order      # part 4; --report prints what is cached
    .venv/bin/python eval/r6_lattice_time.py --n 30
