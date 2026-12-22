# A personal language model inside the beam search (plan H2, part 1)

Status: measured, **not shipped as a feature**. On-topic text helps, unrelated text hurts by more than half as
much, and a large mixed folder does nothing. The code stays in the tree for the eval scripts; the app has no option for it.

## Question

The video cannot tell look-alike words apart; only a prior can. The beam search already mixes in a language
model trained on TED talks (weight 0.3), and `--context` re-ranks the final 10 guesses with a small LLM
(20.8% → 18.9% on LRS3 with the real preceding text). Re-ranking cannot beat the best of its 10 candidates.
Does a cheap prior built from the user's own text, acting inside the beam, do better?

## What was built (`hush/plm.py`)

Counts of word-piece sequences, 1 to 4 pieces long, over the same 5000 pieces the decoder uses. At every
step the built-in model's probability of the next piece is mixed with the counts, lowest order first:

    p_k = (1 - l_k) * p_{k-1} + l_k * count_k(history, piece) / count_k(history)
    l_k = min(cap_k, count_k(history) / (count_k(history) + alpha_k)),     p_0 = built-in model

and the beam uses `log p_4` where it used `log p_0`, at the same weight. Two details came out of tuning:

- **Boost only.** `p_4` is divided by the built-in model's remaining share, so a piece the user never wrote
  after this history keeps its score exactly; only written continuations gain. The textbook mixture also
  lowers everything else, and on small texts that was worse (below).
- The end of the sentence is left to the built-in model.

Settings (order 4, alpha 500 for single pieces and 2 for sequences, caps 0.3, gain 1) were picked on split A
only. The model is a few dictionaries in memory. It is built at start from the sentences Hush keeps
(`~/.hush/auto`, corrections in `~/.hush/calib/fix_*`, `--keep-history` records) and the text files in
`~/.hush/writing/`, and it adds each typed sentence during the session (a correction replaces the misread
sentence). Nothing new is written to disk. `Recognizer.set_personal_lm(plm)` wraps the beam search's language
model; `None` takes it out. Without the flag nothing changes.

## Experiment

LRS3 test clips, decoded with the app default (two models voting, beam 20, 8-bit decoders) from cached
encoder outputs. For 623 of the 661 clips the talk was located in a public TED transcript
(`eval/context_build.py`, `eval/plm_build.py`), which gives the text before and after each clip. Clips without
it are decoded as in the baseline and stay in the totals.

Split convention: **A** = clips 0-199 (all tuning), **B** = clips 300-499 (the report), **C** = the other 261
clips (a second test, run once with the settings fixed). No talk is in both A and B; one talk is in A and C,
two in B and C. Intervals are paired bootstrap 95% over sentences (10,000 resamples); resampling talks instead
gives nearly the same intervals (`eval/plm_results.log` has both).

Arms (what the personal model is built from, per clip):

| arm | text |
|---|---|
| `w300` | the last 300 words of the talk before the clip (what Hush would have typed just before) |
| `w300n25` | the same with 25% of the words wrong (substituted, dropped or doubled, as for `--context`) |
| `rest` | the whole talk except the clip itself, about 2,000 words. **Optimistic**: it stands for "imported writing on exactly today's topic", and it includes what is said after the clip |
| `w300x`, `restx` | control: the same amount of text from an unrelated talk |
| `restD` | `rest` plus about 50,000 words of 40 other talks: a large folder that is mostly about other things |
| `vocab-w300` | the existing vocabulary biasing (`hush/bias.py`, weight 1.0) given the rare words of the `w300` text |
| `-rerank` | the same model applied after the search, to the baseline's 10 guesses |

### Tuning (split A only)

`eval/plm_tune.py` re-scored 50-best lists (beam 50) of split A over 166 settings without running a beam
search. Baseline of those lists 23.1%; the best settings reached 22.0-22.5% with recent text and 21.7% with
the rest of the talk. Boost-only beat the textbook mixture in this search (best 22.1% vs 22.6% with recent
text) and looked harmless on unrelated text (23.0-23.3%). The setting with the best balance between gain and that control (not the lowest error) was then run in the beam on A:

| split A (tuning, 1621 words) | WER | change | 95% CI |
|---|---|---|---|
| baseline | 23.94% | | |
| `w300` in the beam | 22.76% | -1.17 | -2.49 to -0.06 |
| `rest` in the beam | 21.59% | -2.34 | -4.09 to -0.86 |
| `w300`, re-ranking only | 23.50% | -0.43 | -1.21 to +0.25 |
| `rest`, re-ranking only | 23.01% | -0.93 | -1.86 to -0.06 |
| `restx` (run after B, see below) | 23.50% | -0.43 | -1.65 to +0.74 |

These are tuning-split numbers and flatter the method.

### Results (split B, the report; 200 clips, 1478 words)

| arm | WER | change | 95% CI | sentences better / worse | rare words right |
|---|---|---|---|---|---|
| baseline (app default) | 22.12% | | | | 69.3% |
| (b) `w300` | 21.45% | -0.68 | -1.95 to +0.59 | 13 / 6 | 69.3% |
| (f) `w300n25` | 21.79% | -0.34 | -1.50 to +0.81 | 10 / 7 | 69.3% |
| (c) `rest` (optimistic) | 21.04% | -1.08 | -2.35 to +0.14 | 16 / 6 | 71.5% |
| (e) `w300x` control | 22.73% | **+0.61** | -0.18 to +1.57 | 4 / 9 | 68.6% |
| (e) `restx` control | 23.07% | **+0.95** | +0.00 to +2.07 | 6 / 13 | 68.6% |
| `restD` (rest + 50,000 other words) | 22.06% | -0.07 | -1.33 to +1.26 | 13 / 9 | 68.6% |
| `vocab-w300` (existing biasing) | 22.87% | +0.74 | -0.33 to +1.99 | 9 / 14 | 68.6% |
| `w300`, re-ranking only | 21.72% | -0.41 | -0.93 to +0.07 | 6 / 2 | 67.9% |
| `rest`, re-ranking only | 21.72% | -0.41 | -0.99 to +0.19 | 8 / 3 | 70.1% |
| (d) `--context` re-ranking alone | 19.55% | -2.57 | -4.10 to -1.11 | 39 / 13 | 74.5% |
| (d) `rest` + `--context` | 18.61% | -3.52 | -5.48 to -1.61 | 44 / 14 | 76.6% |
| (d) `w300` + `--context` | 19.15% | -2.98 | -4.98 to -1.05 | 42 / 16 | 76.6% |

**No arm wins on B with an interval that excludes zero.**

### Second test (split C, 261 clips, 1919 words) and both test splits pooled

| | arm | WER | change | 95% CI | better / worse |
|---|---|---|---|---|---|
| C | baseline | 25.53% | | | |
| C | `rest` | 23.76% | -1.77 | -3.11 to -0.47 | 30 / 9 |
| C | `restx` control | 26.37% | +0.83 | -0.27 to +2.12 | 13 / 16 |
| B+C (461 clips, 3397 words) | baseline | 24.05% | | | |
| B+C | `rest` | 22.58% | **-1.47** | -2.43 to -0.56 | 46 / 15 |
| B+C | `restx` control | 24.93% | **+0.88** | +0.11 to +1.74 | 19 / 29 |

Rare words right, B+C: 63.5% baseline, 67.6% `rest`, 63.5% `restx`.

## What the numbers say

1. **Text about the same subject helps, and it has to be in the beam.** The rest of the talk takes 1.5 points
   off on 461 test clips (6% relative; interval excludes zero), and the best of the 10 guesses improves too
   (15.25% → 14.10%), which no re-ranker can do. Applied after the search, the same model got about half or less
   of that (B: -0.41 against -1.08; A: -0.93 against -2.34). This arm is optimistic: it knows the talk's own vocabulary and
   phrasing, including text spoken after the clip.
2. **The realistic arm did not reach significance.** The last 300 words: -0.68 on B (interval -1.95 to +0.59).
   With 25% of those words wrong: -0.34. The direction matches A, the size is half, and 200 clips cannot
   separate that from zero. It was not run on C.
3. **The safety check failed.** Text from an unrelated talk costs 0.9 points (B+C, interval +0.11 to +1.74).
   The damage is fluent: the model pulls the beam toward common phrases it has seen ("SO WHAT DO THEY DO" →
   "SO WHAT DO YOU THINK TO DO", "RHYTHM IS HALF SILENCE" → "WHETHER IT BE TO HAVE SILENCE"), which a user
   would not spot as easily as nonsense. Split A did not show this (-0.43), and neither did the n-best
   search, so the harm only appears in the beam and was only visible on the test splits.
4. **A large mixed folder gives nothing.** The same on-topic 2,000 words inside 50,000 words of other talks:
   -0.07 (interval -1.33 to +1.26). The gain needs the personal text to be concentrated on the subject being
   dictated. A real writing folder looks more like this arm than like `rest`.
5. **The existing vocabulary biasing does not do this job either.** Fed the rare words of the last 300 words
   (weight 1.0), it made B slightly worse (+0.74, interval includes zero). It is built for a short list of
   names and jargon, not for every uncommon word in recent text.
6. **With `--context` on top:** `--context` alone (Qwen2.5-0.5B, last 100 words, app weights)
   takes B from 22.12% to 19.55% (-2.57, interval -4.10 to -1.11), several times what the personal model
   gives from the same kind of text. Adding the personal model underneath: `rest` 18.61%, which is -0.95
   against `--context` alone (interval -2.61 to +0.64; 18 sentences better, 14 worse); `w300` 19.15%, -0.41
   (interval -1.78 to +0.92). The two partly add up, but the extra is not significant on 200 clips.

So the gain and the harm come from the same mechanism, and what decides the sign is whether the text matches
the subject. Hush cannot know that in advance, so this should not be a default, and as an option it would ask
the user to curate a folder per subject. So the app has no option for it (the hook stays in
`hush/recognizer.py`, unused unless a script calls `set_personal_lm`).

## Cost

Whole decodes, 30 clips of split B, without and with a personal model of about 52,000 words, alternating in one
process, 2 threads, two passes: 2.02 s → 2.09 s per sentence, **+3.6%** (interval +1.6 to +5.7). The model was
rebuilt for every decode here, so each one started with an empty lookup cache; in the app the model persists and
the cost should be lower. That was not measured separately.

Building the counts: 0.4 s for 50,000 words, 2-3 s for 300,000 (once, at start). The mixing step alone, for 20
hypotheses: 0.2-0.4 ms on this (busy) machine, of which about 0.06 ms is the exp and log over 5000 pieces
(`eval/plm_speed.py`). That is hundreds of microseconds per step rather than a few, and about 1% of a step.

## Limits

- **TED talks stay on one subject for 15 minutes.** Real dictation jumps between a chat, an email and a
  document, so recent text predicts the next sentence less well than here. The `w300` and `rest` arms are
  upper bounds for what history gives in normal use.
- **The text is clean.** History in real use is Hush's own output, wrong in about one word in five. The 25%
  arm halves the (already uncertain) gain.
- **The built-in language model was trained on TED/LRS3 text**, and may have seen these talks' transcripts.
  If so, the baseline already knows part of what the personal model adds, and the gain on truly new personal
  text could be larger than measured. This was not tested.
- **Voiced LRS3 clips, not silent speech of one user.** The personal experiment in plan H2 (the user's own
  documents split 80/20, 60 mouthed sentences, another person's writing as control) is still the test that
  counts; it can be run with `Recognizer.set_personal_lm` once those recordings exist.
- **Settings were tuned on 200 clips** with a re-ranking stand-in, and only one setting was run in the beam.
  Two safer variants were planned and not run because the machine was shared: single pieces only (a plain
  cache, which did no harm in the n-best search), and sequences that count only when repeated (alpha 32).
  Either may keep some of the gain without the harm; that is open, not shown.
- `w100`, `w500` and "everything before the clip" were not run in the beam. In the n-best search on A they
  were within 0.3 points of `w300`.
- No recency weighting: a sentence typed a minute ago and a file from last year count the same.
- Digits in imported text are skipped (the model spells numbers as words).

## Reproduce

    python eval/plm_build.py                          # text around each clip -> /home/user/data/plm/ctx.json
    python eval/plm_tune.py                           # split A, n-best search (built-in language model only)
    eval/plm_queue.sh A B C A2 B2 ctx speed           # beam-search runs, each under the heavy lock
    python eval/plm_rerank.py B w300,rest '<settings>' c1
    python eval/plm_report.py B                       # tables; also A, C, B+C  -> eval/plm_results.log
    python eval/plm_speed.py                          # cost of the mixing step

Tests: `tests/test_plm.py`.
