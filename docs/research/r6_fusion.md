# Round 6: a language model that has read the text before the cursor, inside the search

Scripts: `eval/r6_fusion_*.py`. All output: `eval/r6_fusion_results.log`. In the app: `hush/fusion.py`, used by `--context-search`.
`--context` alone still picks among ten finished sentences: nobody has timed the search with context on a Mac yet.

## Question

`--context` lets Qwen2.5-0.5B, which has read the last 100 words, pick one of the search's ten finished sentences. The right sentence is
often not among the ten. Can the same model guide the search itself, and can the harm from a wrong context be kept near zero?

## Answer

Yes. On 461 clips that had no part in any choice (words wrong, %, and change to the plain search):

| Text before the cursor | Plain | Pick among 10 (until now) | LLM in the search, always | with the gate, first sentence | with the gate, after 4 sentences (simulated) |
|---|---|---|---|---|---|
| true text | 24.1 | 21.4 (-2.7) | 17.8 (-6.4 [-8.0, -4.9]) | 21.0 (-3.2 [-4.3, -2.2]) | 18.3 (-5.9 [-7.3, -4.5]) |
| Hush's own earlier output (simulated) | 24.1 | 23.2 (-0.9) | 21.1 (-3.0 [-4.5, -1.7]) | 22.2 (-1.9 [-2.9, -1.0]) | 21.3 (-2.9 [-4.2, -1.6]) |
| another talk | 24.1 | 25.9 (+1.7) | 26.1 (+1.9 [+0.6, +3.3]) | 24.2 (+0.0 [-0.3, +0.4]) | 24.2 (+0.0 [-0.0, +0.1]) |

- With the same text, searching beats picking by 3.7 points (true text, 2.2 to 5.2) and 2.1 points (own output, 0.9 to 3.3).
- The gate removes the harm of a wrong context, but on a single sentence it also gives away half of the gain (true text) or a
  third (own output). Gated, the lead over picking is not significant: 0.5 and 1.0 points, both intervals include 0.
- The app therefore also counts the evidence of up to four sentences before. In a simulation this brings nearly all of the gain back, still without harm.
- It costs about 2.6 s more on the sentences where the context is used (3 threads of a shared Xeon). Nobody has timed it on a Mac.

## Method

- **Search**: the app's (`hush/beam.py`): two lip models vote, beam 20, 8-bit. At every step the 40 best continuations, if
  within 6 points of the best, also get the LLM's score before the beam is cut to 20.
- **Unfinished words**: the search writes word pieces, the LLM its own tokens. A finished word gets its exact probability (all upper and lower
  case forms added up). An unfinished word gets an upper bound: the probability of every token that starts with its letters, or that its letters
  start with. The bound is replaced as soon as the word ends.
- **Two readings**: each word is scored after the context (A) and after a fixed text about nothing (B). The search adds
  0.85 A - 0.55 B. So a word counts for how much likelier the context makes it, and only 0.3 for being common. This replaces the built-in
  16-layer language model (weight 0.3), which is not run in this search.
- **One tree**: all hypotheses are branches of one sequence that the LLM reads with a mask. Shared beginnings are read once, the context's
  cache is never copied, and all new words of a step are one call.
- **Gate**: the plain search runs first. If the LLM finds its best sentence likelier after the context than after the neutral text by more than
  0.6 per word, the second search runs with the context. Otherwise the plain sentence stays. One short sentence says little, so in the app the
  gains of up to four earlier sentences of the same text are added, and from two on 0.4 is enough.

Data: LRS3 test clips, encoder outputs of earlier studies. Context: the true words before the clip; the same with Hush's errors
(simulated in `eval/cursorctx_build.py`, about one word in four wrong); the text of another talk. Everything was chosen on clips 0-199.
Clips 300-499 were decoded with that setting only (twice, see below the tables). Clips 200-299 and 500-660 are a second check. Intervals: 95%, paired bootstrap over clips.

## Results

Words wrong in %, change to the plain search, sentences better / worse, sentences made exactly right / broken. "4 earlier" is the gate with
the gains of four other clips drawn at random, a simulation. Clips without text before them (14 and 19) keep the plain sentence and count.

**Clips 300-499, the report** (200 clips, 1,478 words; plain 22.40; best of the ten sentences 14.75)

| Context | Method | Words wrong | Change | Better / worse | Right / broken |
|---|---|---|---|---|---|
| none | built-in LM at 0.2 instead of 0.3 | 22.46 | +0.1 [-0.6, +0.8] | 6 / 5 | 1 / 3 |
| none | no language model | 22.73 | +0.3 [-1.2, +1.9] | 19 / 21 | 4 / 8 |
| true text | pick among 10 | 19.35 | -3.0 [-4.6, -1.6] | 42 / 11 | 20 / 5 |
| | pick among 50 | 18.94 | -3.5 [-5.0, -1.9] | 43 / 10 | 22 / 5 |
| | search, always | 16.04 | -6.4 [-8.7, -4.1] | 50 / 12 | 31 / 5 |
| | search, gate | 19.15 | -3.2 [-4.8, -1.8] | 27 / 5 | 18 / 1 |
| | search, gate, 4 earlier | 16.48 | -5.9 [-8.1, -3.9] | | |
| | search, gate, then pick again | 19.62 | -2.8 [-4.5, -1.2] | 28 / 10 | 19 / 6 |
| own output | pick among 10 | 20.97 | -1.4 [-2.7, -0.3] | 25 / 11 | 12 / 8 |
| | pick among 50 | 20.91 | -1.5 [-2.8, -0.3] | 25 / 11 | 13 / 8 |
| | search, always | 18.61 | -3.8 [-6.1, -1.7] | 44 / 19 | 19 / 10 |
| | search, gate | 19.42 | -3.0 [-4.7, -1.4] | 27 / 9 | 13 / 5 |
| | search, gate, 4 earlier | 18.81 | -3.6 [-5.7, -1.6] | | |
| another talk | pick among 10 | 23.95 | +1.6 [+0.1, +3.2] | 19 / 27 | 7 / 15 |
| | search, always | 24.22 | +1.8 [-0.1, +3.7] | 22 / 43 | 10 / 21 |
| | search, gate | 22.53 | +0.1 [-0.1, +0.4] | 1 / 3 | 0 / 1 |
| | search, gate, 4 earlier | 22.46 | +0.1 [-0.0, +0.2] | | |

**The other 261 clips** (1,919 words; plain 25.48; best of ten 15.58)

| Context | Pick among 10 | Search, always | Search, gate | Gate, 4 earlier |
|---|---|---|---|---|
| true text | -2.5 [-3.8, -1.2] | -6.4 [-8.5, -4.4] | -3.1 [-4.7, -1.8] | -5.9 [-7.8, -4.0] |
| own output | -0.6 [-1.9, +0.6] | -2.4 [-4.1, -0.8] | -1.1 [-2.3, +0.1] | -2.3 [-3.9, -0.7] |
| another talk | +1.9 [+0.4, +3.5] | +2.0 [+0.2, +4.0] | -0.1 [-0.7, +0.5] | +0.0 [-0.0, +0.1] |

These clips were looked at twice. The first look had the same setting without the speed limit below (`margin`), chosen on clips 0-199 as well.
It gave, always / gate: -6.1 / -3.4 (true), -3.2 / -2.6 (own), +2.4 / +0.1 (another talk) on clips 300-499. The limit was meant to save time only.

Effect on the rest of the app: a few more sentences are held back as not sure (clips 300-499 with own output: 31 of 200 instead of 23; the
others: 43 of 261 instead of 41), and the ones that are typed have fewer errors (13.8 instead of 17.1; 16.5 instead of 17.9). The words the app
underlines are wrong as often as before (45% and 46%; `eval/r6_fusion_doubt.py`).

## Is the gain what it seems?

- **Not the lower weight of the built-in model.** At 0.2 the built-in model alone gives -0.7, +0.1 and -0.5 points on the three sets of clips, none of them significant. The LLM in
  the search with only the neutral text gives +0.7 (68 clips of 0-199). The gain needs the context. (The app's weight is 0.15 since this was measured; see `r6_lm_weight.md`.
  The first search and every number called "plain" here used 0.3.)
- **Not a longer list.** Picking among 50 sentences instead of 10 changes little (tables above).
- **Has the LLM read the talks?** Probably some, but it does not recite them. Its first guess for the next token is right 42.2% of the time on the
  earlier text of these clips, 39.8% on NASA podcasts of 2018-2020 and 38.3% on NASA podcasts published after the LLM. No passage is above 70%.
  Without the tenth of the clips whose earlier text it predicts best, the gated gain stays: -3.1 instead of -3.4
  points (300-499) and -3.4 instead of -3.2 (the others). A talk that it half remembers would not show here, so part of the gain could still come from this.

## What was tried and left out

All on clips 0-199. In the search: 5 combinations of weights, 1 gradual gate, 3 speed settings and 4 controls without context. On saved scores: 336 weights for
picking, 7 signals for the gate with 8 to 10 thresholds each, 15 gradual gates, 20 gates with earlier sentences.

| Tried | Result |
|---|---|
| Built-in LM kept at 0.3 / 0.2 beside the LLM (0.7 A - 0.5 B) | -5.5 / -7.8 points on the first 87 clips. At 0, with 0.85 and -0.55: -8.7 on the same clips |
| No neutral reading (0.4 A, built-in LM 0.1) | -4.5 on those clips. The neutral reading is worth its cost |
| Picking again after the search with context | worse than leaving it |
| Other signals for the gate: ten guesses instead of one, the new sentence itself, per sentence instead of per word | none clearly better. Judged by the new sentence itself, a wrong context finds support in the words it put there |
| A gradual gate inside the search | about the same as an on-off gate, and always costs the second search |
| Beam 10 for the second search | 1.2 points worse with the true text, 0.3 better with own output (121 clips) |
| Second search only when the first is unsure (confidence under -0.2, two thirds of the clips) | keeps -8.0 of -8.5 points. Not built: it saves time on average, not on the hard sentences |
| LLM with 8-bit weights | word scores move by 2.0 (standard deviation); not used |
| Reading the first search's ten guesses ahead in one call | saves no time |

## Time and memory

3 threads of a shared Xeon (bfloat16 with AMX), 30 clips of 300-499, encoders not included (`eval/r6_fusion_app.py`):

| Seconds per sentence | Mean | Median |
|---|---|---|
| Plain search | 0.54 | 0.45 |
| + picking among 10 | 0.77 more | 0.74 more |
| Search, gate says no | 0.80 in all | 0.61 |
| Search, gate says yes (17 of 30) | 3.12 in all | 2.38 |
| Reading the context (done after typing, while you mouth the next sentence) | 0.29 | 0.29 |

- The slowest sentence with context took 8.8 s (16 words, in a second run of 6 clips on a busier machine; mean of that run 6.2 s).
- The app's classes gave the experiment's sentence on 35 of 36 clips. On the other one, 3 threads instead of 1 round differently and the search
  finds another sentence.
- Only continuations within 6 points of the best one are scored (`margin`). Without this limit a sentence with context took about 7 s (busier machine).
- On this machine the sentences with context miss the budget of 3 s once the encoders are added. The Apple M4 is not measured. Each of the 12 calls per
  sentence reads all of the LLM's weights (1 GB), so memory speed decides, and there the M4 is probably better; its lack of this Xeon's
  matrix unit counts against it.
- Memory: 4.5 GB for lip models and LLM, 5.2 GB at the peak while loading. The LLM is the one `--context` already uses; the new part adds 0.02 GB.

## Limits

- LRS3 is TED talks: rehearsed speech, and long contexts on one subject. Nobody has tried this on dictation or on a Mac.
- "Hush's own text" is simulated: real Hush errors put into the true transcript, because LRS3 has no video of the sentences before.
- The gate with earlier sentences was only simulated, by adding up the gains of other clips drawn at random. Real neighbours are more alike, and
  a context can be right for one sentence and wrong for the next.
- After a word fix, reading on (`hush/refix.py`) does not use the context.
- Not tried: starting the search again from doubtful places, and lists of 100-200 sentences from the search's dead ends (50 finished
  sentences were no better than 10).

## Reproduce

LRS3 features and contexts are local (see `docs/research/cursor_context.md`). Qwen2.5-0.5B is Apache-2.0.

```
python eval/r6_fusion_base.py A                       # plain search, checked against the app
python eval/r6_fusion_score.py A                      # LLM scores of the finished sentences, five contexts
python eval/r6_fusion_run.py B settings.json          # searches with the LLM; settings as in the log's names
python eval/r6_fusion_final.py B _m6_ 0.6 0.4         # the tables
python eval/r6_fusion_app.py B 30 run_B_b_m6_.jsonl   # the app's classes: parity, seconds, memory
pytest tests/test_fusion.py                           # 18 tests, no downloads
```
