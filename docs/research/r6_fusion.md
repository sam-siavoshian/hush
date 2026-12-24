# Round 6: a language model that has read the text before the cursor, inside the search

Scripts: `eval/r6_fusion_*.py`. All output: `eval/r6_fusion_results.log`. In the app: `hush/fusion.py`, used by `--context-search`.
`--context` alone still picks among ten finished sentences: nobody has timed the search with context on a Mac yet.

## Question

`--context` lets Qwen2.5-0.5B, which has read the last 100 words, pick one of the search's ten finished sentences. The right sentence is
often not among the ten. Can the same model guide the search itself, and can the harm from a wrong context be kept near zero?

## Answer

Yes once a few sentences of the same text came before (measured with four, simulated); on a single sentence it is no better than picking. 461 clips that had no part in any choice, words wrong in %, and change to
the plain search as the app runs it now (built-in language model at 0.15):

| Text before the cursor | Plain | Pick among 10 (`--context`) | LLM in the search, always | with the gate, first sentence | with the gate, after 4 sentences (simulated) |
|---|---|---|---|---|---|
| true text | 23.6 | 20.6 (-3.0 [-4.2, -1.9]) | 17.7 (-5.9 [-7.5, -4.4]) | 21.1 (-2.5 [-3.6, -1.6]) | 18.2 (-5.4 [-6.9, -4.0]) |
| Hush's own earlier output (simulated) | 23.6 | 22.8 (-0.8 [-1.8, +0.2]) | 21.1 (-2.6 [-3.8, -1.4]) | 22.0 (-1.7 [-2.5, -0.8]) | 21.2 (-2.4 [-3.6, -1.3]) |
| another talk | 23.6 | 25.5 (+1.9 [+0.8, +3.0]) | 26.0 (+2.4 [+1.1, +3.7]) | 23.6 (-0.1 [-0.5, +0.4]) | 23.6 (+0.0 [-0.0, +0.1]) |

**Against picking among 10, same clips and same context:**

| | True text | Own output | Another talk |
|---|---|---|---|
| gate, first sentence | +0.5 [-0.8, +1.8] (46 sentences better, 60 worse) | -0.9 [-2.0, +0.2] (53 / 44) | -1.9 [-3.1, -0.9] |
| gate, after 4 sentences (simulated) | -2.3 [-3.6, -1.2] | -1.7 [-2.7, -0.7] | -1.9 [-3.0, -0.7] |
| always | -2.9 [-4.2, -1.6] | -1.8 [-2.9, -0.8] | +0.5 [-0.7, +1.7] |

- **On a single sentence the longer wait buys no accuracy over picking.** What it buys there is safety: a text that does not belong does no harm.
- With earlier sentences as evidence it beats picking, with the true text and with Hush's own output.
- In the app the second search runs only if the first one is unsure, and for 3 s at most. See "Speed": on this machine the limit costs part of the gain,
  and the wait is above 3 s wherever the second search runs.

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

This section was measured before the app's built-in language model went from 0.3 to 0.15. The same tables at 0.15 are in the log
(`eval/r6_fusion_final.py bc`). The search with context does not use that model, so its sentences are the same (checked again on 20 clips x 3
contexts: identical); the first search, the gate's answer and the ten sentences to pick from change. The settings were not chosen anew.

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
| Second search only when the first is unsure (confidence under -0.2, two thirds of the clips) | keeps -8.0 of -8.5 points. Built since, see "Speed" |
| LLM with 8-bit weights | word scores move by 2.0 (standard deviation); not used |

## Speed

**The LLM ran on one core.** `hush/beam.py` gives each lip model one thread, and the LLM was called inside that. With all cores for the LLM the
sentences stay the same (up to rounding) and a second search takes 1.3 instead of 2.5 s on 19 clips. `tests/test_fusion.py` checks it.

Where the time goes now: 12.6 LLM calls per sentence, about one per word, are nine tenths of the second look.

**Alone on the machine** (4 threads of a Xeon with AMX, bfloat16, 428 clips of 200-499 and 500-660, encoders not included): plain search 0.40 s, picking among 10
0.56 s more, gate and second search 1.87 s more (median 1.64, 95% under 4.0, slowest 6.0), the gate alone 0.18 s.

**In the real app** (`eval/r6_fusion_wait.py`: camera at its pace, reading while mouthing, everything from key release to text; 12 sentences of
1.4 to 7.3 s; the second search forced to run):

| Seconds from key release to text | Mean | Median | Slowest |
|---|---|---|---|
| Plain | 1.30 | 1.30 | 2.01 |
| Pick among 10 | 2.46 | 2.44 | 3.79 |
| Second search, no limit | 4.84 | 4.58 | 8.97 |
| **Second search, limit 3 s (now)** | **3.97** | 4.46 | 5.53 |

5 of the 12 were stopped. **The goal of 3 s in all is met where no second search runs, and missed where it does.** Next to the camera an LLM call takes about twice as
long as alone. On three clips, face tracking switched off after the key release saved 0.9 s.

**Time limit.** After `seconds` (3) the second search stops and the plain sentence stays. The clock is looked at between two LLM calls, so the limit is
passed by up to one call. It covers the gate too.

**Only if unsure.** The second look runs only if the confidence of the first sentence (`hush/quality.py`) is below -0.2. Clips 200-499 and 500-660, read once with this setting:

| Change to the plain search; second search ran on | True text, alone | True text, 4 earlier | Own output, alone | Own output, 4 earlier |
|---|---|---|---|---|
| Pick among 10 | -3.0 | -3.0 | -0.8 | -0.8 |
| Gate only | -2.5; 62% | -5.4; 87% | -1.7; 60% | -2.4; 88% |
| + only if unsure | -2.3; 39% | -5.1; 59% | -1.7; 40% | -2.5; 60% |
| **+ 3 s limit, speed of the machine alone** | -2.0; 39%, 5% stopped | **-4.4** [-5.7, -3.2]; 59%, 9% stopped | -1.3; 40%, 5% stopped | **-2.2** [-3.2, -1.2]; 60%, 9% stopped |
| + 3 s limit, everything twice as slow, about as in the app here | -0.8; 23% stopped | -1.6 [-2.4, -0.9]; 38% stopped | -0.6; 24% stopped | -1.0 [-1.6, -0.4]; 39% stopped |

The last two rows combine the measured time of every step (true text) with the saved sentences. "Another talk" stays within 0.1 points of the plain search in
all rows. **With 3 s on a machine that is twice as slow, picking among 10 is as good (own output) or better (true text) and takes less time.** So whether
`--context-search` is worth it depends on the computer. The Apple M4 is not measured: run `eval/r6_fusion_wait.py` with any face videos there (it needs the stored
encoder outputs), or read the `context` seconds the app prints for slow readings.

Tried on clips 0-199 for speed:

| Idea | Result |
|---|---|
| Smaller second search: beam 10 and 20 candidates / also margin 4 / beam 6, 12 candidates, margin 4 | with 4 earlier sentences -5.4 / -4.0 / -3.9 instead of -6.2 (true text), -1.9 / -0.6 / -0.6 instead of -2.3 (own). Beam 10 saves 6% of the time |
| Second look only below a confidence of -0.1 / -0.2 / -0.3 / -0.45 | -6.1 / -5.8 / -5.4 / -4.3 (true), -2.4 / -2.3 / -1.9 / -1.4 (own) |
| Reading 3 to 20 sentences of the first search ahead in one call | 12.6 calls become 12.3 to 9.6, the time stays the same |
| Stopping early when the time so far says that it will not make it | saves 0.1 to 0.7 s on average, sometimes stops one that would have made it. Not built |
| Guessing the time before starting, and picking among 10 instead of a search that would be too long | the time cannot be guessed (one in ten takes about twice the guess); fewer errors with the true text, more with own output. Not built |
| Waiting threads that spin instead of sleeping | 0.4 s faster alone, 3 s slower in the app |

Memory: 4.5 GB for lip models and LLM, 5.5 GB at the peak while loading. The LLM is the one `--context` already uses; the new part adds 0.02 GB. The app's
classes gave the saved run's sentence on 411 of 428 clips; the others are near ties that another number of threads rounds differently.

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
python eval/r6_fusion_final.py B _m6_ 0.6 0.4         # the tables; small letters (b, c, bc): first search at 0.15
python eval/r6_fusion_fast.py a _lm0m6_ _f10K20m6_    # smaller searches, only if unsure
python eval/r6_fusion_limit.py bc _m6_ marks_B.jsonl,marks_C.jsonl final    # time limit
python eval/r6_fusion_wait.py --seconds=3 VIDEO.mp4 ...   # key release to text in the app
python eval/r6_fusion_app.py B 30 run_B_b_m6_.jsonl   # the app's classes: parity, seconds, memory
pytest tests/test_fusion.py                           # 24 test cases, no downloads
```
