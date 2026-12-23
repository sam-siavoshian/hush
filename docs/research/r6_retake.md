# Say it again: two takes of one sentence read together

Round 6, branch `r6/retake`. Code: `hush/retake.py`, the `a` key and `--auto-again` in `hush/app.py`,
`tests/test_retake.py`. Scripts: `eval/r6_retake_*.py`. All tables: `eval/r6_retake_results.log`.

## Summary

- **A second take helps, and it is new information.** Reading both takes together lowers word errors on all three data
  sets: MEAD 57.0% → 49.1% (first look), CREMA-D 8.5% → 3.9%, Lombard Grid 6.3% → 4.3%. The control, the same take
  mirrored and shifted, gives 0.0 on MEAD and +0.1 on Lombard Grid.
- **Most of that comes from having a second take at all.** Taking the more confident of two takes already gives a large
  part. Reading them together adds 1.4 to 1.5 points on CREMA-D and Lombard Grid, and 3.1 on MEAD, where the interval
  includes zero.
- **Nothing beat the simple way**: pool the n-best lists of both takes and average each sentence's score. That is Liberman,
  Yuan and Stolcke's method for audio (ICASSP 2013); it equals a joint beam search and costs less.
- **It saves key presses and, on short sentences, no time.** On CREMA-D a repeat takes 4.5 to 6.3 s; fixing the word takes
  1.1 s. This is the open point before it can ship: MEAD's longer, worse-read sentences are being measured.
- **A repeat can be recognised without a key**, from the lips and not from the text: 71 to 97% found, 1 false alarm in
  2,698 pairs of different sentences.

Not claimed: anything about silent speech. No data set used here has the same person mouthing a sentence silently twice.

## Method

Two takes of the same words differ in timing, so frames cannot be averaged. The decoder does not care about time. Compared:

| Name | What it does |
|---|---|
| better of two | each take read alone; the one with the higher confidence (`hush/quality.py`) |
| joint search | one beam search; at each step both takes' log-probabilities are averaged, the language model counts once |
| pooled lists | every sentence in either n-best list gets its mean score over both takes (Liberman et al. 2013) |
| ROVER | both lists merged into one word network, the most probable word per slot |
| time alignment | the second take's encoder output warped onto the first's (DTW), then averaged |
| same take | control: the first take and its mirrored, 3-pixel-shifted copy, joint search |

App settings throughout: two models, beam 20, attention 0.9, CTC 0.1, language model 0.3, 8-bit decoders.

## Data

| Set | Used | Licence | What it is good for |
|---|---|---|---|
| CREMA-D | 601 groups of 3 takes, 91 people, 12 sentences | ODbL, authors' GitHub | many people; takes differ in emotion. Only 12 easy sentences, which the language model finds likely |
| Lombard Grid | 400 pairs, 54 people, 398 sentences | CC BY 4.0, Zenodo 3736465 | plain and Lombard take of each sentence |
| MEAD | 90 groups, 6 people, 62 sentences (first look) | research only, coordinator's machine | rich vocabulary, takes at three intensities |

People were split once into a tuning part (40%) and a report part. Nothing was chosen on the report part, but the default
settings had already been seen on the pooled CREMA-D data, so it is not a blind test.

**Lombard Grid is read with its word pattern instead of the language model** (4 x 4 x 4 x 25 x 10 x 4 sentences, all equally
likely). With the app's language model 78% of its words are wrong: BIN WHITE WITH V SIX SOON is not English to it. With the
pattern, only the lips decide. That makes it a clean test of information, and its error rates say nothing about the app.

Open video with real retakes was searched for (Zenodo, archive.org, NASA's API, web search) and hardly exists. DVIDS was
not used: its robots.txt excludes its search and download pages. One search request was sent there before that was read.

## Results: the whole sentence again

Word errors, change in points with 95% bootstrap intervals over sentences. MEAD: numbers from the coordinator's run.

| | CREMA-D, report (331 groups) | Lombard Grid, report (227) | MEAD, first look (90) |
|---|---|---|---|
| First take | 8.5% | 6.3% | 57.0% |
| Better of two | 5.3% | 5.7% | 52.2% |
| ROVER | 4.6% | 4.3% | |
| Pooled lists | 4.0% | not run | 49.1% |
| **Joint search** | **3.9%** | **4.3%** | **49.1%** |
| Joint against the first take | -4.6 (-6.4 to -3.0) | -2.1 (-3.2 to -1.1) | -7.9 (-13.1 to -2.8) |
| Joint against the better of two | -1.4 (-2.8 to -0.1) | -1.5 (-2.3 to -0.7) | -3.1 (-7.6 to +1.5) |
| Same take twice (control) against the first take | +0.9 (0.0 to +1.8) | +0.1 (-0.6 to +0.8) | 0.0 (-1.9 to +1.7) |

- On all 601 CREMA-D groups the edge over the better of two is -0.8 (-1.8 to +0.1): not secured. On the tuning half it is
  -0.1. Lombard Grid, where the interval excludes zero over people too, carries that claim.
- When the first take was unsure (below MID_CONF), MEAD goes from 61.8% to 53.8%, and below LOW_CONF from 83.8% to 73.5%.
  A take picked for being bad improves with any second take, so compare with the better of two there: 57.3% and 78.7%.
- On MEAD whole sentences stay mostly wrong: 1% → 6% perfect. The benefit is fewer fixes, not none.
- A third take: CREMA-D 3.3%, against 3.9% with two (on half of the groups). MEAD 48.9%, no better than two.
- Equal computing (Lombard Grid, 400 pairs): one model with two takes 5.3%, two models with one take 6.1%
  (-0.8, -1.7 to 0.0).
- The Lombard take, spoken louder and clearer, is not read better than the plain one (5.8% and 6.1%; -0.4, -1.5 to +0.7).
  Asking people to exaggerate has no support here.

**Variants tried on the tuning part: 5**, none reliably better than plain equal weights: lips weighted 1.5 and 2 times
against the language model; takes weighted by confidence at two strengths; time alignment (4.2% on Lombard Grid, the same
as joint, but 7.1% against 5.2% on CREMA-D). The defaults were kept.

## Results: repeating only the doubtful words

The second take was cut to the words that cover all errors, with 0.2 s more on each side, and read with the first guess's
other words fixed around it (`retake.decode_phrase`). 164 wrong first guesses on CREMA-D, both parts together:

| | Words wrong | Sentences right | Video |
|---|---|---|---|
| First guess | 37.7% | 0% | |
| Whole sentence again | 14.5% | 53% | 2.6 s |
| Wrong words, read on their own and put in place | 26.1% | 15% | 0.8 s |
| Wrong words, both takes and the words around them | 17.5% | 39% | 0.8 s |
| The same with one more word on each side | 15.8% | 45% | 1.1 s |
| Wrong words, place not marked but found | 25.1% | 24% | 0.8 s |

The words around the phrase matter: 26.1% without them, 17.5% with them. The place is found 77% of the time from the wrong
words alone and 96% with one more word on each side. Two other weights of the repeat (0.5, 2) were tried: 0.5 is worse, 2 is
about the same. **The clips are cut out of fluent speech**; words spoken on their own look different, probably clearer.

### Does it save the user time?

The simulated user of `eval/wc_sim.py`, with 0.2 s per key press. Seconds per wrong sentence, CREMA-D:

| | Keys per word | Seconds | If reading took no time | Best possible choice of when to repeat |
|---|---|---|---|---|
| Today's fix keys | 1.08 | 1.1 | | |
| Whole sentence again, then keys | 0.61 | 6.3 | 3.4 | 1.08 against 1.09 |
| Wrong words again, then keys | 0.99 | 4.5 | 2.0 | 0.92 against 1.09 |

**No.** Most of these sentences need one or two keys. Even with instant reading and a user who always knows when a repeat
pays, at most 0.17 s is saved. At 0.5 s per key a repeat still loses. The model favours the keys: finding the wrong word
and reading the other guesses cost it nothing. The search times were measured on one thread of a busy machine.

A repeat can only pay where fixing needs many keys: long sentences read badly, which is what MEAD and silent speech are.

## Results: noticing a repeat without a key

`retake.alike` asks how much worse each take's lips explain the other take's readings than their own best one. People of
the report part; thresholds set on the tuning part.

| | CREMA-D: AUC | Lombard Grid: AUC | Lombard Grid: found at 1% false alarms |
|---|---|---|---|
| Words the two first guesses share | 0.986 | 0.833 | 43% |
| Letters, best pair of 5 readings each | 0.998 | 0.947 | 57% |
| **Lips** | 0.998 | **0.995** | **89%** |

Lombard Grid is the hard case: all sentences look alike and 78% of words are misread (this test uses the app's language
model). The app's threshold is strict: it finds 97% of repeats on CREMA-D and 71% on Lombard Grid, with 0 false alarms in
1,803 and 1 in 895 (both parts together, so partly the data it was set on).

### What if Hush replaced the typed sentence by itself?

An estimate (`eval/r6_retake_auto.py`), not a feature: today `--auto-again` acts only on an unsure sentence that is not typed
yet. Assumed: people repeat a sentence when it was read wrong. Without the feature they delete the old sentence and fix the
new one; with it, both takes are pooled and replace the old one. People of the report part, the app's strict threshold:

| | CREMA-D (82 repeats) | Lombard Grid, app's language model (172) |
|---|---|---|
| Repeats noticed | 93% | 73% |
| False replacements | 0 of 993 (under 0.3%) | 0 of 514 (under 0.6%) |
| Words wrong, repeat alone | 17.2% | 77.1% |
| Change in words wrong from replacing | -4.2 (-8.1 to -0.5) | -1.4 (-3.4 to +0.6) |
| Keys saved per repeat, if deleting takes 1 key per word | 5.2 (4.6 to 5.9) | 4.2 (3.6 to 4.8) |
| Keys saved per repeat, if deleting takes 1 key | 1.5 (1.1 to 2.0) | 0.5 (0.1 to 1.0) |

- **The gain is mostly tidying up, not accuracy.** On all of CREMA-D the change in words wrong is -1.4 (-4.2 to +1.3).
- **It needs an undo key.** A false replacement can lose two sentences. If both must be typed again, and false alarms are at
  the upper limit above, the feature saves keys only when more than 2.9% (CREMA-D) or 6.4% (Lombard Grid) of takes are
  repeats, or 9% and 35% if deleting takes one key. With an undo of two keys: 0.1% to 2.1%.
- **The looser threshold is not worth it**: on Lombard Grid it notices 89% but replaces wrongly 5 times in 514.
- **Not covered: the sentence said again with one word changed on purpose** ("at five", then "at six"). Only 12 of the 895
  Lombard pairs share four or more of their six words; the strict threshold took none for a repeat, the looser one 2. That
  is too few to rely on. Nor can keys count a sentence that is lost without being noticed.

## In the app (this branch only)

- **`a`**: the next take is the same sentence. Both takes are pooled, up to three. An unsure sentence is typed if it is now
  sure, or goes on waiting; a typed sentence is corrected in place. The window offers it for every unsure sentence.
- **`--auto-again`**, off by default: while an unsure sentence waits, a repeat is noticed without the key.
- Pooling needs nothing from the search but its lists and took 0.15 to 0.5 s on ten clips, on top of reading the new take.
  Encoder outputs are kept in memory only. Takes read with different personal models are never combined.
- Not covered: takes cut at pauses (over 6 s). The app window (`hush/ui`) has no button for it.
- `hush/fast.py` now keeps the projections of several videos per layer; before, two takes would have overwritten each other.

**Recommendation: do not merge the key yet.** It should ship only if MEAD shows saved time or a clear gain on hard sentences.

## Limits

- Everything here is spoken aloud. Two silent takes share whatever silence does to the lips, so the gain may be smaller.
  `eval/r6_retake_soni.py` gives an upper bound from SoniSpeech, no more. What would settle it: one person mouthing 30 to
  50 sentences twice.
- Takes differ in emotion, intensity or style. Takes a user makes seconds apart may be more alike and so add less, or be
  clearer on purpose and add more.
- CREMA-D has 12 sentences. By sentence the joint search beats the better of two on 7, loses on 3 and ties on 2.
- No person has used it. Times come from a cost model.
- Joint decoding of repeats is old in audio. Only its use for lip reading, the fixed-context phrase repeat and the lips-based
  repeat detector may be new, and no thorough literature search was done here.

## Reproduce

    python eval/r6_retake_prep.py cremad --procs 4 --limit 600     # then: lombard --limit 800
    python eval/r6_retake_eval.py cremad --arms base,joint,union,three,same,single
    python eval/r6_retake_eval.py lombardg --arms base,joint,single,same --limit 400
    python eval/r6_retake_stats.py cremad --half report
    python eval/r6_retake_phrase.py cremad; python eval/r6_retake_phrase.py cremad --report; python eval/r6_retake_cost.py cremad
    python eval/r6_retake_same.py cremad; python eval/r6_retake_same.py cremad --report
    python eval/r6_retake_mead.py                                  # one command, MEAD already on the machine
