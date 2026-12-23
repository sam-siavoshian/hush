# Say it again: two takes of one sentence read together

Round 6, branch `r6/retake`. In the app: `hush/retake.py` and `--repeats` in `hush/app.py`, tests in `tests/test_retake.py`.
Study: `eval/r6_retake_*.py`. All tables made here: `eval/r6_retake_results.log`.

## Summary

- **Saying it again helps.** On MEAD, the only set here with a rich vocabulary, a second take brings word errors from 51.7%
  to 48.2% (-3.5 points, 95% interval -6.2 to -0.7), and from 76.4% to 70.1% when Hush was unsure of the first (-6.3).
- **Reading both takes together is not better than keeping the more confident reading.** On MEAD the joint search is exactly
  level with it: +0.0 (-2.5 to +2.5). It wins clearly only on Lombard Grid (-1.5, -2.3 to -0.7), whose fixed word pattern
  is nothing like dictation. The new idea of this study did not hold where it counts.
- **A first look at MEAD had promised more**: -7.9 on 90 groups against -3.5 on all 300.
- The second take is new information, not more computing: the same take read twice gains nothing.
- **On short sentences it saves no time** against fixing the word: 4.5 to 6.3 s against 1.1 s on CREMA-D.
- **Hush can notice a repeat by itself**, from the lips and not from the text: on MEAD, with a
  threshold set on the other two sets, it finds 73% of repeats with 1 false alarm in 900 pairs of different sentences. This is what the app patch uses, off by default.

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
| MEAD | 300 groups, 6 people, 118 sentences, 2,828 words | research only, coordinator's machine | rich vocabulary, takes at three intensities |

People were split once into a tuning part (40%) and a report part. Nothing was chosen on the report part, but the default
settings had already been seen on the pooled CREMA-D data, so it is not a blind test.

**Lombard Grid is read with its word pattern instead of the language model** (4 x 4 x 4 x 25 x 10 x 4 sentences, all equally
likely). With the app's language model 78% of its words are wrong: BIN WHITE WITH V SIX SOON is not English to it. With the
pattern, only the lips decide. That makes it a clean test of information, and its error rates say nothing about the app.

Open video with real retakes was searched for (Zenodo, archive.org, NASA's API, web search) and hardly exists. DVIDS was
not used: its robots.txt excludes its search and download pages. One search request was sent there before that was read.

## Results: the whole sentence again

Word errors, change in points with 95% bootstrap intervals over sentences. MEAD: the coordinator's run, with the settings
fixed here beforehand.

| | CREMA-D, report (331 groups) | Lombard Grid, report (227) | **MEAD (300)** |
|---|---|---|---|
| First take | 8.5% | 6.3% | 51.7% |
| **Better of two** | 5.3% | 5.7% | **48.2%** |
| ROVER | 4.6% | 4.3% | 47.7% |
| Pooled lists | 4.0% | not run | 47.7% |
| Joint search | 3.9% | 4.3% | 48.2% |
| Better of two against the first take | -3.2 (-5.0 to -1.5) | -0.6 (-1.7 to +0.4) | -3.5 (-6.2 to -0.7) |
| Joint against the first take | -4.6 (-6.4 to -3.0) | -2.1 (-3.2 to -1.1) | -3.5 (-6.4 to -0.4) |
| Joint against the better of two | -1.4 (-2.8 to -0.1) | -1.5 (-2.3 to -0.7) | +0.0 (-2.5 to +2.5) |
| Same take twice (control) against the first take | +0.9 (0.0 to +1.8) | +0.1 (-0.6 to +0.8) | -0.5 (-1.6 to +0.5) |

When Hush was unsure of the first take (below LOW_CONF, 114 MEAD groups): first 76.4%, better of two 70.1% (-6.3, -12.3 to
-0.3), ROVER 68.5% (-7.9, -12.4 to -3.5), joint 67.7% (-8.7, -14.6 to -2.5), joint with three takes 64.0%. Joint against the
better of two there: -2.3 (-7.6 to +2.9). Taking always the right one of two would give 40.3% on all of MEAD, so choosing
between two readings, not mixing them, has the most room left.

- On all 601 CREMA-D groups the edge over the better of two is -0.8 (-1.8 to +0.1): not secured. On the tuning half it is
  -0.1.
- Whole sentences on MEAD stay mostly wrong (first look: 1% → 6% perfect). The benefit is fewer fixes, not none.
- A third take: CREMA-D 3.3%, against 3.9% with two (on half of the groups). MEAD: joint 45.8%, best of three 45.4%.
- Equal computing (Lombard Grid, 400 pairs): one model with two takes 5.3%, two models with one take 6.1%
  (-0.8, -1.7 to 0.0).
- The Lombard take, spoken louder and clearer, is not read better than the plain one (5.8% and 6.1%; -0.4, -1.5 to +0.7).
  Asking people to exaggerate has no support here.

**Variants tried on the tuning part: 5**, none reliably better than plain equal weights: lips weighted 1.5 and 2 times
against the language model; takes weighted by confidence at two strengths; time alignment (4.2% on Lombard Grid, the same
as joint, but 7.1% against 5.2% on CREMA-D). The defaults were kept.

## Results: repeating only the doubtful words

The second take was cut to the words that cover all errors, with 0.2 s more on each side, and read with the first guess's
other words fixed around it (`r6_retake_joint.decode_phrase`). 164 wrong first guesses on CREMA-D, both parts together:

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

### The same on longer sentences, and what the marks alone do

MEAD: six people, 285 sentences whose first guess was wrong (`eval/r6_retake_phrase.py mead`). The errors are marked exactly, as if by a perfect user.
Repeating only the marked words: 54.8% -> 47.2% (-7.6, -10.0 to -5.3) with 2.3 s of video. The whole sentence again: 50.8% (-4.0) with 3.8 s.

But marks help by themselves: the words that are right cannot get worse. So the control (`eval/r6_retake_marks.py`, stopped at its time limit after 232 of
the 285, taken in random order):

| | Words wrong | Against the first guess | Sentences right |
|---|---|---|---|
| First guess | 56.2% | | 0% |
| Marks, no second take: the marked place read again from the first | 56.1% | -0.1 (-1.6 to +1.5) | 3% |
| Whole sentence again, no marks | 52.4% | -3.7 (-7.4 to 0.0) | 3% |
| Whole sentence again, only the marked place may change | 49.4% | -6.8 (-10.0 to -3.6) | 6% |
| Only the marked words again | 49.0% | -7.2 (-9.8 to -4.4) | 2% |

Never offering the marked reading again gives about one point more in each of the last four rows (the last: 48.1%).

- **The gain comes from the repeat**, not from the marks: with the same marks, repeating is 7.1 points better (4.3 to 9.8) than reading the first take again.
- **Repeating less is as good, not better.** With marks, the short repeat and the whole one are equal (-0.4, -2.4 to +1.6). The short one only saves 1.5 s
  of speaking. The advantage over an unmarked repeat is what the marks add.
- **It rarely finishes the job here**: 2 to 6% of the sentences end up fully right (at most 8% when the marked reading is not offered again), so the user still has to fix words by hand. On CREMA-D's short sentences
  it was 39%, and the whole sentence again was better there (53%).
- Found without marks, the place is right 86% of the time, but the gain falls to -2.7 points.

So this is not a feature of the app. Limits: spoken aloud, clean video, the repeat is cut from fluent speech, perfect marks, language-model weight 0.3.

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

`hush.retake.alike` asks how much worse each take's lips explain the other take's readings than their own best one. People of
the report part; thresholds set on the tuning part.

| | CREMA-D: AUC | Lombard Grid: AUC | Lombard Grid: found at 1% false alarms |
|---|---|---|---|
| Words the two first guesses share | 0.986 | 0.833 | 43% |
| Letters, best pair of 5 readings each | 0.998 | 0.947 | 57% |
| **Lips** | 0.998 | **0.995** | **89%** |

Lombard Grid is the hard case: all sentences look alike and 78% of words are misread (this test uses the app's language
model). The app's threshold is strict: it finds 97% of repeats on CREMA-D and 71% on Lombard Grid, with 0 false alarms in
1,803 and 1 in 895 (both parts together, so partly the data it was set on).

**The test on MEAD** (the coordinator's run; six people, 300 repeats, 900 pairs of different sentences; the threshold was fixed
before): 220 of 300 found (73%), **1 false alarm in 900** (0.1%; 95% interval 0.003% to 0.6%). A looser threshold (-2.71), for
information only: 252 found (84%), 4 false. The other sentences were drawn by chance, except that one in three is the one
sharing the most words in the same places. Sentences changed by one word on purpose are still not covered.

### What if Hush replaced the typed sentence by itself?

An estimate (`eval/r6_retake_auto.py`), made before the patch below, for pooled readings and without its safeguards. Assumed: people repeat a sentence when it was read wrong. Without the feature they delete the old sentence and fix the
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
- **A wrong replacement must be cheap to put right.** A false replacement can lose two sentences. If both must be typed again, and false alarms are at
  the upper limit above, the feature saves keys only when more than 2.9% (CREMA-D) or 6.4% (Lombard Grid) of takes are
  repeats, or 9% and 35% if deleting takes one key. With an undo of two keys: 0.1% to 2.1%.
- **The looser threshold is not worth it**: on Lombard Grid it notices 89% but replaces wrongly 5 times in 514.
- **Not covered: the sentence said again with one word changed on purpose** ("at five", then "at six"). Only 12 of the 895
  Lombard pairs share four or more of their six words; the strict threshold took none for a repeat, the looser one 2. That
  is too few to rely on. Nor can keys count a sentence that is lost without being noticed.

## In the app: `--repeats`, off by default

When a sentence is mouthed within a minute of the last one and says the same (`hush.retake.alike` above -1.81):

- **The more confident reading stays, the other one is the first alternative.** Nothing is mixed. ROVER was level or a little
  better, but can write a sentence nobody read, for which the app has no word guesses.
- **Typed text is deleted only when the system shows it standing right before the cursor** (macOS, the reader of
  `--cursor-context`; that reader was never tried on a real Mac). If you clicked elsewhere, typed something, or the field
  cannot be read, nothing is deleted and the new reading is offered. On other systems that is always so.
- An unsure sentence that waits is typed if its repeat was read surely.
- A sentence you corrected, or read with another personal model, or a long take read in pieces, is never treated this way.
- Both takes are left out of the automatic training clips: one of them was probably wrong.
- In the app window the sentence stays one line, with the other reading under "Or did you say".
- **A false alarm** leaves one of two different sentences untyped. It is not lost: it is the first alternative, a click away.
- Cost: 0.2 s on one thread for an ordinary new sentence within that minute, 0.4 to 0.5 s for a repeat (medians, 117 pairs).

Checked with the app's faster search on 117 repeats and 117 other pairs: same decisions as in the study (CREMA-D 61 of 61
found; Lombard Grid 38 of 56, study 40), no false alarm. The joint search, the pooled lists and the phrase repeat are
study code now (`eval/r6_retake_joint.py`).

**Recommendation:** merge as an option; turn it on by default only after someone has used it on a Mac, and after a test of
sentences said again with one word changed on purpose.

## Limits

- **Not measured: a second take after personal training.** `eval/r6_retake_mead.py --adapter c150` is ready and was not run.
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
