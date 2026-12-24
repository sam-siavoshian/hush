# Round 6: a sentence cut in two by a pause, read again as one

**Question.** Hands-free, a pause of about a second ends the take, also in the middle of a sentence. Each half is then read
without the other. Does it help to read both halves together afterwards, and when is that safe?

**Answer.** On made-up interruptions, yes: 22.4% -> 16.7% of words wrong (-5.7 points, 95% interval -8.4 to -3.2), and no
harm on whole sentences with a normal rest between them (0 joins in 135 chances; 1 harmless one through the app). On real pauses it is **not shown**: there
were too few. In 41% of the joins the text already typed had to change, so it only works where Hush can see that text.
It is in the app as `--join-pauses`, **off by default**.

## How it was measured

Today's rule detector (`MouthActivity`), both lip models, CREMA-D. Two takes with at most 3 s without lip movement between
them are also read as one clip, with 0.6 s of the rest kept. Script: `eval/r6_join.py`; numbers: `eval/r6_join_results.log`.

| Set | What it is | Test |
|---|---|---|
| paused | whole sentences, 1.6 s rest between them; joining can only do harm | 15 speakers, 180 sentences |
| held | the same, half the sentences interrupted for 1.0-2.2 s at a random word boundary, the mouth held still | same speakers |
| broken | the same interruptions, but four frames played back and forth | same speakers |
| real | pauses of 0.7-3 s in NASA interviews, the same person going on | 3 + 7 people, 22 pairs |

**The rule** uses the joint text if (1) the language model finds the first text unfinished, log P(end) < -2, and (2) the
joint reading scores more than 4 above both separate scores together. Chosen from 90 settings on 13 other speakers.

## Results on the test speakers (words wrong, change against two texts, 95% interval over speakers)

| | paused | held |
|---|---|---|
| two texts (today) | 6.6% | 22.4% |
| always joint | 7.9%, +1.3 (-1.0 to +3.6) | 19.3%, -3.1 (-6.3 to -0.3) |
| **by rule** | 6.6%, no joins | **16.7%, -5.7 (-8.4 to -3.2)** |
| by rule, typed text never changed | 6.6%, no joins | 19.9%, -2.5 (-3.8 to -1.3) |
| second half read with the first as context, no joint reading | 6.2%, -0.4 (-0.7 to -0.1) | 22.1%, -0.3 (-1.2 to +0.5) |
| if one knew which halves belong together | 6.6% | 12.6%, -9.8 (-12.6 to -7.0) |

- On held, the rule joined 38 of the 69 cut sentences and wrongly joined 8 pairs that were not one sentence.
- **Text already typed:** in 19 of the 46 joins (41%) the joint text does not begin with the words typed first.
- **Time:** 1.6-1.8 s for a joint reading on this 4-core machine, before the second half appears. Needed for 36 of 135 pairs on
  paused (in vain) and 123 of 200 on held.
- **broken** (validation and test): no clear effect, +0.1 (-2.0 to +2.1) and -0.2 (-1.7 to +1.5).
- **Real pauses:** 3 pairs from test interviews, too few to say anything. 19 pairs from the detector's training interviews (never used
  for joining): 37.8 -> 36.0% (-1.9, -4.2 to -0.2), from only 4 joins. The reference is itself speech recognition with words
  missing. This neither confirms nor contradicts the gain.

## In the app

The app's own code (`Hush._process`, `Typist`) with the real lip models and a simulated text field, on the same 15 speakers
(`r6_join.py app`): held 22.4 -> 16.8% (-5.6, -8.6 to -2.7), 45 joins in 228 takes; paused 6.5 -> 6.5%, 1 join in 159 takes,
no word changed. Averaged over all takes the option costs 0.8 s (held) and 0.5 s (paused) a take. Not tried: a real text field on a Mac.

With `--join-pauses` the first text is replaced only if macOS shows it still directly before the cursor, checked before and
after the joint reading. In every other case both texts are typed as today: other systems, copy mode, text typed or clicked in
between, a corrected or "Not sure" sentence. It stays out when `--context` or Ollama is on (their scores are not comparable). The
half sentence's automatic training clip is dropped, and joint clips are not saved for training.

The variant that never changes typed text gains less than half (-2.5) and was not built.

## What went wrong, and what is uncertain

- **The first test set was flawed.** I first made only *broken*. Playing four frames of speech back and forth keeps the mouth
  trembling, so the rule detector did not cut 69 of its 90 interrupted test sentences. I found this after seeing test results
  (rule then: -2 replaced by -1.5, gain 0 instead of 4; test broken +0.3, paused -0.9), made *held*, and chose the rule again on
  validation paused + held. So the test speakers had been seen once, though not with this set or this rule.
- *held* is kind to joining: the lips freeze between two words and continue exactly where they stopped. Real speakers close
  their mouth, breathe, or start over. Expect less than -5.7.
- How much this matters depends on how often you pause in mid-sentence. In *held* that is every second sentence.
- 20 of the 90 interrupted test sentences lost a short piece before any joining, because takes with too little movement are
  thrown away. Joining does not bring those back.
- A better judge of which halves belong together could gain up to 4 more points on *held* (12.6% against 16.7%).

## With a language-model weight of 0.15

`main` is about to change the weight from 0.3 to 0.15. The margin of 4 was chosen at 0.3, so the same rule was run again, unchanged, on
the 13 validation speakers (no new search; the test speakers were not used):

| validation | two texts | by rule | joined: one sentence / two |
|---|---|---|---|
| held, 0.3 | 18.0% | 11.5%, -6.5 (-9.8 to -3.7) | 41 / 8 |
| held, 0.15 | 17.5% | 11.8%, -5.6 (-8.5 to -3.3) | 34 / 1 |
| paused, 0.3 and 0.15 | 4.0% and 3.4% | the same, no joins | 0 / 0 |

The rule holds. It is somewhat more careful at 0.15: fewer joins, almost none of them wrong.

## What would settle it: one silent recording

`uv run python eval/r6_activity_silent.py record` shows 34 sentences to mouth silently: 18 with a stop inside the sentence, 10 with a stop between
two whole sentences (where joining can only do harm), 6 without a stop. It takes about 8 minutes and never more than 10. Both detectors run on
the same video, the takes are read with joining off and on, and one block of numbers is printed. The criteria are fixed in the file. Only the takes'
mouth crops and their times are kept, on that computer.

`eval/r6_activity_standin.py` ran the whole session without a person (CREMA-D as camera video, 34 sentences, 2 speakers): it works, 79 MB kept,
and it read "NOT SHOWN" (-2.6, -7.9 to +2.2; 12 of 15 sentences with a stop inside were cut, 10 joined, none wrongly).
**That also shows the limit of one session:** the interval is about 5 points wide on each side, so only a gain of roughly 5 points or more
can pass. "NOT SHOWN" would mean "not proven", not "useless".
