# Whose text is the context? (`--context` with Hush's own output, and `--cursor-context`)

Status: measured on LRS3 with a simulation of Hush's earlier output (see "Limits"). `--cursor-context` is
built as an opt-in for macOS and unit-tested against a stand-in for the system calls. **It has not been run
on a Mac.**

## Question

`--context` re-ranks the lip-reader's top 10 guesses with Qwen2.5-0.5B, given the last 100 words written
before. It is the largest measured gain on LRS3 (20.8% → 18.9% in the README; -2.6 points on clips 300-499
in `personal_lm.md`). Those runs gave it the true preceding text of the TED talk. In the app the context is
`Hush.history`: the sentences Hush typed, with about one word in four wrong unless the user fixed them with
Hush's keys. How much of the gain is left with that context, and would reading the real text before the
cursor be better?

## What was already known

- `eval/context_rescore.log` has the true text with 25% of its words replaced at random (`w100n25`,
  `s2n25`): "between +0.1 and -1.2 points: not a reliable gain". Random words are not what Hush's mistakes
  look like, and that run used other n-best lists and tuned weights.
- The same log has Hush's real output as context (`snipS`: its first guess for up to three earlier LRS3 test
  clips of the same talk) next to the true text of those clips (`snipT`). Neither helped. Those clips are not
  the text just before the sentence, so this says little about the question.
- Hush's own output for the sentences just before a clip was never used as context, and it cannot be
  produced: LRS3 has video only for the test clips. Earlier test clips of the same talk cover 3% of the 100
  context words (2,009 of 61,767).

## Experiment

`eval/cursorctx_build.py` (contexts), `eval/cursorctx_score.py` (LLM scores, cached),
`eval/cursorctx_report.py` (tables), full output in `eval/cursorctx_results.log`.

- Clips, n-best lists and re-ranker are the app's: two models voting, beam 20 (cached lists of
  `eval/mbr_nbest.py`), `hush.llm.NBestRescorer` with Qwen2.5-0.5B and the app's weights (0.7 and -0.5), top
  10, last 100 words. **Nothing was tuned.**
- Splits as before: **B** = clips 300-499 is the report. **C** = the other 261 clips is a second test; several
  earlier studies have already used C as a test set. A = clips 0-199 is in the log for reference.
- 186 of the 200 clips of B have transcript context (242 of 261 in C). The others keep the first guess in
  every arm and stay in the totals.
- Intervals: paired bootstrap over sentences, 95%, 10,000 resamples.

Arms (the context always ends just before the clip):

| arm | context |
|---|---|
| (a) | none: the lip-reader's first guess |
| (b) | the true text as the transcript has it, with its commas and sentences (the arm behind the README numbers) |
| (b2) | the same words as Hush types them: utterances of at most 12 words, each in sentence case with a full stop, no commas. This is the history of a user who corrected everything |
| (c) | (b2) with Hush's errors. **Simulated**: each utterance gets the errors of one real Hush result for another clip with the same number of words (from the other two splits): wrong, missing and added words at the same places, with the words Hush wrote there. Three random draws on B, one on C |
| (d) | (c) after the user fixed what Hush pointed at: a wrong word that the app underlines (`hush/wordnet.py`, slot posterior under 0.9) is put right, and so is every sentence the app holds back as unsure (confidence under -0.87) |
| (c+) | (c) where the earlier sentences are what the app would have typed with `--context` on: the first guess after re-ranking with their own simulated context, not the plain first guess |
| stale | the true last 100 words of a different talk: history left over from another document |
| random 25% | (b) with 25% of the words replaced at random, the README's earlier noisy arm |
| earlier clips | all earlier LRS3 test clips of the same talk, true or as Hush read them: real output, but not adjacent text |

The simulated context has 26.6% of its words wrong on B (23% on A and C), and 5.9% after the fixes of (d).

## Results

Split B, the report (200 clips, 1478 words; best possible pick from the top 10: 14.8%):

| arm | WER | change | 95% interval | sentences better / worse |
|---|---|---|---|---|
| (a) no context | 22.12% | | | |
| (b) true text | 19.55% | -2.57 | -4.10 to -1.11 | 39 / 13 |
| (b2) true words, typed as Hush types them | 20.37% | -1.76 | -3.51 to +0.07 | 37 / 14 |
| (c) own output, simulated (mean of 3 draws) | 21.38% | -0.74 | -2.20 to +0.81 | 23-30 / 14-16 per draw |
| (d) own output, flagged words fixed (mean of 3 draws) | 20.48% | -1.65 | -3.33 to +0.14 | 35-37 / 13-15 per draw |
| (c+) own output after its own re-ranking (1 draw) | 21.52% | -0.61 | -2.16 to +1.00 | 25 / 14 |
| stale: text of another talk | 24.49% | **+2.37** | +0.79 to +4.13 | 13 / 28 |
| random 25% wrong words | 21.31% | -0.81 | -2.03 to +0.50 | 25 / 11 |
| earlier test clips, true | 23.21% | +1.08 | -0.13 to +2.40 | 10 / 16 |
| earlier test clips, as Hush read them | 23.88% | +1.76 | +0.38 to +3.31 | 11 / 19 |

One arm against another on B (negative: the first is better):

| | change | 95% interval |
|---|---|---|
| (b) true text vs (c) own output | **-1.83** | -3.13 to -0.68 |
| (b2) vs (c): the same format, only the errors differ | **-1.01** | -1.83 to -0.22 |
| (d) flagged words fixed vs (c) | **-0.90** | -1.54 to -0.30 |
| (b) vs (d) | -0.92 | -2.15 to +0.10 |
| (b) vs (b2): commas and real sentences | -0.81 | -2.12 to +0.32 |
| stale vs (c) | +3.11 | +1.49 to +4.92 |

Second test, split C (261 clips, 1919 words; used as a test before) and B+C together (461 clips, 3397 words):

| arm | C: WER | C: change (interval) | B+C: WER | B+C: change (interval) |
|---|---|---|---|---|
| (a) no context | 25.53% | | 24.05% | |
| (b) true text | 22.98% | -2.55 (-4.00 to -1.21) | 21.49% | -2.56 (-3.63 to -1.55) |
| (b2) true words, Hush format | 23.35% | -2.19 (-3.61 to -0.82) | 22.05% | -2.00 (-3.12 to -0.93) |
| (c) own output, simulated (1 draw on C) | 24.91% | -0.63 (-1.85 to +0.54) | 23.49% | -0.56 (-1.52 to +0.41) |
| (d) flagged words fixed | 23.87% | -1.67 (-3.00 to -0.39) | 22.46% | -1.59 (-2.69 to -0.51) |
| (c+) own output after its own re-ranking | 24.75% | -0.78 (-2.02 to +0.41) | 23.34% | -0.71 (-1.68 to +0.24) |
| stale: another talk | 27.51% | +1.98 (+0.52 to +3.52) | 26.20% | +2.15 (+1.07 to +3.29) |
| (b) vs (c) | | -1.93 (-3.26 to -0.68) | | -2.00 (-2.99 to -1.09) |
| (d) vs (c) | | -1.04 (-1.82 to -0.33) | | -1.03 (-1.64 to -0.45) |

Split A agrees in direction ((b) -1.97, (c) -0.93, stale +2.28; (b) vs (c) -1.05, interval -2.26 to +0.06).

### Fluent wrong context leading the re-ranker astray (split B, draw 0)

```
own context:  ...All colors run none of us solid → "I'm going to send us solid. Don't look for shadow behind me.
              And they'll be able to. I live cycles of light and darkness."
said:         RHYTHM IS HALF SILENCE
first guess:  RHYTHM IS HALF SILENCE            (right; kept with the true context)
with own:     WHETHER IT BE TO HAVE SILENCE     (5 wrong)

own context:  "...I think she was following me video. I said he'd be an first train."
              (true: "...following me at that point. I said he'd be an unexpected ally.")
said:         AND NOT JUST THAT
first guess:  AND NOT JUST THAT                 (right; kept with the true context)
with own:     AND I SAID THAT                   (2 wrong: it echoes "I said" from the context)

own context:  "...What. That's what I said. He couldn't understand that. ... This was going the way we live in this city."
              (true: "...What. I couldn't understand. ... This is the way we live in this city.")
said:         I MAY NEVER GO TO YOUR HOUSE YOU MAY NEVER COME TO MY HOUSE
first guess:  I MAY NEVER GO TO YOUR HOUSE OR WHATEVER COMES ABOUT   (7 wrong; kept with the true context)
with own:     I MEAN I'VE HEARD YOU SAY IT'S ABOUT                   (12 wrong)

own context:  "...Was probably a good where expect that new. Summed it out of the way."
              (true: "...where could new housing go. And what about cars.")
said:         OUR CITY COULDN'T POSSIBLY HANDLE ANY MORE CARS
first guess:  HE COULDN'T POSSIBLY HANDLE ANY MORE CARS
with true:    OUR CITY COULDN'T POSSIBLY HANDLE ANY MORE CARS   (the context was about the city and cars)
with own:     HE COULDN'T POSSIBLY HANDLE ANY MORE CARS         (the words that carried the topic were lost)
```

The usual loss is the last kind: the wrong context does not push toward a bad guess, it just no longer
holds the words that would have picked the right one. The own-output context made the first guess worse in
14 sentences of B and the true text in 13; the difference is in how many it repaired (23 against 39).

## What it means

1. **With Hush's own uncorrected output as the context, most of the gain is gone.** -0.7 points on B where
   the true text gives -2.6, and the interval includes zero (C: -0.6, B+C: -0.6, intervals include zero).
   About a quarter of the gain is left. The true text beats own output by 1.8 points on B (interval 0.7 to
   3.1) and by 2.0 on B+C. Letting the earlier sentences go through their own re-ranking first, as the app
   does, changes little: (c+) is within 0.2 points of (c) on the same draw, and the true text still beats
   it by 2.0 on B (interval 0.7 to 3.4). The README already says to fix mistakes; this is what that is worth.
2. **Fixing what Hush flags gets most of it back.** (d) is within 0.1-0.5 points of the fully corrected
   history (b2), and 0.9 better than (c). This is an optimistic user: every flagged wrong word is fixed.
3. **Format costs a little.** The transcript's own punctuation is 0.4-0.8 points better than the same words
   as Hush types them. The interval includes zero on both splits.
4. **Context from another document does harm**: +2.4 points on B, +2.2 on B+C, intervals exclude zero. This
   is the case of a user who dictates into one window and then moves to another, with `Hush.history` still
   holding the first. It was not known before this run, and it is a reason not to make `--context` a default
   while the context is the session history.
5. **Topic alone is not enough.** Earlier clips of the same talk, even as true text, did not help (B: +1.1,
   C: +0.1). What helps is the text that comes just before.

So the context should be the real text before the cursor: it has the user's hand edits, the text that was
there before Hush started, the document's own punctuation, and it is never another document's text.
It does not help with mistakes left standing in the document; those are in the real text too.

## What was built: `--cursor-context` (opt-in, macOS)

- `hush/cursor.py`: `text_before_cursor()` reads up to 1000 characters before the insertion point of the
  focused text field through the Accessibility API (PyObjC, which the typing code already uses):
  system-wide element → `AXFocusedUIElement` → `AXRole`/`AXSubrole` → `AXSelectedTextRange` →
  `AXStringForRange` for just that stretch, or a slice of `AXValue` when the field has no ranged read.
- Never read: a field whose role or subrole is `AXSecureTextField`, and anything that is not a text field
  (`AXTextArea`, `AXTextField`, `AXComboBox`). The check comes before any text is asked for.
- Nothing is written to disk or logged, and errors are swallowed without their message. In memory the text
  lives in the re-ranker's context cache until the next sentence replaces it, as the history does today.
- It is read when a sentence has been mouthed, and once more right after the sentence is typed so the
  re-ranker can read the new context while the next sentence is mouthed. There is no polling.
- Fallback to `Hush.history` when nothing can be read: not macOS, PyObjC missing, no Accessibility
  permission, no focused element, not a text field, no insertion point, or the app does not answer within
  0.25 s. An empty field counts as read and gives no context (finding 4).
- `python -m hush.app --cursor-context` implies `--context`. Without the flag nothing changes. The optional
  Ollama correction keeps using the history. Changes in `hush/app.py`: the flag, a start-up line, and
  `Hush.rerank_context()`.
- Tests: `tests/test_cursor.py` (13 tests) with a fake Accessibility layer.

## Limits

- **Arm (c) is a simulation.** The errors are real Hush errors, but moved onto other sentences: the wrong
  words are words Hush wrote for a different clip, so they are less related to the true words (in look and
  in meaning) than a real misreading would be, and the result is less fluent. Real own-output context could
  be better or worse than this. The random-word arm, a cruder simulation, lands in the same place (-0.8 on
  B). A real measurement needs consecutive recorded sentences, which the "ordered text" recording in the
  research plan would give.
- (c+) changes only the earlier sentences' first guess, in one round; flags for (d) come from the plain
  first guess.
- (d) assumes the user fixes every flagged wrong word and nothing else.
- TED talks stay on one topic, and the LLM may have seen these transcripts; both flatter the true-text arms.
- B is 200 clips. C has been a test set for other studies, though not for this question.
- **`hush/cursor.py` was written on Linux and never run on macOS.** Untested there: the PyObjC call
  signatures (`AXValueGetValue`/`AXValueCreate` with a CFRange in particular; there is a fallback that reads
  the range from the value's description), calling the API from the worker thread, the 0.25 s timeout, which
  apps expose the text (Chrome and Electron apps often expose none unless asked; a terminal exposes its
  scrollback, which is not prose), how soon after typing the new text can be read, and the extra time per
  sentence when the context was not read ahead (about 0.3-1 s on CPU for 100 words).
- Not measured: whether cursor context helps real dictation. The experiment says what correct, local text is
  worth on TED talks; it does not test the reading itself.
