# Round 6: --context-search on webcam and studio video

Script: `eval/r6_fusion_openbench.py`. All output, with error counts per clip: `eval/r6_fusion_openbench_results.log`. The method is described in `r6_fusion.md`.

**Measured before `--context-search` got its confidence condition and its 3 s limit** (cb96714). The app now searches again only when the first reading is
unsure, and may stop early, which costs part of the gain (`r6_fusion.md`). To repeat this study, `sure` and `seconds` must be None in `ContextReader.SETTINGS`.

## Question

`--context-search` was only measured on TED clips, where the plain search gets about 24% of the words wrong. On webcams it gets half of them wrong. The gate
judges the earlier text by that first guess. Does it still recognise a fitting text there, and does a wrong text still do almost no harm?

## Answer

Yes to both, with a weaker gate than on TED. On webcams a fitting text is used less often, and text that Hush itself misread is let through too easily, though without measurable harm.

Words wrong (%), change against the plain search in points, 95% interval over speakers:

| Text before the clip | Method | Webcam, 183 clips (plain 49.9) | Studio, 75 clips (plain 13.5) | All, 258 clips (plain 39.0) |
|---|---|---|---|---|
| true words | `--context` | -0.6 (-1.9 to +0.6) | -2.4 (-4.6 to -0.8) | -1.2 (-2.2 to -0.1) |
| | `--context-search` | **-2.8 (-4.6 to -1.3)** | -2.1 (-3.3 to -1.0) | **-2.6 (-4.0 to -1.5)** |
| Hush's own reading | `--context` | +0.7 (-0.9 to +2.3) | -0.5 (-1.9 to +0.8) | +0.3 (-0.9 to +1.6) |
| | `--context-search` | -1.3 (-2.9 to +0.3) | -1.8 (-3.3 to -0.4) | **-1.4 (-2.7 to -0.2)** |
| another talk, true words | `--context` | +2.1 (+0.7 to +3.6) | +1.1 (-0.9 to +2.9) | +1.8 (+0.5 to +3.1) |
| | `--context-search` | +0.1 (-0.2 to +0.4) | 0.0 (0.0 to 0.0) | +0.1 (-0.1 to +0.3) |
| another speaker, Hush's reading (added later) | `--context-search` | +0.3 (-0.5 to +1.1) | -0.4 (-1.9 to +0.4) | +0.1 (-0.6 to +0.7) |

- With the same text, the search beats `--context` on webcams by about 2 points in all three cases (true words -2.1, -3.7 to -0.7; own reading -2.0, -3.9 to -0.1;
  another talk -2.1, -3.4 to -0.7). In studio video no difference is secured.
- The realistic case is the own reading. Its gain is secured over all clips, but **not on webcams alone**.
- Few webcam sentences become usable. With the true words 5 become exactly right and 4 stop being so; with the own reading 2 and 2, of 183. The gain is fewer wrong words in
  sentences that still need correcting. In studio video it is 7 made right and 1 broken with either text, of 75.

## The gate

Share of clips where it uses the text (of the clips that have one):

| Text | Webcam | Studio |
|---|---|---|
| true words | 41% | 64% |
| own reading | 57% | 62% |
| another talk, true words | 11% | 4% |
| another speaker, Hush's reading | 23% | 11% |

- **It still tells right from wrong on webcams.** True words are used more often than another talk's by 28 points of the clips (19 to 37), and the right own reading more often than a wrong one by
  32 points (25 to 40).
- **It gets less certain as the first guess gets worse.** The true words are used in 27 of 33 clips read without an error, and in 10 of 61 where more than two thirds of the words are wrong.
  The chance that a fitting text shows more evidence than a wrong one falls from 0.90 in studio video to 0.75 on webcams (true words), and from 0.82 to 0.71 (own reading).
- **It partly recognises Hush's style.** On webcams it uses the own reading more often than the true words, although about two thirds of that reading is wrong. So we added the last row
  after seeing the other results. Hush's reading of a *different* speaker passes twice as often as another talk's true words on webcams (23% against 11%; 13 points of the clips more, 5 to 19). Two
  texts misread in the same way seem to support each other. Part of the 57% is therefore not recognition of the subject. The harm stayed small (9 sentences better, 10 worse),
  but the interval allows up to 1.1 points.

Nothing was changed because of this. If somebody wants to improve it, the place to do so is other clips, not these.

## Method

- Open benchmark, dev part, both lip models, built-in language model at 0.15 in the plain search, beam 20, 32-bit, one thread. Gate and weights as in `ContextReader.SETTINGS`, one sentence on its own
  (no evidence from earlier sentences). One run; nothing was tuned on these clips.
- **True words**: up to 100 words before the clip, from the benchmark's transcripts.
- **Own reading**: real, not simulated. The 45 seconds of video before each clip were cut at pauses by the app's rule, and every piece with a face in at least 60% of it was read by the plain
  search. Webcam: 106 words from 8 pieces (medians), about 66% of the words wrong. Studio: 69 words from 5 pieces, about 44% wrong. Both error rates are rough, because the
  ends of the two texts do not line up exactly.
- **Another talk**: the true words before a random clip of another speaker in another recording. The added control uses Hush's reading there, with at least 60 words.
- A clip without earlier text keeps the plain sentence and counts (9 clips for the true words, 6 for the own reading).
- Intervals: 2,000 resamples over speakers.
- Check: plain (39.0%) and `--context` with the true words (37.8%) are exactly the numbers in `r6_openbench.md`, which come from a separate run.

The run was made on 265 clips. Seven studio clips were taken out of the benchmark for privacy while it ran, and all tables here use the 258 left. On all 265 the results are the same within
0.1 points for all clips together and 0.3 for studio (in the log). The added control was only run on the 258; its texts come from them too. For the third row, texts may also come from the seven.

## Time

Seconds per sentence after the encoders (2.8), one thread, 32-bit, all clips: plain 3.0; `--context` 6.4; `--context-search` 4.2 to 4.5 when the gate says no, 13 to 16 when it says yes. Two
processes shared the machine. These are not the app's times (8-bit, more threads; see `r6_fusion.md`), only the ratio is of interest: a used text costs four to five times the plain search.

## Limits

- Conference talks and interviews, spoken aloud. Nobody dictated silently here.
- 35 webcam speakers, all from one conference (FOSDEM). A text from another of its talks can share the subject, so "another talk" is sometimes not entirely wrong.
- The own reading takes every piece. The app holds back sentences it is unsure of, and users correct them, so its real earlier text should be better.
- The gate in the app also counts up to four earlier sentences. That was not tested here. If Hush's own misreadings support each other, adding up evidence over sentences could let a wrong text
  through more often; on TED this was only simulated.
- Two ways of using the text, on four texts. The intervals are not corrected for the number of comparisons.

## How to repeat it

    python eval/openbench.py fetch --split dev
    python eval/r6_fusion_openbench.py before  --procs 4
    python eval/r6_fusion_openbench.py read    --procs 3
    python eval/r6_fusion_openbench.py decode  --procs 2
    python eval/r6_fusion_openbench.py control --procs 2
    python eval/r6_fusion_openbench.py show --log

The words before the clips are not published, because people name colleagues and tell personal things there. `decode` needs them in `$OPENBENCH_DATA/context_dev.json` (see `eval/openbench.py`).
