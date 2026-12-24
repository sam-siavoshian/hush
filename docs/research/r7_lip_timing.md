# How much of the letters' length can be seen? (B/P and D/T, Lombard Grid)

Asked by the coordinator after `r7_alike.md`. Plan written and pushed on 2026-12-24 **before any video of the corpus was opened here.**

**Why.** From the sound, timing tells B from P in 86 to 92% of the pairs and D from T in 83 to 96% (`eval/r7_scout_timing.py`). FLARE reaches 74.8 and 69.5% from silent video, and two checks say that it does not use the letter's
length. Open: is that timing in the pictures at all? The sound's timings count the puff of air to the P, and lips do not show air.

## What is measured

- **Data:** Lombard Grid, front camera (CC BY 4.0). All correct recordings with B, P, D or T whose video opens. 54 people.
- **Per picture, at the video's own rate and time stamps:** face landmarks (MediaPipe, as in the app). *Gap*: inner upper to inner lower lip. *Width*: between the outer corners. *Jaw*: nose to chin. All divided by the
  distance between the eyes. No network that reads speech, no training on speech.
- **Finding the letter.** The sound's alignment is used for one thing only: the middle of the letter, to know where to look. The *event* is the picture with the smallest gap from 350 ms before to 50 ms after that middle. Everything else is counted from the event, so
  the alignment's borders never enter. (For D and T the lips do not close; the event is only the narrowest moment.)
- **Three times,** each between crossings of the half-way level between the smallest gap and the largest gap in the 400 ms after the event, interpolated between pictures:
  *closed* (last falling crossing to next rising crossing), *rise* (from 20 to 80% of the way up), *open* (rising crossing to the next falling crossing, at most 600 ms).

## What counts

Same statistic as before: per person the share of pairs in the right order, mean over people, 95% interval over people. Combinations come from logistic regression on values relative to the person's own mean, trained on other people (10 folds).

1. **Main number: the three times together, B/P.** Reading fixed now:
   - whole interval above 50%: the lips show some of the timing. At or above FLARE's 74.8%: the pictures hold at least as much as FLARE uses, in timing alone.
   - interval holds 50%: *these lip times* do not show it; the 86% is mostly in the sound.
2. **The same for D/T.** I expect less: the tongue does the work.
3. **All lip geometry:** the curves of gap, width and jaw from 200 ms before to 400 ms after the event, every 40 ms, same regression (ridge weight 10, not tuned). Shows what is there beyond the three times.
4. **Each time alone,** as it falls.
5. **Picture rate:** what rate the files really have; if above 25, main number again with the pictures thinned to 25 a second.
6. **Does it add to FLARE?** Not answered here; the scores are on another machine. Per-recording numbers can be handed over for that.

**Controls.** *Null:* the same measures around the middle of the **digit** in the same recordings, with the letter as label; must hold 50% (it catches leaks through person, day, order or sentence). *Positive:* B/D by the smallest gap alone;
must be high, or the landmarks are too coarse. If the positive control fails, nothing is concluded.

**Known traps.** The middle of the letter comes from the sound and sits a little later in longer letters (about 20 to 30 ms, less than one picture); the event is then found in the picture, but a wrong event could carry a trace of it. So the main number is repeated with
the search window moved by 40 ms at random for each recording. Landmarks are smoothed by the network over space, not over time (single pictures are used). "By" before the letter also closes the lips: recordings with BY are shown separately.

My guess: B/P 60 to 65% from the three times, D/T 50 to 58%.

## The first reading is void, and what is changed (05:30 UTC)

The first table (842 recordings) failed its own control, so by the rule above nothing is concluded from it. It is printed at the end. B/D by the smallest gap reached only 75.9%, and the "null" window on the digit told B from D *better*, 85.7%. Two faults of mine:

- **Pictures run behind the sound** by about 50 ms (1,071 closures of B, M and P in the *other* words: lips most closed 40 to 80 ms after the sound's time; people differ little).
- **The windows were too wide.** 350 ms back from the letter's middle reaches the word before, often BY or WITH; 350 ms back from the digit's middle reaches the letter.

Changes, written before the second reading:

1. The middle is moved by 50 ms. The window becomes narrower. **It is chosen by the B/D control alone** (highest share for the smallest gap) among six: from 200, 150 or 100 ms before to 50 or 100 ms after. P and T are not looked at for this.
2. The null moves to the **colour word** (2nd word), which cannot overlap the letter and is not tied to it in this corpus.
3. If the B/D control stays below 90%, the landmarks are too coarse and the answer is "cannot be measured this way".

I have seen the first table's B/P and D/T numbers. They were taken in the wrong place, but I am no longer blind, and the second reading must be judged with that in mind. All else stays.

## Results (second reading, 05:28 UTC, 836 of 843 recordings, 54 people)

Pairs in the right order, 95% interval over people. The control works: B/D by the smallest gap 96.5% (94.1 to 98.4) with the window it chose, 100 ms to each side.

| | B/P | D/T |
|---|---|---|
| **three times together (main)** | **49.4 (41.6 to 57.1)** | **46.5 (39.1 to 53.9)** |
| all lip geometry, 600 ms | 55.9 (49.5 to 62.6) | 56.6 (48.7 to 64.6) |
| closed / rise / open, each alone | 44.0 / 56.3 / 48.3 | 47.4 / 49.6 / 52.2 |
| window moved at random by up to 40 ms: main | 51.3 (43.4 to 59.3) | 49.0 (41.9 to 56.3) |
| null, colour word: main | 43.7 (36.3 to 51.3) | 52.8 (45.9 to 59.8) |
| null, colour word: all lip geometry | 51.1 (44.5 to 57.5) | **59.9 (54.2 to 65.2), fails** |
| *for comparison:* length from the sound | 86 (82 to 90) | 83 (77 to 87) |
| *for comparison:* FLARE on the same letters | 74.8 | 69.5 |

**What it says**

1. **The letters' length, as the sound gives it, is not found in these lip times.** By the rule fixed beforehand: *these lip times do not show it; the 86% is mostly in the sound.* Smaller than 57% for B/P and 54% for D/T. My guess of 60 to 65% was wrong.
2. **The picture rate is not the reason.** The files hold 24 pictures a second, no more. If lengths from the sound are counted in whole pictures, they still give 81% for both pairs, and with a random error of 40 ms still 77 to 78%. What is missing is a visible *end or beginning*, not finer time.
3. **So I found no unused timing cue in the lips' outline.** A reader that measures these times would gain nothing here.
4. **FLARE sees something these measures do not hold.** Lip gap, width and jaw over 600 ms give at most weak signs. Candidates, none tested: teeth and tongue, how hard the lips are pressed, small movement of cheeks and skin, or movement before the closure.

**Limits.** Landmarks are points drawn by a network and may miss small movements; pressed lips look shut to them. "Open" ends with whatever sound follows. The null for D/T fails on all lip geometry, so that D/T number must not be used; the likely reason was
found later by r6/activity: in this corpus the first word gives D and T away (after LAY 51 T and 4 D, after SET 4 T and 49 D), and 600 ms around the colour word can reach it. The second reading was not blind (see above). Timing in the tongue is not measured at all.

**Useful for others:** in this corpus the pictures run about 50 ms behind the alignment files. Whoever cuts or freezes pictures by those times must add it.

### The void first table, for the record

```
pictures a second: {23.83: 18, 23.92: 119, 23.98: 246, 24.0: 288, 24.08: 146, 24.17: 10, 24.42: 7, 24.58: 8}

LETTER (main): 842 recordings
  BP  three times  51.4 (43.4 to 59.3) 54   without BY  54.5 (43.4 to 65.2) 47   plain  51.9 (42.9 to 60.8) 53   all lip geometry  59.0 (53.0 to 64.8) 54
      closed  42.8 (36.9 to 48.7) 54   rise  53.4 (46.3 to 60.4) 54   open  45.3 (37.5 to 53.3) 54
  DT  three times  53.2 (47.0 to 59.7) 54   without BY  54.2 (45.8 to 62.5) 51   plain  56.6 (49.5 to 63.7) 53   all lip geometry  58.9 (51.2 to 66.7) 54
      closed  55.8 (49.2 to 61.9) 54   rise  49.4 (42.6 to 56.1) 54   open  46.9 (39.3 to 54.6) 54
  B/D by the smallest gap  75.9 (69.8 to 81.6) 54

NULL: the digit instead, letters as labels; must hold 50: 826 recordings
  BP  three times  50.9 (43.8 to 58.2) 54   without BY  54.1 (44.8 to 63.4) 47   plain  52.8 (43.9 to 61.8) 53   all lip geometry  50.8 (45.0 to 56.6) 54
      closed  48.4 (41.9 to 55.0) 54   rise  53.3 (47.2 to 59.6) 54   open  47.1 (39.2 to 55.0) 54
  DT  three times  57.1 (50.7 to 63.5) 54   without BY  52.6 (43.4 to 61.7) 50   plain  55.7 (46.7 to 64.6) 53   all lip geometry  52.3 (45.9 to 58.8) 54
      closed  51.2 (43.7 to 58.9) 54   rise  55.3 (48.8 to 62.0) 54   open  49.1 (41.8 to 56.2) 54
  B/D by the smallest gap  85.7 (80.6 to 90.3) 54

search window moved at random by up to 40 ms: 842 recordings
  BP  three times  52.2 (44.0 to 60.1) 54   without BY  53.1 (42.2 to 63.9) 47   plain  52.8 (43.4 to 61.8) 53   all lip geometry  54.0 (47.7 to 60.4) 54
      closed  42.8 (36.7 to 48.8) 54   rise  54.5 (47.7 to 61.1) 54   open  44.5 (37.0 to 52.5) 54
  DT  three times  52.3 (45.4 to 59.5) 54   without BY  52.2 (43.5 to 61.0) 51   plain  53.8 (45.8 to 61.8) 53   all lip geometry  60.6 (52.8 to 68.4) 54
      closed  55.4 (48.5 to 61.9) 54   rise  49.7 (42.6 to 56.7) 54   open  46.1 (38.3 to 54.1) 54
  B/D by the smallest gap  74.5 (68.2 to 80.4) 54
```
