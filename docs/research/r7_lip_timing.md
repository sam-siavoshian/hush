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

## Results

None yet.
