# Where a take is cut

Does Hush lose words because a clip starts or ends in the wrong place, rather than because the model misreads them? All numbers are with the app's recognizer: two models, beam 20, 8-bit.

Sources:
- Scripts: `eval/bound_*.py`; for the last three sections `eval/seg_pause.py`, `eval/seg_hf.py` and the tests.
- Full output: `eval/bound_results.log`, `eval/seg_results.log`.
- Data: CREMA-D (180 sentences, 15 speakers) and the MEAD test actors, with real video before and after each sentence. Sound boundaries come from the audio.

How the numbers were made:
- Every setting was chosen on one half of the speakers and tested on the other half.
- Intervals are 95% paired bootstrap intervals over sentences.

## Sensitivity: the lips need about 0.3 s on each side

Here a cut moves while the other side of the clip stays 8 frames (0.32 s) outside the sound (CREMA-D):

| Cut | Start moved | End moved |
|---|---|---|
| 10 frames inside the sound | +51 points | +39 points |
| 3 frames inside the sound | +25 points | +17 points |
| Right at the sound | +9 points | +6 points |
| 3 frames outside | +2 points | +1.5 points |
| 6–25 frames outside | within about 1–2 points | within about 1–2 points |

Lips start moving before the first sound and finish after the last. A clip cut right at the sound already loses words, and extra still video beyond about 0.3 s does no harm.

Reading several cuts and keeping the most confident one did not help: the model's confidence cannot tell a good cut from a bad one.

## Push-to-talk: record a moment after the key is let go

Until now, a take ended the instant the key was released, with 9 frames (0.3 s) kept from before the press. People let go on the last syllable.

The table models three release habits:
- **On time:** the press and the release land exactly on the sound.
- **Careful:** the press comes 0.2 s early and the release 0.2 s late.
- **Random:** per clip, the press comes 0.10 s ± 0.12 s late and the release 0.10 s ± 0.12 s early.

CREMA-D, held-out half:

| Release habit | Today | With a 0.23 s post-roll | Change (95% CI) | Better / worse |
|---|---|---|---|---|
| Random | 22.6% | 10.2% | -12.4 (-16.0, -9.0) | 39 / 1 |
| On time | 9.8% | 5.4% | -4.4 (-8.4, -0.9) | 12 / 3 |
| Careful | 7.9% | 4.1% | -3.8 (-8.0, -0.6) | 4 / 0 |

- On the held-out MEAD actors (random habit), the change was -1.6 (-3.9, +0.6). The MEAD recordings often end too soon after the sentence to give the post-roll real video.
- On both sets together (174 sentences), the change was -5.6 (-7.7, -3.5).
- A longer post-roll of 0.33 s helped a little more, but not reliably, on top of 0.23 s.
- A longer pre-roll (18 frames) added nothing reliable once there was a post-roll.

**Shipped:**
- 0.23 s post-roll (`--post-roll`, 0 turns it off). It adds 0.23 s to the wait for a result.
- A take that the key presses again within the post-roll continues as one take.

## Hands-free

MouthActivity found the start a median 0.24 s before the first sound. It found the last movement a median 0.37 s after the last sound, so its boundaries are already outside the sound on both sides.

Until now, the take also held the whole still wait (0.8 s) after the last movement. Keeping only 0.3 s after the last movement gave the same accuracy: -0.4 (-1.4, +0.4) on all 180 CREMA-D sentences. It read 18% fewer frames, so results come sooner. Shipped.

Other settings were tried: segmenter thresholds, the hangover time, and an 18-frame pre-roll. None beat the defaults.

These streams also showed 22 takes that held two or more sentences. That is taken up below ("Hands-free: one take
per sentence").

## Reading time

Each extra 0.04 s of video adds about 25 ms of reading time on the test machine, about 1% of a sentence.

The replay check (`eval/bound_check.py`) confirms the app records exactly the frames these experiments assume (39 of 39 takes).

## A long pause inside one take

A take over 6 s is read in pieces, cut at its pauses. Until now each cut went in the middle of a still stretch and
every piece was read. A rest of about 3 s could get two cuts, one on each side of a small blip such as a swallow,
and the still piece between them came out as invented words ("What's going on."). The take's confidence is its
least confident piece, so that one piece also held the whole take back as "Not sure".

Now (`quality.read_spans`):
- Still stretches with less than 0.4 s of movement between them count as one pause.
- Only 0.32 s of a pause is kept on each side; the rest is not given to the model.
- A piece in which the lips move for less than 0.4 s is not read.
- Takes of 6 s or less are read whole, exactly as before.

Test: 90 takes that hold two sentences (15 CREMA-D speakers, 6 pairs each), as one push-to-talk take, with the
rest between the two sentences lengthened (`eval/seg_pause.py`). The numbers above (0.32 s, 0.4 s) were fixed before
any take was read and nothing was tuned; both halves of the speakers are shown. One thing was added after the 3 s
takes had been read once: treating the still stretches around a blip as one pause (a unit test asked for it; on
those takes it changed which frames are read, not one word). The 5 s takes were only read with the final version.

| Rest between the sentences | Cuts as before | Pauses not read | Change (95% CI) | Better / worse | "Not sure" takes | Pieces of nothing but rest | Reading time per take |
|---|---|---|---|---|---|---|---|
| 3 s (82 of 90 takes over 6 s) | 6.4% | 5.3% | -1.1 (-2.8, +0.2) | 5 / 2 | 9 -> 4 | 3 -> 0 | 6.4 -> 5.4 s |
| 5 s (all over 6 s) | 11.5% | 6.5% | -5.1 (-9.0, -1.9) | 13 / 3 | 16 -> 5 | 8 -> 0 | 8.9 -> 6.4 s |

- By half, 3 s: tune -2.2 (-5.3, +0.2), test +0.2 (0.0, +0.7; one take, one word). 5 s: tune -7.5 (-13.7, -2.3),
  test -2.3 (-6.2, +0.7).
- With 3 s of rest the gain is not reliable on its own; with 5 s it is. Nothing got reliably worse, and the model
  reads 22% (3 s) to 37% (5 s) fewer frames.
- As recorded, with a median 1.2 s between the two sentences, no pair is over 6 s, so nothing is cut either way.
- Hands-free takes over 6 s (19 of 150 on the streams below) read the same either way, 5.7%: their pauses are
  short, and a short pause is still cut in its middle with nothing left out.
- Not every "Not sure" came from a still piece: 4 to 5 of 90 takes are still held back.
- In the app with both models (`eval/e2e_run.py`, the key held across two sentences, speaker 1001, 6 takes): the
  two earlier runs typed 5 and 4 of the 6 takes with 19.4% and 35.8% of words wrong; now all 6 are typed and
  0.0% are wrong. Speaker 1005: 7.5% before and after, all 6 typed.

## Hands-free: one take per sentence

For some speakers a take did not end at the end of the sentence. CREMA-D speaker 1005 in the app: 12 sentences
came out as 6 takes, one of them 30 s long (`eval/e2e_results.log`).

Why: MouthActivity measures lip movement as a share of the mouth's width. Landmark jitter is roughly a fixed
number of pixels, so on a small face it is a larger share. CREMA-D is 480x360 with mouths 35-55 pixels wide. The
resting lips of the worst speakers move 0.2-0.35 pixels a frame (jitter plus real fidgeting), which is 0.005-0.009
in those units. The stop threshold is 0.005, so the take never sees stillness. The adaptive noise floor does not
help: it only learns between takes, and such a take does not end. Speaker 1001 has a face of the same size and a
resting movement of 0.0014, so this is the speaker, not only the size.

Streams (`eval/seg_hf.py`): each speaker's 12 takes one after another, 180 sentences.
- **Paused:** every rest lengthened to 1.6 s by playing the take's last frames back and forth (as above).
- **Still:** the same, but looping the stillest frames of the rest. On some takes the speaker is still moving on
  the last frames, and a loop of those is movement, not rest.
- **Natural:** as recorded. With a median 1.2 s between sentences a 0.8 s wait cannot separate them, whatever the
  rule: 4 of 180 sentences had a take of their own.

A sentence has "a take of its own" if exactly one take holds at least half of it and holds no other sentence.

Candidates on the tune half (8 speakers, 96 sentences; before: 77 on the paused streams, 75 on the still ones):

| Candidate | Own take (paused / still) | Cost |
|---|---|---|
| Stop threshold raised to 0.7-1.0 x the start threshold | 81-83 / 81-83 | MEAD takes ended in mid-sentence: 1 -> 5-16 of 300 |
| Landmarks smoothed over 2-3 frames | 83 / 81-83 | mid-sentence ends 1 -> 3-5 |
| Movement averaged over 9-15 frames instead of 5 | 75-79 / 75-77 | waits 0.1-0.3 s longer |
| Stop on a percentile of the last 0.4-0.8 s | 73-79 / 69-77 at the same threshold | waits 0.2-0.5 s longer; a low percentile ends takes in mid-sentence |
| Noise floor that keeps learning during a take | 79-81 / 75 | mid-sentence ends 1 -> 6-14 |
| Movement relative to the eye distance instead of the mouth width | not run as a stop rule: rest and speech frames are no further apart (worst speaker 1.9 to 1, against 2.1 to 1) | |
| **Movement under 0.4 pixels a frame is not movement** | **83 / 83** | **none: mid-sentence ends 1 -> 1, no early end, no late start** |
| The same with 0.3 pixels; with 0.5 or 0.8 | 81 / 81; 83 / 83 | 0.8: mid-sentence ends 1 -> 7 |
| Under 0.4 pixels and smoothed over 3 frames | 87 / 87 | mid-sentence ends 1 -> 5 |

The pixel rule costs nothing on large faces because it only acts where the mouth is under 80 pixels wide: there
0.4 pixels is more than the usual stop threshold. Smoothing scored highest but ends more takes in mid-sentence on
MEAD's large faces, and these streams flatter it: a loop of three frames is exactly what a three-frame average
cancels. It was not shipped.

**Shipped:** movement under 0.4 pixels a frame does not keep a take going (`hush.segmenter.NOISE_PX`).

One more change was needed. Once such a speaker's takes end, the noise floor does get learned between takes, and
the start threshold of 4 x the floor was then above their quiet sentences: on the still streams 3 of 180 sentences
never started a take. With 2 x the floor none was missed and no take started without a sentence
(`hush.segmenter.START_RATIO`; 3 x still missed one). The tune half has no speaker whom this touches, so this number
was chosen on all 15 speakers, the test half included.

Take counts, before -> after:

| Streams | Half | Sentences with a take of their own | Change (95% CI) | Takes holding 2+ sentences | Longest take |
|---|---|---|---|---|---|
| Paused | tune | 77 -> 83 of 96 | +6.2 points (+2.1, +11.5) | 9 -> 6 | 10.1 -> 10.1 s |
| Paused | test | 51 -> 59 of 84 | +9.5 points (+3.6, +16.7) | 13 -> 11 | 16.8 -> 10.9 s |
| Paused | all | 128 -> 142 of 180 | +7.8 points (+3.9, +11.7) | 22 -> 17 | |
| Still | tune | 75 -> 83 of 96 | +8.3 points (+3.1, +14.6) | 10 -> 6 | 10.1 -> 10.1 s |
| Still | test | 52 -> 70 of 84 | +21.4 points (+13.1, +31.0) | 15 -> 7 | 11.2 -> 7.5 s |
| Still | all | 127 -> 153 of 180 | +14.4 points (+9.4, +19.4) | 25 -> 13 | |
| Natural | all | 4 -> 9 of 180 | +2.8 points (+0.6, +5.6) | 27 -> 28 | 35.8 -> 29.9 s |

In every row: no sentence missed, no take without a sentence, no take ending before the sound did, one late start
before and after. The wait from the end of speech to the stop is unchanged (median 1.17 -> 1.15 s). MEAD takes
ended in mid-sentence: 1 of 300 before and after. Intervals are paired bootstraps over sentences; sentences of one
speaker are not independent, so with 7-8 speakers per half they are too narrow.

Words wrong, paused streams, both models (takes over 6 s read with the pauses left out, as above):

| Half | Before | After | Change (95% CI) | Better / worse | Takes | Over 6 s | Reading a take (median, longest) |
|---|---|---|---|---|---|---|---|
| Tune | 4.1% | 3.9% | -0.2 (-0.9, +0.4) | 2 / 1 | 86 -> 89 | 8 -> 6 | 3.10, 9.8 -> 3.12, 9.6 s |
| Test | 7.5% | 6.4% | -1.1 (-3.3, +0.6) | 3 / 2 | 64 -> 70 | 11 -> 8 | 3.25, 17.7 -> 3.13, 11.5 s |
| All | 5.7% | 5.1% | -0.6 (-1.7, +0.3) | 5 / 3 | 150 -> 159 | 19 -> 14 | 3.15, 17.7 -> 3.12, 11.5 s |

Accuracy is not reliably changed; merged takes were already read about as well, because long takes are cut at
pauses. What a merged take costs is the wait: its first sentence is not read until the last one ends.

**Not fixed:**
- Speaker 1005: 1 -> 2 of 12 sentences with a take of their own on the paused streams (3 -> 8 on the still ones);
  the longest take went from 16.8 to 10.9 s. In the app (`eval/e2e_run.py`, live landmarks) the 12 sentences still
  come out as 6 takes, the longest 13 s where one had reached 30 s, with 6.0% of words wrong as before; the
  harness check "one take per sentence" still fails for this speaker. Speaker 1001: 12 takes, 1.5%, as before. At rest this speaker's lips move as much as other speakers' quiet
  speech (median movement in speech to rest 2.1 to 1; 3 to 20 to 1 for the others), and no rule tried separates the two.
- 17 of 159 takes still hold two or more sentences. In most of them the speaker really moves through the rest.
- The lengthened rests are loops of a few frames. They show real frame-to-frame jitter but no slow drift, so
  rules that average over time look better here than they would on a camera.
- All of this is 480x360 video. On a 720p webcam at a desk the mouth is wider than 80 pixels and the new rule does
  nothing. That case has not been measured, and neither has a small face with more jitter than these.

## Nothing lost without a word

- **Training mode.** A new take is refused for 0.8 s after the last one ended. The segmenter reports a start only
  once per sentence, so a sentence that began in that gap was never recorded and nothing said so: with 2.2 s of
  rest between sentences, 2 takes for 3 sentences (`tests/test_e2e.py`). The frames from a refused start are now
  held (up to 2.5 s), and the take starts with all of them as soon as it is allowed. If it never is, a message
  says the sentence was not recorded.
- **"Not sure".** An unsure result waits in orange for Enter, 1-3 or Esc. When the next sentence was typed first,
  the unsure one was thrown away without a word. It now stays until one of those keys, and a message says it still
  waits. Typed then, it lands after the newer sentence. Only one unsure result can wait: a second one replaces the
  first, and a message names the one that went.

## Not tested

- How real people time the key. The habits above are a model of it.
- Silent mouthing, where the lips may lead and lag the words differently. The user's own recordings will tell.
- Hands-free on a webcam. Every hands-free number here is from 480x360 studio video.
