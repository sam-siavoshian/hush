# Round 7, PEOPLE: the two follow-up tests

24 December 2026. Plans and limits were pushed before the runs: `r7_curve_plan.md`, `r7_film_plan.md` (these, the scripts and the counts are on branch r6/cohort). W05 to W12 were not touched. One lip model at a time, so the numbers differ from those of the app.

## Answer

1. **The curve is dead as a yardstick.** It holds for blur in the main model and fails for contrast, for a smaller mouth, for the second model and for training. Do not use x to judge a first stage.
2. **Strange mouth or bad filming: not decided.** The two ways of taking detail out of the picture give opposite answers, so by the rule set beforehand there is no verdict for W01, W02, W03 or their mean.
3. **What costs words, for well-read people:** heavy H.264 by far the most, then few new pictures per second. A small face (down to 60 pixels), brightness, contrast and light grain cost next to nothing.

## 1. The curve

The curve: S03, S04, S07, untouched and blurred (18 points, 4.8 points of words wrong left over). Nothing below was used to fit it. Limit: a mean distance over 15 points kills.

| | counted points | mean distance | signed | straight line | verdict |
|---|---|---|---|---|---|
| contrast | 6 | **16.2** | +4.1 | 18.5 | fails, by one point: S07 at contrast 0.04 is 45.5 off; the other five average 10.4 |
| dropped frames | 9 | 9.2 | -9.2 | 26.2 | stays |
| smaller mouth | 7 | **18.4** | -17.4 | 24.8 | fails |
| second model | 16 | **19.8** | -19.8 | 20.6 | fails; every point lies below |
| W01 to W04, main model | 4 | 12.7 | -12.7 | 9.7 | no limit was set; the straight line does better |

Two of three kinds of damage fail, so by the plan **it is a curve of blur and no yardstick**. Below the curve (minus) means read better than x says.

**Training does not work through x.** Main model trained on each person, own test clips:

| | W01 | W02 | W03 | W04 | together |
|---|---|---|---|---|---|
| words wrong, before / after | 61.8 / 37.2 | 75.1 / 58.7 | 84.3 / 64.0 | 16.3 / 15.6 | |
| with only the trained first stage | 48.9 | 61.0 | 75.6 | 16.2 | |
| change in x | +0.5 | +0.4 | -0.3 | -0.3 | |
| share of the fall that x explains | | | | | **0.05** (-0.07 to 0.19); limit 0.5 |

The trained first stage *alone* takes 9 to 14 points off W01 to W03, and x does not see it. **x is blind to a real improvement in the very stage it measures.**

**What the curve predicts:** +1 point of x is worth 13.5 points of words wrong at 50% wrong (10.2 to 16.6), and 12.8, 13.5 and 13.0 for S03, S04 and S07 singly. That holds for blur in the main model and nowhere else. That a small loss of evidence costs many words was
known from people long ago (Boothroyd and Nittrouer 1988).

**x without the standardizing per person and condition** (curve fitted again each time; mean distance, signed in brackets):

| | registered x | same standardizing for everybody | none |
|---|---|---|---|
| blur points themselves | 4.8 | 8.9 | 5.3 |
| contrast | 16.2 (+4.1) | 17.9 (-15.7) | 20.8 (-19.9) |
| dropped frames | 9.2 (-9.2) | 10.2 (+6.5) | 18.8 (-18.7) |
| smaller mouth | 18.4 (-17.4) | 34.6 (-34.0) | 28.6 (-28.4) |
| second model | 19.8 (-19.8) | 10.7 (-9.7) | 19.6 (-19.6) |
| share of the training gain | 0.05 | -0.01 | -0.64 |

No version survives. The sceptic predicted that low contrast lies above the curve because x removes contrast. **Right for the strongest cut** (contrast 0.04: +15, -5, +46; without the standardizing +2, -21, +1), **wrong for the milder ones**, which lie below in all three versions.

My expectations: contrast like blur (wrong), second model on the curve (wrong), training off the curve (right), slope 10 to 20 (right).

## 2. Mouth or filming

The nine NASA people were brought to the filming of W01, W02 and W03 in the original picture. Two routes to the same measured loss of fine detail: *H.264* (quality down to 38, blur for the rest) and *blur alone*. Words wrong on the same first 25 test clips, main model.

| | the person | nine, untouched | nine, H.264 route | nine, blur route | gap, H.264 | gap, blur |
|---|---|---|---|---|---|---|
| W01 | 65.4 | 18.6 | 82.8 | 26.5 | -17 (-40 to +8) | **+39** (+26 to +54) |
| W02 | 79.3 | 18.6 | 92.7 | 48.4 | -14 (-33 to +10) | **+31** (+16 to +47) |
| W03 | 85.3 | 18.6 | 95.4 | 53.6 | -10 (-35 to +17) | **+32** (+7 to +56) |
| mean | | | | | -14 (-33 to +9) | **+34** (+20 to +49) |

Rule: under 10 is filming, over 20 a strange mouth, and both routes must agree. **They disagree everywhere: not decided.** Single people and all counts: `eval/r7_people_film_counts.json`.

**The match** (mean of the nine against the target):

| | mouth, pixels | brightness | contrast | grain | fine detail |
|---|---|---|---|---|---|
| W01 / H.264 / blur | 30 / 27 / 27 | 84 / 83 / 84 | 20 / 17 / 17 | 0.2 / 0.2 / 0.4 | 0.58 / 0.54 / 0.53 |
| W02 / H.264 / blur | 19 / 21 / 21 | 146 / 144 / 145 | 24 / 20 / 20 | 1.2 / 1.3 / 1.2 | 0.53 / 0.51 / 0.47 |
| W03 / H.264 / blur | 97 / 33 / 33 | 44 / 43 / 45 | 26 / **17** / **18** | 0.5 / 0.6 / 0.5 | 0.30 / 0.31 / 0.30 |

No route is too mild. For W03 both are too harsh in contrast, so "filming" was not a possible verdict there even without the disagreement. New pictures per second were set by holding pictures; the measure itself cannot confirm it for W02, because the added grain makes held pictures look new.

**The real lesson: the measures miss what matters.** Two sets of clips look the same in all of them and are read with 27% and 83% of words wrong.

**Where I lean, without a verdict: towards strange mouths, W01 most.**
- The last encoding of W01 to W03 is mild (quantizer 16 to 18; the NASA files 19 to 25). Heavy H.264 could only have come earlier, in a call, and nothing here shows that it did.
- S07, changed to W01's light and frame rate, is at least as badly filmed in every measure without any compression, and is read with 5% wrong.
- Measured after the readings (`eval/r7_people_film_kind.py`): around the mouth itself the changed clips hold *less* fine detail than W01, W02 and W03, on both routes. So the damage there was rather too strong. The same script was meant to tell H.264 from blur and cannot.

Against it: light direction, head pose, focus and an earlier call are not measured.

**One condition at a time** (S03, S04, S07; points of words wrong over untouched):

| as in | size | light | grain | frame rate | detail by H.264 | everything, H.264 | everything, blur |
|---|---|---|---|---|---|---|---|
| W01 | -0.7 | 0.0 | - | +1.4 | **+17.0** | +31.6 | +2.4 |
| W02 | +0.4 | -0.1 | +0.5 | +11.1 | **+18.6** | +55.1 | +16.9 |
| W03 | - | +0.7 | - | +0.8 | **+54.6** | +54.7 | +12.8 |

H.264 costs most for every target. The next is W02's ten new pictures a second: +15, +11 and +7. Blur alone was not run as a single condition.

My expectations: W01 over 20 (only on the blur route), W02 shrinks a lot (yes, 61 to 31, still over 20), frame rate costs most there (wrong, H.264 does).

**To decide it:** film one well-read and one badly read person with the same camera, seat and light. More damage in software will not do it as long as the measures miss what matters.

## For the app

- **Ask for new pictures, not for a big face.** Ten new pictures a second cost 7 to 15 points. Every fifth picture held (6 a second) took S04 from 12 to 83% wrong. The app could count new pictures and warn below about 20; that limit is my reading, 24 cost about one point. *(Hush does this since round 6: `roi.steady_fps` counts repeated pictures and the app warns below 21.)*
- A face 60 pixels wide is enough for these three people. Brightness as such does not matter either; a dark room may still hurt, through a slower or noisier camera.
- **Never read from a picture that went through a video call or a heavily compressed recording.** Up to quality 38, H.264 with everything else took the nine from 19 to 83% wrong or worse.

## Limits

- Three targets, nine people, 25 clips each; single conditions on three people only. S07 hardly suffers from anything and pulls every mean down.
- The second route was added after three sets of changed clips had been read; the plan says so.
- The compression was set to reach a detail measure, up to a very bad quality. It says little about ordinary streams.
- Each person says other texts, so words and way of speaking may differ as well as mouth and camera.

## Reproduce

    python eval/r7_people_curve2.py run main S03:clean S03:blur10 ... ; python eval/r7_people_curve2.py ruler main second W01 ...
    python eval/r7_people_curve2.py report ; STD=fixed python eval/r7_people_curve2.py report ; STD=none python eval/r7_people_curve2.py report
    python eval/r7_people_film.py measure ... ; set ... ; soft ... ; run ... ; runsoft ... ; python eval/r7_people_film_report.py ; python eval/r7_people_film_kind.py

All tables as printed: `eval/r7_people_followup.log`.
