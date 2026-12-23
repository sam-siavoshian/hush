# Is there information between the frames?

The lip models see 25 pictures a second. Many webcams can deliver 50 or 60. This asks whether the pictures in between
help, and what an uneven or slow camera costs. Numbers: `eval/r6_frames_results.log`. Scripts: `eval/r6_frames_*.py`.

**Answer.**
- **No gain from more than 25 frames a second.** Reading all 60 instead of 25 changed word errors by +0.4 points
  [-0.2, +1.0] on 59 test speakers. The app should not ask the camera for 60 fps.
- **Below about 20 fps errors climb quickly:** +3.0 points at 15 fps, +15.5 at 10 fps.
- **Freezes cost far more than the camera's average rate suggests.** A 30 fps camera that stands still for 0.2 s once a
  second still averages 24 fps, but adds 8.8 points [7.2, 10.6]. The app's old check (median gap) reads that take as 30 fps.
- **One number catches this:** total time divided by the sum of squared gaps between new pictures. The app now warns when
  it is under 21. The warning is a message only and never changes the text.
- **A freeze cannot be repaired by simple means.** Blending, optical flow and leaving the gap out all add 12 to 19 points on
  top of the freeze. Holding the last picture is best, so the cure is to avoid freezes and to warn.

## Data

No open lip-reading set has 60 fps video, so I cut one from NASA's image and video library.

- 59.94 fps files, one visible face, mouth at least 25 px wide, and at least half of the pictures differing from the one
  before (many "60 fps" files are 30 fps with every picture doubled).
- Text comes from Whisper on the sound, not from a person. I did not check it against NASA's captions. Sentences with
  digits, unsure words, under four words, or lips that do not follow the sound were dropped.
- Dev: 151 sentences, 1,929 words, 36 speakers. Test: 326 sentences, 4,121 words, 59 speakers.
- Leak check: no speaker and no sentence text is in both parts. 33 test sentences come from a video that also holds a dev
  sentence by a different speaker.
- Licence: works of the US government, not under copyright in the United States. NASA's rules limit the use of
  recognisable people's likeness, so these clips are for testing only, nothing was trained on them, and neither clips nor
  crops are in this repository. Tools: YuNet face detector (MIT), SFace speaker matching (Apache 2.0).

## Method

Everything uses the app's defaults: two models voting, beam 20. The 60 fps crops are read at 25 fps by taking the nearest
picture at each tick. Shifting the ticks by half a step (20 ms) gives a second 25 fps recording of the same sentence with
different pictures.

One such shift alone moves dev WER by 1.0 point, so a single 25 fps run is a noisy baseline. Main comparisons use the mean
of both shifts. Intervals are paired bootstrap 95%, over sentences; those over speakers were nearly the same (in the log).

**Variants tried on dev: 44 besides the baseline**, six of them freeze repairs, plus two
checks with the true pictures. The test part was scored once, with 14 runs fixed in `eval/r6_frames_test.sh`
before it was run.

## Extra frames do not help

| Dev, change in WER against one 25 fps stream | points |
|---|---|
| The two streams vote in the beam search (8.3 s instead of 5.0 s a sentence) | -0.6 [-1.5, +0.4] |
| Encoder outputs of the two streams averaged | -0.4 [-1.4, +0.7] |
| Picture features averaged before the conformer, first shift | -1.1 [-2.2, -0.1] |
| Same, pooled over both shifts | **-0.3 [-1.0, +0.4]** |
| Same, but the second stream made up by blending neighbours (no new information), pooled | +1.3 [+0.4, +2.1] |
| All four quarter-step streams averaged | +0.1 [-1.2, +1.3] |
| Sharpest of three neighbouring pictures | +0.9 [-0.3, +2.2] |
| Longer exposure, simulated by averaging pictures | -0.5 [-1.6, +0.6] |

**Test, same merge, pooled: 19.0% against 18.6%, +0.4 [-0.2, +1.0].** The -1.1 on dev was mostly an unlucky shift in the
baseline.

Real pictures do beat made-up ones by 1.5 points [0.8, 2.4]. That shows the averaging itself does harm and real pictures
only make up for it; it is no gain over simply reading 25 fps. Blurred sentences gained no more than sharp ones.

**A merge that is trained was not built.** It needs open 50/60 fps talking video from many speakers. NASA's is for testing
only; 7 of 1,315 FOSDEM talks from 2021/22 run above 50 fps. So this shows that the present models cannot use the extra
pictures. It does not prove that a model trained at 50 fps could not.

## What a slower or uneven camera costs

"Steady" is the rate from the formula below. Change against 60 fps video read at 25 fps (dev 19.6%, test 18.6%).

| Camera | median | mean | steady | dev | test |
|---|---|---|---|---|---|
| 30 fps | 30 | 30 | 30 | -0.3 [-1.2, +0.6] | +1.1 [+0.2, +1.9] |
| 24 fps | 24 | 24 | 24 | +0.1 [-1.1, +1.3] | |
| 22.5 fps | 22.5 | 22.5 | 22.5 | +1.2 [+0.1, +2.3] | +1.4 [+0.5, +2.3] |
| 20 fps | 20 | 20 | 20 | +2.2 [+0.8, +3.7] | +0.5 [-0.4, +1.4] |
| 15 fps | 15 | 15 | 15 | +3.6 [+2.0, +5.4] | +3.0 [+1.8, +4.2] |
| 12.5 fps | 12.5 | 12.5 | 12.5 | +8.2 [+5.8, +10.8] | +7.3 [+5.8, +8.9] |
| 10 fps | 10 | 10 | 10 | +12.3 [+9.5, +15.4] | +15.5 [+13.2, +17.8] |
| 30 fps, 10% of pictures lost | 30 | 27 | 25 | +1.2 [-0.3, +2.9] | +1.5 [+0.6, +2.6] |
| 30 fps, 25% are repeats | 30 | 23 | 18 | +3.6 [+1.9, +5.4] | +3.6 [+2.4, +4.8] |
| 30 fps, frozen 0.2 s each second | 30 | 24 | 13 | +9.1 [+6.9, +11.6] | +8.8 [+7.2, +10.6] |
| 30 fps, half the pictures lost | 21 | 15 | 10 | +13.8 [+10.7, +17.2] | +15.3 [+13.0, +17.6] |

Between 20 and 30 fps the differences are about a point and their order is not stable (on test, 20 fps came out better than
30). The test's +1.1 for 30 fps is unexplained; dev did not show it. The steep part starts between 20 and 15 fps.

**Which sounds?** I looked at p/b/m, f/v, w, sh/ch/j/zh/r, short function words and content words. None gains reliably
above 25 to 30 fps, on dev or test. At 10 fps all of them lose 9 to 14 points. There is no sound for which a faster camera pays.

**The formula.** `steady_fps` = total time / sum of squared gaps. For an even camera it is the frame rate; one long gap pulls
it down hard. I chose it after seeing most of the dev numbers, then fixed it for the test:

| Rank correlation with the damage (-1 is perfect) | dev | test |
|---|---|---|
| Median rate (the app's old rule) | -0.34 | -0.33 |
| Mean rate | -0.59 | -0.56 |
| `steady_fps` | **-0.95** | **-0.88** |

The test has only 10 simulated cameras, so read this as "clearly better than the median", not as an exact figure.

## Can a freeze be repaired? No, holding the last picture is best

Only gaps over 80 ms were treated. Dev, WER, change against holding the last picture (what the app gets from such a camera):

| What fills the gap | frozen 0.2 s each second | half the pictures repeated |
|---|---|---|
| Last picture held (today) | **28.7%** | **32.8%** |
| Blend of the pictures on either side | 40.9%, +12.2 [+9.6, +14.9] | 46.8%, +13.9 [+11.0, +17.0] |
| In-between pictures from optical flow | 42.6%, +13.8 [+11.0, +16.7] | 51.6%, +18.8 [+15.2, +22.5] |
| Nothing, the missing ticks are left out | 42.6%, +13.8 [+10.9, +16.8] | 49.6%, +16.8 [+13.8, +19.9] |
| The pictures the camera missed (check, not a repair) | 19.9% | 21.0% |

The size of the damage looked like a bug, so I checked. Filling the gaps through the same code with the true pictures brings
back the 20.1% of the undisturbed video, only ticks inside gaps change, and cached encoder outputs match fresh ones.

Blended and flow pictures are closer to the truth, pixel by pixel, than a held one (4.1 and 3.8 grey levels off, against 5.9),
and still read far worse. They are also blurrier. A likely reason, not tested: a held picture shows the model a clear stop,
while an invented slow movement looks like speech that was never made. Leaving ticks out loses the timing as well. Nothing
beat today's behaviour, so nothing was taken to the test speakers and the app is unchanged. Repairs made by a trained model
were not tried.

## Does the app cause freezes itself?

`eval/r6_frames_camera.py` runs the app's real camera thread on a fake 30 fps camera, six takes of 5 s each, on 4 cores.

| Other programs keeping cores busy | pictures lost, mean | worst take | worst `steady_fps` |
|---|---|---|---|
| 0 | 0.2% | 1.2% | 28.9 |
| 2 | 0.0% | 0.0% | 30.0 |
| 4 | 1.6% | 6.6% | 26.5 |

That is far from the 21 where the warning starts, so the camera thread was left alone. Work per picture is 16 ms when idle
and 25 ms with all cores busy; a computer half as fast would reach the 33 ms a 30 fps camera allows. Not tried: a real camera
driver, macOS, or personal training running in the background.

## What changed in the app

`steady_fps` in `hush/roi.py`, and in `hush/app.py` a message when it is under 21: the picture stuttered, close other programs
that use the camera or the processor. It costs 0.03 s for a 5-second 720p take. Pictures that are bit for bit the same count as
repeats. Tested in `tests/test_roi.py` without data. No other default changed.

## Limits

- Slow and uneven cameras are simulated from 60 fps video. A real webcam in dim light also exposes longer and adds noise.
- People speak aloud here, some reading prepared text. Silent mouthing may be slower or faster.
- The reference text is Whisper's, so the absolute WER includes its mistakes. The changes are less affected.
- The models learned from 25 fps talks; other models may use extra frames better.

## Reproduce

```
bash eval/remote_setup.sh
.venv/bin/python eval/r6_frames_probe.py --out /home/user/data/fps/meta/probe.jsonl    # find true 60 fps faces, hours
.venv/bin/python eval/r6_frames_windows.py --procs 4       # crops; then r6_frames_cut.py, _speakers.py, _split.py
bash eval/r6_frames_test.sh                                # 2.3 hours on 4 cores for 14 runs, resumes
.venv/bin/python eval/r6_frames_camera.py VIDEO --load 0 2 4 --takes 6 --ways stream,plain
```

Each script's first lines say how to run it. One decode takes 4 to 5 s with four running side by side. Encoder outputs must
be cached in 32 bits: 16 bits changed about one sentence in ten and moved WER by up to 0.6 points.

## Proposed text for README and plan (not applied)

- README, camera advice: "30 frames a second is enough; 60 brings nothing. What hurts is a picture that freezes or drops below
  20 a second: add light, and close other programs that use the camera."
- `plan.md`, measured without gain: "Reading 50/60 fps video with the present models (+0.4 points [-0.2, +1.0], 59 test
  speakers). Reopen only with open 50/60 fps training video from many speakers. Filling camera freezes by blending, optical
  flow or leaving them out (+12 to +19 points against holding the last picture)."
