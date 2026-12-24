# When is somebody mouthing words? (round 6, hands-free mode)

**Answer.** A small learned detector (landmarks in, 26,321 numbers, 101 kB, 0.35% of one core) starts far fewer takes when
nobody is mouthing anything than today's rule, with the same wait after a sentence. The text is not better, perhaps slightly
worse. It is an option, `--mouth-detector learned`; the rule stays the default. It has not been tried on silent speech.

| On people it never saw | Today's rule | Learned | Change (95% interval over people) |
|---|---|---|---|
| False starts per minute without speech, 6 webcam speakers, 41 min | 2.87 | 1.13 | -1.74 (-2.49, -0.86) |
| Speech lost, same | 1.4% | 1.7% | +0.3 points (-1.2, +2.2) |
| Takes ended while the person goes on, per minute of speech, same | 0.30 | 0.05 | -0.25 (-0.84, +0.17) |
| Words wrong, 15 CREMA-D speakers, rests of 1.6 s | 4.9% | 5.7% | +0.8 points (0.0, +1.7) |
| Words wrong, same speakers as recorded (rests of 1.2 s) | 6.0% | 6.6% | +0.5 points (-0.5, +1.4) |

## How it works

- `hush/activity.py`. Camera frames become 25 ticks a second. Per tick: 21 points of lips and chin in a frame fixed to eyes
  and nose, how they moved since the last tick, mouth size in pixels, opening, head turn, head movement. One linear layer, one
  GRU of 64, one output: the log-odds that the person is speaking. Plain numpy.
- A take starts after 0.12 s above 1.0 and ends 0.7 s after the last tick above 0.0. No face for 0.3 s counts as not speaking.
- Per user: the stop threshold may rise, up to the start threshold, if this person's resting face often comes near it. On the
  validation speakers this changed nothing; raising the start threshold too cut first words off and was dropped.
- The app keeps 1.0 s from before the start (the rule: 0.6 s), never video of the take before.

## Data and labels

Sound only made the labels; no input contains any.

| Source | Licence as stated | Used for |
|---|---|---|
| CREMA-D, from its authors | ODbL 1.0, contents DbCL 1.0 | 1,888 clips of the training speakers; 13 speakers to choose; two groups of 15 to test |
| NASA interviews, images.nasa.gov | no copyright in the US in general; credit, no implied endorsement; people in them may have rights of their own | 18 recordings to train, 7 to choose, 11 to test |
| FOSDEM 2021, video.fosdem.org | CC BY 2.0 Belgium | fresh test only |

- Speaking or not: Silero voice activity (MIT). In interviews the reporter is heard too: the voices of a recording are put into two
  groups by their average spectrum, and the group during which the lips in view move more is the person in view. Groups are
  compared, not single stretches, so a listener who smiles or chews stays a listener. Lips moved 0.007 mouth widths a
  frame in speech and 0.002 in listening.
- The ticks just around the sound, title slides with a photo, and stretches without a face are left out.
- Sound and lips in step? `lag()` in `eval/r6_activity_labels.py` finds the shift with the best match. It recovered a 3 s shift to 0.08 s
  in nearly every interview, and found training interviews with the sound 0.24 and 0.44 s late. Version 2 has its labels shifted.
- No recording of the open benchmark's reserved list is in training or validation.

## The path, with what went wrong

1. **Version 1** (3 inputs, 3 seeds, about 25 settings, on validation speakers): false starts 2.49 -> 0.27 a minute on 12 interviews. After
   a first look at that test one fix was added (no face = not speaking).
2. Training with turned, tilted and squeezed faces ended the missed sentences with turned heads (validation 2 -> 0).
3. On the final text it was worse than the rule: 5.1 -> 6.6% (+1.5, -0.1 to +3.3). It starts later, and only 0.39 s of video was left before
   the first sound: "THE airplane" lost its "THE".
4. **Version 2**: labels shifted, 15 speakers taken out of training, settings searched again (3 seeds x 5 settings), 1.0 s kept before the
   start. Conditions for "holds up" were committed first, then each test was run once: the table above. A later change, no
   start before any face was seen, left the numbers the same.

On the older test people, whom version 1 had already been tried on, version 2 gives: interviews 2.46 -> 0.44 false starts a minute,
speech lost 1.4 -> 1.8% (+0.4, 0.0 to +1.1); sentences with a take of their own, paused 142 -> 147 of 180 (not reliable), still 153 -> 149
(not reliable), as recorded 9 -> 57 (+27 points, 15 to 39).

## Speaker 1005

Today's rule gives 2 of 12 sentences a take of their own, the detector 10. In every rest this speaker's tracked lips tremble by 0.12 to
0.45 pixels a frame, right around the rule's stop threshold of 0.4, so 0.8 s of unbroken stillness is rare. Others are either
still or really moving. The picture is dark, but darkness does not explain it: over 91 speakers brightness is only weakly related to resting
movement (rank correlation -0.21, p 0.047, one of six tests) and contrast not at all. By how well movement tells speech from rest, 1005 is an
average speaker (number 49 of 91). The detector looks at the shape of the movement, not its size.
Some sentences cannot get a take of their own on these streams: the recording ends 0.2 s after the sound, and the lengthened
rest is a loop of a mouth that still moves.

## Filmed worse (15 speakers, 180 sentences, own take; version 2 misses none in any row)

| | Rule | Learned |
|---|---|---|
| As filmed | 142 | 147 |
| 24 / 20 / 15 frames a second | 138 / 137 / 149 | 149 / 155 / 165 |
| A quarter of the light, with noise | 119 | 128 |
| Half the size | 139 | 149 |
| Head turned about 25 degrees (squeezed picture, crude) | 126 | 140 |
| Mouth covered for 0.4 s | 142 | 147 |
| A second person talking in view | 145 | 149 |

Glasses, beards, headsets and blurred webcams occur among the fresh speakers but are too few to compare.

## Is the sentence over?

At 224 real pauses of 0.4 s or more (12 test interviews) the lips were read up to the pause:
- Will the speaker go on within 1.3 s? Hard to say from words: AUC 0.73 even from the true words, 0.69 from what was read.
- Is the sentence unfinished (transcript without a full stop)? The language model's probability of a sentence end, after the
  words read from the lips: AUC 0.82 (0.78, 0.87). CTC blanks and the decoder's own end score say nothing (0.49, 0.56).
- As a rule for the wait (0.70 s if the text sounds finished, else 1.40 s; chosen on validation): unfinished sentences cut 15 -> 5%
  (-9 points, -17 to -3) at the same mean wait as a fixed 0.8 s. Shorter waits gained nothing reliable.

**Not built in.** The text would have to be ready within 0.7 s of the last movement, and reading takes seconds on this machine. The way
around: end the take as now, and if the text sounds unfinished and the next take began at once, read both as one.

## Why takes run on through rests on webcams

On the fresh webcam speakers about half of the rests of 1.5 s or more did not end a take, with either detector. Looked at with the
traces of version 2 on the 10 speakers, near misses included (180 rests, 79 run on; `eval/r6_activity_ranon.py`):
- **Largely the truth is wrong, not the detector.** In the rests a take runs on through, the lips move in step with the loudness (mean correlation
  +0.26; -0.02 with the sound moved by 1 s). In the rests that end a take they do not (0.00). So the person was often talking, and the labels had given
  that voice to nobody or to somebody else: 39 of the 79 are mostly voices the labels could not place.
- Without rests that hold such a voice, takes run on through 31 of 108 (29%): 17 of 76 while somebody else clearly talks, 14 of 32 in silence.
- The silent ones are short: 11 of 14 last 1.5 to 2.6 s. The lips close late and open early, which leaves little of the 0.7 s wait.
- Smiles explain almost nothing (1 of 79 by a simple measure, though two grins are among 16 looked at). What else is seen: a hand at the
  mouth, the head turning, the lips held open. Head movement is higher than usual (1.25 times the speaker's median; 0.75 in rests that end a take).
- The same label errors must also count some true speech as "false starts" above, for both detectors.

## Input compared

Landmarks and landmarks + MediaPipe's mouth expressions are equal on validation. The tiny network on mouth crops: 0.977
against 0.989 on CREMA-D and 0.993 against 0.991 on interviews (AUC), but trained on far fewer frames, so no verdict. The lip model's first
layers cost 7 to 10 ms a frame on one core, a fifth of a core all day, because a start has to be noticed when no take is running; during a take
they are free but 0.3 s late. Used that late, and
trained on 1,200 clips and the 13 interviews that had been computed, they do worse: AUC 0.979 on CREMA-D and 0.957 on interviews, after which they
overfit. More data might change that; the cost and the delay would stay.

## In the real app

`eval/e2e_run.py --scenarios handsfree,handsfree_learned`: the whole app at real-time pace, 12 sentences each with 2.5 s of rest.

| Speaker | Takes, rule / learned | Words wrong, rule / learned |
|---|---|---|
| 1001 | 12 / 12 | 1 / 3 of 67 |
| 1005 | 6 / 11 | 4 / 5 of 67 |
| 1026 | 9 / 9 | 0 / 0 of 67 |
| 1085 | 11 / 11 | 7 / 17 of 67 |
| All | 38 / 43 | 12 / 25 of 268 (4.5% / 9.3%) |

Four people, too few for an interval, but it points the same way as the larger text test: not better. Ten of the 13 extra errors are one take of
speaker 1085. Both detectors run the same two sentences together there and both readings are poor; with the learned one's cut it fell
below the "Not sure" limit, so the app held it back for confirmation and all its words count as missing. Two more are "We will" for
"We'll". Speakers 1001, 1005 and 1085 were chosen because earlier rounds or version 1 had looked at them. The waiting times of this run
are not usable: other jobs ran on the machine at the same time. All 236 tests of the repository pass.

## Limits

- **No silent speech.** `eval/r6_activity_silent.py zip` tests it on SoniSpeech's whole sessions, on the machine that has them; the criteria are in the file. `record` in the same script makes a silent recording of your own (8 minutes, also for `--join-pauses`, r6_join.md); its detector counts are information only.
- Six people in the fresh test (38 looked at; most failed because one voice only, or sound out of step). With four near misses added, speech lost is +1.2
  points (-0.4, +2.8), and one of those people loses 15.5 s of 312.
- On webcams takes run on through about 3 in 10 clear rests of 1.5 s or more; the labels there are less reliable than in the interviews.
- "Rests" on the CREMA-D streams are loops of a few frames. Eating was looked for; too little usable video was found to train or test on it.
- Lombard Grid was downloaded and not used.

## Reproduce

`eval/r6_activity_prep.py` (landmarks, crops, sound) -> `_labels.py` -> `_train.py lm --seed 1 --steps 1500` -> `_events.py`, `_test.py`, `_fresh.py`, `_robust.py`;
text: `SET=text15 eval/r6_activity_wer.py prepare|run|report`; sentence end: `_complete.py asr|read|report|policy`; speaker 1005: `_1005.py`, `_contrast.py`.
Numbers: `eval/r6_activity_results.log`. Tests: `tests/test_activity.py`, `tests/test_boundaries.py`, `tests/test_e2e.py`.

## Proposed line for README (hands-free)

> `--mouth-detector learned` uses a small trained network to notice when you start and stop. On people it had never seen it started 1.1 times a
> minute without speech, the default rule 2.9 times; accuracy of the text is about the same or slightly lower. Not yet tested on silent speech.
