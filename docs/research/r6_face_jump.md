# When the crop leaves the mouth

**Question.** In 12 of S03's clips the mouth crop shows a round object for part of the sentence (found by r6/objective). How did
that happen, can it happen to a user of the app, and how can the app notice?

**Cause.** The app's own tracker, `hush/landmarks.py`; the cohort uses the same function. It asks MediaPipe for up to three
faces and used the largest one, chosen again on every frame.

- 11 clips (one recording): MediaPipe takes a shiny round object beside the speaker for a face. Its eye distance is about 35 pixels
  against 27, so the app moved to it, although the speaker's own face was tracked too in every one of the 574 frames it
  spent on the object (18 to 161 frames a clip). Only the choice between the two was wrong.
- 1 clip (S03_R013_0014381): the edited video cuts from one person to another. A webcam cannot do this. That clip's first
  frames show somebody else.

A user can meet the first case with a lamp, a balloon, a poster or a person closer to the camera. The bad clip was then saved
for training with the right text.

**Change (in the app).**

1. During a take the app stays with the face it has: the one whose mouth is within one eye distance of the last place. If that
   face is hidden, the largest is used as before, but the place is remembered. Between takes nothing changes, so a user who sits down
   in front of somebody else is still picked up.
2. `quality.face_jump`: the largest step of the mouth between two frames, in mouth widths. Above 1.0, training (`hush.train`,
   `hush.voice`, `hush.study`) does not keep the take and asks for it again. Dictation still types it with a warning, but does not keep it
   for training, also not after a correction.

**Numbers** (`eval/r6_subspace_facejump.py`).

| | jump, 12 bad clips | clips over the limit |
|---|---|---|
| tracker as it was | 2.5 to 4.7 | 12 of 12 |
| staying with one face | 0.06 to 0.12 for 10 clips; 2.5 and 4.4 | 2 of 12: the cut, and a clip that begins on the object |

Signs, with a limit low enough to catch all 12, and how many of 738 other clips (4 people) it also stops:

| sign | also stopped |
|---|---|
| jump of the mouth | 0 |
| change of face size between frames | 9 |
| misfit to an average face | 42 |
| head turn | 697 |

MediaPipe's landmarker does not report a score per face, so that sign could not be tried. At the app's limit of 1.0 two of the 738 are
stopped, S02_R005_0050300 (a test clip) and S06_R033_0036223. In both the landmarks really do leave the mouth for a frame, so no good
clip was stopped. 99% of the 738 stay under 0.25.

**Limits.** All 11 object clips come from one recording with one object: they show the cause, not how often it happens. The 738 clips are
four people at fixed cameras; a slow webcam and a user who moves a lot will give larger steps, and the limit was set after seeing these
numbers. A take that is on an object from start to end has no jump and is not caught. The effect of such clips on word errors was not
measured here. Cost: 25 microseconds per frame with two faces in view, 1.5 ms per 10 s take.

**Without a jump.** One of the 12 clips (S03_R017_0054577) starts on the object, so a take that stays there throughout is possible. None was
found: of the 738 clips, the 12 with the worst misfit or head turn all show a mouth. For the 11 stretches on the object, landmarks
look like a badly turned head: median turn 0.21 to 0.36 (speaker: under 0.04), so for 10 of 11 the app's existing "Face the
camera directly" message would appear. Median misfit over 0.10 together with a median turn over 0.20 holds for 11 of 11 and for 0 of 738, but
that pair of limits was fitted to one object after seeing the numbers. It is not in the app.

**For the cohort.** Its crops are unchanged (`stay` is off unless a caller sets it). S03's 12 clips should be left out or rebuilt.
