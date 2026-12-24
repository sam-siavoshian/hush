# New speakers for personal training (Round 6)

Status, 2026-12-23: the list of NASA speakers is final: 4 to tune on (S02, S03, S04, S06) and 5 for reporting (S07, S08, S09, S10,
S12), fingerprint 3465f0f48d70 (the four tuning people alone: 5454dba4b8ac). Earlier versions: 6a090578e159, before 152 clips with personal
content were removed, on which all baselines below were trained; and 6fb4575d2d48 (its first five people: 407bc77eb6e0), which had up to
33 clips with wrong mouth crops. The second list, people at home webcams, has 4 tuning people (W01 to W04, fingerprint
a1bca289bb42) and 8 for reporting (W05 to W12, 395c20dbed2b); together 835524b56b29. The NASA baselines are complete.

## Question

Hush's published gain from personal training (52.2% → 43.9% → 39.3% of words wrong) was measured on six MEAD speakers, and
the recipe was designed on the same data. Does it hold for people who had no part in it? This page describes the group of
speakers built to answer that, for this study and for the other agents of Round 6. The baselines will be added below.

## Results (NASA list)

**Training on 75 to 150 clips of a person with true text, then on 20 recorded ones, helps people who had no part in designing it: all nine have
fewer errors. The 20 recorded clips alone are not shown to help new people.**

Share of words wrong. Both models, the app's decoding (beam 20, 8-bit decoder), one thread, one training run per cell. "20": trained on the
20 recorded clips. "all, then 20": first on the training clips with their true text, then on the 20. Every table comes from `eval/r6_cohort_counts.json` (words and wrong words per clip): `python eval/r6_cohort_train.py report`.
Intervals: 95%, sentences drawn again. S01, S05 and S11 do not exist.

At language-model weight 0.15, as in the app now:

| | test clips | none | 20 | all, then 20 | change none to all |
|---|---|---|---|---|---|
| S02 | 49 | 18.0 | 17.4 | 15.2 | -2.8 (-6.0 to +0.1) |
| S03 | 50 | 11.2 | 9.6 | 9.2 | -2.0 (-4.1 to +0.2) |
| S04 | 46 | 7.3 | 7.0 | 7.0 | -0.3 (-1.8 to +1.0) |
| S06 | 50 | 11.5 | 10.7 | 7.8 | -3.7 (-6.8 to -1.1) |
| **four tuning people** | | **12.0** | **11.2** | **9.8** | **-2.2 (-3.6 to -1.0)** |
| S07 | 43 | 5.6 | 6.1 | 3.6 | -2.0 (-4.0 to -0.2) |
| S08 | 47 | 17.7 | 18.4 | 15.0 | -2.7 (-5.7 to +0.3) |
| S09 | 39 | 21.9 | 20.7 | 18.8 | -3.2 (-6.7 to +0.3) |
| S10 | 47 | 19.6 | 17.8 | 16.9 | -2.8 (-6.1 to +0.4) |
| S12 | 34 | 18.8 | 16.4 | 16.4 | -2.4 (-6.0 to +0.7) |
| **five reporting people** | | **16.7** | **15.9** | **14.1** | **-2.6 (-4.0 to -1.3)** |
| **all nine** | | **14.6** | **13.8** | **12.2** | **-2.4 (-3.4 to -1.5)** |

At weight 0.3, at which the study was planned:

| | none | 20 | all, then 20 | change none to all |
|---|---|---|---|---|
| S02 | 19.1 | 18.9 | 15.9 | -3.3 (-7.1 to +0.1) |
| S03 | 12.5 | 10.5 | 9.2 | -3.3 (-6.3 to -0.5) |
| S04 | 8.5 | 6.6 | 6.8 | -1.7 (-3.4 to -0.2) |
| S06 | 12.8 | 11.7 | 7.6 | -5.2 (-8.9 to -1.9) |
| **four tuning people** | **13.2** | **11.9** | **9.9** | **-3.3 (-4.9 to -1.9)** |
| S07 | 6.6 | 6.8 | 4.2 | -2.4 (-4.3 to -0.5) |
| S08 | 21.2 | 19.7 | 15.4 | -5.8 (-9.3 to -2.8) |
| S09 | 21.5 | 21.8 | 20.9 | -0.6 (-3.8 to +2.8) |
| S10 | 21.4 | 19.6 | 17.1 | -4.3 (-8.5 to -0.8) |
| S12 | 20.3 | 17.7 | 17.9 | -2.4 (-6.2 to +0.9) |
| **five reporting people** | **18.2** | **17.1** | **15.1** | **-3.1 (-4.6 to -1.7)** |
| **all nine** | **16.0** | **14.8** | **12.8** | **-3.2 (-4.3 to -2.2)** |

**How much speech that is.** Pure speech in the clips the models were trained on, without the pauses between them; recording it takes longer:

| | 20 clips | all, the 20 included |
|---|---|---|
| S02 | 1.5 min | 117 clips, 8.4 min |
| S03 | 1.8 min | 93 clips, 8.0 min |
| S04 | 1.4 min | 168 clips, 12.7 min |
| S06 | 1.3 min | 169 clips, 11.0 min |
| S07 | 1.5 min | 169 clips, 13.2 min |
| S08 | 1.2 min | 132 clips, 9.6 min |
| S09 | 1.4 min | 125 clips, 9.3 min |
| S10 | 1.7 min | 105 clips, 8.1 min |
| S12 | 1.6 min | 143 clips, 11.2 min |

- **All clips.** With the people drawn again as well, the change for all nine is -3.9 to -1.1 at 0.15 and -5.1 to -1.5 at 0.3; for the five reporting
  people -4.6 to -0.8 and -5.7 to -0.7.
- **The 20 alone.** All nine at 0.15: -0.8 points (-1.7 to -0.0), with the people drawn again too -2.2 to +0.4; 7 of 9 better. At 0.3: -1.2 (-2.1 to
  -0.3), -2.6 to +0.2; 7 of 9 better.
- **The lower weight helps the untrained models most** (16.0 to 14.6 over all nine), so part of what training gave at 0.3 is no longer there to gain.
- **Compared with the published numbers** (52.2, 43.9, 39.3 on MEAD, weight 0.3): these people start far lower, so points cannot be compared. As a
  share of the errors at 0.3, all clips remove 25% (tuning) and 17% (reporting) here and 25% there; the 20 clips 10% and 6% here and 16% there.
- These are people speaking aloud. Nothing here says how silent mouthing at a desk would do.

**Clips were removed after the results were known**, for privacy: 45 of 450 test clips, 11 "recorded" and 96 training clips in which people name
others or speak about family, health, home, school or a role that identifies them. They were chosen by reading all texts, without
looking at the errors. The readings are the same; only the count changed. The models were trained before the removal, on 73 to 149 training
clips and 20 recorded ones per person, the removed ones included. With all 450 test clips the results were:

| | weight | none | 20 | all, then 20 | change none to all |
|---|---|---|---|---|---|
| four tuning people | 0.15 | 12.0 | 11.3 | 9.9 | -2.1 (-3.4 to -1.0) |
| five reporting people | 0.15 | 17.2 | 16.2 | 14.2 | -3.0 (-4.3 to -1.7) |
| all nine | 0.15 | 14.9 | 14.0 | 12.3 | -2.6 (-3.6 to -1.7) |
| four tuning people | 0.3 | 13.1 | 12.1 | 10.0 | -3.2 (-4.7 to -1.7) |
| five reporting people | 0.3 | 18.3 | 17.2 | 15.2 | -3.1 (-4.4 to -1.8) |
| all nine | 0.3 | 16.0 | 14.9 | 12.9 | -3.1 (-4.1 to -2.2) |

## Results (webcam list, tuning people)

**On webcams that Hush reads badly, 20 recorded clips (2 minutes of speech) take away a quarter to almost half of the errors. Training on more
clips of the same person adds less. How much of this is left on another day is not known: see the first point below.**

Language-model weight 0.15, otherwise as above. The columns "none" and "20" were read by r6/objective (branch `r6/objective`, 95f36ad).
"All, then 20" is new here (seeds 0 and 2 on this machine, seed 1 by r6/speed, 7dcd16d). Both are means of three training runs, and the errors of
the three are averaged per clip before the intervals are drawn, so the intervals do not contain the differences between runs. Those are below.

| | test clips | none | 20 | all, then 20 | change none to 20 | change 20 to all |
|---|---|---|---|---|---|---|
| W01 | 50 | 57.5 | 31.9 | 27.2 | -25.7 (-31.9 to -19.8) | -4.6 (-7.4 to -2.1) |
| W02 | 40 | 71.6 | 54.1 | 45.9 | -17.5 (-24.4 to -10.9) | -8.2 (-11.8 to -5.0) |
| W03 | 30 | 85.6 | 59.7 | 56.2 | -25.9 (-33.8 to -18.0) | -3.5 (-8.3 to +1.0) |
| W04 | 47 | 13.0 | 12.1 | 10.9 | -1.0 (-2.7 to +0.8) | -1.1 (-2.4 to +0.1) |
| **mean of the four** | 167 | **56.9** | **39.4** | **35.1** | **-17.5 (-20.6 to -14.6)** | **-4.4 (-6.0 to -2.8)** |

The single runs (seeds 0 / 1 / 2). An earlier version of this page had only the first run of "all, then 20", which is the worst of the three for
every person:

| | 20 | all, then 20 |
|---|---|---|
| W01 | 32.8 / 31.5 / 31.3 | 29.2 / 27.4 / 25.1 |
| W02 | 57.1 / 54.3 / 50.9 | 47.2 / 47.0 / 43.5 |
| W03 | 59.6 / 60.2 / 59.3 | 57.2 / 55.8 / 55.6 |
| W04 | 11.8 / 12.1 / 12.3 | 11.2 / 10.5 / 11.1 |
| mean | 40.3 / 39.5 / 38.5 | 36.2 / 35.2 / 33.8 |

With the people drawn again too: none to 20 -27.2 to -6.1, 20 to all -7.8 to -1.3. For W03 and W04 alone the step from 20 clips to all is not
certain. The mean says little about any one person: they range from 13% to
86%. Only the test clips that both recognizers heard alike (46, 25, 23 and 38 clips):

| | none | 20 | all, then 20 |
|---|---|---|---|
| W01 | 58.0 | 31.0 | 25.9 |
| W02 | 71.2 | 54.8 | 46.5 |
| W03 | 79.5 | 54.7 | 50.8 |
| W04 | 11.1 | 9.9 | 8.8 |
| **mean of the four** | **54.9** | **37.6** | **33.0** |

At language-model weight 0.3 the runs of "all, then 20" have a mean of 39.1 / 39.9 / 38.8, so there the first run is not the worst; the untrained
and 20-clip readings were not made at that weight.

How much speech the training used (pure speech, without pauses): W01 2.0 minutes in the 20 clips, 12.9 in all 130; W02 1.9 and 7.9 (78 clips); W03 1.9
and 6.2 (58 clips); W04 2.2 and 9.0 (88 clips).

- **Training and test clips are from one recording.** The models may have learned that day's light, camera and head position as well as the person.
  For the NASA people, whose test clips are from other days, the 20 clips were not shown to help. That may be the reason for the difference, or
  it may be that they were read well from the start; these data cannot tell the two apart. r6/memory studies it.
- **Without training, a home webcam can be far harder than an interview camera:** three of four people are at 57 to 86% of words wrong, the nine NASA people
  at 6 to 22%. What makes the difference (light, compression, face size, the way of speaking) was not studied; W01 and W02 have small faces, W03 a dark picture.
- These four are for tuning. The eight reporting people (W05 to W12) were read once, on 2026-12-23, by r6/flare (`docs/research/r6_flare.md`): 20 clips took
  Hush from 44.4% to 34.8% of words wrong there. "All, then 20" was not tried on them.

## Use

    .venv/bin/python eval/cohort.py build tune     # or: test, background, all, or S02 S03 ...; safe to run again
    .venv/bin/python eval/cohort.py list           # speakers and clips; the fingerprint must be the same on every machine
    .venv/bin/python eval/cohort.py check          # compares each crop with the list

    from eval import cohort as C
    C.load('S02', 'test')     # [(name, mouth crops (T,96,96), text)]; splits: test, rec20, train
    C.pairs('S02', 'rec20')   # what hush.adapt.adapt() takes
    C.face(name)              # whole face, 224x224 colour, about 30 fps, with frame times and 68 landmarks
    C.compare(hyps_a, hyps_b) # both WERs, the change, paired bootstrap intervals over sentences and over speakers too

Cost, measured on one speaker with 146 clips (4 CPUs, 4 processes): 3.3 minutes, 0.35 GB read, 0.5 GB on disk (a third
of it mouth crops), under 1 GB of memory per process. The original files are read in pieces; nothing else is downloaded.

## Where the video comes from, and what may be done with it

Interviews with astronauts, from space and from the ground, 2020 to 2026, from NASA's own library (images.nasa.gov). NASA's
guidelines (nasa.gov, "Images and Media", read on 2026-12-23) say:

- NASA content is generally not subject to copyright in the United States.
- It may be used to develop AI. One may state as a fact that NASA material was used, but not imply that NASA reviewed or
  endorses it. NASA's insignia may not be used in training.
- If a person can be recognized, commercial use may infringe that person's rights, and permission should be obtained.

So the list (recording ids, times, picture window) is published here, and the video, faces, crops and **what people say** stay on the
machine. Names are left out: NASA's file names often contain them, so the list has the first part of the id and a hash, and `build` looks the
address up in NASA's search. **Whether weights trained on these faces may be shipped is not settled by "public domain"**
and needs a decision.

These are public people. The recordings are from 2020 or later, but older footage of some of them may be in VoxCeleb2 or
AVSpeech, which the lip models were trained on. That would make the untrained error rate too good; it was not checked.

**Texts.** Interviews hold personal things: names, family, health. The texts are therefore not in the public lists, and results are
published as error counts per clip, not as the words that were read. `build` and `check` work without the texts; training, scoring and the
fingerprint need them in `private/texts.json` in the data folder ({clip name: text}). They cannot be downloaded ready-made: NASA's own captions
exist for some recordings only and are not cut into these clips. Somebody who starts afresh has to recognize the sound of each clip again with
Parakeet and Whisper as below, and will get nearly, not exactly, the same texts. All texts were read once for personal content: 152 NASA clips
were removed. In the webcam list 11 of 1,524 clips say something about the speaker (employer, nationality, age, opinion); that list was already in
use and keeps them, without their texts.

## How it was made

`eval/r6_cohort_plan.py`, `r6_cohort_find.py` and `r6_cohort_freeze.py`, in this order.

1. **People.** Of all interviews that name one of 63 people, 12 frames each were searched for faces. Eligible: alone in view
   in recordings of at least 4 different days, 40 minutes in all, in English, not dubbed. Order: a hash of the name, women and
   men apart; 1-3 are tune, 4-6 test, the others background. This was fixed before any model had read a clip. Three people
   had too few clips (S01, S05, S11). Work on background people stopped in favour of the webcam list, so nobody took their places.
2. **Text.** Whisper base.en on the stretches with one face in view, cut at sentence ends (sentences of 10 s or more also at a
   pause after a comma), 1.5 to 10 seconds, no digits, at least 3 words. Kept only if NASA's captions or a second recognizer
   of another family (Parakeet TDT 0.6b v2, CC BY 4.0) have the same words exactly.
3. **Picture.** One face in all 5 sampled frames, the right person (SFace, Apache 2.0), not turned away, mouth moving. Crops are made
   with the app's code. The faces are 60 to 200 pixels wide in a 1280x720 picture; the app's landmark model does not find
   faces that small, so it looks at a window five faces wide, as if the camera were closer. Crops are cut from the original
   picture.
4. **Do the lips say the text?** For each clip the first lip model compares the clip's text with the 4 texts nearest in length from
   the same recording. Clips whose own text does not win are left out: 35 of about 2,700 over all people.
5. **Splits**, by hash: 50 test clips from recording days that no training clip comes from; 20 "recorded" clips; up to 150 more. No
   test sentence is in the training clips of that speaker.

## The second list: people at home webcams

Talks from the online conference FOSDEM 2021 (video.fosdem.org, CC BY 2.0 BE; credit: the speaker named on each talk's page). One talk
per person, speakers W01, W02, ...; `build webcam-tune`, `webcam-test` or `webcam`. It is a separate list with its own fingerprint. Made by
`eval/r6_cohort_webcam_make.py`. No person is in the open benchmark's reserved set or in the training or development data of r6/opentrain.

- **Test and training clips are from one recording.** Test clips come from the last third of the talk, the 20 "recorded" clips and the
  training clips from the first two thirds, at least 30 seconds earlier. Light, camera and clothes are the same in both, so the gain from
  training will look larger than for a person who comes back another day. The NASA list does not have this problem.
- **Order and groups.** Talks were chosen from sampled frames by face size and minutes in view, then ordered by a hash of the talk's id. The
  first 4 who pass are for tuning, everyone after them for reporting. The order was fixed before any clip was cut. Talks with a large
  face came first, so tuning and reporting people may differ in face size: compare `face_px` (median, picture 1280 wide) before
  reading a difference between the groups as over-fitting.
- **Checks of all twelve.** All 1,524 clips: first, middle and last mouth crop looked at, and no tracker jump found (three of W12 pass the limit by
  head movement; its mouth is 18 pixels wide). After the correction the
  lag of each person is 0.04 s or less, but 0.08 s for W09 (0.03 s when first measured; not corrected). W03 is a dark picture, with a caption bar crossing a few clips; in a few clips
  of W04, W05, W06 and W09 a hand passes the mouth; W07's picture fades to white at the ends of some clips; W10 often turns the head far
  aside. All of this stays, as in real use. W01 to W04 are for tuning, W05 to W12 for reporting.

| | face_px | test (heard the same) | recorded | training | lag corrected |
|---|---|---|---|---|---|
| W01 | 83 | 50 (46) | 20 | 110 | none |
| W02 | 56 | 40 (25) | 20 | 58 | +0.26 s |
| W03 | 286 | 30 (23) | 20 | 38 | +0.07 s |
| W04 | 227 | 47 (38) | 20 | 68 | none |
| W05 | 134 | 31 (22) | 20 | 37 | +0.13 s |
| W06 | 96 | 38 (23) | 20 | 56 | +0.07 s |
| W07 | 112 | 50 (28) | 20 | 77 | none |
| W08 | 68 | 50 (28) | 20 | 108 | +0.24 s |
| W09 | 92 | 37 (23) | 20 | 51 | none |
| W10 | 74 | 32 (23) | 20 | 42 | +0.20 s |
| W11 | 73 | 35 (20) | 20 | 45 | +0.09 s |
| W12 | 65 | 50 (41) | 20 | 104 | +0.14 s |

- **To pass** a person needs 30 test clips and 40 earlier ones (20 "recorded" and 20 for training), and a steady lag. Counted at the very end,
  after the picture was cut again for the lag and tracker jumps were repaired. `a_journey_to_performance` had 30 and 40 before that and 28 and 38
  after it, so it is not in the list.
- **Text.** Speech is cut where the sound pauses (r6/opentrain's functions), 1.6 to 8 seconds. The text is Parakeet's; Whisper base.en may
  differ in at most one word in ten. `same` marks clips where both heard every word alike; they are preferred for the test part, and
  `cohort.identical()` gives them alone, so each result can be given twice.
- **Clearly heard English is over-represented.** Because both recognizers must agree, the best talk kept 192 of 249 pieces and the worst 25
  of 243. People who are hard to hear have too few clips and are missing. Agreement does not make technical words right either:
  "console" stands for Consul, "pal" for Perl, "exit" for EXIF.
- **Names.** Sentences that name a person are left out (12 in all; found by reading).
- **Face size.** The first draft of the rule said 58 pixels. That was the limit for choosing talks; clips are cut down to 49 pixels (0.85 of
  it), checked on key frames, so single clips may measure 48. This was in the code before any talk was cut, and is the same for everyone.
- **The call with the host.** After the recorded talk many speakers answer questions in a video call, where the host can be heard over
  the speaker's picture. A talk ends for us where a second face stays in view. The test texts were also read for a host's words.
- **Mouth motion** is compared with the person's own (at least 0.6 of the median). NASA's fixed limit called a person who was plainly speaking
  a listener.
- **Lag.** Between picture and sound, by letting the lip model align the text (r6/opentrain's method), on 12 clips. A steady lag of 0.06 s or
  more is corrected by cutting the picture again. This is all a lip model did before the list was frozen; step 4
  above was not used. A talk whose lag is not steady (fewer than 5 clips measured, or spread over 0.2 s) is left out. That can also happen
  because the lip model sees a person badly, which would make the list easier than real webcams, so every talk left out only for this is
  listed here with its spread and face size: none, in 28 talks. 15 of the 28 have too few clips, and `a_journey_to_performance` came
  under the minimum in the last cut.

## What went wrong on the way

- **MEAD could not be used.** The authors' download answers "quota exceeded", and copies uploaded by others are off limits.
- **French became fluent English.** Whisper base.en translates without a word. The language of recordings without captions
  is therefore checked first.
- **Interpreters.** Several interviews with European astronauts carry an English interpreter's voice over French lips. Both
  recognizers agree on such text, and it is entirely wrong for the lips. These recordings are left out by title, and step 4
  would catch one that slipped through.
- **An unfair check.** The first test for step 4 compared lip opening with loudness. It rejected every interview of one speaker, whose
  text wins in 84 to 100% of the comparisons of step 4. It would have removed a person for how well a measure
  works on their face. Check automatic filters per person.
- **Crops that left the face.** r6/objective found clips in which the mouth crop shows a background object for part of the sentence. The
  face was in view, but the landmark tracker, which searches a window five faces wide, had jumped to a helmet or a machine. `check`
  could not see it, because the wrong crop is rebuilt the same way everywhere. `eval/r6_cohort_repair.py` now looks for jumps of the mouth
  by more than its own width, and for a mouth outside the face that another detector finds. 27 of S07's clips were hit, 14 of them
  test clips; 9 of S03's could be repaired and 3 not; S02, S06, S08 and S12 had one or two each. 26 clips now have a window three
  faces wide. Six training clips are left out (split `out`): four hold a shot cut, two failed with every window. One test
  clip (S02_R005_0050300) keeps one wrong frame of 226. Texts, times and all test sentences are unchanged. Error rates of S03, S07 and S08
  read from the first version are not used here. After pulling the new list, run `build` again: it remakes only the repaired clips.
- **Captions** may run 30 seconds early, and since about 2023 many caption files only say "[ambient]".

## Limits

- **Voiced speech**, often into a hand-held microphone, in weightlessness, with small faces. It is not silent mouthing at a desk.
- **Selected sentences.** Only sentences that two sources hear the same way are kept, so mumbled speech is missing. Step 4 uses one of the two models
  that are later tested; it removed 2% of the clips.
- **Text is not hand-checked.** Errors shared by both sources remain, and recognizers drop "um" and repeated words.
- **Test clips come from one or two days** per speaker, so a result says little about other days of the same person.
- A hand-held microphone sometimes passes in front of the mouth, most often for S10.
- **Sound and picture may be apart in two recordings**, both without test clips: R010 (S02, 6 clips) and R013 (S03, 20 clips). The other 24
  are within about 0.1 s, by lip opening against loudness or, where that gives no peak (S03), by letting the lip model
  align the text. For the people added later, a recording clearly more than 0.12 s apart is left out (one of
  S10's was, at 0.36 s).
- Some speakers have fewer than 150 further training clips.
