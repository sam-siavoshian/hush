# Voice labels: training on the user's own voiced video, labelled by a local speech recognizer (2026-12-22)

Lane: plan H1, part 1 (`docs/research/plan.md`). The user talks aloud with the camera on, a speech recognizer on
the same computer writes the text, and every sentence becomes a labelled lip clip without a prompt to read. Does
training on such clips beat, or add to, today's recipe of 20 recorded sentences? Code: `eval/voice_*.py`; every
number is in `eval/voice_results.log`. Proxy: six MEAD actors (research-only data, kept outside the repository).
WER = words wrong; differences are paired-bootstrap 95% intervals over test sentences (4,000 draws, sentences
resampled within each speaker). Training recipe = `hush/adapt.py` as committed (front end + norms, lr 1e-4,
5 passes), main model alone unless a row says "both models".

## Bottom line

1. **Voiced clips labelled by a speech recognizer are good training data, and more of them beat today's 20
   recorded sentences.** Test speakers, main model alone: no training 58.9%, today's recipe (20 clips, true text)
   49.4%, 150 voiced clips with Whisper's text 45.4%. Against today's recipe that is -4.0 points [-7.5, -0.8].
   On all six speakers: -3.6 [-5.8, -1.5], better on six of six.
2. **Two stages (voiced first, then the 20 recorded) is the arm that holds in the app's own decoding.** With both
   models voting, test speakers: no training 52.2%, today's recipe 43.9%, two stages 39.3%: -4.6 points
   [-7.6, -1.5] against today's recipe, about a tenth fewer errors, better on three of three. Voiced clips alone
   reach 41.4% there, -2.5 [-5.9, +1.1], which is not secured. Two stages against voiced alone is not secured
   either way (main model -0.8 [-3.4, +1.7]; both models -2.1 [-4.9, +0.6]).
3. **Whisper's labels are far from "a few percent" wrong on this data: 13 to 30% of the words** of the 150 voiced
   clips (base.en), and the training still works. Giving the same clips their true text is worth another 3.3
   points [0.6, 6.2] with one stage and 1.4 [-1.2, +3.9] after the second stage.
4. **It takes volume.** 50 voiced clips with Whisper's text are as good as 20 with true text, not better (tune
   speakers, +1.0 [-2.3, +4.2]). 300 were no better than 150 on the one speaker tried (+0.7 [-3.5, +5.1]), but
   MEAD's 300 clips repeat the same 90 sentences, so this says little about a real user.
5. **Limit: all of this is voiced speech.** It measures learning the speaker and the camera. It does not measure
   whether voiced practice helps silent mouthing, which is what Hush is for.
6. The feature is built as an opt-in (`python -m hush.train --voice`); its microphone path could not be run here.

## Setup

- **Speakers.** M007, W040, M005 are the tune speakers (every earlier recipe was chosen on them, and the curve over the
  number of voiced clips was run on M007 and W040 here); M009, W036, W038 are the test speakers.
- **Test clips.** The 50 test clips per speaker of the frozen split (`eval/selfadapt_lib.py`). Never trained on.
- **Recorded clips** (arm b, and the second stage of arm d): the 20 "recorded" clips of the earlier study, with
  true text.
- **Voiced clips**: other clips of the same actor whose sentence is not a test sentence, in a fixed random order;
  the first 50, 150 or 300. Labels are Whisper's text from the clip's own sound, exactly as heard (arms c, d), or
  the true text (arm e). 150 clips are about 9 to 10 minutes of speech and 1,300 to 1,500 words.
- **Recognizer.** `openai/whisper-base.en` (74M parameters, 290 MB) through `transformers`, greedy decoding, CPU
  only, sound decoded in memory. About 0.8 s per clip on 3 threads (4 times faster than real time). The model card
  on huggingface.co lists the licence as Apache-2.0 (OpenAI's own repository says MIT); either allows this use.
- **True text.** MEAD ships no per-clip text, and the earlier studies used Whisper small.en transcripts as
  references. Here the script the actors read (142 TIMIT sentences) was rebuilt by hand from the transcripts of all
  six actors, and each clip was given the script sentence closest to its transcripts (`eval/voice_truth.py`). 3,923
  of 3,929 clips got one; 51 unclear ones were decided by hand (6 left out). "True" therefore means the sentence
  being read; an actor's own slip is not caught.
- **Arms.** (a) no training; (b) 20 recorded clips, today's recipe; (c) N voiced clips with Whisper's labels;
  (d) the same voiced clips first, then the 20 recorded clips alone, which is what
  `hush.adapt.adapt_models(first=...)` does; (e) c and d with true text; (f) c on only the clips Whisper is
  fairly sure of.

Two things found on the way, which also bear on the earlier MEAD studies:

1. **The frozen references are not clean.** Against the rebuilt script, the frozen test references of M009, W036 and
   W038 have 19%, 11% and 10% of their words wrong (for example HE ATE FOUR AIRSTRIKES for "he ate four extra eggs").
   Scoring against them or against the true text moves the average WER by under half a point (53.2% vs 53.5% for no
   training), but single speakers move by up to 3 points (M007: 44.2% vs 40.9%).
2. **The frozen pool is not text-disjoint from the test clips.** Because the earlier split grouped sentences by
   noisy transcripts, 17 to 24 of each test speaker's 150 pool clips say a test sentence, and 2 to 4 of the 50 test
   clips repeat a sentence of the 20 recorded clips. In this study the voiced clips are disjoint from the test
   sentences by construction (decided on the true text); the 20 recorded clips are kept as they were, so the
   results are also given on the 46 to 50 test clips per speaker whose sentence is in no training clip.

## How wrong are Whisper's labels?

Not "a few percent" on this data. Words wrong against the true text, contractions spelled out on both sides:

| Speaker | all clips | exact sentences | the 150 voiced clips | kept by the filter of arm f (of 150), WER | base.en → small.en, clips that have both |
|---|---|---|---|---|---|
| M007 (tune) | 15.1% | 39% | 13.1% | 141 clips, 11.7% | 15.1 → 8.9% |
| W040 (tune) | 21.7% | 27% | 21.3% | 133 clips, 18.8% | 21.9 → 12.7% |
| M005 (tune) | 13.6% | 39% | 16.3% | 135 clips, 14.8% | 13.7 → 9.5% |
| M009 | 35.5% | 12% | 29.6% | 121 clips, 23.2% | 35.2 → 19.6% |
| W036 | 15.4% | 35% | 16.3% | 139 clips, 14.3% | 16.1 → 10.6% |
| W038 | 19.8% | 27% | 19.3% | 133 clips, 15.3% | 18.6 → 12.8% |
| mean | 20.2% | 30% | 19.3% | 134 clips, 16.4% | 20.1 → 12.4% |

MEAD is hard for a speech recognizer: acted emotions (shouting, whispering, sobbing), several non-native
speakers, and odd sentences with no context. M009 is the extreme: a third of the words are wrong. The larger
small.en model (transcripts left from the earlier study, on the clips that have one) makes about 40% fewer errors
on the same clips. A homophone counts as an error here (TALE / TAIL) although the lips cannot tell the two apart;
the most frequent confusions are of that harmless kind or near it (WOULD / WILL, SUPERIORS / SUPERIOR, PLACED /
PLACE). Whisper's own confidence (average token log-probability) does order the clips: the filter of arm f (confidence at
least -0.6, at least 3 words, no digits) drops 6 to 19% of the 150 clips and 1.5 to 6 points of label error; a
stricter -0.4 drops 15 to 46% of the clips and leaves 10 to 17% label error.

## Results

Main model alone, beam 10, true-text scoring, all 50 test clips per speaker.

**Test speakers** (M009, W036, W038; not used for any choice):

| Arm | M009 | W036 | W038 | mean | vs no training | vs today's recipe (b) |
|---|---|---|---|---|---|---|
| a: no training | 68.3% | 56.8% | 51.7% | 58.9% | | |
| b: 20 recorded, true text | 64.0% | 42.4% | 41.9% | 49.4% | -9.5 [-13.2, -5.8] | |
| c: 150 voiced, Whisper's text | 57.2% | 41.2% | 37.8% | 45.4% | -13.5 [-17.6, -9.7] | **-4.0 [-7.5, -0.8]** |
| d: 150 voiced, then the 20 recorded | 60.4% | 39.7% | 33.8% | 44.6% | -14.3 [-18.4, -10.3] | **-4.8 [-7.9, -1.9]** |
| e: as c, true text | 54.5% | 37.7% | 34.0% | 42.1% | -16.8 [-21.7, -12.5] | -7.4 [-11.3, -3.7] |
| e: as d, true text | 58.9% | 38.1% | 32.6% | 43.2% | -15.7 [-20.2, -11.4] | -6.2 [-9.8, -2.7] |

Per speaker against today's recipe: c is -6.8 [-12.9, -1.1], -1.1 [-6.1, +3.9], -4.1 [-10.6, +1.4]; d is
-3.6 [-9.0, +1.5], -2.7 [-6.8, +0.9], -8.1 [-13.9, -2.8]. Each is better on three of three, and one speaker alone
rarely secures it. d against c: -0.8 [-3.4, +1.7] (M009 +3.2 worse, the other two better): no secured difference.

**Tune speakers:**

| Arm | M007 | W040 | M005 | mean | vs no training | vs today's recipe (b) |
|---|---|---|---|---|---|---|
| a: no training | 40.9% | 58.3% | 40.5% | 46.6% | | |
| b: 20 recorded, true text | 37.4% | 49.0% | 35.8% | 40.7% | -5.8 [-9.1, -2.6] | |
| c: 150 voiced, Whisper's text | 33.5% | 47.3% | 31.8% | 37.5% | -9.0 [-12.2, -5.9] | -3.2 [-6.2, -0.3] |
| d: 150 voiced, then the 20 recorded | 32.8% | 51.3% | 30.7% | 38.3% | -8.3 [-11.7, -4.9] | -2.5 [-5.3, +0.5] |

On W040 the second stage made things worse (+4.0 [-0.5, +8.8] against c). All six speakers together: b 45.1%, c
41.5% (-3.6 [-5.8, -1.5] against b, six of six better), d 41.5% (-3.6 [-5.7, -1.6], five of six); d against c
0.0 [-1.7, +1.6].

**How many voiced clips** (tune speakers M007 and W040):

| Voiced clips | c: M007 | c: W040 | c: mean, vs b | d: M007 | d: W040 | d: mean, vs b |
|---|---|---|---|---|---|---|
| 50 | 39.8% | 48.5% | 44.1%, +1.0 [-2.3, +4.2] | 38.0% | 48.5% | 43.3%, +0.1 [-3.3, +3.4] |
| 150 | 33.5% | 47.3% | 40.4%, -2.8 [-7.0, +1.0] | 32.8% | 51.3% | 42.1%, -1.1 [-4.8, +2.4] |
| 300 | 34.1% | not run | | 34.6% | not run | |

(b on these two speakers: 43.2%.) 150 against 50: -3.7 [-7.9, 0.0]. 300 against 150 on M007: +0.7 [-3.5, +5.1].
150 was the planned number (the size of the earlier study's pool), fixed before any test speaker was run; the
curve was run alongside and gave no reason to change it. With two tune speakers none of these steps is secured.

**Label noise (arm e)**: the same 150 clips with true text instead of Whisper's.

Test speakers, main model. One stage: 42.1% with true text against 45.4% with Whisper's, -3.3 [-6.2, -0.6], better
on three of three. Two stages: 43.2% against 44.6%, -1.4 [-3.9, +1.2]. So the label errors cost about a quarter of
what the voiced clips give (3.3 of 13.5 points), and the second stage on true text takes back part of it. M009,
with 30% of label words wrong, still gains 11 points from Whisper-labelled clips and loses 2.8 [-1.3, +7.2] to the
noise. Not run on the tune speakers.

**Filtering by Whisper's confidence (arm f).**

M009 only, the speaker with the worst labels. Keeping the 121 of 150 clips with confidence at least -0.6 lowers the
label error from 30% to 23% and makes the result **worse**: 60.6% against 57.2% for all 150 clips, +3.4
[+0.6, +6.4]. Against today's recipe the filtered set is -3.4 [-8.7, +1.5]. At the same recording effort, 29 fewer
clips cost more than their cleaner labels gave back. One speaker, so not a general result, but there is no
evidence for filtering hard, and the app only drops clips below -1.0. Not run on the other speakers.

**Both models, the app's decoding.**

Test speakers; both models trained the same way, decoding as the app does.

| Arm | M009 | W036 | W038 | mean | vs no training | vs today's recipe (b) |
|---|---|---|---|---|---|---|
| a: no training | 62.3% | 49.0% | 45.2% | 52.2% | | |
| b: 20 recorded, true text | 56.8% | 38.6% | 36.3% | 43.9% | -8.3 [-11.7, -5.1] | |
| c: 150 voiced, Whisper's text | 57.7% | 35.0% | 31.5% | 41.4% | -10.8 [-14.5, -7.0] | -2.5 [-5.9, +1.1] |
| d: 150 voiced, then the 20 recorded | 53.4% | 32.6% | 32.0% | 39.3% | -12.9 [-16.6, -9.3] | **-4.6 [-7.6, -1.5]** |

d against c: -2.1 [-4.9, +0.6]. With both models the voiced clips alone no longer secure a gain over today's recipe
(M009: +0.9); two stages do. Arm e and the tune speakers were not run with both models.

**Text-disjoint test clips and the frozen references.**

Test speakers, only the 139 test clips whose sentence is in no training clip of any arm:

| | no training | b | c | d | c vs b | d vs b |
|---|---|---|---|---|---|---|
| main model | 56.8% | 47.4% | 43.0% | 42.9% | -4.4 [-7.9, -1.0] | -4.5 [-7.6, -1.6] |
| both models | 49.8% | 41.9% | 39.8% | 37.6% | -2.1 [-5.7, +1.3] | -4.3 [-7.6, -1.1] |

Scored against the earlier frozen references instead (main model, all 150 clips): 58.3%, 49.4%, 45.4%, 44.6%;
c vs b -3.9 [-7.5, -0.6], d vs b -4.8 [-7.9, -1.9]. Neither change moves a conclusion.

## Cost

On this machine (4 CPU cores, no GPU, shared with other jobs), one model, 5 passes, 4 threads:

| Clips | minutes | peak memory |
|---|---|---|
| 20 (today's recipe, or the second stage) | 2.2 (1.7 to 2.8, 23 runs) | 3.8 GB |
| 50 | 5.7 (2 runs) | 4.0 GB |
| 150 | 15.4 (13.0 to 19.2, 12 runs) | 4.3 GB |
| 300 | 42 (1 run, while memory was short) | 3.7 GB |

About 0.014 s per video frame per pass, so time grows with the seconds of video. The app trains both models: two
stages on 150 voiced + 20 recorded clips is about 35 minutes here, against 4.5 minutes for today's 20 clips.
Whisper adds about 0.8 s per sentence while recording (2 minutes for 150 clips).

M4: not measured. `docs/research/plan.md` assumes about 12 times this CPU on the M4's GPU, which would make it
about 3 minutes; on the M4's CPU alone a guess is 2 to 3 times faster than here, 12 to 18 minutes. Either way
it is a "start it and get a coffee" step, not an interactive one, and it should be timed on the Mac.

## Limits

- **This measures the speaker and camera half of the gap, not the silent half.** MEAD test clips are voiced, like
  the training clips. The result says voiced clips with heard text teach the model a face, a camera and a way of
  speaking. Whether that carries over to silent mouthing is not measured here and is the open risk of H1 (voiced
  fine-tuning may pull the front end toward voiced lip movement). The app therefore keeps the recorded silent
  sentences as the last training stage and lets the silent held-out check decide as soon as it can run.
- **Few different sentences.** The actors read a script of 142 sentences; after removing the test sentences about
  95 are left, so 150 voiced clips hold 61 to 84 different sentences and 300 clips only 83 to 92. A user who talks
  freely says 300 different sentences. The flat step from 150 to 300 is at least partly this, and the gain from
  real voiced clips may be larger or keep growing; it cannot be told from this data.
- **The second stage is not a fair test of two stages here.** In the app the second stage is silent and the first
  voiced; here both are voiced clips of the same kind, so the second stage can only add 20 more clips.
- **Whisper on MEAD is not Whisper on a user at a desk.** Label errors of 13 to 30% come from acted emotion and
  accents. A user speaking normally into a laptop microphone should be heard better, but room noise and distance
  work the other way. Not measured.
- **50 test clips per speaker.** Single-speaker intervals are 10 points wide; only the pooled rows carry weight.
- Passes and learning rate were left at the app's
  defaults (a higher learning rate, more passes and held-out epoch picking were each measured before and did not
  win: README, "Personalization works").

## What was built

`python -m hush.train --voice` (`hush/voice.py`, tests in `tests/test_voice.py`): opt-in voice training.

- The user talks aloud, one sentence at a time. Takes are cut by lip movement exactly as in hands-free training.
  The sound of the take's time span is cut from an in-memory buffer (the last two minutes of microphone sound),
  transcribed by Whisper base.en on the CPU, and dropped. What is kept in `~/.hush/voice` is the mouth crops and the
  text, as for any training clip. No sound is ever written to disk.
- The window shows what was heard. `r` drops the last clip; `--voice --list` and `--voice --drop NAME` do the same
  later; `--voice --forget` deletes all voice clips and the opt-in.
- A clip is not kept when Whisper's confidence is under -1.0 (near-garbage only: 0 to 6 of 150 MEAD clips, most
  of their words wrong; the stricter -0.6 of arm f lost), the text has under 3 words, has digits or symbols
  other than 0 to 12 standing alone (written unlike they are said), the take is longer than 10 s, nothing was said
  aloud, or the number of words does not fit the length of the take (under 0.8 or over 6 words a second).
- Training (`python -m hush.adapt`, the `t` key): the newest 300 voice clips are the first stage, the recorded
  clips alone the second (`adapt_models(first=...)`). With 60+ recorded clips the usual before/after check on
  held-out recorded (silent) clips decides. With fewer, the check runs on voice clips that were set aside (1 in 10,
  at least 6): it shows that voiced sentences are read better and cannot show the effect on silent mouthing; the
  report says so. With under 10 recorded clips, 50 voice clips are enough to train on.
- `--voice --video FILE` does the same from a video of yourself talking (its sound is read in memory with
  ffmpeg). This is also how the pipeline was tested end to end here: three MEAD clips joined with pauses came out
  as three clips with their text, and the folder held only `.npy`, `.txt` and the opt-in note.
- New optional dependencies: `sounddevice` (microphone; needs the PortAudio library) and `transformers` (already
  optional for the language-model re-ranking). Neither is needed unless `--voice` is used.

Not done, and worth knowing:

- **The microphone path has not run on real hardware.** This machine has no sound device (PortAudio is missing), so
  `Microphone` is covered by a unit test of its buffer and by the video-file path, not by a live recording. The
  alignment of camera time and microphone time (both `time.monotonic`, 0.35 s of padding on each side) needs a
  check on a Mac.
- Voice mode works in the OpenCV preview window (`python -m hush.train --voice`), not in the app window (`hush.ui`).
- When voice clips and clips kept from normal use both exist, both go into the first stage together. That mix
  was not measured.
- The session reaches into the app (`app._crops` is wrapped to learn each take's time span) so that `hush/app.py`,
  which another change was editing, stayed untouched. A cleaner hook is to pass the take's times to `on_clip`.
- Long takes are dropped, not split. Reading a text aloud without pausing 1.3 s between sentences gives takes over
  10 s, and those teach nothing. Cutting them at Whisper's word times is the obvious next step.

## What did not work or was not worth it

- **"A few percent" label error did not hold** on MEAD with base.en: 13 to 30% on the training clips (14 to 36% over
  all clips). It worked anyway, at a cost of about 3 points.
- **50 voiced clips do not beat 20 recorded ones** (+1.0 [-2.3, +4.2] on two tune speakers). Under about a hundred
  voiced sentences the feature is not worth the user's time compared with reading 20 prompts.
- **300 clips were no better than 150** (one tune speaker, sentences repeated).
- **The second stage is not a secured gain over voiced clips alone** (all six speakers, main model: 0.0
  [-1.7, +1.6]; worse on W040 and M009). It is kept because it is the stage that sees silent clips in real use.
- **Voiced clips alone, with both models voting, do not secure a gain over today's recipe** (-2.5 [-5.9, +1.1]).
- **Filtering by Whisper's confidence made it worse** on the one speaker tried (M009, +3.4 [+0.6, +6.4]).
- Not run, for lack of machine time (the machine was shared, and every training waited for a lock): other numbers of
  passes or learning rates for the voiced stage; small.en labels as a training arm; arm e on the tune speakers;
  300 clips on more than one speaker; the tune speakers with both models.

## Open

- The actual question of H1: voiced clips first, then silent clips, tested on silent clips of the same person
  (plan H1 arms A to C). The app now collects exactly the data that test needs.
- A larger recognizer. small.en makes 40% fewer label errors on MEAD; whether that matters depends on how much of
  the label-noise cost above is real, and it costs 970 MB instead of 290 MB.
- More than 150 clips with as many different sentences, which MEAD cannot give.
