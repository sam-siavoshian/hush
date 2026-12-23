# Why does Hush read webcams so much worse than studio video?

Open benchmark, dev part only (never report or sealed). NASA studio and field clips: **14%** of words wrong (86 clips, 24 speakers). Desk webcams (face 200 pixels or
wider, 20 or more new pictures a second): **55%** (135 clips, 30 speakers), all from talks of the online FOSDEM 2021. Both lip models, beam 20, language-model weight
0.3, 8-bit with one thread per process unless said otherwise. Changes carry 95% intervals over speakers.

## Short answer

- **What the app's users can meet costs far less than the benchmark's webcam gap.** Damage a camera itself does took the same speakers from 14% to 19% in the light of a lit office, 22% in an
  evening room, 26% in a dim one and 32% with only the screen for light. So the benchmark's 55% probably paints too dark a picture of the app: its clips are published
  recordings of calls. It is not proven, because part of the gap has no known cause and could lie in the people, who would bring it to the app.
- **Low bitrate and low light hurt; softness does not.** Both destroy small lip movements while single pictures still look fine. A very low-bitrate call published again costs 23 points, with
  darkness 33. Strong blur costs 4.
- **Not the cause:** harder sentences, accent, frozen pictures. Lips that move less explain a small part at most.
- **How much of the 41 points is picture damage is not known**, because we could not measure how damaged the real webcam clips are. The means are there: known damage can produce 23 to 33 points.
- **Training on 86 damaged studio clips did not help; 4.3 hours of real webcam video did** (-2.9 points, another branch). Collect real webcam video rather than imitate it.

## Method

The NASA clips are the same people saying the same words in every condition, so a change is caused by the picture alone. The full 720p picture is damaged before face tracking (`eval/r6_webcam_degrade.py`):
first scaled so that the face is as wide as on a webcam (240 pixels), then the steps in the order named. The other explanations are tested by comparing the two groups at equal values of a
measured quantity: odds of a wrong word on a webcam against NASA, which are 6.2 times (3.4 to 10.1) with nothing held equal.

## What a call and a second publication do

This is what the benchmark's webcam clips went through, not what the app sees: Hush reads the user's camera directly.

| Damage | Words wrong | Change |
|---|---|---|
| None / only scaled | 14.1% / 14.5% | +0.4 (-1.1 to +1.6) |
| VP8 at 344 kbit/s, 720 lines | 17.2% | +3.1 (+1.0 to +6.3) |
| VP8 at 277 kbit/s, 720 lines | 19.6% | +5.5 (+3.0 to +8.4) |
| VP8 at 308 kbit/s, 360 lines, then H.264 at 0.9 Mbit/s | 16.6% | +2.5 (+0.2 to +5.4) |
| VP8 at 105 kbit/s, 240 lines | 21.6% | +7.5 (+5.2 to +11.6) |
| VP8 at 65 kbit/s, 180 lines, then H.264 at 0.6 Mbit/s | 37.3% | **+23.2 (+17.5 to +32.4)** |

FOSDEM's own files are H.264 at 0.5 to 2 Mbit/s (12 files looked at). What the calls behind them had is not known.

## What a camera does

No call, no low bitrate. In the order of a real camera: long exposure, light and sensor noise, the camera's own noise removal.

| Light (rough guess) and camera | Words wrong | Change |
|---|---|---|
| Long exposure alone | 15.0% | +0.9 (-1.0 to +3.2) |
| A quarter of the pictures lost, good light | 17.6% | +3.5 (+1.1 to +5.7) |
| Lit office, half exposure, noise removal | 19.0% | **+4.9 (+1.5 to +9.2)** |
| Evening room, long exposure, noise removal | 22.4% | **+8.2 (+5.1 to +11.4)** |
| The same without noise removal | 23.0% | +8.9 (+5.8 to +12.3) |
| Dim room, long exposure, noise removal | 25.8% | **+11.6 (+7.6 to +15.6)** |
| The same, and a quarter of the pictures lost | 29.8% | +15.7 (+12.0 to +19.8) |
| Only the screen for light, long exposure, noise removal | 31.6% | **+17.5 (+10.5 to +24.4)** |
| The darkest level, raw sensor noise, short exposure, no noise removal | 55.1% | +41.0 (+23.7 to +55.2); no face found in 13 of 86 clips |

Light is what a user can change, and it matters more here than anything else about the camera. The noise left after our noise removal is larger than on the real webcam clips, so a camera with better processing may lose
less, or smear more; both are possible.

## Call and camera together

| Damage | Words wrong | Change |
|---|---|---|
| Evening light, long exposure, 10% of pictures lost, 360-line call, published again | 25.2% | +11.1 (+7.0 to +16.3) |
| Darker, 240-line call at 164 kbit/s, published again | 47.2% | +33.1 (+22.5 to +43.3) |
| The same with a 0.2 s freeze every second | 61.0% | +46.8 (+34.6 to +58.8) |

(In these three the noise came before the long exposure, which averages part of it away; in "What a camera does" the order is right.)

## What does not explain the gap

| Explanation | Evidence |
|---|---|
| Harder sentences | Bits per word from an independent language model: 7.6 (NASA) and 7.7. At equal text the odds stay at 6.4 times |
| Soft pictures | Blur that leaves *less* detail than webcams have (14.1 against 15.3): +3.6 points (+1.1 to +6.8). The sharpness score is a poor measure of what hurts |
| Pictures repeated or frozen | 17% of pictures on webcams, 15% on NASA clips; no link to errors among webcams. (The usual count of new pictures misses repeats that were encoded again; this one compares with the clip's own motion) |
| Accent | Webcam speakers sound less like standard English to Whisper, but the third that sounds least standard is read no worse (52%) than the most standard (56%) |
| Lips that move less | They do (2.3 against 3.1 on our scale), and less movement means more errors in both groups, but at equal movement the odds stay at 6.0 times |
| All of these measured things together | Odds still 4.2 times (2.3 to 7.7) |

## Can training on damaged pictures fix it?

Pilot (`eval/r6_webcam_train.py`): the recipe of `hush/adapt.py` on both models, the 86 NASA clips three times each, read on the 135 webcam clips in 32-bit.

| Trained on | Webcams | Against no training | CREMA-D |
|---|---|---|---|
| Nothing | 53.9% | | 8.4% |
| NASA clips as they are | 60.4% | +6.5 (+2.5 to +10.1) | 8.2% |
| NASA clips with call and camera damage | 57.2% | +3.3 (-0.1 to +6.3) | 8.4% |

Damaged clips did less harm than clean ones (-3.2, -6.4 to +0.3), but neither helped. On branch `r6/opentrain`, 4.3 hours of real open webcam talks took 137 clips of 36 unseen talks from 55.3% to 52.5% (-2.9 points, -5.1 to -0.7; main model's
normalisation layers trained, both models voting, language-model weight 0.15; commit a6427ab, measured there). **Real webcam video teaches what our imitation did not.** Its training talks and its test talks are from FOSDEM 2021, like the benchmark's webcam clips, so
it may have learned that conference's recordings rather than webcams in general. Nor are the two a clean comparison: 4.3 hours against 6.5 minutes of video shown three times, other
speakers, other layers. The pilot shows that this small set does not do it, not that damaged pictures never help.

## Limits

- How much damage the real webcam clips carry is not known. A score learned from the damaged clips to read it off real ones failed on kinds of damage it had not seen, so it was thrown away. The table says what damage *can* do.
- One source of webcams (one conference, 2021) and one of studio video. "Webcam" and "FOSDEM" cannot be separated here.
- Everything was chosen while looking at dev: 21 kinds of damage, none tested on other clips. The light levels and the noise removal are guesses, no camera was measured.
- Everybody speaks aloud.

## Reproduce

```bash
python eval/openbench.py fetch --split dev          # from r6/openbench; then decode, and eval/r6_openbench_why.py for face and sharpness
python eval/r6_webcam_degrade.py make "size:240+vp8:100@240"; python eval/r6_webcam_degrade.py read "size:240+vp8:100@240"; python eval/r6_webcam_degrade.py table clean "size:240+vp8:100@240"
python eval/r6_webcam_text.py; python eval/r6_webcam_lips.py measure; python eval/r6_webcam_lips.py report; python eval/r6_webcam_accent.py
python eval/r6_webcam_train.py none; python eval/r6_webcam_train.py clean; python eval/r6_webcam_train.py degraded; python eval/r6_webcam_train.py table
```

Numbers: `eval/r6_webcam_results.log`. Models used for measuring only: Qwen2.5-0.5B (Apache 2.0), Whisper small (MIT).
