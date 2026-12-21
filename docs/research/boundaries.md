# Where a take is cut

Does Hush lose words because a clip starts or ends in the wrong place, rather than because the model misreads them? All numbers are with the app's recognizer: two models, beam 20, 8-bit.

Sources:
- Scripts: `eval/bound_*.py`.
- Full output: `eval/bound_results.log`.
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

## Reading time

Each extra 0.04 s of video adds about 25 ms of reading time on the test machine, about 1% of a sentence.

The replay check (`eval/bound_check.py`) confirms the app records exactly the frames these experiments assume (39 of 39 takes).

## Not tested

- How real people time the key. The habits above are a model of it.
- Silent mouthing, where the lips may lead and lag the words differently. The user's own recordings will tell.
