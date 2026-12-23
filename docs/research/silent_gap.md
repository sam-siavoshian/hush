# The silent-speech gap: what was tried, what held up (2026-12-20)

Lane: close the gap between silent mouthing and voiced speech without the user's labels. Code: `eval/silent_*.py`,
`hush/silent.py`; every number is in `eval/silent_results.log`. Main model alone. "CTC" = greedy CTC decoding
(fast, used for sweeps); "beam" = beam 10 + language model. Tuned on LRS3 split A (first 100 clips), reported on
split B. Differences are paired-bootstrap 95% intervals over sentences.

## Bottom line

1. **No pixel-level correction works, and all of them hurt voiced speech.** Magnifying lip motion (optical flow,
   Eulerian, landmark thin-plate-spline), scaling feature deviations, matching feature statistics to LRS3, and
   automatic amplitude normalisation all made recognition worse, on clean clips and on simulated reduced articulation.
2. **The model is brittle to any re-rendering of the frames.** Every spatial warp or temporal resampling costs about
   3-10 points regardless of direction; a slow-down followed by the exact inverse speed-up does not come back.
   So "attenuate, then magnify" simulations mostly measure warp damage, not articulation size.
3. **Naturally slow speech is not a problem**: the slowest quarter of LRS3 clips (1.8-2.6 words/s) has the lowest
   WER (23% vs 29-33%). Uniformly re-timing a clip is what hurts. Expect the study's speaking-rate sweep to not help.
4. **One thing gave a held-out gain: a paired silent-to-voiced feature map** ("paired fMLLR"): a ridge regression
   on front-end features, fitted in closed form on 15-60 sentences recorded both ways, no transcripts, no training,
   no latency. On simulated silent speech it recovers about a quarter to a third of the gap (table below). It has
   never seen real silent speech; `python -m hush.study` now measures it on the user's diagnostic pairs.
5. **Real paired silent/voiced video exists publicly** (SoniSpeech, TaL80) but could not be fetched from the sandbox.

## Numbers

Cost of each transform on normal voiced speech (LRS3 B, 200 clips, CTC; baseline 29.9%):

| Transform | WER | change |
|---|---|---|
| flow magnification x1.3, mouth-windowed | 36.1% | +6.2 [+3.9,+8.7] |
| Eulerian x1.5 | 33.2% | +3.3 [+1.4,+5.3] |
| feature deviation x1.5 | 33.1% | +3.3 [+1.8,+4.8] |
| 1.2x faster (nearest frame) | 35.5% | +5.6 [+3.1,+8.2] |
| 0.75x slower (nearest / motion-compensated) | 36.2% / 40.2% | +6.3 / +10.4 |

With beam + LM (B, 100 clips, baseline 23.9%): flow x1.3 29.1% (+5.3 [+1.3,+9.4]); 1.2x faster 33.6% (+9.7);
flow attenuation x0.5 36.7% (+12.8 [+7.5,+18.7]).

Simulated reduced articulation and attempted corrections (B, CTC): attenuation x0.5 38.5% (+8.6), x0.7 32.2% (+2.4).
On x0.5: + flow magnification x1.6 46.3%; + feature x1.5 40.5%; (split A) + Eulerian x2 46.6%, + the same-operator
inverse x2 36.9% (vs 38.5%), + automatic amplitude matching 45.9%. Nothing recovers.

A different, landmark-driven operator on MEAD (150 canonical test clips, frontal, 54.8% baseline): lips and jaw
x0.5 61.7%, x1.4 59.5%. Both directions hurt by a similar amount: again warp damage. Flow magnification x1.3 on
MEAD: 56.0% (+1.2 [-0.4,+2.8]), so on still, frontal video the cost is small, but there is no gain to pay for it.

Paired feature map, fitted on N pairs, tested on other clips (other speakers on LRS3; same 3 actors on MEAD):

| Data, simulation | fit / test | voiced | simulated silent | + linear map | change |
|---|---|---|---|---|---|
| LRS3 B, flow x0.5 + 0.8x speed, CTC | 30 / 170 | 31.0% | 45.5% | 41.8% | -3.8 [-6.3,-1.1], 61 better 38 worse |
| same, beam + LM | 30 / 70 | 26.5% | 48.2% | 41.4% | -6.8 [-12.2,-1.3], 22 better 8 worse |
| LRS3 B, mean offset only, CTC | 30 / 170 | 31.0% | 45.5% | 42.9% | -2.6 [-4.2,-1.0] |
| LRS3 A (tuning), 15 / 30 / 60 pairs | | | | | -3.7 / -4.7 / -7.8 |
| LRS3 B, DIS flow x0.7, CTC | 30 / 170 | 31.0% | 38.6% | 37.4% | -1.2 [-2.8,+0.3] |
| MEAD, landmark x0.5, CTC | 50 / 100 | 52.6% | 59.4% | 57.5% | -1.9 [-3.9,+0.1] |

Ridge strength 3 (relative to feature variance) was best on A (1: -3.8, 3: -4.7, 10: -2.7); temporal context did
not help. Caveat: the simulated change is partly warp damage, which a feature map can also learn to undo; only
real pairs can say what it does for silent speech.

Real articulation-effort data (Lombard Grid, CC BY 4.0, 12 speakers x 40 clips): Lombard speech has 12% larger
landmark lip displacement and 17% larger opening than plain, in 12/12 speakers; the label-free optical-flow
amplitude in `hush/silent.motion_stats` sees +14.5% in 12/12 and correlates r = 0.91 with tracked landmarks over
480 clips. Recognition is the same for both styles (64.0% vs 65.6%, Grid's artificial sentences), i.e. a real 14%
change in articulation size does not move the model.

30 fps to 25 fps (MEAD, real 30 fps): nearest frame 53.2%, motion-compensated 53.7%, cross-fade 54.3%. No
difference; the app's nearest-frame conversion is fine.

## Public silent-speech video (searched papers, Hugging Face, GitHub, Zenodo)

| Corpus | What | Licence | Status here |
|---|---|---|---|
| SoniSpeech (arXiv 2608.00803) | 1 speaker, 9,000 open-vocabulary English sentences each voiced AND silent, laptop camera 1080p 30 fps | CC BY-NC 4.0 | doi.org/10.7298/xjjr-9m85, 9 x 8 GB zips; download is behind a browser CAPTCHA, not fetched |
| TaL80 (arXiv 2011.09804) | 81 speakers, 1,374 sentence pairs aloud/silent, helmet lip camera 60 fps grey | CC BY-NC 4.0 | rsync only (port blocked here), not fetched |
| AV Digits (Petridis 2018) | 53 speakers, digits + 10 phrases, normal/whisper/silent | "public" | host ibug-avs.eu returns 404 |
| SSR7000, Silent Speech Challenge | 1 speaker each, ultrasound + lip images | CC BY-NC | no download link found / closed vocabulary |
| LipLearner, MELDER | phone camera, commands / phrases | - | data not released |
| Lombard Grid | 54 speakers plain vs Lombard (not silent) | CC BY 4.0 | downloaded and used |

SoniSpeech is the missing benchmark: same setting as Hush (laptop webcam, open vocabulary, paired modes), one
zip is enough. `eval/silent_real.py` turns it (or TaL) into the same evaluation once a person has downloaded it.
Published silent-vs-voiced gaps with voiced-trained models: about 2x WER (Kashiwagi 11.6 -> 22.6%; TaL 39 -> 78%
with ultrasound + video; SoniSpeech's echo sensor 16.9 -> 78.4%).

## What `python -m hush.study` prints now (diagnostic session)

- words per second aloud and silent, against the model's training speech (3.3 words/s);
- silent/aloud ratio of mouth movement size and per-frame speed (label-free, per sentence pair);
- silent WER after: movement scaled to the person's own aloud size, x1.4, x0.7; and the paired feature map
  (mean offset, and linear), 5-fold cross-validated over the pairs.

## What a paper could claim from this

- A negative result with a mechanism: test-time motion magnification and rate normalisation do not close the
  gap for a voiced-trained VSR model, because the model is brittle to re-rendered frames and insensitive to real
  changes in articulation size (Lombard) and natural rate.
- A method to test on real data: transcript-free paired mode calibration in feature space from a few
  aloud/silent sentence pairs; simulation says a quarter to a third of the gap, real data pending.
- A validated label-free articulation-size measure (r = 0.91 with landmarks) to characterise how each person's
  silent mouthing differs.

## Measured on real silent speech (SoniSpeech, 2026-12-23)

One person said the same 100 sentences (1471 words) aloud and silently in front of a camera (sessions eval 013 and
train 115). Read with the original two models, beam 20, no personal training, by `eval/sonispeech.py` on a Mac.

| | words wrong (95% interval over sentences) | sentences perfect | best of 10 guesses |
|---|---|---|---|
| aloud | 35.4% (30.3 to 40.9) | 9% | 27.5% |
| silent | 70.4% (64.4 to 76.4) | 3% | 62.5% |
| silent minus aloud, same sentences | +34.9 points (+28.3 to +41.6) | | |

The pace was almost the same (2.6 and 2.7 words a second) and the face was found in every frame, so neither explains the
gap. Typical failures in silence are loops ("et cetera et cetera") and fluent sentences that were never said. This is one
speaker: it shows that the gap can be this large, not how large it is for other people. Next: how much of it does training
on that person's silent clips close, against as many clips spoken aloud? (`eval/sonispeech.py ZIP --prepare` cuts them.)
SoniSpeech is CC BY-NC 4.0, for research only: nothing trained on it ships.
