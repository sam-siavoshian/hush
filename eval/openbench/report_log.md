# Every look at the report part

| Date (UTC) | Method | Commit | Result |
|---|---|---|---|
| 2026-12-23 09:40 | Baselines: main model, second model, both (app defaults, 8-bit, beam 20) | ac80f51 | 44.5 / 43.2 / 42.8% (both: studio 9.3%, webcam 61.8%); both against main -1.7 (-3.8 to +0.5) |
| 2026-12-23 09:51 | Baseline: both models with `--context`, true text before | df4c299 | 41.6%; against both -1.2 (-2.3 to -0.2), webcam -1.7 (-3.4 to -0.5), studio -0.2 (-1.6 to +1.4) |
| 2026-12-23 | r6/corrector: trained T5 corrector (10-best, word slots, rewrites) | 9cf0b9e | 41.92 against 42.79, -0.87 (-1.93 to +0.04) |
| 2026-12-23 | r6/corrector: language-model weight 0 in the beam search | 9cf0b9e | 39.15 against 42.79, -3.64 (-6.32 to -1.23). First look at the weight question; choosing between 0 and 0.15 on report would be tuning |
| 2026-12-23 11:34 | Language-model weight 0.15 against 0.3, both models, 32-bit (value fixed by r6/speed, pooling fixed before; second look at the weight question) | d7aeb23 | 40.4 against 42.6, -2.2 (-3.6 to -0.8); webcam -3.4 (-5.2 to -1.4), studio 0.0 (-0.8 to +0.7). Pooled with MEAD and 38 dev clips: -2.17 (-3.27 to -1.09) |
| 2026-12-23 14:00 | No new look: 4 clips left the list (names in the spoken text, report now 185 clips). Recomputed from stored runs | correction 2 | baselines 44.6 / 43.5 / 43.0%, with context 41.8%; weight 0.15: 42.7 to 40.6, -2.1 (-3.6 to -0.7), pooled -2.16 (-3.27 to -1.08) |
| 2026-12-23 (announced before the reading) | r6/flare: FLARE Large, lips only, voting beside the main model (PRIMARY, counts) and beside both models (comparison), weight 0.15, 32-bit, fixed since 8a30efe; expectation about -4 in docs/research/r6_flare.md | 7ec7775 | result in the next line |
| 2026-12-23 19:00 | r6/flare: the announced look at FLARE, read once each | 7ec7775 | today's Hush 40.6; PRIMARY 35.7, -4.9 (-8.6 to -1.7), webcam -6.1 (-12.0 to -1.4), studio -2.8 (-5.3 to -0.7); both models + FLARE 34.2, -6.4 (-10.5 to -3.1). Looks for FLARE are used up |
| 2026-12-24 (announced before the reading) | r6/opentrain: weights c25 (sha256 3b6cd808..., fixed since 5883d0f) against the untrained pair, both vote, weight 0.15, 32-bit. Rule as on dev: webcam interval over speakers below zero, studio not more than 1.0 point worse | 92b36b6 | result in the next line |
| 2026-12-24 06:00 | r6/opentrain: the announced look at c25, read once each | dff0945 | untrained pair 40.6 (966 of 2,379 wrong); c25 35.0 (833), -5.6 (-9.2 to -2.5); webcam 58.2 to 49.5, -8.7 (-14.1 to -4.3); studio 9.8 to 9.7, -0.1 (-0.7 to +0.5). Passes |
