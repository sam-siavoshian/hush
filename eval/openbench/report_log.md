# Every look at the report part

| Date (UTC) | Method | Commit | Result |
|---|---|---|---|
| 2026-12-23 09:40 | Baselines: main model, second model, both (app defaults, 8-bit, beam 20) | ac80f51 | 44.5 / 43.2 / 42.8% (both: studio 9.3%, webcam 61.8%); both against main -1.7 (-3.8 to +0.5) |
| 2026-12-23 09:51 | Baseline: both models with `--context`, true text before | df4c299 | 41.6%; against both -1.2 (-2.3 to -0.2), webcam -1.7 (-3.4 to -0.5), studio -0.2 (-1.6 to +1.4) |
| 2026-12-23 | r6/corrector: trained T5 corrector (10-best, word slots, rewrites) | 9cf0b9e | 41.92 against 42.79, -0.87 (-1.93 to +0.04) |
| 2026-12-23 | r6/corrector: language-model weight 0 in the beam search | 9cf0b9e | 39.15 against 42.79, -3.64 (-6.32 to -1.23). First look at the weight question; choosing between 0 and 0.15 on report would be tuning |
| 2026-12-23 11:34 | Language-model weight 0.15 against 0.3, both models, 32-bit (value fixed by r6/speed, pooling fixed before; second look at the weight question) | d7aeb23 | 40.4 against 42.6, -2.2 (-3.6 to -0.8); webcam -3.4 (-5.2 to -1.4), studio 0.0 (-0.8 to +0.7). Pooled with MEAD and 38 dev clips: -2.17 (-3.27 to -1.09) |
| 2026-12-23 14:00 | No new look: 4 clips left the list (names in the spoken text, report now 185 clips). Recomputed from stored runs | correction 2 | baselines 44.6 / 43.5 / 43.0%, with context 41.8%; weight 0.15: 42.7 to 40.6, -2.1 (-3.6 to -0.7), pooled -2.16 (-3.27 to -1.08) |
