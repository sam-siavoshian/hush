# Every look at the report part

| Date (UTC) | Method | Commit | Result |
|---|---|---|---|
| 2026-12-23 09:40 | Baselines: main model, second model, both (app defaults, 8-bit, beam 20) | ac80f51 | 44.5 / 43.2 / 42.8% (both: studio 9.3%, webcam 61.8%); both against main -1.7 (-3.8 to +0.5) |
| 2026-12-23 09:51 | Baseline: both models with `--context`, true text before | df4c299 | 41.6%; against both -1.2 (-2.3 to -0.2), webcam -1.7 (-3.4 to -0.5), studio -0.2 (-1.6 to +1.4) |
| 2026-12-23 | r6/corrector: trained T5 corrector (10-best, word slots, rewrites) | 9cf0b9e | 41.92 against 42.79, -0.87 (-1.93 to +0.04) |
| 2026-12-23 | r6/corrector: language-model weight 0 in the beam search | 9cf0b9e | 39.15 against 42.79, -3.64 (-6.32 to -1.23). First look at the weight question; choosing between 0 and 0.15 on report would be tuning |
