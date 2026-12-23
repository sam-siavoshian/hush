# Every look at the report part

| Date (UTC) | Method | Commit | Result |
|---|---|---|---|
| 2026-12-23 09:40 | Baselines: main model, second model, both (app defaults, 8-bit, beam 20) | ac80f51 | 44.5 / 43.2 / 42.8% (both: studio 9.3%, webcam 61.8%); both against main -1.7 (-3.8 to +0.5) |
| 2026-12-23 09:51 | Baseline: both models with `--context`, true text before | df4c299 | 41.6%; against both -1.2 (-2.3 to -0.2), webcam -1.7 (-3.4 to -0.5), studio -0.2 (-1.6 to +1.4) |
