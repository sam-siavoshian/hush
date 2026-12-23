# Round 6: the same answer in less time

Machine for every number here: 4 cores of a shared cloud Xeon (AMX and AVX-512, 2.1 GHz). Nobody has run this on a Mac. The host
is shared, so one run can be 10-40% off; every before/after pair took turns on the same clips.

## Where the time goes (question 1)

The old code, two models, beam 20, 8-bit decoders as the app picks on this machine (`eval/r6_speed_profile.py`; search timings
with espnet's beam search, then with `hush/beam.py`):

| | 1.6 s of video | 3.0 s | 10.5 s |
|---|---|---|---|
| Encoder front-ends (mostly done while recording, `hush/stream.py`) | 0.23 s | 0.51 s | 1.84 s |
| Conformer layers | 0.25 s | 0.42 s | 1.04 s |
| Attention decoders | 0.54 -> 0.29 s | 0.55 -> 0.20 s | 4.79 -> 1.12 s |
| Language model | 0.38 -> 0.19 s | 0.34 -> 0.13 s | 2.12 -> 0.72 s |
| CTC prefix scores | 0.09 -> 0.01 s | 0.15 -> 0.01 s | 1.72 -> 0.13 s |
| Rest of the search (Python) | 0.07 -> 0.03 s | 0.07 -> 0.03 s | 0.29 -> 0.10 s |

(First version of `hush/beam.py`; the current one is another 10% faster.) Face landmarks take 14 ms a frame and crops 0.3 ms, both while
recording. In 32-bit the 10.5 s take needed 11.3 s of search; that is 2-3 times what a user will wait for.
