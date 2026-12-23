# Fixed before anyone looks at report: pooling the language-model weight test (0.15 against 0.3)

Written 2026-12-23 08:30 UTC. Three independent sets, both models, 32-bit, beam 20: MEAD (6 speakers, coordinator), r6/speed's 38 later dev clips
without the two speakers who are also in its tuning clips (8 speakers: spk057 66 words 49 -> 47 errors, spk047 114 16 -> 14, spk048 53 8 -> 8, spk049 7 1 -> 1,
spk016 25 6 -> 4, spk017 25 8 -> 10, spk033 51 27 -> 23, spk028 48 7 -> 4), and report (corrected list).
Statistic: the mean of the three sets' changes in WER, each set counted once; 95% interval from resampling speakers within each set
(10,000 times). MEAD rows are the per-speaker changes in points with about 380 words each. If a clip of the 38 is removed by the correction,
r6/speed recomputes its row. Not in the pool, because already seen: the 146 dev clips of later speakers (8-bit: -2.6, -5.0 to +0.3), and the first 92 clips.
Rule for the app's default (coordinator): report alone must go down, and the pooled interval must lie below zero.

Added 2026-12-23 11:08 UTC, before the result for 0.15 exists: r6/corrector has meanwhile looked at weight 0 on report (39.15 against 42.79, -3.64, -6.32 to -1.23).
The value 0.15 and the pooling above were fixed earlier and stay as they are. The report row of this test is therefore a second look at the same
question; a choice between 0 and 0.15 made from report would be tuning and needs fresh data (sealed, or new speakers).
