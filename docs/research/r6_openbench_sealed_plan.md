# The sealed part: one sitting, planned before it is opened

222 sentences, 43 speakers, sha256 51da5a993844f908c604bf283feb9ec7fbfed69874143f08a06cb424f682da50. Until 2026-12-23 11:10 UTC no model output on it has been
looked at. What has touched it: building and checking the clips (faces, voices, the main lip model's fit of the known text to the lips), and the
comparison of r6/opentrain's training segments with its speakers.

Rules
1. Every arm is fixed first, and written into the table below with commit and settings: Hush at weight 0.3; Hush at the weight settled before (0.15, value from r6/speed's
   curve on dev, confirmed by the pooled test); FLARE at that same weight; others only if the coordinator adds them before opening.
2. All arms are decoded in one sitting, 32-bit, beam 20, and each is compared with arm 1 only. No choosing among arms afterwards.
3. Reported whatever comes out: WER, paired change with 95% interval over speakers, studio and webcams apart, with and without a rare word.
4. Weights trained on anything in `reserved.txt`, or on segments that matched a held-out speaker, are not scored.
5. Afterwards the part is spent. The list is then published.

| Arm | Branch, commit | Settings | Confirmed on report |
|---|---|---|---|
| 1. Hush as it was before this round | r6/openbench runner | both models, `lm_weight=0.3` | 42.7% (32-bit, 185 clips) |
| 2. Hush now | main, 4701166 | both models, `lm_weight=0.15` | 40.6%, -2.1 (-3.6 to -0.7) |
| 3. FLARE at 0.15 | waits for r6/flare's final commit | | |

Not open yet: the coordinator sends all commits and settings together. The comparison is always against arm 1.
