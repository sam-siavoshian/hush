# The sealed part: one sitting, planned before it is opened

222 sentences, 43 speakers, sha256 51da5a993844f908c604bf283feb9ec7fbfed69874143f08a06cb424f682da50. Until 2026-12-23 11:10 UTC no model output on it has been
looked at. What has touched it: building and checking the clips (faces, voices, the main lip model's fit of the known text to the lips), and the
comparison of r6/opentrain's training segments with its speakers.

Rules
1. Every arm is fixed first, and written into the table below with commit and settings: today's Hush; Hush with the language-model weight settled before (chosen from dev
   and r6/speed's curve, not from report); FLARE at that same weight; others only if the coordinator adds them before opening.
2. All arms are decoded in one sitting, 32-bit, beam 20, and each is compared with today's Hush only. No choosing among arms afterwards.
3. Reported whatever comes out: WER, paired change with 95% interval over speakers, studio and webcams apart, with and without a rare word.
4. Weights trained on anything in `reserved.txt`, or on segments that matched a held-out speaker, are not scored.
5. Afterwards the part is spent. The list is then published.

| Arm | Branch, commit | Settings | Confirmed on report |
|---|---|---|---|
| today's Hush | main | language-model weight 0.3, both models | baseline 42.8% (8-bit) |
| (to be filled in before opening) | | | |
