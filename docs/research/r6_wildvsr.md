# WildVSR: Hush against the published systems on a public benchmark

WildVSR (Djilali et al. 2023, arXiv 2311.14063) is a test set of 2,854 clips cut from YouTube the way LRS3 was cut from TED, made to show how lip readers do outside
TED. Everybody gets the same mouth crops (96x96, 25 pictures a second); nobody has whole faces. That is what Hush reads too, so its numbers can stand beside the published ones.

| Published (FLARE paper, arXiv 2610.19559, Table 2) | Words wrong |
|---|---|
| Auto-AVSR, 3,448 h: Hush's main model | 38.6% |
| USR 2.0 Huge | 38.5% |
| FLARE Large | 36.9% |
| **FLARE Large with a 7-billion-parameter language model as its decoder** | **34.3%** |

34.3% is the best published result we know of on 24 December 2026.

## Plan, written on 2026-12-24 before any model read a clip

**Data.** From the authors' own link; 91,755,398 bytes, sha256 b853e1b9255b..., 2,854 clips, 48,037 words, 4.8 hours. CC BY-NC-ND 4.0: testing only. The clips, their
texts and everything the models read stay on the test machine; nothing is trained on them, and only counts are published.

**What is read, once, 32-bit, one thread, beam 20, language model 0.15.** Nothing here is chosen on WildVSR; all settings are those fixed on the open benchmark's dev part.

1. **The one that counts: both Hush models + FLARE Large, lips only** (10 sentences from each side, vote weight 0.9, repetition guard). It was the best of the three votes
   on dev, on the outside webcams and on the report part, so it is named here beforehand.
2. For comparison: the app's option (main model + FLARE), both Hush models without FLARE, FLARE alone.
3. To see whether our reading and scoring agree with the papers': FLARE alone against its 36.9%, and Auto-AVSR alone as published (no language model, beam 40) against its 38.6%,
   on 600 clips chosen by a hash of their names.

**Six machines** read a sixth each (`read --part 1/6`) and ten clips in common, on which their counts of wrong words must be equal. Nobody draws conclusions from a part.

**Scoring.** Wrong words of all clips over spoken words of all clips. Both sides in capitals, without punctuation, numbers written as words (FLARE writes digits, Hush's models
words). No list of equal spellings (GONNA = GOING TO), which our own benchmark has: it would help us and the papers do not say they use one. Also given: the same without
rewriting numbers.

**What counts as better than the best published result.** The whole 95% interval (clips drawn anew; the set names no speakers) must be below 34.3%. If our reading of FLARE
alone comes out better than its published 36.9%, our scoring may be kinder than theirs: then that difference is taken off our gain first.

**Expected.** On the open benchmark's dev part FLARE alone reads 39.3% and this vote 33.7%, 5.6 points better. The same step from 36.9% would give about 31 to 32%.

**Known limits, before the result.** It combines three published models; no single model gets better. Some WildVSR videos may be in the models' training video (AVSpeech and VoxCeleb2
are from YouTube); that would be true of the published numbers too, but three models may have seen more than one. The speech is aloud, not silent.
