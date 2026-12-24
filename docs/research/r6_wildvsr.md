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

## Result, read once on 2026-12-24

| All 2,854 clips, 48,179 words | Words wrong | Numbers left as written | Published |
|---|---|---|---|
| **Both Hush models + FLARE Large (the one that counts)** | **31.7% (30.7 to 32.6)** | **32.2% (31.2 to 33.1)** | |
| Main model + FLARE (the app's `--flare`) | 33.3% (32.4 to 34.3) | 33.9% | |
| Both Hush models | 34.1% (33.2 to 35.1) | 34.6% | |
| FLARE Large alone | 36.8% (35.9 to 37.9) | 36.9% | 36.9% |
| Auto-AVSR alone, no language model | 37.8% (36.9 to 38.8) | 38.4% (37.5 to 39.3) | 38.6% |

**The vote is better than the best published result we know of, 34.3%, by the rule written below:** its whole interval is under 34.3%. FLARE alone reads 0.1 better here than published, which changes nothing.

**Is the scoring fair?** With numbers left as written, both published models come out where their papers put them (36.9 against 36.9, 38.4 against 38.6). Writing numbers as words, as planned, makes
Auto-AVSR 0.8 points better than published. So the stricter comparison is the column "numbers left as written": 32.2%, still under 34.3% with its whole interval. An independent
tool (jiwer) counted the same errors on the 958 clips read on one machine (5,036 for the vote, 5,737 for FLARE). Drawing blocks of 50 neighbouring clips instead of single ones gives the same interval.

**Where it helps.** The vote is 5.2 points better than FLARE alone (4.6 to 5.7): better on 1,310 clips, worse on 469. Short sentences stay hardest: 44% wrong up to 8 words, 26% from 25 words on.
227 of 2,854 sentences come out without a mistake (FLARE alone: 158).

**What it is not.** Not a better single model: three published models vote. Not a statement about silent mouthing, since everybody here speaks aloud. Not a record on LRS3, where the best published
result is 12.8%. And only as good as our search of the literature: we looked at the FLARE, USR 2.0 and diffusion-model papers of 2026 and searched for others on that day.

**What happened on the way.** Six parts were read on four machines; the ten common clips had the same counts on all of them. The check with Auto-AVSR alone was planned on 600 clips. They turned out
harder than average (FLARE 39.2% there), so it was extended to all clips after the result was known; it does not touch the vote. Two of its processes ran out of memory and their clips were read afterwards.
Counts per clip: `eval/wildvsr/counts.json`; the tables: `python eval/r6_wildvsr.py merge eval/wildvsr/counts.json`.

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
