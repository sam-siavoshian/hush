# The sealed part: one sitting, planned before it is opened

222 sentences, 43 speakers, sha256 51da5a993844f908c604bf283feb9ec7fbfed69874143f08a06cb424f682da50. Until 2026-12-23 11:10 UTC no model output on it has been
looked at. What has touched it: building and checking the clips (faces, voices, the main lip model's fit of the known text to the lips), and the
comparison of r6/opentrain's training segments with its speakers.

Rules
1. Every arm is fixed first, and written into the table below with commit and settings: Hush at weight 0.3; Hush at the weight settled before (0.15, value from r6/speed's
   curve on dev, confirmed by the pooled test); FLARE at that same weight; others only if the coordinator adds them before opening.
2. All arms are decoded in one sitting, 32-bit, beam 20, and each is compared as the table says. No choosing among arms afterwards.
3. Reported whatever comes out: WER, paired change with 95% interval over speakers, studio and webcams apart, with and without a rare word.
4. Weights trained on anything in `reserved.txt`, or on segments that matched a held-out speaker, are not scored.
5. Afterwards the part is spent. The list is then published.

Every arm with its exact code and switches. All: 32-bit (`quantize=False`), 4 threads, beam 20, CTC weight 0.1, no vocabulary, no context, no personal model.
"Published" means the two Auto-AVSR models as downloaded, before c25: no `base_adapter` is given, and none of these checkouts holds `hush/webcam_base.pt`.
`Recognizer` never reads HUSH_BASE_ADAPTER; only the app does, and it is unset here.

| Arm | Hush models | FLARE Large | `lm_weight` | Code | Runner and its name for the arm | Compared with | On report before |
|---|---|---|---|---|---|---|---|
| 1. Hush before this round | both, published | no | 0.3 | main 1dde5ae | `r6_openbench_arms.py`, `before` | - | 42.7% |
| 2. Hush today, before c25 | both, published | no | 0.15 | r6/flare add63a0 (`hush/` as in 8b72937) | `r6_openbench_sitting.py`, `today` | 1 | 40.6% |
| 3. FLARE: the one that counts for FLARE | main, published | yes | 0.15 | r6/flare add63a0 | `r6_openbench_sitting.py`, `primary` | 2 (and 1) | 35.7% |
| 3b. shown beside it | both, published | yes | 0.15 | r6/flare add63a0 | `r6_openbench_sitting.py`, `secondary` | 2 | 34.2% |
| A. counts for c25 alone | both, c25 trained again | no | 0.15 | main 1dde5ae | `r6_openbench_arms.py`, `trained` | 2 | - |
| B. counts for the combination | both, c25 trained again | yes | 0.15 | main 1dde5ae | `r6_openbench_arms.py`, `trained_flare` | 3b | - |
| B1. described with its interval, no pass or fail: what a user of --flare gets | main, c25 trained again | yes | 0.15 | main 1dde5ae | `r6_openbench_arms.py`, `trained_main_flare` | 3 | - |

FLARE in every arm that has it: weights with fingerprint 0317b817..., vote weight 0.9, 10 sentences from each side, repetition guard. c25 trained again: sha256 c803c2d2....
The app gets the original c25 (3b6cd808...), not this copy; on dev they make 1169 and 1160 wrong words. No further arms after this.

Added 2026-12-23, before opening: arm 3's own question is against arm 2, "today", as on report; its author expects -4 to -5 points. The change against arm 1
is shown too. The script reads "today" itself, which is arm 2. Before the sitting its three counts of wrong words on dev (258 clips, 3,320 words: 1295, 1172,
1121) must come out the same on the machine that does the sitting; otherwise it stops.
The app carries on without FLARE when FLARE fails, so a broken installation would be scored as if FLARE had voted. That happened in the first try on dev here
(a tokenizer file was missing; "both + FLARE" came out equal to "today" on every clip). The sitting therefore runs `eval/r6_openbench_sitting.py`: the same
script and settings, but it stops at the first clip on which a model no longer votes.

Done 2026-12-24 on that machine, through the guard: 1295, 1172, 1121, all three the same.

Two more arms, fixed by the coordinator on 2026-12-24 before opening and before any final number of r6/opentrain was known:
- A: r6/opentrain's final Hush weights without FLARE, in its own final settings, against today.
- B: the same weights + FLARE Large with nothing tuned (vote weight 0.9, 10 sentences a side, beam 20, `lm_weight=0.15`, 32-bit, repetition guard), against
  FLARE's arm with the same number of Hush models (3 or 3b).
- Both only if r6/opentrain names a final version and its dev counts are reproduced first. If nothing beat its own bar on dev it has no arm, and the sitting
  has FLARE's arms alone. Arm 3 stays the one that counts for FLARE.

How A and B get here (decided by the coordinator on 2026-12-24, before any final number): the weights do not leave r6/opentrain's machine. This machine trains the
final recipe again from the public videos, and the two arms are called "the recipe, trained again".
1. It starts only when r6/opentrain has named its final version and the coordinator has confirmed it.
2. From r6/opentrain: code, settings, seeds, and clip lists with links and times only. The texts are made again here with its transcription step; many texts
   that differ from its count are reported.
3. Check on dev, 32-bit, without FLARE: within 50 wrong words of r6/opentrain's own version (of 3,320; 1.5 points), and fewer than today's 1295. If not, there is
   no second training: A and B drop out and "did not repeat" is reported with both numbers.
4. Anything in its lists from report or sealed talks or speakers, or from State of the Map 2021, DebConf 20 or DebConf 21: stop.
5. The weights stay on this machine and are not published. Whether anything trained on conference video goes into Hush is for the project's owner to decide.

Done 2026-12-24: r6/opentrain's final version is c25 (5883d0f). Trained again here it gives 1160 wrong words on dev against its own 1169 and today's 1295, so A and B
are in the sitting (sha256 of the weights c803c2d2...; eval/r6_openbench_results.log).

A and B run with `eval/r6_openbench_arms.py` in a checkout of main at 1dde5ae, which can load c25 and FLARE together; same settings, 4 threads, and it stops when a
model or the weights file is not in use. Before the sitting, on dev, clip by clip: both + FLARE must equal r6/flare's own reading (1121), A must equal 1160, and arm 1 its
earlier count (1350).
c25 changes both Hush models, so B has both and is compared with 3b.

Done 2026-12-24: all of these counts came out the same, clip by clip. New on dev: B 1065 (32.1%), B1 1101 (33.2%).
The scoring is fixed too: `eval/r6_openbench_sealed_score.py`. An arm that counts passes when the 95% interval of its change over speakers lies below zero on all
222 clips; webcam, studio, and with or without a rare word are described. The list was checked again: 222 clips, 43 speakers, the hash above, every clip's crops there.

Opened 2026-12-24, 09:19 UTC, after the coordinator's word; finished 10:29. Nothing above was changed afterwards. Result: `r6_openbench.md`.
