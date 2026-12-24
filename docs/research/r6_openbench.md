# An open lip-reading benchmark, and an audit of our own claims (round 6)

Question: how good is Hush on data that anyone may use and check? LRS3 is no longer distributed, and Hush was tuned on parts of it.

Frozen 2026-12-23, corrected three times (below): dev 258 sentences by 55 speakers, report 185 by 41, sealed 222 by 43. Together 665 sentences, 139 speakers, 55 minutes.
The sealed part was opened once, on 2026-12-24, for all finished methods (next section). It is used up.

## The sealed test (2026-12-24): one sitting, seven methods

222 sentences, 43 speakers nobody had tuned on, 2,793 words. Methods, code, switches, comparisons and the pass rule were public before the opening (`r6_openbench_sealed_plan.md`,
ea49e84); no partial count was looked at, nothing had to be resumed, no model dropped out. 32-bit, beam 20.

| | Words wrong (95% over speakers) | Webcam (19 speakers) | Studio or field (24) |
|---|---|---|---|
| 1. Hush before this round (language-model weight 0.3) | 30.8% (22.8 to 40.4) | 52.4% | 12.1% |
| 2. Hush today, before c25 (0.15) | 28.6% (20.7 to 38.0) | 49.8% | 10.3% |
| 3. Main model + FLARE | 26.5% (19.2 to 35.2) | 45.8% | 9.9% |
| 3b. Both models + FLARE | 25.3% (17.9 to 34.4) | 44.9% | 8.4% |
| A. c25, trained again | 26.2% (19.5 to 33.8) | 43.9% | 10.9% |
| B. Both c25 models + FLARE | 24.7% (17.8 to 33.1) | 44.2% | 7.9% |
| B1. Main c25 model + FLARE | 25.6% (18.7 to 33.8) | 44.2% | 9.5% |

| Change in points (95% over speakers) | All | Webcam | Studio or field | Verdict by the rule |
|---|---|---|---|---|
| **c25** (A against 2) | -2.4 (-5.2 to -0.4) | -5.9 (-11.3 to -1.7) | +0.6 (-0.3 to +1.5) | **passes** |
| **FLARE** (3 against 2) | -2.1 (-4.6 to +0.1) | -4.0 (-8.4 to +0.5) | -0.4 (-2.1 to +1.2) | **does not pass**, narrowly |
| **c25 beside FLARE** (B against 3b) | -0.6 (-2.4 to +0.9) | -0.7 (-4.6 to +2.5) | -0.5 (-1.1 to +0.2) | **does not pass** |
| Weight 0.15 instead of 0.3 (2 against 1) | -2.2 (-3.5 to -0.9) | -2.6 (-5.2 to -0.2) | -1.9 (-2.9 to -0.9) | described |
| Both models + FLARE (3b against 2) | -3.3 (-5.9 to -1.3) | -4.9 (-9.7 to -1.1) | -1.9 (-3.2 to -0.8) | described |
| Main c25 + FLARE (B1 against 3) | -0.9 (-2.5 to +0.7) | -1.6 (-4.9 to +1.9) | -0.3 (-1.1 to +0.4) | described |
| Main + FLARE against before the round (3 against 1) | -4.3 (-6.3 to -2.5) | -6.6 (-9.7 to -3.9) | -2.3 (-4.4 to -0.1) | described |

The three one-time tests of main model + FLARE side by side (described only; no pooled interval was planned, so none is computed):

| Test | People | Today, before c25 | Main + FLARE | Change (95% over speakers) |
|---|---|---|---|---|
| This benchmark's report part (2026-12-23) | 41 | 40.6% | 35.7% | -4.9 (-8.6 to -1.7) |
| Webcams at other conferences (r6/flare, set by r6/speed) | 26 | 51.9% | 46.5% | -5.4 (-10.0 to -0.9) |
| Sealed part (2026-12-24) | 43 | 28.6% | 26.5% | -2.1 (-4.6 to +0.1) |

All three point the same way; the last and smallest does not reach the rule.

What it says
- c25 helps new people at webcams. On all clips the gain is smaller than on dev (-4.1), where webcams were 70% of the words; here they are 46%. On webcams alone it is the same (-5.9 and -5.8).
- FLARE beside the main model probably helps, but this test does not confirm it. Its author had expected -4 to -5. Beside both models its interval lies below zero in every column. That
  comparison was named as not counting before the opening, so it is a good question for new data, not a confirmed result.
- That c25 adds anything where FLARE already votes is not shown.
- The lower language-model weight is right: the third part of the benchmark that says so.

Read with care
- A and B test the recipe trained again on another machine, not the exact file for the app. That file had its own single look at the report part.
- Three comparisons count, and each is judged alone at 95%, without a correction for three. With a strict correction (98.3%, computed afterwards) c25's interval would be -5.9 to +0.1.
- 19 webcam speakers are few, and all clips are of people who speak aloud. Compare changes, not the rates between dev, report and sealed: the parts hold different shares of webcams.
- FLARE's code in arms 2, 3 and 3b (add63a0, 8b72937) is no longer on its branch, whose history was replaced; the commits are listed by date and title in r6/flare's 7c6c026.

Counts per clip for the 210 published clips: `eval/r6_openbench_sealed_counts.json`; the full print: `eval/r6_openbench_results.log`. 12 clips are not published, because of names or
personal details in what is said (`eval/openbench/sealed.sha256`).

## Results on dev and report

Words wrong in percent, the app's defaults at the time (beam 20, 8-bit decoder, **language-model weight 0.3**; since 4701166 it is 0.15, see below), 95% interval from
resampling speakers:

| | Main model | Second model | Both voting (the app) | Both, `--context`, true text before |
|---|---|---|---|---|
| **report** | 44.6 | 43.5 | **43.0 (31 to 57)** | 41.8 (29 to 56) |
| NASA studio, field, calls (15 speakers) | 13.4 | 11.2 | 9.4 (5 to 14) | 9.1 (6 to 12) |
| FOSDEM webcams (26 speakers) | 62.4 | 61.9 | 62.3 (48 to 77) | 60.5 (46 to 75) |
| **dev** | 44.8 | 43.1 | **41.6 (32 to 52)** | 40.2 (31 to 51) |
| NASA (dev) | 18.2 | 17.8 | 14.6 (10 to 22) | 12.2 (8 to 18) |
| FOSDEM (dev) | 56.1 | 53.9 | 53.0 (44 to 64) | 52.1 (42 to 63) |

- **The average describes nobody.** On report the median speaker is at 24%, a quarter are under 10%, a quarter over 67%. Quote studio and webcam apart.
- Two models against one: -1.5 points on report (-3.7 to +0.7), -3.2 on dev (-5.4 to -0.8). Clear on studio video in both parts (-4.0 and -3.6); on webcams not settled: -0.1 in report (-3.0 to +3.2), -3.0 in dev (-6.0 to +0.2).
- `--context` with the true text: -1.2 on report (-2.4 to -0.2), -1.4 on dev (-2.3 to -0.6). It is about half of what was measured on TED talks (-1.9 to -2.6), and it does carry over to other people and topics.
- The main model alone is Auto-AVSR's 19.1% model. 44.6% here fits its published fall outside LRS3 (38.6% on WildVSR, 45.5% on MV2LRS3).

### Why webcams are harder (dev, no causal claim)

Odds of a wrong word per standard deviation, all factors in one model, speakers resampled: face width 1.05 (0.75 to 1.58), sharpness 0.76 (0.60 to 0.97), new
pictures per second 0.70 (0.44 to 1.00), shaking crop 1.39 (1.08 to 2.05), rare words 1.38 (1.13 to 1.72), language-model loss 1.13 (0.83 to 1.66), speaking speed 0.95
(0.75 to 1.25). Webcam against studio still multiplies the odds by 3.7 (2.1 to 8.3). So it is not small faces and not vocabulary; compression of video calls, unscripted
speech and accent remain and cannot be separated with this data. On webcams alone WER falls from 71% in the blurriest quarter to 37% in the sharpest. Clips like
a desk set-up (face 200 pixels or wider, at least 20 new pictures a second), webcams only: 55% (44 to 68).

### Language-model weight 0.15 instead of 0.3: fewer errors on webcams, none lost on clear video

Value fixed by r6/speed, pooling and rule fixed in `r6_openbench_pool_plan.md` before the result existed. Both models, 32-bit, beam 20.

| Set | Speakers | Change (95% over speakers) |
|---|---|---|
| report | 41 | **-2.1 (-3.6 to -0.7)**: 42.7 to 40.6 |
| report, webcams / studio | 26 / 15 | -3.4 (-5.2 to -1.3) / 0.0 (-0.8 to +0.7) |
| MEAD (coordinator) | 6 | -1.5 (-3.0 to -0.3) |
| r6/speed's 38 dev clips, without speakers it tuned on | 8 | -2.8 (-5.5 to -0.3) |
| **mean of the three sets** | | **-2.16 (-3.27 to -1.08)** |

Both conditions for changing the app's default are met. Sentences with a rare word do not gain (+2.6, -0.7 to +7.4), those without do (-3.4, -5.1 to -1.6). Caveats: r6/corrector had looked at weight 0 on
report before this (-3.64), so this is a second look at the question; MEAD enters with changes rounded to whole points per speaker; 8 speakers of
`speed38` are dev speakers; everybody speaks aloud. Whether 0 is better than 0.15 must not be decided on report.

`--context` with the true text keeps its gain at the new weight, with its own weights unchanged (dev, 258 clips, both models, 32-bit):

| | No context | True text before | Change from context |
|---|---|---|---|
| weight 0.3 | 40.7 | 39.5 | -1.1 (-2.1 to -0.2) |
| weight 0.15 | 39.0 | **37.8** | -1.2 (-2.3 to -0.2) |

Webcams 49.9 to 49.1 (-0.7, -2.0 to +0.4), studio 13.5 to 11.2 (-2.3, -4.6 to -0.6), both at 0.15. Sentences with a rare word gain from 0.15 on dev (-3.7, -7.7 to -0.2; 44 clips), against +2.1 (-1.2 to +6.5; 37 clips) on
report: the two disagree, so no harm to rare words is shown, and no benefit either. Part of dev's sentences were used to choose 0.15; on the speakers added later the change is
-1.1 (-3.3 to +1.2).

### CTC weight: stays at 0.1

Dev, 258 clips, both models, language-model weight 0.15, 32-bit. Exactly these values, given beforehand; condition: studio must not lose.

| CTC weight | All | Webcam | Studio | Later speakers |
|---|---|---|---|---|
| **0.1 (the app)** | 39.0 | 49.9 | 13.5 | 38.0 |
| 0.2 | 38.2, -0.8 (-2.1 to +0.4) | -1.5 (-3.2 to 0.0) | **+0.8 (0.0 to +1.9)** | -1.1 (-3.1 to +0.7) |
| 0.3 | 38.5, -0.5 (-2.2 to +0.9) | -1.3 (-3.5 to +0.7) | **+1.2 (0.0 to +2.8)** | -0.1 (-1.6 to +1.5) |
| 0.5 | 38.6, -0.4 (-2.6 to +1.6) | -1.3 (-4.2 to +1.3) | +1.7 (-0.2 to +4.1) | -0.7 (-3.3 to +1.6) |

A heavier CTC may help on webcams (no interval clears zero) and costs words on clear video. No value goes to report.

### Does a crop that follows the tracker frame by frame cost words? No (dev, 273 clips, both models)

Plan fixed before decoding (79ab476): app against `mean13` and against `steady`; `mean5` and `poly13` secondary. All arms were cut again from the saved
clips. The picture moves by 0.81 crop pixels per frame through head motion and 0.70 through tracker jitter.

| Crop centre | Movement left in the picture | WER | Change (95% over speakers) | steadiest half | shakiest half |
|---|---|---|---|---|---|
| **app: from each frame** | 0.57 | 40.6 | | 32.4 | 49.3 |
| mean13: averaged over 13 frames | 0.89 | 42.4 | +1.8 (+0.1 to +3.7) | +0.6 (-1.3 to +2.6) | +3.1 (+0.1 to +6.4) |
| steady: r6/diagnose, 965567d | 0.21 | 40.7 | +0.1 (-1.4 to +1.6) | -0.2 (-2.1 to +1.8) | +0.3 (-1.9 to +2.5) |
| mean5: averaged over 5 frames | 0.75 | 42.5 | +1.9 (+0.8 to +3.3) | +1.3 (-0.1 to +2.9) | +2.6 (+0.5 to +4.8) |
| poly13: parabola over 13 frames | 0.78 | 41.3 | +0.7 (-0.5 to +2.0) | +0.3 (-0.8 to +1.5) | +1.2 (-1.0 to +3.7) |

Averaging the centre lets the head move inside the crop, which hurts. `steady` removes most of the movement and gains nothing: the shakiest fifth, for which it was made,
reads -2.0 (-7.3 to +1.2), the fourth fifth +4.2 (+1.1 to +8.1). Shaking goes with errors (odds 1.39 per standard deviation) but taking it out of the
picture does not bring the words back, so it is more likely a sign of bad video than the cause. No arm goes to report.

### How good are the references?

60 random clips from all three parts (792 words), heard again by a larger recognizer (Whisper large-v3, `eval/r6_openbench_verify.py`): 19 words differ in 11 clips, **2.4%, an upper limit**. By
reading the differences:
- 7 words are a neighbour's word at the edge of the clip ("... when we", "it would ..."). The reference is right for its sentence, but the word is partly on screen, so a model that reads it is marked wrong.
- 5 are fillers or repetitions that one side leaves out ("you know", a doubled "the").
- 5 are mishearings by the large recognizer ("I'm from Huawei" heard as "now from my way") or cannot be decided.
- About 2 look like real errors in the reference; one is a product name ("VALK" for VOLK).

So real errors inside the references are around 0.3% of words, and with edges and fillers about 2%: small against a WER of 40% on webcams, but worth remembering where WER is 9%.
Nobody listened to the clips; this is machine against machine, read by the author.

### Does the same clip give the same text twice? In 32-bit yes, in 8-bit only with the same number of threads

60 dev webcam clips, both models. 32-bit: identical texts with 2 and 4 threads and on repetition. 8-bit (the app's mode on a CPU): identical on repetition, but 8 of 60 texts
change between 2 and 4 threads, and 14 of 60 between 8-bit and 32-bit. The average hardly moves (50.1, 50.4 and 50.7%), but two 8-bit runs of
identical crops were 0.4 points apart on 187 clips. So: compare methods in 32-bit, or in 8-bit with the same `OPENBENCH_THREADS` on both sides, and
do not read a change of under half a point between 8-bit runs as an effect. The comparisons in this document keep both sides alike (the baselines and the crop test: 8-bit, 2 threads;
the weight and context tests: 32-bit). For a user it does not matter: neither answer is better.

### Corrections and errors made on the way

- Correction 1 (`eval/r6_openbench_correct.py`): 7 clips out because the mouth never moves, among them a printed portrait on a slide. It was found by looking at the speakers with the
  highest baseline WER, so it is a correction after a look; the rule itself uses neither WER nor a lip model and is the same for all parts. WER before and after: dev 41.3 to 40.8, report 44.1 to 42.8.
- Correction 2 (`eval/r6_openbench_correct2.py`): 12 clips out (8 dev, 4 report) because their spoken words name a living person; names in the context fields are masked. Chosen by
  reading the references, not by WER. All tables above were recomputed from the stored runs, nothing was decoded again; no conclusion changed. The crop, factor, picture-lag, reference
  and repetition tests are given as they were run, on the 273 dev clips before this correction. The sealed list keeps 6 such clips, because its hash must hold; it is published only after use.
- Correction 3 (privacy): correction 2 had searched for names and missed some. All 450 public sentences and what was said before them were then read in full. 7 dev clips are out
  (a name in the spoken words, or personal details), and the `context` field is no longer published, because people name colleagues and tell personal things there. Chosen by reading,
  not by WER. The dev tables (baselines, `--context`, language-model and CTC weight) were recomputed on the 258 clips from the stored runs, nothing was decoded again; no conclusion
  changed. `--context` can be measured again only with contexts made anew by `eval/r6_openbench_build.py`.
- Picture and sound: tested by loudness against lip movement; nothing was changed (`eval/r6_openbench_lag.py` tells why). Known limit: r6/opentrain finds the picture 0.1-0.15 s late in FOSDEM talks. It costs nothing measurable: with the pictures taken 0.12 s later, 187 dev webcam clips read 53.8 instead of 53.2 (+0.6, -1.4 to +3.0).
- Before the freeze: grouping by faces alone had made ten people with blurred pictures one speaker; seven pairs of recordings shared a shortened name and are left out.

## What is in it

Sentences of 1.3 to 10 s, one person speaking aloud to a camera, cut from video published by its makers:

| Source | Licence, as stated by the maker | Kind |
|---|---|---|
| FOSDEM 2021, held online (video.fosdem.org/2021) | CC BY 2.0 Belgium (page footer) | webcams at home |
| NASA Image and Video Library, 2020 onwards, without astronauts | public domain; NASA asks for credit and that nothing implies its endorsement | studio, field, video calls |

This repository holds no video and no pictures, only links (for NASA a hash of its id, since NASA puts names in file names), times, text and three 8x8 grey thumbnails per clip to recognise the
source. Speakers are numbered; their names are on the linked pages. Wikimedia Commons (429) and CDC, NIH, NOAA, State (403) refused
automated requests and were left alone. The lip models' training sets (VoxCeleb2, AVSpeech) were collected before 2020, so these recordings cannot be in them.

`eval/openbench/dev.jsonl` and `report.jsonl` list the clips. `sealed.jsonl` was published after its one use; before, only its hash was. No speaker and
no recording is in two parts. `reserved.txt` lists every recording used or tried and hashes of their speakers, without the part: do not train on those (`is_reserved(address or name)`).

## How a sentence gets in

1. One large frontal face for the whole sentence; mouth at least 25 pixels wide at 720p; at least 25 fps; no cut.
2. Text: NVIDIA Parakeet TDT 0.6b v2 and Whisper small.en must agree word for word, and official captions too where they exist.
   Whisper large-v3-turbo settles up to three disagreements per recording (field `settled`). Sentences with digits are left out.
3. The person on screen is the one heard. Clips whose text fits the lips far better than 60 other sentences tie a voice to a
   face; every other clip of that face is judged by the voice only. So clips that are merely hard to read stay in. This check
   matters: about a quarter of the candidate clips showed a listener while somebody else talked.
4. Hard clips are kept and marked: `yaw`, `mouth_px`, `live_fps` (webcams repeat pictures), `shake`, `sharpness`.
5. At most 12 sentences per speaker, with up to 100 words of the text before each.

**Not real-life accuracy.** Agreement of recognizers leaves out rare words (under 10 uses per million): 40% of the left-out sentences
have one, against 17% of those kept at first and 19% in the final set. Length and speed hardly differ (12.7 against 13.8 words, 2.6 words per second in both). `score` prints WER with and without a rare word. Other limits: everybody speaks aloud; FOSDEM speakers are
mostly men, many are not native speakers, and they talk about software; recognizers drop "um", so a few references may miss one.

## Use

    python eval/openbench.py fetch --split dev
    python eval/openbench.py decode --split dev --setup both     # or main, second
    python eval/openbench.py context RUN.jsonl                   # --context with the true text before
    python eval/openbench.py score RUN.jsonl
    python eval/openbench.py compare BASE.jsonl NEW.jsonl

Rebuild: `eval/r6_openbench_sources.py`, `_build.py`, `_split.py`; checks: `_verify.py`, `_selection.py`, `_smooth.py`.

## Does r6/opentrain's c25 repeat? Yes (2026-12-24)

c25 (r6/opentrain 5883d0f) is a small change to both lip models, trained on public talks and NASA films. It was trained a second time here, on another machine, from the public
videos alone: one training, seed 0, nothing chosen. The rule was fixed before (`r6_openbench_sealed_plan.md`): within 50 wrong words of the original, and fewer than today.

| Wrong words on dev, 32-bit | Words | Today, before c25 | c25, original | c25, trained again | Change against today (95% over speakers) |
|---|---|---|---|---|---|
| All | 3,320 | 1295 (39.0%) | 1169 (35.2%) | 1160 (34.9%) | -4.1 (-6.8 to -1.9) |
| Webcam | 2,328 | 1161 (49.9%) | 1033 (44.4%) | 1025 (44.0%) | -5.8 (-9.4 to -2.9) |
| Studio or field | 992 | 134 (13.5%) | 136 (13.7%) | 135 (13.6%) | +0.1 (-1.5 to +1.3) |

It shows that the recipe repeats. It does not test the size of the gain anew: r6/opentrain had looked at this dev part twice before. Counts per clip: `eval/r6_openbench_c25_counts.json`.

The rebuild was not one command. 3,314 of 3,433 training clips came back (the two speech recognizers write some texts differently), and two things were done by hand before the first
training step, neither of which changes how it trains:
- `f2021_agplcompliance` is 852 MB and the script refused talks over 700 MB. It was downloaded separately and cut by the script's own code (26 clips).
- Four of the 129 held-out clips did not come back, and the script stopped at the first of them. They were taken out of `idx/dev_eval.json`, which only serves the loss log.

The weights trained here stay on that machine and are not published.

## Audit of the claims in README.md

Read as a referee who may only sign what the evidence carries. "Signed" does not mean the number will hold on other
data; it means the README says what was measured. Nothing here was re-run on LRS3 or MEAD (this machine has no copy);
the objections come from the scripts, the logs and the papers.

### Would not sign as written

1. **"Word error rate 41.5% (Chaplin) → 9.4% / 6.6% (Hush)", the headline table.** The direction is right and the listed
   bugs are real. The size is not a fair measure of either app:
   - *Twelve sentences.* CREMA-D has 12 fixed sentences, said over and over by actors. 9.4% is the error on those, not
     on what people type. On varied sentences Hush's own numbers are 22-24% (LRS3) and 41-59% (three MEAD speakers, before training).
   - *Chaplin was handicapped by the emulation.* `eval/e2e_cremad.py` shrinks the 480x360 source to a third, 160x120.
     Chaplin asks its camera for 213x160. So its mouth picture was 25% smaller in the test than in the app, and Hush got the full 480x360.
   - *The spelling fix was found on the test set.* "To morrow" occurs in 1 of the 12 sentences, so 1/12 of the test.
     The fix was made after seeing these outputs, and only Hush's column gets it.
   - Fair wording: "On 180 clips of 12 fixed sentences, spoken aloud, the same model read 9% of words wrong through Hush's
     camera path and about 40% through an emulation of Chaplin's."
2. **"Published research systems reach 17-19%".** Out of date and too kind to Hush. Published LRS3 results: 12.8% (LP-Conformer, 100,000 h,
   closed), 13.2% (FLARE with a 7B language model, 2026), 15.9% (FLARE without), 17.0%, 17.6% (USR 2.0 Huge, open), 19.1% (Auto-AVSR,
   which Hush runs). These are on the whole test set (1,321 clips). Hush was only ever scored on parts of the first 661, so
   its 22-23% can be put next to none of them.
3. **"Hard sentences".** The clips are consecutive rows of the test file (0-199, 300-499, ...), not chosen for
   difficulty. The published 19.1% and 20.3% of the same two models are on the same test set. "Hard" makes 22% sound better
   than it is; say "LRS3 test clips 300-499". Why two voting models give 22-23% there when each alone is
   reported at 19-20% on the full set has never been explained (subset, the crops of that copy, or beam 20 instead of 40).
4. **Everything decided on clips 300-499.** The same 200 sentences (1,478 words) served as "the test" for: decoder settings,
   mirror averaging, two-model voting, vocabulary weight, 8-bit decoding, consensus picking, third models, personal language model, context
   and word correction. That is at least ten studies and several dozen variants. Decoder settings and voting were *chosen* there.
   Small wins on it (1-2 points) are partly luck of the draw, and the quoted intervals do not account for the number of tries.
   The clips are also few: 22.1% has its own 95% interval of 18.0 to 26.6.
5. **"24% fewer errors on average" from personalisation.** Three speakers, one training run each, six test sentences per speaker
   repeated in six emotions, and the recipe was the best of 13 tried on the same three speakers and sentences. The effect itself is
   real: it came back on six MEAD speakers with more varied sentences (52.2% → 43.9% with 20 clips). Quote that one.
6. **"The biggest lever for real silent use".** Plausible, not shown in the README. Every personalisation table uses people speaking aloud.
   The only silent evidence (87.8% → 47.8%) is one person and about 19 held-out clips, from the same person's sessions.

### Sign with a condition

7. **Two models voting (24.7% → 23.1% on 400 clips).** Holds on both halves, and on this benchmark for clear video (-4.0 and -3.5 points). On webcams it is not settled (-0.1 on report, -3.0 on dev). Say so, and give intervals. The second model's
   training list (LRS2, LRS3, VoxCeleb2, AVSpeech) is fine for LRS3 test, but nobody has checked whether these YouTube sets
   contain the same talks from other uploads.
8. **`--context`: 20.8% → 18.9%.** Cross-validated by talk, with an interval; good practice. Three conditions. (a) The README says the re-ranker may
   have read the TED transcripts. It does not say that **the beam search's own language model was trained on TED-LIUM 3**, a corpus of TED talks,
   and on LRS3's training text (Auto-AVSR paper, footnote to table 2). Any LRS3 test talk that is also in TED-LIUM was read by the
   language model, which flatters *every* LRS3 number, with or without context. This applies to the published Auto-AVSR numbers too.
   (b) True context is the best case; with Hush's own output the change is -0.7 (-2.2 to +0.8). The README says so further down; the feature list should too.
   (c) About 40 context and scoring variants were compared before this one was picked.
9. **ViSpeR adding guesses: -2.1 (-4.2 to -0.2).** One of about seven combinations tested; an interval that barely clears zero after seven
   tries is weak alone. The fresh 261 clips give the same size, and that is what makes it credible.
10. **MEAD numbers.** References are Whisper transcripts of actors reading a shared script, voted across actors. Good enough for before/after
    comparisons, not for absolute error rates. Training and test sentences are disjoint within a speaker; the script is shared across speakers.
11. **Confidence threshold (10% held back, 70% of their words wrong).** The threshold and the numbers both come from LRS3 clips; whether they are the same clips is not stated. Expect it
    to sit elsewhere on a webcam.
12. **"Harmless" worsening on other faces (20.3% → 27.4%).** Harmless only while one person uses the profile. Say so.

### Sign

Speed (0.94 s per sentence on the 4-core machine; exact cache), streaming equality, long-take and pause handling as described,
"brightening does not help", "an LLM without context does not help", and the negative results in general. They are stated with their conditions, and
several features carry "not measured on a Mac / on a webcam / by a person" next to them. That candour is better than the field's habit.

### What a fair comparison with published systems needs

- **The same clips for everybody.** The whole LRS3 test set, not a part of it; or, since its authors no longer distribute it, a set anyone can fetch, like this one.
- **Data out of the training domain.** Auto-AVSR goes from 19.1% on LRS3 to 38.6% on WildVSR and 45.5% on MV2LRS3; USR 2.0 Huge from 17.6% to 38.5%; FLARE's best from 13.2% to
  34.3%. A single LRS3 number says little about a webcam.
- **Equal conditions:** same crops (each model with the crops it was trained on), same text normalisation, language model or not, context or not, beam size, training hours, and time per sentence on stated hardware.
- **Intervals over speakers** and settings frozen before the test is opened once.
- **Silent speech, by people who did not build it.** No published system has an open-vocabulary sentence-level number on silent webcam video. Hush cannot claim to beat one, and nobody can claim to beat Hush. A claim
  needs several users, silent recordings, and the frozen test separate in time.

| System | LRS3 test (full) | Out of domain | Open weights | Can this data support "Hush is better/worse"? |
|---|---|---|---|---|
| LP-Conformer (2023) | 12.8% | not reported | no | no: cannot be run |
| FLARE-LLM 342M (NeurIPS 2026) | 13.2% (15.9% without LLM) | 34.3% WildVSR | see branch r6/flare | only if run on the same clips here |
| USR 2.0 Huge (ICLR 2026) | 17.6% | 38.5% WildVSR | yes | only if run on the same clips here |
| Auto-AVSR 3,448 h (2023) | 19.1% | 38.6% WildVSR, 45.5% MV2LRS3 | yes | yes: it is Hush's main model alone, see the baselines |
| Hush, two models | not measured on the full set (22.1% on clips 300-499) | this benchmark | yes | - |

Sources: arXiv 2303.14307, 2602.19316 (table 9), 2606.07259, 2610.19559 (table 2).
