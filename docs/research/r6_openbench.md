# An open lip-reading benchmark, and an audit of our own claims (round 6)

Question: how good is Hush on data that anyone may use and check? LRS3 is no longer distributed, and Hush was tuned on parts of it.

Status: dev is usable; report and sealed are being completed; the results section follows when they are frozen.

## What is in it

Sentences of 1.3 to 10 s, one person speaking aloud to a camera, cut from video published by its makers:

| Source | Licence, as stated by the maker | Kind |
|---|---|---|
| FOSDEM 2021, held online (video.fosdem.org/2021) | CC BY 2.0 Belgium (page footer) | webcams at home |
| NASA Image and Video Library, 2020 onwards, without astronauts | public domain; NASA asks for credit and that nothing implies its endorsement | studio, field, video calls |

This repository holds no video and no pictures, only links (for NASA a hash of its id, since NASA puts names in file names), times, text and three 8x8 grey thumbnails per clip to recognise the
source. Speakers are numbered; their names are on the linked pages. Wikimedia Commons (429) and CDC, NIH, NOAA, State (403) refused
automated requests and were left alone. The lip models' training sets (VoxCeleb2, AVSpeech) were collected before 2020, so these recordings cannot be in them.

`eval/openbench/dev.jsonl` and `report.jsonl` list the clips. For the sealed part only a hash is published. No speaker and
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

**Not real-life accuracy.** Agreement of recognizers leaves out rare words (under 10 uses per million): 45% of the left-out sentences
have one, against 17% of those kept at first and 20% after the third recognizer. Length and speed hardly differ (12.5 against 13.5 words, 2.5
against 2.6 words per second). `score` prints WER with and without a rare word. Other limits: everybody speaks aloud; FOSDEM speakers are
mostly men, many are not native speakers, and they talk about software; recognizers drop "um", so a few references may miss one.

## Use

    python eval/openbench.py fetch --split dev
    python eval/openbench.py decode --split dev --setup both     # or main, second
    python eval/openbench.py context RUN.jsonl                   # --context with the true text before
    python eval/openbench.py score RUN.jsonl
    python eval/openbench.py compare BASE.jsonl NEW.jsonl

Rebuild: `eval/r6_openbench_sources.py`, `_build.py`, `_split.py`; checks: `_verify.py`, `_selection.py`, `_smooth.py`.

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

7. **Two models voting (24.7% → 23.1% on 400 clips).** Holds on both halves, so I believe the sign. No interval is given; add one. The second model's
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
