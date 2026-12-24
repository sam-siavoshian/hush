# Do P and B look alike? Replication on the original GRID corpus

Plan, 2026-12-24, written and pushed before any video was read or scored. The question and the method are those of `docs/research/r7_alike.md` on main (f4aa1d3), where finished lip readers, never trained for it,
ordered letter names B against P and D against T on Lombard Grid in 69 to 74% of pairs (50% is chance; 54 people, about four recordings per letter and person). Here: other people, another camera, and much more
data per person. Code: `eval/r7_alike_grid.py`, which uses main's `eval/r7_alike.py` unchanged for cropping, scoring and the foreign videos.

**What a yes would answer:** it holds for other people and another camera. With the extra data per person, also: do people differ, are some mouths readable and others not?

## Plan 2, 2026-12-24 07:40 UTC: the choice of recordings changed after r6/scout's check; no video scored, nothing read but file names

r6/scout (`eval/r7_scout_grid.py`, end of `docs/research/r7_related.md` on r6/scout e798797), counted from file names and the authors' word times only:
1. **Same first word is not enough in GRID.** Among plan 1's same-first-word pairs the other words still order B/P in 90% and D/T in 83%. Foreign videos take language off, but the word *before* the letter and the digit *after* it
   touch the letter on the lips; that is sight and no foreign video removes it.
2. 9 of 33 people had no same-first-word pair for D/T, so plan 1's main number would have rested on 24 people.
3. "Do people differ" as planned would find a true spread of 10 points between people in about 22% of cases (simulation with invented scores).

**What changes (this replaces the choice and the main number of plan 1; everything else stays):**
- **Cells** = word before the letter (AT BY IN WITH) x digit after it. Every person has at least 22 cells (up to 28) that hold all of B, P, D and T (checked here too). Per person the first 20 such cells by sha256(grid-cell|person|cell);
  from each, one recording of every letter of the plan the cell holds, the first by hash. So B, P, D and T have **exactly the same neighbours on both sides** (checked: identical), 20 of each per person, 660 each in all.
  M, N, Q, U, S, X come from the same cells where they exist (95 to 97 per person), for the foreign videos and the controls. 5,808 recordings, all 33 people. Crops already made under plan 1 are kept where the same recording is chosen (1,652).
- **Main number:** all pairs of one person (20 x 20 = 400 for B/P and for D/T), own minus foreign, mean of B/P and D/T per person, mean over people, 95% interval by drawing people. FLARE Large counts; a yes needs the whole interval above 50%.
- Beside it: same-first-word pairs only; same-cell pairs only.
- **The first word and, for B/P, the colour stay uneven** (first word orders 74/81%, colour 62% by r6/scout). Check: within ONE letter, Spearman of s against the log odds that first word and colour give for the partner letter
  (naive Bayes from the file names of the *other* people), per person and letter, averaged; mean over people with a 95% interval. If it holds zero, the giveaway is not used.
- **Do people differ:** halves split by **cell** (by hash), Spearman of the two halves' voicing rates over people, 95% interval by drawing people; with 20 cells r6/scout's simulation finds a 10-point spread in 92% of cases.
  Each person's own interval (drawing cells) is description.
- **Length:** clip length stays as a control (it probably cannot fail: clips are about 3 s). Beside it, as description only, the letter's length by the authors' word times (r6/scout: 76% B/P, 79% D/T by sound).
  alignments.zip numbers its folders otherwise than the videos for 19 people; it is matched by sentence name, which is unique.
- **The Lombard number to compare with** is main's same-person, same-first-word result: 75.0% for B/P and 75.0% for D/T (FLARE), not 69 to 74%.

## Data (plan 1; the choice of recordings is replaced by plan 2 above)

- **GRID** (Cooke, Barker, Cunningham and Shao 2006), Zenodo record 3625687, **CC BY 4.0** (checked on the record 2026-12-24), open access, no login or click: 33 talkers (s1 to s34; s21 has no video), 1,000 sentences each,
  "bin blue at B nine now", one front camera, plain voice, 25 frames a second. Fetched from Zenodo only, one talker's zip at a time (about 400 MB), deleted after cropping. Nothing of it goes into the repository:
  only counts and scores, no pictures of faces.
- **Which recordings, fixed by hash before any video is opened:** per person, letter (B P D T M N Q U S X) and first word (BIN LAY PLACE SET) at most 5 recordings, the first 5 by sha256(person|name). That is at most 20 per letter and person,
  spread over the first words so that pairs with the same first word exist. 4,028 recordings in all. GRID marks no sentence as wrongly spoken; all are used. Broken or faceless videos are skipped and counted.
- **Order of people,** by sha256: s23 s12 s5 s25 s22 s3 s13 s34 s29 s7 s17 s20 s9 s11 s31 s6 s33 s8 s14 s16 s10 s28 s1 s18 s15 s32 s2 s24 s19 s27 s4 s30 s26. All 33 are planned. If time or disk runs out, the first N in
  this order count and the rest are not used; that will be said.

**GRID's first word gives the letter away too, and more than Lombard Grid's** (counted from file names only, whole corpus, BIN / LAY / PLACE / SET):

| letter | BIN | LAY | PLACE | SET |
|---|---|---|---|---|
| B | 60 | 324 | 575 | 361 |
| P | 224 | 551 | 449 | 96 |
| D | 419 | 562 | 264 | 75 |
| T | 264 | 75 | 419 | 562 |

So every number below uses **only pairs with the same first word**, as main's check did. In the chosen recordings: B 50/95/164/101, P 76/150/120/50, D 114/159/85/50, T 85/50/114/159; about 35 same-word pairs per person for B/P and for D/T.

## Readers, nothing trained

- **FLARE Large counts** (lips stream only, as on main; `hush.flare_get`, the authors' pinned checkpoint), if this machine holds it, else Hush's second model counts. Beside it: Hush's main and second model.
- **Does any reader's paper list GRID as training data?** Checked before scoring: no. FLARE (arXiv 2610.19559, section 4.1 and appendix B): pre-training on LRS2, LRS3, VoxCeleb2-English, AVSpeech-English and AVYT-talking,
  fine-tuning on LRS3 or the same pre-training hours, Whisper-Large-v2 as teacher and for transcripts; tested on LRS2, LRS3 and WildVSR. Auto-AVSR (arXiv 2303.14307; Hush's models): LRS2, LRS3, VoxCeleb2, AVSpeech, LRW for the front-end.
  GRID is not named in either paper or its references. What Whisper was trained on is not stated, but it hears sound only.

## Scoring and the numbers, fixed now

As main: s = log p(sentence with the second letter | video) - log p(same sentence with the first letter | video), attention decoder only. Language is taken out by subtracting the mean s of the same sentence read with **four foreign videos**
of the same person whose letter is from another family (B P D T are one family; foreign videos chosen by hash, main's code).

- **Main number:** per person, the share of pairs (one recording of each letter, same person, **same first word**) ordered rightly, for B/P and for D/T; the mean of the two; then the mean over people with a **95% interval by drawing people**.
  FLARE Large. A yes needs the whole interval above 50%. An interval that holds 50% means "smaller than its upper end", not "alike".
- B/P and D/T alone, 97.5% each.
- **Controls:** B/D and M/N must be near 100% (the pipeline works). The null column, one foreign video minus the mean of the other three, must hold 50%. **Clip length alone** (number of frames) must hold 50%.
  Also shown: own video alone, foreign videos alone, all first words (main's first table), Q/U and S/X.
- **Do people differ?** (a) Each person's recordings are split in two halves by hash; the voicing rate of the halves is correlated over people (Spearman, 95% interval by drawing people). A correlation whose interval lies above zero means
  people differ in a way that repeats. (b) Each person's own 95% interval, by drawing that person's recordings: how many lie wholly above 50%, hold it, or lie below. (b) is description, (a) decides.
- Nothing is fitted, no threshold is chosen. All three readers are shown; FLARE counts.

## Limits known beforehand

- The readers share training data; three yeses are not three proofs.
- Letter names spoken clearly at the start of a stressed syllable; not "bat" against "pat" in fluent speech.
- About 35 same-word pairs per person per letter pair: enough for the main number, thin for a single person's own interval; that is why (a) decides.
- GRID's videos are older and of lower resolution (360x288, MPEG-1) than Lombard Grid's.

My guess, before anything: FLARE about 65% on the main number (lower than Lombard because of the picture), people differ (a) weakly.
