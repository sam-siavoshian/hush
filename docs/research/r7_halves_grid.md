# Two halves on GRID: before or after the release?

Plan, 2026-12-24, written and pushed before any grafted clip was scored. Nothing below has been read but GRID's word times, the crops' mouth openness (for the check, run after this plan is pushed), and the time per clip (3 clips per reader, scores thrown away unread).
Code: `eval/r7_halves_grid.py`; tests on invented scores: `tests/test_r7_halves_grid.py`.

## The claim under attack

`docs/research/r7_alike.md` on main, "Two halves, result": on Lombard Grid (53 people, 824 clips) FLARE Large follows the letter that comes **after** the release (frames 1 to 9 from the closure), not the one before it (-6 to 0).
With the half after the release taken from a recording of the partner letter, the order turned to the partner (42.5%, 37.6 to 47.2); with the half up to it from the partner, it stayed with the clip's own letter (62.0%).
B/P alone missed by a hair (upper end 50.5); for D/T the place of the release could not be checked in the picture. One reader, one corpus. This repeats it on GRID with 33 other people and seven times the clips per person, and tries to break it.

## Recordings and donors

- The 20 cells per person of `r7_alike_grid.py` (cell = word before the letter x digit after it), B, P, D and T only: 2,640 clips, 2,639 with crops (one of s15 has no face). Their whole-clip scores are already stored (`r7_alike_grid.md`).
- **Donors:** for a clip of letter L in cell c, one other cell c' of the same person, the first by sha256(donor|clip|cell); the **twin** is that cell's recording of L, the **partner** that cell's recording of the partner letter
  (P for B, B for P, T for D, D for T). Twin and partner therefore have the same neighbouring words, the same person, and differ only in the letter.
- Time per clip, measured on 3 clips (one process): FLARE 8.9 s, Hush (both its models at once) 13.9 s. With 3 processes the main test (B/P, both readers) takes about 2.8 hours, so **all 20 cells are used**. If it ran slower, fewer cells
  would be taken, the first by the existing hash order (`--cells`). Every step appends to a file and resumes.

## Where frame 0 is

GRID has word times only. Frame 0 of a letter = the start of the letter word (its consonant) by GRID's times, **moved by the person's own median offset**, measured only on the **other** words that start with closed lips
(bin, place, blue, by, please; never the tested letter): for each such word the frame of smallest mouth openness within -4 to +8 frames of the word's start (openness = spread of grey values in the mouth's middle, as `eval/r7_alike.py`),
and its distance from the word's start. Frame 0 = int((letter start + offset) x 25).

**Check before anything is scored** (`python eval/r7_halves_grid.py check`, pictures only); both must hold, else nothing is scored and that is the result:
1. Held out: the offset measured on one half of a person's recordings (by hash) places the closure of the other half's closed-lip words with a **median residual within one frame, for each of the five words**.
2. On the tested B and P themselves: the most closed frame within -4 to +8 of frame 0 lies at frame 0 with a **median within one frame**.
Both are reported with the share of words within one frame. D and T: the tongue's release cannot be seen; frame 0 there means "the same offset after the word's start", nothing more.

**Check, result, 16:25 UTC (after the plan was pushed; no reader run): passes.** 5,807 recordings, 6,975 closed-lip words in 33 people. The closure comes 40 ms after the word's start (median over people; 0 to 80 ms by person).
Held-out median residual, frames: bin 0, place 0, blue 0, by +1 (the edge of the rule), please 0; within one frame 65 to 80% of the words. The tested B and P (1,316): most closed at frame 0 (median 0), within one frame 78%.

## What is scored

Per clip, film of 40 ms frames counted from frame 0, both ends included, the rest of the clip its own, nothing blended (`graft`); each variant once with the twin, once with the partner:

| Variant | Frames from the donor | Why |
|---|---|---|
| **upto** | -6 to 0 | the half up to the release (as on Lombard Grid) |
| **after** | 1 to 9 | the half after it (as on Lombard Grid) |
| **late** (control) | 9 frames from frame 10, or from the first frame after the letter ends (moved word times) in the clip and both donors, whichever is later | hides exactly the claim: the partner's film begins only when the letter is over |
| curve (if time allows) | from frame 3, 5 or 7 to 9 | where inside 1 to 9 the turn happens; "after" is the curve's point at 1 |

s = log p(sentence with the second letter of the pair) - log p(sentence with the first), attention decoder only, minus the **mean s of the same sentence read with the four foreign videos** (stored; as in `r7_alike_grid.md`). Per person: share of pairs
(one clip of each letter of the pair, same person, all cells) ordered by the clips' **own** letters. Mean over people, intervals by drawing people (10,000 draws).

## The decision, fixed now

**B/P alone decides** (the only pair whose place can be seen). Two tests, 97.5% each:

- "after" from the partner **wholly under 50%** and "upto" from the partner **wholly over 50%**: the letter the reader follows is the one after the release.
- The opposite: it is the one before. Anything else: not settled.
- A half whose **twin** version is not itself wholly over 50% could have shown nothing, and is reported that way instead of a verdict.
- **FLARE Large decides.** Hush's **second** model is the second reader and gets its own yes or no by the same rule. Hush's main model is shown, described only (it is read in the same pass).
- **D/T** beside it, 95%, described only, with what the rule would say.
- **Control** (late): it passes if the late film from the partner leaves the order **wholly over 50%** (97.5%). Twin minus partner for "late" is shown beside it (95%); if it lies above zero the control still passes, and how far it moves is said.
  If the control fails, a yes on "after" is withdrawn to "not settled": the partner's film would turn the order wherever it is put.
- **Curve** (named now; only if time allows after the main test, FLARE on B/P first): share by own letter with the partner's film from 1 (= "after"), 3, 5, 7 to 9, twin beside each. A curve, described; no claim of a single frame.
- No fitted slope anywhere. All numbers are reported, whatever they are.

The calculation was tried on invented scores first (`tests/test_r7_halves_grid.py`): with nothing to find it says "could have shown nothing"; with "after" planted it says AFTER and the control passes; with "upto" planted, BEFORE; with the partner
halves empty, "not settled"; with the partner's late film also turning the order, the control fails.

## r6/scout's attack and the answers, 2026-12-24 16:40 UTC, before any score

r6/scout (end of `docs/research/r7_related.md` on r6/scout 0b20eb8; counts from file names and word times, `eval/r7_scout_halves_check.py`) found the plan sound and asked for two changes and three rules. All are taken; they hold over anything above.

1. **Donor cell per half.** The letter lasts 5 to 6 frames and is over before frame 9 in 98 to 100% of clips, so "after" also replaces the start of the digit. For **"after", "late" and the curve** the donors' cell now has the **same digit** after the letter
   (exists for 80% of clips, else any cell as before); for **"upto"** it has the **same word before** (exists for all). First by hash; twin and partner from one cell as before. So each clip has two donor cells.
2. **Late control without the floor of 10:** it starts at the first frame after the letter ends (moved word times) in the clip and both of its "after" donors, 9 frames long. Mostly frames 7 to 15 (5 to 9 at the start), so it also covers
   frames that "after" replaces and asks whether the turn comes from the next word.
3. **Is frame 0 the same place for B and P?** (pictures only, `check`): most closed frame minus frame 0, mean B +0.60, P +0.43; per person B minus P **+0.17 frames (-0.03 to +0.38)**, 33 people. Described. The main table is shown
   a second time with only the clips whose own closure **and** both donors' closures lie within one frame of frame 0 (about 56% of the variants). **If only the full table says AFTER, the verdict is "not settled".**
4. **A word for failure:** "after" from the partner wholly **over** 50%, with its twin over 50%, reads **"Lombard Grid's result is not repeated"** (a planted case is in the tests).
5. The number of clips per variant and letter is printed; grafts that do not fit are counted there.

**Wording:** frame 0 is the most closed frame, not the release: the halves are "up to the closure" and "from just after the closure". A turn includes the moment the letter ends and the digit begins, so this test does **not** exclude the letter's
length; the tables with equal lengths in `r7_alike_grid.md` speak to that.

The table was run once on invented random rows for the real clips (all variants fit: B 659, P 660 each; with random scores every twin holds 50%, so "could have shown nothing"); the invented file was deleted.

## Order of work

1. Check (pictures). 2. This plan to r6/scout for one attack, answered here. 3. FLARE B/P, Hush B/P (main test). 4. FLARE D/T, Hush D/T. 5. Curve, FLARE B/P, then the rest if time allows.

## Limits known beforehand

- What a yes would **not** show: silent mouthing, fluent speech, or what in the picture it is. Letter names, spoken clearly, aloud, at the start of a stressed syllable.
- Times come from GRID's word times and an offset measured on other words; about a frame of scatter remains. Some of the clip's own release can survive in "upto" or leak into "after".
- The three readers share training data; Hush's second model is not an independent proof.
- Every graft has one cut at the half's edge; damage moves the order towards 50% and never past it, which is why "after" must go wholly **under** 50%.

My guess: AFTER for FLARE, and for Hush second too; the control passes; on the curve the turn sits early (by frame 3 most of it is gone).
