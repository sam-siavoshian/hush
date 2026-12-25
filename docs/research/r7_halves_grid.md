# Two halves on GRID: before or after the release?

*Code, tests and scores named here are on the branch `r6/corrector`; the attacks are in `r7_related.md` on `r6/scout`.*

Plan, 2026-12-24, written and pushed before any grafted clip was scored. Nothing below has been read but GRID's word times, the crops' mouth openness (for the check, run after this plan is pushed), and the time per clip (3 clips per reader, scores thrown away unread).
Code: `eval/r7_halves_grid.py`; tests on invented scores: `tests/test_r7_halves_grid.py`.

**Times.** Times written earlier in this document were ahead of the commits that contain them (by 1 to 45 minutes); each was replaced by its commit and the commit's time (UTC) in 2ffcefd and the commit after it. The order of the steps was not affected: every plan and rule was pushed before what it governs was computed.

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

**Check, result (commit 2080fb8, 16:23:44 UTC; run at 16:23:36, after the plan was pushed in 5d22533 at 16:23:31; no reader run): passes.** 5,807 recordings, 6,975 closed-lip words in 33 people. The closure comes 40 ms after the word's start (median over people; 0 to 80 ms by person).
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

## r6/scout's attack and the answers (commit 19c5794, 2026-12-24 16:26:50 UTC), before any score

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

## Result, main test (B/P) (commit e4fb056, 2026-12-24 19:16:18 UTC)

Scored from 16:27:04 UTC (the scores file's creation time; 14 seconds after 19c5794 was committed) to 19:15 (`date -u` in the run's log); all 20 cells, 1,319 B/P clips in 33 people, by the rules above, unchanged. Share of pairs ordered by the clips' own letter, mean over people, 97.5% intervals by drawing people.
Grafts that fit: upto B 657, P 655; after B 658, P 657; late B 658, P 657 (the few left out run past the clip's edge).

| Reader | Half | From the twin | From the partner |
|---|---|---|---|
| **FLARE Large** (decides) | upto (-6 to 0) | 73.3% (69.3 to 77.0) | 69.2% (65.2 to 73.0) |
| | after (1 to 9) | 69.2% (65.2 to 73.2) | **38.2% (33.3 to 43.1)** |
| | late (control) | 78.4% (75.3 to 81.6) | 78.6% (75.1 to 82.0) |
| **Hush second** (own yes or no) | upto | 69.7% (65.4 to 73.8) | 64.4% (59.7 to 69.0) |
| | after | 66.0% (61.7 to 70.2) | **37.3% (33.0 to 41.5)** |
| | late | 72.0% (68.4 to 75.7) | 71.5% (66.8 to 75.9) |
| Hush main (described) | upto | 70.8% (67.2 to 74.4) | 65.0% (61.0 to 69.0) |
| | after | 66.2% (62.8 to 69.7) | 35.9% (32.2 to 39.4) |
| | late | 69.8% (66.0 to 73.5) | 71.5% (66.6 to 76.4) |

Late, twin minus partner (95%): FLARE -0.1 points (-1.9 to +1.7), Hush second +0.5 (-2.4 to +3.5), Hush main -1.7 (-3.7 to +0.4). The partner's film after the letter has ended does not move the order.

Only clips whose own closure and both donors' closures lie within one frame of frame 0 (r6/scout rule 3; upto B 364, P 371; after B 348, P 381; 30 to 32 people):

| Reader | upto, twin / partner | after, twin / partner | late, twin / partner |
|---|---|---|---|
| FLARE Large | 72.8 / 70.2 (65.4 to 74.7) | 67.5 / **37.2 (31.2 to 43.3)** | 78.3 / 79.1 |
| Hush second | 68.8 / 65.3 (59.8 to 70.4) | 65.4 / **39.8 (33.6 to 46.9)** | 70.4 / 71.4 |
| Hush main | 69.8 / 65.0 (60.0 to 70.2) | 66.4 / 36.9 (31.8 to 42.0) | 70.3 / 72.9 |

**Verdicts, by the rule fixed before scoring:**
- **FLARE Large: AFTER.** The 40 ms frames from just after the closure (1 to 9) decide which of B and P it reads; the frames up to the closure do not. Same in the restricted table. Control passes.
- **Hush second: AFTER**, its own yes, by the same rule, full and restricted table. Control passes.
- Hush main (described): the same picture, AFTER by the rule.
- So Lombard Grid's result **is repeated** on GRID with 33 other people, and here B/P alone clears the bar (on Lombard Grid it missed by a hair).

Described, not part of the rule: the partner's half up to the closure is not empty. It lowers the order by 4 to 5 points against the twin for every reader (FLARE 73.3 to 69.2, Hush second 69.7 to 64.4), and 2.6 to 4.8 in the restricted table;
it never comes near 50%. Most of what tells B from P to these readers lies in frames 1 to 9 from the closure, a little before it.

What this does **not** show: silent mouthing, fluent speech, or what in the picture it is (opening, lips, voicing, a different length; frames 1 to 9 also hold the letter's end and the digit's start, so the letter's length is not excluded).
Letter names spoken clearly, aloud; one sentence frame; the three readers share training data, so Hush's second model is a second reader, not an independent proof. D/T and the curve follow below when scored.

## Follow-up A: the letter's length (rule written and pushed before it is computed; commit 3f442d3, 2026-12-24 19:18:03 UTC)

Asked by the coordinator after the B/P result. No new reading: the stored "after" scores only (`python eval/r7_halves_grid.py length`; tests on invented scores in `tests/test_r7_halves_grid.py`).

- **Length** of a letter = its word's length in GRID's word times, in 40 ms frames. GRID's word times come from the **sound**, not the picture.
- A clip counts in "after" only if **both** of its "after" donors (twin and partner) have letters within **one frame** of its own length. In ordering pairs, only pairs whose two clips are also within one frame of each other count.
  Clips per letter, pairs and people are printed.
- **Rule** (97.5%, B/P; FLARE Large decides, Hush second its own answer, Hush main described):
  "after" from the partner wholly **under** 50% with its twin wholly **over** 50% = **"not merely the letter's length"**; the partner's interval holds 50% = **"not settled"**; the partner's interval wholly over 50% =
  **"length can carry it"** (with lengths matched, the partner's frames no longer turn the order). A twin not wholly over 50% = "could have shown nothing".
- **Beside it, described (95%):** the clips whose partner donor's length points the **wrong way** (a P donor shorter than the B clip, a B donor longer than the P clip), all pairs among them, no length match.
  If the order still turns there, that is the strongest form.
- What it still does not exclude: length measured in the sound is not the length the mouth shows; and a donor's matched length says nothing about how far its mouth opens.

**Result A (commit 265ee93, 19:18:32 UTC; rule above, unchanged).** The rule was pushed 29 seconds before this result was committed. It was computed on stored scores, first at 19:18:08, after the push; it had not been computed before by anyone in this work (the length tables of `r7_alike_grid.md` are on whole clips, not on grafts). By GRID's times P is the longer letter: mean 5.67 frames against B 5.17 (median 5.75 against 5.0; 660 and 659 clips).
With lengths matched: clips B 253, P 278; 1,883 pairs; 33 people.

| Reader | From the twin | From the partner | Verdict |
|---|---|---|---|
| **FLARE Large** (decides) | 72.3% (65.8 to 78.6) | **41.0% (33.0 to 48.3)** | **not merely the letter's length** |
| **Hush second** (own answer) | 67.7% (59.6 to 75.4) | **36.5% (27.6 to 45.8)** | **not merely the letter's length** |
| Hush main (described) | 65.6% (58.9 to 72.7) | 32.5% (26.3 to 38.8) | the same, by the rule |

Wrong way, described (95%; clips B 178, P 171: the partner donor's letter is the "wrong" length for a length reader): FLARE twin 66.0% (57.8 to 74.0), partner **39.8% (33.0 to 46.6)**; Hush second 59.1 / **40.7% (33.5 to 48.1)**;
Hush main 66.9 / 32.1% (25.7 to 39.1). The order still turns where the partner's length points the other way: the strongest form, described.
So the turn from frames 1 to 9 is **not merely** the letter's length as GRID's sound-based times measure it. Not excluded: a length the mouth shows that the sound times miss, and how far the mouth opens.

## Follow-up B: what in the picture, plan (before any region is scored; commit f6baf4c, 2026-12-24 19:20:59 UTC)

Asked by the coordinator; goes to r6/scout for one attack, and is scored only after D/T and the curve. Code: `score <reader> regions`, then `regions` (`eval/r7_halves_grid.py`); tests on invented scores in `tests/test_r7_halves_grid.py`.

**Grafts.** Frames 1 to 9 from the closure, the same donors as "after" (same digit after the letter where it exists), but only a **region** of the 96x96 crop comes from the donor, the rest of those frames stays the clip's own. Twin and partner get the very same seam.
Each region twice: **only the region** from the donor (`r_`), and **everything but the region** from the donor (`x_`). The whole crop from the donor is the check, and it is already scored: it is "after" above (FLARE twin 69.2%, partner 38.2%).

**Regions**, fixed boxes (the crops are aligned), chosen from the mean crop and from where it moves over time (400 crops by hash; pictures only, no reader). The lips move (spread over time above 8 grey levels) in rows 38 to 54, columns 22 to 72:
1. **lips**: rows 36 to 55, columns 18 to 77 (the lips and the opening, with a margin);
2. **below**: rows 56 to 95, all columns (from the lower lip's edge to the crop's bottom: jaw and chin; where the chin ends inside the crop is not measured);
3. **rest**: everything else (cheeks, the upper lip's area up to the nose, the sides of the mouth's rows). The three cover the crop exactly once (a test checks it).

**Tests and the correction.** Per reader, **6 tests**: for each region, (a) only the region from the partner leaves the order **wholly under 50%**, and (b) everything but the region from the partner leaves it **wholly over 50%**.
Bonferroni: each interval at **99.17%** (1 - 0.05/6), as 97.5% was 1 - 0.05/2 for the two tests of the main rule. FLARE Large decides; Hush second gets its own answer by the same rule; Hush main described.

**Verdict per region** (a test whose twin is not wholly over 50% could have shown nothing):
- (a) and (b): **carries the letter**; (a) only: **turns it, not alone**; (b) only: **needed, not enough**;
- (a)'s partner wholly over 50% and (b)'s partner wholly under 50%: **does not carry it**;
- anything else: **not settled**. Named now as a likely answer: a patch moved onto a jaw that opens differently makes a picture that cannot exist, and the readers may simply be hurt by it.

**The traps, and why the rule is one-sided against them.** Seams cost twin and partner alike. A mismatch in opening costs the partner more, but damage moves the order towards 50% and never past it. So damage can turn "carries" into "not settled", never the reverse:
(a) needs the partner wholly **under** 50%, (b) needs it wholly **over** 50%, and damage pulls both towards 50%. Beside the table, described (95%): only the clips whose partner differs in mouth opening over frames 1 to 9 no more than the median twin does
(mean absolute difference of the openness measure above).

**Cost**: 12 readings per clip, twice the main part: about 2.2 h for FLARE and 3.4 h for Hush with 3 processes, B/P only, all 20 cells; resumable, in steps under 2 h.
**What a yes would still not show**: which movement inside the region (opening, rounding, the lips' shape or their edge), silent mouthing, or fluent speech.

My guess: lips "turns it, not alone" or "carries the letter"; below and rest "not settled" or "does not carry it".

### r6/scout's attack on B and the answers (written 19:24 UTC by `date -u`; no region scored)

r6/scout (end of `docs/research/r7_related.md` on r6/scout 6e08bb2) asked for one change and three small ones. All are taken; they hold over anything above in B.

1. **Test (b) was not safe against damage.** The frames up to the closure and after 9 stay the clip's own and know something (the partner's half up to the closure costs 4 to 5 points). A patch too odd to read could leave the reader falling back on that rest,
   so the order would lie over 50% with the region doing nothing. **Added: "blank"**, frames 1 to 9 all the clip's own frame 0, no donor (13 readings per clip, not 12): what the rest of the clip knows.
   (b) now needs "all but the region from the partner" wholly over 50% **and wholly above blank**, as a paired difference per person, at the same 99.17%. The same for the "over 50%" half of "does not carry it". Test (a) is unchanged: the partner's letter can only come from the partner's film.
2. **Names.** (a) and (b): **"outweighs all the rest, both ways"**; (a) only: **"turns it; whether it also holds it is not shown"**; (b) only: **"holds it, does not turn it"**; "does not carry it" and "not settled" as before.
3. **One box for 33 mouths** (pictures only, computed before any region is scored). Per person, from 20 B/P crops by hash, the rows moving by more than 8 grey levels (mean over columns 18 to 77). The run of such rows through the mouth's middle (row 46),
   the **mouth band**, lies inside rows 36 to 55 for **all 33 people** (narrowest 43 to 48, widest 36 to 55; per person in the `regions` printout). So the rule's table without the people whose mouth leaves the box is the full table.
   Other moving rows, apart from the mouth band, exist in 19 people: rows 3 to 24 (around the nose, inside "rest") in 19, and rows 84 to 95 (the chin's edge, inside "below") in 2. The table is also shown, described, without those 19.
   The rule: a verdict on any region that does not hold without the people whose mouth band leaves the box is "not settled" (none leave, so it cannot bite here).
4. **Word:** the "lips" region is **the mouth (lips and what shows between them: teeth, tongue)**.

Cost with blank: about 2.4 h for FLARE and 3.7 h for Hush, in steps under 2 h. Tests on invented scores: falling back on the rest of the clip is not read as "holds it" (`test_regions_holding_only_by_falling_back_is_not_a_yes`).

### Result B (FLARE scored up to 01:24 UTC, Hush 01:24 to 05:19 UTC, by the run's log; written 05:20 UTC by `date -u`)

B/P, 1,319 clips, 33 people, all 20 cells; intervals 99.17% (6 tests), bootstrap over people. Per cell: partner from the donor (the other letter), twin (the same letter), and blank (frames 1 to 9 = the clip's own frame 0).
The whole crop from the partner is "after" above (FLARE 38.2%). Four clips whose graft did not fit have no region reading. No mouth band leaves the box, so the rule's table without leavers is the full table.

**FLARE Large (decides).** Blank 62.4% (57.7 to 67.4).

| region | only it from the partner | minus blank | all but it from the partner | minus blank | verdict |
|---|---|---|---|---|---|
| mouth | 53.4% (48.1 to 58.4) | -9.1 (-14.4 to -3.8) | 60.5% (56.2 to 65.1) | -1.9 (-6.4 to +2.8) | **not settled** |
| below | 64.8% (60.8 to 69.0) | +2.3 (-2.1 to +6.9) | 47.8% (42.8 to 52.7) | -14.7 (-20.2 to -9.0) | **not settled** |
| rest | 77.1% (72.9 to 81.0) | +14.7 (+10.7 to +18.1) | 42.0% (36.9 to 47.1) | -20.4 (-26.0 to -14.5) | **does not carry it** |

Twins, all wholly over 50%: mouth 69.8 and 66.1, below 70.2 and 66.9, rest 77.4 and 67.2 (only it, all but it).

**Hush second (its own answer), same verdicts.** Blank 59.0% (54.6 to 63.0).
Mouth: only it 51.6% (47.3 to 56.1), minus blank -7.4 (-11.7 to -3.3); all but it 56.6% (52.3 to 60.9), minus blank -2.4 (-6.6 to +2.3): **not settled**.
Below: 63.3% (58.9 to 67.9), +4.3 (+0.1 to +8.8); 47.9% (43.3 to 52.4), -11.1: **not settled** ("does not carry it" also needs all but it wholly under 50%).
Rest: 69.0% (65.4 to 72.6), +10.0 (+6.3 to +13.6); 42.2% (37.8 to 47.0), -16.8: **does not carry it**.

**Hush main (described), same verdicts.** Blank 58.6%. Mouth 53.9% and 54.9% (neither differs from blank); below 60.0% and 46.2%; rest 70.1% and 40.4%.

**Described tables (95%).**
- Without the 19 people with another moving row (14 people): FLARE all three not settled (rest: all but it 43.9%, 35.7 to 51.4, crosses 50% with 14 people); Hush second the same; Hush main keeps rest at "does not carry it".
- Partner's mouth opening within the median twin's mismatch (2.0 grey levels; 621 clips): FLARE mouth only it 51.6%, all but it 58.4%; below 67.0% and 47.8%; rest 77.9% and 44.0%. Hush second mouth 56.4% and 58.1%. A matched opening does not move the mouth's numbers to a verdict.

**What it says.** No region alone turns the order or holds it by the rule. The cheeks and nose do not carry the letter (all three readers). The partner's mouth alone pulls FLARE and Hush second clearly below blank (by 7 to 9 points) but not wholly under 50%. The clip's own mouth among the partner's other frames does not lift the order above blank.
What turns it whole is the partner's whole crop ("after", 38.2%), more than any one region. **The mouth and what lies below it, both from the partner** (= all but "rest"), do turn it, in all three readers: FLARE 42.0% (36.9 to 47.1), Hush second 42.2% (37.8 to 47.0), Hush main 40.4%.
The mouth alone does not. Read as described: the letter in frames 1 to 9 is carried by the mouth and the jaw below it together; the seam or the odd picture a patch makes may also cost the mouth's test, as named in the plan.
**Blank is a low floor.** A donor's "rest" lifts twin and partner alike to about 77% (FLARE), 15 points over blank, so frozen frames cost the readers something on their own; the minus-blank columns compare against that floor.
My guess (mouth "turns it" or "outweighs") was wrong: by this rule it is not settled.

## D/T, described only (95%; scored 19:15 to 21:53 UTC by the run's log; written 21:56 UTC)

1,320 D/T clips, 33 people. Grafts that fit: upto D 648, T 653; after D 651, T 656; late D 651, T 656. Frame 0 for D and T means only "the person's offset after the word's start": the tongue's release cannot be seen.

| Reader | upto, twin / partner | after, twin / partner | late, twin / partner |
|---|---|---|---|
| FLARE Large | 72.5 / 66.1 (60.8 to 71.6) | 69.4 / **36.7 (33.0 to 40.5)** | 79.0 / 79.1 |
| Hush second | 70.7 / 65.3 (60.6 to 70.1) | 67.7 / **42.4 (38.8 to 45.9)** | 76.5 / 74.8 |
| Hush main | 71.4 / 63.9 (59.8 to 68.1) | 70.5 / 42.8 (38.9 to 46.4) | 76.0 / 74.2 |

Late, twin minus partner: FLARE -0.1 (-1.8 to +1.4), Hush second +1.7 (+0.1 to +3.4; the control still passes, the late film moves it by 1.7 points), Hush main +1.8 (-0.3 to +4.0).
**As the rule would read: "not settled"** for all three. The full table looks like B/P (AFTER), but r6/scout's rule 3 asks the same of the clips whose recipient, twin and partner close their **lips** within one frame of frame 0;
for D and T few do (D 54, T 53 clips, 13 to 14 people), and there the intervals are wide (FLARE after from the partner 43.0%, 23.3 to 63.5). The closure of the lips is not the place of a D or a T, so that table says little here; the rule is kept as written.
Described: with D or T from the partner in frames 1 to 9 the order turns in the full table for all three readers, by 25 to 33 points against the twin.

## Curve, FLARE Large, B/P, described (95%; scored 21:53 to 22:59 UTC by the run's log; written 23:00 UTC)

The film from the twin or the partner from frame s to 9, the rest of the clip its own; 1,319 clips, 33 people. s = 1 is "after" above.

| From frame | Twin | Partner | Twin minus partner |
|---|---|---|---|
| 1 ("after") | 69.2% | 38.2% (33.3 to 43.1) | 31.0 points |
| 3 | 71.3% | 58.8% (54.8 to 62.7) | 12.5 points |
| 5 | 77.3% | 76.7% (73.6 to 79.8) | 0.6 points |
| 7 | 80.0% | 80.0% (76.9 to 83.0) | 0.0 points |

Described, no claim of a single frame: most of the turn comes from frames 1 and 2 after the closure (80 ms), some from 3 and 4, almost none from 5 on. My guess beforehand ("by frame 3 most of it is gone") holds: about 60% of it is gone by frame 3, all of it by 5.
Frames 5 to 9 from the partner hold the end of its letter and the start of the digit (the same digit in 80% of clips) and do not move the order; so what turns it lies in the first 160 ms after the closure, not in the passage into the digit.

## Order of work

1. Check (pictures). 2. This plan to r6/scout for one attack, answered here. 3. FLARE B/P, Hush B/P (main test). 4. FLARE D/T, Hush D/T. 5. Curve, FLARE B/P, then the rest if time allows.

## Limits known beforehand

- What a yes would **not** show: silent mouthing, fluent speech, or what in the picture it is. Letter names, spoken clearly, aloud, at the start of a stressed syllable.
- Times come from GRID's word times and an offset measured on other words; about a frame of scatter remains. Some of the clip's own release can survive in "upto" or leak into "after".
- The three readers share training data; Hush's second model is not an independent proof.
- Every graft has one cut at the half's edge; damage moves the order towards 50% and never past it, which is why "after" must go wholly **under** 50%.

My guess: AFTER for FLARE, and for Hush second too; the control passes; on the curve the turn sits early (by frame 3 most of it is gone).
