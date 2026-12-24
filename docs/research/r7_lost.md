# Does Hush know when it is lost?

Scripts and outputs (`eval/r7_lost_*.py`, `eval/r7_lost/`) are on branch r6/activity. Decision for the app, 2026-12-24: nothing is shown more loudly yet; training now prints how often Hush doubts the set-aside clips of its own user, silent mouthing included, and that decides.

## Result, 2026-12-24

**Yes, but it hardly says so.** With both Hush models (the default) the confidence it already computes separates badly read clips from well-read ones almost perfectly. "Not sure" is only shown for the worst of them.
A rule chosen on half the people passes the mark set beforehand on the other half. **But today's weak note "(low confidence)" marks nearly the same clips.** So no new detector is needed; the note has to be seen.

Bad = a clip with five or more wrong words in a row; well read = at most one word in ten wrong. 95% intervals over people. Half B = people not used for the choice, looked at once.

| Default, half B (22 bad, 23 well read, 51 in between) | bad clips marked | well-read clips marked | in between |
|---|---|---|---|
| Today: "Not sure" | 23% (6 to 50) | 0% | 12% |
| **Rule R3: five improbable words in a row** | **91% (78 to 100)** | **4% (0 to 15)**, 1 clip | 39% |
| Rule minus "Not sure" | **+68 (+40 to +88)** | +4 (0 to +15) | |
| Rule minus "low confidence" or worse (*compared afterwards*) | +9 (0 to +31) | -4 (-13 to 0) | -18 (-33 to 0) |

**With FLARE it fails:** the rule chosen there (a sentence confidence cut-off of -0.865, next to today's -0.87) catches 48% (28 to 78) on half B, today 43%. On half A it was 90%. So nothing changes for FLARE.

### 1. What today's app marks (all 258 clips)

| | Default: 75 bad, 62 well read | With FLARE: 63 bad, 77 well read |
|---|---|---|
| "Not sure" | bad 48% (30 to 66), well read 0% | bad 73% (55 to 88), well read 4% (0 to 10) |
| "low confidence" or worse | bad 85% (73 to 94), well read 6% (1 to 14) | bad 97% (92 to 100), well read 14% (7 to 24) |
| any picture warning | bad 28%, well read 13% | bad 30%, well read 12% |
| words marked doubtful, inside long stretches | 37% (30 to 46) | 37% (28 to 46) |
| words marked doubtful, right words | 14% (11 to 16) | 8% (7 to 10) |

(The 68 long stretches of `r7_long.md` came from 32-bit models; the app's 8-bit ones, used here, read slightly differently.) **The marked words are no help in long stretches:** two thirds of the wrong words there are not marked, because all sentences in the list are wrong in the same way. A person who only corrects marked words will miss them.
Picture warnings: turned, dark, face lost, frame rate; the jump warning could not be worked out from what was stored.

### 2. The rules

On half A the default's best rules catch 94% (R7, R8, R9), R3 92%, sentence confidence alone 87%. By the plan the simplest within 5 points of the best was taken: R3, the mean log-probability of the likeliest reading over its worst five words, both decoders, below -0.943. All nine are in `eval/r7_lost/A.txt`. Lip movement or repeated pictures add 2 points on A: not worth it.

In use, on this benchmark, R3 would speak up often: at 55% of the clips of half A and 43% of half B. In those 66% and 50% of the words are wrong, in the others 15% and 17%. 23 of 55 people would get it at more than half of their sentences.

### 3. What to say: "Probably wrong. Say it again."

- **"Your camera repeats pictures": not supported.** Repeated pictures mark 15% of bad clips in half A (0 to 40) and 14% in half B (0 to 45), against 3% and 0% of well-read ones. Same direction, intervals from zero. Today's own stutter warning may stay as it is.
- **"Open your mouth more": not supported.** Nothing here tests it; r6/flare found almost no gain from larger movements under noise.
- **Does saying it again help?** From r6/retake (354a586, counted from saved readings, not planned, clean video, aloud): after a bad first take (half the words wrong or more) the second has 25% of words wrong instead of 72% on easy sentences (CREMA-D), but 80% instead of 82% where nearly everything fails (Lombard Grid). Part of
  the first number is chance, because the takes were picked for being bad. Closest to our case, with only 6 people (MEAD, unsure first takes): the surer of two takes 6.3 points better (0.3 to 12.3).
- So: **say it once.** If the second take is marked too, do not ask a third time; for that person training is the way. That second half is a judgement, not a measurement: there are no repeats on webcam video.

### Proposal

Default reader only: keep `LOW_CONF` as it is (hold back), and turn the existing "(low confidence)" note at `MID_CONF` into a visible line, "Probably wrong. Say it again.", once in a row. No new detector. R3 is somewhat better than `MID_CONF` in the comparison above, but not by a clear margin, and that comparison came afterwards.

**Limits.** 22 bad clips by few people in half B; 1 of 23 false marks can truly be up to 15%. All speak aloud. Mouthing silently lowers confidence in general, so the line might then show at nearly every sentence; with a personal model the cut-offs may be off too. **Check on real silent use before it is switched on.** Nobody has reproduced this.
`eval/r7_lost_read.py`, `eval/r7_lost_table.py`, outputs `eval/r7_lost/`.

---

## Plan, written 2026-12-24 before any confidence of these clips was looked at

Benchmark dev part (258 clips, 55 people), the two halves of people of `r7_long.md` (A to design, B to test once). No sentences, no looks.

**Two readers, both as the app runs them** (beam 20, language model 0.15): the *default* (both Hush models) and the *FLARE option with both Hush models* (`--three-models`), whose 68 long stretches `r7_long.md` counted. Each is judged on its own long stretches (five or more words wrong in a row).
The default counts for the app; the other is shown because the question was asked about its 68.

**Bad** = a clip holding a long stretch. **Well read** = at most one word in ten wrong. Clips in between are counted apart: marking them is neither right nor wrong here.

**1. Today.** "Not sure" (sentence confidence below `quality.LOW_CONF`, held back until confirmed); the weaker "low confidence" (`MID_CONF`); words shown as doubtful (`wordnet.FLAG`); picture warnings that can be worked out from the stored clip (face lost, turned, jump, dark, low or stuttering frame rate).
Per clip: share of bad and of well-read clips marked. Per word: share of the *read* words inside long stretches and of right words marked as doubtful.

**2. Rules.** What the app already has, and nothing else:
 (R1) sentence confidence below a cut-off; (R2) the least certain five words in a row, by the word doubt it already computes; (R3) the same by the models' own word probabilities; (R4) the largest disagreement of the two models over five words in a row;
 (R5) small lip opening speed; (R6) share of repeated pictures; (R7) the best of R1 to R4 *or* R5; (R8) the best of R1 to R4 *or* R6; (R9) a weighted sum of confidence, R2, R4, R5 and R6 (logistic regression).
Every cut-off is the one that catches most bad clips in half A while marking at most 5% of A's well-read ones. The best on A goes to B; the simplest one within 5 points of the best is taken instead if there is one. **B is looked at once for that rule and today's marking.** All rules' numbers on A are listed.

**Pass:** at least 80% of the bad clips caught and at most 5% of the well-read ones marked, on B. **If the chosen rule is not better than today's "Not sure" by an interval above zero at no more false marks, nothing changes.**

**3. What to say.** "Say it again" unless there is evidence for more. "The camera repeats pictures" only if repeated pictures mark bad clips on both halves. "Open your mouth more" only with evidence that it helps, which this data cannot give (r6/flare found almost no gain under noise).
Whether saying it again helps at badly read sentences is asked of r6/retake; the benchmark has no repeats.
