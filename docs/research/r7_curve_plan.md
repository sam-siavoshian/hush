# Second attack on the curve: plan, pushed on 2026-12-24 before any run

The first test is in [r7_idea_people.md](r7_idea_people.md). **That a small loss of evidence costs many words is known from people (Boothroyd and Nittrouer 1988).** Tested here is whether one number, x, taken at the first stage of a lip model, is enough to
say how many words will be wrong.

**x** as before (ABX on word shapes, words of seven other people as the ruler), now without drawing words at random: all pairs, ruler of 60 clips per person, computed with the first stage of *the reader in question*.
**y**: words wrong, capped at 100. **One lip model at a time** (beam 10, language-model weight 0.15), because x belongs to one first stage. So the curve is measured anew. S03, S04, S07: 25 test clips each. W01 to W04: all their test clips.

**The curve:** a logistic from 0 to 100, fitted only to the main model on S03, S04, S07, untouched and blurred to 20, 14, 10, 7 and 5 pixels (18 points). Nothing below is ever used to fit it.

| | what | limit |
|---|---|---|
| 1 | *Other damage*, main model, S03 S04 S07: contrast times 0.3, 0.1, 0.04 (then 8 bit); every 3rd, 5th, 8th frame held; mouth 0.7, 0.5, 0.35 times as large (27 points) | Each kind on its own: mean distance from the curve over 15 points **kills "one number" for that kind**. If two of three kinds fail, the curve is a curve of blur and no yardstick. Points with x and y both within 3 of the untouched picture do not count, since they cannot fail; a kind with fewer than 3 counted points is "not tested" |
| 2a | *Another reader*: the second model alone, untouched and blurred to 14, 10, 7 pixels, and W01 to W04 (16 points) | Mean distance over 15 points kills "one curve for all readers" |
| 2b | *A trained reader*: the main model trained on W01 to W04, each on its own test clips | The share of the fall in words wrong that the curve predicts from the rise in x, sum over the four. Half or more: training works through x. Less than half: it works another way |
| 2c | Beside it, not decisive: only the trained first stage, the rest as it was | Shows where the gain sits |
| 3 | *Prediction*: words wrong per +1 point of x at 50% wrong, 95% interval from drawing clips again within people; also per person | No limit |

**What I expect.** 1: blur-like for contrast; dropped frames and a smaller mouth less sure, one of the three may fail. 2a: stays on the curve. 2b: **it leaves the curve**: x rises, but explains less than half of the fall, because training fits the first stage to the
later stages and x is measured with other people's words. 3: 10 to 20 points of words wrong per point of x.

A straight line through the same 18 points is shown beside every distance, and so is the distance if everybody were given the mean of the points: a limit that the mean also passes would be no test.
