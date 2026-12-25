# Sceptic's look at "trained to expect a person's own numbers" (r8_norm.md), before any training that counts

*Written before any training; the toy is on the branch `r6/scout`. What came out: [r8_norm.md](r8_norm.md).*

25 December 2026. Looked at: plan and code at 7aac1a4 on r6/opentrain, r7_opponents.md on main. No person was read, nothing trained. Toy: `eval/r8_scout_norm_toy.py` (invented differences only).

**Sound:** both arms share clips, order and dropout; "no clip" is exactly the published path; the scored clip never gives its own numbers; people outside training; the rule is written on intervals; the warning from the small world stands at the top. **Three changes are needed, because each can turn the verdict. The rest is nice.**

## Needed

**1. The gate can close by mistake, more often than not.** It asks one seed, a tenth of the way, to be ahead in words wrong *and* loss, on a changed input. With the plan's own spread between two trainings (5 to 12 points a person):

| True difference at the gate | Gate as written opens | "Stop only if wholly worse" stops |
|---|---|---|
| nothing yet | 33 to 40% | 2 to 3% |
| 0.5 points better | 51 to 64% | 1% |
| 1 point worse | 4 to 13% | 13 to 24% |

An arm that still has to get used to its input will often stand at zero there. *Change:* go on unless the own arm is **wholly worse** (95% interval over people above zero) in words wrong. The price is at most the four hours of the full pair.

**2. The strongest rival is missing: the scored clip's own mean and spread.** They hold the same person, the same camera and the same light, and need no collected clip at all. If they do as well, "five clips without text" is an unnecessary feature, and the app could have the gain from the first sentence. A stranger filmed alike is a weaker rival than this.
Reading the five-clip weights with the clip's own numbers is not enough, because those weights were not taught to expect such noisy numbers. *Change:* the third arm is **trained and read with each clip's own numbers** ("self"), same seeds, clips and order, if MAIN lies wholly below zero. It takes the place of the arm trained on strangers' numbers, which becomes nice: its shaking is far wilder than that of five clips drawn anew, so it is easy to beat.
In training, the numbers come from the clip as it is seen, after the change of light, without the masked frames.

**3. "Yes" may not rest on the two easy controls.** A stranger's numbers and no numbers are both *foreign to these weights*. They were taught to expect a turned input, so own numbers beat both even if the training gained nothing from the person. That comparison says "these weights need their numbers", not "the gain comes from the clips". As written, "yes" can be reached while own five and no clip are level, and it opens the final look at unread people.
Only one arm against another can answer. *Change of the table:*

| Verdict | When |
|---|---|
| **training this way helps** | MAIN wholly below zero, clear video not worse by more than 2 points |
| **and it is the five clips** | besides, own five wholly below the *self* arm **and** wholly below a stranger's numbers |
| **normalising helps, no clips needed** | MAIN wholly below zero, and the self arm is itself wholly below "without", and own five are not better than it by 1 point or more (outside the interval) |
| helps, source not shown | MAIN wholly below zero, none of the two above |

"No", "not shown" and "worse on clear video" stay as they are. The final look needs only the first line, but should then read the arm that won.

## Nice

- **Power is probably less than the table says.** 91% at a true 2 points holds at a spread of about 4 points a person after three seeds. If two single trainings differ by 9 or 12 points, MAIN finds 2 points in 68 or 44% of studies, half an interval being 1.6 or 2.1. This does not falsify the rule: too little power ends in "not shown". Read the *plain* arm's seeds first and print their spread; if it is above 6 after averaging, plan more seeds before the own arm is read.
- **Do the numbers fit the picture in training?** The trained clip gets a random change of light and position, the five clips do not. In reading they fit. Print once, on training clips, how far that change moves the mean, against the spread of the means between people. Above about a half it becomes a needed change: move the five clips' numbers by the same amount (mean after minus mean before, on the trained clip itself).
- **A stranger filmed alike** (nearest in brightness and mouth size) beside the random one; and the five clips farthest in time beside the five by hash. Both described. Person and session stay inseparable, as the plan says.
- **Clear video:** the limit is a point estimate on 25 people; print the interval beside it.

## What is published

- In lip reading it is an old step: [Almajai, Cox, Harvey and Lan 2016](https://ueaeprints.uea.ac.uk/id/eprint/63479/1/Accepted_manuscript.pdf) (method read) take the mean off **per speaker** first, then train speaker-adaptively with a transform per person, also for the test speaker. They do not show the mean's share alone. So no "first" here.
- In speech recognition, normalising per speaker or per utterance is standard. An older real-time study from [KIT](https://isl.iar.kit.edu/english/5517.php) calls both best and a global one worse; [a speech-understanding paper](https://arxiv.org/pdf/2011.04884) finds global and per utterance almost equal (both search excerpts only). I found no table of speaker against utterance for a finished end-to-end reader. That makes change 2 a real question, not a formality.
- Finished recognizers are also adapted without text at test time through their normalisation layers or by pulling feature statistics together ([SGEM](https://arxiv.org/pdf/2306.01981), [E-BATS](https://arxiv.org/html/2506.07078v2); excerpts only). They change a finished model; this plan trains one to expect the numbers.
- Four short searches; not evidence of absence.

**My guess:** MAIN between 0 and -1.5, most likely "not shown"; if it helps, the clip's own numbers do nearly as well.
