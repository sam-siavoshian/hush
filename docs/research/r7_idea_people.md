# Round 7, angle PEOPLE: is the second mouth unreadable, or unread?

24 December 2026, two hours' limit, one 4-core machine. 13 people: the nine NASA speakers and the four webcam tuning people of [r6_cohort.md](r6_cohort.md). W05 to W12 were not touched.

> **Later the same day, two follow-ups ([r7_people_results.md](r7_people_results.md)): idea 1 is dead as well.** The curve holds for blur in the main model only. It fails for low contrast, a smaller mouth, the second model and personal training. And W01 to W03 differ from the
> others in filming as well as in mouth; whether the mouth or the filming makes them hard to read is **not decided**. Read "strange person" and "badly read people" below with that in mind.

## Answer

**I found no new principle that survives. Three candidates, written down with the number that would kill them before each run: two died here, the third in the follow-up.**

What the tests do say:

1. **The one thing that stands: badly read people differ little in what their lips give and hugely in how many words are wrong.** With other people's words as the ruler, the first stage of the lip model
   tells word shapes apart in 67 to 75.5% of cases for the ten people compared (50% is chance). Words wrong run from 11 to 82% over those few points. A well-read person filmed through a bad camera runs down a similarly steep slope.
2. **Unreadable or unread?** For these people: more unread than unreadable. With their own words from the same recording as the ruler, the three badly read people tell words apart in 86% (W01, 56% wrong), 76% (W02, 75%) and 78% (W03, 82%)
   of cases. The ten others lie between 75 and 88%, and S12 with 75% is read with 19% wrong. So a mouth's distinctness to itself hardly goes with the errors (rank correlation -0.36, 13 people). W01 is the clearest case: as distinct as the best-read
   people, and still misread. Limits: this ruler is coarse (blurring S03, S04 and S07 to 7 pixels costs it only 3 to 8 points), and it says that words differ, not that a reader could name them all.
3. **A person is not a private code, as far as single words show.** One map per person, fitted with true words, adds 1.3 points of named words (-0.3 to +2.8). [Bear and colleagues](https://arxiv.org/abs/1710.01122) (2017, abstract and conclusion read) said it for four
   speakers reading the alphabet: people have the same repertoire of mouth gestures and differ in how they use it.
4. **More words of the sentence do not rescue a stranger.** Telling the reader the first three true words repairs almost none of the others.

What a model would have to know to need no training on a new person: these tests do not find a compact thing to know. They point to a reader whose first stage loses less, for everybody, not to one that knows the person.
That is a direction, not a principle, and it is not proved here.

## Idea 1 (best): one steep curve. *Passed this first test, failed the second; mostly known*

**Principle.** Whatever makes a mouth hard to read, a strange person or a bad camera, acts through one number: how sharply its word shapes stand apart for a reader who knows other people. The error is one steep function of that
number, so people who differ by a few per cent in evidence end up at 12% and at 62%.

**Why today's systems do not have it.** They are measured in words wrong, which is nearly flat for well-read people and nearly vertical for the others. A small true gain in sight looks like nothing on one person and like a miracle on another.

**The test.** S03, S04 and S07, 25 test clips each, blurred in steps down to 4 pixels across the crop and enlarged again. x: ABX with the words of seven other people as the ruler (is a word nearer to the same word of somebody else than to a
different word?). y: words wrong, both models. The curve is fitted to the blurred people alone. Kill numbers, set before: W01 to W03 on average more than 15 points off, or a curve no better than a straight line.

| pixels | S03 x / wrong | S04 x / wrong | S07 x / wrong |
|---|---|---|---|
| 96 (untouched) | 75.4 / 12.5 | 77.5 / 9.1 | 78.1 / 4.2 |
| 20 | 74.7 / 20.0 | 77.1 / 12.0 | 78.2 / 3.9 |
| 14 | 73.7 / 37.5 | 76.0 / 16.4 | 78.0 / 4.7 |
| 10 | 71.5 / 57.2 | 72.8 / 34.4 | 76.8 / 9.8 |
| 7 | 69.0 / 86.4 | 71.5 / 67.5 | 75.1 / 14.5 |
| 5 | 65.3 / 117.2 | 69.3 / 110.1 | 71.9 / 38.0 |

| untouched | W01 | W02 | W03 | W04 | S02 | S06 | S08 | S09 | S10 | S12 |
|---|---|---|---|---|---|---|---|---|---|---|
| x | 71.7 | 67.0 | 67.5 | 73.4 | 74.4 | 74.2 | 75.5 | 75.2 | 72.4 | 73.9 |
| words wrong | 56 | 75 | 82 | 13 | 23 | 11 | 16 | 21 | 24 | 19 |
| distance from the curve | -3 | -21 | -13 | -21 | +1 | -13 | +3 | +6 | -25 | -9 |

- W01 to W03 lie 12.4 points off on average: **passed, not by much**. Steep curve: 8.6 points left over, straight line 13.1.
- **The curve is not exact.** Seven of ten people lie under it, by up to 25 points: at the same x a real person is read *better* than a blurred one. So "one number" is an approximation, and part of what x calls strange does the reader no harm.
- Changes to the plan: levels 7, 5 and 4 were added after seeing S04 and S07 down to 10 pixels, because S07 was still read with 10% wrong there. S03 at 4 pixels was stopped to free memory. Untouched people's words wrong come from the
  readings of r6_cohort (beam 20), the blurred ones from beam 10.
- On the way: S07 is read with 4.7% wrong at 14 pixels, S03 with 37.5%.

**Nearest relatives.**
- [Boothroyd and Nittrouer 1988](https://jontalle.web.engr.illinois.edu/uploads/537.F18/Papers/BoothroydNittrouer88.pdf) (abstract and opening read): errors with context = errors without context to the power k, k about 2.7 for sentences. That is the amplification, as a formula.
- [Speech recognizers obey the same law](https://arxiv.org/abs/2407.16537) (2024; method and conclusion read): used there to show that high error rates on African-American English come from sound modelling, not from language. The nearest in spirit.
- [Auer 2010](https://pmc.ncbi.nlm.nih.gov/articles/PMC3715375) (abstract and a search excerpt only): slightly better recognition of single sounds should bring large gains in words and sentences. Said of lip-reading *readers*; here it is the people who are read.
- [Conrey and Gold 2006](https://doi.org/10.1016/j.visres.2006.03.020) (**abstract only**; the paper could not be fetched): against an ideal observer, talkers differ in the information they give, and the viewer's strategy matters as well. This is the question
  "unreadable or unread", asked 20 years ago.
- [Bear and others, resolution limits](https://arxiv.org/abs/1710.01073) (abstract, data and conclusion read): lip reading breaks down below about four pixels of lip height. Two talkers, no comparison of people with blur.

**What is left.** At most a rank relation: badly read people have a low x. Seven of ten lie on one side of the curve. I found nobody who had measured it.

**What others would gain.** Accents in speech recognition, handwriting, brain-computer interfaces: compare methods by evidence at the reader's door, not only by words wrong, and expect large gaps between users from small causes.

**The experiment that could still kill it (since done; it did).** Damage the same three people in a different way: lower the contrast, and drop frames. Fit nothing new. *Dead if* at equal x the two new kinds of damage lie on average more than 15 points
of words wrong from the blur curve: then x is not the number that matters.

## Idea 2: the price of a stranger is paid once. *Dead in the form tested*

**Principle.** Not knowing who speaks costs a fixed amount of information, however long they speak: I(text; video) = I(text; video | person) - I(text; person | video), and the last term is never more than the information that describes the person.
A reader who takes each sentence alone pays it again every time; one who reads a whole recording together would pay once, and needs no text for it.

**Why today's systems cannot do it.** They read sentence by sentence and forget. On invented data it works: with people who are one unknown map of common shapes, 150 words read together without labels lift the right names from 34 to 89%
(told the map: 94%). With people too far off (distance 0.95) it stays stuck at 46% even after 500 words (`eval/r7_people_toy.py`).

**The test on people.** Word shapes at true word borders, the 150 commonest words, prototypes from the other 12 people. Kill numbers, set before: the label-free map closes less than a quarter of the gain of the told map, or another person's map is as good.

| change in words named right, points | registered run (ridge 30) | ridge 300 | ridge 3000 |
|---|---|---|---|
| map found without labels | **-11.1 (-13.0 to -9.2)** | -6.6 (-8.5 to -5.0) | -0.9 (-1.4 to -0.3) |
| map fitted with true words | +1.3 (-0.3 to +2.8) | +2.4 (+1.5 to +3.3) | +1.6 (+1.0 to +2.1) |
| label-free map of another person | -12.3 (-14.3 to -10.4) | -5.6 (-6.5 to -4.6) | -0.7 (-0.8 to -0.5) |

**Dead on both counts.** The deeper reason is the second row: even with true words a map has little to give, so there is little price to save. The two weaker ridges were tried after seeing the registered run.

*A second way, not registered:* names smoothed over the words of the same person that look alike. First version -1.8 points. After dividing out how frequent the words are, the best of six settings gave +1.0 (+0.6 to +1.5), and +1.4 when repeated. **But another person's
words do the same: +1.3 (+0.8 to +1.7).** So nothing in it is about the person.

**Nearest relatives.** The identity is textbook information theory. Reading together what one unknown source produced: Robbins' compound decisions ([survey read in excerpts](https://arxiv.org/abs/2404.03422)). Printed text solved as a cryptogram without knowing the font
([Huang, Learned-Miller, McCallum 2007](https://www.cs.umass.edu/~mccallum/papers/crypto-icdar07.pdf), excerpt). Recognizers adapted to unlabelled recordings, even with more than half of the words wrong ([2019](https://arxiv.org/abs/1906.11521), abstract read).
Lip reading adapted without text ([Kim and others 2022](https://arxiv.org/abs/2208.04498), abstract and parts read). Brain-computer spelling without calibration ([2014](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4113217/), excerpt). **After them nothing new is left but the number, and the number is bad.**

**What others would have gained:** calibration-free devices. That field has it already.

**What the test does not exclude:** a richer description of a person than one linear map; using language between words; the encoder instead of the first stage.

## Idea 3: a sentence ignites. *Dead*

**Principle.** Words in a sentence help each other, like neutrons in a pile: each word read brings R others. Below R = 1 a sentence goes out, above it it lights up. People would differ in which side they are on.

**Why today's systems do not know it.** Nobody reports R, how many other words one known word brings. I found no such number; [Yu 2008](https://sls.csail.mit.edu/publications/2008/MEngThesis_Yu.pdf) (abstract read) lets users mark wrong words and reads again. The formula of Boothroyd and Nittrouer is the smooth version of the idea.

**The test.** Tell the reader the first true word, or the first three, and read again. R = other words that become right per told word it had not read by itself. Kill number, set before: R below 0.5 for W01 to W03 together. 25 clips each.

| | words wrong | R, one word told | R, three words told |
|---|---|---|---|
| W01 / W02 / W03 | 58 / 75 / 80% | 0.38 / 0.12 / -0.07 | -0.17 / 0.33 / 0.05 |
| **the three together** | | **0.10 (-0.56 to +0.67)** | **0.09 (-0.12 to +0.28)** |
| S09 / S10 (read fairly well) | 21 / 24% | 0.30 / 0.25 | -0.05 / 0.79 |
| S03 at 14 pixels, S04 at 7 pixels, together | 38 / 68% | 0.91 (+0.19 to +1.90) | 0.41 (+0.11 to +0.76) |

**Dead:** the three-word interval lies wholly below 0.5. The one-word row alone would not settle it (only 30 told words).

**The expectation was the wrong way round:** I had guessed much help for the badly read and little for the others. It is rather the other way (S10 and the blurred people profit), but single values jump from -0.17 to 1.12, so nothing should
be built on it. If it held, a strange mouth and a blurred one would fail in different ways, and idea 1 would be only half true.

## Limits

- Three blurred and ten untouched people. x is uncertain by a point or two, and the curve is steep there: a point is worth up to 15 points of words wrong.
- All x values are taken with one stage of one model, and the ABX draws words at random: a repeat moves a person by up to 2 points. The words come from different texts per person, and all people speak aloud.
- Webcam people have all clips from one recording, NASA people from several days. Ruled with their own words from all days, NASA people drop to 70 to 79%; that is why the answer above stays within a recording.
- Word borders of the webcam people come from their own trained model, those of the others from the untrained one.
- The searches took a few minutes each. "I found nobody" means that, not that there is nobody.

## Reproduce

Needs the cohort clips and, for the webcam people, their trained models from `eval/r6_cohort_train.py`. Features hold words and stay on the machine; `eval/r7_people_counts.json` has numbers only. `share` and `map` need scikit-learn.

    python eval/r7_people_feats.py S02 S03 S04 S06 S07 S08 S09 S10 S12 W01 W02 W03 W04
    python eval/r7_people_shapes.py ; SAMEREC=1 OWNONLY=1 python eval/r7_people_shapes.py     # other people's words as the ruler ; own words
    python eval/r7_people_curve.py S03 96,40,28,20,14,10,7,5,4 ; python eval/r7_people_curve_report.py      # idea 1 (also S04, S07)
    python eval/r7_people_map.py f 30 ; python eval/r7_people_share.py f ; python eval/r7_people_toy.py     # idea 2
    python eval/r7_people_seed.py W01 W02 W03 S09 S10 S03:14 S04:7                                                  # idea 3

The plans were pushed before the runs: 7a345fa (idea 1), b9df385 (idea 3 and the added blur), 4b624c3 (idea 2).
