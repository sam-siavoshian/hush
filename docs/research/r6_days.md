# How much of the gain from personal training survives another day?

Status, 2026-12-24: **done.** 15 people, 920 test clips, 13,372 words. The plan and the list (`eval/r6_days_list.json`, fingerprint 9357fd6a4ae3) were fixed before any lip model read these clips for this study.

**Short answer: about half, and the gain is smaller to begin with.** 20 clips from the same recording lower the word error rate by 7.2 points, 20 clips from another year by 4.2 (interval over people 1.9 to 7.3). Share kept: 58%, interval 35% to 76%.

**The gain is personal.** 20 clips of another person do not help; they make reading worse by 2.6 points (0.4 to 4.7). Own old clips are 6.8 points better than somebody else's (4.9 to 9.0), for all 15 people.

What lip models did with these talks before the freeze: up to 12 clips per talk were used to measure the delay between sound and picture (timing only, no words read). Separately, r6/retake's sentence-sequence study had read five sentences in a row, and up to 45 s before them, from two of the talks used here (the 2022 talks of P08 and P13) with the untrained models. Nothing was trained on them, and we have not seen those results.

## Question

Fine-tuning on 20 clips took four webcam speakers from 50.1% to 34.7% word error rate (WER), but training and test came from the same talk ([r6_memory.md](r6_memory.md)). The app is used on other days: other light, camera position, clothes. How much of the gain is left then? And is it better to record on two days?

## People

FOSDEM 2021 and FOSDEM 2022 were both held online, and speakers recorded themselves at home. The schedule and video pages of both years carry the Creative Commons Attribution 2.0 Belgium notice (archive.fosdem.org/2021 and /2022, read on 2026-12-23). Videos come from the publisher's own server, video.fosdem.org.

1. One-speaker talks of 15 minutes or more by the same name in both years: 120 people. Without everyone in `eval/openbench/reserved.txt` and r6/cohort's W01 to W12: 97.
2. 14 key frames per talk. Kept: at least 10 minutes with exactly one face, 58 pixels wide or more at 1280, in both years, and the same face (identity vectors, cosine 0.40 or more). Each pair of faces is also looked at. 29 people passed, and all 29 pairs look like one person each.
3. The order is a hash of the talk's name. The first 16 people whose two talks both give enough clips are used (raised from 12 on 2026-12-23, 20:10 UTC, when a second machine joined; nothing had been read). Below 8 is weak; below 6 the study is not run.

Clips are cut by r6/cohort's rules (`eval/r6_cohort_webcam_make.py`: one face, mouth moving, cut at pauses, two speech recognizers agree within one word in ten, picture and sound aligned). Per talk: test = the last third, 20 to 40 clips; training = 20 clips that end at least 30 seconds earlier. One rule was added on 2026-12-23, 21:38 UTC, after seeing clip counts but before any reading: r6/cohort ends a talk where a second face stays in the picture, and in seven talks that was the host's introduction at the start. Where under 5 minutes were left, the talk now starts 10 seconds after an introduction in its first 3 minutes.

**Result of the freeze: 15 people, 1,520 clips (920 test).** 14 of the 29 gave too few clips in one of the years. Every sentence was read before the list was published; eight that name or describe other people were left out. The list has a hash per sentence, not the text.

| | Test clips 2021 / 2022 | Face width in pixels 2021 / 2022 |
|---|---|---|
| P01 | 40 / 37 | 57 / 76 |
| P02 | 31 / 40 | 83 / 108 |
| P03 | 20 / 20 | 80 / 90 |
| P04 | 20 / 20 | 60 / 67 |
| P05 | 20 / 24 | 66 / 57 |
| P06 | 32 / 34 | 61 / 104 |
| P07 | 28 / 31 | 63 / 68 |
| P08 | 39 / 37 | 74 / 91 |
| P09 | 40 / 40 | 83 / 98 |
| P10 | 31 / 20 | 59 / 108 |
| P11 | 29 / 40 | 85 / 112 |
| P12 | 35 / 40 | 75 / 79 |
| P13 | 24 / 40 | 84 / 138 |
| P14 | 20 / 40 | 69 / 61 |
| P15 | 22 / 26 | 60 / 229 |

Three machines share the work: P01 to P05, P06 to P10, P11 to P15 (changed during the run, see "Cost and checks"). The second and third first repeat P03; the main table uses the first machine's P03.

## Design

Each person is trained three times, always on exactly 20 clips and with the app's recipe (`hush.adapt.adapt_models`, both models, one run): on day A (2021), on day B (2022), and on 10 clips of each. All test clips of both days are read by the untrained and the three trained versions: beam 20, 8-bit decoder, language-model weight 0.15, one thread.

So every test clip is read after training on **the same day** and on **the other day**. Both gains are measured on the same sentences against the same untrained reading. Training on A only and testing on both days would mix in how hard the second talk is.

**Main number: share = errors saved by training on the other day, divided by errors saved by training on the same day**, over all test clips of both days and all people. Interval: 95% bootstrap over people; also over clips within people.

## How the result will be read (fixed before any reading)

| Result | Meaning |
|---|---|
| The other-day gain's interval over people includes 0 | Not shown that training helps on another day |
| The interval is below 0, share 70% or more | Most of it is the person: recording once is worth it |
| The interval is below 0, share 30% to 70% | Part of it lasts: a recording helps later, but new clips from time to time should help more |
| The interval is below 0, share under 30% | Mostly the recording: the app should not promise a lasting gain from one session |

The share's interval is given with it; if it crosses one of these limits, we say so and do not choose.

Second question: 10 + 10 clips against 20 of the other day, and against 20 of the same day. This says whether 10 clips from today repair an old profile. It does not say how a two-day profile does on a third day.

Also reported: each person, each test day, and only the clips both recognizers heard alike. What changed between the days was noted by looking, before any reading; the notes are kept privately. No settings are tuned here.

Known limits: a year between the days, and often a new camera, is more than "tomorrow", so the share is probably low for the app. All speech is aloud, not mouthed. The two talks can share technical words; training changes only the picture side of the models, not the decoder.

## Result

All test clips, change against the untrained models in points of WER (untrained: 42.4%). 95% intervals.

| 20 training clips from | Change | Over clips | Over people | People who got better |
|---|---|---|---|---|
| the same day | -7.2 | -8.3 to -6.1 | -10.0 to -5.0 | 15 of 15 |
| **the other day** | **-4.2** | -5.3 to -3.1 | -7.3 to -1.9 | 13 of 15 |
| 10 from each day | -6.4 | -7.5 to -5.3 | -9.3 to -4.0 | 14 of 15 |
| **Share kept on the other day** | **58%** | 47% to 69% | 35% to 76% | |
| 10 + 10 against 20 of the other day | -2.2 | -3.1 to -1.3 | -3.1 to -1.1 | 13 of 15 |
| 10 + 10 against 20 of the same day | +0.9 | 0.0 to +1.7 | -0.1 to +1.9 | |

By the table fixed above:

- **Training still helps a year later.** The interval over people is below 0.
- **How much is kept is not settled.** The share's interval crosses the 70% limit, so we do not choose between "part of it lasts" and "most of it". Under 30% is outside the interval, but only just: see P07 below.
- **Ten new clips repair most of an old profile.** 10 + 10 beats 20 old clips by 2.2 points, with the same amount of training. Against 20 clips of the same day no difference is shown; up to 1.9 points worse is possible.

| Person | Untrained | Same day | Other day | 10 + 10 |
|---|---|---|---|---|
| P01 | 39.2 | -6.1 | +0.3 | -1.4 |
| P02 | 38.7 | -1.6 | -0.8 | -4.1 |
| P03 | 47.4 | -10.0 | -5.7 | -9.4 |
| P04 | 46.2 | -8.0 | -4.4 | -8.0 |
| P05 | 65.9 | -8.3 | -2.1 | -7.4 |
| P06 | 24.7 | -2.0 | -1.8 | +1.0 |
| P07 | 75.8 | -20.7 | -19.9 | -21.4 |
| P08 | 36.4 | -4.7 | -2.2 | -4.8 |
| P09 | 27.2 | -3.8 | -0.6 | -3.8 |
| P10 | 48.0 | -13.2 | -8.7 | -9.6 |
| P11 | 63.5 | -9.5 | -4.6 | -8.5 |
| P12 | 35.6 | -9.5 | -6.8 | -9.1 |
| P13 | 30.1 | -3.4 | +1.8 | -2.8 |
| P14 | 47.9 | -5.2 | -7.5 | -6.4 |
| P15 | 24.8 | -6.3 | -2.6 | -3.4 |

One person's numbers are noisy (40 to 80 clips, one training run). The typical person gains less than the average on another day: the middle value is -2.6, against -6.3 on the same day.

| Planned cuts | Clips | Untrained | Same day | Other day (over people) | Share (over people) |
|---|---|---|---|---|---|
| Heard alike by both recognizers | 656 | 39.6 | -6.9 | -4.2 (-6.6 to -2.2) | 60% (40% to 74%) |
| Tested on 2021 | 431 | 39.5 | -7.0 | -4.6 (-7.3 to -2.3) | 66% (42% to 91%) |
| Tested on 2022 | 489 | 45.0 | -7.4 | -3.8 (-7.9 to -0.9) | 52% (18% to 74%) |

Checks added after seeing the result:

- **P07 weighs a lot**: read worst without training, and keeps nearly everything. Without P07: same day -6.2, other day -3.0 (-4.7 to -1.5), share 49% (29% to 66%). The gain on the other day stays; the share now reaches below 30%. Leaving out any other single person gives a share between 48% and 63%.
- Without P08 and P13, whose 2022 talks r6/retake had partly read: other day -4.9 (-8.2 to -2.3), share 62% (39% to 81%).
- Each person counted equally: other day -4.4 (-7.2 to -2.1), share 58% (37% to 76%).

## Control: how much of it is the person?

Status, 2026-12-24: **done.** The plan below was fixed at 06:15 UTC, before the first number; the result follows it.

The 4.2 points of the other day may be the person, or "webcam talks in general". So the same 920 test clips of the same 15 people are read again after training on 20 clips of **another person**. Same recipe, two models, weight 0.15, one run.

- **Who trains whom** is fixed by a hash (`donors()` in `eval/r6_days_run.py`): the people stand in a ring and each is trained on the next one, so everybody gives clips exactly once. Not allowed: the same subject (same conference room; MariaDB counts with MySQL) and one pair whose pictures are alike in both talks. The first ring that meets this is used: P11, P09, P12, P04, P06, P07, P03, P14, P10, P01, P08, P05, P02, P15, P13, back to P11.
- **Same shape as the own other day**: test clips of 2021 are read after the other person's 2022 clips, those of 2022 after their 2021 clips. So a person has two trainings of 20 clips, one per test day, as in the number it is compared with.
- **Main number: personal part = own other day minus other person**, in points of WER, over all test clips; 95% bootstrap over people (deciding) and over clips. Also given: personal part as a share of the own other-day gain.

| Result (intervals over people) | Meaning |
|---|---|
| Personal part below 0, other person's gain not shown | What lasts is the person. Others' clips do not replace one's own |
| Personal part below 0, other person's gain also below 0 | Both. A general training on webcam talks would give part of it to everybody without recording |
| Personal part's interval includes 0 | Not shown that the lasting gain is personal. If the other person's gain is below 0, general training is the first thing to try |
| Personal part above 0 | Another person's clips are better than one's own old ones: look for a mistake first |

"Not shown" is not "none": the interval says how large a personal part is still possible. Also reported: each person, without P07 (known to weigh a lot), clips heard alike, each test day. One donor per person: a lucky or unlucky pair is part of the noise, and a person's score and the next person's clips are linked through the ring. The person's own talks often share a subject and room between the years, the donor's never do, so "personal" includes that.

P03 is run on two machines as the check: at most 2 of 40 clips may differ. The trained weights are not saved and are used nowhere else.

### Result of the control

All 920 test clips, change against the untrained models in points of WER (untrained: 42.4%). 95% intervals.

| 20 training clips from | Change | Over clips | Over people | People who got better |
|---|---|---|---|---|
| oneself, the same day | -7.2 | -8.3 to -6.1 | -10.0 to -5.0 | 15 of 15 |
| oneself, the other day | -4.2 | -5.3 to -3.1 | -7.3 to -1.9 | 13 of 15 |
| **another person** | **+2.6** | +1.6 to +3.6 | +0.4 to +4.7 | 4 of 15 |
| **Personal part: own other day minus another person** | **-6.8** | -7.9 to -5.7 | -9.0 to -4.9 | 15 of 15 |

By the table above this is its first row: **what lasts is the person, and others' clips do not replace one's own.** It goes further than the row expected: another person's clips do harm. The personal part is therefore larger than the whole gain, and "share of the gain" (162%) says nothing useful here.

| Change per person | P01 | P02 | P03 | P04 | P05 | P06 | P07 | P08 | P09 | P10 | P11 | P12 | P13 | P14 | P15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Own other day | +0.3 | -0.8 | -5.7 | -4.4 | -2.1 | -1.8 | -19.9 | -2.2 | -0.6 | -8.7 | -4.6 | -6.8 | +1.8 | -7.5 | -2.6 |
| Another person | +4.1 | +3.3 | -1.1 | +7.1 | +6.4 | +1.0 | -7.8 | +1.9 | +4.3 | +4.4 | +11.2 | -0.4 | +2.5 | -1.0 | +4.4 |
| Personal part | -3.8 | -4.1 | -4.5 | -11.5 | -8.5 | -2.8 | -12.1 | -4.1 | -4.9 | -13.1 | -15.8 | -6.4 | -0.7 | -6.5 | -7.0 |

| Planned cuts | Another person (over people) | Personal part (over people) |
|---|---|---|
| Without P07 | +3.4 (+1.9 to +5.1) | -6.4 (-8.7 to -4.5) |
| Heard alike by both recognizers | +2.4 (+0.5 to +4.4) | -6.5 (-9.1 to -4.6) |
| Tested on 2021 | +3.5 (+1.5 to +5.6) | -8.1 (-10.7 to -5.7) |
| Tested on 2022 | +1.8 (-1.5 to +4.5) | -5.7 (-8.3 to -3.7) |

P07 stands out: another person's clips help P07 by 7.8 points, so for the person read worst a part of the gain is general.

What it does not show:

- It is one donor per person. It does not test training on **many** other webcam speakers, which is a different thing and may well help. It only says that one other person's 20 clips are no substitute.
- "Personal" includes everything the two talks of one person share: face and way of speaking, but also subject, words, and sometimes the same room.
- Aloud, not mouthed.

Checks: P03 has the same error count on 40 of 40 clips on two machines. All 920 readings match the frozen list. Setting tried: one. 8 random sentences read by eye: ordinary mistakes; none of the 507 readings on the first machine is empty. Test people per machine: P01 to P05, P08, P10, P14, P15 on the first; P06, P07 (r6/corrector, 2effc4c); P09, P11, P12, P13 (r6/retake, f057257). Two trainings and the lip features take about 20 minutes per person. Repeat the tables: `python eval/r6_days_run.py control`.

## What this changes

- **The earlier -15.3 was too high for a typical person.** It came from four people, three of them read very badly (interval over speakers -24.3 to -4.0). On these 15 the same recipe gives -7.2 on the same day. -7 today and -4 on a far-off day are the better numbers to quote.
- For the app: keep the personal profile between days, and offer to add about ten new clips when the setting changes. That beats keeping only the old ones. We tested training from scratch on 10 old + 10 new clips, not adding ten clips to an already trained profile.
- **A profile belongs to one person.** On a shared computer each person needs their own; reading somebody with another person's profile is on average worse than with no profile.

## Limits of the result

- "Same day" also means the same talk: the models can learn how its repeated words look. That part is lost on another day for a reason that has nothing to do with light or camera.
- A year apart, often with a new camera or room, is harder than "tomorrow". Nothing here measures a day or a week.
- Aloud, not mouthed; conference speakers; one training run per person and setting.
- 14 of 29 candidates dropped out because one of their talks gave too few clips; people with clean recordings are over-represented.

## Cost and checks

- Settings tried: one. Nothing was tuned here.
- Training on 20 clips, both models: 9 minutes on average on two threads of a shared 4-core machine (27 runs, slowest 12). Reading: 4 to 7 seconds a clip on one thread. Memory was not measured in this study.
- P03 was trained and read on all three machines: 160 of 160 error counts are the same on each. After P03, the people were shared out again: P01 to P05, P09, P10, P14, P15 on the first machine, P06 to P08 (r6/corrector, 428de82) and P11 to P13 (r6/retake, 5333e4b).
- All 3,680 readings match the frozen list in clip, word count and "heard alike" mark; none is missing or double.
- 14 random sentences, all four versions, read by eye: ordinary lip-reading mistakes, nothing broken. 1 of the first 1,804 readings is empty.
- Repeat the tables: `python eval/r6_days_run.py report` (from `eval/r6_days_counts.jsonl`; the script and the clip list are on branch r6/memory).

## Privacy

Names, faces, crops and spoken sentences stay on the machine. The repository has numbered people, links, times and error counts per clip.

## Use of these talks elsewhere

r6/opentrain keeps all 38 of its indexed talks by these 15 speakers out of training and tuning since its commit 785e661. Its earlier weights (05db69b, not offered) were trained on four of the talks used here (P03 2021, P05 2022, P08 2022, P13 2022) and one other talk by one of the speakers, so they must not be tested on these people. The recipe of its next version was partly chosen on 8 clips of two talks by these speakers (one is P01 2022). None of the 30 talks is in its frozen test list. This study uses the usual two models, which were not trained on any of this.
