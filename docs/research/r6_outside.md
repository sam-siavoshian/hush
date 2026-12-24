# A webcam test set from outside FOSDEM

Hush's webcam numbers, and the video r6/opentrain trains on, come from one conference (FOSDEM). This set asks whether a gain found there
holds elsewhere. **It is for testing only: nobody trains on it, and nothing is tuned on it.**

94 clips, 26 speakers, 1,170 words, 7.9 minutes (`eval/outside.jsonl`). Frozen with 95 clips in commit 7d569c2; one clip came out after the face
check below. Both happened before any lip model read them.

| organiser | events | speakers | talks | clips | words |
|---|---|---|---|---|---|
| Debian | DebConf20, DebConf21 | 19 | 23 | 68 | 805 |
| OpenStreetMap Foundation | State of the Map 2021 | 7 | 7 | 26 | 365 |

11 speakers have 5 clips, 3 have 4, 5 have 3, 5 have 2 and 2 have 1.

## How it will be judged (written before the first reading)

- Settings: `main` as it is on 2026-12-23 (both models, language model weight 0.15, beam 20), in 32-bit. Read once.
- Later, once: r6/opentrain's one frozen recipe, same settings, same clips.
- Measure: share of words wrong over all 26 speakers together; for the recipe, the paired change. 95% intervals come from drawing speakers
  anew (all clips of a speaker move together).
- The two organisers are also shown apart. They are too small to be judged on their own (7 speakers at one of them).
- With 1,170 words, **an interval of the change that includes zero means "not settled", not "no gain".**
- No clip is dropped or changed after the first reading.

## First reading: 51.9% of the words wrong

`main` at a2cc2e5, read once on 2026-12-23, 32-bit, 4 processor cores.

| | speakers | clips | words | words wrong | whole sentences right |
|---|---|---|---|---|---|
| all | 26 | 94 | 1,170 | **51.9%** (42.2 to 61.5) | 8 |
| Debian | 19 | 68 | 805 | 52.7% (40.3 to 66.1) | 8 |
| OpenStreetMap Foundation | 7 | 26 | 365 | 50.1% (37.7 to 61.3) | 0 |

- The two organisers are alike; the difference is far inside the intervals.
- It differs widely between people: the median speaker is at 58%, the best at 12%, four are above 90%.
- FOSDEM webcams in the benchmark's report part stood at 62.3% (48 to 77) with language model weight 0.3; weight 0.15, used here, took 3.4 points off
  there, so about 59%. Dev clips with a face of 200 pixels or more: 55% (44 to 68), at 0.3. This set only has such large faces, so that is the closer
  comparison. No sign that Hush does worse outside FOSDEM; the intervals are far too wide to say it does better. (Benchmark numbers: 8-bit, other people, not paired.)
- Errors per clip are in `eval/r6_outside_results.log`, for the paired comparison with r6/opentrain's recipe.

## Who has read it

One reading per method, fixed beforehand. Nobody else reads it without asking the coordinator of round 6.

| when | method | fixed in commit | by | result |
|---|---|---|---|---|
| 2026-12-23 | `main`, both models, weight 0.15, 32-bit | a2cc2e5 | r6/speed | 51.9% (42.2 to 61.5) |
| 2026-12-23 | FLARE, PRIMARY (main model + FLARE) | 8a30efe (r6/flare) | r6/flare | 46.5% (37.8 to 55.1) |
| 2026-12-23 | FLARE, SECONDARY (both Hush models + FLARE) | 8a30efe (r6/flare) | r6/flare | 44.5% (35.8 to 52.8) |
| 2026-12-24 | r6/opentrain's recipe, c25 (both Hush models trained on open video) | 5883d0f (r6/opentrain) | r6/opentrain | 45.7% (37.2 to 53.6); without one speaker 46.8% (38.6 to 54.8) |

**The set is used up.** Every planned reading is done; no further method is to be judged or chosen on it.

Before a reading on another machine: `python eval/r6_outside_read.py crops` must say that the mouth crops are the same as here.

## r6/opentrain's recipe: 6.5 points fewer words wrong

Read once by r6/opentrain with c25 (both models trained further on open video; fixed in 5883d0f), on crops equal to those here in all 94 clips. Scored here again from its errors per clip (92b36b6 on
r6/opentrain). Its untrained pair makes the same number of errors as `main` here in 94 of 94 clips.

| change against `main` | words wrong | change | speakers better / worse / same |
|---|---|---|---|
| **Without speaker out26: 91 clips, 25 speakers** (decided beforehand to be the one that counts) | 53.3 to 46.8% | **-6.5 (-9.9 to -3.8)** | 19 / 3 / 3 |
| All 94 clips, 26 speakers | 51.9 to 45.7% | -6.2 (-9.5 to -3.5) | 19 / 3 / 4 |
| Debian (19) | 52.7 to 45.5% | -7.2 (-11.8 to -3.6) | |
| OpenStreetMap (all 7) | 50.1 to 46.3% | -3.8 (-7.1 to -1.0) | |

- By the rule written beforehand the gain holds: the whole interval lies below zero. So what was learned mostly from FOSDEM also helps on webcams of other conferences.
- Why out26 is out: one of its clips is a little over the limit of the face check against the training people (0.51, limit 0.50). r6/opentrain wrote this down before the reading (6005ff2). It is probably another person,
  and leaving it out changes little.
- Whole sentences right go from 8 to 6 of 94: fewer words are wrong, but not more sentences are perfect. Nearly every second word is still wrong.
- Not a comparison with FLARE: c25 and FLARE were not read together, and this set must not be used to choose between them.

## FLARE as a further reader: 5.4 points fewer words wrong

Read once by r6/flare, on crops equal to those here in all 94 clips; scored here from its errors per clip (b2b86ca on r6/flare).

| change against `main` | all 26 speakers | Debian (19) | OpenStreetMap (7) | speakers better / worse / same |
|---|---|---|---|---|
| **PRIMARY** (decided beforehand to be the one that counts) | **-5.4 (-10.0 to -0.9)** | -7.2 (-12.9 to -1.4) | -1.4 (-7.6 to +3.9) | 15 / 9 / 2 |
| SECONDARY | -7.4 (-10.8 to -4.0) | -7.2 (-11.7 to -2.3) | -7.7 (-12.8 to -2.7) | 18 / 4 / 4 |

- The gain found on FOSDEM (-5.4 on dev webcams) holds outside it, by the rules written beforehand. No single speaker carries it: without any one of them
  PRIMARY stays between -4.4 and -6.2.
- The interval is wide and ends near zero, so the size is uncertain. At OpenStreetMap alone PRIMARY's change is not settled.
- SECONDARY against PRIMARY: -2.0 (-4.4 to +0.5), not settled. That it looks better here is no reason to choose it from this set.
- Whole sentences right hardly change: 8 for `main`, 8 and 9 with FLARE, of 94.
- Not checked: whether speakers of this set are in FLARE's training video (see Limits).

## Where it comes from

The publisher itself states an open licence; every line of the list has the page that says so.

- State of the Map 2021: "Creative Commons Attribution International 3.0 or later (CC BY 3.0+)", <https://2021.stateofthemap.org/calls/general>
- DebConf20 and DebConf21: MIT (Expat), <https://debconf20.debconf.org/cfp/>, <https://debconf21.debconf.org/cfp/>,
  <https://meetings-archive.debian.net/pub/debian-meetings/LICENSE>

Left out because no licence is stated, or a non-commercial one: State of the Map 2020, Arch Conf 2020 and others.

## How the clips were chosen

| step | left |
|---|---|
| English talks with a published video | 184 talks |
| no speaker known from the open benchmark or from the FOSDEM 2021 and 2022 schedules (names compared) | 175 |
| a live face of 200 pixels or wider seen | 60 |
| two speech recognizers agree on the whole sentence (a third settles small differences) | 357 of 546 sentences |
| cut, 15 or more different pictures a second, one large face | 332 clips |
| face 200 pixels or wider | 286 |
| crop stays on the mouth, the voice this face usually has, not known from benchmark dev, the mouth follows the sound, picture and sound less than 0.3 s apart | 209 clips, 32 people |
| read and looked at one by one (below), at most 5 clips each | 95 clips, 26 people |
| face check against r6/opentrain's training talks | 94 clips, 26 people |

By hand, before the freeze: people whose name is published nowhere (5 moderators or guests: nobody can check them against the lists), sentences
with a person's name or telling who the speaker is, sentences with plainly wrong text, somebody's poem read aloud, and a microphone or hand in front of the mouth.

r6/openbench compared all clips with its report and sealed speakers by face and voice: nobody to remove. r6/opentrain compared them with the 304
people in its training and tuning talks: one clip was above its limit (0.54 against 0.50) and was removed. Its speaker's average is 0.48 and their name is not in
the FOSDEM schedules, so the speaker's other clips stay; people known to appear twice score 0.70 or more.

## Is the person in the picture the one talking?

In a video call the picture may show a listener. The open benchmark finds out with Hush's own lip model. **That step is left out here**, so that no
lip model touches the set before it is read, and because it favours lips that are easy to read. Instead a small linear predictor, fitted on benchmark
dev clips, guesses from the sound how far the mouth is open; a person stays if their mouth fits their sound better than 95% of 1,000 other sounds
(up to 12 s before and after each clip are used too).

Tried on benchmark speakers it was not fitted on:

| sound per person | right sound passes | swapped sound passes |
|---|---|---|
| 4 s | 31% of 35 | 9% |
| 11 s | 67% of 24 | 8% |
| 22 s | 73% of 15 | 20% |
| 44 s | 3 of 3 | 0 of 3 |

Simple loudness against mouth opening did not work (0.15 for the right sound, 0.09 for swapped) and is not used.

## Limits

- Small: 26 speakers, all speaking aloud, at two software communities' events. Sentences on which recognizers disagree (rarer words) are missing.
- The check above lets through about 1 in 10 wrong pairs, so a listener may have slipped in; every clip was also looked at.
- For some speakers the picture runs 0.2 to 0.28 s ahead of the sound, so a first word may be cut short.
- **Not checked:** whether these speakers are in the large public sets that models were first trained on. By r6/flare's account FLARE was fitted on VoxCeleb2 and
  AVSpeech, among others, and the file name of Hush's second model names the same two. Both come largely from YouTube, so a speaker of this set could be in them.
- r6/openbench had processed 20 of the talks for another purpose earlier; nothing of that was used or trained on.
- `eval/outside_unused.txt` lists talks of the same events that are not in the set. They stay out of training too.

## Run it again

```
python eval/r6_outside_read.py fetch
python eval/r6_outside_read.py read RUN.jsonl
python eval/r6_outside_read.py score RUN.jsonl [RUN2.jsonl]
```

How the set was built: `eval/r6_outside_sources.py`, `eval/r6_openbench_build.py`, `eval/r6_outside_finish.py`.
