# FLARE: a new lip reader beside Hush's two

Question: FLARE (Zhang et al., NeurIPS 2026, arXiv 2610.19559) reports 15.9% (Large) and 18.5% (Base) of words wrong on
the LRS3 test, without a language model; Hush's two models have 19.1% and 20.3%. Does that hold for ordinary people at a
webcam, can it run on a laptop, does it improve Hush, does it learn a person as well, and what does its second input, the
whole face, mean for privacy?

## Answer in short

- **Voting with Hush it helps.** Open benchmark, dev part, 258 sentences of 55 people, with the app's language-model weight of 0.15: 39.2% of words wrong
  -> 34.9% (-4.3, 95% interval over speakers -6.5 to -2.4).
- **It held on people it was not chosen on.** The method was fixed on the first 22 speakers. On the 33 added later: 38.8% -> 33.7%
  (-5.1, -8.1 to -2.6); at the old weight of 0.3: 41.3% -> 34.3% (-7.0, -10.4 to -3.8). At 0.3 it also held on LRS3 and MEAD.
- **It held on the benchmark's report part**, opened once, expectation written first: 41 speakers, 40.6% -> 35.7% (-4.9, -8.6 to -1.7).
- **It held at other conferences' webcams.** 26 speakers from outside FOSDEM, one look, expectation written first: 51.9% -> 46.5% (-5.4, -10.0 to -0.9).
- **Alone, FLARE is not better than Hush:** 39.3% against 39.2%. FLARE Base is worse.
- **The face stream does not help on the open benchmark (mostly webcams)**, in any of 8 forms; with good cameras perhaps by half a point. The best version needs only the mouth crops Hush keeps.
- **It is fast enough here.** 5 s sentence, 4 cloud cores, median wait after the last frame: 1.08 s in 8-bit (Hush today 0.88), 1.60 s in 32-bit
  (1.33). FLARE replaces Hush's second model, so memory stays at about 3 GB. A Mac was not measured.
- **It learns a person about as well as Hush does, and stays ahead in the vote:** after 20 clips each, Hush 11.7%, the vote 9.8%
  (-2.0, -2.7 to -1.1; 4 speakers, two seeds, language model 0.3). Training only Hush's side gives 10.4%.
  Four people at home webcams, language model 0.15: Hush 34.7%, the vote 31.5% (-3.2, -6.2 to -0.9). **There FLARE must be trained too:** untrained beside
  a trained Hush it makes things worse (37.3%).
- **That held on eight more webcam people**, one look, plan written first: trained Hush 34.8%, the vote with both trained 29.7% (-5.0, -7.1 to -3.0), better for all
  eight. An untrained FLARE beside a trained Hush was worse again (36.3%, +1.6, +0.3 to +3.1). Training and test clips came from one recording.
- **Silent speech: not tested.** Everything here is spoken aloud. `eval/r6_flare_sonispeech.py` is ready for the user's computer.
- **The licence is not clear-cut.** The owner of Hush decided on 2026-12-23 to add the option, switched off by default. The weights are labelled MIT, but part of the training video was
  for non-commercial research only. Nothing is downloaded or switched on by itself.

## What was built

`python -m hush.app --flare`, off by default. The first time, it says what it is about to do and fetches FLARE Large from the authors' page
(1.7 GB of download, 0.8 GB kept in `~/.hush/flare`; `--flare FILE` uses a file that is already there). FLARE then votes beside Hush's main model, in place
of the second one.

| Part | What it does |
|---|---|
| `hush/flare.py` | the model without fairseq: front-end, conformer, decoder, face crops, safe loading |
| `hush/flare_search.py` | its beam search, on the shared-tree layers of `hush/beam.py` |
| `hush/flare_get.py` | the download: pinned version, only the tensors needed, CRC-32 per piece, fingerprint of the result, free disk checked |
| `hush/flare_vote.py` | the vote; free memory checked before loading; any failure ends in plain Hush, never in no text |
| `hush/flare_train.py` | personal training of the whole encoder, stored as the 32 strongest changes of each matrix (43 MB). Needs 6 GB of free memory beside the loaded models; with less, FLARE stays out of the personal model |
| the check in `hush/adapt.py` | on held-out clips, the vote against what this person would get without FLARE: both trained Hush models voting. Where the vote is worse, FLARE stays out. Under 6 held-out clips it says that nobody has checked |

With `--context-search` as well, the text before the cursor only picks between the finished sentences: inside the search it would lift Hush's
sentences and not FLARE's. The two options have not been measured together.

`python -m hush.train --fit --flare` trains the main model and FLARE. **With a personal model, FLARE votes only if it was trained on the same person
too.** Otherwise Hush reads with its own trained models and says in one line why, and what would change it. That holds when there is too little memory to train
FLARE, when its training fails, and when `--flare` is switched on beside an older personal model. `hush/stream.py` runs FLARE's front-end while the person speaks. Fixing a word reads the rest again with Hush's
main model alone; the text on screen stays, and old and new guesses are compared on that model's scale.

Checked on a real run (4 cloud cores): the full download with its fingerprint (53 s), training on 12 real clips (Hush's main model for one pass,
FLARE for five: 1.7 minutes), the app on a recorded video as shipped, with the new personal model and with a missing file, and re-reading
after a fix on 5 clips. **Not checked:** a Mac, a live camera, and two settings that were tuned on Hush's scores alone: which words are marked
as doubtful and when a result counts as "Not sure". FLARE's score is added to Hush's, so the marks may come less often.

The port and an independent one by the scout agent give the same encoder output to about 1e-6 on both sizes. They could share a misreading, but
the text on real clips says otherwise (CREMA-D: 4.4% of words wrong).

One change to the authors' search: FLARE has no CTC head that says how much was spoken, and on unclear video its decoder
can go round in circles, writing the same few words again and again. Sentences that repeat the same 2-8 pieces three times are
dropped. Lips and face 49.7 -> 46.4%, lips only 42.3 -> 42.2% (first 92 clips). It was added after seeing those clips.

FLARE writes digits and lower case; everything is scored after spelling numbers out (`as_hush_writes`).

## Accuracy

Open benchmark dev, first version, 92 clips, 15 speakers, 1,200 words. Hush: two models, language model, beam 20, 45.2%.

| Beam 20, no language model | Words wrong | Change from Hush (95%, over speakers) |
|---|---|---|
| Large, lips only | 42.2% | -2.9 (-7.8 to +1.4) |
| Large, lips + face | 46.4% | +1.2 (-4.9 to +8.5) |
| Large, face only | 49.1% | +3.9 (-2.0 to +9.4) |
| Base, lips only | 48.2% | +3.0 (-2.8 to +8.4) |
| Base, lips + face | 48.2% | +3.1 (-4.0 to +10.7) |
| Base, face only | 50.0% | +4.8 (+1.0 to +9.4) |

By group, all of dev (258 clips, two Hush models, language model 0.3, 8-bit), change from Hush in points. Groups overlap in other
ways (studio clips have large faces, and so on), so these are descriptions, not causes; the head angle is a rough estimate:

| Group | Clips, speakers | Hush | FLARE alone, lips | Vote (main model + FLARE) |
|---|---|---|---|---|
| Head turned 0-5 degrees | 72, 28 | 38.4% | -1.8 (-6.8 to +3.1) | -7.5 (-12.0 to -2.9) |
| 5-10 degrees | 103, 34 | 43.5% | -3.0 (-6.9 to +0.5) | -6.5 (-9.8 to -3.9) |
| over 10 degrees | 83, 38 | 41.2% | -1.1 (-6.5 to +4.9) | -4.6 (-8.9 to -0.5) |
| Mouth under 60 px | 35, 13 | 32.9% | +2.5 (-0.6 to +6.6) | -3.7 (-6.5 to -0.6) |
| 60-90 px | 130, 26 | 36.1% | -3.4 (-7.2 to +0.4) | -4.9 (-7.5 to -2.5) |
| over 90 px | 93, 27 | 53.2% | -2.0 (-7.8 to +4.4) | -9.3 (-14.0 to -4.2) |
| Lower voice | 155, 36 | 44.9% | -2.4 (-6.2 to +1.3) | -7.0 (-10.2 to -3.9) |
| Higher voice | 103, 19 | 35.7% | -1.5 (-5.9 to +3.6) | -4.9 (-7.9 to -2.0) |

The vote is ahead in every group. The differences between groups are within their intervals.

**The vote.** FLARE has its own 996 word pieces, so it cannot join Hush's beam search. Each side lists its 10 best sentences,
each scores the other's, and Hush's score + 0.9 x FLARE's log-probability decides (0.9 = as much as Hush's two decoders
together). App version, 8-bit decoders, change from Hush today:

Language model 0.3, the setting in which the method was fixed:

| | First clips (method picked here): 122, 22 speakers | **Later clips: 135, 33 new speakers** | All 258 |
|---|---|---|---|
| Hush, two models | 41.5% | 41.3% | 41.4% |
| **Main model + FLARE, no second model (the option)** | 36.1% (-5.4, -8.5 to -2.6) | **34.3% (-7.0, -10.4 to -3.8)** | 35.2% (-6.2, -8.5 to -3.9) |
| Both Hush models + FLARE | 36.8% (-4.7, -7.8 to -1.9) | 33.6% (-7.7, -11.1 to -4.1) | 35.2% (-6.2, -8.6 to -3.9) |
| Main model alone | 47.3% | 42.3% | 44.7% |
| FLARE alone | 40.5% | 38.3% | 39.3% (-2.1, -4.9 to +0.8) |

**Language model 0.15, as in the app now** (one candidate, second look at dev):

| | First clips | New speakers | All 258 |
|---|---|---|---|
| Hush, two models | 39.6% | 38.8% | 39.2% |
| **Main model + FLARE (the option)** | 36.1% (-3.5, -6.7 to -0.5) | **33.7% (-5.1, -8.1 to -2.6)** | **34.9% (-4.3, -6.5 to -2.4)** |
| Both + FLARE | 34.9% (-4.7, -7.9 to -1.9) | 32.6% (-6.2, -9.9 to -2.9) | 33.7% (-5.5, -7.9 to -3.3) |
| FLARE alone | 40.5% | 38.3% | 39.3% (+0.1, -2.6 to +2.6) |

At 0.15, webcam only (183 clips): 49.8 -> 44.4% (-5.4, -8.2 to -3.0); studio or field (75): 14.3 -> 12.5% (-1.8, -4.6 to +0.9).

The gain is smaller at 0.15 because Hush got better and the vote hardly changed: part of what FLARE did at 0.3 was to correct a language model that spoke too
loudly. The app follows one rule: 0.15 while at least two readers vote (two Hush models, or one and FLARE), 0.3 when one reads alone. When FLARE leaves
the vote, the search is built again (0.7 s here).

The benchmark's dev part lost 15 clips after these runs (8, then 7) for privacy: what is said in them is personal. The tables were recomputed from the stored runs; no
conclusion changed. The tables with 92 clips are older and were left as they were.

**Two more data sets**, run once by the coordinator with the method fixed, language model 0.3:

| | Hush today | Main model + FLARE | Both + FLARE |
|---|---|---|---|
| LRS3 rows | 22.1% | 18.7% (-3.4, -6.0 to -1.1) | 18.1% |
| MEAD, 150 clips, 3 actors | 51.9% | 45.8% (-6.1, -8.9 to -3.0) | 43.2% (-8.7) |

LRS3 is familiar ground for all these models. FLARE's paper removed AVSpeech videos that are also in the LRS3 test; it states no
such check for VoxCeleb2, LRS2 and AVYT-talking, and does not say what its Whisper teacher had seen. So the LRS3 row is the weaker proof.

**How many variants.** Before settling: 6 FLARE versions alone and about 25 combinations, on the first 92 to 130 clips. After it:
nothing tuned, one other language-model weight. Vote weights between 0.6 and 2 give the same result within 1.5 points.
The one look at the benchmark's report part is described further down.

**Outside FOSDEM: one fixed look.** *Written on 2026-12-23 before any of these clips was downloaded or read by FLARE.* r6/speed froze 94
clips of 26 speakers from DebConf and State of the Map (`eval/outside.jsonl` at a2cc2e5 on r6/speed), never used for any choice here. Today's
Hush read them once: 51.9% of words wrong (its errors per clip are in `eval/r6_outside_results.log` there).

- Read once each: the option (main model + FLARE Large, lips only, 10 sentences from each side, weight 0.9, loop guard) and the same with both Hush
  models. Language model 0.15, beam 20, 32-bit. The first is the one that counts; the second is a comparison. Nothing is changed afterwards.
- Judged by the paired change in words wrong against today's Hush over all 26 speakers, 95% interval from drawing speakers anew. The two
  organisers are also shown apart, as a description. **An interval that includes zero means "not settled", not "no gain".**
- Expected: about -5 points for the option (dev webcams: -5.4, -8.2 to -3.0) and about -6 with both models (-6.7 there). With 26 speakers the interval will
  be some 8 points wide, so a gain of this size may well stay unsettled. A change of zero or worse would count against the option.
- Today's Hush was read on another machine from its own cut of the same videos; crops may differ in the last bit. If a clip cannot be cut here, it leaves
  both sides of the comparison and is named.
- Script: `eval/r6_flare_outside.py`; tried on 16 benchmark dev clips only (76 errors, 75 in the stored 8-bit runs, 228 words).

*Result, read once on 2026-12-23. All 94 clips could be cut, with crops numerically equal to the ones today's Hush was read on.*

| Words wrong | All: 26 speakers, 1,170 words | Debian: 19 speakers | OpenStreetMap: 7 speakers |
|---|---|---|---|
| Hush today | 51.9% | 52.7% | 50.1% |
| **Main model + FLARE (the option)** | **46.5% (-5.4, -10.0 to -0.9)** | 45.5% (-7.2, -12.9 to -1.4) | 48.8% (-1.4, -7.6 to +3.9) |
| Both Hush models + FLARE | 44.5% (-7.4, -10.8 to -4.0) | 45.5% (-7.2, -11.7 to -2.3) | 42.5% (-7.7, -12.8 to -2.7) |

The gain is settled by the rule written above, and as large as expected. It helped 15 speakers and hurt 9; one speaker with 22 words went from 32% to 59%. The interval is wide: the true
gain may be 1 point or 10. For the seven OpenStreetMap speakers alone it is not settled. Nobody could check whether some of these speakers are in FLARE's
training videos (or in those of Hush's second model).

**The benchmark's report part: one look.** *Written on 2026-12-23 before any report clip was fetched here or read by FLARE.* 185 clips, 41 speakers (26 at webcams, 15
in studio or field recordings).

- Read once each, 32-bit, language model 0.15, beam 20: today's Hush (a known baseline, read again only so that both sides come from this machine), the option (main model +
  FLARE), and the same with both Hush models. The option is the one that counts. Nothing is changed afterwards.
- Check before FLARE reads anything: today's Hush should give about 40.6%, as r6/openbench measured with these settings. More than half a point away: stop and look for the cause.
- Judged by the paired change over all 41 speakers, 95% interval from drawing speakers anew. Zero inside the interval means "not settled". Webcam and studio are shown apart, as a description.
- Expected: about -4 points for the option (dev -4.3, -6.5 to -2.4; outside webcams -5.4, -10.0 to -0.9): about -5 at webcams, -1 to -2 in studio recordings. With both Hush models
  about a point more. Zero or worse would count against the option, whatever dev says.
- On report Hush reads webcam speakers worse than on dev (61.8% against 52.7%, both at weight 0.3), so the size of the gain may differ.

*Result, read once on 2026-12-23. Today's Hush gave 40.6%, as known.*

| Words wrong | All: 41 speakers, 2,379 words | Webcam: 26 speakers | Studio or field: 15 speakers |
|---|---|---|---|
| Hush today | 40.6% | 58.2% | 9.8% |
| **Main model + FLARE (the option)** | **35.7% (-4.9, -8.6 to -1.7)** | 52.1% (-6.1, -12.0 to -1.4) | 7.0% (-2.8, -5.3 to -0.7) |
| Both Hush models + FLARE | 34.2% (-6.4, -10.5 to -3.1) | 49.8% (-8.5, -14.4 to -3.7) | 7.0% (-2.8, -4.9 to -1.2) |

Settled, and about as large as expected. The option helped 28 speakers, hurt 9 and left 4 the same. Keeping Hush's second model as well brings another -1.5 points (-2.9 to -0.3) for about a
gigabyte more memory and a third of a second more waiting.

**Is it FLARE, or any third voter?** Hush with twice the beam: 45.1% (-0.2, -2.4 to +2.1), so it is not search. The weaker
FLARE Base as the voter: 42.2% (-3.0, -7.8 to -0.1). Beside Hush's main model, the second model is worth 5.7 points and
FLARE 11.2. So much of it is "a second reader who errs elsewhere", and FLARE is the better second reader. FLARE Large gets
7.8% of all words right that Hush misses, and misses 8.4% that Hush gets. No third model of equal strength from another
family was available to separate the two causes further.

**The face stream.** The box (`face_crops`) copies the LRS3 framing from Hush's landmarks. On 60 easy CREMA-D clips it is
forgiving: moving it by 30% of half a face, or scaling it by 0.8 to 1.1, changed nothing measurable. On the webcams (92 clips,
Large, beam 8) lips only gave 42.8%, the standard box 46.8%, and seven other forms (smaller, larger, higher, lower,
edges repeated, only nose to neck, mouth hidden) 43.8 to 47.3%. None differs from the standard box beyond its interval. Hiding the
mouth in the face picture changes nothing measurable, so there the face adds no reading of the lips. The paper's gain comes from LRS3,
where heads turn by 29 degrees on average; here the median is 7.

## Time and memory

4 cloud cores, takes of 5 s through the app's own path, front-ends running while the person speaks. This machine's speed
drifts by a third between runs, so the versions were run in turn on the same 6 takes, 3 times each. Main of 2026-12-23 11:45; median
wait after the last frame (longest):

| | 8-bit decoders | 32-bit decoders |
|---|---|---|
| Hush today | 0.88 s (1.10) | 1.33 s (1.57) |
| **Main model + FLARE (the option)** | **1.08 s (1.39)** | **1.60 s (2.02)** |
| Both + FLARE | 1.41 s (1.74) | 2.16 s (2.45) |

Side by side means: FLARE reads on half of the cores while Hush reads on the other half, then each scores the other's list
at the same time. The sentences were the same both ways in 32-bit (6 of 6); in 8-bit 4 of 6, because 8-bit arithmetic
rounds differently with another number of threads and near-ties flip. Memory in use, without the video: Hush today 3.0 GB;
main model + FLARE 2.7 to 3.1 GB, both + FLARE 3.6 to 4.1 GB. **A Mac was not measured.** 3 s on an M4 looks safe from these numbers, but that is an inference.

FLARE's search now runs on the shared-tree layers of `hush/beam.py` (`hush/flare_search.py`): identical lists in 32-bit on
15 of 15 clips, 14% faster on one thread. Its cost is real arithmetic; a smaller beam would save more, but changes the method.

## Learning one person

Four tuning speakers of `eval/cohort.py`, 20 clips each, tested on 50 sentences each from other days. Words wrong, mean of two seeds,
change from trained Hush over people, language model 0.3:

| | All four | Without S03 (see below) |
|---|---|---|
| Hush as shipped | 13.4% | 13.7% |
| FLARE alone, as shipped | 12.7% | 13.3% |
| Vote, nothing trained | 10.3% | 10.7% |
| Hush trained, both models (today) | 11.7% | 11.9% |
| FLARE alone, whole encoder trained | 11.5% (-0.2, -1.4 to +1.1) | 12.3% (+0.4, -0.5 to +1.8) |
| Vote, only Hush's side trained | 10.4% (-1.3, -2.2 to -0.4) | 11.0% (-1.0, -2.1 to +0.2) |
| **Vote, both sides trained** | **9.8% (-2.0, -2.7 to -1.1)** | **10.3% (-1.6, -2.5 to -0.5)** |

Three of S03's training clips first showed a background object instead of the mouth. The table is from the repaired clips; with the faulty ones the
vote was 9.9% and Hush 11.6%. The two comparisons below (LoRA, compressed form) and the face-stream numbers with Hush trained are from before the repair.

- **Which layers:** the whole encoder. LoRA had looked good on 2 CREMA-D actors and learned almost nothing here (12.6% against 11.6% for the whole encoder), so it was dropped.
- **Size:** the change is stored as its 32 strongest directions per matrix, 43 MB. That costs nothing measurable (vote 10.0 against 9.8%,
  one seed).
- **Time:** about 4.2 minutes for FLARE and 4 to 5 for Hush on 4 cloud cores.
- **Training FLARE too** gave 9.8 against 10.4% on these four people, not a proven gain. At webcams it is needed, see below.

These four people speak aloud into good cameras; 5 of the cohort's speakers are kept for a final test and were not touched.

**The same at home webcams.** Four tuning people of the webcam list (W01 to W04, fingerprint a1bca289bb42), 20 clips each, two seeds, language model 0.15,
the arms fixed beforehand. **Training and test clips come from one recording, so the gains from training look larger than they would on another day.** The
gain of untrained FLARE is not touched by that. The second column has only the clips that two speech recognizers heard word for word alike.
Changes over people:

| | All 167 test clips | The 132 heard alike | W01, W02, W03, W04 (all clips) |
|---|---|---|---|
| Hush as shipped | 50.3% | 47.9% | 57, 72, 87, 13 |
| Vote as shipped (the option) | 46.0% (-4.2, -7.2 to -2.5) | 43.6% (-4.3, -7.8 to -2.6) | 55, 64, 80, 10 |
| Vote as shipped, both Hush models | 44.9% (-5.4, -9.8 to -2.8) | 43.4% (-4.5, -8.7 to -2.4) | 55, 62, 78, 10 |
| Hush trained, both models (today) | 34.7% | 31.9% | 32, 53, 62, 12 |
| FLARE alone, trained | 33.5% | 31.5% | 36, 49, 56, 11 |
| Vote, only Hush's side trained | 37.3% | 34.6% | 40, 56, 65, 10 |
| **Vote, both sides trained** | **31.5%** | **29.3%** | 32, 49, 54, 9 |

- Against trained Hush, the vote with both sides trained is ahead: -3.2 (-6.2 to -0.9), heard alike -2.7 (-5.7 to -0.8). It is ahead for three people and level for W01.
- **With only Hush's side trained the vote is worse than trained Hush:** +2.6 (-1.2 to +6.5 over people, +0.7 to +4.8 over sentences), worse for three of four.
  Training FLARE too brings -5.8 (-9.7 to -2.0). Where training changes much, an untrained voter with equal weight pulls the wrong way. With good cameras, where
  training changed little, it did not.
- **At good cameras an untrained FLARE beside a trained Hush did no harm** (NASA speakers above: 10.4% against 11.7%, -1.3, -2.2 to -0.4). **At webcams it did.** The app cannot
  know beforehand which case it has, so FLARE stays out of a personal model unless it was trained too. For people like the four NASA speakers that rule gives up
  1.3 points where there is too little memory to train FLARE; with enough memory it costs nothing. This is a safety rule, not a tuned number.
- The check on held-out clips used to compare the vote with the trained main model alone. That could let a harmful vote through, because both trained models
  together read better than one. It now compares with both. The second model is trained for that, which adds its training time (2 to 4 minutes here).
- **Memory, one real run** (`--fit --flare`, W01, 20 clips of up to 8.2 s plus 7 set aside, 4 cloud cores): training FLARE took the process from 5.6 to a peak of 11.2 GB, so
  5.6 GB on top; the app asks for 6. Training Hush alone peaked at 9.2 GB. By these numbers a Mac with 8 GB cannot train FLARE and the rule always applies there; one with 16 GB
  can if few other programs are open. Not measured on a Mac. Times: Hush's main model 3.2 minutes, FLARE 7.4, the second model for the comparison 3.7. Longer clips take more.
- In that run the path worked as meant (FLARE stayed: 28.0% against 34.4% on 7 clips, far too few to say anything about accuracy). Changing a running app
  from a personal model with FLARE to one without it gave the same text and scores on 6 clips as starting Hush with that model.
- Four people are few: the intervals over people rest on them. Two of them have dark pictures, and in about four of one person's training clips a hand passes the mouth. All of it stayed.
- Cut from the same list on the same machine: training and reading with 4 threads, votes with 1. Compare only with the Hush rows here.

**The eight reporting people, one look.** *Plan, written on 2026-12-23 before their clips were built here.* W05 to W12 of the webcam list (fingerprint 395c20dbed2b), 20 recorded clips
each, 323 test clips. The same arms as for W01 to W04, two seeds, language model 0.15, 8-bit votes, the same script. Per person and in total, for all clips and for those
both speech recognizers heard alike. Training and test clips again come from one recording.

1. **The question that counts:** both sides trained, is the vote ahead of trained Hush (both models)? Measure: the change in words wrong, mean of two seeds, all test clips, 95% interval
   over people. Below zero throughout: confirmed. Zero inside: not settled. Above zero throughout: FLARE should not be trained in the app. Expected: about -3 (W01 to W04: -3.2, -6.2 to -0.9).
2. **FLARE as shipped** against Hush as shipped, nobody trained. Expected: about -4 (-4.2 there, -4.3 on benchmark dev, -5.4 on the outside webcams).
3. **The safety rule:** is an untrained FLARE beside a trained Hush harmful again? Expected: between -1 and +3. The rule stays either way, unless the vote is ahead throughout its interval both
   here and at the NASA speakers; then I say that the rule costs something at webcams too.

Everything else in the table is description. Nothing is changed or chosen after this look.

*Added on 2026-12-23 before any of the eight was read or trained:* the work is split over two machines. W05 to W08 (fingerprint ed723416f115) run here, W09 to W12 (feef4a2a8941) on
r6/silent's machine, with the same commit and one script (`eval/r6_flare_people.sh`). All arms of a person run on one machine, so every change is measured within one machine. It stays one look:
nobody reads the numbers of one half on their own, and the two files of wrong words per clip are put together here (`eval/r6_flare_counts.py`).

- **Machine check first,** on W02, a tuning person: untrained Hush, untrained FLARE and FLARE trained with seed 0, against this machine's counts (`eval/r6_flare_w02_counts.json`). Limit: each
  untrained arm within 1% of W02's words in total, the trained one within 5 points of words wrong (two seeds on this machine lie 4 points apart for W02, and other processors round
  differently). Outside the limit: stop, and W09 to W12 run here instead.
- *Passed on 2026-12-23:* the same number of wrong words on all 40 clips, for the trained arm too.
- The check says that the other machine does the same work. It cannot show that single readings are equal, and trained models will not be.

*Result, read once on 2026-12-23, when both halves were in:* 323 test clips, 4,878 words; heard alike 208 clips, 2,863 words. Changes over people.

| | All 323 test clips | The 208 heard alike | W05 to W12 (all clips) |
|---|---|---|---|
| Hush as shipped | 44.4% | 43.5% | 71, 31, 18, 73, 31, 43, 33, 58 |
| Vote as shipped (the option) | 40.5% (-3.9, -8.3 to -0.7) | 38.0% (-5.4, -10.9 to -0.0) | 62, 31, 18, 72, 27, 44, 31, 43 |
| Vote as shipped, both Hush models | 38.7% (-5.7, -11.0 to -1.7) | 36.6% (-6.9, -13.0 to -1.3) | 60, 27, 17, 73, 25, 41, 30, 39 |
| Hush trained, both models (today) | 34.8% | 31.0% | 44, 21, 16, 63, 27, 39, 27, 39 |
| FLARE alone, trained | 30.2% (-4.5, -7.1 to -1.9) | 28.1% (-2.9, -6.5 to +0.4) | 46, 16, 15, 58, 23, 37, 19, 28 |
| Vote, only Hush's side trained | 36.3% (+1.6, +0.3 to +3.1) | 33.5% (+2.5, +1.1 to +4.2) | 50, 25, 18, 64, 26, 40, 28, 40 |
| **Vote, both sides trained** | **29.7% (-5.0, -7.1 to -3.0)** | **26.2% (-4.8, -7.0 to -2.3)** | 43, 16, 15, 57, 25, 32, 19, 30 |

Rows two and three are compared with Hush as shipped, the last three with trained Hush. Trained rows are means of two seeds.

1. **Confirmed: training FLARE too helps.** -5.0 points, better for all eight (by 1.5 to 9.5 points). The two seeds agree in direction, not in size: -3.1 (-5.1 to -1.1) and
   -6.9 (-9.4 to -4.5).
2. **FLARE as shipped helps here too,** as much as expected, but unevenly: most of the gain comes from two people (W12 -15, W05 -8). Four changed by about a point or less.
3. **The safety rule stays.** An untrained FLARE beside a trained Hush was worse for seven of eight.

- Not one of the three questions, but worth knowing: trained FLARE alone reads almost as well as the vote (30.2 against 29.7%; -0.5, -1.8 to +0.6). After training, most of the gain is FLARE's.
  **It is no reason to drop the vote.** On the people used for choices, counted from the runs stored earlier, trained FLARE alone is worse than the vote: W01 to W04 33.5 against 31.5% (+2.0, +0.6 to
  +3.5), the NASA four 11.5 against 9.8% (+1.7, +0.5 to +3.1). So a faster app with FLARE alone after training was not pursued, and its time was not measured.
- What this does not show: how much of the training gain is left on another day (one recording per person), silent mouthing, a Mac. Eight people are still few.

**All three trained.** *Written on 2026-12-24 before any reading with all three trained models.* Keeping Hush's second model beside FLARE has helped on every set, but only untrained. Does it help
after personal training? W01 to W04 only, people already used for choices; the 20 training clips, both seeds and the trained models are those of the table for W01 to W04. Nothing is trained again.

- Compared: both Hush models and FLARE, all trained, against the main model and FLARE, both trained (the app's option), and against both trained Hush models. Language model 0.15, beam 20,
  vote weight 0.9, 32-bit (the earlier table's votes were 8-bit, so the option is read again in 32-bit). All 167 test clips, mean of two seeds.
- **Rule: worth offering in the app if the mean is better than the option's by 1 point or more and none of the four is worse by more than 1 point.** Otherwise the option stays as it is.
- Also given: per person, each seed, paired intervals over clips and over people, peak memory and seconds per clip with 8-bit decoders.
- Expected: about 1 point better (untrained on these people: 44.9 against 46.0%). A close call at the limit is therefore likely, and with four people the interval will probably include zero.

*Result, read on 2026-12-24 (167 clips, 2,717 words, mean of two seeds):*

| Trained on 20 clips | Words wrong | W01, W02, W03, W04 | Seconds per clip | Memory in use (peak) |
|---|---|---|---|---|
| Both Hush models | 34.7% | 32.2, 53.1, 62.2, 12.2 | 1.9 | 5.0 to 5.2 GB (5.6) |
| Main model + FLARE (the option) | 31.4% | 31.7, 48.7, 53.4, 9.2 | 2.0 to 2.1 | 4.3 to 4.4 GB (5.0) |
| **All three** | **29.3%** | 29.5, 44.4, 52.8, 8.3 | 2.9 to 3.0 | 6.5 GB (7.4) |

- **The rule is met.** All three against the option: -2.0 points (-3.3 to -0.9 over clips, -3.7 to -0.8 over people), better for all four (-2.2, -4.3, -0.5, -0.9). The seeds agree: -2.2 and -1.9.
  Against both trained Hush models: -5.3 (-6.9 to -3.9 over clips, -8.9 to -3.2 over people), better for all four.
- That is twice what was expected. These four people have been used for choices before, and four are few, so the true gain may well be smaller. Training and test clips come from one recording.
- **Price:** about 0.9 s more per clip and about 2 GB more memory. Time and memory: 24 test clips of 6.7 s on average, 8-bit decoders, 4 cloud cores, two rounds, one process per version, with a personal model
  loaded. The seconds count the whole reading from finished mouth crops; in the app the front-ends run while the person speaks, so the wait after the last frame is shorter (untrained, 5 s takes: 1.41 against 1.08 s).
- Not measured: a Mac; the peak while all three are trained in one go; FLARE's part in the compressed form the app stores (elsewhere that cost nothing measurable). Training the second model took 3.7 minutes in the run described above.
- Script: `eval/r6_flare_three.py`; `eval/r6_flare_three_counts.json` has the wrong words per clip.

**In the app: `--three-models`** (off by default, `hush/three.py`). `--flare` alone does what it did.

- *Who votes.* All three without a personal model, or with one made for all three. A personal model made for the main model and FLARE keeps the second model out; one made for Hush's models keeps FLARE out; one line
  says so. No untrained model reads beside a trained one. If FLARE fails while reading, both Hush models go on.
- *Training* goes in turn, and each part gives its memory back before the next: both Hush models, then FLARE alone, then all three together for the check. All three are kept unless another version has
  3 points or more fewer words wrong on the set-aside clips (`MARGIN`); if another one was a little better, Hush prints both numbers. Nothing is kept that reads worse than the untrained models. Every part is trained once. It stops before any training if memory is short or FLARE cannot be loaded.
- *Memory, one real run* (W01, 20 clips of up to 8.2 s, 7 set aside, 4 cloud cores, 14 minutes in all): both Hush models 5.4 GB at the peak, FLARE 9.0, the last check 7.0. Training therefore asks for 10 GB of free memory.
  (`--fit --flare` peaked at 11.2: there Hush's main model stays loaded while FLARE learns.) Reading asks for 7.5 GB.
- *Why a margin.* That run was made without one, and all three had 29.6% of words wrong, the main model and FLARE 28.0%, both Hush models 34.4%, on 7 clips. So the second model was left out for a difference of
  about two words (with the margin it stays), although in the comparison above all three were 3.0 points better on this person's 43 other clips. The check guards against a version that does harm; between two good ones it says little with so few clips.
- *Time*, 8-bit decoders, 4 cloud cores, 4 takes read twice each, a personal model loaded, the three versions in turn. "Wait" is after the last frame, with the front-ends running while the person speaks:

  | Take | Both Hush models: wait (longest), whole reading | Main model + FLARE | All three |
  |---|---|---|---|
  | 3 s | 0.53 s (0.69), 0.71 s | 0.61 s (0.77), 0.84 s | 0.84 s (0.89), 1.20 s |
  | 5 s | 0.86 s (1.04), 1.23 s | 0.96 s (1.31), 1.37 s | 1.26 s (1.71), 2.01 s |
  | 10 s | 1.81 s (2.12), 2.75 s | 2.12 s (2.48), 3.06 s | 2.85 s (3.73), 4.35 s |

- *A Mac was not measured.* The crash a user had there after training (a table left on the GPU) is covered by a test that fails without its fix, for both decoders, in the search and in the scores Hush gives FLARE's sentences.

## The licence question in ten lines

1. **Who published it:** the paper's authors. Their code repository (github.com/jxzhanggg/flare) links the weights page.
2. **What the label says:** MIT, on the code and on the weights page. MIT allows any use, also in an app, also commercial.
3. **The weights page is under an anonymous account** (made for the paper's blind review); the repository's MIT licence is in the first author's name.
4. **The code is partly built on Meta's AV-HuBERT**, whose licence allows non-commercial research only; several files still carry
   its header. Hush contains none of that code: its FLARE reader was written anew.
5. **What it was trained on:** about 4,966 hours of video: LRS2, LRS3, VoxCeleb2, AVSpeech, AVYT-talking.
6. **Two of these are for non-commercial research only:** LRS2 (under an agreement with the BBC) and AVYT-talking (no redistribution).
   The paper lists the other three as CC BY or CC BY-SA.
7. **What is unclear:** whether limits on training video reach the numbers a model learned. No line in the paper or on the page
   claims the BBC or the AVYT owners agreed, and I know of no settled answer.
8. **Compared with today, FLARE's label is the clearer one.** Hush's first model comes from a repository whose README allows its code
   "for non-commercial purposes" only, the second from one that says its models "may have their own licenses or terms and conditions
   derived from the dataset used for training" (details below). FLARE's authors say MIT. New with FLARE is AVYT-talking.
9. **What the option does:** it is off. With `--flare` the user's computer fetches the weights from the authors' page and says so first. Hush passes on nothing.
10. **If the answer turns out to be no:** remove five files and the option; personal models then need training once more.

Being free and open source helps the case, but it is not the same as "non-commercial research". This is not legal advice.

## Where it comes from, and what the licences say, in detail

The facts the decision was based on, checked on 2026-12-23:

- **The source is the authors'.** `github.com/jxzhanggg/flare` (commit 7c8f76c), file `flare/README.md`, names
  `huggingface.co/Anony94/FLARE-checkpoints` as the place of its weights. SHA-256 of the two files used, equal to what
  that page lists: Base `fe8c8eca…c842853b` (2.13 GB), Large `ceaaf364…227cbf25` (4.85 GB).
- **The label is MIT, for both.** The repository has an MIT `LICENSE` in the first author's name; the weights page says
  `license: mit`.
- **Some of the authors' code is not theirs to relabel.** Several files (`hubert_asr.py`, `hubert_dataset.py`,
  `decoder.py`, `resnet.py`, ...) keep the header of Meta's AV-HuBERT, on which they build. AV-HuBERT's own licence allows
  "non-commercial research purposes" only. Hush uses none of that code: `hush/flare.py` was written from the paper and
  the shapes of the tensors, after reading the authors' code to learn the order of operations.
- **The training video includes sets with limits.** The paper's appendix B lists LRS2 ("available for non-commercial
  academic research" under a BBC agreement) and AVYT-talking ("non-commercial academic research only; no
  redistribution", 29% of the pre-training hours), beside LRS3, VoxCeleb2 and AVSpeech, which it lists as CC BY or CC BY-SA.
- **What nobody has settled** is whether such limits on training video reach the numbers a model learned from it. The
  authors act as if they do not.

**The models Hush uses today** (read on 2026-12-23; found while making this comparison):

- *First model* (`LRS3_V_WER19.1`) and, as far as Hush's setup shows, its language model: from
  `github.com/mpc001/Visual_Speech_Recognition_for_Multiple_Languages`. Its README: "the code can only be used for comparative or
  benchmarking purposes. Users can only use code supplied under a License for non-commercial purposes." Its LICENSE is
  BSD-like, with two added points: "individual research and private study", and that the BBC's content must not be used to
  train models "that will be sold commercially". Neither names the weights. The code files Hush has from there (`pipelines/`) say
  Apache 2.0 in their own headers, which contradicts the README.
- *Second model* (`vsr_trlrs2lrs3vox2avsp_base`): from `github.com/mpc001/auto_avsr`, code Apache 2.0. On the models: "may have their own
  licenses or terms and conditions derived from the dataset used for training." Its file name lists LRS2, LRS3, VoxCeleb2 and AVSpeech.
- Hush downloads both, and the language model, from copies on Hugging Face (`Amanvir/...`, `PLB/...`), whose pages state no licence.

So the owner's decision on FLARE is best made together with one on these. If research-only terms are taken to reach the
weights, that is a problem for Hush as it is, not only for this option.

What it means for a free, open-source app, in plain words:

| Choice | For | Against |
|---|---|---|
| `--flare` downloads the weights from the authors' page on request (chosen) | same footing as the second model; the authors say MIT; Hush passes on nothing | if the LRS2 or AVYT owners object, or the MIT label proves wrong, it must be taken out |
| Allow only a file the user fetched (`--flare FILE`), without the download | Hush neither distributes nor downloads | fewer people will use it; the licence question does not go away for them |
| Leave it out | no new risk | gives up the gain above |

A later paid version of Hush would have a weaker case than a free one.

The files are Python pickles. They were read with `torch.load(weights_only=True)` and empty stand-ins for the three
helper classes in them (a dictionary and two tokenizer classes), so nothing in them was executed.
`hush/flare_get.py` fetches only the tensors needed for reading (1.1 GB instead of 7), checks each piece against the
file's CRC-32, and stores them in 16 bits (0.33 and 0.77 GB); the result is identical to converting the full files. The authors' numbers are 16-bit already: the 32-bit file
all measurements here used holds exactly the same values as the file the app fetches (largest difference 0).

## Privacy

Hush promises to keep only mouth crops on disk. Reading a face in memory while the person speaks keeps that promise;
storing face clips for personal training would break it.

**On the open benchmark nothing was lost by leaving the face out.** Untrained, on 92 webcam and studio clips, the face stream made FLARE no better in 8 forms
(above). The option therefore uses lips only, trains on the mouth crops Hush keeps today, and changes nothing about what is stored.

On the four cohort speakers, who look into good cameras, the untrained face stream may help a little: FLARE alone 12.7 -> 12.0%, the vote 10.3 -> 9.8%,
the vote with Hush trained 10.4 -> 9.9% (-0.5, -0.8 to -0.1 over the four people, but -1.3 to +0.3 over sentences). Four people are too few for the
first interval to mean much. This gain, if real, would not need any stored face: it is FLARE as shipped, reading a face in memory.

**Whether the face helps after personal training is not known.** The only trained numbers are from 2 CREMA-D actors with 6 sentences to learn and 6
to test: the front-end trained on lips and face 9.8% of words wrong, the front-end trained on lips only 16.0%, the whole encoder trained on lips only 10.7%.
Two actors in front of a studio camera decide nothing: the same clips had also made LoRA look good, which did not
hold on four other people. The comparison on those four was started and stopped before any trained result, because it could only lead to an option
that needs whole-face pictures, and that is the owner's choice to make first.

If the owner ever wants it, these are the ways, from least to most intrusive:

| Way | Kept on disk | Price |
|---|---|---|
| Lips only (now) | mouth crops | none on the open benchmark, perhaps half a point with good cameras; unknown after training |
| Face read live, FLARE as shipped, only Hush trained | mouth crops | none; perhaps half a point better with good cameras, but no better or worse at webcams |
| Face read live, FLARE trained on mouth crops only | mouth crops | not measured; the model learns the person with an empty face stream and then meets a full one |
| Train right after recording, faces only in memory | mouth crops | not built; later trainings (new clips, new versions) have no faces for old clips |
| Keep the face as numbers from the shared front-end | features that still identify the person | not built; useless once the front-end itself is trained; not anonymous |
| Keep small face pictures (96x96, grey), only after a clear yes | recognisable face clips | breaks today's promise; needs a switch, a text and a delete button |

Recommendation: stay with lips only.

## How to repeat it

```
python -m hush.flare_get                                          # the weights, from the authors' page
python eval/openbench.py fetch                                    # clips of the open benchmark, dev
python eval/r6_flare_openbench.py dev                             # clip store
python eval/r6_flare_decode.py --enc ...                          # lists and encoder outputs, resumable
[LM=0.15] python eval/r6_flare_single.py STORE RUNDIR             # the vote tables
python eval/r6_flare_personal.py run ...; ... report ...           # needs eval/cohort.py and its speakers, not on main yet (branch r6/cohort)
python eval/r6_flare_together.py                                  # waiting time
```

Each script says its arguments at the top. Every number is in `eval/r6_flare_results.log`.

## What is still open

- Silent speech: `eval/r6_flare_sonispeech.py`, about 12 minutes of training plus the reading, one block to paste. It has run on stand-in clips
  (9 GB of memory at most), never on SoniSpeech.
- A Mac: time, memory, 8-bit against 32-bit. A live camera.
- Personal training over several days at webcams: so far, training and test clips came from one recording.
- Which words are marked as doubtful and when a result is "Not sure", with FLARE's score added.
- Where Hush learns only from normal use, without recorded clips, there is no true text, so nobody checks whether FLARE helps this person.
- `--context-search` together with FLARE.
