# Can Hush learn from a correction at once, without training?

Status, 2026-12-23: **no gain on natural speech; nothing goes into the app.** A repeat on four webcam speakers with frozen settings found no gain either. **The question is closed.**

## Question

Fine-tuning takes minutes. Could a corrected sentence help the very next one? And if something helps, is it the person's lips, or only the words?

## Method

Both models vote as in the app (beam 20, 8-bit). Three ways to learn from a sentence and its true text, none of which changes the encoder:

- **Memory** (nearest neighbours). Store what the decoder and CTC saw and which piece came next; similar stored states vote while reading. Known for sound: kNN-CTC (arXiv 2312.13560), speaker-smoothed kNN (arXiv 2406.04791). We found no use of it for lip reading.
- **Closed form.** Ridge regression, solved exactly: a small linear correction of the encoder output, then an addition to the output layers.
- **The app's word list** (`hush/bias.py`), filled with the words of the learned sentences.

Controls: the same method fed with **another person's** sentences (if that works as well, it did not learn lips), and memories without certain words. No test sentence is ever in a memory.

| Data | What | Used for |
|---|---|---|
| Lombard Grid (CC BY 4.0, Zenodo 3736465) | six-word commands, 51 words, fixed grammar | settings on s8-s15, test on s16-s28 |
| r6/cohort (NASA video, generally not under copyright in the US) | natural speech, aloud, 50 test clips per person | S02 S03 S04 S06 (its tuning speakers) |

The cohort settings were chosen by loss per token on S02 S04 S06; S03 came later and chose nothing. The cohort's reporting speakers were not looked at: there was no effect to confirm.

## Results

Change in word error rate (WER) in points, 95% paired bootstrap intervals over sentences and over speakers.

### Fixed commands (Grid, 13 held-out speakers, 182 sentences, untrained 72.7%)

| After 50 sentences | WER | Change | Sentences | Speakers |
|---|---|---|---|---|
| Closed form, own | 21.7 | **-51.0** | -54.9 to -47.2 | -55.9 to -46.1 |
| Closed form, another person's | 26.8 | -45.9 | -49.7 to -41.9 | -51.3 to -40.5 |
| Memory, own | 60.3 | -12.4 | -15.2 to -9.7 | -15.0 to -9.8 |
| Memory, another person's | 60.4 | -12.3 | -15.1 to -9.4 | -15.0 to -9.7 |
| Word list | 64.5 | -8.2 | -10.8 to -5.9 | -10.1 to -6.4 |

Closed form after 1, 5, 20, 30 sentences: +38.3 (harmful), -32.2, -47.4, -50.5.

### Natural speech (cohort, 4 speakers, 200 sentences, untrained 13.1%)

| | WER | Change | Sentences | Speakers |
|---|---|---|---|---|
| Closed form, 3 own sentences | 13.1 | 0.0 | -0.6 to +0.5 | -0.4 to +0.3 |
| 5 | 13.0 | -0.1 | -0.8 to +0.6 | -0.6 to +0.4 |
| 10 | 13.6 | +0.5 | -0.2 to +1.2 | -0.1 to +1.0 |
| 20 | 13.0 | -0.1 | -0.8 to +0.6 | -0.9 to +0.5 |
| 96 | 13.2 | 0.0 | -0.8 to +0.9 | -0.4 to +0.4 |
| 20 / 96 of another person | 13.3 / 12.9 | +0.2 / -0.3 | -0.6 to +1.1 / -1.1 to +0.7 | -0.2 to +0.5 / -1.1 to +0.6 |
| 20, with the settings that won on Grid | 14.5 | **+1.4** | +0.2 to +2.5 | +0.2 to +2.6 |
| Word list, 20 | 14.0 | +0.9 | -0.2 to +2.2 | -1.3 to +3.1 |
| **Today's fine-tuning, 20** (one seed) | 11.6 | **-1.5** | -2.6 to -0.4 | -2.0 to -0.6 |

On top of fine-tuning (against fine-tuning alone): closed form +0.0 (-0.5 to +0.6) with 20 sentences, +0.1 (-0.5 to +0.9) with 96; another person's +0.1 and +0.7.

The loss per token does fall, by 0.020 after 20 sentences and 0.041 after 96 (from 0.405), but another person's sentences give 0.011 and 0.032 of that, and it does not reach the words. The same correction trained by gradient descent instead is no better (-0.012 and -0.033).
The memory was judged on natural speech by loss only: -0.004 and -0.008, another person's -0.003 and -0.006, and slightly worse on pieces it does not hold. It was not taken to beam search.

**Without S03.** 3 of S03's 20 recorded clips and 9 of the 76 other training clips show a background object instead of the mouth for part of the sentence (found by r6/objective, listed by r6/subspace, 74952e4); the test clips are clean. S03's learned rows above used them and were not run again. Pooled over S02 S04 S06 only (150 sentences):

| Change in WER | All four | Without S03 (untrained 13.2%) | Sentences | Speakers |
|---|---|---|---|---|
| Closed form, 20 / 96 own | -0.1 / 0.0 | +0.4 / +0.1 | -0.4 to +1.2 / -1.0 to +1.2 | +0.3 to +0.6 / -0.7 to +0.6 |
| Closed form, 20 / 96 of another person | +0.2 / -0.3 | +0.4 / +0.2 | -0.5 to +1.3 / -0.8 to +1.3 | +0.3 to +0.5 / -0.7 to +0.9 |
| Fine-tuning, 20 | -1.5 | -1.3 | -2.5 to -0.2 | -2.1 to -0.2 |
| Closed form on top of fine-tuning, 20 / 96 own | 0.0 / +0.1 | +0.4 / +0.5 | -0.3 to +1.1 / -0.4 to +1.3 | -0.2 to +1.1 / 0.0 to +0.8 |

The conclusion is the same: no gain. In the loss table, S02's "another person" was S03, so that number also used some of the faulty clips.

Texts read by eye: 20 sentences change 44 of 200 texts, 19 better and 19 worse. Mostly swaps of small words; fluent, so the bad ones are hard to notice.

### Cost

Closed form: 0.4-0.5 s per sentence on one free core. Memory: 0-19 ms per sentence to store; a look-up is one matrix product (not timed on its own). Fine-tuning on 20 clips, both models: 8-11 minutes here on a busy 4-core machine; recomputing the stored states after it: 2.4 s per clip.

## Repeat on webcam speakers

Four new people from r6/cohort, conference talks given at a webcam, 167 test clips, 2,717 words. The plan was fixed and pushed (aa8ac12) before any of them was read; nothing was chosen on them.

> Fixed on 2026-12-23, 15:30 UTC, before any of these people was read: W01-W04 of r6/cohort 45e853f (webcam list a1bca289bb42), settings `closed` and `closed_other` of `eval/r6_memory_cohort_main.json`, whitening from S02 S04 S06, after 20 sentences and after up to 96 (all there are: W02 78, W03 58, W04 88); another person = the next one in the list; fine-tuning on the 20 recorded clips, one run; weight 0.15 (main) and 0.3. Main comparison: closed form after 20 own sentences against nothing, at 0.15, all test clips. Every result twice: all test clips, and those both recognizers heard alike. Test and training clips come from one recording, which flatters everything that learns.

Weight 0.15, change in WER in points:

| | All test clips | Sentences | Speakers | Heard alike only (132 clips) | Sentences | Speakers |
|---|---|---|---|---|---|---|
| Untrained | 50.1% | | | 47.6% | | |
| **Closed form, 20 own (main comparison)** | **-0.8** | -2.3 to +0.6 | -3.3 to +1.1 | -0.4 | -2.2 to +1.3 | -3.3 to +1.4 |
| Closed form, up to 96 own | -0.8 | -2.7 to +1.1 | -5.1 to +2.9 | -0.5 | -2.7 to +1.7 | -5.0 to +2.7 |
| Closed form, 20 of another person | -1.1 | -2.5 to +0.3 | -3.0 to +0.2 | -0.8 | -2.4 to +0.8 | -2.3 to 0.0 |
| Closed form, up to 96 of another person | -0.4 | -2.3 to +1.4 | -3.1 to +1.2 | -0.2 | -2.3 to +2.0 | -3.2 to +1.2 |
| Fine-tuning, 20 | **-15.3** | -18.9 to -12.0 | -24.3 to -4.0 | -15.5 | -19.5 to -11.6 | -25.1 to -3.4 |
| Closed form on top of fine-tuning, 20 own | -0.2 | -1.1 to +0.7 | -1.2 to +0.3 | 0.0 | -1.1 to +1.1 | -0.7 to +0.3 |
| Closed form on top of fine-tuning, up to 96 own | 0.0 | -1.1 to +1.1 | -1.6 to +1.4 | +0.1 | -1.1 to +1.4 | -0.7 to +0.9 |

| WER per person, weight 0.15 | W01 | W02 | W03 | W04 |
|---|---|---|---|---|
| Untrained | 56.6 | 72.9 | 84.3 | 12.9 |
| Closed form, 20 own | 58.2 | 68.3 | 83.7 | 12.4 |
| Closed form, 20 of another person | 56.2 | 68.8 | 84.8 | 12.7 |
| Fine-tuning, 20 | 31.3 | 53.9 | 62.3 | 12.4 |

- **No proven gain, and nothing personal.** Another person's 20 sentences do as well as one's own (own minus other +0.3, sentences -1.2 to +1.8). A gain of up to about 2 points is not excluded. At 0.3 the picture is the same (-0.4, -2.0 to +1.0).
- W02 is the only one with a visible drop (-4.6), and gets nearly all of it (-4.1) from another person's sentences too.
- After fine-tuning, 96 sentences of another person do harm: +2.0 (sentences +0.7 to +3.4, all four people worse).
- **Fine-tuning helps a lot where reading is bad**: 19 to 25 points for the three hard people, 0.5 for W04, who is read well from the start. Training and test come from the same talk, so part of this is the recording (light, camera, position), and a new day would probably give less. Measured since, on 15 other people: -7.2 points on the same day and -4.2 on another ([r6_days.md](r6_days.md)).
- **Weight 0.15 against 0.3**: untrained 52.4 to 50.1 (-2.4, sentences -4.1 to -0.8, speakers -5.2 to -0.8), fine-tuned 37.4 to 34.7 (-2.7, sentences -4.4 to -1.0, speakers -5.9 to +0.2). Fine-tuned W04 is one point worse (11.4 to 12.4). Training gains as much at 0.15 as at 0.3 (difference -0.3, -2.3 to +1.7), unlike on the studio speakers.
- Read by eye, 12 of the 88 texts that 20 own sentences changed (37 better, 31 worse, 20 equal): mostly other wrong words in the same places.

Three of these people are very hard to read. That is not a fault of the crops as far as we can tell: r6/objective read the same clips and got within 1.3 points per person, 165 of 167 clips within two errors; the true text fits the lips better than another clip's text in all 167.

## Lips or words?

Mostly neither: on Grid it is the **format**.

- Another person's sentences give 45.9 of the 51.0 points. The person's own add 5.1 (sentences 2.0 to 8.2, speakers 1.8 to 8.9). For the memory, own against other is -0.1 (-2.1 to +1.8).
- With RED and WHITE kept out of all learned sentences, those two words are read right 45% of the time with the closed form (16% untrained, 88% when they are included). So it also helps words it never saw, by learning that these are commands. The memory gives 16%: no help at all for a word it does not hold (34% when it does).

Natural speech has no such format to learn, the models already know its language, and the gain is gone. **Grid-like command data must not be used to judge personalisation**: here it promised -51 points for a setting that costs +1.4 on real sentences.

## Side question: language-model weight 0.15 with a personal model

Asked by the coordinator because r6/openbench wants to change the default from 0.3. Same sentences, one training seed, no other weight tried. **Four studio speakers can show a harm, not prove a gain.**

| | 0.3 | 0.15 | Change | Sentences | Speakers |
|---|---|---|---|---|---|
| Untrained | 13.1 | 12.2 | -1.0 | -1.9 to 0.0 | -1.8 to -0.4 |
| Fine-tuned | 11.6 | 11.1 | -0.5 | -1.3 to +0.4 | -1.3 to +0.2 |
| Gain from training | -1.5 | -1.0 | +0.5 | -0.7 to +1.6 | +0.3 to +0.6 |

| | S02 | S03 | S04 | S06 |
|---|---|---|---|---|
| Untrained | 18.8 → 18.2 | 12.9 → 10.7 | 8.1 → 7.6 | 12.1 → 11.7 |
| Fine-tuned | 16.9 → 16.7 | 11.1 → 9.3 | 8.0 → 8.1 | 9.9 → 10.1 |

No clear harm. With a trained model S04 and S06 are one word worse each (of 654 and 563). The gain from training is about half a point smaller for all four people, because the untrained model improves more; for S04 training is now three words worse than not training (53 against 50). The best row is still trained at 0.15.

**Without S03** (see above; its untrained rows are not affected, its fine-tuned ones are): untrained 13.2 → 12.7 (-0.5, sentences -1.4 to +0.5, speakers -0.6 to -0.4), fine-tuned 11.9 → 11.9 (0.0, sentences -1.0 to +1.0, speakers -0.3 to +0.2). So the trained models' half point came from S03 alone. Gain from training: -1.3 at 0.3, -0.9 at 0.15. Still no clear harm, and with trained models no sign of a gain.

## Limits

- Four people in good studio-like video and four at a webcam, all speaking aloud. Nothing here is about silent mouthing. An effect below about 1 point (studio) or 2 points (webcam) cannot be excluded.
- Each webcam person has one recording, so learning and test share light and camera. That flatters everything that learns; the closed form still shows nothing.
- S03's transcript times are uncertain for two of its recordings.
- The curve stops at 96 sentences (no person has 200), one sentence was tested only on Grid, and fine-tuning was measured at 20 sentences and one seed only.
- Tried: about 30 settings in beam search and 5,400 memory settings per part by loss on Grid's tuning speakers; about 35 settings by loss on the cohort, of which one went to beam search, plus the frozen Grid setting. On the webcam people: that one setting only.
- For a while the CTC side of the memory was silently off (the wrapper began in training mode). Found, fixed, covered by a test; the affected rows were thrown away and run again.

The language-model weight 0.15 is the app's default since 4701166 on main (`docs/research/r6_lm_weight.md` there). The Grid and studio tables were measured at 0.3 unless they say otherwise, and the scripts keep 0.3 unless told otherwise.

## How to reproduce

`apt install libegl1 libgles2` (needed by the face tracker here). `eval/cohort.py` comes from r6/cohort (`$HUSH_COHORT_CODE` points to a checkout). Data lands in `/home/user/data`.

    python eval/r6_memory_grid.py                                    # crops of Lombard Grid
    python eval/r6_memory_cache.py grid all                          # encoder outputs
    python eval/r6_memory_cache.py cohort tune                       # ... of the cohort
    python eval/r6_memory_cache.py cohort tune 0/1 2 20              # ... after fine-tuning on 20 clips (needs about 6 GB)
    B="--bg S02,S04,S06"; C="S02,S03,S04,S06"
    python eval/r6_memory_run.py cohort $C eval/r6_memory_cohort_main.json $B --n 20,96 --out run.jsonl
    python eval/r6_memory_run.py cohort_ft20 $C eval/r6_memory_cohort_main.json $B --n 20,96 --out ft.jsonl
    python eval/r6_memory_report.py run.jsonl                        # tables; --ref closed_other compares own with other
    # weight 0.15: both run commands again with --lm 0.15, then
    python eval/r6_memory_lm.py run.jsonl ft.jsonl
    # webcam people: the same with C=W01,W02,W03,W04; --same in both table scripts keeps the clips heard alike

The method is in `eval/r6_memory_core.py` (tests: `tests/test_memory.py`), all numbers in `eval/r6_memory_results.log`.
