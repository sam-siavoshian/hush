# Where Hush's errors are lost, and how low they could go

Scripts: `eval/r6_diagnose_*.py`. Numbers: `eval/r6_diagnose_results.log`. Code: `hush/roi.py`, `hush/stream.py`
(`--steady-crop`, commit 965567d on branch r6/diagnose, not merged; the crop scripts `bound`, `crops` and `steady` need it).

Clips: the 661 LRS3 test clips on the coordinator's machine, 5,018 words, 205 talks. The app's default reading (two
models, beam 20) gets **24.0%** of words wrong (95%: 21.6 to 26.5). Rows 0-199, 300-499 and the 261 others get 23.9%,
22.1% and 25.5%. This is a measurement on all clips; where something was chosen, it says so.

## Summary

1. **Jumps of the crop hurt when we put them in; taking out the natural ones does not win the words back.** Steady clips given the jumps of
   shaky ones go from 20.0 to 39.1%. Steadying every clip gives -1.15 (-2.86 to +0.42) on the 461 reporting clips of LRS3 and +0.1
   (-1.4 to +1.6) on 273 webcam clips (r6/openbench). Today's crop stays; `--steady-crop` was not merged.
2. **Today's errors are reading errors, not a search problem.** In 355 of 370 wrong sentences the model scores the wrong text above the
   truth. A perfect search would win at most 1.1 points.
3. **Most wrong text does not look like the truth on the lips.** Exact look-alikes are 0.5 to 2.2% of the errors. This does not
   make look-alikes harmless: how much they would cost a perfect reader depends on how many lip classes video really shows, from
   2 to 4% of words with 14 classes to 9% and far more with 9 (section 4).
4. **The most words are to be had from new candidate sentences judged by lips and language model with the earlier text**
   (section 6), and from new information: a second take and personal training.

## 1. Search or model

The true sentence is scored with exactly the parts and weights of the beam's score, and compared with the first guess.

| | sentences | words lost | points of WER |
|---|---|---|---|
| truth scores higher: search error | 15 | 47 | 0.94 (0.4 to 1.6) |
| truth scores lower: model error | 355 | 1,158 | 23.1 (20.7 to 25.5) |

- Scores from the beam and scores computed afterwards differ by up to 0.35 (95%), because the decoders are 8-bit. Only 9 of
  the 15 search errors are beyond 0.3.
- A sentence can hold a search error at one place even if the whole truth loses. Putting the truth in place by place (all
  combinations) and keeping the best-scoring mixture gives 22.9%: a perfect search is worth **1.1 points** at most.
- A beam of 60 on 99 clips (nearly all of them wrongly read ones, rows 0-199; stopped there to free the machine) changes 317 wrong words to 311 (9 sentences better, 9 worse).
- The best of the first 10 sentences is 15.6%, the best of the whole list 14.6%.

Who prefers the wrong text in the 355 model errors:

| part | sentences where it prefers the wrong text | sentences the truth would win without it |
|---|---|---|
| attention decoder 1 / 2 | 290 / 299 | 18 / 27 |
| both decoders | 322 | 56 |
| both CTC heads | 305 | 7 |
| language model | 259 | 31 (58 words, 1.2 points) |
| both decoders and both CTC heads | 324 | 96 |

In 324 of 355 the lip parts together prefer the wrong text. (An early message said 304; that count was from 624 clips.) Two thirds of all errors sit in the 161 sentences where at least half
the words are wrong: the reader loses the thread and writes a fluent other sentence.

## 2. What the lips could settle

Truth and guess are lined up word by word (edit distance; between equally short alignments, words spelled alike are paired).
Each run of wrong words is one place: 496 places. Both sides become strings of sounds (CMU dictionary) and then lip classes.

| words wrong, % of all errors | 9 classes | 14 classes | 25 classes |
|---|---|---|---|
| look identical | 2.2 | 1.1 | 0.5 |
| one class differs | 9.6 | 5.6 | 5.0 |
| more, but at most a third of the classes | 12.8 | 3.5 | 2.1 |
| a third to two thirds | 59.5 | 54.6 | 40.7 |
| over two thirds | 15.9 | 35.3 | 51.8 |

The 9 classes merge nearly everything a textbook merges (t, d, n, l, s, z, k, g, h, y are one class); the 25 keep whatever a very
good reader might see. p, b, m are one class in all three.

**What this shows:** today's wrong sentences are mostly not look-alikes of the true ones. Exact look-alikes cost 0.1 to 0.5 points.

**What it does not show:**
- That the lips *in this video* showed the difference. The classes describe clear, dictionary-style speech. Fast speech drops and
  blends sounds, and a turned or blurred mouth hides classes that differ on paper.
- That look-alikes are harmless. They may start an error that the language model then turns into a different-looking sentence.
  Inside the wrong places, 32% of the replaced sounds stay in their class (14 classes) against 8% for random pairs. So
  look-alikes do pull, four times more than chance.
- Anything about people mouthing silently: LRS3 is speech aloud.

By word type: function words 19% wrong (45% of errors), other words 25% (42%), names 33% (2%), numbers 21% (1%). Names and
numbers are rare here (66 and 75 words). Added words are 2.5 points. Short sentences are worse: 33 to 37% below 6 words, 17% from 13 words on.
Faster half 26.2%, slower half 21.4%.

Speakers differ: a tenth of the talks holds 38% of the errors (and 23% of the words). After taking out chance, the spread of WER
between talks has a standard deviation of about 15 points.

## 3. The crop that jumps

"Shake" is how far the whole crop picture moves from one frame to the next (phase correlation, no text, no model).

| clips by shake | WER | share of errors |
|---|---|---|
| steadier four fifths | 18.4% | 61% |
| shakiest fifth (over 2.1 px a frame) | 45.1% (37 to 53 over talks) | 39% |

Is it the shake, or are shaky clips hard for another reason?

| test | result |
|---|---|
| shakiest fifth against the rest, alone | +26.2 points (17.8 to 34.8) |
| with length, speaking rate, left-right asymmetry (stands in for head angle), sharpness, contrast, brightness held fixed | +26.9 (18.3 to 34.8) |
| the same, each talk compared with itself | +24.0 (13.1 to 35.7) |
| inside one clip: words spoken near a jump of over 5 px against the clip's other words | +7.6 (3.3 to 11.8) |
| **100 steady clips given the jumps of shaky ones** (same speaker, same sentence) | 20.0% -> 39.1%, **+19.2** (12.8 to 25.9) |

The last row is the one that shows cause: the jumps alone double the errors. It does not say that all of the 26 points are jumps.

By eye: 220 clips, namely the 132 shakiest and 88 drawn at random from the other 529, shuffled, 12 frames each, no text or result in view.
Weighted up to all clips, the mouth leaves the crop at times in 10% of the words (52% WER), 6% are side views (37%), 5.5% blurred
or very dark (40%), and 78.5% are fine (**18.6%**). One rater (the model that wrote this study), who had seen 14 of the worst clips with
their text before. A second pass over 60 of them within the hour gave the same label in 95% (kappa 0.92). That shows
the labels are repeatable, not that another person would agree.

These crops were made by whoever prepared the file. A person facing a webcam should have fewer such clips, so the 18% of the
steady clips is the fairer starting point for Hush on speech aloud, and the shaky fifth says more about the test than about the app.

### Undoing the jumps

`--steady-crop` measures how far the picture jumped from crop to crop and cuts each crop again from the camera frame, moved back
against the fast part of that motion (Gaussian of 0.4 s, 20 crops on each side, at most 30 pixels). Position only. A steady crop is final
26 ticks (1.04 s) after it was filmed, today 6; the extra wait at the end of a take was not measured. Streamed and offline crops are identical in the tests.

On LRS3 only the finished 96x96 crop exists, so the picture is moved inside it and its border repeated. One setting for every clip. Every arm is
compared with **the same code without movement**. (An earlier version was compared with cached guesses from older code. They
score almost the same over all 661 clips, 24.01 and 23.95%, but differ by 0.5 points on rows 0-199.)

| | clips | WER | change (95%, over talks) | better / worse |
|---|---|---|---|---|
| rows 0-199 (choice) | 200 | 23.4 -> 22.6% | -0.80 (-3.00 to +1.30) | 23 / 20 |
| **rows 300-499 and the 261 others (report)** | 461 | 24.2 -> 23.1% | **-1.15 (-2.86 to +0.42)** | 71 / 49 |
| the same with a gate, shake over 0.50 px, best on rows 0-199 | 461 | 24.2 -> 23.2% | -1.03 (-2.73 to +0.52) | 68 / 48 |
| *looked at afterwards:* | | | | |
| shakiest fifth, all rows | 133 | 45.0 -> 39.5% | -5.5 (-10.8 to -0.8) | 54 / 29 |
| shakiest fifth, reporting rows only | 88 | 50.2 -> 42.1% | -8.0 (-14.9 to -1.8) | 40 / 18 |
| the other four fifths, all rows | 528 | 18.4 -> 18.5% | +0.15 (-0.77 to +1.16) | 40 / 40 |
| shakiest fifth, moved by the same amounts in a wrong direction | 133 | 45.0 -> 53.9% | +8.9 (+3.2 to +14.4) | 27 / 54 |

- **The result that was fixed beforehand, every clip on the reporting rows, includes zero.** So does the gated one.
- The wrong-direction control shows that the direction matters: moving pictures about does not help by itself.
- No harm shows on the steady clips, but up to 1.2 points of harm there cannot be excluded.
- The gain sits in the shaky clips. That is what one would expect if the correction works, but the "shakiest fifth" (over 2.1 px) was picked after
  looking at all rows, not on rows 0-199. It needed a test on other video (below).
- Tried: this setting; an earlier version without the 20-crop limit; one gate. A 6-crop reach, which would cut the look-ahead to 12 ticks, was
  started and stopped after 8 clips for lack of memory. Its accuracy is unknown.

### On webcam video

Measured by r6/openbench with the function above, cutting from the camera frame; plan fixed beforehand; 273 development clips, 59 speakers, both
models. The numbers are as reported by the coordinator; I did not run them.

| | change in WER (95%) |
|---|---|
| all clips, 40.6% with today's crop | +0.1 (-1.4 to +1.6) |
| shakiest half | +0.3 (-1.9 to +2.5) |
| shakiest fifth | -2.0 (-7.3 to +1.2) |
| next fifth | +4.2 (+1.1 to +8.1) |
| landmark centre averaged over 13 frames instead | +1.8 (+0.1 to +3.7) |
| landmark centre averaged over 5 frames instead | +1.9 (+0.8 to +3.3) |

The movement left in the picture falls from 0.57 to 0.21 pixels a frame, so the function does steady the picture. The words do not come back. **This closes
the idea**, and today's crop is better than both plain averages.

How this fits with the jumps we put in: those were large (3.9 pixels a frame), while webcam crops move by 0.57 on average, about
like LRS3's steady clips (0.68), if r6/openbench measured it the same way. Large jumps do harm, but webcam crops seem to have few of them. Natural shake seems to mark bad video (turned heads, a mouth out of the picture) more than it causes the errors.
That last sentence is an interpretation, not a test. The LRS3 gain on the shakiest fifth remains, but it was picked afterwards and did not repeat clearly here.

Training against the jumps (random crop jumps in `hush.adapt.augment`, which today moves a whole clip by one fixed shift) was considered. With so little jumping
in webcam crops there is little to win, so I do not recommend it for the app now. It could matter for video with a poor face tracker.

## 4. The floor from look-alikes

A perfect reader that sees only lip classes: the true sentence becomes its string of classes, without word gaps, and Qwen2.5-0.5B
finds the words again (beam search over all dictionary words that fit).

| lip classes | sentences | earlier text | clips | words wrong (95%) | of these, the search missed a truth that scored higher |
|---|---|---|---|---|---|
| 14 | LRS3 | yes | 100 | 1.6% (0.6 to 2.8) | 0.4 |
| 14 | LRS3 | no | 67 | 2.5% (0.9 to 4.5) | 1.6 |
| 14 | written for this study | no | 40 | 4.4% (2.0 to 7.4) | 1.2 |
| 9 | LRS3 | yes | 40 | 9.3% (4.3 to 15.9) | 2.8 |
| 9 | written for this study | no | 40 | **44%** (33 to 55) | 29.6 |

**The last row stops the simple conclusion.** With 14 classes ambiguity is a small matter. With 9 classes, on everyday sentences no model has
read and with no text before them, it can cost as much as everything Hush gets wrong today, or more. Two thirds of that 44% is my small search failing,
not ambiguity, so for this language model the true value is somewhere between about 15 and 44%.

What is assumed in the reader's favour: every class seen correctly, no sound dropped, blended or added, the number of sounds known, and
dictionary pronunciations. The language model may have read these talks. The 40 sentences written for this study cannot have been read,
but a language model wrote them, so they are probably easier to guess than what a person would say. All of this makes the floor
too low rather than too high. Pulling the other way: the gaps between words are not given, the model is small (0.5B) and the search is cut off (beam 12 for the first two rows, 8 for the others).

So the floor is a range, and it hangs on what the lips show:
- 2 to 4% of words if 14 classes are visible (up to 7% with the uncertainty of the 40 sentences);
- 7 to 9% if only 9 are, with earlier text, and 15% or more without it;
- p, b and m are merged in both. Merging them and the other pairs of the 14 classes costs 2 to 4%, so p/b/m alone cannot explain an error of 24%.
  Of today's replaced sounds in wrong places, p/b/m swaps are 4%;
- which of the two is closer to a webcam is not measured here. "Seeing, not ambiguity, is the limit" therefore holds for today's errors on LRS3 (section 2),
  not as a general statement.

What a real camera hides comes on top of this and may be the larger part. The lowest video-only LRS3
number I know of is 12.8%, with about 100,000 hours of training video (from memory, not looked up again; other papers may be lower). So 5 to 12% is
my judgement of where a very good reader would end up on this kind of video. It is not a result.

## 5. Confidence, and other readers

- The decoders' probabilities are close to honest: words given 0.9 or more are right in 95 to 98% of cases, words given about 0.13
  in 40%. They are a little too modest (said 0.73 to 0.74, true 0.80).
- The app's slot posterior is too sure: it says 0.90 on average and 0.80 is true; below 0.8 it is 12 to 17 points too high.
- For finding wrong words: slot posterior AUC 0.80, sentence confidence 0.84, CTC on the word 0.88. Together, fitted on other talks, 0.92,
  against 0.90 for slot plus sentence (+0.015, 0.010 to 0.020). `word_correction.md` found that better flags did not save keys.
- The two models make the same errors: when one misses a word the other misses it in 73 to 76% of cases (23% overall).
  ViSpeR and BRAVEn miss 72% and 74% of the words the app misses; one or the other has 41% of them in its first guess.
- As proposers and judges with an equal vote: ViSpeR -2.3 points (-3.4 to -1.1), BRAVEn -1.3 (-2.3 to -0.2), both -2.8 (-4.1 to -1.6). ViSpeR's licence forbids shipping it.
- When the app misses a word, one of the CTC heads has it in 16% of cases. CTC alone has 41% WER, so it cannot be trusted by itself.
- A linear probe that spells sounds from the frozen encoders (tested on talks it was not trained on) gets 47% of sounds wrong: 38% in
  sentences the app reads right, 53% in the others. With one wrong place corrected at a time, it prefers the truth in 37% of places
  (182 of 496). In sentences read right it prefers the truth to the second guess in 75%. So in most wrong places the encoder
  itself points to the wrong text, as far as a weak probe can tell. Adding it to the score of the first 10 gives nothing (24.01% -> 23.99%).

## 6. What each idea could bring back at most

The ceiling is what an idea could win if it worked perfectly. "Measured" is what a simple version did win. Words are out of the
1,205 wrong ones in these 661 clips. The rows overlap and cannot be added.

| idea | ceiling, words | ceiling, WER | measured so far |
|---|---|---|---|
| new candidates, checked by lips, language model and earlier text (truth handed over) | 365 to 580 | 24.0 -> 16.7%; 12.4% with weights chosen in hindsight | earlier text on today's first 10: 24.0 -> 21.6%, 20.9% in hindsight |
| the same, but only choosing among today's first 10 | 422 | 15.6% | the same numbers as above |
| a third reader (ViSpeR or BRAVEn) in the list, perfect choice | 616 to 674 | 11.7 to 10.6% | -2.3 with ViSpeR (non-commercial), -1.3 with BRAVEn |
| crops: LRS3's shakiest fifth read like the other clips | about 275 | 18.5% | steadying: -1.15 on LRS3 (not proven), **+0.1 on webcam video**: closed |
| personal training: every talk above the middle one read like the middle one | about 215 | -4.3 points | on MEAD 52.2 -> 43.9% with 20 clips, 39.3% with 150 voice-labelled ones (ROUND6.md) |
| second take | not measurable here, no repeats in LRS3 | | on MEAD 57.0 -> 49.1% (-13.1 to -2.8); 49.1 against 52.2% for simply taking the surer of the two (r6_retake.md) |
| a perfect search | 55 | 22.9% | beam 60 instead of 20: 317 -> 311 on 99 clips |
| a language model that never overrules correct lips | 58 | -1.2 points | |
| higher frame rate | not measurable at 25 fps | | only a hint: faster half 26.2%, slower half 21.4% |
| the encoders' own sounds (linear probe) or CTC as a judge | | | nothing: 24.01 -> 23.99% |

How to read it:
- The first two rows are the largest that need no new data from the user. Their ceilings assume the true sentence is in the list and has
  few strong rivals. A generator that proposes hundreds of fluent sentences will also propose better-scoring wrong ones, so the real gain is smaller.
- The lips cannot do the checking alone: in 324 of 355 model errors they prefer the wrong text. Most of the gain comes from the
  language model with the earlier text, which here is the true earlier text of the talk. In the app it is what Hush typed, errors included.
- Second take and personal training bring new information, so the floor of this table does not bind them. They were measured on MEAD, whose
  sentences are read much worse, and their points cannot be moved over to LRS3.

## Limits

- LRS3 is speech aloud on a stage, not silent mouthing at a laptop. Only the steady-crop test was run on webcam video.
- LRS3 comes as crops only: mouth size and head angle could not be measured, only sharpness and left-right asymmetry as stand-ins.
- "Ceiling" means the truth was handed over. Real candidates bring strong wrong sentences with them.
- One look at the data led to the next, so sections 3 and 5 are exploratory. The steady-crop setting was fixed before the reporting rows were read
  with it, but an earlier version had already been run on the shakiest fifth of all rows, so those rows are not blind.

## A test that depends on machine load

`tests/test_stream.py::test_a_take_restarted_at_the_30_second_limit_is_followed` fails now and then on a busy machine, with and without the
steady-crop code (5 of 8 runs on the code before it): it expects the background thread to have made a crop by then.

## Reproduce

    python eval/r6_diagnose_score.py                 # true sentence under every part of the score
    python eval/r6_diagnose_wide.py [--patch]        # wide beam; mixtures of truth and guess
    python eval/r6_diagnose_{split,look,crops,shake,models,probe,bound}.py
    python eval/r6_diagnose_llm.py score|floor|report   # language model with context; look-alike floor
    python eval/r6_diagnose_jitter.py                # jumps put in and taken out (first version)
    python eval/r6_diagnose_steady.py --arm steady --split A ...; --report
