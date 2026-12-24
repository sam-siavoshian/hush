# Round 6: --context-search over several sentences in a row, on webcams

Script: `eval/r6_fusion_sequence.py`. All output, with error counts per sentence: `eval/r6_fusion_sequence_results.log`. The talks: `eval/r6_fusion_sequence_talks.jsonl`.
The method is described in `r6_fusion.md`, the test on single webcam clips in `r6_fusion_webcam.md`.

## Question

`--context-search` asks a gate whether the text before the cursor fits. The evidence of up to four earlier sentences is added up, and from two earlier sentences on
a lower threshold holds (0.4 instead of 0.6 per word). On webcams Hush's own misreadings already gave too much evidence in single sentences. Does adding it up let them,
or a wrong text, through more often?

## Answer

**Yes, more often. Whether that harms is not shown, and not ruled out.** Sentences 3 to 5, 138 sentences of 46 speakers, plain search 60.5% of the words wrong:

| Text before the cursor | Gate | Text used | Words wrong, change against the plain search (95% interval over speakers) |
|---|---|---|---|
| another speaker, Hush's reading (wrong text) | as in the app | **34%** | +0.7 (-0.4 to +1.9) |
| | without earlier sentences | 23% | -0.4 (-1.4 to +0.7) |
| | higher threshold (repair candidate) | 10% | -0.3 (-1.0 to +0.3) |
| Hush's own reading of this talk | as in the app | **74%** | -1.3 (-3.5 to +1.1) |
| | without earlier sentences | 51% | -2.3 (-4.0 to -0.7) |
| | higher threshold | 36% | -1.5 (-3.1 to 0.0) |
| the recognizer's words of this talk ("true") | as in the app | 38% | **-3.8 (-6.1 to -1.7)** |
| | without earlier sentences | 30% | -2.1 (-3.8 to -0.6) |
| | higher threshold | 24% | -2.6 (-4.4 to -1.0) |

By the rules written down before the first result:

1. **Is a wrong text used more often because of the earlier sentences? Yes:** +11 points of the sentences (+1 to +20). The lower end is close to 0.
2. **Does it harm? Not shown, not ruled out:** +0.7 points of words wrong; the interval includes 0 but reaches +1.9.
3. **Is the repair candidate worth proposing? Its rule is met, but it is not free.** With 0.6 throughout, the wrong text is used 24 points less often (-35 to -14), and
   Hush's own reading loses nothing measurable (-0.2 against today's gate, -2.1 to +1.6). But when the earlier text is right, the gain shrinks by
   1.2 points (0.1 to 2.7), about a third. The rule had no condition for that.

**Recommendation: do not change the threshold on this alone.** It trades about 1 point with wrong text for about 1 point with right text. First it should be measured
over several sentences on TED clips, where 0.4 was chosen, and the loss with a true text should be part of the rule.

## Per position

Position k has k-1 earlier sentences with a say. Text used / change in words wrong with today's gate:

| Position | Plain, words wrong | True | Own reading | Another speaker | New text under an old one |
|---|---|---|---|---|---|
| 1 | 57.2% | 48% / -0.7 (-3.0 to +1.8) | 50% / -0.3 (-1.9 to +1.3) | 24% / +0.7 (+0.1 to +1.3) | the same as another speaker |
| 2 | 56.6% | 33% / -1.7 (-3.8 to +0.1) | 41% / -0.7 (-2.9 to +1.2) | 9% / -1.1 (-2.7 to 0.0) | 22% / -1.6 (-3.6 to 0.0) |
| 3 | 61.9% | 41% / -4.0 (-7.1 to -1.4) | 72% / -2.2 (-7.3 to +3.6) | 33% / -0.5 (-2.9 to +1.6) | 61% / -1.5 (-5.2 to +2.2) |
| 4 | 65.3% | 35% / -4.9 (-11.1 to -0.3) | 72% / -1.6 (-6.4 to +2.7) | 30% / +0.3 (-2.6 to +3.0) | 59% / -1.2 (-5.6 to +2.6) |
| 5 | 54.9% | 39% / -2.5 (-5.5 to -0.1) | 78% / -0.3 (-3.9 to +3.3) | 39% / +2.3 (+0.1 to +5.0) | 72% / +0.5 (-3.5 to +4.7) |
| all | 59.1% | 39% / -2.7 (-4.4 to -1.3) | 63% / -1.0 (-2.5 to +0.7) | 27% / +0.4 (-0.4 to +1.1) | 47% / -0.6 (-2.0 to +0.7) |

- The jump comes at position 3, where the lower threshold starts. At position 2, adding up makes a wrong text rarer (9% against 17%).
- Single positions are 46 sentences each and were not decided on. The +2.3 at position 5 is one of 20 such cells; it is a reason to look, not a finding.
- "New text under an old one" (the wrong lead-in, then what was typed for this talk) was only described: used in 64% of sentences 3 to 5, -0.7 (-2.8 to +1.3).

## What stands out

- **At this error rate the evidence hardly tells right from wrong.** Median per word at sentences 3 to 5: true text 0.39, another speaker's misreadings 0.40,
  own misreadings 0.59. Own misreadings are used about twice as often as the true words (74% against 38%), and help less. A likely reason, not tested: a
  text misread by Hush resembles the next misreading.
- **The confidence condition does not protect here.** 223 of the 230 first readings were unsure (below -0.2), so the gate was asked almost always.
- With Hush's own reading, the gate without earlier sentences did best (-2.3). It was the comparison, not a candidate. Against today's gate the difference is not
  secured (+1.0 for today's, -0.9 to +3.1), and with the true text today's gate points the other way (-1.6, -3.7 to +0.2).

## How it was measured

- **Clips:** FOSDEM 2021 and 2022 talks from r6/opentrain's training list, one speaker each and one talk per speaker, from FOSDEM's server. Its held-out talks,
  everyone in `reserved.txt` and everyone in r6/cohort are left out. Of 81 talks tried 46 were usable (48 wanted): 28 had no five clean sentences in a row,
  5 no face in them, 2 no sound.
- **Per talk:** 45 s of lead-in, then five consecutive sentences cut at pauses. The lead-in gives sentence 1 a text; it is not an earlier sentence with a say.
- **The reference is recognizer output** (Parakeet, with Whisper base.en agreeing on at least 70% of each sentence), not a human transcript. All error rates include its mistakes.
- **Reading:** both lip models, the app's beam and language-model weight, 32-bit, `ContextReader` from main with its own logic for earlier sentences and `seconds=None`.
  Every sentence counts as typed, without corrections.
- **Gates:** as in the app (0.6, from two earlier sentences on 0.4); without earlier sentences (0.6); the only repair candidate (0.6 throughout).
- **Intervals:** 2,000 resamples over speakers. Each talk is also the wrong text of one other talk; the intervals ignore that link.
- **Order of events:** question, rules and candidate were committed in a84a142, before Hush had read a sentence. Before that commit the selection was loosened, because
  too few talks had five sentences in a row. The first run crashed before writing anything (39fab3a fixes the script, not the design). Nothing else was tried.

## Limits

- **These clips are harder than the open benchmark's webcam clips:** 59.1% wrong (51.5 to 66.7) against 49.9%, from 14% to 135% per speaker. The
  recognizer's mistakes add to that. For people Hush reads well, the gate may behave better.
- 46 speakers are too few to exclude a harm of 1 to 2 points.
- With the 3 s limit of the app, the second search sometimes stops early; both gains and harm would be smaller.
- People speaking aloud, not mouthing silently.

## Repeat it

```
python eval/r6_fusion_sequence.py prep --procs 2     # needs onnx-asr, faster-whisper and ffmpeg
python eval/r6_fusion_sequence.py read --procs 2
python eval/r6_fusion_sequence.py run  --procs 2     # about 70 minutes on 4 cores
python eval/r6_fusion_sequence.py show --log
```
