# Round 6: the same answer in less time

Machine for every number here: 4 cores of a shared cloud Xeon (AMX and AVX-512, 2.1 GHz). Nobody has run this on a Mac. The host
is shared, so one run can be 10-40% off; every before/after pair took turns on the same clips.

## Where the time goes (question 1)

The old code, two models, beam 20, 8-bit decoders as the app picks on this machine (`eval/r6_speed_profile.py`; search timings
with espnet's beam search, then with `hush/beam.py`):

| | 1.6 s of video | 3.0 s | 10.5 s |
|---|---|---|---|
| Encoder front-ends (mostly done while recording, `hush/stream.py`) | 0.23 s | 0.51 s | 1.84 s |
| Conformer layers | 0.25 s | 0.42 s | 1.04 s |
| Attention decoders | 0.54 -> 0.29 s | 0.55 -> 0.20 s | 4.79 -> 1.12 s |
| Language model | 0.38 -> 0.19 s | 0.34 -> 0.13 s | 2.12 -> 0.72 s |
| CTC prefix scores | 0.09 -> 0.01 s | 0.15 -> 0.01 s | 1.72 -> 0.13 s |
| Rest of the search (Python) | 0.07 -> 0.03 s | 0.07 -> 0.03 s | 0.29 -> 0.10 s |

(First version of `hush/beam.py`; the current one is another 10% faster.) Face landmarks take 14 ms a frame and crops 0.3 ms, both while
recording. In 32-bit the 10.5 s take needed 11.3 s of search; that is 2-3 times what a user will wait for.

The table is for an idle machine. **In the app it is worse**: face tracking goes on while the sentence is read and keeps one core busy, and
each small matrix product that is split over four cores waits for the slowest one. That alone doubles the search.

## The search, same answer (question 2)

`hush/beam.py` replaces espnet's `BatchBeamSearch` for every scorer the app uses (two attention decoders, two CTC scorers, the language
model, vocabulary bonus, personal language model). Anything it does not know, or a GPU search, falls back to espnet's.

| Step | 8-bit | 32-bit | Commit |
|---|---|---|---|
| espnet's search with the video-feature cache | 1.70 s | 2.39 s | |
| One token at a time over a shared tree; CTC as a matrix product; stop when the 10-best list is final | 0.51 s | 0.90 s | 8c372a7 |
| Fused query/key/value product, caches that grow in place, one mask a step | 0.46 s | 0.85 s | fd52ffa |

(Seconds of search per sentence, 12 clips, 4 threads, idle machine, `eval/r6_speed_time.py`.)

- **Key/value tree.** The keys and values of all hypotheses are nodes of one tree, and each hypothesis attends to its ancestors through a mask.
  Reordering the beam copies nothing, and a shared prefix is stored once.
- **CTC without the frame loop.** The score of "prefix + piece c" is the sum over frames t of phi(t-1) p(t, c): one matrix product. The
  recursion over frames is only needed for the 20 hypotheses that survive, as a cumulative sum. 13 times less time on the 10.5 s take.
- **Stopping.** All scores are log-probabilities, so a hypothesis only loses points. When the 10th best different finished sentence beats
  every running hypothesis, the 10-best list cannot change. (Off with a vocabulary bonus, which can add points.)

**Same result?** 195 clips (155 CREMA-D, 27 Lombard Grid, 13 takes joined to 5-12 s) in 32-bit: all 195 10-best lists identical, in order; largest
score difference 1.5e-5 (`eval/r6_speed_parity.py`). Also identical: 25 clips with a personal vocabulary and 33 with one model. The only difference ever seen was in random toy models, among sentences with more pieces
than video frames: impossible sentences, which espnet ranks at -1,000,000,128 in no meaningful order.

**In 8-bit, scores do change** (best text the same as the old 8-bit search on 94 of 98 clips). PyTorch picks the 8-bit scale from the whole batch, and the batches are now
different. Against 32-bit the new 8-bit search is as close as the old one: score error 0.24 (standard deviation; old 0.26), same best text on 95 of 98 clips (old: 93), WER 16.3% (old 16.1%,
32-bit 16.5%; noise). 8-bit decoding is touchy in general: a relative change of 5e-7 in the encoder output moved scores by 0.1 to 1.5 and flipped a
near tie. So **8-bit results repeat exactly only with the same thread count**; keep it fixed when you compare runs.

### Side by side

Three networks (two decoders, the language model) are independent within a step, and so are the two encoders.

| Search of the same 10 clips (mean 6.2 s) in the app, camera running | Wait | Encoders | Search |
|---|---|---|---|
| Every product split over all cores | 5.02 s | 1.20 s | 3.55 s |
| Networks side by side, one core each | 3.15 s | 1.17 s | 1.71 s |
| + both encoders side by side, two cores each | 2.81 s | 0.82 s | 1.72 s |

On the idle machine it is the other way round for the search (0.51 against 0.60 s), so a check at start-up picks wrong. I shipped exactly that
mistake for an hour. `hush.beam.Pace` now lets both ways take turns on real steps, keeps the faster one, and tries the other every 24th step.
The answers are identical, so this is safe. The encoders always run side by side, because there the thread count changes the last digits.

### What the user waits for

Real app (`eval/r6_speed_wait.py`: talk key, 0.23 s post-roll, reading while mouthing, both models, 8-bit), 11 open-benchmark dev clips, camera
pace, before and after taking turns:

| | Before | After |
|---|---|---|
| All (mean 4.6 s of video) | 11.23 s (slowest 20.05) | **2.63 s** (slowest 4.13) |
| Under 5 s of video (6 clips) | 7.86 s | **2.09 s** |
| 5 s and more (5 clips) | 15.26 s | 3.28 s |

8 of the 11 texts are the same; the others are 8-bit near ties, as above.

### Tried, no gain

| Idea | Result |
|---|---|
| Skip hypotheses whose own score is already below the 20th best continuation (exact) | removes 0 of 16.1 hypotheses a step; a perfect oracle would leave 11.5 |
| Score with one network first, then bound the rest (exact) | leaves 14.5 of 16.1 |
| Front-end: 2-D pooling, fused batch-norm, channels-last, `silu` | all within noise of 0.14 s for 75 frames: already at the speed of the arithmetic |
| glibc malloc settings against page faults | none |
| Speculative decoding from the CTC path, ONNX Runtime and torch.compile for the search | not tried: a step is now mostly matrix products |

### What carries over to a Mac

Less arithmetic, no copies and the stopping rule carry over to any CPU. Not known: the best thread layout (an M4 has 4 fast and 6 slow cores, and Apple's
matrix unit is shared by a group of cores), which is why the search measures it as it goes. Memory is about three times faster there than the 41 GB/s
measured here, so the fixed cost of a step (reading 54 MB of 8-bit weights per network) should matter less. Nothing here uses MPS or Core ML: the
tree changes shape at every step, which both dislike. The encoders' Core ML and MPS engines (`hush/accel.py`) are untouched and still go first.

## Spending the time (question 3)

Open benchmark, dev part, 8-bit, two models. Seconds are search only, idle machine, all settings timed in one run on 10 clips (mean 4.9 s of
video); two settings that do the same work can still differ by 10%. Change against today's setting (beam 20, language model 0.3), 95% interval over speakers.

**First 92 clips (1,200 words, 15 speakers):**

| Setting | Seconds | Words wrong | Change | Best of the 10 listed |
|---|---|---|---|---|
| Beam 5 | 0.59 | 47.9% | +2.0 (+0.3 to +3.5) | 44.4% |
| Beam 10 | 0.70 | 48.2% | +2.2 (-0.6 to +5.5) | 43.0% |
| Beam 15 | 0.75 | 45.8% | -0.2 (-0.9 to +0.4) | 39.9% |
| **Beam 20 (today)** | **0.85** | **45.9%** | | **39.7%** |
| Beam 20, drop hypotheses 5 points below the best | 0.76 | 45.8% | -0.1 (-0.8 to +0.5) | 38.8% |
| Beam 30 | 1.01 | 45.5% | -0.4 (-2.5 to +1.5) | 39.3% |
| Beam 40, drop at 5 points | 0.92 | 45.2% | -0.7 (-3.3 to +1.4) | 38.3% |
| Beam 40 | 1.25 | 44.7% | -1.2 (-4.2 to +1.2) | 38.5% |
| Beam 60 | 1.61 | 45.6% | -0.3 (-3.4 to +2.6) | 38.1% |

Beyond beam 20 the curve is flat: **more search does not buy accuracy**. A wider beam is cheap, though (beam 60 costs 1.9 times beam 20, because much of a
step is reading the weights), so methods that pick from more candidates can have them: best of 10 falls from 39.7% to 38.1%.

**What does help costs nothing: less language model.** All 130 clips (1,705 words, 23 speakers):

| Language-model weight | Words wrong | Change | Extra words | CREMA-D (155 clips) |
|---|---|---|---|---|
| **0.3 (today)** | **41.0%** | | 8.2% | 4.6% |
| 0.2 | 39.6% | -1.4 (-2.8 to -0.3) | 8.3% | 4.3% |
| **0.15** | 38.1% | **-2.9 (-5.2 to -1.3)** | 6.8% | 4.4% |
| 0.1 | 37.7% | -3.3 (-6.1 to -1.2) | 6.0% | 4.4% |
| 0 (45% less search time) | 37.5% | -3.5 (-6.6 to -1.3) | 6.0% | 5.0% |
| Beam 40 and 0.15 | 37.3% | -3.7 (-6.3 to -1.8) | 6.3% | |

0.4 was worse (first 92 clips: +2.6). It is not a length effect: dropped words stay at 5%; the language model makes the reader add fluent words that were not said.

How far to trust this:
- 32 settings were tried in all. 38 of the 130 were published later; I fixed 0.15 as the candidate before scoring them. On those alone:
  29.3% -> 27.1%, -2.2 (-5.7 to +1.1). Same direction, not proven by itself.
- The intervals are too narrow. 8-bit conformer layers, which cannot really be better than 32-bit ones, "won" 1.2 points (-2.5 to -0.3).
- It contradicts the README, where 0.15 was worse than 0.3 on LRS3 (25.6% against 24.3%, one model). A likely reason, from the audit on branch `r6/openbench`: this language
  model was trained on TED text that may contain LRS3's own test talks. Not proven.
- These speakers talk aloud, many about software. Silent everyday sentences may differ.

**Proposal: weight 0.15**, not changed here. It needs the `report` part of the open benchmark, once, and the coordinator's LRS3 copy.

Other settings, first 92 clips: second model's share 0.35 / 0.65 instead of 0.5: +2.3 / -0.9; CTC 0.05 / 0.2 instead of 0.1: +1.3 / -0.9 (all intervals include 0);
looking at 60 pieces per hypothesis instead of 30: identical; at 10: broken (92% wrong: the empty sentence gets into the first beam and wins);
dropping hypotheses at 3 points: +2.1.

**8-bit conformers** (`eval/r6_speed_enc.py`): the conformer part takes 0.17 instead of 0.28 s for 3 s of video, 0.41 instead of 0.63 s for 10 s. No loss seen (above;
CREMA-D and Lombard Grid, per-tensor weights: 105 instead of 106 words wrong of 644). Not switched on: it is not the same result, and personal models that train encoder layers would need care.

## Personal training (question 4)

A step (one clip, one model) takes 0.86 s for 71 frames: 45% convolutions, 20% matrix products, 4% optimiser, 6% dropout's random numbers.
**In 32-bit there is almost nothing to win with the same result.** The frozen layers already get no weight gradients, nothing can be kept between steps, because the
front-end below them changes at every step, and roughly 90 billion multiply-adds (estimated) in 0.8 s is about what these cores can do.

| Idea | Step time | Decision |
|---|---|---|
| AdamW in one pass (`fused`) | -0.015 s (1.7%); weights identical | shipped, 70fa3f9 |
| bf16 (autocast) | 9-29% less, only on CPUs with bf16 units | not shipped: held-out loss worse on 5 of 5 speakers (+0.07 on average), as large as a change of seed, but always the same way |
| `silu`, 2-D pooling, channels-last, malloc settings | noise | no |
| Two models in two processes, 2 threads each | 9% at best, twice the memory | no |

Bucketing by length does not apply: the recipe takes one clip per step. What gets faster is the before/after check around the training, which is mostly search. Real savings must come from
fewer steps, which is the recipe's side, or a GPU.

## When other programs hold the cores

Seconds on 4 cores beside 0, 2 or 4 busy programs (`eval/r6_speed_load.py`, 32-bit, median):

| Stage | Threads | Idle | 2 busy | 4 busy |
|---|---|---|---|---|
| Training step, spinning threads (before) | 4 | 1.12 | **20.4** | **21.5** |
| Training step, spinning threads | 2 | 1.79 | 1.77 | 4.27 |
| Training step, sleeping threads (**now**) | 4 | 1.33 | 2.09 | 4.15 |
| Both conformers side by side (3 s of video) | 2 each | 0.32 | 0.63 | 1.00 |
| Both conformers side by side | 1 each | 0.44 | 0.50 | 0.79 |
| Front end during the take, 12 frames | 4 | 0.04 | 0.08 | 0.17 |
| Front end during the take, 12 frames | 2 | 0.07 | 0.06 | 0.23 |

(The training rows with 4 threads and spinning, loaded, are single steps: each took longer than the time limit.) The cause: an OpenMP thread that is done spins while
it waits for the others, and so keeps the thread it waits for off the core. Work made of many small pieces collapses (search, training); the encoders and the front end only slow down.

- `hush/__init__.py` sets `OMP_WAIT_POLICY=PASSIVE` before PyTorch loads: waiting threads sleep. In the app no difference (6 clips: 2.37 against 2.38 s alone, 3.66 against 3.52 s beside
  two busy programs, same text). It costs a training step 19% on an idle machine.
- It only works if `hush` is imported before `torch`; `python -m hush.app` and training do that. Scripts that import torch first keep the old behaviour. The Mac's OpenMP library should obey the same
  variable; not tested.
- The streaming worker now uses as many threads as each encoder gets after the take.
- One thread for the whole search (merged by the coordinator) costs nothing on an idle machine: 0.757 against 0.758 s in 8-bit, 1.28 against 1.34 s in 32-bit (6 clips).
- `Recognizer.warm_up()`, called by the app at start, finds the fast way before the first sentence. With 6 busy programs, 32-bit: first sentence 4.9 s, later ones 4.4 to 4.8 s.
- A reading over 3 s prints one line without any text of the user: queue, vocabulary rebuild, crops, front ends, encoders, search, steps, engine, threads, cores used, load, memory.

## Sentences over 5 seconds

12 dev clips of 5.4 to 8.3 s (mean 6.4), real app at camera pace, 8-bit, taking turns (`eval/r6_speed_wait.py --shortcuts`):

| | Wait | Slowest | Encoders | Search |
|---|---|---|---|---|
| Before this step | 2.63 s | 3.99 s | 0.81 s | 1.55 s |
| **Depth limit and 8-bit conformers (now in the app)** | **2.20 s** | 3.61 s | 0.56 s | 1.38 s |

- **Depth limit.** The app asks for 40 candidates (for fixing single words), which kept the search going after the best sentence was settled. It now stops following sentences more than 8 points
  below the best finished one. Everything within 8 points is provably unchanged (31 of 31 clips in 32-bit: same candidates, order and scores), and so were the words marked as doubtful.
  The other words offered differ in 16 of 31, in far candidates with 0.5% of the probability or less. 16% less search time in 32-bit, about 10% in 8-bit.
  At language-model weight 0.15 (`eval/r6_speed_depth.py`, 31 clips, 32-bit): all candidates within 8 points and all best sentences the same, the doubted words in 30 of 31, all
  other words offered in 21 of 31.
- **8-bit conformers**, only where the start-up check picks 8-bit decoders (so not on the user's M4, which picks 32-bit). Per-channel weights, made as a copy: training and personal models use the original.
  Best text the same on 8 of the 12 clips. No more words wrong: see below.

Fixed beforehand and scored once on 146 new dev clips by 36 speakers who were not in any earlier choice (8-bit, 41.0% words wrong with the old settings):

| | Words wrong | Change |
|---|---|---|
| 8-bit conformers | 40.2% | -0.7 (-1.9 to +0.4) |
| Drop hypotheses 5 points below the best running one | 41.0% | +0.1 (-1.2 to +1.5) |
| Both, and the depth limit | 40.4% | -0.6 (-1.5 to +0.5) |
| Language-model weight 0.15 | 38.4% | -2.6 (-5.0 to +0.3); all 277 dev clips: -2.7 (-4.3 to -1.1) |

Not built:
- **Dropping at 5 points**: a third fewer hypotheses but only 3 to 6% less time, since most of a step's cost is fixed. Not worth other answers.
- **Speculative search during the take** (score the prefixes of a draft search in one batch after release; exact): a draft that stops 2 s before the end holds only 35 to 55% of the prefixes needed
  (5 clips), and hardly any step completely.
- **Reading finished parts while the person still speaks**: only takes over 6 s with a pause are read in parts, and 1 of 17 such clips had a pause. These are single sentences by selection; dictation of
  several sentences in one take may gain more.

## Limits

- One machine type, 4 shared cloud cores. No Mac, no GPU. The "before" waits in the app are inflated by the core contention described above; an M4 with more cores will gain less.
- Correctness was checked on English clips of 1.2 to 12 s. The personal language model has only a unit test.
- The open benchmark was still growing; only its dev part was used.

## Reproduce

```bash
bash eval/remote_setup.sh; apt-get install -y libegl1 libgles2      # MediaPipe needs both
# CREMA-D .flv files in /home/user/data/cremad/v, Zenodo 3736465 lombardgrid_front.zip as /home/user/data/lg.zip
python eval/r6_speed_data.py                                        # crops and encoder outputs
python eval/r6_speed_profile.py --q8 [--fast]                       # question 1
python eval/r6_speed_parity.py --ref --stride 2                     # espnet's search, then without --ref: compare
python eval/r6_speed_time.py --q8                                   # search, old and new taking turns
python eval/r6_speed_wait.py VIDEO.mp4 ... [--threads]              # the real app, key release to text; also for a Mac
python eval/r6_speed_curve.py encode; python eval/r6_speed_curve.py run beam=20 beam=20,lm=0.15; python eval/r6_speed_curve.py table
python eval/r6_speed_train.py --save base                           # training step; --save new --against base to compare
```

Data: CREMA-D (ODbL, the authors' GitHub), Lombard Grid (CC BY 4.0, Zenodo 3736465), open benchmark (public domain and CC BY, branch `r6/openbench`). Numbers:
`eval/r6_speed_results.log`.

## Proposed README text ("Speed")

> The beam search (`hush/beam.py`) scores one new word piece at a time over a shared tree of hypotheses and stops as soon as its 10 best sentences are final. Same 10-best
> lists as before on 195 clips in full precision, in about a third of the time. While the camera runs, the two lip models and the language model work side by side instead of splitting every
> small product over all cores. Together, on a 4-core cloud machine, the wait after letting go of the key fell from 11.2 to 2.6 s (11 clips, mean 4.6 s of video). Not measured on a Mac yet.
