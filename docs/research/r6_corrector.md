# A corrector trained on how lip reading goes wrong (round 6, r6/corrector)

Status: measured; nothing shipped. Full numbers: `eval/r6_corrector_results.log`.

## Question

About half of the sounds of English share their lip shape with another, so language knowledge has to fill in what
the camera cannot see. Today that knowledge is the beam search's language model (trained on TED-style text) and, with
`--context`, an untrained Qwen2.5-0.5B that re-ranks the 10 best sentences. An untrained general LLM "fixing" sentences
did nothing. Does a small model trained on how lip reading goes wrong do better? And is the beam's language model wrong
for dictation?

## Data

- **Dictation-style text** (`eval/r6_corrector_text.py`), split by document (2% dev, 2% test, `eval/r6_corrector_split.py`):
  SODA social chat (CC BY 4.0, 1.58M sentences), WildChat user turns (ODC-BY, English, non-toxic, 267k), OpenAssistant
  prompts (Apache 2.0, 30k), Dolly (CC BY-SA 3.0, 45k). Upper case, words and apostrophes, 3-20 words. No real e-mail
  corpus with a clear licence was used; SODA stands in for messages, WildChat/OASST for questions and technical chat.
- **Real video**: the open benchmark's dev part (`eval/openbench.py`, branch r6/openbench): 92 clips, 15 speakers,
  1200 words, 73 from FOSDEM 2021 talks (CC BY 2.0 BE, webcams) and 19 NASA (public domain). 87 clips have the true text
  before them. It is small: a change has to be about 2-3 points to be seen.
- **Leak check** (`eval/r6_corrector_leak.py`): no dev sentence is in the training text; the 6-word runs they share are
  stock phrases ("THANK YOU SO MUCH FOR INVITING").

## Q3: is the beam's language model wrong for dictation?

The beam adds a 16-layer word-piece language model (Auto-AVSR `lm_en_subword`) at weight 0.3.

**Text loss.** On held-out dictation-style sentences it scores 4.53 nats per word on chat (SODA), 6.37 on assistant
prompts (OASST), 7.02 on WildChat, 6.40 on Dolly. Continuing its training on the training part of the same text
(`eval/r6_corrector_lmtune.py`: Adam, learning rate 5e-5, 48 sentences a step, 500 steps = 24k sentences, 18 CPU
minutes) lowers that by 0.35 / 0.51 / 0.59 / 0.31 nats per word (intervals ±0.03-0.05). So the text is clearly out of
its domain, and a CPU-sized fine-tune moves it. The model used below ran 1500 steps (72k sentences, about 1.5 CPU hours):
3.94 / 5.64 / 6.23 / 5.95 nats per word, i.e. 0.59 / 0.72 / 0.78 / 0.45 better (7-13%; intervals about ±0.05).

**In the beam, on real video** (`eval/r6_corrector_redecode.py`: openbench dev, the same encoder outputs decoded again,
only the LM and its weight changed; `eval/r6_corrector_score.py`). Base = the app (shipped LM, weight 0.3), 46.58%.

| LM in the beam | weight | WER | change | 95% interval (sentences) | 95% interval (speakers) | fluent-but-wrong | better / worse |
|---|---|---|---|---|---|---|---|
| shipped | 0.4 | 49.42 | +2.83 | +0.52 to +5.33 | -0.36 to +5.27 | 40.75 | 10 / 23 |
| shipped (app) | 0.3 | 46.58 | | | | 38.00 | |
| shipped | 0.2 | 43.58 | -3.00 | -5.69 to -0.92 | -4.88 to -1.30 | 35.67 | 24 / 9 |
| shipped | 0.1 | 42.83 | -3.75 | -7.73 to -0.50 | -7.73 to -0.21 | 34.42 | 27 / 15 |
| none | 0.0 | 42.08 | -4.50 | -8.42 to -1.27 | -8.17 to -1.41 | 34.17 | 32 / 17 |
| fine-tuned | 0.4 | 46.17 | -0.42 | -2.44 to +1.61 | -3.49 to +1.60 | 37.25 | 17 / 18 |
| fine-tuned | 0.3 | 45.33 | -1.25 | -3.43 to +0.62 | -2.52 to -0.25 | 36.50 | 15 / 11 |
| fine-tuned | 0.2 | 43.33 | -3.25 | -6.35 to -0.83 | -6.73 to -0.51 | 34.75 | 23 / 12 |
| fine-tuned | 0.1 | 42.25 | -4.33 | -8.33 to -1.08 | -7.80 to -1.43 | 34.25 | 29 / 15 |
| half shipped, half fine-tuned | 0.3 | 45.83 | -0.75 | -2.71 to +0.87 | -2.60 to +0.93 | 37.08 | 11 / 14 |

Ten variants, all on dev. Fluent-but-wrong: wrong or added words that do not look like the word mouthed, per 100
reference words (a word "looks like" another if their mouth-shape strings differ in at most one shape in three).

What it says: on this video (technical talks from webcams, NASA interviews) the external language model does harm at the
app's weight; less is better, and none at all is best. Training it on dictation text helps a little at a fixed
weight (-1.25 at 0.3), but much less than turning it down, and at low weight the two are the same. The attention
decoder already carries a language model of its own (trained on the same kind of text), so the external one mostly adds
a second vote for TED phrasing; when the lips are poorly seen that vote writes fluent sentences that were not said
(fluent-but-wrong 38.0 → 34.2 per 100 words without it).

**Checks with the setting fixed (weight 0, chosen as the lowest dev WER above):**

| | clips / speakers | app (LM 0.3) | no external LM | change | 95% (sentences) | 95% (speakers) | better / worse |
|---|---|---|---|---|---|---|---|
| dev, speakers added later (once) | 143 / 36 | 40.57 | 38.21 | -2.36 | -5.18 to +0.44 | -6.64 to +1.31 | 42 / 33 |
| **report (one look)** | 189 / 42 | 42.79 | 39.15 | **-3.64** | -6.32 to -1.23 | -6.66 to -1.09 | 56 / 31 |
| report: webcam clips | 127 / 26 | 61.6 | 55.4 | -6.2 | | -10.5 to -2.6 | |
| report: studio or field clips | 62 / 16 | 9.6 | 10.4 | +0.8 | | -0.5 to +2.5 | |
| report: mouth wider than 90 px | 50 / 14 | 57.8 | 46.0 | -11.8 | | -19.9 to -5.3 | |

(Group rows: eval/openbench.py compare; their intervals are over speakers.) Fluent-but-wrong words on report: 33.7 → 31.1 per 100. Beam time per sentence: 4.8 → 5.4 s here (without the LM's
end-of-sentence pull, hypotheses run longer; the LM's own cost is saved).

So the gain is real on this benchmark but it lives in the hard clips. Where the lips are well seen (studio and field
video, 10% WER) the LM still helps a little, and on LRS3, where it matches the text and the video, it was tuned to 0.3
and probably helps more. That points at a weight that follows the clip's difficulty (for example the first pass's
confidence) rather than at removing the LM; that was not tested here. **Not shipped.** Before any default changes,
`eval/r6_corrector_redecode.py --lrs3 300 --w 0.0` (and `--w 0.1`, base `--w 0.3`) should be run on the coordinator's
LRS3 copy. A dictation-trained LM is no substitute: at the app's weight it gained 1.25 on dev (not significant).

## Q1: a synthetic lip channel (making training pairs without video)

`eval/r6_corrector_channel.py`. The real decoder's errors come from its language prior filling in what the lips do not
show, so the channel imitates that mechanism instead of copying error tables:

1. Truth → phonemes (CMU pronouncing dictionary, BSD licence; stress removed). Sentences with a word it lacks are
   skipped (16% of dictation sentences: mostly names and typos), which biases the training text against names.
2. What the camera saw: each phoneme is swapped with a probability that depends on how alike the two look (15 mouth-shape
   classes: same class likely, neighbouring classes less, others rare), dropped or inserted (tongue and throat sounds
   more often than lip sounds), scaled by a per-sentence difficulty (Gamma distributed) and, in some sentences, a badly
   seen stretch of several words. Two independent views of the same sentence stand for the two lip models.
3. A decoder finds word sequences whose pronunciation matches the first view: weighted edit distance at phoneme level
   (look-alike swaps cheap), a word bigram prior from the training text, a word bonus. Its candidates are scored against
   both views, then by the beam's own language model at 0.3, as in the app, and sorted.

About 0.16 s per sentence in Python. **Fitting** (`eval/r6_corrector_fit.py`): 17 settings (two rounds) on 150 dictation
dev sentences each, compared with the real n-best lists of openbench dev (92 clips) on nine statistics. Chosen and used:
noise 0.16, difficulty shape 2, prior weight 0.8, word bonus 2, same-shape cost 1.6.

| statistic | real (openbench dev, 92 clips) | synthetic, fitted (2000 training lists) | synthetic, untuned start |
|---|---|---|---|
| WER of the first guess | 46.5% | 42.7% | 42.5% |
| best of 10 (oracle) | 39.9% | 37.1% | 33.9% |
| sentences fully right | 10.9% | 17.3% | 15.0% |
| sentences more than half wrong | 35.9% | 37.1% | 37.1% |
| wrong words inside multi-word rewrites | 91.9% | 92.8% | 91.2% |
| error regions that are one word for one word | 28.3% | 21.2% | 26.0% |
| ... of which exact look-alikes (same mouth shapes) | 2.3% | 5.6% | 10.9% |
| n-best diversity (mean WER of candidates 2-10 against the first) | 0.27 | 0.30 | 0.41 |
| length of first guess / truth | 1.06 | 0.99 | 0.92 |

The fitted channel is close on what matters for a corrector: how wrong, how often wholly wrong, whole-phrase
rewrites, how different the alternatives are. It is a little too easy (more sentences fully right) and its single-word
swaps are more often pure look-alikes than real ones: real errors are less tied to mouth shapes than a viseme model
assumes (only 2% of real one-for-one swaps are exact look-alikes). Real dev is 92 clips, so the real column itself is
uncertain by a few points.

**Volume.** 12k lists with channel settings drawn at random over a wide range, plus 15k with the fitted settings
(jittered ±30% noise), each with up to 3 sentences of preceding text: 27k examples, not millions. On 4 cores the
decoder makes about 25k lists an hour, and scoring their candidates with the beam LM took as long again. That, not the
idea, limited this study.

## Q2: the trained corrector

`eval/r6_corrector_t5.py`. flan-t5-small (77M parameters, Apache 2.0) reads

    before: <last 30 words of the text before> | lips: 1. <first guess> (0) ; 2. <second> (<score gap>) ; ... 5.

and is trained to write the true sentence. CPU training, bfloat16: 300 steps of 32 on the randomised-channel lists, then
200 steps on both sets (16k examples seen, under one pass; loss 2.43 → 1.71 per token; about 1.5 CPU hours). Used three
ways, all kept on a leash by the lip models (`eval/r6_corrector_feats.py`, `eval/r6_corrector_eval.py`):

- **whole-sentence choice**: final = beam score + w · log P_corrector(candidate | input), over the 10 (or 40) best;
- **word-slot choice**: up to 30 new sentences from the n-best's word confusion network (`hush/wordnet.py`; uncertain
  slots take their other words), each scored by both lip models (teacher-forced decoders and CTC);
- **constrained rewriting**: the corrector's own 5-beam output, scored by both lip models; a rewrite or slot path may win
  only if its lip score is within τ of the first guess's (it must look like what was mouthed), then
  final = lip + 0.3 · LM + w · corrector.

Settings (w, τ) were chosen on the first 92 openbench dev clips and then fixed (`FIXED` in `eval/r6_corrector_eval.py`).

### Results

Baselines: the app's first guess (two models, beam 20, LM 0.3), the shipped `--context` re-ranker (Qwen2.5-0.5B,
untrained, weights 0.7 / -0.5, top 10, the true text before the clip as context, i.e. the same context the corrector
gets), and oracles. Change = against the first guess; intervals are paired bootstrap 95% over sentences and over
speakers. Fluent-but-wrong per 100 reference words.

**Report part, one look** (189 clips, 42 speakers, 2419 words; settings fixed on dev beforehand):

| method | WER | change | 95% (sentences) | 95% (speakers) | fluent-but-wrong | rare words right | better / worse |
|---|---|---|---|---|---|---|---|
| first guess (app) | 42.79 | | | | 33.69 | 18.9% | |
| shipped `--context` (Qwen 0.5B, untrained) | 41.26 | -1.53 | -2.68 to -0.51 | -2.79 to -0.39 | 32.45 | 22.6% | 31 / 13 |
| **trained corrector** (n-best + word slots + lip-checked rewrites) | 41.92 | -0.87 | -1.93 to +0.04 | -1.87 to +0.04 | 32.20 | 18.9% | 19 / 13 |
| oracle: best of the 10 best | 36.54 | -6.24 | | | 30.14 | 22.6% | |
| oracle: best of the 40 best | 35.76 | -7.03 | | | 29.93 | 26.4% | |
| oracle: 40 best + word-slot paths + rewrites | 34.23 | -8.56 | | | 28.32 | 28.3% | |

**Dev, speakers added after the settings were fixed** (143 clips, 36 speakers; checked once):

| method | WER | change | 95% (sentences) | 95% (speakers) |
|---|---|---|---|---|
| first guess | 40.57 | | | |
| shipped `--context` | 38.60 | -1.97 | -3.19 to -0.78 | -3.05 to -0.99 |
| Qwen `--context`, its two weights tuned on the first dev clips | 39.34 | -1.24 | -2.65 to +0.17 | -2.74 to +0.34 |
| corrector: whole-sentence choice from the 10 best | 40.46 | -0.11 | -0.45 to +0.18 | |
| corrector: word slots | 40.29 | -0.28 | -1.05 to +0.51 | |
| corrector: lip-checked rewrites | 40.12 | -0.45 | -1.26 to +0.24 | |
| corrector: all three | 39.84 | -0.73 | -1.73 to +0.22 | -1.78 to +0.16 |

On the first 92 dev clips, where the settings were tuned, the picture was the same: corrector (all) -1.17, rewrite
-1.08, sentence choice 0.00, shipped `--context` -1.08, Qwen with tuned weights -2.00. Variants tried for the corrector:
3 modes plus their combination, each over a grid of 4-24 settings (w, τ); one model (two training phases).

**On synthetic held-out lists** (the channel it was trained on; `eval/r6_corrector_syntest.py`, 200 lists): first guess
51.4%, best of 10 45.7%, corrector choosing at its best weight 50.9%, corrector writing freely 56.9%. It does not solve
the task even where training and test match, so the failure on real video is first of all the corrector's (too small,
too little training: 16k examples, under one pass), not only the channel's.

**What it does** (report, 32 changed sentences): it mostly removes repetitions and filler that the beam invents
("IT'S A IT'S A IT'S A", "SHE LIKES IT SHE LIKES IT"), and sometimes pulls a better phrase from a lower candidate
("SO I'M REALLY GLAD THAT I GOT TO THE POINT WHERE IT'S STABLE NOW", +7 words right). It does not recover names
(LIGHTHOUSE, TECTON, GITLAB stayed wrong; rare-word recall unchanged at 18.9%, while the context-aware Qwen got 22.6%):
names were mostly missing from its training text, because sentences without a CMUdict pronunciation were skipped. It
writes fewer fluent-but-wrong words than the first guess (33.7 → 32.2), about as few as Qwen.

**Time** (this machine, Xeon 4 cores; measured while another job shared the CPU, so an upper bound): the corrector adds
2.5 s median per sentence (p90 4.6 s): 0.9 s for its 5-beam rewrite, 0.5 s for the lip models to score the ~30 new
sentences, 1.2 s to score ~60 candidates. That is not "well under a second". Sentence choice from the 10 best alone
costs about 0.2 s, but it gains nothing. The shipped re-ranker took 1.5 s here (two passes over 10 candidates; the app
reads the context ahead of time, so it costs less in use).

## What it means

1. **A small corrector trained on synthetic lip errors did not beat the untrained re-ranker.** On report it gained
   0.87 points (not significant) where the shipped Qwen `--context` gained 1.53 (significant), with the same context.
   It fails even on held-out synthetic lists, so the limiting factor is the corrector's size and training (a 77M model,
   16k examples, CPU), before the channel's realism. Benster et al.'s large gain came from a GPT-3.5-class model; at
   the size that fits the time budget, the trained model learned to trim repetitions and little else.
2. **The synthetic channel can be made realistic on the statistics that matter**: error rate, the share of whole-phrase
   rewrites (93% vs 92% real), how wholly wrong sentences are, n-best diversity, length. It is the part of this work
   most worth reusing, for instance to train a larger corrector on a GPU or to test selection methods cheaply. Its
   known misses: slightly too easy, and too many pure look-alike swaps (real one-word errors are rarely exact
   look-alikes: 2%).
3. **The candidates are there; picking them is the problem.** Word slots and lip-checked rewrites lower the oracle from
   35.8% to 34.2% on report, but no selector here gets near any oracle.
4. **The beam's TED language model is the bigger lever, and it pulls the wrong way on hard video.** Fine-tuning it
   on dictation text lowers its text loss by 7-13% per word but changes WER little; turning it off cut report WER by 3.6
   points, all of it on webcam clips, while clean studio clips lost 0.8. The fluent-but-wrong rate falls with it.

## Limits

- Real data is small: 92 clips for all tuning, 143 for the check, 189 for report. FOSDEM talks dominate (technical
  vocabulary, webcams), which is closer to "technical chat" than to messages; nobody here was silent.
- The dictation text has no real e-mail and no names (sentences with a word missing from CMUdict were skipped).
- Not millions of synthetic examples: 27k. On 4 shared cores the channel, the beam-LM scoring of candidates and the
  corrector's training each took hours; a run with 10x data and a larger corrector (LoRA on Qwen2.5-0.5B, as planned)
  needs a GPU or days of CPU.
- Timing was measured with another job on the CPU; bfloat16 was not used at inference.
- The LM-weight result needs LRS3 (in-domain) before it can touch the app's default.
- Variants tried, in total: channel 17 settings; LM 10 beam configurations on dev; corrector 1 model, 4 uses, 4-24
  settings each; Qwen re-weighting 12 settings. Report looks: 3 (first guess/Qwen as references, corrector, no-LM).

## Reproduce

```
bash eval/remote_setup.sh
python eval/r6_corrector_text.py --max-docs 200000                 # dictation text (HF datasets)
# CMUdict: curl -L -o /home/user/data/corr/cmudict/cmudict.dict https://raw.githubusercontent.com/cmusphinx/cmudict/master/cmudict.dict
python eval/r6_corrector_lmtune.py --steps 1500 --out /home/user/data/corr/lm_ft        # Q3 fine-tune (resumable)
python eval/r6_corrector_lmeval.py --n 500 --ckpt /home/user/data/corr/lm_ft/lm_step1500.pth
python eval/openbench.py fetch --split dev; python eval/openbench.py fetch --split report  # branch r6/openbench
python eval/r6_corrector_decode.py --source openbench:dev --out /home/user/data/corr/real_obdev
python eval/r6_corrector_redecode.py --run /home/user/data/corr/real_obdev --w 0.0 --out redec_obdev_ship_w0.0.jsonl
python eval/r6_corrector_fit.py --real /home/user/data/corr/real_obdev.jsonl --round 1   # then --round 2
python eval/r6_corrector_gen.py --part train --n 90000 --params eval/r6_corrector_channel_params.json --out syn_train_fit.jsonl
python eval/r6_corrector_gen.py --lmscore syn_train_fit.jsonl
python eval/r6_corrector_t5.py train --data syn_train_rand.jsonl,syn_train_fit.jsonl --out t5 --steps 500
python eval/r6_corrector_feats.py --run /home/user/data/corr/real_obdev --t5 t5 --qwen 1 --out feats_obdev.jsonl
python eval/r6_corrector_eval.py --dev feats_obdev.jsonl [--dev-part new --fixed]
python eval/r6_corrector_syntest.py --t5 t5 --data syn_test_fit.jsonl
python -m pytest tests/test_r6_corrector.py
```

## Proposed text for README / plan (not applied)

- plan.md H2 part 3: "Trained correction from lip-only hypotheses, measured (r6_corrector): a 77M seq2seq corrector
  trained on 27k synthetic lip-error lists (a fitted phoneme-level channel) gained -0.87 points on the open benchmark
  (n.s.), less than the untrained Qwen re-ranker (-1.53) with the same context, and did not learn the task even on
  synthetic data. Needs a larger model and GPU training to be a fair test."
- README, under the beam's language model: "On open webcam video the TED language model at weight 0.3 writes fluent
  sentences that were not said; without it, open-benchmark report WER fell 42.8% → 39.2% (webcam clips 61.6% → 55.4%,
  studio clips 9.6% → 10.4%). Not yet a default: LRS3 must be checked, and a difficulty-dependent weight is the
  likely right form."

## Follow-ups asked by the coordinator (dev, 143 clips of speakers added later)

| LM in the beam | WER | change vs 0.3 | 95% (sentences) | webcam | studio | output/ref length | beam s/sentence |
|---|---|---|---|---|---|---|---|
| 0.3 (app) | 40.57 | | | 51.5 | 11.2 | 1.019 | |
| 0.15 | 37.76 | -2.81 | -5.22 to -0.58 | 47.3 | 12.2 | 1.016 | 5.2 |
| 0.1 | 37.37 | -3.21 | -5.86 to -0.74 | 46.8 | 12.0 | 1.007 | 4.5 |
| 0, LM removed from the search | 38.21 | -2.36 | -5.18 to +0.44 | 47.3 | 13.7 | 1.010 | 3.1 |
| 0 + word bonus 0.5 (tuned here) | 39.67 | -0.90 | -3.80 to +2.05 | 49.0 | 14.7 | 1.031 | 3.9 |
| 0 + word bonus 1.0 (tuned here) | 41.81 | +1.24 | -1.86 to +4.51 | 51.7 | 15.2 | 1.066 | 5.0 |

- A lower weight does not just write less: deletions stay level or fall; substitutions and insertions fall.
- A word bonus in place of the LM only adds insertions.
- At weight 0 the LM must be taken out of the search to save time: ESPnet drops weight-0 scorers only when the search is
  built, so changing the weight afterwards (as this study first did) still computes the LM. Times above are from runs that
  did not all have the machine to themselves.
- 0.1-0.15 keeps the webcam gain and costs little on studio video; with the coordinator's LRS3 B table (0.3 22.12%,
  0.15 21.72, 0.1 -0.27, 0.0 +0.54, none significant) that is the safe region, and 0 is not.
- **Clip-dependent weight** (`eval/r6_corrector_clipconf.py`, `eval/r6_corrector_adaptive.py`): one threshold on mean
  CTC entropy or greedy CTC confidence of the clip (known before the search), choosing between 0.3/0, 0.15/0 or 0.3/0.15;
  114 rules on the first 130 dev clips, the best ("entropy > 0.337: 0, else 0.15") checked once on the new speakers:
  37.65% against constant 0.15's 37.76% (-0.11, -1.45 to +1.39; webcam -0.23, studio +0.21). Entropy predicts a clip's
  WER (r = 0.72) but not what dropping the LM gains on it (r = 0.06). Closed: no better than constant 0.15.
