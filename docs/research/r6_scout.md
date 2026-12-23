# Round 6 scout: what the field knows that Hush does not use, and where the field is wrong

Written 2026-12-23. Branch `r6/scout`. How each number was checked:

- **[read]** in the paper's own text or tables during this review (or in `plan.md` / `third_model.md`, which did the same);
- **[via X]** quoted from paper X's comparison table, not from the original paper;
- **[abstract]** abstract or search excerpt only;
- **[measured]** by me, on this machine;
- **[derived]** my own arithmetic from numbers that were read.

WER = share of words wrong. "Points" are WER points. LRS3 is the usual test (1,321 TED clips).

## 1. Summary

**Three findings that change what Hush should do**

1. **There is a much better open lip reader, and it runs on a laptop.** FLARE Large (NeurIPS 2026, code and weights marked MIT by the
   authors): **15.9% on LRS3** without any language model [read], against 19.1% and 20.3% for Hush's two models. It loads
   in plain PyTorch with my port, and reads both of its inputs for a 4-second clip in about 1 second on 4 CPU cores [measured].
   Most of its gain comes from seeing the whole face when the head is turned. For a face looking at a laptop, its lips-only
   input may do as well, and the gain over Hush may be smaller than 19.1 → 15.9 suggests. A separate agent now benchmarks it.
2. **Silent, open-vocabulary, laptop-camera video now exists.** SoniSpeech (Cornell, August 2026): 9,000 sentences mouthed
   silently and the same 9,000 aloud, one speaker, filmed by a laptop's own camera [read]. `plan.md` says no such data exists;
   that is out of date. The download is behind a CAPTCHA, so **a person has to fetch it**. It is the only public test of what Hush is for.
3. **Text that comes later repairs text that came earlier.** On one-minute passages, a strong language model that sees the whole
   transcript cut the errors of *our* lip reader from 14.5% to 9.9% [read, arXiv 2612.12748]. Seeing only earlier text gave
   much less. Hush never revises a sentence once it is typed.

**Where the field is wrong, for our purpose**

- **The leaderboard does not predict use at a webcam.** On real video calls Auto-AVSR gets 70.5% of words wrong, and an LLM-based
  reader over 100%, though they score 19% and 26% on LRS3 [read]. On long passages Auto-AVSR beats USR 2.0 (14.5% against
  17.0%), although USR 2.0 wins on LRS3 [read]. So being unable to download USR 2.0 costs us little.
- **How a person moves their mouth matters more than which model reads it.** Same sentences, same camera, same model: 25.9% for
  trained lipspeakers, 45.6% for ordinary people [read]. Nobody trains the *user*. Hush could.
- **Some headline numbers are not comparable.** PV-ASR's 20.3% on LRS3 was decoded with the true previous words given; the same
  authors later report 36.7% with normal decoding. VALLR's paper gives 18.7% and 22.1% for the same result.

**Spending.** The best buy is about **$285** of rented GPU for the voiced-to-silent question, and only after SoniSpeech has been
fetched. Training a lip reader from scratch costs $11,000 to $33,000 and is not advised (section 5).

**Blocked:** SoniSpeech (CAPTCHA), TaL (needs rsync, which these machines cannot use), USR 2.0 Huge and Large and Auto-AVSR's third
model (Google Drive quota, tried once each today). No copies from third parties were used.

## 2. How these models work, and what each line of work gained

Every system has four parts. **Front-end**: turns each 40 ms frame into a vector. **Encoder**: mixes information over time; most of the
parameters. **Decoder**: writes the text. **Language knowledge**: inside the decoder, a separate language model, or an LLM.

| Line | Best example | Hours of video (labelled / unlabelled) | Computing | LRS3 WER | Open? | What its own ablations say |
|---|---|---|---|---|---|---|
| Supervised, private data | LP Conformer (Google), 570M | 100,000 / 0 | 512 TPU cores | **12.8** [read] | no | A plain linear front-end with a bigger encoder beats a clever front-end |
| | ViT3D-CM (Google) | 90,000 / 0 | - | 17.0 [read] | no | 31.4% on ordinary YouTube with the same model |
| Supervised, automatic labels | **Auto-AVSR** (Hush) | 3,448 / 0 | - | 19.1 [read] | code Apache-2.0 | Only data matters: 818 h 33.0 → 1,902 h 23.5 → 3,448 h 19.1. The quality of the automatic labels hardly matters |
| Self-supervised | AV-HuBERT Large | 433 / 1,759 | - | 26.9 with self-training, 28.6 without [read] | non-commercial | |
| | RAVEn → BRAVEn Large | 433 / 3,082 | - | 20.1 [via FLARE] | MIT | More unlabelled hours, 30 h labelled: 30.8 → 24.8 |
| | AV-data2vec Large | 433 / 1,759 | - | 28.5 [via USR 2.0] | no | |
| One model for sound, lips, both | USR → USR 2.0 Huge | 656 / 2,649 | 64 H200 × 4 days | 22.3 [via USR 2.0] → 17.6 [read] | MIT, blocked | CTC labels carry robustness on unfamiliar video, attention labels carry LRS3 |
| **Distilled from a speech model** | **FLARE Large**, 342M + 58M | 4,966 (the same video pre-trains and fine-tunes) | 8 A100 × 26 days | **15.9; 13.2 with a 7B LLM** [read] | **MIT, downloaded** | See 2.1 |
| | DistillAV Large | 433 / 1,759 | 8 A100 | 26.2 [via FLARE] | code | Whole face 34.8, lips 38.6 (433 h pre-training) |
| Audio tokens as targets | SyncVSR | 1,992 / 0 | 4 A100 | 23.4; 21.5 with LM [read] | MIT, no sentence weights | One extra loss at no cost when reading |
| | CoGenAV Large | 223 / 0 | - | none (LRS2: 20.5) [read] | code | Lip-sound contrast 22.5 → 20.4 on LRS2 |
| LLM as decoder | Llama-AVSR | 1,759 | - | 24.0 [via FLARE] | gated parts | |
| | Omni-AVSR | 433 | - | 26.6-26.8 [read] | code | |
| | DLLM-VSR (diffusion LLM, any order) | 433 / 3,305 | 245 RTX 3090 hours | 19.4 [read] | code link | True sentence length given: 17.7. **Knowing the length is worth 1.7 points** |
| | "From hype to insight" | 656 | - | 24.7 [read] | - | Bigger LLMs help little; the gain is in words, not in seeing |
| Phonemes, then an LLM | VALLR | 30 | - | 18.7 claimed; a caption says 22.1 [read] | CC BY-NC | Not replicated |
| | PV-ASR, HP-VSR, PECT (Kyushu) | 438, from Auto-AVSR | 1 A6000 | 36.7, 30.3, 29.7 [read] | - | Head pose as an input helps turned heads |
| Lip reader, then an LLM corrector | C3LS | USR 2.0 as is | hosted LLM | 18.1 → **15.5** [read] | code promised | See 2.2 |
| Synthetic video | SynthVSR | 3,068 + 3,652 generated | 64 A100 | 16.9 [read] | no | Synthetic video **alone: 100.3%**. It helps only on top of real video |
| | Catalan, no real video | 0 + 700 generated | - | lips-only 105% on real video [read] | code | The same lesson |
| Events, high-speed | TVTA | DVS-Lip, single words | 1 RTX 3090 | 77.5% of words right [read] | - | Needs a special camera |
| Head pose, several views | GLip, MuViRL, M2S-AVSR | 433-1,759 | - | 30.1, 27.0 [read] | some | Help turned heads; little for frontal faces |

Not trusted: LipsFlow (arXiv 2606.31225, "22.3% WER" from events) reports sentence error rates on a single-word data set and quotes
two different values for the same baseline.

### 2.1 FLARE: where its gain comes from

Pre-training: the model sees lips, face and sometimes sound with parts replaced, and must predict codes of what Whisper hears in the
clean sound. Its own step-by-step table (Base model, 433 h of labels, short pre-training) [read]:

| Change | LRS3 WER |
|---|---|
| Plain sound spectrum as the target → deep Whisper features | 42.5 → 36.4 |
| Transformer → improved conformer | 36.4 → 31.8 |
| Replace a span of frames by another span, instead of blanking | 32.6 → 30.7 |
| ResNet → ConvNeXt front-end | 30.7 → 30.0 |
| **Face only → face and lips** | **30.0 → 25.4** |

A catch the abstract does not mention: lips only, that last model gets 32.9. For FLARE Large, its Figure 2 shows about 22.5% with
lips only, **worse than Auto-AVSR's 19.1%**. Its Figure 3 shows why: lips-only errors rise steeply with head turn, and the two lines
meet at a frontal head, near 15-17% (read off the plots). Outside TED (WildVSR, lips only) it gets 36.9% against Auto-AVSR's 38.6%.

### 2.2 The corrector result (C3LS, arXiv 2612.12748)

| Input to the LLM | Before → after (WER) | Data |
|---|---|---|
| Best guess only | 18.12 → 17.16 | LRS3, USR 2.0, GPT-6.1-sol |
| 5 best guesses with score gaps | 18.12 → **15.53** | same |
| the same, open 35B model | 18.12 → 17.72 | same |
| Whole passage + overlapping re-reads of the video | 16.96 → 12.35 | 360 one-minute passages, USR 2.0 |
| the same, **Auto-AVSR** | 14.47 → **9.87** | same |
| Only earlier text (streaming) | 19.11 → 17.80 | same passages; scored on generated audio, shorter windows |

- 77% of the correct words it adds were already among the 5 guesses. It chooses; it rarely invents.
- It needs a strong model. This agrees with the README: 0.5-3B models without context gave nothing there. A small model *trained* on
  our errors is untested, and is what the corrector agent is doing.
- Re-reading the video in overlapping windows (10 s back, 2 s steps, 4 s ahead) gives the LLM 1.7 points more than the transcript
  alone (15.48 → 13.81, 30 clips); a plain vote over the same re-reads gives 0.45.
- The authors tested for memorised TED text and found none.

### 2.3 Does the whole face help? Evidence beyond FLARE

| Study | Lips → face | Notes |
|---|---|---|
| Zhang, Y. et al. 2020 ([2003.03206](https://arxiv.org/abs/2003.03206)), single words | LRW 83.3 → 83.1-83.5% right; 85.0 when random patches are hidden in training. Fixed-grammar GRID 4.7 → 3.1 → 2.9% WER | Face alone hardly helps on LRW; hiding patches makes it help |
| Zhang, J. et al. 2022 ([2205.14295](https://arxiv.org/abs/2205.14295)), AV-HuBERT, LRS3 | 40.3 → 33.8 WER (433 h of labels); 47.7 → 39.9 (30 h) | See the regions below |
| DistillAV 2025, LRS3 | 38.6 → 34.8 WER | Same group as FLARE |
| Far-field Chinese TV room 2025 ([2502.05758](https://arxiv.org/abs/2502.05758)) | Pre-trained: 75.0 → 70.4 CER. **From scratch: 96.0 → 105.2, worse** | Face needs pre-training |
| FLARE 2026 | LRS3: face beats lips. **LRS2: lips generally beat face.** Both together always best | LRS3 heads are turned more (28.7° against 22.6° on average) |

All [read]. **Which part of the face?** The 2022 study hid regions one after another (30 h of labels): whole face 42.5; eyes hidden 42.7; also the neck
44.1; also the sides 47.6, the same as lips alone (47.7). The eyes add nothing. The gain sits mostly in the cheeks and sides, and some in the neck.

Against: most of this evidence comes from two groups, one of which wrote four of the five papers; TED and BBC heads turn far more than a head at a laptop; and
nobody has tested silent speech. For Hush: try a **lower-face crop** (nose to neck, ear to ear). It should keep most of the gain, and it stores less of
the person's identity than a whole face.

## 3. Checkpoints and data Hush could use

| What | Status today | Licence | Verdict |
|---|---|---|---|
| **FLARE Large, Base** (`Anony94/FLARE-checkpoints`, linked from the authors' repository) | **Downloaded, loads, runs** | MIT. Trained partly on LRS2 and AVYT-talking, both non-commercial research only | Use. Same kind of position as Hush's present weights; the user should know it |
| FLARE + Qwen2.5-7B (13.2%) | Not tried | MIT + Apache-2.0 | 1.4 times real time on a P40 GPU [read]; too slow for a laptop |
| USR 2.0 Huge, Large | **Blocked**: "Quota exceeded", 04:37 UTC | MIT | Low priority now: beaten by FLARE on LRS3 and by Auto-AVSR on long passages |
| Auto-AVSR `vsr_trlrs3vox2_base` (24.6%) | **Blocked**: "Quota exceeded", 04:50 UTC | Apache-2.0, data terms | Drop: weaker than FLARE |
| **SoniSpeech** (doi.org/10.7298/xjjr-9m85), 9 zips, about 70 GB | **Blocked: CAPTCHA.** Not bypassed | Page says CC BY-NC 4.0, DataCite says CC BY 4.0; treat as non-commercial | **Ask the user to download it.** Whether every zip holds video is unverified |
| **TaL** (Edinburgh): 82 English speakers, aloud and silent, lips at about 60 fps, about 140 min silent | **Blocked here**: rsync only | CC BY-NC 4.0 | Second choice for silent speech. Camera on a helmet, only the lips in view |
| Candor-LR: 784 h of webcam conversations | Needs an agreement for the CANDOR corpus | research | Closest match to our camera. Needs the user |
| Seamless Interaction (Meta), 4,000 h | Not fetched | CC BY-NC 4.0 [via C3LS] | Research only |
| DLLM-VSR (`jh-y/dllm-vsr`, 19.4%, May 2026) | Small add-on files only; not fetched | MIT | Needs the blocked USR 2.0 Huge or gated AV-HuBERT, plus a 7B LLM. No |
| MSP-VSR (`MahmoodAnaam/MSP-VSR`, August 2026) | Not fetched | Apache-2.0 label on an AV-HuBERT derivative (non-commercial licence) | Weak: 27.4% on LRS2 against Auto-AVSR's 14.6%. No |
| Re-uploads of LRS3 and of Auto-AVSR weights on Hugging Face | Seen, not used | labels are not the authors' | No |

I listed every Hugging Face model created since July 2025 that matches ten lip-reading and silent-speech search terms. FLARE is the only new English lip reader
there that beats Hush's models on paper. Release pages outside Hugging Face, arXiv and the web searches could have been missed.

**SoniSpeech: what to download first.** The public page names a 10.8 KB README and nine zips. It shows sizes for the first four only (7.96-7.97 GB each); neither
the page nor the paper says which recording sessions are in which zip. So: open the **README first** (it should say). If it does not, take the ninth zip, which as the
remainder may be the smallest (a guess). The smallest *useful* content is the silent test part: 20 sessions, 1,000 sentences; next, the 20 voiced test sessions with the
same sentences. **Licence conflict:** the download page says CC BY-NC 4.0, the DOI record at DataCite says CC BY 4.0. Follow the stricter one until the authors
(Zhang et al., Cornell) answer; it decides whether weights tuned on it could ever ship.

**Competition.** Two other apps already use FLARE Large: *Speechless* (`andytyler/speechless`, free, Mac, MIT, last change 2026-12-22,
16-bit weights) and *Relay Runner*. A third, *Outloud*, ships Auto-AVSR marked non-commercial. Speechless asks its users to "speak very
quietly", not to mouth silently. None of the three publishes accuracy on silent speech in the pages I read.

**What I measured.** 60 frontal Lombard Grid clips, 20 speakers, digits spelled out, nothing tuned. The fixed six-word grammar makes
this a check that everything is wired correctly, **not a benchmark**:

| System | WER | Seconds per clip |
|---|---|---|
| Hush, app settings (2 models + language model, beam 20) | 77.2 | 3.81 (2 threads, machine shared) |
| FLARE Large, lips and face, beam 10 | 68.6 | 1.41 (2 threads, machine shared) |
| FLARE Large, lips and face, beam 10, run again alone | 68.6 | 0.66 (4 cores) |
| FLARE Large, lips only, beam 10 | 66.4 | 0.50 (4 cores) |
| FLARE **Base** (164M with its decoder), lips and face, beam 10 | 65.8 | 0.60 (4 cores) |

The three FLARE rows are too close to rank with 60 clips. Base is less than half of Large's size, so it deserves its own row in the real benchmark.

The open benchmark was not on the remote when this was written, so its `dev` part was **not decoded**, and voting with Hush's models was
**not tested** by me. The coordinator gave both to a FLARE agent, which confirmed that my port matches. I also tried NASA interviews
and dropped them: the faces were too small.

Practical notes for using FLARE: it writes digits ("P4"), so normalise before scoring; it has no CTC head and its own 1,000 word pieces, so it can
vote on whole sentences but not inside our beam; its two front-ends are the same weights, so one copy is enough. FLARE and both Hush models were trained
on AVSpeech (YouTube, 2018 and earlier), so check any YouTube-derived test clip against the AVSpeech, LRS3 and VoxCeleb2 video lists, as C3LS did.

## 4. Assumptions everybody shares

| # | Assumption | Against it | For it | Cheapest experiment |
|---|---|---|---|---|
| 1 | **The model adapts; the person does not** | Lipspeakers 25.9%, ordinary people 45.6%, same model and sentences [read, TCD-TIMIT; only 3 lipspeakers] | People may not keep it up; nobody has tested coaching | The user mouths 30 sentences normally and 30 "as if to someone across a room", order mixed. 10 minutes |
| 2 | One look at a sentence | Sound: a second version cut phone errors 34.3 → 28.4%, a third → 25.4% [read, 2013, versions from *different* speakers] | A silent repeat may contain the same ambiguity: p and b stay alike | Running (`r6/retake`). Use the best mean score over both takes |
| 3 | A sentence is final once written | C3LS: whole passage 14.5 → 9.9; only earlier text, far less | Changing text already typed can annoy | Re-rank sentence n with n+1 and n+2 as context on the 387 LRS3 sentences with known context. Hours of CPU |
| 4 | Whole sentences, one at a time | Clips under 2-3 s are far worse: Zoom, 127% against 105% [read] | Our splitting at pauses helped (7.5 → 5.6%) | Read long takes in overlapping windows as well as in pieces; compare |
| 5 | Sentence WER is the target | It ignores the cost of a fix. Most errors are look-alikes one key can fix | It is comparable | Report keys per word next to WER (`word_correction.md` has the code) |
| 6 | No knowledge of the screen | With sound: slides cut errors by about 25%, lips by 8% [abstract]. Ours: true context 22.1 → 19.6 | Models copy screen text that was not said [read] | `--cursor-context` with the visible window text added. Count false copies |
| 7 | 96-pixel grey mouth crop | FLARE: face added, 30.0 → 25.4 | At a frontal pose the gain vanishes (2.1). Halving the resolution cost FLARE about 1 point on LRS3 | FLARE lips-only against lips and face, by head turn. Running |
| 8 | 25 frames a second | /p/ closes and opens in 80-120 ms, 2-3 frames [abstract, 2504.05803]. Event camera: 60 fps 52.8%, 30 fps 41.4% on 15 single sounds [read]. 200 fps gave 1.5-3 points in Russian [abstract] | No modern sentence model was tested above 25. Every model is trained at 25 | Running (`r6/frames`): feed the even and the odd frames of 50 fps video as two looks, and vote |
| 9 | The camera is level with the face | Cameras above the mouth: +6 points CER; +19 for a model trained on frontal views. Level or below: 0 to 5 [read, Korean] | Hush straightens in the image plane, which does not undo looking down | Same sentences with the camera at eye height and on top of a monitor. Tip for users now |
| 10 | Voiced video teaches silent reading | Tested on silent, trained on voiced only: 78.4%; silent only 33.7%; **both 26.3%** [read, ultrasound, not video] | In video with 10 phrases the gap is smaller: 11.6% against 22.6% | SoniSpeech, arms A-D of `plan.md` H1 |
| 11 | Silent speech is slower | SoniSpeech: only 2.9% slower | Other studies found more | Drop H3 as a priority; use the ratio from step 0 |
| 12 | Personal training should touch the language side too | Decoder adapter on 30 min of speech: no gain; encoder alone equals both [read] | Yeo et al.: a language prompt gave 47.3 → 44.1 | None needed: Hush already trains the visual side only |
| 13 | Models read lips | Errors follow how *rare* a word is (0.35) more than how hard it is to *see* (0.22). With the first 3 sounds and no video, an n-gram gets 41% of single words right; Auto-AVSR with video gets 35% [read] | - | Explains why vocabulary and context help. Keep investing there |

## 5. What rented computing would buy

**Prices read today** (per GPU hour, on demand): RunPod A100 80 GB $2.09-2.19, H100 $2.89-4.39, H200 $5.29, RTX 4090 $0.89; Lambda
H100 $4.89 (single), A100 80 GB $3.19 (by eight).
**Speed used** [derived]: FLARE's published fine-tuning setup works out at about 67 hours of video per A100 hour. That is for eight GPUs with
half of the steps on a frozen encoder, so take the hours below as good to a factor of two.

| Idea | Work | GPU hours and cost | Gain to expect | Evidence | Risk |
|---|---|---|---|---|---|
| **A. Voiced-to-silent training on paired silent data** (SoniSpeech, TaL), tuning FLARE and Auto-AVSR with alignment of each silent take to its voiced twin | about 45 h of video × 20 passes = 13 h per run; 10 runs | 130 h, **about $285** | Large on silent speech: perhaps a fifth to two fifths fewer errors. Unknown on a webcam | Silent errors 22.6 → 12.9 with silent data, → 10.0 with alignment (10 phrases); 33.7 → 26.3 by adding voiced (ultrasound) | One non-native speaker; TaL's odd camera. **Non-commercial data: the weights could not ship.** It would prove the recipe and say how much data of our own to record |
| **B. A trained corrector** (4B model, LoRA) on our two readers' real guesses, with the text around them | 100,000 sentences read once: 30 h; 6 training runs: 40 h | 70 h, **about $155** | 3-10% fewer errors | Hosted LLM: 14% fewer on single sentences, 32% on passages. Open 35B, prompted only: 2%. Trained phoneme-to-text model: 2-6% | Fluent but wrong text. A 4B model needs about 3 GB and may break the 3-second budget. Wait for the CPU pilot |
| **C. Give FLARE a CTC layer and our 5,000 word pieces**, and tune it on open webcam video, so it can vote inside the beam | 500 h of video × 10 passes = 75 h; 2 runs | 150 h, **about $330** | 1-3 points over sentence-level voting | A third model in a union gave 2.0 points (`third_model.md`); a decoder that votes at each word was the better design for model two | Thin. Training on 713 h of webcam video took AV-HuBERT only from 78.4 to 69.6 on such video. Needs 500 h of open video first |

**Order: A if the data arrives, then B if its CPU pilot shows a gain, C last.** None of the three needs to start before the running agents report.

**Do not buy:** pre-training from scratch. FLARE Large took about 5,000 A100 hours (about $11,000 [derived]); USR 2.0 Huge about 6,100 H200 hours
(about $33,000 [derived]). Both are free to download, or will be when the quota allows. Nor synthetic video of the user: alone it teaches nothing (100-105% WER in two
independent studies).

## 6. Is it new?

I searched arXiv (208 papers since January 2025 on lip reading, silent speech and audio-visual recognition), and the web for older work.
"Not found" means that, not proof of absence.

| Idea | Closest published work | What would be new |
|---|---|---|
| **Joint decoding of two mouthed repeats** | Sound: Nair and Sreenivas 2007; Zweig et al. 2008 and 2009 (repeated voice searches, 31.2 → 51.7% right, most of it from asking a second, independent recogniser); Liberman et al. 2013. Lips: averaging mirrored or shifted copies of *one* take | Not found for lips or any silent speech interface. New: one beam over two silent takes, and how much a repeat adds when both share the same look-alikes |
| **Retrieval memory for instant personalisation** | Sound: kNN-CTC (2023, 5.2 → 4.7 on AISHELL), Speaker-Smoothed kNN (2024, equals fine-tuning in its domain, no training) | Not found for lip reading. New as an application; the method is known. Cite both |
| **A low-dimensional space of speakers** | Sound: eigenvoices and cluster-adaptive training (1990s-2000s) [from memory]; SAML, a mixture of LoRA experts per speaker (2024). Lips: DeepMind patent US 12,211,488, a reader conditioned on a speaker embedding; Luo et al. 2023, speaker features from a face image | Not found: a basis of *trained adapters* for lip reading, fitted to a new user with a few numbers. The patent covers a different mechanism; **a lawyer, not this survey, should judge that if it ships** |
| **True 50/60 fps input** | Chitu and Rothkrantz on sampling rate (about 2007-2009) [abstract]; Russian 200 fps studies [abstract]; event cameras (60 fps best, 15 sounds) | Not found for modern open-vocabulary sentence readers. A clean negative would also be new |
| **Corrector trained on a simulated lip channel** | **Close.** PECT (Sept 2026): synthetic phoneme errors, then real ones. C3LS (Dec 2026): a viseme-matched simulator, used for testing only. VALLR-Pin (Dec 2025): an LLM tuned on recogniser errors, Mandarin | Only the combination: small, on the device, trained on word-level lip confusions, with personal context. Do not claim the simulator. PECT and C3LS both warn that synthetic errors are easier than real ones |
| **Voice-labelled training for silent dictation** | LipLearner (2023): voice labels a silent *command*, 87.3% voiced, 81.7% silent. SoniSpeech (2026): voiced data helps silent sentences, by ultrasound. Google and others label video by its sound, for many speakers | Not found: the user's own voice as the label for open-vocabulary silent *video*. Still the strongest claim for a paper, and SoniSpeech makes it testable in public |

Also unclaimed as far as I found: **teaching the user to mouth more clearly from live feedback**, measured in WER (assumption 1).

## 7. What I suggest next

1. **User, 10 minutes:** download SoniSpeech in a browser (start with the README and one zip). Everything about the silent gap follows from it.
2. **User, 10 minutes:** the coaching test (assumption 1). If the effect is half of what lipspeakers show, it beats every model change here.
3. **Decide on FLARE** when its agent reports: lips-only as the first model, Auto-AVSR as the voter.
4. **Try later sentences as context** (assumption 3): the scripts and data exist (`eval/context_rescore.py`).
5. **Tell users now** to keep the camera level with the mouth or below it. Evidence is from another model and language, so phrase it as a tip.

Corrections for `docs/research/plan.md` (not edited, as the brief asks):

- Section 2.2, "nothing open-vocabulary with webcam video": SoniSpeech has it. TaL was missed as well.
- Section 2.1 and H5, "USR 2.0 Huge is the best open model": now FLARE Large on LRS3, and Auto-AVSR beats USR 2.0 on one-minute passages.
- H3 (speed of silent speech): the largest paired data set shows 2.9%. Lower its rank.
- Section 2.4, "no paper reports LLM correction from lip-reading-only hypotheses": C3LS does.

## 8. Limits of this review

- The last four arXiv queries failed (three refused for too many requests, one timed out), so depth cameras and laptop-specific work were searched less well.
- IEEE pages refuse automated reading; those papers were read on arXiv or not at all. GitHub pages of other projects were read by cloning.
- Table entries marked [via X] were not checked in the original paper.
- FLARE's lips-only and head-turn numbers are read off plots, to about half a point.

## 9. Files and how to repeat

| File | What |
|---|---|
| `eval/r6_scout_flare.py` | FLARE without fairseq: safe loader (no code from the checkpoint runs), encoder, beam search, sentence score |
| `eval/r6_scout_crops.py` | Hush's mouth crop plus an LRS3-style face crop from any video |
| `eval/r6_scout_grid.py` | The Lombard Grid check above |
| `eval/r6_scout_results.log` | Raw numbers, checksums, refusals |
| `tests/test_r6_scout.py` | 4 tests, 2 seconds, no downloads |

    git clone https://github.com/jxzhanggg/FLARE             # dictionary and word-piece model
    curl -L -o exp_22_2_large.pt https://huggingface.co/Anony94/FLARE-checkpoints/resolve/main/exp_22_2_large/finetuned/checkpoints/checkpoint_last.pt   # 4.8 GB
    python eval/r6_scout_grid.py CLIPS flare --ckpt exp_22_2_large.pt --code FLARE/flare --input lip

A fresh machine also needs `apt-get install libegl1 libgles2` before MediaPipe starts; `eval/remote_setup.sh` does not install them.

## 10. Sources

FLARE [2610.19559](https://arxiv.org/abs/2610.19559) · C3LS [2612.12748](https://arxiv.org/abs/2612.12748) · SoniSpeech
[2608.00803](https://arxiv.org/abs/2608.00803) and SoniGAN [2610.15671](https://arxiv.org/abs/2610.15671) · TaL
[2011.09804](https://arxiv.org/abs/2011.09804) · Candor-LR [2609.10394](https://arxiv.org/abs/2609.10394) · AVSRBench
[2609.10366](https://arxiv.org/abs/2609.10366) · Lipreading gap [2606.07435](https://arxiv.org/abs/2606.07435) · MV2LRS3
[2606.07259](https://arxiv.org/abs/2606.07259) · Korean personalisation [2609.28988](https://arxiv.org/abs/2609.28988) · USR
[2411.02256](https://arxiv.org/abs/2411.02256), USR 2.0 [2602.19316](https://arxiv.org/abs/2602.19316) · Auto-AVSR
[2303.14307](https://arxiv.org/abs/2303.14307) · LP Conformer [2302.10915](https://arxiv.org/abs/2302.10915) · ViT3D
[2201.10439](https://arxiv.org/abs/2201.10439) · AV-HuBERT [2201.02184](https://arxiv.org/abs/2201.02184) · BRAVEn
[2404.02098](https://arxiv.org/abs/2404.02098) · AV-data2vec [2302.06419](https://arxiv.org/abs/2302.06419) · DistillAV
[2502.05766](https://arxiv.org/abs/2502.05766) · SyncVSR [2406.12233](https://arxiv.org/abs/2406.12233) · CoGenAV
[2505.03186](https://arxiv.org/abs/2505.03186) · Omni-AVSR [2511.07253](https://arxiv.org/abs/2511.07253) · DLLM-VSR
[2605.28456](https://arxiv.org/abs/2605.28456) · Hype to insight [2509.14880](https://arxiv.org/abs/2509.14880) · VALLR
[2503.21408](https://arxiv.org/abs/2503.21408), VALLR-Pin [2512.20032](https://arxiv.org/abs/2512.20032) · PV-ASR
[2507.18863](https://arxiv.org/abs/2507.18863), HP-VSR [2606.00751](https://arxiv.org/abs/2606.00751), PECT
[2609.20839](https://arxiv.org/abs/2609.20839) · SynthVSR [2303.17200](https://arxiv.org/abs/2303.17200) · Catalan
[2603.08249](https://arxiv.org/abs/2603.08249) · TVTA [2607.08236](https://arxiv.org/abs/2607.08236) · LipsFlow
[2606.31225](https://arxiv.org/abs/2606.31225) · GLip [2509.16031](https://arxiv.org/abs/2509.16031) · MuViRL
[2611.16655](https://arxiv.org/abs/2611.16655) · M2S-AVSR [2606.05763](https://arxiv.org/abs/2606.05763) · Kashiwagi
[2305.14203](https://arxiv.org/abs/2305.14203) · Yeo, personalised [2409.00986](https://arxiv.org/abs/2409.00986) · Luo
[2310.05058](https://arxiv.org/abs/2310.05058) · LipLearner [2302.05907](https://arxiv.org/abs/2302.05907) · Chinese-LiPS
[2504.15066](https://arxiv.org/abs/2504.15066) · visual context [2603.07263](https://arxiv.org/abs/2603.07263) · kNN-CTC
[2312.13560](https://arxiv.org/abs/2312.13560) · Speaker-Smoothed kNN [2406.04791](https://arxiv.org/abs/2406.04791) · SAML
[2406.19706](https://arxiv.org/abs/2406.19706) · Zweig [2008](https://www.isca-archive.org/interspeech_2008/zweig08_interspeech.html),
[2009](https://www.microsoft.com/en-us/research/wp-content/uploads/2009/09/IS090529.pdf) · Liberman
[2013](https://www.ldc.upenn.edu/sites/www.ldc.upenn.edu/files/icassp2013-multiple-versions-speech-phone-recognition.pdf) · event camera
[PMC9874941](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9874941/) · sampling rate
[Chitu](https://www.researchgate.net/publication/228524674_The_Influence_of_Video_Sampling_Rate_on_Lipreading_Performance) · patent
[US 12,211,488](https://patents.google.com/patent/US12211488B2/en) · prices [RunPod](https://www.runpod.io/pricing),
[Lambda](https://lambda.ai/pricing) · apps [Speechless](https://github.com/andytyler/speechless),
[Relay Runner weights](https://huggingface.co/hidpress/relay-lipread), [Outloud weights](https://huggingface.co/maxnowack/outloud-lipreading)
