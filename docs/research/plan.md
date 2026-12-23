# Hush research plan: silent webcam dictation

Written 2026-12-19. Literature review plus a ranked plan. Nothing here was trained or measured for this
document; every Hush number is quoted from `README.md` or from the task brief, and every outside number
is tagged with how it was checked:

- **[read]** taken from the paper's own text or tables during this review;
- **[abstract]** only the abstract or a search snippet was seen;
- **[memory]** recalled, not re-checked. Verify before it goes into a paper.

## 0. The short version

1. Hush's real problem is not the 23% word error rate (WER) on TED talks. It is the user's own silent
   mouthing: 87.8% before adaptation and 47.8% after, on held-out clips. Nobody has published an
   open-vocabulary, sentence-level number for silent webcam speech, so this gap is both the product
   problem and the paper.
2. The one measurement that should come before any more modelling: the user mouths 30 sentences
   silently and says the same 30 aloud, and we compare the unadapted model on both. That splits 87.8%
   into "this camera and this face" versus "silent speech moves differently". Ten minutes of recording
   decides which half of this plan matters most.
3. Ranked hypotheses (details in section 3):

   | # | Hypothesis | Expected gain on the user's silent WER | Hardware |
   |---|---|---|---|
   | H1 | Voiced-to-silent transfer: the user's own voiced video, labelled for free by an audio recogniser, plus paired silent takes | large: 15-30% relative at equal recording time | M4 or CPU |
   | H2 | Context and a personal language model in the decoder | 5-15% relative on isolated sentences, 15-30% in real dictation | CPU; one variant wants ~10 GPU-hours |
   | H3 | Speaking-rate and movement normalisation for silent speech | 0-10% relative, nearly free | CPU, one afternoon |
   | H4 | Word-level correction from confusion networks, measured as typing throughput | no first-guess gain; final text approaches the oracle | CPU |
   | H5 | A stronger backbone (USR 2.0 Huge) adapted to silent speech | 10-20% relative if it adapts | GPU: 2-5 hours per user |
   | H6 | Synthetic video of the user | low; probably none for silent speech | GPU: 100-300 hours |

4. "Same as voice dictation" is not reachable from video alone. Section 1.3 says where the floor is and
   why. What can approach it is the *final* text in the user's own domain, with context and one-key
   correction, and that should be the stated goal.

## 1. Problem statement

### 1.1 The task

A person sits at a laptop and mouths a sentence without sound. A 720p webcam at 25-30 fps is the only
sensor. The system must type the sentence at the cursor within about 3 seconds on a laptop CPU, in an
open vocabulary, in whatever app has focus. It may learn from this one person over weeks.

### 1.2 Why this is a distinct problem

Visual speech recognition (VSR) research is evaluated almost entirely on people speaking aloud on
stage or on television (LRS2, LRS3, VoxCeleb2). Four things differ here, and each one is under-studied.

1. **Silent speech is articulated differently.** Without sound there is no auditory feedback. Petridis
   et al. (ICASSP 2018, arXiv 1802.06399) recorded 53 people saying digits and 39 saying 10 phrases in
   normal, whispered and silent modes. A model trained on normal speech scored 69.7% on normal phrases
   and 61.2% on silent ones; trained on silent and tested on silent it reached only 64.4%, so silent is
   the worst mode even when matched. **[read]** Kashiwagi et al. (Interspeech 2023, arXiv 2305.14203)
   on the same data: a normal-only model went from 11.58% WER on normal to 22.55% on silent; adding
   1,000 silent utterances gave 12.91%; their viseme-level KL loss gave 9.97%, against 8.20% on normal.
   **[read]** The phonetics literature agrees on slower and longer movements (Teplansky et al., ICPhS
   2019) but disagrees on size: a 2021 JSLHR study found longer consonants and wider lip opening when
   silent; Bicevskis et al. (2016) found more lip protrusion and reduced tongue movement; Crevier-Buchman
   et al. (ICPhS 2011, one speaker) found *smaller* lip movements. **[abstract]** So the direction of the
   change is speaker-dependent, which argues for learning it per user rather than assuming it.
2. **All published silent-video results are small-vocabulary.** Digits and 10 phrases (above), 25
   commands (LipLearner, CHI 2023, arXiv 2302.05907, F1 0.89 from one example each **[abstract]**),
   or a fixed phrase set (MELDER, CHI 2024: 19.75% WER at 5.59 words per minute, 20 participants,
   30 phrases each **[read]**). We found no open-vocabulary sentence-level silent-video benchmark.
   The open-vocabulary silent work is in EMG: Gaddy and Klein (EMNLP 2020, arXiv 2010.02960) and
   Benster et al. (arXiv 2403.05583), 28.8% to 12.2% WER. **[read]**
3. **One user, forever.** The benchmark setting is thousands of unseen speakers with no adaptation. A
   dictation tool has one speaker, one camera, a growing pile of that person's clips, their corrections,
   and their writing. Personalisation papers exist (section 2.3), but all on voiced speech.
4. **There is context, and a human in the loop.** Dictation happens in the middle of a document. The
   text before the cursor, the app, and the person's own vocabulary are all available, and the person
   sees the result and can fix it. Benchmarks score isolated sentences with no context and no
   correction.

### 1.3 The floor set by look-alike sounds

Be blunt about this in the paper and with the user.

- Roughly 40 English phonemes collapse into about 12-14 visually distinct mouth shapes. p/b/m,
  f/v, t/d/n/s/z and k/g are the same on the lips, and voicing and most tongue positions are invisible.
- With near-perfect viseme input, a language model still cannot recover every word. Fenghour et al.
  got 64.6% word accuracy from visemes classified at 95.4%, later 79.6% with a better converter
  (Sensors 2021, LRS2). **[abstract]** That is a ceiling of roughly 20% WER for "perfect lips plus a
  sentence-level language model" in that line of work. End-to-end models do better because they use
  timing and coarticulation, but the mechanism is the same.
- The best published LRS3 numbers are 12.8% with 100,000 hours of labelled video (LP Conformer,
  closed weights), 16.9% (SynthVSR), 17.0% (ViT3D-CM, 90,000 hours), 17.6% (USR 2.0 Huge, open),
  19.1% (Auto-AVSR, open, what Hush runs). **[read, from the USR 2.0 comparison table]** Audio
  recognisers on the same clips are near 1%. A thousandfold more data moved lip reading from 19 to 13.
- Those numbers flatter the models. On a test set matched to LRS3 but drawn from other videos
  (MV2LRS3, arXiv 2606.07259), Auto-AVSR goes from 19.1% to 45.5%, USR from 22.3% to 57.9%, AV-HuBERT
  from 34.1% to 65.1% and Llama-AVSR from 24.0% to 81.5%. **[read]** Jain and Harte (Interspeech 2026,
  arXiv 2606.07435) find that model errors track word frequency in the training text more than how
  visible a word is. **[abstract]** Current models lean heavily on their language prior, and it is a
  TED-talk prior.
- Hush's own evidence says the same: the right sentence is in the top 10 for many errors (oracle
  18-19% against 24.5%), and a general LLM cannot pick it without knowing the topic (24.5% to 24.9%).
- Silent speech sits above the voiced floor. In both silent-video studies above, matched silent
  training still leaves about 20% more errors than normal speech.

Realistic targets, given all of that: for isolated, context-free, open-vocabulary silent sentences
from one adapted user, 25-30% WER would be a strong result with open models. In the user's own domain
with context, 15-20% first-guess WER is plausible. Voice-dictation accuracy (2-5%) is not reachable on
first guess from video alone with any published method. The final text can get much closer once the
person picks among alternatives, which is why H4 is in the plan.

## 2. Related work, with the numbers that matter

### 2.1 Backbones

| System | LRS3 VSR WER | Out of domain | Open? | Notes |
|---|---|---|---|---|
| Auto-AVSR (Ma et al., ICASSP 2023, arXiv 2303.14307) | 19.1% | 45.5% on MV2LRS3, best of five | yes | what Hush runs; short clips hurt it least |
| USR (ICLR 2025, arXiv 2411.02256) | 22.3% | 57.9% on MV2LRS3 | yes | |
| USR 2.0 Huge (ICLR 2026, arXiv 2602.19316) | 17.6% | 38.5% WildVSR, 12.6% LRS2 | yes | 953M parameters, 656 h labelled + 2,649 h unlabelled, no external LM, CTC decoding about 40x faster than autoregressive on a GPU **[read]** |
| AV-HuBERT / VSP-LLM / Llama-AVSR | 24-34% | 65-82% on MV2LRS3 | yes | generalise worst |
| LP Conformer, ViT3D-CM, SynthVSR | 12.8 / 17.0 / 16.9% | - | no | 6,700-100,000 labelled hours |

MV2LRS3 tested USR 1.0, not 2.0, so "Auto-AVSR generalises best" is not yet shown against USR 2.0
Huge. The one head-to-head in the wild that we found favours USR 2.0: in "Read My Lips" (arXiv
2611.33117) exact recovery of silenced spans was 35.8% with USR 2.0 against 30.7% with Auto-AVSR.
**[read]** LRS3 itself is no longer distributed by its authors (the KAIST host says downloads are
unavailable; a third-party mirror says it was discontinued **[abstract]**), which matters for anything
we would want others to reproduce.

### 2.2 Silent speech

| Work | Modality | Finding |
|---|---|---|
| Petridis 2018 (1802.06399) | video, 53 speakers, digits and 10 phrases | voiced-trained models lose 5.7-8.5 points on silent; silent is worst even when matched **[read]** |
| Kashiwagi 2023 (2305.14203) | video, same data | silent WER 22.55% (voiced-only) → 12.91% (plus silent data) → 9.97% (viseme KL between modes); 400 silent utterances with the loss match 1,000 without **[read]** |
| Gaddy and Klein 2020 (2010.02960) | EMG, 1 speaker, 18.6 h | the same sentences recorded voiced and silent; align them by dynamic time warping and give the silent take the voiced take's audio targets. Open vocabulary: 91.2% → 68.0% **[read]** |
| Benster 2024 (2403.05583) | EMG, same data | contrastive alignment across modes plus audio-only LibriSpeech: 30.4% → 20.6-22.2%. Then an LLM that sees the top guess of 10 models: 22.2% → 12.2% test **[read]** |
| LipLearner 2023, MELDER 2024 | phone camera, silent | commands and fixed phrases; LipLearner labels a silent command with the user's voiced one **[abstract / read]** |

Downloadable silent data: AV Digits (Petridis; public per the paper, digits and phrases only), the
Gaddy EMG corpus (no video), the Silent Speech Challenge and SSR7000 corpora (ultrasound plus lip
video, one speaker each **[abstract]**). Nothing open-vocabulary with webcam video. We will have to
collect it, and the collection is itself a contribution.

### 2.3 Speaker adaptation

- Yeo et al., "Personalized Lip Reading" (AAAI 2025, arXiv 2409.00986), 20 speakers, voiced, about
  45 minutes each: baseline 47.3%; vision LoRA plus padding prompt 41.5%; language-side prompt alone
  44.1%; both 40.9%; plain full fine-tuning plus the language prompt **39.6%**, better than their own
  method. By amount of data: 1 min 46.2%, 5 min 43.4%, 15 min 42.5%, 30 min 41.4%, 45 min 40.9%.
  **[read]** Three lessons. Returns flatten quickly after 5 minutes. LoRA is a storage win, not an
  accuracy win. About half of the gain is available from the language side alone.
- Kim et al., prompt tuning (arXiv 2302.08102): prompts beat full fine-tuning only at 1-3 minutes on
  LRW-ID and never on GRID. **[read]** User-dependent padding (ECCV 2022, arXiv 2208.04498) and
  separable hidden-unit contributions (arXiv 2310.05058) are in the same family.
- We found no published test-time adaptation or self-training study for a target speaker in VSR. Hush's
  own result (18.7% → 15.6% from its own guesses, 14.3% with true labels) may already be the reference.
- Hush's user went from 87.8% to 47.8% with about 190 clips: a 46% relative cut, far more than the
  13.5% Yeo et al. get from 45 minutes. The likely reason is that Hush's adaptation is closing a mode
  gap (voiced to silent), not only a speaker gap. That supports H1.

### 2.4 Language and context against look-alikes

- LLM decoders in place of a small decoder give little. Jain and Harte (ICASSP 2026, arXiv 2509.14880):
  on LRS3, 28.7% with the standard decoder against 25.7% with a 13B LLM, 24.7% with more data, and
  almost no change on WildVSR (47.9 → 47.0) or on meaning-level metrics. **[read]**
- VALLR (ICCV 2025, arXiv 2503.21408) predicts phonemes, then an LLM writes the sentence; it claims
  18.7% on LRS3 from 30 labelled hours. The arXiv text contradicts itself (a table caption says 22.1%;
  one LLM is 33.9% in a table and 23.9% in the text) and reports no phoneme error rate. **[read]**
  Treat as unreplicated.
- Context helps where it has been tried. Liu et al. (arXiv 2506.02012, Mandarin news) gave the LLM
  decoder the transcript of the previous 30 seconds: character error 45.2% → 43.2% (7B) and 41.9% →
  38.9% (32B). A second "polishing" pass added only 0.5 points. **[read]** "Read My Lips" (2611.33117)
  gave a 12B LLM the lip reader's n-best plus the audible words around a silenced span: exact recovery
  30.7% → 36.2%, and 8.6% → 22.4% on their hard set. **[read]**
- Correcting from several hypotheses works much better when the LLM is trained for it. Benster et al.:
  untrained GPT-4 on the top 10 beams of one model, 20.6% → 17.6%; on the top guess of 10 different
  models, 13.9%; GPT-3.5 fine-tuned on just 100 examples of that, 7.3% (validation). **[read]** This is
  EMG, where errors are more random than lip-reading errors, so expect less for video. No paper we
  found reports LLM correction from lip-reading-only hypotheses; DualHyp (arXiv 2510.13281) and LipGER
  (arXiv 2406.04432) both lean on audio. **[read]**
- For text entry with a lossy channel, context is worth a great deal. SpeakFaster (Nature
  Communications 2024, arXiv 2312.01532) expands typed initials into sentences: one previous turn of
  conversation more than doubled exact expansion accuracy, and two eye-gaze users typed 29-60% faster.
  **[abstract]** Mouthing is also a lossy code for the sentence; the analogy is direct.
- Word-list biasing (shallow fusion with a trie, deep biasing, TCPGen) is standard in audio
  recognition. Hush already has the shallow-fusion form (rare words right 69% → 78%).
- Personal language models: Gboard's on-device and federated next-word models (Hard et al., arXiv
  1811.03604 **[memory]**), nearest-neighbour language models that need no training (Khandelwal et
  al., arXiv 1911.00172 **[memory]**). We found nothing that uses a person's writing as the language
  model for lip reading; Yeo et al.'s language prompt is the nearest.

### 2.5 Synthetic video

- SynthVSR (CVPR 2023, arXiv 2303.17200): a speech-driven lip animation model generated 3,652 hours
  of video. With 30 real hours: 43.3%. With 438 real hours: 27.9%. With everything plus pseudo-labelled
  real video: 16.9%. **[abstract]** The gain is in the low-data regime and at a scale of thousands of
  generated hours.
- AudioVSR (EMNLP 2024): synthetic video must be mixed with real video, about half and half.
  **[abstract]** LipGen (arXiv 2501.04204) and a zero-real-data Catalan system (arXiv 2603.08249, 700
  synthetic hours) are in the same line.
- Every generator is trained on voiced speech. None models silent articulation, and none has been
  evaluated on silent test data.

### 2.6 Interactive correction

Speech interfaces have long shown word-level alternatives from a confusion network, so one touch fixes
one word (Parakeet, Vertanen and Kristensson, IUI 2009 **[memory]**). MELDER studied feedback displays
for silent speech. Nobody has reported a text-entry rate for open-vocabulary silent dictation with
correction.


## Comparing two runs

The app's 8-bit decoding gives different text with a different number of CPU threads: 8 of 60 webcam texts changed between 2 and 4 threads
(32-bit: none), and two 8-bit runs on identical crops were 0.4 points of WER apart on 187 clips. So compare in 32-bit, or in 8-bit with the
same thread count on both sides, and read nothing into less than half a point between 8-bit runs.

## 3. Hypotheses, ranked by expected gain × feasibility

Conventions for every experiment below.

- **Primary metric:** WER on the user's *silent* clips whose sentences were never trained on, recorded
  in a different session from the training clips.
- **The current test set is too small.** About 1 clip in 10 is held out, so roughly 19 clips and 150
  words. At 48% WER the 95% interval is about ±10 points, so no change under about 20% relative can be
  told from noise. Before running anything here: either 5-fold cross-validation over all clips (five
  adapter trainings, about an hour of CPU each with two models), or better, a frozen 60-sentence silent
  test session that is never trained on. Report paired bootstrap intervals over sentences.
- **A win** is a paired-bootstrap 95% interval on the WER difference that excludes zero, repeated on a
  second user or on a second session of the same user.
- LRS3 and CREMA-D stay as sanity checks only. They are voiced.

### Step 0 (before H1-H6): the diagnostic

The user records 30 sentences twice, once aloud and once silently, alternating which comes first.
Decode all 60 with the unadapted two-model system and with the current adapter.

| Outcome with the unadapted model | Meaning | What to do |
|---|---|---|
| voiced near 25-35%, silent near 85% | the gap is the silent mode | H1 and H3 first |
| voiced also above 60% | the gap is this camera, lighting, face or pipeline | look for a capture bug on the Mac first (frame rate, crop, exposure), as with Chaplin |
| in between | both | H1 still helps: voiced data fixes the speaker half cheaply |

Also log, for each pair, the clip length in frames for the same sentence. The silent/voiced length
ratio is the input to H3. Cost: 10 minutes of the user's time, 2 minutes of CPU.

### H1. Voiced-to-silent transfer with the user's own voice as the label

**Idea.** Silent clips are expensive: the user must read a prompt, and the label is one sentence.
Voiced clips of the same person are nearly free: the microphone gives the transcript through a local
audio recogniser (about 2-3% WER), so the user can read anything aloud, or simply dictate by voice with
the camera on, and every sentence becomes a labelled lip clip. Use voiced video to close the speaker,
camera and vocabulary gap in bulk. Use a small number of *paired* takes (same sentence aloud and
silent) to close the mode gap explicitly.

Three parts, each tested separately:

1. **Bulk voiced adaptation.** Fine-tune on N voiced clips of the user with audio-derived labels, then
   on the silent clips.
2. **Paired consistency.** For each pair, align the silent take to the voiced take by dynamic time
   warping on the model's own encoder features. Both takes are video through the same encoder, so this
   alignment is easier than Gaddy's EMG case. Train so that the silent take's frame-level predictions
   match the voiced take's at aligned frames (KL on the CTC posteriors, as in Kashiwagi's viseme loss,
   but over the model's 5,000 word pieces or over a viseme grouping of them), re-aligning every epoch as
   Gaddy does.
3. **Audio teacher.** Auto-AVSR ships an audio model with the same word pieces. Its frame-level
   posteriors on the voiced take are far sharper than any lip model's. Carry them through the warp to
   the silent take as soft targets (cross-modal distillation, Afouras et al., ICASSP 2020, arXiv
   1911.12747 **[memory]**).

**Why it should work.** Kashiwagi: adding silent data to voiced training took silent WER from 22.55%
to 12.91%, and aligning the two modes took it to 9.97%, with the loss worth about 2.5x the silent data.
Gaddy: target transfer was the difference between 91% and 68%. Benster: cross-mode alignment plus
audio-only data, 30.4% → 21.4%. Yeo: speaker adaptation alone saturates near 13% relative, so the rest
of Hush's 46% must be mode, and mode is what pairing targets. Voiced data also covers vocabulary: 20
minutes of reading aloud is about 3,000 words, against about 1,500 in the 190 silent clips.

**Experiment.** One user first, then every recruited user.

- Data: 120 paired sentences (60 from the prompt packs, 60 from the user's own writing), 20 minutes of
  free reading aloud, and the frozen 60-sentence silent test session.
- Arms, all ending with the same early-stopping rule:
  A. silent only, existing recipe (baseline);
  B. voiced only (does speaker adaptation transfer across modes?);
  C. voiced then silent;
  D. C plus paired consistency;
  E. D plus the audio teacher.
  Each arm at 30, 60 and 120 silent clips, to draw "silent clips needed for a given WER".
- Win: C beats A at equal silent clips, and the curve shows C or D with 60 silent clips matching A with
  120. That is the headline claim: voice halves the silent calibration burden.
- Public sanity check: AV Digits has paired modes for 39-53 speakers. It is closed-vocabulary, but a
  leave-speakers-out replication of arms A-D there costs CPU-hours and gives a multi-speaker result
  with someone else's data.

**Compute.** Arms A-C are the existing trainer with more clips: about 1.5 minutes per clip per pass per
model on the 4-core CPU, so 300 clips, 5 passes, two models is roughly 12 hours here, or about an hour
on the M4 GPU. D and E add an alignment pass per epoch (cheap). No cloud GPU.

**Risks.** Voiced fine-tuning may pull the front-end toward voiced kinematics and hurt silent (Petridis's
cross-mode drop); the C-versus-A comparison catches that, and mixing with a mode flag is the fallback.
Alignment by time warping fails when the silent take skips or adds words; filter by alignment cost.
The audio teacher may add little over the known sentence label. People may mouth differently right
after speaking aloud; alternate the order and test for an order effect.

**Novelty.** Voiced-to-silent transfer exists for EMG and for 10-phrase video. Using the user's own
audio as free supervision for open-vocabulary silent video, and measuring how much silent calibration
it replaces, has not been published. LipLearner's voice-labelled commands are the nearest prior art
and should be cited as such.

**Status (part 1, voice labels).** `docs/research/voice_labels.md`: on six MEAD speakers (voiced test clips),
150 voiced clips labelled by Whisper base.en, then the 20 recorded clips, beat today's 20-clip recipe by 4.6
points [1.5, 7.6] with both models; 50 voiced clips did not. Shipped as the opt-in `python -m hush.train --voice`
(no sound stored). Transfer to silent mouthing is the open part; the microphone path has not run on a Mac.

### H2. Context and a personal language model inside the decoder

**Idea.** The video cannot separate look-alikes; only a prior can. Replace the TED-talk prior with the
user's own: what they write, what is before the cursor, and which of their own past sentences resemble
this one. Three parts, cheapest first.

1. **Personal language model in the first pass.** Fuse a second language model, built from the user's
   imported writing and Hush history, into the beam search next to the existing one. An interpolated
   word-piece n-gram or a nearest-neighbour cache needs no training and costs microseconds per step.
   First-pass fusion matters because it changes what enters the n-best list; re-ranking 10 candidates
   cannot beat the 18-19% oracle.
2. **Context-conditioned rescoring.** Score each candidate with a small LLM given the preceding text.
   Use the *difference* between the score with context and without, so the LLM does not double-count
   the language model already in the beam. The context can be fed to the LLM while the person is still
   mouthing, so only the candidates cost time afterwards: about 10 short sequences through a 1.5B model,
   well inside the 3-second budget.
3. **Trained correction from several models (LISA-style).** Fine-tune a 1-3B LLM with LoRA to write the
   sentence given the top candidates of *both* lip models (and USR 2.0 if it is available) plus the
   context. Benster's jump came from training the LLM on the recognisers' actual error patterns and
   from showing it several different models, not from a bigger LLM.

**Why it should work.** Hush's oracle gap (24.5% → 18-19%) is the room available to any selector. Liu et
al.: 30 seconds of previous transcript, 5-7% relative. Yeo et al.: a 0.04M-parameter language prompt
alone, 47.3% → 44.1%. SpeakFaster: one turn of context doubled exact expansions. Benster: fine-tuning
on 100 examples took 13.1% → 7.3%. And the README's negative result is consistent with all of these: a
general LLM without context has no information the built-in language model lacks.

**Experiment.**

- Offline, voiced, no user needed: LRS3 test sentences grouped by talk, context = the previous k
  sentences of the same talk (the running experiment). Add four arms: (i) context-minus-no-context
  scoring; (ii) n-best of 50 instead of 10; (iii) a per-talk cache language model fused in the first
  pass, built from the *other* sentences' references in that talk, as an upper bound for a personal
  model; (iv) the same with the talk's title only. Tune weights on half the talks, test on the rest.
- Personal, silent: split the user's imported writing by document. Build the personal model from 80%
  of documents; the user mouths 60 sentences from the other 20%, in order, so real preceding text
  exists. Compare no personal model, part 1, parts 1+2, and "wrong user" (another person's writing) as
  a control that the gain is personal and not just more text.
- Trained correction: needs n-best lists on a few thousand training-style clips. Use LRS3 trainval if
  the videos are on disk, otherwise the first half of the test talks, and say so.
- Metrics: WER, rare-word recall, and the rate of fluent-but-wrong substitutions (a word changed to
  one that is not a look-alike of what was mouthed), because an LLM that hallucinates plausible text is
  worse than one that types nonsense: the user will not notice it.
- Win: 10% relative on LRS3-with-context, and 15% relative on the personal silent set.

**Compute.** Parts 1 and 2: CPU only. Decoding 400 sentences with two models is about 10 minutes here;
LLM scoring of 400 × 50 candidates with a 1.5B model is 1-2 hours on 4 cores. Part 3: LoRA on a 1.5B
model over about 5,000 examples is roughly 5-10 GPU-hours on one consumer GPU, or overnight on the M4;
it is the only place in H1-H4 where a GPU is worth arranging.

**Risks.** TED context is more topical than chat or email context, so offline numbers will overstate
the gain. Lip-reading errors are systematic, so several models may agree on the same wrong word and the
LISA effect will be smaller than in EMG. A strong personal prior types what the user usually says
instead of what they mouthed; cap the weight the way the vocabulary weight is capped, and report the
hallucination rate. Privacy: the personal model is the user's writing in another form (section 4).

**Novelty.** Context-aware lip reading exists (Liu et al.; Read My Lips) but with big LLM decoders,
voiced data and no latency limit. A personal language model plus live cursor context for silent
dictation in a 3-second CPU budget is new, and so is any report of LLM correction from lip-reading-only
hypotheses.

**Status (part 1).** Measured, not shipped (`docs/research/personal_lm.md`). In the beam, the rest of the
talk's text gives -1.5 points on 461 test clips (significant), but an unrelated talk's text gives +0.9 (also
significant), and 300 recent words alone are not significant. `--context` uses the same text better.

**Status (part 2, whose text).** `docs/research/cursor_context.md`: with Hush's own (simulated) output as the
context, only -0.7 of the -2.6 gain is left; fixing the flagged words brings it to -1.7; another document's text
makes it +2.4 worse. Hence `--cursor-context` (macOS, opt-in, not yet run on a Mac).

### H3. Normalise the rate and size of silent movements

**Closed (round 6).** Whispering changes pace and movement size by up to 50% for single speakers, in both directions; there is no common
correction across ten speakers, and pace does not explain the gap (docs/research/r6_silent.md).

**Idea.** If silent speech is slower and its movements differ in size, part of the mode gap is a
simple, per-user, measurable distortion. Estimate one time-scale factor per user and resample silent
clips by it before recognition (and during adaptation), so the fine-tuning does not have to learn it.

**Why it should work.** The model is very sensitive to rate: Chaplin's 1.56x error was its worst bug.
Phonetic studies report longer, slower silent articulation. Hush's augmentation only covers 0.85-1.15x.

**Experiment.**

1. From step 0, the silent/voiced length ratio per sentence, and frames per word for the user's silent
   clips against LRS3 (about 3 words per second).
2. On the frozen silent test set, decode at speed factors 0.8 to 1.6 in steps of 0.1, with and without
   the adapter. Plot WER and mean confidence against the factor.
3. If there is a clear best factor other than 1.0: re-adapt with that factor applied, and compare to
   the current adapter. Also try choosing the factor per clip by highest confidence (costs extra
   decodes, so only if a fixed factor is not enough).
4. The same sweep for mouth-opening scale (zoom the crop by 0.9-1.15), since opening size is the
   other reported difference.

Win: a fixed factor that beats 1.0 on the test set with the interval excluding zero, before or after
adaptation.

**Compute.** 9 factors × 60 clips × 3 seconds: under 30 minutes of CPU. Re-adaptation as usual.

**Risks.** The adapter may already have absorbed the rate difference, leaving nothing. The ratio may
vary by sentence length. Mirror and shifted-crop averaging already failed, so averaging over factors is
not expected to help; only a consistent shift is.

**Novelty.** Small, but nobody has measured it for sentence-level silent video, and it is a clean
explanatory figure for the paper either way.

### H4. Correct words, not sentences, and measure throughput

**Status.** The offline part and the simulated user are done, and the keys are in the preview window:
`docs/research/word_correction.md`. Top-3 slot oracle 12.6% on the held-out split (target: under 12%, missed);
simulated keys per corrected word 2.05 -> 1.08. The user study is open.

**Idea.** Stop treating the first guess as the product. Merge the two models' n-best lists into a
word-level confusion network: one slot per word, each with its top 3 candidates and a confidence.
Low-confidence slots are underlined; one key cycles a slot. Then the right metric is corrected words
per minute and keystrokes per word, with first-guess WER as one input.

**Why it should work.** The sentence-level top-10 oracle is 18-19%. A confusion network recombines
words across candidates, so its oracle is lower, usually much lower. Hush's confidence already separates
results well (the held-back 11% had 79% of words wrong, the rest 17%). Every correction is also a
training label, which feeds H1 and H2.

**Experiment.**

- Offline, today, on `eval/nbest_lrs3.jsonl`: build confusion networks from the cached lists; report
  oracle WER with the top 1, 2, 3 and 5 words per slot, and the slot-level calibration of confidence.
- Simulated user: fix slots in order of lowest confidence with a cost model (one key to cycle, typing
  the word if it is not offered) and report keystrokes per word against typing from scratch and against
  the current "pick sentence 1-3".
- User study (for the paper): within-subject, Hush with sentence alternatives versus word slots versus
  keyboard only, 10+ participants, standard phrase sets plus own-domain text; words per minute after
  correction, residual error rate, NASA-TLX.
- Win offline: top-3 slot oracle under 12% on LRS3 where the sentence top-10 oracle is 18-19%.

**Compute.** CPU, minutes. The UI work is engineering.

**Risks.** Slot alignment across candidates of different lengths is fiddly. If fixing takes longer than
re-mouthing, people will re-mouth; measure that too. It does not improve the unattended first guess.

**Novelty.** Standard in voice interfaces, absent in open-vocabulary lip reading. As a research claim
it is the human-computer-interaction half of the paper: the first throughput numbers for silent
open-vocabulary dictation.

### H5. A stronger backbone, adapted to silent speech

**Idea.** USR 2.0 Huge is the best open model (17.6% LRS3, 38.5% WildVSR) and has a CTC head that needs
no beam search. Use it as a third voter or rescorer (running now), and adapt it to the user's silent
speech with LoRA.

**Why it might work.** A different architecture and training recipe makes different errors, which is
what both the ensemble and trained correction (H2 part 3) need. It beat Auto-AVSR in the one in-the-wild
comparison we found.

**Experiment.** Beyond the running rescoring test: (a) the union of USR 2.0's and Hush's candidates, and
the oracle of that union; (b) zero-shot USR 2.0 on the user's silent test set, which is the number that
decides whether to continue; (c) LoRA on the encoder with the user's clips, H1 arms A and C.

**Compute.** Inference: 953M parameters. On the M4 CPU one encoder pass for a 3-second clip is probably
1-3 seconds (to be measured), so only CTC or rescoring use fits the budget, and 8-bit weights are
likely needed. Adaptation: back-propagating through a 953M encoder is impractical on 4 CPU cores and
slow on the M4. **This needs a GPU: about 2-5 GPU-hours per user on a 24 GB card**, including a small
sweep.

**Risks.** USR 1.0 generalised worse than Auto-AVSR (57.9% against 45.5% on MV2LRS3), and 2.0 has not
been tested there. Its 1,000-piece vocabulary and missing language model make first-pass fusion with
Hush's 5,000-piece models awkward; it can only vote at the candidate level. A big self-supervised model
may adapt worse from 200 clips than a small supervised one. If zero-shot silent WER is no better than
Auto-AVSR's 87.8%, stop.

**Novelty.** Low on its own. It is a baseline the paper must have.

### H6. Synthetic video of the user

**Idea.** Generate lip video of the user's face saying their own sentences and train on it.

**Why it probably will not help.** The generators are trained on voiced speech, so they produce voiced
movements on the user's face: at best that buys the speaker half of the gap, which the user's real
voiced video (H1) buys more faithfully and for free. SynthVSR's gains needed thousands of generated
hours and showed up mainly when real data was scarce. A talking-head model's lips are driven by audio
features that a lip reader then has to decode again, so the video carries no information the audio did
not, and less than real lips do.

**Cost.** A current diffusion talking-head model runs near real time on a good GPU at best, plus
fine-tuning on the user's face. Ten hours of personal video is on the order of **100-300 GPU-hours**
with quality checks. Not feasible on the hardware we have.

**The cheap version worth one try.** Word-splice augmentation on CPU: use CTC alignments to cut the
user's real silent clips at word boundaries, and splice words from different clips into new sentences
(with a short cross-fade). It makes new word sequences from real silent movements, which fights
overfitting to the 190 prompts. Test as an extra arm in H1. Expect a small gain; coarticulation at the
joins is wrong.

**Status (cheap version).** Measured on the MEAD proxy (voiced, six speakers), not shipped
(`docs/research/augmentation.md`). With 20 recorded clips: no gain (-0.5 [-2.3, +1.4]). With 10: about -2 points
(both models: -2.1 [-3.9, -0.1] on six speakers, -1.5 [-4.2, +1.1] on the three test speakers), not settled.
Not yet tried on real silent clips, where it was meant to be an arm of H1.

**Novelty.** Speaker-specific synthetic data for lip-reading adaptation is unpublished as far as we
could find, so a negative result is still reportable in a sentence.

### Not recommended

- **Rebuilding the recogniser around phonemes plus an LLM (VALLR-style).** Needs hundreds of GPU-hours,
  the headline number is unreplicated and internally inconsistent, and Jain and Harte show LLM
  decoders move WER by 1-3 points.
- **Reading 50/60 fps video with the present models** (+0.4 points, -0.2 to +1.0, 59 test speakers) **and filling camera freezes** by
  blending, optical flow or leaving them out (+12 to +19 points against holding the last picture): `r6_frames.md`. Reopen the first only
  with open 50/60 fps training video from many speakers.
- **Learning from one correction at once, without training** (a memory of past sentences, or a correction solved in closed form):
  0.0 points on natural speech after 3 to 96 sentences (four people aloud), against -1.5 for today's training on 20 clips
  (`r6_memory.md`). On fixed commands it seems to win 51 points, but another person's sentences give 46 of them: it learns the
  command format. Do not judge personal training on command data. One repeat on webcam speakers is still to come.
- **A bigger general LLM re-ranking without context.** Already measured: no gain. The literature agrees.
- **LoRA or prompts in place of the current fine-tuning, for accuracy.** Yeo et al.'s own table has
  full fine-tuning ahead. Worth it only for adapter size or for USR 2.0, where full fine-tuning is
  impossible on our hardware.
- **More passes, higher learning rates, mirror or crop averaging.** Already measured in the README.
- **Training anything from scratch on LRS3-scale data.** Thousands of GPU-hours, and LRS3 is no longer
  distributed.

## 4. Data we need from the user, and how to handle it

### 4.1 What to record

| Set | What | Amount | Time | Used for |
|---|---|---|---|---|
| Diagnostic | 30 sentences, each aloud and silent, order alternated | 60 clips | 10 min | step 0, H3 |
| Frozen test | 60 sentences, silent, in a separate session on another day, half from the packs and half from own writing held out of every model | 60 clips | 10 min | every experiment |
| Paired | 120 sentences aloud and silent | 240 clips | 35 min over 2-3 sessions | H1 |
| Voiced reading | read anything aloud, or dictate by voice with the camera on | 20 min | 20 min | H1 |
| Ordered text | 60 consecutive sentences from held-out documents, silent | 60 clips | 10 min | H2 |
| Writing | documents the user chooses to import | 50,000+ words if available | none | H2 |

Rules that keep the results clean: test sentences never appear in training text, prompts, vocabulary
lists or the personal language model; the test session is a different day and, if possible, different
lighting; each clip stores session, date, mode (voiced or silent), order within the pair, and whether
the label came from a prompt, a correction, or the audio recogniser.

### 4.2 Privacy protocol

1. Everything stays on the user's machine by default, as now. Nothing in this plan requires upload. If
   a cloud GPU is arranged for H5 or H2 part 3, only data the user explicitly exports goes there, and
   H2 part 3 can train on public LRS3 hypotheses alone.
2. Audio is used only to produce a transcript and frame-level targets, with a local recogniser. The
   waveform is deleted after that step unless the user opts in to keep it. Say so in the UI.
3. Video is stored as 96×96 grayscale mouth crops, as now, never full frames. State plainly that mouth
   crops are still biometric data and can identify a person.
4. The personal language model is built only from files the user picks, never by scanning the disk or
   logging keystrokes. Cursor context is read at dictation time, used, and not stored. Password fields
   and private windows are excluded, and an app block-list is provided.
5. One command deletes everything, and one shows what is stored.
6. For other participants (section 5): written informed consent, separate tick boxes for "use in the
   study", "release mouth crops and transcripts publicly" and "release audio"; prompts for the released
   portion are public sentences, never participants' own writing; ethics review before any recruitment
   if the work is affiliated with an institution, and a written consent and data-handling statement
   regardless.

## 5. What a paper could claim

### 5.1 Candidate title and claims

*"Silent dictation from a webcam: closing the voiced-to-silent gap with the speaker's own voice."*

1. **A measurement.** The first open-vocabulary, sentence-level measurement of the voiced-to-silent
   gap for webcam lip reading, across N users and two or three open backbones, with the same sentences
   in both modes. Possibly a released paired dataset.
2. **A method.** Voice-supervised personalisation (H1): the user's own audio labels their voiced video
   and guides their silent video; X minutes of voice replaces Y silent calibration sentences.
3. **A prior.** Personal and contextual language modelling within a real-time CPU budget (H2), with a
   measured hallucination rate.
4. **A system result.** Corrected words per minute for silent dictation (H4) on a laptop CPU, against
   typing.

Claims 1 and 2 are the core and are enough for a speech venue (Interspeech, ICASSP). Adding 4 with a
proper user study makes it a CHI or UIST paper. Claim 3 alone is incremental.

### 5.2 What makes it credible

- **Participants.** At least 12, preferably 20: both sexes, a range of skin tones, facial hair, glasses,
  native and non-native English, at least two webcams. One user is a case study, not a result.
- **Sessions.** At least two per person on different days; test only on the later one.
- **Held-out text.** Test sentences disjoint from all training text for that user, plus a shared set
  that every participant records so users can be compared.
- **Baselines.** Unadapted Auto-AVSR and USR 2.0; silent-only adaptation at equal total recording
  time (the fair comparison for H1); Yeo et al.'s LoRA-plus-prompt recipe re-implemented; the same
  users' voiced WER as the reference point; for H2, a "wrong user's writing" control.
- **Statistics.** Per-user WER with paired bootstrap intervals over sentences; across users, a Wilcoxon
  signed-rank test on per-user differences, or a mixed-effects model with user and sentence as random
  effects; report every user, not only the mean; correct for multiple comparisons across arms;
  fix splits and the analysis plan before collecting test data.
- **Ablations.** Each part of H1 (bulk voiced, pairing, audio teacher); amount-of-data curves for both
  voiced and silent; order effects (aloud first or silent first).
- **Honesty section.** Absolute WER stays far above voice dictation; hallucinated fluent errors; who it
  fails for; learning effects in the users themselves (people mouth more clearly after feedback, which
  inflates "after" numbers unless the frozen model is re-tested on late sessions).
- **Reproducibility.** Code is already public. LRS3's withdrawal means the released paired set, even a
  small one, would be the reproducible core.

### 5.3 Order of work

1. Step 0 diagnostic and the frozen test session (user: 20 minutes).
2. H3 sweep and H4 offline oracle (CPU, same day, no new data).
3. H2 parts 1-2 on LRS3 by talk (CPU; extends the running experiment).
4. H1 arms A-C on the user's paired data (M4, about an hour per arm), then D-E.
5. Decide on a GPU only after step 4: for H5 adaptation and H2 part 3, about 15-30 GPU-hours total for
   one user, about 100 for a 20-person study.
6. Recruit participants only once H1 shows a clear win on two people.

## 6. References

Verified during this review unless marked [memory].

- Petridis et al., Visual-only recognition of normal, whispered and silent speech, ICASSP 2018, arXiv 1802.06399
- Kashiwagi et al., Improving the gap in VSR between normal and silent speech based on metric learning, Interspeech 2023, arXiv 2305.14203
- Gaddy and Klein, Digital voicing of silent speech, EMNLP 2020, arXiv 2010.02960
- Benster et al., A cross-modal approach to silent speech with LLM-enhanced recognition, arXiv 2403.05583
- Yeo et al., Personalized lip reading, AAAI 2025, arXiv 2409.00986
- Kim, Kim and Ro, Prompt tuning of deep neural networks for speaker-adaptive VSR, arXiv 2302.08102
- Kim et al., Speaker-adaptive lip reading with user-dependent padding, ECCV 2022, arXiv 2208.04498
- Luo et al., Learning separable hidden unit contributions for speaker-adaptive lip reading, arXiv 2310.05058
- Haliassos et al., Pay attention to CTC (USR 2.0), ICLR 2026, arXiv 2602.19316; USR, arXiv 2411.02256
- Ma et al., Auto-AVSR, ICASSP 2023, arXiv 2303.14307 [memory for the id]
- Lin et al., Assessing true generalisability of audio-visual speech recognisers (MV2LRS3), arXiv 2606.07259
- Djilali et al., Do VSR models generalize beyond LRS3? (WildVSR), arXiv 2311.14063
- Jain and Harte, From hype to insight: rethinking LLM integration in VSR, ICASSP 2026, arXiv 2509.14880
- Jain and Harte, The lipreading gap, Interspeech 2026, arXiv 2606.07435
- Thomas et al., VALLR, ICCV 2025, arXiv 2503.21408; PV-ASR, arXiv 2507.18863
- Liu et al., Leveraging LLMs in VSR: model scaling, context-aware decoding, iterative polishing, arXiv 2506.02012
- Razlighi et al., Read my lips: context-aware lip reading, arXiv 2611.33117
- Yeo et al., VSP-LLM, arXiv 2402.15151
- Ghosh et al., LipGER, Interspeech 2024, arXiv 2406.04432; DualHyp, Findings of ACL 2026, arXiv 2510.13281; AVGER, arXiv 2501.04038
- Cai et al., SpeakFaster, Nature Communications 2024, arXiv 2312.01532; context-aware abbreviation expansion, arXiv 2205.03767
- Liu et al., SynthVSR, CVPR 2023, arXiv 2303.17200; AudioVSR, EMNLP 2024; LipGen, arXiv 2501.04204; arXiv 2603.08249
- Su et al., LipLearner, CHI 2023, arXiv 2302.05907; Pandey and Arif, MELDER, CHI 2024
- Fenghour et al., An effective conversion of visemes to words for high-performance automatic lipreading, Sensors 2021
- Teplansky et al., ICPhS 2019; Bicevskis et al., Canadian Acoustics 2016; Crevier-Buchman et al., ICPhS 2011; JSLHR 2021 (doi 10.1044/2021_JSLHR-20-00266) [abstracts only]
- Silent speech interfaces in the era of LLMs: a review, arXiv 2603.11877 [not read; listed for follow-up]
- Afouras et al., ASR is all you need: cross-modal distillation for lip reading, ICASSP 2020, arXiv 1911.12747 [memory]
- Hard et al., Federated learning for mobile keyboard prediction, arXiv 1811.03604 [memory]
- Khandelwal et al., Nearest neighbor language models, ICLR 2020, arXiv 1911.00172 [memory]
- Vertanen and Kristensson, Parakeet, IUI 2009 [memory]
