# A third lip-reading model: survey and measurements

Question: Hush's two Auto-AVSR models vote inside one beam search and get about 22-24% of words wrong on
hard LRS3 sentences. The right sentence is often in the candidate list (best entry 11.7-13.9%) but nothing
picks it. Does a publicly released model that was trained differently pick it?

Scripts: `eval/third_lib.py` (models), `eval/third_sanity.py`, `eval/third_score.py`, `eval/third_eval.py`,
`eval/third_run.sh`; vendored model code `eval/third_ravennet/` (RAVEn/BRAVEn, MIT). Raw output:
`eval/third_results.log`. Downloads live in `/home/user/data/models3/<name>/`, nothing is in the repository
and nothing was added to the app or to `setup_hush.sh`.

## Answer in short

- **Yes, a third model lowers the error rate, by about 2 points (22.1% -> 20.0% on split B), but only when it
  also proposes its own sentences.** As a judge of the list the app already has, no model helped.
- **The model that wins is ViSpeR, and its licence is CC BY-NC.** It may be evaluated locally; it must never be
  bundled with, or downloaded by, the app. So nothing was integrated.
- **BRAVEn Large (MIT code) does not win on its own**: every interval includes zero in the pre-registered test.
  Together with ViSpeR it adds another point (18.5% on B).
- **Time does not fit either.** Proposing sentences costs a third encoder and a third beam search: about
  +2.8 s per sentence on the Mac CPU by scaling (5.4 s against a 3 s budget; today 2.62 s).
- Two downloads were refused by Google Drive's quota (Auto-AVSR `vsr_trlrs3vox2_base`, and USR 2.0 as before).
  The first is the candidate that could ship: same shape and word pieces as our models, so it could vote
  inside the beam search like the second model.

## What was downloaded

| Model | From | Licence | File, md5 | Kept? |
|---|---|---|---|---|
| BRAVEn Large + self-training | Google Drive link in the RAVEn README (one plain download, through Google's "can't scan for viruses" form) | code MIT; weights: none stated | `vsr_prelrs3vox2avs_large_ftlrs3vox2avs_selftrain_braven.pth`, 1,975,266,407 bytes, 52b4e07d9a13da91441eda0024b08977 | `/home/user/data/models3/braven_large_st/` |
| ViSpeR base VSR | `huggingface.co/tiiuae/visper` (not gated) | **CC BY-NC: research evaluation only; never bundle or auto-download** | `visper_vsr_base.pth`, 1,153,269,123 bytes, 8bbad5528a4569130b724da5c652b20d | `/home/user/data/models3/visper/`; its tokenizer comes from a `git clone` of `github.com/YasserdahouML/visper` in `visper_src/` (only read, never run) |
| RAVEn Large + self-training | Google Drive link in the RAVEn README | code MIT; weights: none stated | `vsr_prelrs3vox2_large_ftlrs3vox2_selftrain.pth`, 1,975,266,407 bytes, 87d5ae65f6586be40db5c868136e98de | deleted after measuring (no gain) |
| Community LRS3 model | `huggingface.co/simonlesaumon/lrs3-lipreader-visual-only` (not gated) | **CC BY-NC 4.0: research evaluation only** | `model_avg_10.pth`, 1,001,893,059 bytes, f3bac35d71d2ae81018b644b85f9fe3e | deleted after the sanity check (unusable) |

Refused: `vsr_trlrs3vox2_base.pth` (Auto-AVSR, Google Drive, 2026-12-20 23:05 UTC): "Too many users have viewed
or downloaded this file recently". One attempt, not retried, no mirror. USR 2.0 was not attempted (known
quota block, retry scheduled elsewhere).

All four files loaded with `torch.load(weights_only=True)` and strict `load_state_dict`; no pickle code ran.

## Method

- Data: the LRS3 test rows of `/home/user/data/lrs3test/p0.parquet` (661 clips, 96x96 mouth crops).
  **A** = clips 0-199 (tuning), **B** = clips 300-499 (the test), as in all earlier studies.
  **C** = the other 261 clips (200-299, 500-660), decoded for this study with the app's settings
  (`eval/third_hush_c.py`); no setting was ever tuned on C, so it is a second, independent test.
- Baseline: the app's answer, the top of the two-model beam search (beam 20, 8-bit decoders): A 23.94%,
  B 22.12%, C 25.53% of words wrong.
- A third model `m` gives every candidate sentence two numbers: its attention decoder's log-probability and
  its CTC log-likelihood (text re-tokenised with the model's own word pieces). New score =
  app score + w_att x decoder_m + w_ctc x ctc_m + w_len x words. A small grid of (w_att, w_ctc, w_len) is
  tuned on A.
- Candidate sets: **re-rank** = the app's top K (5, 10, 20, all); **union** = the app's list plus the third
  model's own top 10 (own beam search: beam 10, decoder + 0.1 CTC, no language model). For candidates the app
  never produced, the app score is recomputed by running both Hush decoders, both CTC heads and the LM on
  that sentence. With other word pieces this is the closest a model gets to voting inside the beam.
- The pre-registered comparison per model is "CHOSEN ON A": the candidate set and weights with the fewest
  errors on A, tested once on B. Intervals are 95% paired bootstrap over sentences (10,000 resamples).
  Lines marked "post hoc" in the log were added after B had been seen.
- Tokenizers: BRAVEn/RAVEn publish their 1,049 units but no SentencePiece model; `eval/usr2_tok.py` rebuilds
  the segmentation (exact for 94% of held-out reference sentences). ViSpeR ships its SentencePiece model;
  its English transcripts are lower case (the reference sentences score -36 lower-cased against -659
  upper-cased on six clips) and decoding starts from `<sos> <en>`.
- The decoders use the exact key/value cache of `hush/fast.py` (scores equal to 5e-5, twice as fast).

## Results

Words wrong, %. "better / worse" = sentences that improved / got worse against the app.

| Answer chosen by | A (tuned) | **B** | B change (95% interval) | B better / worse | C | C change (95% interval) | B+C (461) change (95% interval) |
|---|---|---|---|---|---|---|---|
| App today | 23.94 | **22.12** | | | 25.53 | | (24.05) |
| BRAVEn alone | 25.11 | 25.30 | +3.18 (+0.14, +6.29) | 35 / 64 | 28.97 | +3.44 (+0.78, +6.23) | +3.33 (+1.26, +5.42) |
| ViSpeR alone | 24.68 | 24.70 | +2.57 (-0.62, +5.66) | 37 / 58 | 29.86 | +4.33 (+1.12, +7.57) | +3.56 (+1.31, +5.83) |
| RAVEn alone | 30.17 | 31.53 | +9.40 (+6.16, +12.78) | 21 / 79 | - | - | - |
| BRAVEn re-ranks app top 10 (chosen on A) | 22.33 | 21.72 | -0.41 (-1.74, +0.91) | 24 / 18 | 24.49 | -1.04 (-2.56, +0.52) | -0.77 (-1.80, +0.31) |
| ViSpeR re-ranks app top 10 | 22.33 | 22.46 | +0.34 (-0.69, +1.37) | 11 / 13 | 25.27 | -0.26 (-1.37, +0.98) | 0.00 (-0.79, +0.80) |
| RAVEn re-ranks app top 10 | 22.70 | 22.53 | +0.41 (-0.14, +1.01) | 2 / 7 | - | - | - |
| BRAVEn union | 22.76 | 21.18 | -0.95 (-2.75, +0.82) | 28 / 23 | 24.60 | -0.94 (-3.06, +1.14) | -0.94 (-2.39, +0.52) |
| **ViSpeR union (chosen on A)** | 21.04 | **20.03** | **-2.10 (-4.18, -0.19)** | 29 / 19 | 23.66 | -1.88 (-3.74, 0.00) | **-1.97 (-3.37, -0.62)** |
| RAVEn union (chosen on A) | 21.84 | 22.80 | +0.68 (-0.41, +1.79) | 14 / 21 | - | - | - |
| **BRAVEn + ViSpeR union (chosen on A)** | 19.93 | **18.54** | **-3.59 (-6.00, -1.34)** | 38 / 20 | 23.45 | -2.08 (-4.30, +0.11) | **-2.74 (-4.36, -1.13)** |
| BRAVEn + ViSpeR union, equal vote, nothing tuned | 20.79 | 19.49 | -2.64 (-4.55, -0.83) | 36 / 18 | 22.93 | -2.61 (-4.84, -0.40) | -2.62 (-4.11, -1.13) |
| ViSpeR union, equal vote, nothing tuned | 21.28 | 20.43 | -1.69 (-3.69, +0.13) | 25 / 16 | 23.40 | -2.14 (-4.07, -0.16) | -1.94 (-3.35, -0.57) |
| BRAVEn union, equal vote, nothing tuned | 23.13 | 20.50 | -1.62 (-3.33, 0.00) | 27 / 16 | 24.13 | -1.41 (-3.45, +0.60) | -1.50 (-2.85, -0.12) |
| Ablation: ViSpeR union lists, ViSpeR's scores not used | 23.07 | 22.40 | +0.27 (-0.20, +0.73) | 2 / 7 | 25.95 | +0.42 (-0.82, +1.75) | +0.35 (-0.36, +1.15) |
| Best entry of the app's whole list (oracle) | 15.92 | 13.87 | | | | | |
| Best entry of app list + ViSpeR top 10 (oracle) | 10.67 | 9.34 | | | 11.00 | | |
| Best entry of app list + BRAVEn top 10 + ViSpeR top 10 (oracle) | 9.44 | 8.25 | | | 9.64 | | |

"Equal vote" gives the third model the weight each Hush model has (0.45 decoder, 0.05 CTC) and tunes nothing.
Tuned weights: ViSpeR union (0.6, 0, word bonus 0.5); both: BRAVEn (0.45, 0.05), ViSpeR (1.0, 0), bonus 0.5.

Reading the table:

1. **Judging the app's list does nothing.** The app's two models already put two thirds of the probability on
   their first choice (see "Picking by consensus" in the README); a third opinion on the same candidates
   moves few sentences, and as many down as up.
2. **Proposing sentences is what helps.** With ViSpeR's own 10 guesses in the list, the best entry drops from
   14-16% to 9-11%, and the joint score finds part of that: -2.1 points on B (interval excludes zero),
   -1.9 on C (interval ends at 0.00), -2.0 on B and C together. The ablation shows the gain needs ViSpeR's
   scores: the same longer lists ranked by the app's score alone are no better.
3. **Why ViSpeR and not BRAVEn?** Alone they are equally good (24.7% and 25.3% on B; both worse than the app).
   ViSpeR is the same architecture as Hush's models trained on other data in other languages; BRAVEn is a
   different, larger architecture. BRAVEn's union still points the same way (-0.9 to -1.6) and the two
   together are better than either (-3.6 on B, -2.7 on B and C), so they add different information.
4. **RAVEn** (the older pre-training, no AVSpeech) is much weaker alone here (30-32%) and gives nothing.
5. **The community LRS3 model** is unusable: 96% of words wrong with CTC, 181% with beam search on 20 clips.
   Its weights are unrelated to both of our models (cosine similarity 0.00), so it was trained from scratch
   on too little data.
6. Post hoc: one own guess per model is nearly enough. App top 10 + the single best sentence of BRAVEn and of
   ViSpeR: B -3.18 (-5.71, -0.91), C -2.50 (-4.53, -0.48). For ViSpeR alone, top 3 equals top 10 (B -2.30,
   C -1.72), top 1 gives about two thirds (B -1.49, C -1.20).

BRAVEn alone gets 25% here against the 20.9% its authors report on the whole test set. Hush's own models show
the same gap on these clips (19.1% and 20.3% reported; 24-25% alone on B), so this is the difficulty of the
splits plus our smaller beam (10 instead of 40), not a loading or preprocessing problem.

## Time on the Mac (estimate, nothing was run on a Mac)

Every step was timed on split C with 2 threads on the same shared CPU, next to Hush's own search on the same
clips (two encoders 1.28 s, fused search 2.45 s). Scaling by those ratios to the Mac's 2.62 s
(2 x 0.5 s encoders + 1.62 s search):

| Per sentence | ViSpeR | BRAVEn Large |
|---|---|---|
| Encoder | +0.49 s | +0.63 s |
| Scoring 10 candidates | +0.15 s | +0.17 s |
| Own beam search (beam 10, full precision) | +1.86 s | +1.87 s |
| Hush's decoders on the 10 new candidates | +0.17 s | +0.17 s |
| **Re-rank the app's top 10** (no gain) | **3.26 s** | **3.42 s** |
| **Union** (the variant that gains) | **5.44 s** | **5.63 s** |

Both are over the 3 s budget. Things that would shrink the union and were not measured: 8-bit weights for the
third decoder (the app's own search went from 1.6 s to 0.94 s that way), a narrower own beam (item 6 above
suggests the first guess carries most of the gain), running the third model's encoder and search on other
cores while Hush searches, and `hush/accel.py` taking the encoders to the GPU (not yet run on a Mac).

A third model with our word pieces voting inside the beam would be cheaper than the union: one more encoder
(+0.5 s) and one more decoder in the same search (about +0.5 s by the multiply-add counts of
`eval/accel_estimate.py`), about 3.6 s on the CPU today, inside the budget only if the encoders move to the GPU.

## What to do next

1. Get `vsr_trlrs3vox2_base.pth` (Auto-AVSR, 24.6%, Apache-2.0 code, md5 prefix 774a6) when Google Drive
   allows it. It loads with `hush.ensemble.load_second_model` unchanged and can vote inside the beam. It is
   trained on a subset of the second model's data, so expect less diversity than ViSpeR gave.
2. USR 2.0 (Base+ 24.8, Large 21.5, Huge 17.6) when its download works: `eval/usr_run.sh` covers re-ranking;
   this study says to also use its own guesses (the union), which `eval/third_score.py` does for any model
   with `encode`, `score` and `nbest`.
3. If the union is ever built into the app, it needs its own latency work first (previous section), and a
   model whose licence allows shipping. ViSpeR's does not; that needs the user (or the authors) to decide.

## Reproduce

    eval/third_run.sh braven visper                       # scores for A and B (about 1 h per model on this machine)
    python eval/third_hush_c.py                           # the app's lists for C
    python eval/third_score.py third --model visper --split C;  python eval/third_score.py hush --model visper --split C
    python eval/third_score.py cross --model visper --others braven --split A     # for the two-model combination
    python eval/third_eval.py --models braven,visper,raven [--both]

Scores are cached in `/home/user/data/models3/scores/` (the evaluation itself takes a minute and needs no model).


## Survey (checked 2026-12-20)

"LRS3 WER" is the authors' number on the LRS3 test set unless noted. "Use" says what the licence rule
allows: **app** = could be downloaded by the app, **research only** = local evaluation, never bundled or
auto-downloaded, **needs the user** = an agreement, gate or login that only the user can accept.

### Hush's two models today (for reference)

| Model | LRS3 WER | Training | Architecture / word pieces | Licence | Host, size |
|---|---|---|---|---|---|
| LRS3_V_WER19.1 (Auto-AVSR, in the "VSR for multiple languages" repo) | 19.1 | supervised, 3,448 h (LRS2, LRS3, VoxCeleb2, AVSpeech with automatic labels) | ResNet-18 + 12-layer conformer, 6-layer decoder, 250 M; unigram 5,000 | code: non-commercial research; weights: no separate terms | authors: Google Drive / Baidu; Hush uses a Hugging Face mirror; 0.9 GB |
| vsr_trlrs2lrs3vox2avsp_base (auto_avsr) | 20.3 | supervised, 3,291 h (same sources, separate run) | same | code Apache-2.0; weights "may have their own terms derived from the datasets" | authors: Google Drive; Hush uses a Hugging Face mirror; 1.0 GB |

### Candidates

| # | Model | LRS3 WER | Training data and method | Architecture / word pieces | Licence (code / weights) | Host, size | Use | Outcome |
|---|---|---|---|---|---|---|---|---|
| 1 | **BRAVEn Large + self-training** (Haliassos et al. 2024, `ahaliassos/raven`) | 20.9 | self-supervised (BRAVEn) on LRS3+VoxCeleb2+AVSpeech, about 3,000 h unlabelled; fine-tuned on LRS3 plus pseudo-labels | ResNet-18 + 24-layer transformer (1024), 9-layer decoder, 494 M; unigram 1,000 (1,049 units); no LM | MIT / nothing stated for the weights (linked from the MIT repository) | Google Drive, 1.98 GB | app as far as the licence goes (but Google Drive, see below) | **downloaded, measured** |
| 2 | **RAVEn Large + self-training** (Haliassos et al. 2023, same repo) | 24.4 | self-supervised (RAVEn) on LRS3+VoxCeleb2 (1,759 h); fine-tuned on LRS3 plus pseudo-labels | same as 1 | MIT / nothing stated | Google Drive, 1.98 GB | as 1 | **downloaded, measured**, then deleted |
| 3 | Other RAVEn/BRAVEn checkpoints (same repo): BRAVEn Large 23.6 (+AVSpeech) / 26.6, Base+ 28.8, Base 36.0; RAVEn Large 27.8, Base 33.1 / 39.1; low-resource (30 h) variants 21.3-47.0 | 23.6-47 | as 1-2, without self-training or smaller | Base 12 layers 512, Base+ 768, Large 1024; unigram 1,000 | MIT / nothing stated | Google Drive, 0.2-1.8 GB each | as 1 | not downloaded: weaker members of the family already measured |
| 4 | **ViSpeR base VSR** (Narayan et al. 2024, `YasserdahouML/visper`, `tiiuae/visper`) | not reported (49.1 on WildVSR, English) | supervised from scratch, five languages, 5,500 h; English = LRS3+VoxCeleb2-en 1,759 h | Auto-AVSR conformer (same shape as Hush's models), 288 M; multilingual unigram 21,460, language token | CC BY-NC / CC BY-NC 2.0 (model card) | Hugging Face, not gated, 1.15 GB | **research only** | **downloaded, measured** |
| 5 | **Community LRS3 model** (`simonlesaumon/lrs3-lipreader-visual-only`) | none published (trainval hold-out only) | Auto-AVSR code, LRS3 trainval, 20 epochs, one GPU | same as Hush's models; unigram 5,000 (could vote inside the beam) | CC BY-NC 4.0 | Hugging Face, not gated, 1.0 GB | **research only** | **downloaded, sanity-checked**, then deleted |
| 6 | Auto-AVSR `vsr_trlrs3vox2_base` (auto_avsr) | 24.6 | supervised, 1,759 h (LRS3+VoxCeleb2) | same as Hush's models; unigram 5,000 (could vote inside the beam) | Apache-2.0 / dataset-derived terms | Google Drive, 955 MB | app, like the second model | **download refused** (Google Drive quota, 23:05 UTC); not retried, no mirror used |
| 7 | Auto-AVSR `vsr_trlrs3_base` 36.0 (438 h), `vsr_trlrs3_23h_base` 93.0 | 36-93 | supervised, LRS3 only | same | as 6 | Google Drive | app | not tried: too weak |
| 8 | "VSR for multiple languages" LRS3 model 32.3 (LRS2 model 26.1 on LRS2) | 32.3 | supervised, LRS3 (+LM) | ResNet-18 + conformer, 186 MB, characters | non-commercial research / none stated | Google Drive or Baidu via bit.ly | research only | not tried: too weak |
| 9 | USR 2.0 Base+ / Large / Huge (Haliassos et al. 2026, `ahaliassos/usr2`) | 24.8 / 21.5 / 17.6 | unified audio/visual/audio-visual, self-supervised + pseudo-labels; Huge on LRS2+LRS3+VoxCeleb2+AVSpeech | ResNet + transformer 12x768 / 24x1024 / 32x1280; unigram 1,000 | MIT / nothing stated | Google Drive | as 1 | **quota-blocked since 12-19**; not retried here (a retry is already scheduled; `eval/usr_run.sh` is ready) |
| 10 | USR (v1) Base / Base+ / Large (Haliassos et al. 2024, `ahaliassos/usr`) | 34.3 / 26.5 / 22.3 | as 9, earlier method, LRS3+VoxCeleb2 | as 9 | no licence file found in the copy we have / nothing stated | Google Drive, Large 3.8 GB | unclear until a licence is stated | not downloaded: 3.8 GB would exceed the 6 GB limit, and USR 2.0 supersedes it |
| 11 | AV-HuBERT fine-tuned for lip-reading (Shi et al. 2022, `facebookresearch/av_hubert`) | 26.9 (Large + self-training), 28.6 (Large), 34.8 (Base, VoxCeleb2 pre-training) | self-supervised on LRS3 (+VoxCeleb2), fine-tuned on 433 h | ResNet + transformer, fairseq; unigram 1,000 | "AV-HuBERT License Agreement" (Meta, non-commercial research; the page has an "I Accept" button) | dl.fbaipublicfiles.com, direct links | **needs the user** (a licence agreement to accept) | skipped |
| 12 | VSP-LLM (Yeo et al. 2024, `Sally-SH/VSP-LLM`) | about 25-26 (paper) | AV-HuBERT Large encoder + LLaMA-2 7B with LoRA | 7 B-parameter LLM | AV-HuBERT License Agreement; needs `meta-llama/Llama-2-7b-hf` (gated) | Google Drive folder + gated Hugging Face | **needs the user** | skipped (also far beyond a 3 s CPU budget) |
| 13 | Llama-AVSR, visual-only checkpoint (Cappellazzo et al. 2025, `umbertocappellazzo/Llama-AVSR`) | 23.7 (README) | AV-HuBERT Large + Llama 3.1-8B / Llama-2 with LoRA, LRS3+VoxCeleb2 1,756 h | projector + LoRA weights only; needs both base models | no licence file found; needs AV-HuBERT (agreement) and gated Llama | Google Drive | **needs the user** | skipped |
| 14 | MMS-LLaMA (Yeo et al. 2025, `JeongHun0716/MMS-LLaMA`) | audio-visual only | AV-HuBERT + Whisper + Llama-3.2 3B | no visual-only model | needs gated Llama-3.2 and AV-HuBERT | - | **needs the user**, and not visual-only | skipped |
| 15 | VALLR (Thomas et al. 2025, `MarshallT-99/VALLR`) | 18.7 (paper) | video -> phonemes (CTC), then a fine-tuned LLM turns phonemes into words | ViT on face video + LLM; one 696 MB file `VALLR.path` | CC BY-NC 4.0 | Google Drive | research only | not downloaded: takes face video, not the 96x96 mouth crops of our test set, and outputs phonemes (no sentence score without its LLM stage) |
| 16 | SyncVSR (Ahn et al. 2024, `KAIST-AILab/SyncVSR`) | reported in the paper; no LRS3 sentence checkpoint link found | supervised + audio-token prediction | transformer encoder | MIT | GitHub release "weight & audio token update" (5 assets; the asset list would not load, README documents only tokenised audio) | unknown | not verified, nothing downloaded |
| 17 | LiRA (Ma et al. 2021) | - | self-supervised from audio | - | - | no released LRS3 weights found | - | nothing to download |
| 18 | Whisper-Flamingo (`roudimit/whisper-flamingo`, BSD-3), AVSRCocktail (`nguyenvulebinh/AVSRCocktail`, CC BY-NC), torchaudio AV-ASR | audio-visual only | need audio; the first two build on AV-HuBERT | - | - | - | not visual-only | skipped |
| 19 | Hugging Face re-uploads of the models above (`Amanvir/*`, `PLB/*`, `AD1TEYA/lip-reading-model`, `vumichien/AV-HuBERT`, ...) | - | copies, not new models | - | labels on the copies are not the authors' | Hugging Face | - | not used: mirrors not published by the authors |

Notes on the table:

- Every large file on Google Drive first answers with Google's "can't scan this file for viruses, download
  anyway?" page. Submitting that form is the normal download, not a refusal. A refusal is the "Too many
  users have viewed or downloaded this file recently" page, which is what #6 returned. Google Drive is a poor
  host for an app download for that reason alone.
- None of the RAVEn/BRAVEn/USR weight files state a licence of their own; the repositories are MIT. All of
  these models (and Hush's own two) were trained on LRS3 / VoxCeleb2 / AVSpeech, whose own terms are
  research-oriented. That is the same position the second model is already in.
- All measured models take exactly what Hush's models take (25 fps, grey 96x96 mouth crop, centre 88x88,
  mean 0.421, std 0.165), checked in each repository's data transforms, so there is no preprocessing mismatch.
