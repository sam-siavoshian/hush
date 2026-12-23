# Round 6: shared brief for every research agent

Read this, then `README.md`, then the documents in `docs/research/` that touch your question. Set up the machine with
`bash eval/remote_setup.sh`. You have the machine to yourself: use all its cores.

## Goal

Hush turns silently mouthed speech into text from a webcam, on the user's own computer, with less than 3 seconds of
waiting. The aim of this round is to lower word error rate (WER) beyond what is published, by work that is new,
measured honestly, and usable in the app. A clean negative result is worth reporting. An overstated positive is not.

## How the system works

1. Face landmarks (MediaPipe) → an aligned 96x96 grey mouth crop at 25 frames per second, 88x88 used.
2. Front-end: one 3D convolution, then a ResNet-18 on each frame → 512 numbers per frame.
3. Encoder: 12-layer conformer, 768 wide → one vector per frame (40 ms).
4. Two decoders that read the same encoder output: a CTC layer (per frame) and a 6-layer attention decoder (per word piece,
   5,000 pieces).
5. Beam search (beam 20) adds up attention (0.9), CTC (0.1) and a 16-layer language model of word pieces (0.3).
   Two complete lip models (19.1% and 20.3% on the full LRS3 test) vote at each step.
6. Optional: a small general language model re-ranks the 10 best sentences given the text before (`--context`).
7. Personal training: fine-tunes the front-end and the normalisation layers on the user's clips, minutes on a CPU.

Three things limit accuracy, and each needs a different cure:
- **Missing information.** p/b/m, t/d/n, k/g and voicing look the same. Only prior knowledge (language, context, the user)
  or a second look at the same sentence can supply it.
- **Mismatch.** The user's face, camera and silent articulation differ from TED talks. Only data from the user, or from
  people and cameras like theirs, can fix it.
- **Search.** The right sentence may score well and never be tried.

## Where things stand

LRS3 clips 300-499 (hard, beam 20, two models): 22.1% WER, 19.6% with the true text before each sentence as context. The
best sentence among the 10 listed has about 17%, and picking word by word from 40 candidates could reach 12.6%.
Personal training on six voiced MEAD speakers: 52.2% → 43.9% with 20 recorded clips → 39.3% with 150 voice-labelled clips
first. On the one real silent user: 87.8% → 47.8%.

**Already measured, no gain. Do not repeat without a new reason:** re-ranking by a general LLM without context; consensus
picking (MBR/ROVER); mirror, crop and shift averaging; landmark detector swap; magnifying or re-timing lip motion;
frame blending from 30 to 25 fps; AdaBN and entropy training; more passes or higher learning rates; splicing words
into new clips (20 clips); an n-gram of the user's own text in the beam (helps on topic, hurts off topic).

## Data and splits

- **LRS3 test, first file** (661 clips, `/home/user/data/lrs3test/p0.parquet`, `eval/bench.py` loads it). A = 0-199: tune
  here. C = 200-299 and 500-660: extra development clips. B = 300-499: report here, once per finished method.
- **LRS3 test, second file: sealed.** Do not download, open or score it. The benchmark agent alone runs finished methods on it.
- **New speakers.** `eval/cohort.py` (branch `r6/cohort` until it is merged) builds a group of speakers from public-domain and
  CC BY video published by its makers, so anything learned from it can be shipped.
- **MEAD** (CC BY-NC) was used for the earlier personal-training results. Do not download it: its authors' host is over quota,
  and fetching copies that others re-uploaded is a way around that.
- CREMA-D (`eval/adapt_cremad.py`) and Lombard Grid (CC BY 4.0, Zenodo 3736465) are also available.

## Measuring

- Choose settings on tuning data only. Report WER, the change, and a paired bootstrap 95% interval over sentences (and over
  speakers for personal training).
- State how many variants you tried. If you tried ten and one won, say ten.
- Check for leaks: the same sentence, speaker or talk in training and test; language models that have read the TED talks.
- Report time and memory as well. Read a sample of outputs yourself; look for fluent but wrong sentences.
- First reproduce the baseline on your machine. If it differs from the numbers above, say so before going on.

## Rules

- **Licences.** Nothing that is non-commercial, and nothing derived from it (weights, crops, transcripts), goes in this public
  repository or in the app. Record the licence of everything you download. No scraping of sites that forbid it.
- Do not get around quotas, access gates, CAPTCHAs or refusals. Retry a few times, then report it as blocked. That includes
  fetching the same files from somebody else's re-upload: download only from the authors, or from a copy they point to.
- Use only free public downloads and this machine. No paid services, no uploads of data, models or results anywhere except
  code, documents and number logs to your branch.
- No personal information in code, documents, commits or requests to other services.
- Keep the app working without your feature. A new option is off by default unless its gain is proven.
- Tests you write must run in seconds without downloaded data.

## Delivering

- Commit small and often to your own branch `r6/<name>`, and push it. Never push to `main`; open no pull request.
- Put scripts in `eval/r6_<name>_*.py`, numbers in `eval/r6_<name>_results.log` (`git add -f`), and the write-up in
  `docs/research/r6_<name>.md`: question, method, table, what it means, limits, how to reproduce.
- Leave `README.md` and `docs/research/plan.md` alone; propose text in your report. That avoids ten-way conflicts.
- Machines are temporary: anything not pushed is lost. Long jobs must save progress and be able to resume.
