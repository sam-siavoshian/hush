# Hush: type by silently mouthing words

Hush reads your lips through the webcam and types what you mouth into whatever app has focus. It runs
locally, it is free, and nothing leaves your computer. It is a rebuild of [Chaplin](https://github.com/amanvirparhar/chaplin).
It keeps the same lip-reading model (Auto-AVSR, trained on LRS3) but rewrites everything around it.

## Why Chaplin was inaccurate

The model was never the main problem. The camera pipeline fed it video that looks nothing like what it
was trained on. Measured on real video (CREMA-D: 180 clips, 15 speakers, 12 everyday sentences),
running the full camera-to-text path of each app:

| | Chaplin | Hush | Hush + spelling fix* |
|---|---|---|---|
| Word error rate | 41.5% | **9.4%** | **6.6%** |
| Sentences 100% correct | 24% | **77%** | **84%** |

\*The model writes "tomorrow" as "TO MORROW" because its training transcripts did. Hush joins it back
together, and that alone accounts for 13 of the remaining wrong sentences.

Same model, same weights. The bugs that were fixed:

1. **Wrong frame rate.** Chaplin records at 16 fps, but the model was trained on 25 fps, and Chaplin
   tells the model the video is 25 fps. Every mouth movement played 1.56x too fast.
   Hush timestamps every frame and resamples to exactly 25 fps.
2. **Tiny image.** Chaplin asks the camera for 213x160 pixels, so your mouth is about 14 pixels wide.
   The model expects about 45. Hush captures at 1280x720.
3. **JPEG quality 25 on every frame.** That destroys exactly the fine lip detail the model needs.
   Hush skips the JPEG step.
4. **Wrong face alignment.** The model was trained on crops aligned with 68 facial landmarks.
   Chaplin used 4 rough points from a face *detector*, rounded to whole pixels at 213x160. Hush uses
   MediaPipe's 478-point face mesh, mapped to the 68-point layout, and the exact alignment from training.
5. **Broken on fresh installs.** Current `mediapipe` removed `mp.solutions` and current `torchvision`
   removed `read_video`, so `pip install -r requirements.txt` gives a Chaplin that crashes.

## What Hush adds

- **Push-to-talk** (hold right Alt / Option) or **hands-free** (`--handsfree`): it starts and stops
  when your lips move, with an adaptive noise floor.
- **No temp video files.** Landmarks are tracked live while you mouth, so recognition starts the
  moment you stop.
- **Alternatives.** The top guesses appear under the preview. Press 1-3 to swap the last typed
  sentence for an alternative.
- **"Not sure" instead of wrong text.** Each result gets a confidence score (the model's average
  log-probability per word piece). When it is low, Hush shows the guess in orange instead of typing it:
  Enter types it, 1-3 picks an alternative, Esc drops it. On hard LRS3 sentences, the 10% of results this
  holds back had 70% of their words wrong; the rest had 23%. `--min-confidence -99` turns it off.
- **It learns from your corrections.** When you pick an alternative, or press `t` and type what you
  actually said, Hush saves that clip with the right text. The next `python -m hush.adapt` trains on it
  together with your calibration clips (`--no-learn` turns this off).
- **Long takes are split at pauses.** The model was trained on single sentences and garbles long,
  multi-sentence takes. A take over 6 seconds is cut in the middle of each pause, and every piece is read on
  its own. On 13-second takes of four sentences: 7.5% of words wrong read whole, 5.6% split.
- **Checks that tell you what went wrong** instead of typing garbage: face lost during the take, head turned
  away, face too dark, too far from the camera, take too short. Typing waits until you let go of the
  talk key, so Alt is never held while text is typed.
- **Personalization** (`--calibrate`, then `python -m hush.adapt`). The model learned from people
  speaking out loud on TED, and silent mouthing looks different: smaller movements and no voicing.
  You mouth prompted sentences (60 recommended, about 8 minutes; `r` redoes the last one, `s` skips a
  prompt), and Hush fine-tunes the visual front-end on your face. This is the biggest remaining lever
  for real silent use.
- **Optional language-model help** (`--rescorer`, `--ollama`). Off by default, because in our tests
  it did not reduce errors on independent sentences (see Evaluation).

### Personalization works

Tested on CREMA-D actors speaking with six different emotions, which is a shift in articulation style
much like silent mouthing. Hush adapted on 31 clips of 6 sentences and was tested on 6 *different*
sentences it never saw during adaptation (`eval/adapt_sweep.py`):

| Speaker | Word error rate before | After | Sentences 100% right before → after |
|---|---|---|---|
| Actor 1015 | 28.6% | **24.8%** | 33% → 42% |
| Actor 1085 | 9.0% | **6.7%** | 75% → 78% |
| Actor 1048 | 18.6% | **11.4%** | 50% → 58% |

That is 24% fewer errors on average, from about 4 minutes of CPU training. Accuracy on *other* people's
faces drops slightly (23.5% → 25.8%), as expected: the model becomes yours.

Things that sound like they should help but measurably did not (average over the 3 speakers, error on
the speaker / on other faces): a 3x higher learning rate (1 speaker: 31.9% / 33.8%, worse than no
adaptation), stronger augmentation (16.4% / 31.0%), picking the epoch count on held-out clips (16.4% /
27.6%), and an L2-SP pull toward the original weights (14.9% / 27.6%), versus 14.3% / 25.8% for the
default. They remain available as `hush.adapt` options.

## Install

```bash
git clone https://github.com/sam-siavoshian/hush && cd hush
./setup_hush.sh                      # downloads ~1.3 GB of models
uv run --python 3.12 --with-requirements requirements-hush.txt python -m hush.app
```

macOS: give your terminal **Camera** and **Accessibility** permission (Accessibility is needed for
typing and for the global hotkey). An Apple Silicon or NVIDIA GPU is used automatically and is much
faster than CPU.

## Use

```bash
python -m hush.app                  # hold Right-Alt/Option, mouth a sentence, release
python -m hush.app --handsfree      # no key; starts/stops when your lips move
python -m hush.app --calibrate      # mouth the sentence shown at the bottom, one per key-hold (r = redo, s = skip)
python -m hush.adapt                # fine-tune on your calibration clips + saved corrections (~5 min on a laptop CPU)
python -m hush.app --video clip.mp4 --no-preview --copy   # transcribe a recorded silent video (one take)
```

Keys in the preview window: `1`-`3` swap in an alternative, `Enter` / `Esc` accept or drop a "Not sure"
result, `t` teach (type the right sentence in the terminal), `space` start/stop without the hotkey,
`c` toggle copy-only mode, `q` quit.

Tips that matter a lot for accuracy:
- Face the camera, with your face lit from the front and about 40-70 cm away. The preview tells you
  when you are too far. Dim light costs accuracy (darkened test clips: 6.1% → 8.5% of words wrong),
  and brightening the image in software did not win it back, so add light rather than rely on Hush.
- Mouth clearly, with full lip movement, as if talking to someone across a room. Tiny mumbles
  are close to unreadable for any lip-reader.
- One sentence per key press. Very short clips (one or two words) are the hardest. Full sentences
  give the model context.

## Honest limits

- Lip-reading is ambiguous by nature. Many sounds look identical on the lips (p/b/m, f/v, t/d/n,
  k/g). Most remaining errors in the test above are look-alikes: "Don't forget *a jacket*" read as
  "Don't forget *to check it*", or "the surface is *slick*" read as "*thick*" or "*sticky*".
- On hard, open-vocabulary TED-talk sentences (LRS3), the model gets about 22-27% of words wrong
  in our test, which is in line with the best publicly released lip-reading models. No public lip-reader
  transcribes arbitrary complex sentences perfectly.
- The benchmarks above use people speaking aloud. Silent mouthing is harder; personalization is how
  you close that gap.

## Does an LLM "fix-up" step help?

Not measurably, on hard, independent sentences (LRS3, TED talks):

| Post-processing | Word error rate |
|---|---|
| Lip-reading model alone (top guess) | baseline |
| Re-rank top 10 guesses with Qwen2.5-1.5B | 27.2% → 28.3% (held-out half; worse) |
| qwen3:4b picks/merges from top 8 guesses | 30.2% → 29.7% (30 sentences; noise) |
| Best possible pick from top 10 (oracle) | 18-19% |

The right answer is often in the list (see the oracle row), but a general-purpose LLM can't tell which
one it is without knowing what you're talking about. That's why Hush shows the alternatives (keys 1-3)
and keeps LLM help optional. It may help more with `--ollama` when your previous sentences give it
context. Also note: Chaplin's correction call with the current `qwen3:4b` (a reasoning model) spent
600+ hidden reasoning tokens per sentence in our test, about 65 s on a 4-core CPU, before typing anything.

## Decoder settings

On 40 hard LRS3 sentences, averaging the encoder over the clip and its mirror image ("TTA") cuts
errors by about 6% at almost no cost, and a beam of 20 is as accurate as 40 but faster:

| Setting | Word error rate | CPU seconds / sentence |
|---|---|---|
| Beam 40 (Chaplin) | 28.8% | 2.75 |
| Beam 10 | 29.1% | 1.24 |
| **Beam 20 + mirror TTA (Hush default)** | **26.7%** | 1.87 |

On the CREMA-D clips the default is just as accurate as beam 40 (9.3% vs 9.4%) and 26% faster.

## Evaluation (reproducible)

`eval/` contains the benchmarks: `e2e_cremad.py` runs the full camera-to-text path on real video for
both pipelines; `bench.py`, `cache_nbest.py` and `rescore_eval.py` cover the LRS3 test set;
`adapt_sweep.py` compares personalization recipes; `edge_cases.py` measures dim light and long takes.
Unit tests for the edge-case logic: `python -m pytest tests`.
Results are appended to `eval/results.jsonl`.
