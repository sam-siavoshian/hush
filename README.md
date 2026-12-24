# Hush: type by silently mouthing words

Hush reads your lips through the webcam and types what you mouth into whatever app has focus. It runs
locally, it is free, and nothing leaves your computer. It is a rebuild of [Chaplin](https://github.com/amanvirparhar/chaplin).
It keeps the same lip-reading model (Auto-AVSR, trained on LRS3) but rewrites everything around it.

## Why Chaplin was inaccurate

The model was never the main problem. The camera pipeline fed it video that looks nothing like what it
was trained on. Measured on 180 clips of people *speaking aloud* (CREMA-D: 15 speakers, the same 12 everyday
sentences), through each app's camera-to-text path, Chaplin's as an emulation:

| | Chaplin (emulated) | Hush | Hush + spelling fix* |
|---|---|---|---|
| Word error rate | 41.5% | **9.4%** | **6.6%** |
| Sentences 100% correct | 24% | **77%** | **84%** |

\*The model writes "tomorrow" as "TO MORROW" because its training transcripts did. Hush joins it back
together, and that alone accounts for 13 of the remaining wrong sentences. (The word is in 1 of these 12 sentences,
where we also found the problem.)

**Read this table as a comparison of two camera paths, not as the accuracy you will get.** These are 12 short
sentences, said aloud. On varied sentences Hush gets far more words wrong: 22-24% on TED talks (LRS3), 41-59% on three
MEAD actors, and on **silent mouthing by one person 70%, against 35% when the same person said the same 100 sentences
aloud** (SoniSpeech, before any training on that person; `eval/sonispeech.py`). The emulation also shrank the picture a little more
than Chaplin does (160 pixels wide instead of 213), which costs Chaplin some accuracy here.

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

- **Fast.** Decoding a sentence went from 2.7 s to 0.9 s on a 4-core CPU with the same accuracy: the decoder
  no longer recomputes the video features for every guess at every step (exact, 2x), and the decoders and
  language model run in 8-bit (another 1.6x; 22.1% vs 22.3% of words wrong on 200 TED-talk sentences). Details
  under "Speed" below.
- **Software words.** `python -m hush.train --words dev` adds 89 words developers say all day (auth, prod,
  database, DB, push to prod, PR, staging, rollback ...) to your vocabulary, and `--packs dev` gives you 83
  training sentences full of them, so Hush learns how *your* lips form them. Words keep their written form
  when typed: DB, OAuth, PostgreSQL, API.
- **It learns while you use it.** Sentences Hush types confidently are kept as training clips (labelled
  with what it read; a correction replaces the label). The next training run uses them, checked against
  your labelled clips. On 3 speakers, training on its own guesses without any labels cut errors from 18.7%
  to 15.6% (correct labels: 14.3%). `--no-learn` turns it off.
- **Two lip-reading models vote on every word.** A second, independently trained Auto-AVSR model scores
  each candidate word together with the first, so a word wins only if both find it likely. On 400 TED-talk
  sentences: 24.7% → 23.1% of words wrong, at about 1.5x the decoding time (details below;
  `--single-model` for speed).
- **Trained further on webcams.** The published models learned from TED talks. Hush adds 2 MB of its own (`hush/webcam_base.pt`), trained on
  5.7 hours of FOSDEM conference talks held at webcams and of NASA films. People it had never seen, at a webcam: 58.2% → 49.5% of words wrong
  (26 people, 95% interval of the change -14.1 to -4.3) and 53.3% → 46.8% (25 people of other conferences, -9.9 to -3.7). Studio video
  stays as it was. It helps before you train Hush on your own face; after that no gain was left to see. Trained a second time from scratch, it gave the same gain. Details, limits and credits below.
- **An optional third lip reader, FLARE** (`--flare`, off by default, experimental). In two one-time tests on people it had
  never been tuned on, wrong words fell from 40.6% to 35.7% and from 51.9% to 46.5%. Not tested on silent mouthing or on a
  Mac. See "FLARE" below, also for its licence.
- **On a public benchmark, ahead of the published results we know of.** WildVSR is 2,854 clips from YouTube, 4.8 hours. Hush's two models and
  FLARE voting together get 31.7% of words wrong (32.2% by the strictest count); the best published result we found is 34.3%. `--three-models` runs
  these three in the app (slower, 7.5 GB of free memory); `--flare`, which leaves out Hush's second model, gets 33.3%. Method and scoring were fixed before any clip was read. It is a vote of three published models, not a better single one, and everybody
  in it speaks aloud (`docs/research/r6_wildvsr.md`).
- **Push-to-talk** (hold right Alt / Option) or **hands-free** (`--handsfree`): it starts and stops
  when your lips move, with an adaptive noise floor. On a small or distant face, landmark jitter could keep a take
  going into the next sentence; movement under 0.4 pixels a frame no longer counts. On 480x360 video with a 1.6 s
  rest between sentences, 128 -> 142 of 180 sentences got a take of their own (+7.8 points, 95% interval +3.9 to
  +11.7; held-out speakers 51 -> 59 of 84), with 5.7% -> 5.1% of words wrong (-1.7 to +0.3). Some speakers still
  run sentences together. Where the mouth is wider than 80 pixels (a face at a desk, 720p) the stop rule is the
  same as before; hands-free has not been measured on a webcam (`docs/research/boundaries.md`).
- **It doesn't clip your last word.** Lips start a sentence about 0.3 s before the first sound and finish about
  0.3 s after the last, and a clip cut right at the sound misreads 2-4 times as many words. Push-to-talk now keeps
  recording 0.23 s after you let go (`--post-roll`): with simulated key timing on held-out CREMA-D speakers,
  22.6% -> 10.2% of words wrong (if you release exactly on the last sound: 9.8% -> 5.4%), for 0.23 s more wait.
  Hands-free reads only 0.3 s past your last lip movement instead of the whole pause, so results come sooner at
  the same accuracy. Details: `docs/research/boundaries.md`.
- **No temp video files.** Landmarks are tracked live while you mouth, so recognition starts the
  moment you stop.
- **Alternatives.** The top guesses appear under the preview. Press 1-3 to swap the last typed
  sentence for an alternative.
- **"Not sure" instead of wrong text.** Each result gets a confidence score (the model's average
  log-probability per word piece). When it is low, Hush shows the guess in orange instead of typing it:
  Enter types it, 1-3 picks an alternative, Esc drops it. It waits for you: if you mouth the next sentence first,
  that one is typed and the unsure one stays on screen (a message says so) instead of vanishing. On hard LRS3 sentences, the 10% of results this
  holds back had 70% of their words wrong; the rest had 23% (with two models voting, 11% held back: 79% vs 17%). `--min-confidence -99` turns it off.
- **It learns from your corrections.** When you pick an alternative, or press `t` and type what you
  actually said, Hush saves that clip with the right text. The next training run uses it
  together with your training clips (`--no-learn` turns this off).
- **Your vocabulary** (`~/.hush/vocabulary.txt`, one word or phrase per line). Complex sentences often fail on
  names, jargon and rare words, which the model has to spell from several pieces. List yours and Hush
  favors them whenever your lips fit them. Words from your corrections are added automatically. On 200 hard
  sentences, listing the rare words lifted how many came out right from 69% to 78%, and a list of words that
  were never said did no harm (details below).
- **Long takes are split at pauses.** The model was trained on single sentences and garbles long,
  multi-sentence takes. A take over 6 seconds is cut at each pause, and every piece is read on
  its own. On 13-second takes of four sentences: 7.5% of words wrong read whole, 5.6% split.
- **A pause is not read as words.** The still video of a pause used to be given to the model too, and a rest of a
  few seconds inside a take could come out as an invented sentence ("What's going on."), which also turned the whole
  take into a "Not sure". Now only 0.32 s on each side of a pause is read. On takes of two sentences with 5 s of
  rest between them: 11.5% -> 6.5% of words wrong (95% interval of the change -9.0 to -1.9), 16 -> 5 of 90 takes
  held back as "Not sure", and 28% less reading time; with 3 s of rest 6.4% -> 5.3% (-2.8 to +0.2) and 9 -> 4.
  Takes of 6 s or less are read exactly as before. Details: `docs/research/boundaries.md`.
- **Checks that tell you what went wrong** instead of typing garbage: face lost during the take, head turned
  away, face too dark, too far from the camera, take too short. Typing waits until you let go of the
  talk key, so Alt is never held while text is typed.
- **Stays with your face during a sentence.** A round, shiny object or a poster can look like a larger face to the tracker, and
  Hush used to switch to it. If it still loses your mouth for a moment, training asks for the sentence again, and dictation types
  the text with a warning but never trains on that take. It cannot notice an object that it follows from the first moment
  to the last. Details: `docs/research/r6_face_jump.md`.
- **Training on your lips** (`python -m hush.train`). The model learned from people speaking out loud on
  TED, and your silent mouthing, lips and accent look different. Training mode shows a sentence, you mouth
  it, and it moves on by itself. Press `t` and Hush trains in the background, checks the result, and switches
  to it. We expect it to matter most for silent use, but the evidence so far is one person (87.8% → 47.8% of words
  wrong on about 19 clips kept aside); all larger tests used people speaking aloud. See "Training on your lips" below.
- **Context from what you just wrote** (`--context`, optional). A small language model (Qwen2.5-0.5B,
  ~1 GB, downloaded once) uses your last ~100 words to pick between the lip-reader's top 10 guesses.
  On TED talks with the true preceding text it cut word errors from 20.8% to 18.9%; with Hush's own output as the text the
  gain was 0.7 points and not certain (-2.2 to +0.8). It does nothing on
  your first sentence, and the gain mostly goes away if earlier mistakes stay uncorrected, so fix them
  (keys 1-3). See "Does an LLM fix-up step help?" below.
- **Your earlier text steers the reading itself** (`--context-search`, optional, new). The same small language model scores words
  while the sentence is being read, so a word that fits can survive although the lips alone ranked it low. If your earlier text does
  not fit the new sentence, it is left out. It runs only when the first reading is unsure, and stops after 3 s.
  On 461 TED clips words wrong fell from 23.6% to 18.2% with the true earlier text and to 21.2% with Hush's own (both simulated with
  four earlier sentences, no time limit); picking among 10 guesses (`--context`) gave 20.6% and 22.8%. For the first sentences of a
  text it is no better than picking. On 183 webcam clips of the open benchmark, also without the limit: 49.9% to 47.1% with the true text;
  with Hush's own the gain is not certain (-1.3, -2.9 to +0.3). Text from another talk did no harm in either test.
  Over several webcam sentences in a row, wrong earlier text is let through more often (34% of sentences instead of 23%); harm from that is
  neither shown nor ruled out (+0.7 points, -0.4 to +1.9; `docs/research/r6_fusion_sequence.md`).
  On webcams picking among 10 guesses gave no certain gain (-0.6, -1.9 to +0.6), and cost 2.1 points (0.7 to 3.6) when the text came from another talk.
  On our test machine these sentences took about 4 s in all, and the limit costs part of the gain. On clear video `--context` is the better choice there.
  Not timed on a Mac, not tried on silent mouthing. Details: `docs/research/r6_fusion.md`, `docs/research/r6_fusion_webcam.md`.

### Personalization works

Tested on CREMA-D actors speaking with six different emotions, which is a shift in articulation style
much like silent mouthing. Hush adapted on 31 clips of 6 sentences and was tested on 6 *different*
sentences it never saw during adaptation (`eval/adapt_sweep.py`):

| Speaker | Word error rate before | After | Sentences 100% right before → after |
|---|---|---|---|
| Actor 1015 | 28.6% | **24.8%** | 33% → 42% |
| Actor 1085 | 9.0% | **6.7%** | 75% → 78% |
| Actor 1048 | 18.6% | **11.4%** | 50% → 58% |

That is 24% fewer errors on average, from about 4 minutes of CPU training. (Only 3 speakers, and this recipe was the best of
13 tried on them, so the size is flattering. On 6 MEAD speakers with more varied sentences, 20 recorded clips gave
52.2% → 43.9%.) Accuracy on *other* people's
faces drops slightly (23.5% → 25.8%), as expected: the model becomes yours.

Things that sound like they should help but measurably did not (average over the 3 speakers, error on
the speaker / on other faces): a 3x higher learning rate (1 speaker: 31.9% / 33.8%, worse than no
adaptation), stronger augmentation (16.4% / 31.0%), picking the epoch count on held-out clips (16.4% /
27.6%), and an L2-SP pull toward the original weights (14.9% / 27.6%), versus 14.3% / 25.8% for the
default. They remain available as `hush.adapt` options. Two more, tested later on the same 3 speakers:
blending the personal weights back toward the original (halfway: 15.6%, three-quarters: 15.9%) and adapting
the first 3 conformer blocks as well (17.1%, with more forgetting on other faces). Neither beat the default.

How much calibration is enough (same test, average of the 3 speakers, 18.7% before adapting): 12 clips →
16.0%, 20 clips → 16.5%, 31 clips → **14.3%**. Training 8 passes instead of 5 on 31 clips: 15.7%. So record
at least 30 sentences; more data is the reliable lever, more training passes is not. 60 is recommended
because more data kept helping up to the most we could test.

With many clips (150 per speaker), does a different recipe win? CREMA-D has only 12 sentences, so this test
uses MEAD: 3 actors (M007, W040, M005) reading varied sentences in 8 emotions, front camera, cropped by Hush's
own pipeline at 1280x720, references transcribed by Whisper from the audio (`eval/mead_fetch.py`). Per actor:
trained on 150 clips (about 100 different sentences), tested on 50 clips of 50 *other* sentences, main model
alone (`eval/adapt_many.py`). Words wrong:

| Recipe (150 clips) | M007 | W040 | M005 | Average | Other faces | CPU training |
|---|---|---|---|---|---|---|
| Before training | 44.2% | 59.2% | 41.0% | 48.1% | 20.3% | - |
| Default (front-end + norms, 5 passes), 50 clips | 38.1% | 49.9% | 34.2% | 40.7% | 23.8% | 5 min |
| **Default, 150 clips** | 32.5% | 45.5% | 29.7% | **35.9%** | 27.4% | 13 min |
| 10 passes | 31.2% | 44.3% | 28.9% | 34.8% | 28.3% | 26 min |
| + first 3 conformer blocks | 33.6% | 46.9% | 28.4% | 36.3% | 27.0% | 15 min |
| + low-rank (LoRA, rank 8) adapters in all 12 encoder blocks | 34.0% | 43.2% | 30.6% | 35.9% | 26.3% | 14 min |

(CPU training: M005 on 4 free cores, one model; two models take twice as long.) With 50 test sentences per speaker,
differences under about 1.5 points are noise. 10 passes was a little better for all 3 speakers (1.1 points on
average, each under the noise level), takes twice as long and forgets a little more; the other two were better
for one speaker and worse for another. So the default stays at any number of clips. Training the whole model
was not tested: by our estimate it needs about 10 GB of memory, and it would make a 1 GB personal file per model.
Data is again what helps: 50 → 150 clips took the average from 40.7% to 35.9%.
Training makes the model worse on other people's faces ("Other faces": 20.3% → 27.4%). That is expected and
harmless as long as one person uses the trained model; the original stays untouched for anyone else.

**Without recording anything.** Can Hush learn from the sentences you mouth in normal use, with no true text,
labelled only with what it read? On 6 MEAD speakers with 150 such clips each, both models trained on their own
joint readings went from 48.1% to 45.8% of words wrong on sentences never trained on (-2.3 points, 95% interval
-4.3 to -0.5; no speaker worse). Twenty recorded sentences did better (42.3%, in a tenth of the training time),
and with 50 recorded sentences the unlabelled clips added nothing. So recording stays the main way; for people who
never record, `python -m hush.adapt` now trains on 60 or more kept clips of normal use, checking only that the
result has not collapsed (nothing without true text can tell a slightly worse model from a better one). Batch-norm
re-estimation, entropy minimisation, extra rounds and confidence filtering were also measured and did not beat
this. When recorded clips and kept clips of normal use are trained on together, each model now learns from the use
clips first and then from the recorded clips alone: with 20 recorded sentences and 130 use clips this read 40.6%
against 42.8% for one mixed run (-2.2 points, 95% interval -4.1 to -0.5, 6 speakers, none worse), and the mixed
run was no better than the 20 recorded sentences alone (42.3%). Details: `docs/research/label_free_personalization.md`.

**Augmenting a handful of recorded clips.** Can 10-20 recorded clips be stretched by cutting them at word
boundaries (found with the model's own CTC output) and splicing the words into new sentences? Same 6 MEAD
speakers. With 20 clips: no (-0.5 points, 95% interval -2.3 to +1.4, main model alone, twice the training
time). With 10 clips: perhaps about 2 points, not settled (both models, the app's decoding: 44.8% -> 42.7%, -2.1, interval
-3.9 to -0.1 on six speakers; -1.5, interval -4.2 to +1.1 on the three speakers held back as the test, which
was the bar), so training is unchanged; recording 10 more clips is worth 2.5 points and is certain. A
speaking-rate change of 0.9-1.1x was not a clear gain either (-1.0, interval -2.9 to +0.9), and brightness,
crop shift and time masking were already in the recipe. Details: `docs/research/augmentation.md`.

## Install

```bash
git clone https://github.com/sam-siavoshian/hush && cd hush
./setup_hush.sh                      # downloads ~2.3 GB of models (HUSH_SINGLE=1 ./setup_hush.sh: 1.3 GB, one model)
uv run --python 3.12 --with-requirements requirements-hush.txt python -m hush.app
```

macOS: give your terminal **Camera** and **Accessibility** permission (Accessibility is needed for
typing and for the global hotkey). An Apple Silicon or NVIDIA GPU is used automatically and is much
faster than CPU.

## The app

```bash
uv run --python 3.12 --with-requirements requirements-hush.txt python -m hush.ui
```

One command opens Hush's window at once; the lip-reading model loads behind it (about 20 s on a CPU). It works
like a dictation app: stay in the app you're writing in, hold Right Option (Right Alt on Windows and Linux),
mouth a sentence, let go. Hush types it at your cursor. Esc stops a sentence without typing it.

- **The bar.** A small capsule at the foot of the screen, over every app. It moves with your lips while Hush
  listens, spins while it reads, and says what went wrong if something did ("Can't see your face"). It never
  takes focus, so your cursor stays where it was. A press starts or stops, like the talk key.
- **Home.** Your camera, so you can check that Hush sees your lips, and everything Hush typed, newest first.
  Copy any sentence. If Hush got one wrong, press one of its other guesses, or Fix and write what you said:
  Hush copies the right sentence for you to paste over the old one, and learns from it (the clip is saved as
  training data, rare words go into your dictionary). Sentences Hush wasn't sure about are typed anyway and
  marked "Not sure", with its other guesses beside them.
- **Fix one word.** The last sentence is shown word by word, with the words Hush doubts underlined. Press a
  word to see its other guesses and pick one, or choose "Type the word". With the keyboard: `Tab` goes to the
  next underlined word, the arrow keys to any word, `Enter` opens its guesses. Hush copies the fixed sentence for you to
  paste over the old one, like Fix does: from its own window it cannot tell which app you go back to, and
  backspaces sent to the wrong one would delete text there. The fix is saved as training data like any other,
  unless learning is off. Same word guesses as `Tab` / `x` / `e` in the preview window (below).
- **Dictionary.** Names, jargon and short forms you use (auth, prod, DB, Kubernetes): Hush favors them when
  your lips fit them. "Add from your writing" takes pasted emails or notes, adds the rare words you repeat
  and puts your sentences first in Training. Same file as before: `~/.hush/vocabulary.txt`.
- **Training.** The sentence to mouth, your camera, how Hush read the last one, progress toward 30
  sentences, Train now, and the before and after on sentences it never trained on.
- **Settings.** Hands-free (start when your lips move), copy instead of typing, and whether Hush learns from
  what you type. Everything else stays a command-line option: `python -m hush.ui --camera 1 --single-model`
  takes the same options as `python -m hush.app`.

While Hush's own window is in front, a sentence would be typed into Hush itself, so it is copied instead.
The window and the bar are a local page served on 127.0.0.1 only, shown in a native window by pywebview;
without it (or with `--browser`), the window opens in Chrome or Edge as an app window, or in your browser,
and there is no bar. The history is kept in `~/.hush/ui_history.json` (the last 200 sentences, text only).
The OpenCV window (`python -m hush.app`) still works as before.

The window is built with React and the @sam/design-system kit. The built files are committed in
`hush/ui/static`, so running Hush never needs Node. To change the window, edit `ui/src` and rebuild:

```bash
git clone https://github.com/sam-siavoshian/sam-designsystem ../sam-designsystem   # the kit isn't on npm yet
cd ui && npm install && npm run build && npm run check      # check: no hand-rolled colours or controls
```

## Training on your lips

```bash
python -m hush.train                      # record: mouth the sentence shown, hands-free; press t to train
python -m hush.train --import notes.txt   # add sentences from your own writing (emails, messages, notes)
python -m hush.train --packs complex      # only some packs: starter, everyday, work, questions, tech,
                                          #   complex, common_words, harvard
python -m hush.train --status             # clips, words covered, last before/after result
python -m hush.train --fit                # train without opening the camera
python -m hush.train --hold               # hold the talk key for each sentence instead of hands-free
```

How a session goes:
1. A sentence appears at the bottom of the window. Mouth it at a natural pace. Recording starts when your
   lips move and stops when you pause; the clip is saved and the next sentence appears. You can pause at
   commas: it waits 1.3 seconds before deciding you are done. If you start the next sentence within 0.8 s of
   that, it is still recorded from its first movement (it used to be skipped without a word).
2. After each clip you see how the *current* model read it. The ones it gets wrong teach it the most.
   Clips that are far too short or too long for the sentence are rejected with a hint. `r` redoes the last
   one, `s` skips a sentence for good, `space` pauses.
3. At 30, 60, 100, 200... clips Hush suggests training. Press `t`. Training runs in the background, with
   time left shown. On a Mac with Apple Silicon it uses the GPU (falling back to CPU if that fails), and
   your new model is active as soon as it finishes. On our 4-core test CPU, 120 clips took about 3 minutes per
   pass, so about 15 minutes for the default 5 passes. With two models, both are trained (one after the
   other), so it takes twice as long; that is what keeps them voting well (see "Two models voting").

What it trains on:
- **1,357 prompts** in 8 packs: the 720 Harvard sentences (phonetically balanced, so every English sound
  shows up in natural proportions), everyday messages, work, questions, tech and science, 100 long complex
  sentences, and sentences written to cover common words. Together they use 3,073 different words,
  including 81% of the 1,000 most common English words.
- **Your own sentences first.** `--import FILE` splits your own writing into sentences of 4-22 words
  (links, code and very short lines are dropped). Training on what you actually say teaches both your lips
  and your vocabulary. Rare words you use repeatedly (names, jargon) also go into your vocabulary list,
  at most 100 per import.
- **The next prompt is chosen to teach the most.** Prompts you recorded or skipped never come back. Among
  the rest, Hush picks sentences with the most words you have not mouthed yet, alternating long and short
  ones. In a simulation, 200 prompts covered 1,133 different words.
- **Your corrections.** Every alternative you pick and every `t` teach in normal use is a training clip too.

The safety net: about 1 clip in 10 is set aside for good and never trained on. Every run reports how many
words the original model, your current model and the new model get wrong on those clips. The new model is
installed only if it is at least as good as both, so more training can't silently make Hush worse.
`--fit --force` overrides this. The check starts once 6 clips are set aside, at around 60-80 clips.

How much to record: it depends on how well Hush reads you at the start. On four people recorded by webcam, 20
spoken sentences cut wrong words from 57% to 39% on average, but only from 13% to 12% for the one it already read
well. Those 20 clips are about 2 minutes of speech. Training on all their clips (58 to 130, 6 to 13 minutes) brought the
average to 35%. Training and test came from the same recording
(`docs/research/r6_objective.md`, `docs/research/r6_cohort.md`), and three of the four were read very badly at first: for a typical person expect less.
On 15 other people at webcams, 20 clips took 7.2 points off the 42.4% of wrong words when tested on the same day (95% interval 5.0 to 10.0) and 4.2 when
tested a year later (1.9 to 7.3). Ten old clips and ten new ones did better than 20 old ones (2.2 points, 1.1 to 3.1), so when your place, light or camera
changes, record about ten more and train again (`docs/research/r6_days.md`). On nine people filmed with good cameras and tested on other
days, 20 clips gave no certain gain, and 93 to 169 clips took wrong words from 14.6% to 12.2%. In our test on clear video (below), 12-20 clips barely helped, and 31 clips cut
errors by 24%. More clips helped more than any training setting we tried (`docs/research/r6_subspace.md`), so aim for 100+ over a few short sessions, in the place and light where you
will use Hush.

### Voice training (optional, opt-in)

`python -m hush.train --voice` collects training clips while you talk **aloud**: say anything, one sentence at a
time, with a short pause between sentences. A speech recognizer on your computer (Whisper base.en, 290 MB,
downloaded once) writes down what you said, so each sentence becomes a labelled lip clip with nothing to read or
type. The window shows the text it heard; press `r` to drop the last clip if it is wrong, `t` to train.

What it keeps and what it does not:

- **Off unless you turn it on.** The first run explains this and asks you to type `yes`.
- **Everything stays on your computer.** Nothing is sent anywhere.
- **No sound is stored.** The microphone is held in memory for at most two minutes, the words are written down,
  and the sound is dropped. It is never written to disk.
- **Only mouth crops and the text are kept**, in `~/.hush/voice`, the same as other training clips.
- `--voice --list` shows the clips and their text, `--voice --drop NAME` deletes one, `--voice --forget` deletes
  all of them and turns voice training off again.

It needs two optional packages, `pip install sounddevice transformers` (and the PortAudio library for the
microphone: `brew install portaudio`). `--voice --video FILE` reads a video of yourself talking instead of the
camera and microphone.

Training then runs in two steps: the voice clips first, your recorded silent sentences last, so the silent ones
have the final word. With 60+ recorded sentences the usual before/after check on silent clips decides whether the
result is installed; with fewer, the check uses voice clips that were set aside, which shows that your voiced
speech is read better and cannot show the effect on silent mouthing.

What is measured (`docs/research/voice_labels.md`, six MEAD speakers, voiced test clips): with both models voting, no training 52.2% words
wrong, today's 20 recorded sentences 43.9%, 150 voiced sentences (about 10 minutes of talking) followed by the same
20 recorded ones 39.3%: 4.6 points better than the 20 alone [1.5 to 7.6], on three of three test speakers. (MEAD
actors read from one script, so some test sentences were also said in training; leaving out every voiced clip
that says a test sentence gives the same: 4.3 points better [1.1 to 7.6].) The
recognizer got 13 to 30% of the words wrong on that data and it still worked; true text would have been worth
about 3 points more. It takes volume: 50 voiced sentences were only as good as 20 recorded ones, so aim for
150 or more. Training both models on 150 + 20 clips took about 35 minutes on 4 CPU cores.

Not measured: silent mouthing. The test clips are voiced like the training clips, so this is the "your face, your
camera" half of personalization; whether voiced practice carries over to silent mouthing is the open question it
is built to answer. The microphone path has also not been run on a real microphone yet.

What we know about that so far (`docs/research/r6_silent.md`; ten people whispering in Mandarin, a small reader on Hush's encoder, so
only a stand-in): clip for clip, voiceless clips are worth more than voiced ones. Voiced clips helped on top of 20 voiceless ones (-2.4
points) and added nothing on top of 60. So record silent sentences first, at least 20 and better 60; voice clips fill in until then.

**Where do your own errors come from?** `python -m hush.train --study causes` records 16 sentences four ways: aloud, silently, silently at
talking pace, silently with big clear lips (about 9 minutes by estimate; can be stopped early). `python -m hush.study` then says how much is
lost to face and camera, to silence, to pace and to the size of the movements, and what to do. The clips stay on your computer and are never
trained on. Nobody has recorded it yet.

## Use

```bash
python -m hush.app                  # hold Right-Alt/Option, mouth a sentence, release
python -m hush.app --handsfree      # no key; starts/stops when your lips move
python -m hush.app --single-model   # one model instead of two: faster, slightly less accurate
python -m hush.app --context        # use your last ~100 words to pick between guesses (needs: uv run ... --with transformers)
python -m hush.app --context-search # the same, but they steer the reading itself: fewer errors after the first few sentences, 1 to 3 s slower where the first reading is unsure
python -m hush.app --cursor-context # the same, with the real text before your cursor as the context (macOS; see below)
python -m hush.app --three-models   # experimental: both Hush models and FLARE; fewest words wrong, slower, 7.5 GB of free memory
python -m hush.app --flare          # experimental: a third lip reader votes along; downloads 1.7 GB the first time (see "FLARE" below)
python -m hush.train --words dev    # favor software words: auth, prod, database, DB, push to prod ...
python -m hush.train --words "Acme, Jira"   # or your own (written forms kept)
python -m hush.train                # training mode: mouth the sentence on screen; t = train now (see below)
python -m hush.app --video clip.mp4 --no-preview --copy   # transcribe a recorded silent video (one take)
echo "Kubernetes" >> ~/.hush/vocabulary.txt   # names / jargon you use (also learned from corrections)
```

Keys in the preview window: `1`-`3` swap in an alternative, `Enter` / `Esc` accept or drop a "Not sure"
result (it stays until you do; typed after a newer sentence, it lands after that sentence), `t` teach (type the right sentence in the terminal), `space` start/stop without the hotkey,
`c` toggle copy-only mode, `q` quit.
To fix one word: `Tab` selects the next word Hush doubts (underlined in orange), `,` and `.` select the word
to the left or right, `x` swaps it for the next other guess, `e` lets you type it (Enter keeps it, Esc cancels).
Only the text from that word on is retyped, and the fixed sentence is saved as training data, like `1`-`3` and `t`.
After a fix, Hush reads the rest of the sentence again, now knowing the words up to it, and offers new guesses for the
words after it, usually within a second or so. It never changes those words by itself. Measured with a simulated user on
200 LRS3 sentences the settings were not chosen on: 13% fewer key presses to put the sentences right (95% interval 6 to 22;
`docs/research/r6_lattice.md`). `--no-reread` turns it off.

**Say it again** (`--repeats`, off by default, new): when you mouth the last sentence again within a minute, Hush notices, keeps
the reading it is surer of and offers the other one as the first alternative. On six MEAD actors (300 sentences, never trained
on): 51.7% -> 48.2% of words wrong (-3.5, 95% interval -6.2 to -0.7), and 76.4% -> 70.1% where Hush was unsure the first time.
Typed text is replaced only if Hush can see that it still stands right before the cursor (macOS; it reads the text before the
cursor for that, and keeps nothing). That part has not been tried on a real Mac yet; where it cannot see the text, it only
offers. On the same actors it noticed 220 of 300 repeats and took a different sentence for a repeat in 1 of 900 cases. Details:
`docs/research/r6_retake.md`.

Tips that matter a lot for accuracy:
- Face the camera, with your face lit from the front and about 40-70 cm away. The preview tells you
  when you are too far. Dim light costs accuracy (darkened test clips: 6.1% → 8.5% of words wrong),
  and brightening the image in software did not win it back, so add light rather than rely on Hush.
  In a second test with imitated camera noise, the same 24 speakers went from 14% in studio light to 19% in a lit office, 22% in an
  evening room, 26% in a dim room and 32% with only the screen for light (the light levels are estimates; `docs/research/r6_webcam.md`).
- 30 frames a second is enough; 60 brings nothing (+0.4 points of words wrong, -0.2 to +1.0, 59 speakers). What hurts is a picture
  that freezes (0.2 s once a second: +8.8 points) or a slow camera (15 frames a second: +3.0, 10: +15.5). Hush warns you then: add
  light, and close other programs that use the camera or the processor. Details: `docs/research/r6_frames.md`.
- Mouth clearly, with full lip movement, as if talking to someone across a room. Tiny mumbles
  are close to unreadable for any lip-reader.
- One sentence per key press. Very short clips (one or two words) are the hardest. Full sentences
  give the model context.

### FLARE, the optional third lip reader

`python -m hush.app --flare` (or `python -m hush.ui --flare`) adds a third lip reader. It is experimental and off by default. FLARE (Zhang et al., 2026) was trained separately from Hush's models. With this
option it reads the same mouth crops beside Hush's main model, in place of the second model: each side proposes 10 sentences, and the one both find most likely is
typed. In two tests that were opened only once, words wrong fell from 40.6% to 35.7% (41 people of the open benchmark; 95% interval of the change -8.6 to -1.7) and from
51.9% to 46.5% (26 people at webcams of other conferences; -10.0 to -0.9). Not everybody gains: 18 of these 67 people were read worse. All of them spoke
aloud; **silent mouthing has not been tested.** On our 4-core test machine the text came 0.2 to 0.3 s later. Not tried on a Mac.

*The first start* downloads 1.7 GB from the authors' page and keeps 0.8 GB. Nothing you record leaves your computer, and Hush keeps no new kind of recording.

*If you train Hush on your lips*, FLARE must learn them too (`python -m hush.train --fit --flare`). On eight webcam speakers never used for tuning, 20 clips
each, words wrong were 34.8% with a trained Hush and 29.7% with FLARE trained as well (95% interval of the change -7.1 to -3.0), better for all eight; training and test clips came from the
same recording, so expect less on another day. Beside a trained Hush, an untrained FLARE made webcam
speakers worse on average, so then it stays out, and Hush says so. Its training needs 6 GB of free memory; the whole training process used 11 GB at its peak. By these
numbers a Mac with 8 GB cannot do that; with 16 GB, close other programs first.

*All three models* (`--three-models`, also experimental and off by default; it includes `--flare`). Hush's second model stays beside FLARE. On four webcam speakers, 20 clips
of training each, words wrong were 29.3% with all three trained, 31.4% with the main model and FLARE, and 34.7% with both Hush models. That is little evidence: four people, one
recording each, all speaking aloud, not on a Mac. Without training, on the public WildVSR benchmark (2,854 clips, also aloud), it was 31.7%, 33.3% and 34.1%. On our 4-core
test machine the text came 0.8 s after a sentence of 3 seconds, 1.3 s after 5 and 2.9 s after 10 (up to 3.7); with both Hush models 0.5, 0.9 and 1.8 s. To use it:

    python -m hush.train --fit --three-models     # trains all three and checks them on clips it set aside
    python -m hush.app --three-models

Quit Hush before you train: training needs 10 GB of free memory and stops before it starts if there is less. Reading needs 7.5 GB of free memory; with less, Hush leaves the second model
out and says so. Your personal model decides who reads: a model that was not trained on you never reads beside ones that were. After training, all three are kept unless another version reads you
better by 3 points or more on the set-aside clips, because so few clips can mislead; Hush prints all the numbers.

*Trained with `--flare` from the app window, in a version of Hush from before 24 December 2026?* Then please train again: there FLARE was compared with only one of Hush's two models, so it could be kept although both
together read you better. Training in the terminal (`python -m hush.train --fit --flare`) was not affected, nor was anybody who did not use `--flare`.

*The licence is not clear-cut.* The authors publish the weights under the MIT licence, which allows any use. But part of the video they trained on was given out for
non-commercial research only, and nobody has settled what that means for the weights. They are not part of Hush: your computer
fetches them only if you use the option. We cannot tell you whether your use is allowed; before you build a product on it, get legal advice. Details: `docs/research/r6_flare.md`.

## Honest limits

- Lip-reading is ambiguous by nature. Many sounds look identical on the lips (p/b/m, f/v, t/d/n,
  k/g). Most remaining errors in the test above are look-alikes: "Don't forget *a jacket*" read as
  "Don't forget *to check it*", or "the surface is *slick*" read as "*thick*" or "*sticky*".
- On open-vocabulary TED-talk sentences (LRS3), one model gets about 24% of words wrong
  in our tests (600 sentences, 22-32% depending on the batch), and two voting about 23%. Published research
  systems report 12.8% (closed) to 19.1% (the model Hush runs) on the whole LRS3 test set of 1,321 clips. Hush was
  only scored on parts of the first 661, so its numbers cannot be set beside those.
- Our LRS3 numbers are flattering in two ways. Clips 300-499 served as the test in many of the comparisons below, so
  wins of 1-2 points there are partly luck. And the language model inside the search was trained on other
  collections of TED talks, which may include some of these.
  No lip-reader transcribes arbitrary complex sentences perfectly. What measurably helps on top:
  personalization and your vocabulary for names and jargon.
- The benchmarks here use people speaking aloud. Silent mouthing is much harder: in the only direct comparison we have (one person,
  100 sentences both ways) it doubled the words wrong, from 35% to 70%. Whether training on your own lips closes
  that gap is what we are measuring now (`eval/sonispeech_train.py`).

### Hush's own webcam training

Everybody starts from it, and training on your own face starts from it too. What to know:

- **Who does not gain:** mouths that are small in the picture (40 to 60 pixels wide) were read no better, perhaps slightly worse (+1.5 points of words wrong,
  0.2 to 3.3; one of ten groups we looked at). So sit close enough.
- **Not tested:** silent mouthing, phones, and FLARE voting together with it.
- **Its gain is for people who have not trained Hush on themselves.** After 20 clips of personal training no gain was left to see: 34.4% → 34.3% of
  words wrong (four people, 95% interval of the change -1.7 to +1.3; `docs/research/r6_webstart.md`).
- **If you trained Hush before this came,** your personal model reads exactly as it did, and there is no need to train again because of it.
- `HUSH_BASE_ADAPTER=off` in front of the command turns it off.
- **Credits.** Trained on talks from FOSDEM 2021 and 2022 (© their speakers and FOSDEM, CC BY 2.0 BE) and on films from the NASA Image and Video
  Library (courtesy of NASA; NASA does not endorse Hush). No video, sound or text of them is in this repository, only numbers computed from them.
  Every talk, speaker and film: [docs/research/r6_opentrain_credits.md](docs/research/r6_opentrain_credits.md).
  How it was made and measured: [docs/research/r6_opentrain.md](docs/research/r6_opentrain.md).

### Licences: what the models allow

Hush's own code is MIT, but the lip-reading models it downloads are not part of it, and their terms are unclear (checked
on 2026-12-23; not legal advice):

- **First model** (LRS3_V_WER19.1) and its language model come from the authors of
  [Visual_Speech_Recognition_for_Multiple_Languages](https://github.com/mpc001/Visual_Speech_Recognition_for_Multiple_Languages#license).
  That page says its code "can only be used for comparative or benchmarking purposes" and only "for non-commercial
  purposes". It does not name the model files.
- **Second model** comes from the authors of [auto_avsr](https://github.com/mpc001/auto_avsr#license). Their code is
  Apache 2.0; the models "may have their own licenses or terms and conditions derived from the dataset used for training".
- **Hush's own webcam training** (`hush/webcam_base.pt`) changes a few layers of these two models. It is of no use without them and does not
  change their terms. FOSDEM's pages say CC BY 2.0 BE where you can see it and CC BY-SA 2.0 BE in a hidden field; we follow the visible one.
- Hush downloads all three files from copies on Hugging Face whose pages name no licence.
- **FLARE** (only if you use `--flare`) comes from its authors' own page, labelled MIT. Part of the video it was trained on was for
  non-commercial research only.

So treat Hush as something for personal, non-commercial use. Ask the models' authors before you sell it or build it into a product.

## Does an LLM "fix-up" step help?

Not measurably, on independent sentences (LRS3, TED talks):

| Post-processing | Word error rate |
|---|---|
| Lip-reading model alone (top guess) | baseline |
| Re-rank top 10 guesses with Qwen2.5-1.5B | 24.5% → 24.9% (400 sentences, weights tuned on the other half) |
| Re-rank top 10 guesses with Qwen2.5-3B | 24.5% → 25.0% (same) |
| Re-weight the model's own CTC / LM / length scores | 24.5% → 25.4% (same) |
| qwen3:4b picks/merges from top 8 guesses | 30.2% → 29.7% (30 sentences; noise) |
| Best possible pick from top 10 (oracle) | 18-19% |

The right answer is often in the list (see the oracle row), but a general-purpose LLM can't tell which
one it is without knowing what you're talking about.

**With context it does help.** We recovered the real text spoken just before each LRS3 test clip (624 of
661 clips, from public TED transcripts) and re-ranked the production setup's top 10 (two models, beam 20)
with Qwen2.5-0.5B, scoring `hush score + 0.7 * logP(guess | last 100 words) - 0.5 * logP(guess)`.
The second term rewards what the context adds rather than plain fluency. Weights were tuned on one half of
the talks and tested on the other, both ways (`eval/context_rescore.py`, full tables in
`eval/context_rescore.log`):

| Re-ranking the top 10 (387 sentences, 113 talks) | Word error rate |
|---|---|
| Top guess, no re-ranking | 20.8% |
| LLM, no context | 21.6% (worse) |
| LLM, last 100 words, plain score | 19.5% |
| LLM, last 100 words, two weights (`--context`) | **18.9%** (95% CI of the change: -3.0 to -0.9 points; 70 sentences better, 33 worse) |
| Same, with 25% of the context words wrong | between +0.1 and -1.2 points: not a reliable gain |
| Best possible pick from top 10 (oracle) | 13.4% |

So `--context` only re-ranks when there is context, and it uses the text as you accepted or corrected
it. Caveats: TED talks stay on one topic more than chat or email do, and the LLM may have seen these
public transcripts in training, so real dictation may gain less. A bigger LLM (1.5B) or the top 50
guesses each gave about 0.5-1 point more, at 3-5x the cost. Swapping in look-alike words (p/b/m and so
on) did not help: 98% of the errors are whole-phrase rewrites, not single look-alike words.

**Whose text is the context?** (`--cursor-context`, optional, macOS.) The numbers above gave the re-ranker
the true text. In the app it gets the sentences Hush typed, mistakes included unless you fixed them with
Hush's keys. On LRS3 clips 300-499 (`eval/cursorctx_*.py`, `docs/research/cursor_context.md`):

| Context for the re-ranker (200 sentences) | Word error rate | Change (95% interval) |
|---|---|---|
| None | 22.1% | |
| True text | 19.6% | -2.6 (-4.1 to -1.1) |
| Hush's own output, simulated from real Hush errors | 21.4% | -0.7 (-2.2 to +0.8) |
| The same, with the words Hush flagged put right | 20.5% | -1.7 (-3.3 to +0.1) |
| Text from another talk (history left from another document) | 24.5% | **+2.4 worse** (+0.8 to +4.1) |

True text beats own output by 1.8 points (interval 0.7 to 3.1); 261 other clips give the same picture. So
`--cursor-context` reads up to 1000 characters before the cursor in the app you are typing into, through the
macOS Accessibility permission Hush already has for typing. That text includes what you typed or fixed by
hand and what was already in the document, and it is the right document. Password fields are never read, the
text is not saved or logged, it is read only when a sentence has been mouthed and right after Hush types it,
and when it cannot be read
(other systems, some browser-based apps) Hush uses its own history as before. Two caveats: Hush's output for
the earlier sentences was simulated, because LRS3 has no video of them, and this option was written on
Linux and has not been run on a Mac yet. In a terminal it reads the scrollback, which can hold command output
(it stays in memory and goes only to the local re-ranker). Mistakes you leave in the document still mislead it, so fix what
Hush underlines.

And because text from another document is worse than none, plain `--context` now uses only the sentences Hush
typed into the app you are typing into now (macOS), and only back to the last pause of over 10 minutes.
`--ollama` is still available for a local chat model. Also note: Chaplin's correction call with the current `qwen3:4b` (a reasoning model) spent
600+ hidden reasoning tokens per sentence in our test, about 65 s on a 4-core CPU, before typing anything.

### A language model of your own text in the decoder: not shipped

We tried the cheaper cousin of `--context`: counts of word sequences from your own text, mixed into the
decoder's language model at every step, so that it changes which guesses are found at all
(`hush/plm.py`, `docs/research/personal_lm.md`). Same LRS3 setup, two models voting, settings tuned on
other clips:

| Personal text (test clips 300-499) | Word error rate | Change (95% CI) |
|---|---|---|
| none | 22.1% | |
| last 300 words of the talk | 21.5% | -0.7 (-2.0 to +0.6) |
| the same with 25% of words wrong | 21.8% | -0.3 (-1.5 to +0.8) |
| the whole rest of the talk (optimistic) | 21.0% | -1.1 (-2.4 to +0.1); on 461 test clips: **-1.5 (-2.4 to -0.6)** |
| text of an unrelated talk | 23.1% | +1.0 (0.0 to +2.1); on 461 test clips: **+0.9 (+0.1 to +1.7)** |
| rest of the talk inside 50,000 words of other talks | 22.1% | -0.1 (-1.3 to +1.3) |
| `--context` alone, for comparison | 19.6% | -2.6 (-4.1 to -1.1) |

Text on exactly the subject being dictated helps, and more inside the search than as re-ranking. But
unrelated text makes Hush worse by almost as much, with fluent wrong phrases, and a big mixed folder does
nothing. Recent text alone was not a reliable gain. So this is not an option in the app; `--context` uses the
same text better. Scripts: `eval/plm_*.py`, numbers: `eval/plm_results.log`.

## Decoder settings

Measured on 200 fresh hard LRS3 sentences (clips 300-499, `eval/decode_sweep2.py`), beam 20:

| Setting | Word error rate |
|---|---|
| **CTC 0.1, LM 0.3, no length bonus** (the default with one model) | **24.3%** |
| + mirror-image averaging (`--tta`) | 24.8% |
| LM weight 0.5 / 0.15 | 24.9% / 25.6% |
| CTC weight 0.3 | 25.0% |
| Length bonus 1.0 | 25.0% |
| Shifted-crop averaging (100 other clips) | no gain |

These are one model's numbers. With two models voting, the default, the language model counts half as much (LM 0.15), because
a strong one writes fluent words that were not said when the lips are hard to see. Measured on clips that had no part in
choosing 0.15: conference talks recorded on webcams 61.2% -> 57.8% of words wrong, studio video 9.7% -> 9.7%, together
-2.2 points (95% interval -3.6 to -0.8); TED talks 22.3% -> 21.9%, not a proven difference. Details:
`docs/research/r6_lm_weight.md`.

Mirror averaging looked helpful on a first 40 clips (29.1% → 26.7%) but not on 300 more, so it is now off.
On the CREMA-D clips beam 20 matches beam 40 (9.35% both) at 1.5 s instead of 2.2 s per sentence.

## Two models voting

Hush loads a second lip-reading model (Auto-AVSR's model trained on 3,291 hours of LRS2, LRS3, VoxCeleb2 and
AVSpeech; same architecture and word pieces, separately trained). During the beam search, each candidate
word piece gets the average of both models' decoder and CTC scores, plus the language model as before.
Measured on hard LRS3 sentences, beam 20 (`eval/ensemble_eval.py`):

| | Clips 300-499 | Clips 0-199 | Seconds per sentence (4-core CPU) |
|---|---|---|---|
| Main model alone | 24.3% | 25.1% | 1.8-2.1 |
| Second model alone | 24.9% | - | 1.7 |
| **Both voting (default)** | **22.3%** | **23.9%** | 2.7-3.4 |

The gain held on both halves, unlike the mirror-image trick above. With personalization (same 3 CREMA-D speakers
and split as "Personalization works", `eval/adapt_ensemble.py`), it matters that *both* models are trained:

| Average of 3 speakers | Before training | After training |
|---|---|---|
| Main model alone | 18.7% | 14.3% |
| Both voting, only the main model trained | 17.2% | 15.1% |
| **Both voting, both trained (default)** | 17.2% | **14.0%** |

So training mode trains both. A personal model made before this (main model only) still loads, and Hush then
uses the main model alone until you train again (`python -m hush.train --fit`).

`setup_hush.sh` downloads the second model (1 GB) from a Hugging Face mirror and checks its md5 sum
(the file we verified, whose sum starts with the 49f77 prefix the Auto-AVSR authors list); without it, Hush
runs with one model. Like the main model, it comes from the Auto-AVSR project and is subject to the terms of the datasets it was trained on.

### Picking by consensus instead of top score: no gain

The beam search ends with about 70 guesses per sentence, and the right one is often among them. We tried
choosing the guess that agrees most with the others, weighted by probability (minimum-Bayes-risk decoding), and
voting word by word across each model's own list (ROVER). Settings were tuned on clips 0-199 and tested once on
clips 300-499 (200 sentences, 1,478 words; `eval/mbr_eval.py`, full tables in `eval/mbr_results.log`):

| Choice of answer | Word error rate | Change (95% interval) | Sentences better / worse | Extra reading time |
|---|---|---|---|---|
| **Top of the two-model list (default)** | **22.1%** | | | |
| Consensus (MBR) over that list | 22.2% | +0.1 (-0.3 to +0.4) | 3 / 4 | 1 ms |
| Word voting over that list | 22.1% | 0.0 (-0.3 to +0.3) | 3 / 3 | milliseconds |
| Each model searches alone, lists re-ranked with the joint score | 22.0% | -0.1 (-1.5 to +1.3) | 9 / 5 | +33% |
| Each model searches alone, word voting (ROVER) | 22.9% | +0.8 (-0.8 to +2.5) | 22 / 26 | +33% |
| All three lists together, re-ranked with the joint score | 21.6% | -0.5 (-1.6 to +0.7) | 7 / 3 | +200% |
| All three lists together, consensus (MBR) | 22.3% | +0.1 (-1.0 to +1.2) | 11 / 13 | +200% |
| A bonus per word (length calibration), tuned | 22.4% | +0.3 (-0.1 to +0.7) | 1 / 6 | 0 |

No interval excludes zero, so nothing changed in the app. The reason is visible in the scores: the top guess
holds two thirds of the probability on a typical sentence, and above one half a consensus pick cannot differ
from it; flattening the probabilities to give the other guesses a say makes things worse (+1.3 points at
temperature 2, +2.7 at 4). Voting inside the beam search (what the app does) already beats combining the two
models' lists afterwards. The best entry of the three lists together would be 11.7% against 13.9% for the
list the app has, but finding it needs outside knowledge, such as the context re-ranking above.

### Fixing one word instead of the whole sentence

The alternatives on keys 1-3 are whole sentences. Often the right words are all in the list, but in different
sentences. Hush now lines the 40 best guesses up word by word, underlines the words they disagree on, and lets
you swap or retype a single word (`Tab`, `x`, `e` in the preview window). The first guess does not change.
Measured on 200 held-out LRS3 sentences (1,478 words; settings chosen on 200 others; `eval/wc_eval.py`,
`eval/wc_sim.py`, full write-up in `docs/research/word_correction.md`):

| The best text you can reach | Words wrong (95% interval) |
|---|---|
| First guess | 22.1% (18.0 to 26.6) |
| First guess or sentence 1-3 (before) | 17.3% (13.4 to 21.4) |
| Picking among 3 words per position | 12.6% (9.5 to 16.0) |

| Getting the sentence fully right, simulated user | Key presses per word (95% interval) |
|---|---|
| Typing it on the keyboard | 4.98 |
| Before: 1-3, else retype the sentence with `t` | 2.05 (1.65 to 2.47) |
| Retyping single words, no suggestions (control) + 1-3 | 1.29 (1.03 to 1.58) |
| **Now: word guesses + 1-3** | **1.08 (0.85 to 1.34)** |

Read these with care. No person has tried it yet: the simulated user knows the sentence, sees every wrong word
at once and reads for free, so real effort is higher in every row. Most of the saving comes from being able to
retype one word at all; the word guesses themselves add 0.21 key presses per word (0.15 to 0.28). About 11%
of words stay wrong whichever guesses you pick, and must be typed. The underline finds 71% of the wrong words, and 44% of
underlined words are wrong (on 261 further sentences: 69% and 49%). Underlining by the word's own score and
the sentence confidence together finds them better on those 261 sentences (at the same number of underlines, 56% of them are
wrong words instead of 49%: +6.7 points, 95% interval +2.0 to +11.5), but the simulated
user pressed as many keys either way (+0.003 per word, -0.006 to +0.011), so the app still underlines by the
word's own score. Our own target for the middle row of the first table was under 12%; it was missed.
Building the word list takes 2-4 ms per sentence. It works in the preview window (`python -m hush.app`) and in
the app window (`python -m hush.ui`, the last sentence on Home), and not for long takes that were cut at pauses.

### A third model: it helps when it brings its own guesses, but the one that helps cannot ship

Would a third, differently trained model pick the right sentence? We surveyed the lip-reading models whose
weights are public (`docs/research/third_model.md`) and measured the ones a plain download gave us: BRAVEn
Large (self-supervised, 494 M parameters, MIT code, 20.9% reported on LRS3) and ViSpeR (a five-language model
of the same shape as ours, CC BY-NC). Each reads the same mouth crops. Weights were tuned on clips 0-199 and
tested on clips 300-499 (B); 261 further test clips (C) that no setting was ever tuned on serve as a second
check (`eval/third_eval.py`, raw output in `eval/third_results.log`):

| Answer chosen by | B: words wrong | Change (95% interval) | Sentences better / worse | B+C, 461 sentences: change (95% interval) |
|---|---|---|---|---|
| **The app today (two models)** | **22.1%** | | | (24.1%) |
| BRAVEn alone / ViSpeR alone | 25.3% / 24.7% | +3.2 / +2.6 | 35/64, 37/58 | +3.3 / +3.6 |
| BRAVEn re-ranks the app's top 10 | 21.7% | -0.4 (-1.7 to +0.9) | 24 / 18 | -0.8 (-1.8 to +0.3) |
| ViSpeR re-ranks the app's top 10 | 22.5% | +0.3 (-0.7 to +1.4) | 11 / 13 | 0.0 (-0.8 to +0.8) |
| BRAVEn adds its own 10 guesses, all re-ranked together | 21.2% | -0.9 (-2.8 to +0.8) | 28 / 23 | -0.9 (-2.4 to +0.5) |
| **ViSpeR adds its own 10 guesses, all re-ranked together** | **20.0%** | **-2.1 (-4.2 to -0.2)** | 29 / 19 | **-2.0 (-3.4 to -0.6)** |
| Both add their guesses, all re-ranked together | 18.5% | -3.6 (-6.0 to -1.3) | 38 / 20 | -2.7 (-4.4 to -1.1) |
| The same longer lists, re-ranked without the new models' scores | 22.2-22.4% | +0.1 to +0.3 | | +0.1 to +0.4 |

So a third model does not help as a judge of the list the app already has, and it does help, by about two
points, when it also proposes sentences (the best entry of the joint list is 9-12% against 14-16%). Neither
model is in the app:

- **Licence.** The model that wins, ViSpeR, is CC BY-NC: fine for this measurement, never bundled with or
  downloaded by the app. BRAVEn's code is MIT but its own interval includes zero.
- **Time.** Proposing sentences needs a third encoder and a third beam search. Scaled from timings on the
  test machine, that is about +2.8 s per sentence on the Mac's CPU (5.4 s instead of 2.62 s, budget 3 s);
  re-ranking alone would cost +0.6 to +0.8 s and brings nothing. Nothing was timed on a Mac.

What would be allowed and fast enough is a third model of our own shape and word pieces voting inside the one
beam search, as the second model does. The Auto-AVSR model trained on LRS3+VoxCeleb2 (24.6%) is that, but its
download was refused (Google Drive quota) and no mirror was used; USR 2.0 is blocked the same way.

## Speed

Every result line says how long it took (`[2.4s of video, read in 1.3s]`). If that is more than a few seconds,
run `python -m hush.speed`: it times your own recorded clips with the app's setup and a few others, and shows
whether seeing (the video encoders) or reading (the beam search) is slow. On a Mac the app reads on the CPU:
one sentence at a time, the GPU rebuilds its kernels for each new clip length. Training still uses the GPU.

Where the time went (12 TED-talk sentences, two models, profiled): 75% in the decoders, mostly recomputing the
attention keys and values of every video frame for every hypothesis at every step, although the video does not
change during a sentence. `hush/fast.py` computes them once per sentence; the n-best lists come out identical.
Then the decoders and the language model run with 8-bit weights (PyTorch dynamic quantization, CPU; skipped
where this PyTorch build lacks it). 200 TED-talk sentences, two models, 4-core CPU (`eval/speed_eval.py`):

| Decoding | Words wrong | Seconds per sentence |
|---|---|---|
| Before | 22.3% | 2.74 |
| + video-feature cache (exact) | 22.3% | 1.6 |
| **+ 8-bit (default in the app)** | **22.1%** | **0.94** |
| beam 10 instead of 20 | 23.6% | - |

**A search of our own (`hush/beam.py`).** It takes the same steps as ESPnet's beam search without the repeated work: it stores
what the decoders computed for all guesses once, scores the CTC part as one matrix product, and stops as soon as no
unfinished guess can still get into the list. In full precision the answers are identical: 40 of 40 lists of 10 on LRS3 clips, scores
within 0.00001 (`eval/r6_speed_lrs3.py`; one thread, two models, beam 20, search only):

| | ESPnet's search | Ours | Words wrong |
|---|---|---|---|
| Full precision, 40 clips | 4.56 s | **1.82 s** | 17.1% → 17.1% |
| 8-bit, 60 clips | 2.08 s | **0.72 s** | 20.7% → 20.9% (one word) |
| 8-bit with a word list, 30 clips | 2.12 s | **1.15 s** | 31.0% → 30.0% (two words) |

8-bit answers can differ by a word because its rounding depends on which guesses are computed together. Not timed on a Mac yet.

It also holds up on a busy computer. With four other programs on the four cores, ESPnet's search had not finished one 2.9 s
sentence after two minutes, while ours took 1.0-1.6 s a sentence (4 s for the first). That matters in the app, where the camera
always keeps a core busy. The app itself, fed 11 clips at camera speed on a 4-core cloud machine, from letting go of the key to
the text: 11.2 s → **2.6 s** on average, 20.0 s → 4.1 s at worst, with the two encoders side by side as well
(`eval/r6_speed_wait.py`, `docs/research/r6_speed.md`; an earlier version of this search, 8-bit).

The two encoders add about 0.3 s per sentence on this CPU (on Apple Silicon they run on the GPU). A smaller beam
cost accuracy, so the beam stays at 20. Training always uses full precision.

**Faster seeing (`hush/accel.py`).** Counted in multiply-adds, a 2.6 s sentence costs 64 billion for the two
encoders (two thirds of it in the ResNet front-end) and 45 billion for the beam search
(`eval/accel_estimate.py`), so on a Mac, where everything ran on the CPU, seeing is a large part of the wait.
The encoders are one fixed computation per sentence, which GPUs and graph runtimes do well; what kept them off
the Mac GPU is that every sentence has a new length. `hush/accel.py` runs the same encoder on clips padded to
one of eight fixed lengths, with masking that makes the padded result equal the unpadded one (difference 2e-5,
float rounding), and can export it to ONNX and to Core ML (one package, one fixed-shape function per length,
weights shared, 3-D convolution rewritten as 2-D so the Neural Engine can take it). The benchmark below times
every engine against plain PyTorch on four clips of new lengths and records one only if it reproduces
PyTorch's output and takes at most 85% of its time. The app then uses that engine, re-checking it at each
start; until the benchmark has run, or if anything is missing or fails, it uses plain PyTorch (`--no-accel`
turns this off).

    python -m hush.accel_bench    # builds the ONNX / Core ML encoders (a few minutes, ~1.2 GB per model), times every engine

It prints, per model, PyTorch CPU / Mac GPU, ONNX Runtime (CPU, CoreML provider), Core ML (CPU, GPU, Neural
Engine, all), a whole sentence with and without the winner, and the cost of encoders of USR 2.0's sizes.
Exported encoders live in `~/.hush/accel/` and are tied to the weights: after training a personal model, run
`python -m hush.accel build` again (until then the app uses the engines that need no export). Checked on
Linux only: ONNX Runtime reproduces PyTorch to 1e-5 and the converted Core ML graph, executed op by op
(`eval/accel_mil.py`), to 16-bit weight rounding; Core ML and the Mac GPU themselves have not been run yet.

**Reading while you mouth (`hush/stream.py`).** Most of the encoders' work does not need the whole sentence. The
ResNet front-end (20.6 of each encoder's 32.2 billion multiply-adds for a 2.6 s sentence) turns each frame into
features from that frame and the two on either side only, and a mouth crop is final about 0.24 s after it was filmed
(landmarks are smoothed over 6 frames each way). So while you hold the key, a background worker makes the crops and
both models' front-end features as the frames arrive. After you let go, only the last ~0.3 s of frames and the
conformer layers (which need the whole clip) are left before the beam search. Each crop and feature row is stored
with the exact inputs it was made from and reused only when the finished take has the same inputs. So the end of the
take, a hands-free take trimmed at the end, and the pieces of a long take simply recompute what changed. Results
are unchanged: crops byte-identical, and on 300 LRS3 clips both encoders' outputs bit-identical, with the same
10-best lists and scores (`eval/stream_parity.py`). Replayed videos gave the same text and alternatives every time.
One caveat: the CPU's convolution code can round batches of different sizes differently. Forced into chunks of 1-3
frames, which the stream never makes, 1 clip in 10 differed by float rounding (5e-5 at the encoder output). That
reordered a few near-tied alternatives but never the best text. A Mac's CPU may round differently;
`eval/stream_parity.py` checks it there.

The real app, fed recorded video at camera pace (both models, push-to-talk with the 0.23 s post-roll, 19 clips of
1.2-12 s, mean 3.6 s, this 4-core x86 CPU, `eval/stream_wait.py`; another agent's jobs shared the CPU, so the
beam search was slower than usual):

| | Key release → text (mean) | Seeing (encoders) | Crops |
|---|---|---|---|
| `--no-stream` (before) | 5.11 s | 1.32 s | 0.05 s |
| **reading while you mouth (default)** | **4.59 s** | **0.80 s** | **0.01 s** |

Every clip came out faster: 0.52 s on average, median 0.34 s (clips of 4 s or less: 3.98 → 3.59 s). An earlier,
quieter run gave 4.35 → 3.78 s. The beam search, unchanged, varies by ±0.5 s between runs. The worker kept up with
25 fps on the app's 4 threads, busy about half the time. It was never more than the last 7 crops and ~10 front-end
rows per model behind, and the camera loop was never late because of it (0 of 1875 frames).

Here the conformer layers take more of the time than their share of multiply-adds, so about 40% of the seeing time
goes, not 64%. On a Mac, where seeing takes about 1 s of a 2.6-2.85 s wait, that projects to roughly 0.35-0.55 s
saved. This has not been measured on a Mac yet: `python eval/stream_wait.py some_face_video.mp4` measures it there.
It applies to encoders that run in plain PyTorch on the CPU, which is the app's default here and on a Mac. An
encoder that `hush.accel_bench` gave to another engine, or one on the GPU (`--device mps`), still runs whole after
the take, as before, but its crops are made during the take. `--no-stream` turns this off.

## Software words

The model writes acronyms as one word (its training text has DNA, CEO, TV), so it can produce DB or API. The
`dev` pack lists 89 words and phrases (`hush/vocab_packs/dev.txt`). With the whole pack listed, on 200 sentences
that use none of these words: 22.5% of words wrong vs 22.1% without it, and no pack word was typed by mistake. We
have no video of people mouthing these words, so how much the pack helps them is not measured; the same
mechanism raised rare words typed right from 70% to 78% (below). Short words like auth, prod and DB look like
other words on the lips, which is why `--packs dev` exists: 83 sentences such as "Push to prod after the auth
tests pass" to train on.

## Personal vocabulary, measured

200 TED-talk sentences (`eval/vocab_bias.py`). The list held every rare word in those sentences (89) plus 80 rare
words from *other* sentences, so most listed words are absent from any given sentence, as in real use:

| Vocabulary weight | Word error rate | Rare words right |
|---|---|---|
| none | 24.3% | 68.6% |
| 0.5 | 23.9% | 71.5% |
| **1.0 (default)** | 24.4% | **78.1%** |
| 1.0, list of 80 words none of which were said | 23.9% | - |
| 2.0 | 27.4% | 81.8% |
| 3.0 | 78.7% (strings listed words together) | 73.0% |

So the default fixes about 30% of the missed rare words without hurting anything else; heavier weights start
forcing listed words into sentences and are capped (`--vocab-weight`, max 1.5).

With two models voting (`vocab_bias.py --ensemble`): no list 22.3% (rare words right 70.1%), the default list
22.2% (78.1%), the 80 words never said 22.2%. The vocabulary works the same on top of both models.

## Evaluation (reproducible)

`eval/` contains the benchmarks: `e2e_cremad.py` runs the full camera-to-text path on real video for
both pipelines; `bench.py`, `cache_nbest.py` and `rescore_eval.py` cover the LRS3 test set;
`adapt_sweep.py` compares personalization recipes and calibration amounts; `edge_cases.py` measures dim light and
long takes; `decode_sweep2.py`, `tta_sweep.py`, `rescore2.py`, `vocab_bias.py` and `ensemble_eval.py` cover the
hard-sentence experiments; `adapt_ensemble.py` checks personalization with two models; `speed_eval.py` the speed
options; `selftrain.py` learning from the model's own guesses; `mbr_nbest.py` and `mbr_eval.py` consensus picking and
list combination (results in `eval/mbr_results.log`); `e2e_harness.py` and `e2e_run.py` drive the whole app headless
on continuous video; `seg_pause.py` and `seg_hf.py` measure pauses inside a take and hands-free take boundaries
(results in `eval/seg_results.log`); `aug_run.sh` and `aug_*.py` word-splice and speed augmentation for 10-20
recorded clips (results in `eval/aug_results.log`).
Unit tests for the edge-case logic: `python -m pytest tests`.
Results are appended to `eval/results.jsonl`.
