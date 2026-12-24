# The c25 weights: what the file is, and what the app must know

State on 2026-12-24. The file is **not in the repository**. r6/openbench trained it again from the public videos and confirmed the gain (1160 wrong words on dev against 1169 here; 1295 with the published models).

## What it is

| | |
|---|---|
| Size, sha256 | 2,119,245 bytes, `3b6cd80828c8a27b5b770a5d71ecc902c6e643e0aa1854f014020150054bf51f` |
| Form | a PyTorch file: `{'main': {name: tensor}, 'second': {name: tensor}}`, opened with `weights_only=True` |
| Holds | 148 tensors for each of the two models, 506,112 numbers each, 16 bit |
| Layers | the input projection of the encoder (`encoder.embed.0`, 393,984 numbers) and its normalisation layers (112,128): six in each of the 12 blocks and the final one |
| Values | **full values, not differences.** Already mixed: a quarter of the way back from the trained weights to the published ones |
| Belongs to | exactly today's two models (LRS3_V_WER19.1 and auto_avsr_20.3). With another model the numbers mean nothing |
| Anything else inside | no. All 302 parts of the file were listed: tensors, layer names, `main`, `second` and PyTorch's own format marks. No paths, clip names or texts; all numbers are finite |

The same numbers in another container have another sha256.

## How it is applied

The app looks for `hush/webcam_base.pt` (`hush/webcam_base.py`, on main). `HUSH_BASE_ADAPTER=off` turns it off, `HUSH_BASE_ADAPTER=FILE` takes another file. In code: `Recognizer(base_adapter=FILE)`.
The values replace the published ones **before** the originals are remembered, so `unload_adapter()` comes back to c25 and new personal training starts from it. A file that does not fit changes nothing and says so.
It costs no time when reading: the same layers, other numbers.

## With a person's own adapter

A personal adapter also holds **full values**, for the camera-side layers *and* for every layer c25 changes (default mode `frontend+norms`, also `frontend+low` and `all`).

| The person has | What happens with c25 in the app |
|---|---|
| no adapter | gets c25 and its gain |
| an adapter trained on the original weights | it covers every layer of c25, so they read **exactly as today**: no harm, no gain |
| an old adapter for the main model only | as today: the main model reads alone |
| an adapter trained on the original weights in the rare mode `frontend` | also as today: layers their file does not hold go back to the published values |
| trains (again) with c25 in the app | starts from c25 and ends about where they would have ended without it: -0.2 points (-1.7 to +1.3) on W01 to W04 |

A new personal model records which start it came from; without that record it counts as made from the published models. **There is no reason to ask people with an older one to train again:** the comparison on W01 to W04 found no gain from the new start.

## What it does

32-bit, both models vote, language model 0.15, no personal training. Words wrong, 95% intervals over people:

| Read once each, except dev | People | Before | With c25 | Change |
|---|---|---|---|---|
| report half, webcam | 26 | 58.2% | 49.5% | -8.7 (-14.1 to -4.3) |
| outside FOSDEM, webcam | 25 | 53.3% | 46.8% | -6.5 (-9.9 to -3.7) |
| dev, webcam (read twice, no longer fresh) | 35 | 49.9% | 44.4% | -5.5 (-8.8 to -2.6) |
| report half, studio | 15 | 9.8% | 9.7% | -0.1 (-0.7 to +0.5) |
| dev, studio | 20 | 13.5% | 13.7% | +0.2 (-1.9 to +2.0) |

**Small mouths do not gain:** at 40 to 60 pixels it got worse by 1.5 points on the report half (+0.2 to +3.3, 24 clips) and by 0.6 on dev (-1.9 to +4.5). That is one of ten groups shown and may be chance.
### The sealed test

222 sentences by 43 people nobody had looked at, read once by r6/openbench on 2026-12-24 (`docs/research/r7_sealed.md` on main):

| | People | Before | With the webcam weights | Change |
|---|---|---|---|---|
| **all (the number that counts)** | 43 | 28.6% | 26.2% | **-2.4 (-5.2 to -0.4), confirmed** |
| webcam | 19 | 49.8% | 43.9% | -5.9 (-11.3 to -1.7) |
| studio or field | 24 | 10.3% | 10.9% | +0.6 (-0.3 to +1.5), no gain |
| all, when FLARE votes too | 43 | 25.3% | 24.7% | -0.6 (-2.4 to +0.9), **not confirmed** |

- This read the *recipe trained a second time* on another machine, not this file (1160 and 1169 wrong words on dev).
- Three questions were asked, each judged alone at 95%. With a strict correction for three, this one might not hold.
- So the weights are for people who read with Hush's own two models and have no personal model. With `--three-models` a gain is not shown.

Not tested: mouthing without voice, phones, the 8-bit decoders on these sets (on my own clips: 55.7 to 51.1%).

## Licences

- **FOSDEM.** The foot of every page says CC BY 2.0 BE. A hidden field of the same pages (`DC.Rights`) says CC BY-**SA** 2.0 BE. I follow the visible statement. If the hidden one were right, whoever regards weights as an adaptation would expect the same licence for the weights.
- **Names.** CC BY 2.0, section 4b, asks for "the name of the Original Author if supplied" and the title, "in any reasonable manner", when a work or something derived from it is passed on. Whether weights are derived from a video in this sense is not settled. The credit text links every talk by title to the page that names its speakers, and does not repeat the names. Read strictly, names would have to stand in the list itself.
- **NASA.** Its [media guidelines](https://www.nasa.gov/nasa-brand-center/images-and-media/) ask to be named as the source and forbid implying endorsement. They also say that a commercial use of media with an identifiable person may need that person's permission. Hush shows nobody's face, voice or name, but the guidelines do not speak about training.
- **What c25 is built on.** The published models it changes were trained by others on other data (LRS3 among them) and carry their own terms. c25 is of no use without them and does not change those terms.
- This is a reading of the licences by the author of the experiment, not legal advice.

Credit text and list of talks: [r6_opentrain_credits.md](r6_opentrain_credits.md).
