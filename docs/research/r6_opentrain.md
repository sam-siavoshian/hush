# Can the base model itself get better for people at a webcam, with open video and a CPU?

**Yes.** The weights "c25" (2.1 MB, 0.5 million numbers in each of the two models) read webcam video of *people they never saw* better, with no personal training. Three sets of
other speakers agree, and each was read under a rule written down before:

| Webcam, both models vote | People | Words wrong before | With c25 | Change, 95% over people |
|---|---|---|---|---|
| open benchmark, report half (read once) | 26 | 58.2% | **49.5%** | -8.7 (-14.1 to -4.3) |
| other events than the training video (read once) | 25 | 53.3% | **46.8%** | -6.5 (-9.9 to -3.7) |
| open benchmark, dev (read twice, no longer fresh) | 35 | 49.9% | **44.4%** | -5.5 (-8.8 to -2.6) |

- **The sealed test confirms it, for the recipe:** 43 people nobody had looked at, 28.6 to 26.2%, -2.4 points (-5.2 to -0.4); webcam 49.8 to 43.9% (-11.3 to -1.7). It read the weights r6/openbench had trained again, not this file, and was one of three questions
  judged without a correction (`docs/research/r7_sealed.md` on main).
- **Beside FLARE a gain is not confirmed:** -0.6 points (-2.4 to +0.9) in the same test.
- **Clear studio video stays about as it was:** 9.8 to 9.7% on the report half (-0.7 to +0.5), 13.5 to 13.7% on dev (-1.9 to +2.0). In the sealed test +0.6 (-0.3 to +1.5). A small harm is not excluded.
- **Small mouths do not gain.** At 40 to 60 pixels it got worse by 1.5 points on the report half (+0.2 to +3.3; 24 clips, 12 people) and by 0.6 on dev (-1.9 to +4.5). One of ten groups shown, so perhaps chance.
- **It is still poor.** About every second word on a webcam is wrong. Whole sentences right went from 8 to 6 of 94 outside.
- **No case for renting a GPU for this recipe.** Most of the gain is there after one hour of video, and 7.2 hours were no better than 4.7.
- **It repeats.** r6/openbench trained c25 again on its own machine from the public videos: 1160 wrong words on dev against 1169 here and 1295 with the published models.
- **It helps before personal training, not after it.** Four people who trained Hush on 20 of their own clips end at 34.3% from c25 and at 34.4% from the published weights: -0.2 points (-1.7 to +1.3). Not decided, and close to nothing. c25 is for people who have not trained Hush yet.

The weights are not in this repository. What the file holds and how it meets personal adapters: [r6_opentrain_ship.md](r6_opentrain_ship.md). Credits: [r6_opentrain_credits.md](r6_opentrain_credits.md).

## How much video is needed

![Change in loss and in words wrong against hours of training video](r6_opentrain_hours.png)

| Hours | Talks | Loss, change | Words wrong, change |
|---|---|---|---|
| 0.5 | 20 | -0.096 (-0.150 to -0.044) | -2.0 (-4.9 to +0.7) |
| 1.0 | 42 | -0.141 (-0.190 to -0.095) | -2.3 (-4.4 to -0.5) |
| 2.0 | 85 | -0.155 (-0.203 to -0.106) | -2.1 (-4.1 to -0.1) |
| 4.3 | 180 | -0.159 (-0.202 to -0.116) | -2.9 (-5.1 to -0.7) |
| 4.7 | 192 | -0.174 (-0.221 to -0.127) | -3.7 (-6.1 to -1.4) * |
| 7.2 | 292 | -0.171 (-0.215 to -0.128) | -3.0 (-5.7 to -0.7) * |

Main model only trained, the second untrained and voting; the same 1,800 clip passes at every size, so this shows the value of *variety*. \* 129 of the 137 clips and a newer word search; do not compare with the rows above.
The steps are smaller than the noise.

Longer and deeper was tried by r6/frames on its own machine (`docs/research/r6_deep.md` on that branch): the whole encoder with three times the passes gave -0.4 points (-1.0 to +0.3) against this recipe. Not settled, and not large.
More hours *and* more layers together were not tried. That is the one case a GPU could still be for.

## Method

**Video.** Webcam: recorded talks of FOSDEM 2021 and 2022, held online, from FOSDEM's own server. Clear: films of the NASA Image and Video Library. c25 saw 304 recordings, 5.7 hours: 2,563 webcam clips
(180 talks, 4.36 h) and 870 clear clips (124 films, 1.34 h). Each recording is downloaded, cut into sentences with one visible face, and deleted; only grey mouth crops and texts stay, on the machine that trained.

**Text.** Two recognizers that do not share a design, Parakeet TDT 0.6B v2 (CC BY 4.0) and Whisper base.en, must agree on at least 70% of the words; Parakeet's text is used. No person checked it.

**Lips and sound.** Clips stay if the untrained lip reader finds their own text more likely than other texts, and the talk's lag between picture and sound is steady and at most 0.35 s. That favours people the model can already read a little.

**Nobody in two places.** Named speakers of the benchmark, the cohort and r6/memory's study were left out by name, then by face (YuNet and SFace; nearer than 0.50, or 0.45 to the four people of the personal comparison). r6/openbench compared the lists with its
secret speakers itself; every film and talk it named is out (`eval/r6_opentrain_drop.json`). The outside set was checked again before its reading: one clip at 0.51, so that speaker's 3 clips do not count.

**Training.** The encoder's input projection and its normalisation layers, 506,112 of the model's numbers, in both models. Rate 3e-4, 2,400 clip passes, a quarter of them clear clips, a running average of the weights, then 75% of the way from the
published weights to the trained ones. About 25 minutes for each model on 4 CPU cores with AMX.

**Reading.** Both models vote, beam 20, language model 0.15, 32-bit, one thread per process. More threads change the last digits of the scores and so, now and then, could change a text.

## How it was chosen

| Step | Tried | Outcome |
|---|---|---|
| Recipe, main model | 6: whole encoder; front layers at two rates; front layers with damaged pictures; first three blocks; projection and normalisation | whole encoder and projection + normalisation best and level; the smaller one taken |
| Damaged pictures (blur, blocks, noise) | 1 | worse by 0.017 in loss (0.000 to 0.035): these are already webcams |
| Hours | 3 smaller sizes, later 7.2 h | above |
| Back towards the original | 50%, 75%, 100% | 75%: all of the gain on webcams, less harm on ordinary video |
| Second model | trained, or not | both trained: -4.6; only the main one: -2.9 |
| **First version** (webcams only) | first look at dev | webcam -4.1 (-7.4 to -1.3), **studio +1.2 (limit 1.0): did not pass** |
| With clear video | 3, fixed before: 25%, 50%, 25% with the untrained model's own output as target | below |

On my own held-out clips, wrong words:

| | Webcam, 129 clips | | Clear, 139 clips | |
|---|---|---|---|---|
| untrained | 989 of 1,774 | 55.7% | 369 of 2,084 | 17.7% |
| first version | 905 | -4.7 (-7.5 to -2.4) | 376 | +0.3 (-1.0 to +1.7) |
| **25% clear (c25)** | **906** | -4.7 (-7.7 to -2.1) | 351 | -0.9 (-2.1 to +0.4) |
| 50% clear | 920 | -3.9 (-7.4 to -0.7) | 344 | -1.2 (-2.5 to 0.0) |
| 25%, untrained output as target | 906 | -4.7 (-7.6 to -2.1) | 364 | -0.2 (-1.4 to +1.0) |

c25 and the last one tie; the tie-break fixed before, the lower webcam loss, chose c25. These clips also chose the recipe, so only the three sets at the top count as evidence.
That clear video is *what* made the studio part pass is likely but not shown: c25 against the first version on dev's studio clips is -1.0 (-2.5 to +0.1).

## With personal training on top

Judged by r6/objective, whose rule was fixed before (`docs/research/r6_webstart.md` on its branch, 2d26e6d; error counts: `eval/r6_objective_webstart_s012.json`). Its words:

> Not decided by the rule fixed beforehand, and close to nothing: after personal training on 20 clips, four people end at 34.3% of words wrong from the webcam weights instead of 34.4% from today's, -0.2 points [-1.7, +1.3] (3 seeds, 167 clips; sure texts only
> +0.2 [-1.5, +1.7]). Without personal training the webcam weights help: 50.3 -> 44.4%, -5.9 points [-15.3, -0.7], almost wholly through two of the four people. The training talks come from the same event as the four people, which favours the webcam weights.

| Words wrong | W01 | W02 | W03 | W04 | together |
|---|---|---|---|---|---|
| published weights, no training | 57.5% | 71.6% | 85.6% | 13.0% | 50.3% |
| c25, no training | 55.4% | 60.3% | 66.1% | 13.1% | 44.4% |
| published weights, trained on the person | 31.9% | 54.1% | 59.7% | 12.1% | 34.4% |
| c25, trained on the person | 33.0% | 52.6% | 59.4% | 11.6% | 34.3% |

So personal training keeps its value on top of c25 (44.4 to 34.3%), but the two gains do not add up: 20 clips of the person teach what c25 had taught, and more. Whether c25 helps somebody with *fewer* than 20 clips was not tested.

## Limits

- **One kind of webcam video.** Nearly all of it is people giving conference talks aloud in English in 2020 to 2022. Phones, chats at home and other cameras are untested.
- **Aloud, not mouthed.** Hush is for silent mouthing. Nothing here measures it.
- **Who is in it.** I did not measure gender, accent or age. FOSDEM's speakers are mostly men, mostly European and nearly all technical, so expect less for others. On the report half people with a higher voice gained 3.5 points (-9.2 to +0.4), those with a lower one 6.2.
- **FOSDEM is on both sides** of the benchmark, with other speakers. The outside set (Debian -7.2, OpenStreetMap -3.8) is the answer to that.
- **Texts come from machines**, on both sides. A mistake that both recognizers make counts against the lip reader.
- **Faces were compared with few pictures** and a limit chosen by us. Known pairs score 0.70 or more.
- The clips of the recipe choice included 8 of people whom r6/memory studies; its people were taken out of training and choosing before c25. They are not independent of the *recipe*.

## Data statement

| | FOSDEM 2021, 2022 | NASA Image and Video Library |
|---|---|---|
| From | video.fosdem.org, the maker's own server | images-assets.nasa.gov, the maker's own server |
| Used in c25 | 180 talks, 2,563 clips, 4.36 h | 124 films, 870 clips, 1.34 h |
| Licence | CC BY 2.0 BE at the foot of every page | "generally not subject to copyright in the United States" |
| Asks for | credit: author, title, link, licence, that it was changed | NASA named as the source, no implied endorsement |
| Kept | grey 96 x 96 mouth crops and machine texts, on one machine | the same |
| Published | links, times, face boxes, scores (`eval/r6_opentrain_final.jsonl`) | the same |

**May the weights be shared?** I think yes, with credit. Neither licence forbids commercial use or changed versions, and neither mentions training. Three doubts, for whoever decides:

1. A hidden field of FOSDEM's pages says CC BY-**SA**, against the visible CC BY. If that held, and weights counted as an adaptation, they would have to carry the same licence.
2. NASA says that commercial use of media with an identifiable person may need that person's permission. Hush shows nobody, but the speakers were not asked. The same is true of the FOSDEM speakers, who agreed to publication, not to this use.
3. The *published models* that c25 changes were trained by others on data with its own terms, LRS3 among it. c25 does not make them freer.

This is not legal advice.

**A mistake to know about.** An early commit of this branch held a list with recognized sentences from 3,316 clips. The list was taken out the same day, and the branch's history was replaced on 2026-12-24. Copies of old versions may stay reachable on GitHub until its support clears them.

## Do it again

```
bash eval/remote_setup.sh
OT=/path/to/empty/folder bash eval/r6_opentrain_rebuild.sh c25       # download, cut, transcribe, train, pack; about 25 GB of disk
python eval/r6_opentrain_open.py decode --split dev --tag again --adapter $OT/base_adapter.pt
```

The texts are written anew, so the result is close, not equal: in a trial on 3 recordings 18 of 20 clips came back with identical pictures and 10 of 273 words differed. Numbers: `eval/r6_opentrain_results.log`. Plan of the last three variants, with its rule:
[r6_opentrain_variants.md](r6_opentrain_variants.md). Figure: `eval/r6_opentrain_plot.py`.

## Two last questions

| Question | Who | State |
|---|---|---|
| Does c25 come out the same when trained again from the public video? Within 50 wrong words of 1,169 on dev | r6/openbench | **yes: 1,160** (3,314 of the 3,433 clips came back; its branch, 786de27) |
| Does personal training on W01 to W04 end lower from c25 than from the original weights? | this machine, judged by r6/objective | **not decided, near zero:** -0.2 points (-1.7 to +1.3) |

## Text for the README, if c25 goes in

> **Better at webcams from the first day.** Hush starts from weights adjusted on open conference talks and NASA films. On webcam video of people it had never seen, words wrong fell from 53 to 47% (25 people, other events) and from 58 to 50% (26 people, open benchmark);
> clear video reads as before. Training Hush on yourself still helps far more, and if you already did, your own model reads as it did: there is no need to train again.
