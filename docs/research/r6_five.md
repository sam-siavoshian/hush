# Two more lip readers that propose sentences, beside Hush and FLARE

A judge of finished lists adds nothing: seen with BRAVEn and ViSpeR (`third_model.md`) and again with FLARE's 7B language model (`r6_judge.md`). What did help before FLARE was letting those two
models also **propose** sentences: -2.7 points on LRS3 clips (-4.4 to -1.1). Does that still hold with FLARE in the vote? Research only: ViSpeR's weights are for non-commercial use
(CC BY-NC), so they can never be part of Hush. BRAVEn's code is MIT; its weights carry no licence of their own.

## Result, 2026-12-24: no gain, so it ends here and WildVSR was not read again

258 clips, 55 speakers, 3,320 words of the open benchmark's dev part:

| | Words wrong | Change against the vote |
|---|---|---|
| The vote (both Hush models + FLARE) | 33.8% | |
| BRAVEn alone / ViSpeR alone | 46.2% / 51.1% | |
| **Both added, w = 1 (the one that counts)** | **33.6%** | **-0.2 (-2.2 to +1.7)** |
| Both, w = 0.5 / w = 2 | 33.1% / 34.1% | -0.7 (-2.4 to +0.9) / +0.4 (-1.8 to +2.3) |
| BRAVEn only, w = 0.5 / 1 / 2 | 33.6 / 33.8 / 33.9% | none clear |
| ViSpeR only, w = 0.5 / 1 / 2 | 33.4 / 33.8 / 34.5% | none clear |
| The longer lists with the vote's own scores | 33.0% | -0.8 (-2.1 to +0.4); 12 clips changed |
| Best sentence in the vote's lists / in the longer lists | 25.9% / 23.5% | needs the true text |

The gain seen on LRS3 before FLARE (-2.7) is not there with FLARE on these videos. My guess of 0.5 to 1.5 points was wrong. One likely reason: outside LRS3 the two models are far weaker
(46% and 51% wrong against the vote's 34%), so their word counts for less. The longer lists do hold better sentences, and choosing them remains the unsolved part.

*A flaw found by the script's own check:* FLARE writes numbers as digits, and new sentences were scored by FLARE with numbers as words only. Two of 258 clips are touched; without them every number in the table's main rows is the same to 0.01 points.

After this and `r6_judge.md`: two tries at a better choice by more models, none with a gain that can be shown. More votes are not the way forward here.

## Plan, written on 2026-12-24 before either model has read a clip of this data

- **Data:** the open benchmark's dev part (258 clips, 55 speakers), nothing else. FLARE's and Hush's sentences for it are known already (the vote: 33.8% of words wrong).
- **Lists:** the vote's list + 10 sentences by BRAVEn + 10 by ViSpeR (each its own beam search: beam 10, decoder + 0.1 CTC, no language model).
- **Score of a sentence:** the vote's own score (both Hush models, language model 0.15, 0.9 x FLARE) + for each new model w x (0.45 decoder + 0.05 CTC). w = 1 is the weight each
  Hush model has. All models score all sentences.
- **The one comparison that counts:** both new models with w = 1, nothing tuned ("equal vote", as in `third_model.md`), against the vote; paired, 95% interval over speakers.
- **Shown beside it, not decisive:** BRAVEn alone (the only one that might ever be usable) and ViSpeR alone with w = 1; w = 0.5 and 2 for all three; the lists' best sentences;
  the longer lists without the new models' scores.
- **Rule:** if the interval of the one comparison lies below zero, exactly that system reads WildVSR once, and it is reported as our second reading there. Otherwise no gain, and it ends here.
- My guess: 0.5 to 1.5 points better, and an interval that may well touch zero with 55 speakers.
