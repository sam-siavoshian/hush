# Two more lip readers that propose sentences, beside Hush and FLARE

A judge of finished lists adds nothing: seen with BRAVEn and ViSpeR (`third_model.md`) and again with FLARE's 7B language model (`r6_judge.md`). What did help before FLARE was letting those two
models also **propose** sentences: -2.7 points on LRS3 clips (-4.4 to -1.1). Does that still hold with FLARE in the vote? Research only: ViSpeR's weights are for non-commercial use
(CC BY-NC), so they can never be part of Hush. BRAVEn's code is MIT; its weights carry no licence of their own.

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
