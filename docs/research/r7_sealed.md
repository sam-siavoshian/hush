# The sealed test: what holds on people nobody had looked at

2026-12-24, 09:19 to 10:29 UTC. 222 sentences, 43 speakers, 2,793 words of the open benchmark, kept shut until every method was fixed (`r6_openbench_sealed_plan.md` on branch r6/openbench; list hash 51da5a99...).
One sitting, scored once with a script committed before. All speak aloud. No personal training.

| | All | Webcam (19 speakers) | Studio or field (24) |
|---|---|---|---|
| Hush before this round | 30.8% | 52.4% | 12.1% |
| Hush today | 28.6% | 49.8% | 10.3% |
| Hush today, webcam starting weights | 26.2% | 43.9% | 10.9% |
| main model + FLARE (`--flare`) | 26.5% | 45.8% | 9.9% |
| both models + FLARE (`--three-models`) | 25.3% | 44.9% | 8.4% |
| both models with webcam weights + FLARE | 24.7% | 44.2% | 7.9% |

Three comparisons were named beforehand as the ones that count (points, 95% intervals over speakers):

| Question | Change | Verdict |
|---|---|---|
| Do the webcam starting weights help? | -2.4 (-5.2 to -0.4) | **confirmed**; webcam alone -5.9 (-11.3 to -1.7), studio not (+0.6, -0.3 to +1.5) |
| Does FLARE help beside the main model, in place of the second one? | -2.1 (-4.6 to +0.1) | **not confirmed**, narrowly. Its author expected -4 to -5 |
| Do the webcam weights still help when FLARE votes too? | -0.6 (-2.4 to +0.9) | **not confirmed**. On practice clips it was -1.7 (-2.9 to -0.7) |

Described only, and not to be promoted now that the numbers are known: today against before this round -2.2 (-3.5 to -0.9); all three models against today -3.3 (-5.9 to -1.3); webcam weights added to `--flare` -0.9 (-2.5 to +0.7).

Read it with these limits:

- Each of the three is judged alone at 95%, without correction for asking three questions. With a strict correction the first might not hold either.
- The webcam weights tested are the recipe trained a second time on another machine, not the file meant for the app (1160 and 1169 wrong words on the practice clips).
- FLARE had passed two earlier one-time tests (-4.9 on 41 people, -5.4 on 26). The three together still favour it, but the gain is probably smaller than those two said, and for the same people the second model beside it did no harm.
- The part is now spent. A new claim needs new people.
