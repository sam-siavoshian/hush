# Clear video beside webcams: the plan, fixed before the first of these runs

The first weights read webcams better on the open benchmark's dev part (-4.1 points) but studio video worse (+1.2; limit 1.0).
Question: does clear video in the training keep studio video as it was, without losing the webcam gain?

**Data.** Webcam: the clean FOSDEM training clips, 4.7 h or 7.2 h, whichever gives fewer wrong words on the 137 own webcam clips
(both models, both voting, 75% weights); within 0.5 points of each other, the larger set. Clear: NASA films, split by recording,
a third held out. No NASA clip is used before r6/openbench has checked the list against its report and sealed speakers.

**Variants, three and no more.** All: both models, recipe `norms`, rate 3e-4, 1,800 webcam passes, average .99, 75% of the way.

| name | clear clips, share of all passes | target on clear clips |
|---|---|---|
| c25 | 25% (2,400 passes in all) | the text |
| c50 | 50% (3,600) | the text |
| c25h | 25% (2,400) | the untrained model's own output (`--hold 1`) |

**Judged on own clips only:** the 137 webcam clips and the held-out clear set (at most 3 clips a film, 6 a person, at most 200;
aim: 20 persons and 100 clips or more), as the app reads: both voting, language model 0.15, CTC 0.1, beam 20, 8-bit, one thread.

Changed before any of these runs or word scores: 8 of the 137 webcam clips (2 talks) belong to people of r6/memory's study. They are left
out when words are counted, so 129 clips decide; training leaves out all talks of these 15 people.

**Choice.** A variant counts if, against the untrained weights, its clear set is not more than 0.5 points worse in words, and its
clear loss (mean of the two models) is not higher. Among those the lowest webcam word error rate wins; at a tie the lower webcam loss.
If none counts, none goes on. The weights without clear clips are shown beside them but cannot win: that recipe has had its look.

**Then, in this order, stopping at the first failure:** a second look at benchmark dev (same pass rule as before: webcam interval
over speakers below zero, studio not more than 1.0 point worse), the outside set of r6/speed once, benchmark report once.
