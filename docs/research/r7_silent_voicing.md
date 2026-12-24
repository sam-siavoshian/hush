# Can P/B and D/T still be told apart when nobody speaks aloud? What exists, and the shortest recording that would tell

**In short:** no open data answers it; a 15-minute session is ready; but voicing confusions are practically absent from Hush's errors (0 of 1,121), so the answer would not make Hush read better.

Written 2026-12-24. Aloud, untrained lip readers order B/P and D/T right in about 72% of pairs (`r7_alike.md` on main). The difference comes from air and voice. In silent mouthing there is neither. If the 72% falls to 50%, that part
of the silent gap is missing signal, and no training brings it back.

## No open set answers it

Asked for: the same people say *and* mouth words that differ only in voicing, face or lips on video. Four searches plus the project's own list (`r6_silent.md`). Terms marked * are as reported by search or paper, not checked at the source.

| Set | People, content | Why not |
|---|---|---|
| ReSSInt | 7, nonsense syllables, aloud and mouthed*, video on request | nearest, but Spanish: B and D between vowels do not close there, so P/B differs openly; terms unknown |
| AV Digits | 53, digits and ten phrases, normal, whispered, silent; public*, licence not found | no word pair that differs only in voicing |
| TaL80 | 81, sentences, aloud and silent; CC BY-NC 4.0 | sentences only, helmet camera; needs rsync, blocked here |
| SoniSpeech | 1, 9,000 sentences each aloud and silent; CC BY-NC 4.0 by the paper | one person; behind a robot check |
| EMG-UKA, Gaddy, CSL-EMG Array | muscle signals | no video |

**Considered and dropped: a hint from SoniSpeech** (one person, sentences aloud and mouthed, one of nine parts on the user's computer): swap P/B or T/D wherever that gives another real word. In running speech the usable words are few and
always the same ones. Counted in 924 open talk clips (13,417 words), first sounds only, any dictionary word as partner: per 1,000 words 4 with P, 26 with B, 41 with T (71% of them TO), 9 with D (half of them DO). With partners that people really say,
P/B all but vanishes (0.3 words with P per 1,000).
- *Interval for mouthing, that one person, mean of B/P and D/T* (`eval/r7_signal_soni_power.py`): **about ±12 to ±14 points** if the part holds 4,000 to 8,000 mouthed words and each word keeps a moderate habit of its own; ±6 to ±8 if words had no
  habits at all, ±19 to ±20 if strong ones. The number of mouthed words is a guess (9,000 sentences in nine parts, about 8 words each, not all recorded both ways), and so is the size of the habits.
- Aloud against mouthed in the *same* sentences would cancel most of these habits and could be tighter, but it does not say whether mouthing is above chance.
- The limit agreed beforehand was ±10. So no script was written; 15 minutes of recording give ±11 with balanced letters, and for Hush's own user.

## Shortest recording plan

- **Who:** 10 adults, native English, own laptop camera, normal light. About 8 minutes each, plus instructions and consent.
- **What:** 80 short sentences: 4 letters (B, P, D, T) x 10 repeats x 2 ways (aloud, mouthed). Frame as in Lombard Grid, for instance SET WHITE AT **B** NINE NOW. All other words drawn at random *independently of the letter*: the corpus itself
  gets this wrong and gives the letter away.
- **Order:** the same 40 sentences both ways, in blocks of ten that alternate, half of the people starting mouthed. The letter is shown on screen, never spoken by the program. The microphone stays on: a mouthed take with sound is thrown out.
  Whispering is not mouthing (it has the puff of air).
- **Scoring:** untouched readers, nothing fitted: score of the true letter against its partner, foreign videos subtracted, pairs within a person. Main reader FLARE Large as in `r7_alike.md`; the mean of B/P and D/T, 95% interval over people.
- **Checks that must pass:** aloud well above 50%; B against D, which differ openly, near 100% *also when mouthed* (otherwise silence breaks reading altogether and the answer means nothing); foreign videos at 50%.
- **Privacy:** videos stay on each person's or the owner's computer. Only scores without names are shared.

**What interval it gives** (simulation, `eval/r7_signal_power.py`; spread between people fitted to Lombard Grid, main model):

| People x repeats | Minutes each | Mouthed: interval | Found above 50% if truly 72% / 65% | Shown to be under 60% if truly 50% | Aloud minus mouthed |
|---|---|---|---|---|---|
| 6 x 10 | 7 | ±16 points | 69% / 37% | 37% | ±22 |
| 8 x 10 | 7 | ±13 | 83% / 51% | 52% | ±18 |
| **10 x 10** | **7** | **±11** | **92% / 61%** | **63%** | **±15** |
| 12 x 15 | 11 | ±9.5 | 98% / 76% | 83% | ±13 |
| 16 x 10 | 7 | ±8 | 99% / 84% | 88% | ±12 |

People count more than repeats: they differ a lot. Ten are enough to see an effect as large as aloud. To claim that it is *gone* takes about 16.

**Smallest useful step: one person, 20 repeats, about 15 minutes.** About ±12 points for that person's mouthing, and nothing about others. For Hush's own user that is the number that matters first. It is ready as one command, below.

**Decided beforehand:** interval above 50%: the difference survives silence. Upper end below 60%: practically gone. Anything else: not known, and it is said so. No people or sentences are added after looking.

## The 15-minute session for one person: plan, written before any recording

`python eval/r7_voicing.py` (needs the code on main). Same command to go on after a stop; it scores by itself when all is recorded.

- **What is said:** 80 sentences such as SET WHITE AT B NINE NOW, 20 per letter, each aloud and mouthed: 160 takes. Every letter comes equally often with every command, colour, preposition, digit and last word, so no word gives it away. BY is left out,
  because its B would stand right before the letter. Blocks of eight, two per letter, each done both ways, starting with the other way every time.
- **What is kept:** mouth crops (96x96, grey) in `~/.hush/study/voicing`. No sound, so nobody checks that a mouthed take was silent: the screen asks for *no sound, no whisper*, and that has to be trusted. (This replaces the open microphone of the plan above.)
  Nothing is sent, nothing is trained on, nothing is ever deleted: a take done again leaves the old one beside it.
- **Readers:** the original models on that computer, without personal training; nothing is downloaded. **FLARE Large counts if it is there, otherwise the sum of both Hush decoders**; the others are shown beside it.
- **Main number:** share of pairs (one sentence of each letter) in the right order, mean of B/P and D/T, *mouthed*. Score of a sentence: true partner against letter with its own video, minus the mean over four other videos of the same way of speaking, one
  per letter. 95% interval by drawing sentences anew, 20 per letter.
- **Must hold first, else the answer is "no answer", in this order:** with foreign videos alone 50% lies inside the 99% interval, both ways; mouthed B/D and P/T, which look different, at 90% or more; aloud B/P and D/T above chance.
- Then the rule above. Second, and only shown: aloud minus mouthed (about ±16 points), and each letter pair alone.

*How often one session gives which answer* (200 invented sessions each, a reader that orders 72% right aloud):

| Truly right when mouthed | survives | not known | practically gone | no answer |
|---|---|---|---|---|
| 72% | 74% | 14% | 0 | 12% |
| 65% | 50% | 38% | 0 | 12% |
| 50% | under 1% | 59% | 28% | 13% |

So it can well show that the difference *survives*. If it is truly gone, one person will most often leave it open.

*Tried out:* four tests (balance, no take lost, resuming, known answers) without data or models; the real recording loop of the app on a film of a public speaker in a temporary home folder, stopped, gone on and one take redone, with a guard that saw no access to
the real `~/.hush`; the real scoring on stand-ins, see below. Not tried: a real camera, a Mac, real mouthing.

*Scoring tried with the real models* on 80 Lombard Grid sentences by many people, spoken plainly ("aloud") and loudly (in the place of "mouthed", so nothing here is about silence): FLARE Large 69.9% (58.4 to 80.9) and 76.0% (65.0 to 85.9); B/D and P/T 100%;
foreign videos 58.4% (45.2 to 71.0) and 50.4%. The rule says "survives", which is right, since both are aloud. It took about five minutes on four cores beside a download. `eval/r7_signal/voicing_standin.txt`.

## What it could be worth: how many reading errors are voicing errors at all?

**Practically none.** Open benchmark, dev part, 258 clips, 3,320 words (`eval/r7_signal/worth.txt`; systems and settings of `r6_wildvsr.md`, whose published 33.8% and 39.2% came out again):

| | Words wrong | of these pure P/B or T/D errors | other voicing errors | counted generously, inside longer wrong stretches |
|---|---|---|---|---|
| Both Hush models + FLARE | 33.8% (1,121) | **0** | 0 | 3 |
| FLARE alone | 39.2% (1,300) | 0 | 0 | 5 |
| Both Hush models | 39.0% (1,295) | 2 | 0 | 4 |

A pure error: true and read words have the same sounds once voicing is ignored. So a perfect ear for voicing would repair about 3 of 1,121 errors that can be recognised, 0.1 points. Where P and B decide, the sentence decides too, and the readers already use it (with
what they see of it). The benchmark's speakers speak aloud and its texts leave out rare words, so names, codes and single letters are hardly tested; there voicing may matter more. In silent mouthing the share may differ too; no texts of ours can tell.

*How far the count can be trusted.* Only 190 of the vote's 1,121 errors stand alone; 524 sit in wrong stretches of five words or more, where a single confusion may have started what went wrong and cannot be recognised any more. The clean cases say the same:
of 132 words read as one other word, 0 differ only in voicing (95%: under 3%) and 1 is a look-alike of any kind (P/B/M, T/D/N, K/G/NG, S/Z, F/V and so on). So the "3 of 1,121" is what can be seen, not a proof about the long stretches.

**What follows:** the question is good science and nearly worthless for Hush's error rate. I would *not* ask the user for these 15 minutes to make Hush read better, only if they want to know the answer for its own sake.

*Limits.* The simulation assumes bell-shaped scores and the spread seen aloud (about four recordings per letter and person, so roughly known). Letter names, not running speech. Mouthing on request may be clearer than everyday mouthing.
