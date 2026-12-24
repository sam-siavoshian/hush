# New principles from the signal: what a video of a silent mouth holds that readers throw away

Angle: THE SIGNAL (one of four independent searches, see `r7_explain.md` on main). 2026-12-24, 04:15 to about 05:40 UTC.

## Verdict: I have no new principle to offer

Two ideas went in, both with a plan and kill criteria pushed before any number (21ff830). Both died in their own experiment. A third was found published before it was tested. One lead that appeared on the way
looked exciting for half an hour and was mostly a flaw in the data; what is left of it is an open question that the data we have cannot answer.

**Something the other teams need: Lombard Grid's sentences are not random.** The first word tells 0.33 bits about the letter (4.64 bits); no other pair of words is linked. After LAY come 51 T and 4 D, after SET
4 T and 49 D. From the *other words alone*, without any video, T is told from D with 0.84 (0.78 to 0.88) right order. Any fit on this corpus (probe, adapter, small reader) can learn this rule across speakers and look as if it saw something.
The strict bound in bits (T1) and the "random sentences" of T2 should use letter given first word (4.31 bits instead of 4.64), or balance by first word. `eval/r7_signal_entropy.py`.

| Idea | Killed by | Number |
|---|---|---|
| A. Blood remembers pressure (lip colour) | own test | wrong sign; P from B 0.49, chance 0.50 |
| B. The clock must be paid (time passed limits the sentence) | own test | words wrong -0.06 points (-0.45 to +0.34) |
| C. The screen as a coded lamp (three moments in one picture) | search | principle published, 1995 to 2026 |
| Lead: "the encoder sees more than the reader says" | own check | the advantage came with a giveaway in the data |

## A. Blood remembers pressure: dead

*Principle.* Pressing the lips squeezes blood out; it returns slowly. Colour would integrate a contact too short for 25 pictures a second and keep it visible for many pictures, and P presses harder than B.
Today's readers cannot use it because they turn the picture grey first.

*Result* (1,251 clips, 54 people, `eval/r7_signal/blood.txt`).
- After the lips touched (B, P) they were slightly **redder** than after D, T, E: +0.019 in log(red/green) against skin (+0.012 to +0.026). I had predicted paler. The interval excludes zero, so the letter of
  my first criterion was met, but in the opposite direction; I count that as a failure. M, which also touches, shows nothing (-0.003, -0.010 to +0.004). I do not know the cause; rolled lips and shading are as likely as blood.
- P against B: no difference (+0.003, -0.004 to +0.011). Colour alone orders P and B right 0.488 of the time (0.440 to 0.536), and adding it to the encoder's read-out lowers that. (These read-outs also carry the giveaway below; colour gains nothing even so.)

*Why it probably had to fail.* The skin's small vessels close at about 4.2 kPa (cited in Kaneko et al., [arXiv 2505.09402](https://arxiv.org/abs/2505.09402), read in part), while lip contact in speech is put at about 1.5 to 2.4 kPa
([a 2025 study](https://doi.org/10.3390/app151810165), seen only as a search extract). I found this after pushing the plan and before the result.

*Relatives.* Touch force from the colour of the fingernail: Mascaro and Asada. Colour does not help people lip-read: [Perception & Psychophysics](https://link.springer.com/article/10.3758/BF03212141) (extract). I found no work on lip colour as a trace of
contact in speech; after this result that gap is no loss. *Limit:* compressed video, about 420 kbit/s with colour at half resolution. A clean camera could show a smaller effect; a webcam would not.

## B. The clock must be paid: dead in this form

*Principle.* Every sound takes time, seen or not. A sentence that explains the visible movements but has too few hidden sounds for the time that passed is wrong. CTC's blank and an attention decoder do not charge for this explicitly.

*Result* (`eval/r7_signal/clock.txt`). Main model, untrained, ten sentences per clip, 451 talk clips from 191 talks; duration model from phones and the talk's own speed, fitted on other talks.
- Words wrong 65.1% with and without the clock; change -0.06 points (-0.45 to +0.34).
- Between two sentences with equally many words the clock prefers the better one in 48.7% of 3,000 pairs. That is chance. The reader's own score does so in 64.7%.

*Limits.* Times came from the model's own CTC peaks, not from true sound borders, and the model explains little of them (spread of log time 0.68, left over 0.60). This reader alone gets 65% of words wrong here, so its lists are poor (best in list 60.1%).
A better clock could do better; nothing here suggests it.

*Relatives.* Old in hearing: a neural phone duration model lowered words wrong by 0.8 to 1.4 points ([Alumäe 2014](https://www.isca-archive.org/interspeech_2014/alumae14_interspeech.html), read in part). For lips, the length of a silenced gap is given to a
language model in ["Read My Lips"](https://arxiv.org/abs/2611.33117) (read in part). Had it worked, only the application to lips would have been new.

## C. The screen as a coded lamp: published, not tested

The app owns a light with a known time course, the screen. Red, green and blue at different moments within one exposure would give three moments per picture. The principle exists: three coloured flashes on a colour camera
([SPIE 1995](https://journals.spiedigitallibrary.org/conference-proceedings-of-spie/2513/0000/High-speed-three-frame-image-recording-system-using-colored-flash/10.1117/12.209611.full)), ten colours in one exposure ([arXiv 2604.26920](https://arxiv.org/abs/2604.26920)), a monitor as the lamp for the
shape of a face (Schindler 2008). All three seen as search extracts. Only "for lips" would be left, which is a combination. It also needs new recordings.

## The lead that mostly was not one

P and B, and T and D, are said to look alike; people discriminate voiced from unvoiced by lips at about chance (MIT tactile-display study, search extract; Abel et al. 2011, read in full: "difficult, but not impossible" in noise). A linear read-out of Hush's encoder told
P from B with 0.78 and T from D with 0.79, better than the reader itself (0.71, 0.72). That looked like sight that the reader leaves unused. It was not in the plan, so I tried to break it:
- **Learned on T/D and read on P/B it falls to 0.55 (0.48 to 0.62), the other way round to 0.52 (0.47 to 0.57).** So it is no common axis of voicing.
- **The other five words alone give 0.84 for T/D**, more than the video read-out. That is the giveaway above.
- With first words balanced (`eval/r7_signal/design.txt`): T/D read-out 0.58 (0.47 to 0.70); P/B read-out 0.79 (0.71 to 0.85) against the reader's 0.71 (0.64 to 0.79): not shown to be better.

So "the encoder sees more than the reader says" is **not supported**. The experiments on where in the video it sits (`eval/r7_signal/where.txt`) carry the same giveaway and say nothing; ignore them.

**What stands:** the reader itself, never fitted to this data, prefers the right one of P and B in 0.71 (0.64 to 0.77) of pairs of clips with the same first word; T and D 0.70 (0.58 to 0.81). So for people speaking **aloud**, P and B are not fully alike to a network.
It is not new that they differ: Abel et al. measured it in video of two speakers and expected that machines could use it.

**Open question, not an idea.** P and B differ through air pressure and voice. In silent mouthing there is neither. In Chiu's study lip compression before B was steady in speech and only sporadic when mouthed
([abstract](https://pubs.aip.org/asa/poma/article/19/1/060252/814749/Producing-whole-speech-events-Anticipatory-lip), search extract). If the 0.71 falls to 0.50 in silence, part of the silent gap is missing signal that no training brings back. That silent speech is read
worse is known ([Petridis et al. 2018](https://arxiv.org/abs/1802.06399), [Ribeiro et al. 2021](https://arxiv.org/abs/2103.00333), extracts); a share that *cannot* be closed I did not find stated, after two searches. It would be a measurement, not a principle,
and it **cannot be done with the data we have**: it needs a few people who say and mouth the same random letters.

## How far to trust this

- The searches were short (about 20 queries). "Not found" means not found by me in an hour.
- Read in full: Abel et al. In part: Alumäe, Purohit and Ghosh 2020 (no significant difference between P, B and M in the lips' virtual paths), Kaneko, Read My Lips, Fenghour et al. Four sites refused or redirected the reader; I left them alone. "Extract" means I saw only what the search engine showed.
- Variants: colour 1 measure with 2 fixed windows, 2 ways of adding it; clock 30 weight pairs, chosen on other talks; read-outs 5 time slices, 6 cuts of the video, 2 transfers, 1 balanced repeat. Everything after the first two tests was exploratory.
- Nobody has reproduced any of this. Code: `eval/r7_signal_*.py`; outputs: `eval/r7_signal/`.

---

## Plan, written before any number of this study exists

Lips hide the voice, the soft palate and most of the tongue. A hidden movement can still be read if it leaves a *side effect* in something that is seen. Two side effects are lost before the first layer of today's readers,
or are free for them to ignore. Both are tested here right away, with the test meant to kill them.

**A. Blood remembers pressure.** Pressing the lips squeezes blood out of them; it returns slowly. Colour would then be an integrator: a contact of 50 ms, too short for 25 pictures a second, leaves a pale trace that lasts for
many pictures, and P presses harder than B. Readers turn the picture grey first. Data: Lombard Grid, front camera in colour, 54 people, spelled letters in random order, so language cannot help.
1. *Does the trace exist?* Redness of the lips (log red - log green, minus the same on the skin of the chin and cheeks), mean of 0.08 to 0.40 s after the lips part, minus mean of 0.40 to 0.16 s before. Contrast: letters B, P (lips
   touch) against D, T, E (same vowel, no touch). **Killed if** the 95% interval over people includes zero.
2. *Does it tell P from B?* Right order of a random P and a random B (AUC), people never seen in fitting: Hush's own encoder features around the event against the same plus the colour trace. **Killed if** the gain's interval
   includes zero or the gain is below 0.03.
   The moment the lips part is taken from the video (landmarks), never from the sound: the sound's time marks would give P away.

**B. The clock must be paid.** Every sound, seen or not, takes time. A sentence that explains all visible movements but has too few hidden sounds for the time that passed is wrong. The usual readers never charge for this:
CTC's blank lasts as long as it likes at no cost of its own, and an attention decoder never has to use up the frames. Data: open talk clips (r6/opentrain's training list, untrained main model).
3. The main model proposes ten sentences per clip; each is aligned to the video through the model's own CTC. A small duration model (phones of the word, speed of this talk), fitted on other talks, says how likely the times between
   word beginnings are. Added to the reader's score with a weight chosen on other talks. **Killed if** words wrong do not fall with an interval below zero.

All variants tried will be listed. Lombard Grid is CC BY 4.0, CMUdict is BSD; the talks are CC BY as listed on r6/opentrain. Only numbers are published.
