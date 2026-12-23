# Silent speech without the user's recordings: data, movement, adaptation, study (round 6)

**Question.** People move their mouths differently when no sound comes out. What can be learned about that, and what could
reduce its cost, without the user's private recordings? Code: `eval/r6_silent_*.py`, `eval/sonispeech_pairs.py`,
`eval/sonispeech_match.py`, `hush/study.py`. Every number is in `eval/r6_silent_results.log`.

## In short

1. **Real silent video is available after all.** SSR7000 (7,484 silent English sentences, one speaker) can be downloaded, and 128 of
   its sentences could be given their text. A paired voiced/whispered video set of 10 Mandarin speakers is open under CC BY 4.0.
2. **Untrained, Hush cannot read SSR7000: 111% WER**, 14% of the words right (5% by chance). This mixes silence with a helmet
   camera and an unknown face; it is not the silent gap alone. The clean number is the coordinator's SoniSpeech run on the
   user's Mac: 35.4% aloud, 70.4% silent, same person, camera and sentences.
3. **The lips still identify the sentence.** Among 128 known texts the right one comes first for 99% of the silent clips (chance
   0.8%), and for 126 of 126 among texts of equal length. Open reading fails because of the score, not the search.
4. **Decoding tricks do not repair it.** Guided decoding lowers WER by 15 points and gets no more words right.
5. **Personal silent clips do help**, slowly for this speaker: 113% → 102% with 20 clips → 91% with 64.
6. **Nobody can be given a fixed correction.** Whispering changes pace and movement size by up to 50% for single speakers, in both
   directions; the average over ten speakers is close to no change.
7. **Voiced clips help only while silent clips are few.** On ten whispering speakers, adding 100 voiced clips to 20 whispered ones cuts the
   error by 2.4 points [1.4, 3.3]; with 60 whispered clips it adds nothing (+0.6 [-0.3, +1.4]). Markers, feature maps and time
   warping do not beat plain mixing. Whispering itself costs that reader only 1.5 points [-1.3, +4.2], so it is a weak stand-in for silence.
8. **The study now separates the causes** in one session of 64 short recordings, about 9 minutes by estimate.

## 1. Data

| Set | What | Terms | Status |
|---|---|---|---|
| **SSR7000** (Kimura et al., LREC 2022; Zenodo 16934924, linked from the authors' page) | 1 native English speaker, 7,484 sentences, all silent, lip camera on a helmet, ultrasound probe under the chin | record: CC BY 4.0; authors' page: CC BY-NC 4.0. Treated as non-commercial | used; no transcripts in the copy |
| **Audio-Visual Whisper Database in Chinese** (Anhui University; Zenodo 17424107) | 10 speakers, 203 items each voiced and whispered, 1080p face, syllable times | CC BY 4.0 | used |
| SoniSpeech (arXiv 2608.00803) | 1 speaker, 9,000 sentences aloud and silent, laptop camera | CC BY-NC 4.0 | robot check; the user downloaded one part |
| AISHELL6-Whisper | 121 speakers with video, voiced and whispered | CC BY-NC-SA 4.0 | form asks for an institutional identity; not filled in |
| TaL80 | 81 speakers, aloud and silent, helmet camera | CC BY-NC 4.0 | rsync only, blocked here |
| Silent Speech Challenge | 1 speaker, 2,442 silent sentences | - | the authors' folder is empty |
| ReSSInt | Spanish, with and without larynx, aloud and mouthed | video on request | letter drafted |
| Wikimedia Commons | - | - | refused automated search (429); not searched |
| EMA and MRI sets found | voiced speech only | various | no use here |

Letters and forms for the user: `docs/research/r6_silent_requests.md`.

**How 128 sentences got their text.** SSR7000's prompts were TIMIT's 2,342 sentences, and clips are named `timit-1` to `timit-2342`.
NLTK's TIMIT sample, distributed by permission of LDC, gives 128 usable sentences with TIMIT's own numbers. For 73 of them the text was scored
against the clips around that number: 73 of 73 fit best at exactly their own number (chance 1 in 8). The label comes from the number,
not from the model's reading, so it does not favour the model. LDC's page with all prompts was down for maintenance all day; with
it, 2,342 silent sentences would be labelled.

**Preparation.** The files play at half speed (60 frames a second stored as 30), which the clip lengths confirm. On 25 clips kept
for choices, playing speed, mouth size, contrast, border and trimming left greedy CTC at 95-100% WER, so preparation is not the
cause of the failure.

## 2. Hush on real silent speech (SSR7000, 103 unseen clips, 885 words)

"Words right" is the share of the words said that appear in order in the output. Near 100% WER it must stand beside WER.

| Two models, beam 20 | WER | words right | right by chance | words written |
|---|---|---|---|---|
| as in the app | 111.4% [104.4, 119.0] | 13.6% | 5.1% | 1,031 |
| language model off | 105.6%, change -5.8 [-9.9, -1.8] | 16.4% | 5.2% | 1,007 |
| guided decoding, language model off | 96.3%, change -15.1 [-20.1, -10.6] | 13.4% | 2.8% | 862 |

The output is fluent and wrong: none empty, 8 of 103 with loops.

**Guided decoding** sharpens every step against what the same decoder says for another clip of the person. The setting was the
choice among 11 on 25 clips, then frozen. It writes fewer wrong words; it does not find more right ones (-0.1 points
[-2.8, +2.5]). Closed.

**Matching.** One model, untrained, 128 clips against 128 texts, by the loss of the text minus its mean loss on other clips:
99.2% right; 126 of 126 among texts with equally many word pieces. The subtraction is essential: 27% without it, 94% with one other clip,
98.4% with five. (The other clips were drawn from the same 128; `eval/sonispeech_match.py` takes them from a separate
session.) A fixed list of phrases might therefore work silently without training. That is untested beyond this speaker.

**Search or score.** Scored with the beam's own formula, the true text beats the winner in 2% of clips: the search is not at fault.
Nor is it only the decoder's language habit: with that removed, the winner still fits the clip better than the truth in 76%.
Language-side fixes cannot repair this.

**Personal training** (the app's recipe, one model, beam 10, two folds over all 128 clips, 1,058 words):

| Silent clips | WER | change | words right |
|---|---|---|---|
| 0 | 113.0% [107.4, 119.0] | | 12.7% |
| 20 | 102.4% | -10.7 [-15.9, -5.6] | 21.1% |
| 64 | 91.4% | -21.6 [-28.1, -15.6] | 27.5% |

## 3. What the camera sees change

Measured elsewhere, read in the papers or their abstracts:

| Source | Finding |
|---|---|
| Teplansky 2019, 12 speakers, vowels | vowel 0.66 s silent, 0.63 s whispered; lower-lip speed 63.0 voiced, 51.2 whispered, 50.9 silent mm/s; vowels told apart 88% voiced, 81% silent |
| Ribeiro 2021 (TaL80, 81 speakers) | 2.66 syllables/s aloud, 2.21 silent; tongue space 4% smaller; neither predicts a speaker's errors; WER 39% aloud, 78% silent |
| SoniSpeech, 1 speaker | 162 words/min aloud, 157 silent |
| Glotfelty and Katz 2021, 11 speakers | consonants longer, lips opened wider when silent, facing a partner |
| Crevier-Buchman 2011, 1 speaker | smaller lip movements and shorter words when silent |
| Dromey and Peacock 2024, 20 speakers | whispering: longer, larger tongue and jaw movements |

Measured here, whispered over voiced, same person and phrase, ten speakers (interval over speakers):

| In phrases | ratio | range over speakers |
|---|---|---|
| time per syllable | 1.07 [0.99, 1.15] | 0.88 to 1.27 |
| size of lip movement | 1.02 [0.94, 1.12] | 0.87 to 1.31 |
| lip speed | 1.01 [0.94, 1.10] | 0.82 to 1.26 |
| jaw range | 1.05 [0.95, 1.16] | 0.81 to 1.34 |
| mean lip opening | 1.08 [0.99, 1.17] | 0.80 to 1.29 |
| lip closure for b, p, m | 0.89 [0.82, 0.95] | 0.72 to 1.08 |

On single syllables the mouth opens wider (1.24 [1.11, 1.39], 9 of 10 speakers). These are 2 of 24 measures, uncorrected for that number.

**What matters to the model.** Not pace: SoniSpeech's speaker loses 35 points at almost the same pace. Not size alone: Lombard speech is
14% larger and read equally well (`silent_gap.md`). The literature's directions contradict each other because speakers
do. So the difference has to be learned per person, from that person's clips.

## 4. Voiced to whispered: the gap, and ways to use a new user's clips

**Data and method.** Ten Mandarin speakers of the paired whisper database, each saying the same 100 phrases aloud and whispered. A small
reader of lip units (lip class of the first consonant, plus the final) sits on the frozen sixth layer of Hush's encoder. It is trained on
the *other* speakers' voiced clips, then on N voiced and M whispered clips of the new speaker, and tested on that speaker's
phrases not used in any training (1,000 clips per mode in all). Score: wrong lip units in percent, not words. The training settings were fixed
beforehand and not tuned. Intervals resample speakers, then phrases.

**The gap from voiced to whispered is small: +1.5 points [-1.3, +4.2]** (42.9% voiced, 44.4% whispered, no calibration); single speakers -7 to +8.
So whispering, with the face and camera held equal, does not reproduce SoniSpeech's 35-point gap. Three explanations cannot
be told apart here: whispering still makes sound and is closer to speech than mouthing; the reader is weak, and a weak reader has
less to lose; lip units hide what whole words show.

Whispered phrases, change against no calibration (44.4%):

| Trained on | M = 5 | M = 20 | M = 60 |
|---|---|---|---|
| M whispered | +0.3 [-1.0, +1.6] | -2.8 [-4.7, -1.1] | -6.7 [-9.1, -4.5] |
| M whispered, as many training steps as the mix | not run | -4.1 [-6.6, -1.9] | **-9.3 [-12.0, -6.9]** |
| 100 voiced (M unused) | -4.6 [-7.1, -2.3] | same | same |
| 100 voiced, then M whispered | -2.6 [-5.3, -0.3] | -5.0 [-7.9, -2.6] | -8.2 [-10.7, -5.9] |
| **100 voiced and M whispered, mixed** | -5.3 [-8.0, -2.9] | **-6.5 [-9.0, -4.2]** | -8.7 [-11.3, -6.3] |
| voiced, then M whispered labelled from the voiced repeat | -2.2 [-5.1, +0.4] | -4.5 [-7.3, -2.0] | -7.2 [-10.1, -4.3] |
| feature shift from M pairs, no text | -0.4 [-1.0, +0.1] | -0.6 [-1.2, -0.1] | not run |
| linear feature map from M pairs, no text | +2.6 [+1.2, +3.9] | +0.9 [-0.3, +2.1] | not run |

**Do voiced clips help?** Yes with few whispered clips, no with many. Given equal training steps, adding 100 voiced clips to the whispered
ones changes the whispered error by:

- 20 whispered clips: **-2.4 [-3.3, -1.4]**, better for 10 of 10 speakers;
- 60 whispered clips: **+0.6 [-0.3, +1.4]**, better for 3 of 10. Voiced reading is still better with them (-2.4 [-3.4, -1.4]).

Without the equal-steps control the second figure would have read -2.0 [-2.7, -1.2]: that was training length, not voiced clips.

**How many whispered clips?** Five alone do nothing. From 20 to 60, with steps matched to the mix, the error falls a further 5.2 points [4.2, 6.1].
The curve cannot be followed beyond that: there are 75 training phrases per speaker and fold, and clips 76 to 100 are single syllables.
With an equal number of passes, 100 and 60 whispered clips in the mix give the same result (-0.0 [-0.8, +0.7]).

**Clip for clip, whispered clips are worth more**: 75 against 75, the voiced ones leave 2.9 points more error on whispered speech [1.3, 4.7].

**The cleverer methods.**

- A mode marker does nothing measurable (-0.1 [-0.4, +0.2] against the plain mix, M = 20).
- Time-warped targets from the voiced repeat hurt (+2.1 [+1.5, +2.8]).
- Voiced first and a few whispered clips afterwards is worse than leaving those out at M = 5 (+2.0 [+1.1, +2.9]). At M = 20 and 60 it trails the
  mix by 1.5 and 0.5 points, but it also had fewer training steps, so the order itself is not proven worse there.
- Whispered clips labelled by the reader's own reading of the voiced repeat help at M = 60 (-2.6 [-3.6, -1.6] against voiced clips
  alone), do nothing at 20 (+0.1) and hurt at 5 (+2.4). In Hush the text of a training sentence is known, so this is not needed.
- A feature shift is nearly free and nearly useless; a linear map does not help from 20 pairs or fewer.

**Tried in all:** ten arms at M = 20, and seven other combinations of N, M, passes and repeats, all reported here or in the log.
Differences of about one point should not be trusted singly.

**What to do for a user.** Record silent sentences: at least 20, better 60 or more. Below about 60, mix in the voiced clips the user
already has, repeating the silent ones until both kinds weigh the same. Never fine-tune on a handful of silent clips last. No
marker, map or warping. The full model on real silent speech (section 2) also gained steadily, 11 points of WER from 20 clips and 22 from
64, but there no voiced clips exist to test the mix.

## 5. The study: `python -m hush.train --study causes`

16 sentences, each four ways: aloud; silently; silently keeping pace with a moving bar (3 words a second); silently with big clear lips.
64 recordings in blocks of four, in an order where every way comes first, second, third and last once and follows every other way
once. After every 16 recordings the session is a complete smaller version, so it can be stopped early. Everything stays on the
computer. The length, about 9 minutes, is an estimate; nobody has recorded it yet.

**Power**, from 1,066 repeated takes of 16 people (CREMA-D). Beside WER the report uses the loss of the true sentence per word piece,
which follows WER (r = 0.93 between people) and is less noisy.

| 16 sentences each way | smallest change found with 80% power, by WER | by loss |
|---|---|---|
| people read well (10% WER) | 17 points | 12 |
| people read worst (22% WER) | 26 points | 19 |

The user is read far worse than any of these people, so real power may be lower. The aloud level itself is known to about ±12
points. An 8-point difference needs about 50 sentences each way: that is the optional `--study coach`, 100 recordings, silent
against silent with big clear lips.

| Outcome | What it means | What to do |
|---|---|---|
| aloud up to 40% wrong | face and camera fine | go on to silence |
| aloud 40-60% | face and camera are part of it | `--voice` training, then silent clips |
| aloud over 60% | face or camera is the main problem | light, distance, frame rate first |
| silent clearly worse than aloud | silence costs | record silent training sentences |
| no clear difference | voice clips should carry over | `--voice` training |
| keeping pace helps / hurts | | mouth at talking speed / never hurry |
| big lips help / hurt | | mouth larger / stay natural |
| the person hardly changed pace or size | that cause was not tested | the report says so |

After SoniSpeech, the most useful order for the user is silent training clips first; the study then tells whether the way of mouthing is
worth changing.

## 6. Limits

- SSR7000 is one speaker with a helmet camera and a probe under the chin, and has no voiced clips: silence, face and camera cannot be separated.
- Whispering is not silence, and Mandarin is not English. Section 4 measures lip units, not words, with a small reader on frozen features; its advice
  is untested on Hush's full model and on truly silent speech.
- 128 labelled sentences give intervals of about ±7 points.
- The TIMIT sentences may be known to the language model.
- `sonispeech_pairs.py` and `sonispeech_match.py` have run only on a made-up cache here.

## 7. Reproduce

    bash eval/remote_setup.sh
    # SSR7000: proxies_dataset_v1.tar.gz from Zenodo 16934924 into /home/user/data/ssr7000; NLTK's timit.zip into /home/user/data/nltk_timit
    python eval/r6_silent_order.py 0 130; python eval/r6_silent_eval.py --part report; python eval/r6_silent_retrieval.py
    python eval/r6_silent_adapt.py --n 20 --fold 0          # and --fold 1, --n 0, 64
    python eval/r6_silent_guided.py --part report --two --beam 20 --grid "0,0.1,0.3;0,0.1,0;1,0.1,0"; python eval/r6_silent_lost.py
    # whisper set: Zenodo 17424107 into /home/user/data/avw
    python eval/r6_silent_crops.py; python eval/r6_silent_feats.py; python eval/r6_silent_kin.py
    python eval/r6_silent_modes.py --m 20 --n 100 --out m20n100          # also --m 5, 60, 100; --m 75 --n 75; --m 20 --n 20
    python eval/r6_silent_modes.py --m 20 --n 100 --fe 120 --out m20long --arms base,W; python eval/r6_silent_modes.py --m 60 --n 100 --fe 44 --out m60long --arms base,W
    python eval/r6_silent_contrast.py m20n100; python eval/r6_silent_contrast.py --cross m20n100:NW m20long:W m60n100:NW m60long:W
    python eval/r6_silent_cremad.py crops; python eval/r6_silent_cremad.py score; python eval/r6_silent_power.py

## 8. Proposed text for README and plan

README, "What to know": "Silent mouthing is read much worse than speech: for the one person measured both ways, 70% of words wrong
against 35% aloud. Record silent sentences, not only voice clips."
Plan H3 (normalise rate and size): close it. No common direction across ten speakers, and pace does not explain the gap.
