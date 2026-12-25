# Round 7, the sceptic: what is known, what is left, and how we could fool ourselves

*Kept as written during the round, attacks included; later results are in the files they concern. Code named here is on the branch `r6/scout`. Files named here that are not in this folder are on the branch given with them.*

Written 2026-12-24 on `r6/scout`, before any result of the round. It covers both questions of `r7_explain.md`: the present one (has lip reading become better at
reading lips, or at guessing?) and the first one (a reader that explains the video).

How far each source was read: **[full]** main text; **[part]** the sections used here; **[abstract]**. "Not found" means not found by me in one night of searching
the web, arXiv, PubMed and citation lists. It is not proof.

## In short

1. **The generative lip reader is a revival.** It was built for lips with Gaussian HMMs, including learning a new person from silent video without text.
2. **The present question has close relatives in sound, translation and images, and half an answer for lips.** I found nobody who gives bits per word from the lips.
3. **The obvious measure is wrong.** It rewards a better built-in language model. There is a definition that does not.
4. **The comparison over years can be made fair.** Five open systems from 2022 to 2026 used the same labelled and unlabelled hours; words wrong fell from 28.6% to 21.5%.
5. **T2b can only credit the generative form if both readers also see the whole sentence, and the rule has exceptions.**

## 1. Sight against guessing: who has done what

| Work | Field | What it shows | Read | What it leaves |
|---|---|---|---|---|
| [Jain & Harte, "From Hype to Insight", 2026](https://arxiv.org/abs/2509.14880) | lips | One visual encoder, decoders of 1 to 13 billion numbers: small gains, "driven mainly by pretrained linguistic knowledge" | full | Only words wrong and text similarity. No measure of sight, no years |
| [Jain & Harte, "The Lipreading Gap", 2026](https://arxiv.org/abs/2606.07435) | lips | On single words, errors follow training frequency (0.35) more than visibility (0.22) | full | Never takes the video away. An ideal reader would also fail more on rare words |
| [Lin & Harte, 2025](https://arxiv.org/abs/2412.17129) | sound + lips | Few words wrong does not mean much use of the picture | part | Not lips alone, not bits |
| [Dr. SHAP-AV, 2026](https://arxiv.org/abs/2603.12046) | sound + lips | Share of sound against picture in six systems | part | Not sight against language |
| [Acoustic Evidence Contribution, Oct 2026](https://arxiv.org/abs/2610.33077) | sound | How much a word's probability falls when its own sound is removed. 33 to 49% of right words change less than twofold; no relation to words wrong (0.03) | full | **Nearest relative.** Local sound only; no outside language model; not lips |
| [Perceptual Score, 2021](https://arxiv.org/abs/2110.14375) | images | More accurate image-question models use the image **less** | part | **The same headline, other field.** Counts accuracy, not bits |
| [Making the V matter](https://arxiv.org/abs/1612.00837), [Changing priors](https://arxiv.org/abs/1712.00377) | images | Models lean on typical answers; test sets built against it | abstract | The model for a "changed prior" test |
| [Cross-mutual information, 2020](https://arxiv.org/abs/2005.02354) | translation | Bits of a language model minus bits of the translator | part | **The formula** |
| [Context usage, 2021](https://arxiv.org/abs/2105.03482), [pointwise V-information](https://arxiv.org/abs/2110.08420) | text | The same per context and per example | abstract | |
| [Internal language model estimation](https://arxiv.org/abs/2011.01991), [HAT](https://arxiv.org/abs/2003.07705), [density ratio](https://arxiv.org/abs/2002.11268) | sound | A recogniser holds its own language model; subtract it before adding another | part; part; abstract | To read better, not to measure sight |
| [Do end-to-end models care about context?](https://arxiv.org/abs/2102.09928) | sound | Sensitivity to neighbouring sound; hiding neighbours | part | |
| [Conrey & Gold, 2006](https://pubmed.ncbi.nlm.nih.gov/16725171/) | lips, people | Compared with an ideal observer: speakers differ in what the picture holds, and people's strategies matter too | abstract | Must be read before we write "first". I could not get the full text |

Older hearing research gives information transmitted per consonant or vowel, not per word of running speech.

**New, if it works:** bits per word from the lips in running speech beyond a common outside language model; systems of several years on the same clips; the strict
bound on Lombard Grid. **Not new:** the formula, the suspicion, and "large language models add mostly language".

## 2. The measure: one definition fails

`eval/r7_scout_bits_toy.py`, invented data, so the true answer is known. Bits per word beyond the outside model:

| View | Truth | System with more language, **plain mix** | plain mix minus foreign video | **own belief divided out** |
|---|---|---|---|---|
| clear | 2.88 | 3.11 | 3.07 | 2.88 |
| poor | 1.24 | 1.85 | 1.58 | 1.24 |
| very poor | 0.38 | **1.16** | 0.56 | 0.38 |

"Plain mix" multiplies the system's output with the outside model. The last column first divides the output by what the same system believes *without* the video. It was
right in all 12 cases, also when a system trusted its language too much. The error of the plain mix is largest where the view is poor: webcams and silent speech.

*The belief without video must be estimated,* here from K clips of other people, and that estimate is biased (`eval/r7_scout_mix_toy.py`, invented data; bits per word):

| View, truth | System | 4 clips | 16 clips | 64 clips |
|---|---|---|---|---|
| clear, 2.85 | plain / more language | 1.85 / 1.89 | 2.46 / 2.58 | 2.76 / 2.92 |
| poor, 1.25 | plain / more language | 0.92 / 1.01 | 1.15 / 1.29 | 1.22 / 1.41 |
| very poor, 0.40 | plain / more language | 0.30 / 0.36 | 0.37 / 0.45 | 0.39 / 0.48 |

Few clips punish systems that see well, and a bonus for language comes back; more clips cure the first, not the second. A free weight for the belief without video does not help: it
gives the plain mix again. So small differences between systems must not be believed. The toy has no words before, which r6/silent uses to weight the clips; that may help.

**Ways to a false result**

1. **Foreign clips of unequal quality.** If webcam clips get webcam replacements, these disturb the language less than sharp ones do. "More guessing at webcams" can
   follow from that alone. Use the same mix of replacements for every clip.
2. **Guessing is not a fault.** An ideal reader guesses when it sees little. Only *more* trust in language than the evidence supports is a fault. Test: rank words by
   log p(with video) - b log p(without). A best b clearly above 0 means too much trust; about 0 means none.
3. **A criterion that cannot fail.** "Under 10% guessable" is passed by any language model, because common words are predictable.
4. **The outside model decides the size of the number.** Use two or three; the *order* of systems must not change.
5. **Different word pieces.** All systems need the same candidate words, plus "anything else".
6. **Hours of video.** Later systems saw more. See section 3.
7. **Clips seen in training.** LRS3 and YouTube talks are in most training sets. Prefer the open benchmark and Lombard Grid.

*My own error:* I told r6/silent that their first entropy bound for Lombard Grid was sound. It was not: the corpus avoids repeated sentences on purpose. They found it and corrected it.

## 3. Open lip readers, from their authors

Checked on 2026-12-24 by asking for page and size only. **Nothing was downloaded**, so "listed" does not mean "runs". Google Drive can still refuse for quota.

| System | Year | Labelled / unlabelled hours | LRS3 | WildVSR | Size | Terms | Status |
|---|---|---|---|---|---|---|---|
| [VTP](https://github.com/prajwalkr/vtp), public data | 2022 | 698 / 0 | 40.6 | 75.6 | 2.0 GB | **no licence stated** | direct from Oxford |
| VTP, more data | 2022 | 2,676 / 0 | 30.7 | 68.7 | 2.0 GB | **no licence stated** | direct from Oxford |
| [Ma et al.](https://github.com/mpc001/Visual_Speech_Recognition_for_Multiple_Languages) | 2022 | 1,459 / 0 | 32.3 | 58.4 | 0.19 GB | non-commercial | listed |
| [**AV-HuBERT Large**](https://facebookresearch.github.io/av_hubert/) | 2022 | **433 / 1,326** | 28.6 | 51.7 | 5.7 GB | non-commercial | **page asks "I Accept": the owner's decision** |
| [**RAVEn Large**](https://github.com/ahaliassos/raven) | 2023 | **433 / 1,326** | 27.8 | 52.2 | 1.8 GB | MIT | listed |
| Auto-AVSR (Hush has it) | 2023 | 3,448 / 0 | 19.1 | 38.6 | 0.9 GB | non-commercial | here |
| [**BRAVEn Large**](https://github.com/ahaliassos/raven) | 2024 | **433 / 1,326** | 26.6 | not found | 1.8 GB | MIT | listed |
| BRAVEn Large, more video, self-trained | 2024 | 433 / more | 20.9 | not found | 1.8 GB | MIT | listed |
| [**USR Large**](https://github.com/ahaliassos/usr) | 2024 | **433 / 1,326** | 22.3 | 46.4 | 3.8 GB | none seen in the repository | listed |
| [**USR 2.0 Large**](https://github.com/ahaliassos/usr2) | 2026 | **433 / 1,326** | 21.5 | not found | 3.8 GB | MIT | listed, **but refused for quota** at 03:25 UTC (coordinator) |
| USR 2.0 Huge | 2026 | more | 17.6 | not found | 7.1 GB | MIT | the same |
| FLARE Large (here) | 2026 | 4,966, see `r6_scout.md` | 15.9 | 36.9 | 4.8 GB | MIT | here |

Numbers are from the authors' repositories, the [WildVSR paper](https://arxiv.org/abs/2311.14063) and [USR](https://arxiv.org/abs/2411.02256), Table 12. The hours for
USR 2.0 are those of its data sets, LRS3 and English VoxCeleb2. MIT is what the authors put on the code; the training data are for non-commercial research.
USR 2.0's paper gives 73.7 to 82.4% on WildVSR for four systems read greedily: decoding alone moves these numbers a lot, so it must be the same for all.

**Two comparisons, not one**

- **Same data, new methods (the bold rows):** five systems over four years with equal hours. If bits rise with them, methods learned to see.
- **Same method, more data:** VTP with 698 and 2,676 hours, BRAVEn with and without extra video. This shows what hours alone buy.

Without USR 2.0 the bold comparison still runs from 2022 to 2024 (28.6 to 22.3%); without AV-HuBERT too, from 2023 on, inside one group.

The bold rows take about 17 GB; 47 GB were free here. Four of the five come from one group and share much code, so they are not independent families. VTP, Ma et al.,
AV-HuBERT and FLARE are. Oldest I found with weights: the 2020 [reproduction of TM-CTC](https://github.com/lordmartian/deep_avsr) (not by the paper's authors) and the
authors' [2018 model](https://github.com/afourast/deep_lip_reading) (58% on LRS2). Both were trained for LRS2.

## 4. The review a strict NeurIPS reviewer would write

> **Summary.** The paper measures how many bits per word lip readers take from the video beyond a fixed language model, and compares systems from 2022 to 2026.
>
> **Strengths.** A clear question. The known-answer tests and the bound on random sentences are rare in this field. Showing that the obvious estimator is biased is useful.
>
> **Weaknesses.**
> 1. *Novelty.* The quantity is conditional cross-mutual information, known from translation. Subtracting a recogniser's own language model is known from speech. The headline is known for visual question answering, and partly for lips.
> 2. *Is it the lips or the estimator?* "Without video" is never seen in training. The bits may measure how each model reacts to strange input.
> 3. *A lower bound is not the information.* A badly calibrated model gets fewer bits though it sees as much. Fitting two weights helps; is it enough?
> 4. *Confounds.* Systems differ in hours, size, word pieces and possibly in having seen the clips.
> 5. *Scale.* 258 clips and 55 people. Is the order of systems stable?
> 6. *So what?* If bits and words wrong rank systems alike, the measure adds nothing. If they differ, show that bits predict something words wrong cannot.
> 7. *One field.* The claim is general, the evidence is lips only.
>
> **Score: 4, weak reject.** I would raise it for a second field, equal-data comparisons, and a demonstration that bits predict a system's failure on new speakers or texts.

**Point 6 decides.** The strongest answer: *bits measured on ordinary clips predict which system fails when the texts become unusual*, better than words wrong do.

### Experiments that would answer it, cheapest first

| | Experiment | Answers | Needs |
|---|---|---|---|
| 1 | Known-answer checks: foreign video 0 bits; stronger language inside a system changes nothing; blur lowers the bits step by step | 2, 3 | this machine |
| 2 | Three systems we have, on the open benchmark (dev), with 2 or 3 outside models and people drawn anew | 5 | this machine |
| 3 | The same on Lombard Grid against the strict bound | 3 | this machine |
| 4 | **Changed texts:** Grid commands are nothing like normal English. Do bits on ordinary clips predict the order there better than words wrong? | **6** | this machine |
| 5 | The five equal-data systems | 1, 4 | this machine, slowly; five codebases to get running |
| 6 | Second field: speech recognisers with noise added in known steps. Sound has a dial that lips lack | 7 | this machine with small models |
| 7 | One architecture trained with 1x, 2x, 4x the video, and with 1x, 4x the text | 4, cause rather than comparison | graphics cards |
| 8 | A training goal that raises bits, and its effect on new speakers | 6, a method | graphics cards |

4 before 5: if bits predict nothing, the larger comparison is not worth its days.

## 5. The first question: a reader that explains the video

**Known**

| Part of the idea | Who | Read |
|---|---|---|
| p(lip features given phoneme and person) x language model, with one transform per person fitted by likelihood, also for the held-out speaker | [Almajai, Cox, Harvey, Lan 2016](https://ueaeprints.uea.ac.uk/id/eprint/63479/1/Accepted_manuscript.pdf): 12 speakers, about 1,000 words; the transform was the largest gain | full |
| that transform from the first reading, **without text** | [Thangthai, thesis 2018](https://ueaeprints.uea.ac.uk/id/eprint/69215/1/2018ThangthaiKPhD.pdf) | part |
| the limits of such transforms on lips | [Cox et al. 2008](https://www.isca-archive.org/avsp_2008/cox08_avsp.pdf): "often not sufficient" | part |
| the same for silent speech from muscle signals | [Wand & Schultz 2014](https://www.csl.uni-bremen.de/cms/images/documents/publications/WandSchultz_IS14_EMGSpeechRecognitionUnsupervisedAdaptation.pdf): 34.9 to 30.2% words wrong, new session of a known speaker | part |
| a person vector for unseen speakers from a generative model of lip features | [Kandala et al. 2019](https://www.isca-archive.org/interspeech_2019/kandala19_interspeech.pdf) | full |
| unlabelled lip video used through a text-to-lips model | [DualLip 2020](https://arxiv.org/abs/2009.05784) | full |
| neural generative recogniser with exact likelihood, for sound | [Ghosh et al. 2021](https://arxiv.org/abs/2107.00730): single phones, 77.6% against 72.8% right for Gaussian HMMs | full |
| learning from unlabelled signal by likelihood with a language model | [Berg-Kirkpatrick et al. 2013](https://aclanthology.org/P13-1021/): unknown printing fonts | full |
| neural noisy channel, better than direct models | [Yu et al. 2017](https://arxiv.org/abs/1611.02554), [Yee et al. 2019](https://arxiv.org/abs/1908.05731): text. The gain shrank with more paired data (Yu) | part |

**Revival:** the whole reader. **New at most:** a neural version for lips with an exact sum over texts, compared fairly with today's readers. I found none.

**Evidence against the hope**

- [Li et al. 2025](https://arxiv.org/abs/2512.25034) [full]: their shortcut is a feature *inside the picture*. Ours is in the order of words. Their result does not carry
  over by itself, and in their own toy the generative side loses when the true feature is noisy. Lips are noisy.
- [Chroma-VAE 2022](https://arxiv.org/abs/2211.15231) [part] says generative models alone do not prevent shortcuts. Fair warning: it tested p(x) p(y given x), not our form.
- [Fetaya et al. 2020](https://arxiv.org/abs/1906.01171) [part]: likelihood hardly cares about the label, because the label is worth a few bits and the picture thousands.
- [Merialdo 1994](https://aclanthology.org/J94-2001/) [part]: likelihood training on untagged text usually made a tagger *worse* unless little labelled text was available.
  [Cozman et al. 2003](https://cdn.aaai.org/ICML/2003/ICML03-016.pdf) [abstract]: why, when the model is wrong.
- [Klein & Manning 2002](https://aclanthology.org/W02-1002/) [part]: separate the model's **structure** from its **training goal**. In their tests the discriminative goal
  helped and the discriminative structure hurt. That is the mistake T2b could make.
- [Schölkopf et al. 2012](https://arxiv.org/abs/1206.6471) [abstract], in favour: unlabelled data should help when the label causes the signal, as text causes lip movement.

**T2b in a toy** (`eval/r7_scout_toy.py`, invented data): errors in % on the ruled word where the rule is broken.

| Rule holds in | generative, short view | discriminative, short | generative, **whole sentence** | discriminative, whole | whole, known prior inside |
|---|---|---|---|---|---|
| no rule | 12.5 | 13.0 | 13.4 | 16.3 | 14.0 |
| 90% | 12.4 | 12.9 | **16.3** | 43.4 | 19.7 |
| 100% | 12.4 | 12.9 | **58.8** | 59.4 | 59.6 |

At 100% only the short view protects. At 90% the generative form does help, but the best opponent comes close.

### Kandala and DualLip as opponents for learning a new mouth

- **Kandala et al.** Four unseen GRID speakers: 8.6 to 7.3% words wrong with the best variant. With the Gaussian variant: 8.3, 7.8, 7.7, 7.6% from 5, 10, 25 and 50 minutes.
  GRID holds about 50 minutes per speaker, so the largest amount probably includes the test clips; the paper does not say. *We would add:* the generative model reads,
  not only describes the person; much less video; separate clips. *To repeat:* a text-free person vector given to a discriminative reader. r6/subspace now has a simpler one.
- **DualLip.** With 10% paired GRID data: 24.8 to 6.3% words wrong by adding the other 90% unpaired. But the speakers are the *same* in training and test. *We would add:*
  new people. *To repeat, if the claim is made:* clips generated from text in the new person's manner, used to train the discriminative reader. Until then we must say it was not compared.
- **[User-dependent padding](https://arxiv.org/abs/2208.04498)** [part] is the published self-training opponent: 7.2% on the same four speakers without text, adapted on the test clips themselves.

**T3.** The pairs are chosen where the vote is wrong, so any second scorer with some independent information beats 50%. The plan has a discriminative reader of equal size
for comparison. The claim should need a win *over it*, not only over 50%.

## 6. Three other questions, if this one dies

No votes, no combinations. The relatives named are the ones I found; each question needs its own search before work starts.

**A. Are lookalike sounds really alike?** Textbooks say P, B and M cannot be told apart on the lips.
- *People:* [Files et al. 2015](https://doi.org/10.3389/fpsyg.2015.00878) [part] found most pairs inside one lip group told apart above chance (d' 1.10; one talker, 12 people). **They did not test P/B or T/D**; an earlier
  version of this document implied it.
- *People, on voicing itself:* two studies that seem to disagree. [Jerger et al. 2009](https://pmc.ncbi.nlm.nih.gov/articles/PMC2612128/) [the pilot in footnote 1 and the word list]: 20 adults, silent video, words starting with
  B, D, P or T: **65.0% right on voiced or not (45 to 80%), 50% is chance**, after practice with feedback; 90.5% on lips or not. [Hnath-Chisolm & Kishon-Rabin 1988](https://pubmed.ncbi.nlm.nih.gov/3220185/)
  [abstract]: six people; voicing was partly visible at the end of a word or syllable, **not at the start**.
- *The picture itself:* [Abel et al. 2011, "The Labial Viseme Reconsidered"](https://sites.socsci.uci.edu/~cjmayer/papers/abel_et_al_labial_viseme_reconsidered_2011.pdf) [full]: two talkers, movement measured from video by optical flow. P, B and M
  differ reliably. They conclude that "a machine system is surely capable" of using it, and did not build one. **Closest relative of our result.**
- *Timing alone* (`eval/r7_scout_timing.py`, Lombard Grid's own timings from the sound, no picture; pairs in the right order, 95% interval over 54 people): the letter's length gives B/P 86% (82 to 90) and D/T 83% (77 to 87); five
  timings together 92 and 96%. P lasts 41 ms longer than B on average, T 59 ms longer than D; one picture is 40 ms. The clip's length gives 49 and 47%, the order of recording 49 and 43%: no leak there.
  **This does not explain what FLARE does.** I first thought so. The coordinator checked: among letters whose lengths differ by at most 20 ms it is still right in 72.9% (66.4 to 79.4), and within one letter longer recordings hardly look more like P or T to
  it (53.1%, 48.2 to 58.1). Nor could I find the length in the outline of the lips: 49.4% for B/P (41.6 to 57.1), 46.5% for D/T (`r7_lip_timing.md`).
- *Machines:* B/P, D/T and Q/U are the most common confusions on [AVLetters](https://arxiv.org/abs/1904.01954) [part]. I found no test of voicing alone against chance.
- *How much data it takes:* with 54 people and 4 recordings per letter, a true 55% would be shown in a third of studies, 60% in 88% (simulated). Pooling B/P and D/T helps.
- *First experiment:* Lombard Grid, letters B/P and D/T, equal context. Train on 34 people, test on the others, with the picture front end and with plain pixels.
- *It dies if* the interval over people includes 50% for every pair. With so few letters per person, "no" would mean "not with this data".
- *Known afterwards:* whether the limit of lip reading is the mouth or the reader. This matters to deaf people, to phonetics, and to how private a silent video is.

**B. Is a hard-to-read person hard for everyone?** People agree on who is easy to lip-read ([Myerson et al. 2026](https://pubmed.ncbi.nlm.nih.gov/42628957/)
[abstract]). Nobody I found asks whether machines agree with each other, or whether it lies in the mouth or in the training data.
- *First experiment:* Lombard Grid, 54 people, the same kind of sentences. Rank people by words right in three independent families; compare the ranks; repeat after adapting to each person.
- *It dies if* the ranks do not agree beyond chance, or adaptation removes the differences. Then it is a matter of data, which is good news and worth reporting.
- *Known afterwards:* whether lip reading will always fail some people. This is a question of fairness for everyone who needs it.

**C. When speech goes silent, what is lost: the movement or the match?** Readers fail on silent mouthing. Either the mouth shows less, or it shows as much in another form.
[Published measurements](https://assta.org/proceedings/ICPhS2019Microsite/pdf/full-paper_832.pdf) [search excerpt] disagree on whether lips move more or less.
- *First experiment:* our own 128 silent sentences (`r6_silent.md`) were matched to their text 99% of the time while open reading failed. Turn both into bits per sentence, silent
  against voiced, with equal lists of candidates.
- *It dies if* the only data stay one person per condition. The set with many people aloud and silent (TaL) is blocked here and needs the owner's help.
- *Known afterwards:* whether people without a voice need better readers or a different way of mouthing.

My order: **A**, then B, then C. A is cheapest, its answer is interesting either way, and it uses only data we have. C matters most to Hush but lacks data.

## 7. What I did not do

- No lip reader was run and no weights were downloaded for this document. Both toys use invented data.
- Not searched well: work before 2000, books, papers behind IEEE pages, work in other languages. arXiv's search refused me part of the time.
- I could not list who cites Li et al. 2025: the citation service had nothing for it.
- The hours, words wrong and licences in section 3 are the authors' own statements.

## Attack on the third idea paper: "one steep curve" (24 December, before the results of its second test)

Paper: `r7_idea_people.md` on r6/cohort, 123f008. Numbers below: `eval/r7_scout_curve_check.py`, from that paper's own printed values; no new reading.

**Verdict: a rank relation, not yet one curve; and the sentence "strange people and blur lie on one curve" does not follow from these people.**

1. **The strange people are also the badly filmed ones.** W01 and W02 have faces 83 and 56 pixels wide, W03 is a dark picture (r6_cohort.md says so and says the cause was not studied). W04, webcam but with a large bright face, is read with 13% wrong.
   So "a strange mouth behaves like a bad camera" may only say "a bad camera behaves like a bad camera". Pixels alone are probably not it, since 40 across the crop cost S03, S04 and S07 nothing; compression and light remain. No person in the data is known to be hard *and* well filmed.
2. **Is x made from the errors?** Not directly: no recognized word enters it. But it is not independent either: same clips, same first stage, and the ruler is seven people *whom this reader reads well*. x therefore says "looks like the people this reader reads well",
   not "how much the lips give". Two unequal treatments: word borders come from the clean picture for blurred clips, from a trained model for W01 to W04, and from the untrained reader for the others. And y is from two models, x from one (the new plan corrects this).
3. **x cannot see some damage.** It standardizes the features per person and condition; the reader does not. A shift or a loss of scale common to all of a person's clips is removed from x and still hurts the reader. *My prediction, written before I saw any result:* low contrast lies **above** the curve (more words wrong than x says). That would be a fault of x, not a finding about contrast.
4. **More than a rank correlation?** Ten people: rank correlation -0.70. Without W01 to W03: -0.14 (seven people). For those seven the curve is 11.1 points off; saying the same number for everybody (their median, which the curve did not have) is 3.9 off.
   The curve sorts badly read from well read. Among the well read it predicts nothing in this run.
5. **x of a person is not stable enough for so steep a curve.** The paper's other run (all clips, twelve people as the ruler) agrees with this one only at rank correlation 0.50 over the ten. There W01 has 72.4 and 57% wrong, *above* S08, S09, S12, S06 and S10 (70.3 to 72.3, 11 to 22% wrong).
   In fairness, in that run the ten well-read people do line up (-0.75), so the relation is probably real; it is W01 that is out of line with them. (Out of line with the *people*: the blur curve has 50% wrong at 72.3, so W01 fits the curve and the well-read people at the same x do not. The two runs use different rulers, so their x values cannot be laid on one curve.)
6. **Seven of ten below, by 9.4 points on average for all ten: not one curve.** A curve fitted to one blurred person at a time leaves W01 to W03 8.5 to 13.8 points off and all ten 7.5 to 13.5. The limit of 15 was passed whichever person is taken, but it is as wide as the effect of one whole point of x, and the lean to one side was not part of the limit.
   Ask for the signed distance too. The left-over of 8.6 is partly an artefact: the logistic stops at 100 and three points lie at 105 to 117 (the new plan caps them). Speaking rate does not explain the errors (rank correlation -0.17, 13 people).

**What is published.**
- *Phone against word accuracy, across systems:* correlation 0.78 between phone and word errors over the systems of a Switchboard evaluation ([ICSI, 2000](https://www1.icsi.berkeley.edu/ftp/pub/speech/papers/isca00-sw.pdf); **search excerpt only, the file could not be fetched**). Systems, not speakers.
- *Per speaker:* phone errors beside word errors for varieties of English ([COLING 2022](https://aclanthology.org/2022.coling-1.628/), search excerpt only); no correlation found in the excerpt. Why speakers differ so much stayed largely open in [Goldwater and others 2010](https://nlp.stanford.edu/~manning/papers/goldwater10.pdf) (excerpt).
- *The shape of the curve:* the power law of Boothroyd and Nittrouer, and for recognizers [2407.16537](https://arxiv.org/abs/2407.16537) (method, limits and discussion read). It **already reports the weakness**: the exponent is not constant, it changes with the noise level, in people and in machines. A search did not find
  one network's phone separability against words wrong over speakers, nor damage and strange speakers compared on one curve. Four short searches: not evidence that there is none.

**What would make it worth a page.** (a) Hard but well-filmed people, or matched pictures: bring the well-read people to the same face size, light and compression as W01 to W03. If they are then read as badly, there is no strange mouth to explain. This is the first thing to do; it needs no new model.
(b) x with the reader's own scaling as well as standardized. (c) Signed distance per kind of damage and per person, beside "the same number for everybody". (d) Under the all-pairs x of the new plan: do W01 and well-read people still share the same x? If so, x alone cannot tell 57% wrong from 15%, whatever the curve.

## Attack on the grafting result (24 December, 06:25 UTC, before the reverse has a result)

Result attacked: `r7_alike.md`, third question, first way (main, 2345c26). **What stands without reserve:** with all four pieces from the partner letter FLARE leans to the partner (38%). Damage can only push towards 50%, so the letter lies in these 16 frames. **What does not yet stand:** that the *release* piece hands over a letter.

1. **Damage looks like evidence.** 7.3 points means 67.1 against 59.8, both above 50%. If a partner's release merely fits worse (a bigger jump at the cut), the reader becomes unsure, its order falls towards 50%, and the difference is positive without any letter in the piece. The same donor kind does not cancel this, because a twin fits better.
   *Test, from stored scores:* per recipient, d = score with the twin's piece minus score with the partner's piece, signed towards the recipient's letter, against its untouched score s. Mere damage gives d proportional to s, and **nothing at s = 0**; a letter in the piece gives d > 0 at s = 0 and also among the recipients that were read wrongly. Fit d = a + b s, interval of a over people. Beside it, the size of the jump at both cuts for twins and partners.
2. **The reverse has the same fault, more strongly, and it is being scored now.** It is compared with "all four from the partner", 38%. Damage pushes 38% up towards 50%: up to 12 points for nothing. Putting back closure or release (inside) makes two more cuts (four instead of two); before and vowel (at the edge) only move a cut. So the fault favours just the two pieces in question.
   *Rule I ask for before the table is made:* "enough" only if the order with this one own piece is itself wholly **above 50%**; between 38 and 50% it is undecided. *Clean test:* put in a piece of a same-letter recording against a piece of a **second partner-letter** recording: equal cuts.
3. **Other things a partner donor brings.** Counted from the codes over all possible donors, not only those drawn (`eval/r7_scout_donors.py`), same person and voice throughout: word before the letter equal in 20 and 23% (B/P, twins and partners) and in 25 and 24% (D/T); distance in the session 462 against 474 places (B/P), **408 against 575 (D/T)**; next digit equal in 9 and 6%, 14 and 9%. Only the first word differs much (38 and 27%, 42 and 17%), and it is far outside the pieces.
   So words around and voice explain little for B/P; loudness *inside* a voice and head position are not measured. *Test:* the same difference among donors with the same first word, and with the distance in the session matched. This matters more for D/T, where the release is not shown anyway.
4. **Where is the release?** The pieces are placed by the middle of the marked consonant, moved by one delay per person. For B/P the closure sits at the same place on *average* (55 and 57 ms), with a scatter of about one frame per clip; so "release" sometimes holds the last closed frame. *Test:* B/P again, placed by the closure seen in the picture (`eval/r7_lip_closure_times.json`, 416 clips). For D/T no such check exists, and T's marked sound is 63 ms longer: call it "40 to 120 ms after the marked place", not release.
5. **"The release, not the vowel" is not shown.** One interval excludes zero and the other does not, but their difference is 3.6 points (about -2.9 to 10.1 if independent). What can be said: the release differs from zero; before and closure are small. *Test:* the interval of release minus vowel over the same people.

**"Single pieces add up to half": which readings?** First, *the half is barely shown.* 22.6 - 11.1 = 11.5 points, roughly 0.2 to 22.8 at 95% if the five numbers were independent; they are not, so it has to be drawn over people. It is not an effect of the percent scale: turned into normal deviates the share is again half (51%). If it is real:
(a) *either is enough:* the same news stands in two pieces, and the own rest outvotes one strange piece; (b) *it lies in the join:* the way from release to vowel, or its speed, which every single graft cuts; (c) *a limit in the reader:* it discounts a piece that disagrees with its surroundings; (d) *damage* (point 1) hides part of each single effect.
The clean version of the reverse separates (a) from (b): under (a) one own piece is enough, under (b) no single piece is, but release *and* vowel together are. That pair (frames 1 to 9) is the one extra piece worth scoring. First look at the sum on the scores themselves (mean of d per piece, not percent of pairs), since evidence adds up there and shares of pairs do not.

**My order of work:** point 1 and the interval of the sum (stored scores, minutes); the rule of point 2 before the table; then release and vowel together. **If point 1 gives an intercept that holds zero, "the release carries the difference" must be withdrawn.** That would be against my own bet.

### My first test was too lenient (06:30 UTC)

The coordinator computed point 1: a = +0.22 for the release (0.10 to 0.34), mean d +0.26, and +0.15 where FLARE was wrong (r7_alike.md, d52e128). **That does not rule damage out. The fault is in the test I proposed.** The untouched score s is itself noisy, a noisy s flattens the fitted slope, and what the slope does not take
turns up as a. In a toy with *nothing but damage* (`eval/r7_scout_damage_toy.py`) the same table appears, +0.22, +0.26 and +0.14, if 17% of the spread of s is more than noise; with 37% it still gives +0.16. For the real scores the three readers agree with each other at only 0.35 to 0.41 within a letter, so noise of that order is possible.
*Repair, stored scores only:* slope = cov(d, z) / cov(s, z), with z = the untouched score of one of Hush's models for the same clip. In the toy that brings a back to 0.00 whatever the noise. Until then the release is "not settled".

### The two halves (plan in d52e128): sound where it says yes, with one hole

*Sound:* damage never carries a result past 50%, so "after, from the partner, wholly under 50%" is the clean proof that the rejected slope was not. *The hole:* the one cut lies between frame 0 and 1, in the middle of the opening movement, in **both** halves. If the news is in that movement, both halves lose it and land near 50%, and the plan would read "both halves matter".
Three additions, before scoring: (1) if both hold 50%: "not settled; the news may lie in the cut", never "both matter". (2) The same two halves from the *twin*: they show what the cut alone costs; if a twin half is not itself wholly above 50%, that half could not have shown anything. (3) If the first round is not settled, one second round with the cut two frames earlier
(between -2 and -1), where the mouth is still closed, so that closure, opening and vowel stay together; this also takes care of the scatter of one frame. Nothing else after that.

## Last call on the main sentence, and the GRID replication before any score (24 December, 07:10 UTC)

**The sentence** ("seen in the 360 ms from the opening of the lips into the vowel", FLARE only). The result stands; no objection to its core: 42.5% (37.6 to 47.2) with the partner's second half cannot come from damage. Three words to change: (1) for D/T the lips do not open, the tongue does, and the place was not checked: "from the release";
(2) "seen in" must not become "only in": the first half was compared with 50%, not shown to be empty (62.0 against 66.5); (3) B/P alone holds 50.5, so the sentence is about the two pairs together. Offered: *"In clearly spoken letter names FLARE takes the difference (B/P and D/T together) mainly from the 360 ms that begin at the release of the consonant."*

**The replication** (`r7_alike_grid.md`, 685e3b1 on r6/corrector). Checked with `eval/r7_scout_grid.py` on file names and the authors' word times; no video opened.

1. **The same first word is not enough in GRID.** Among its same-first-word pairs of one person, the *other* words still give the letter away: colour, word before, digit and last word together order B/P in 90% (87 to 92) and D/T in 83% (67 to 96), learned on other people. By design a first word, colour and word before belong to few letters.
   The readers never trained on GRID and the foreign videos take language off, so this need not hurt; but the word before and the digit after *touch* the letter on the lips, and that is sight, which no foreign video removes.
2. **D/T has no same-first-word pair at all in 9 of 33 people,** so the main number would silently rest on 24 people.
3. **A better choice of recordings, same cost.** Word before (4) x digit after (10): in every person at least 22 of the 40 cells hold all of B, P, D and T (median 25). Take 20 cells by hash and in each cell one B, P, D and T: 80 recordings per person, 2,640 in all. Then both neighbours are *exactly* balanced (50.0%), all 400 pairs of a person may be used, and all 33 people count.
   What stays uneven: the first word (74% B/P, 81% D/T) and, for B/P, the colour (62%); D/T's colour is balanced too. So: main number = all pairs in the cells; beside it the same-first-word pairs; and one direct check, *within one letter*, does s rise with what the first word and colour say? If that holds zero, the giveaway is not used.
4. **"Do people differ" can hardly be found as planned.** With at most 5 per first word a true spread of 10 points between people is found in 22% of cases, of 15 points in 72%. With the 20 cells: 92% and 100% (5 points: 32%). (Invented scores, equal spread; halves split by cell.)
5. **The clip-length control probably cannot fail:** the clips are cut to about 3 s whatever is said. Replace it by the letter's length from the word times: by sound, it orders B/P in 76% and D/T in 79%. That is a description, not a fault, as in Lombard Grid.
6. **A trap in the archive:** in `alignments.zip` 19 of the 33 people have *another number* than in the video zips (video s5 is alignment s6, video s10 is alignment s13, and so on). Match by sentence name, which occurs for one person only.
7. **Compare with the right number.** Lombard Grid with the same person and first word gave 75.0% and 75.0% (FLARE), not 69 to 74%.
8. **No grafting here now.** GRID has word times only, so neither the 85 ms delay nor the place of the closure carries over. If wanted later: B/P only, the closure read from the picture, the person's delay measured on the other words with B and P. Donors would then come from the same cell or its neighbours.

## Attack on the GRID repetition, FLARE's part (24 December, 10:15 UTC)

Attacked: 82.5% (80.2 to 84.7), 33 people, `r7_alike_grid.md` at f967c01 on r6/corrector. Used: its printed numbers and code, file names, file sizes, the authors' word times (`eval/r7_scout_grid_check.py`) and their paper (in the same Zenodo record). No new reading. **Verdict: stands, with the words below.**

- **Rule kept.** Plan 2 is commit 625423a, 07:11 UTC; choice, main number and controls in the code are unchanged since. The length tables were added after the result and are marked so.
- **(1) Order.** The files' times only follow the alphabet, so they say nothing about the order of recording, and the paper does not state it. A drift tied to the sentence's name would show between first words, and it does not help: same first word 84.1%, same cell 85.1%, and within one letter the score runs slightly *against* what first word and colour say (-0.10).
  That is not "zero", as the plan asked, but it can only lower the 82.5%. A likely reason is the noise of the foreign mean, which holds the expectation and is subtracted.
- **(2) Cuts.** None by letter. Every clip is the authors' 3-second window (75 pictures), found by the loudness of the *whole* sentence; the app's crops use the face only; whole clips are scored; the word times enter nothing but the length tables.
- **(3) Coding.** File size orders 51.6% (B/P) and 51.4% (D/T), the start of the letter 48.4 and 48.9%, its place in a group of 12 pictures 48.7 and 50.7%; the intervals of all six hold 50%. (12 is ffmpeg's usual group; the real one was not read.)
- **(4) Neighbours.** Word before and digit after are 50.0% exactly. The digit is *spoken* a little shorter after P (45.7%) and the word before a little shorter ahead of T (42.8%); that is speech, it comes from the consonant, and it is far too small for 82.5%.
- **(5) Unnatural clarity.** Less than feared: the talkers were told to speak in a natural style and fast enough for 3 seconds. They are still letter names in a fixed sentence.
- **Language.** Foreign videos alone 51.6% (50.1 to 53.0): a trace, 1 to 3 points at most.
- **Length.** By the word times it orders 68% (B/P) and 78% (D/T) here. Among letters of equal length FLARE keeps 80.9%, against the length 75.7%. So "not merely the length of the letter" is right. "Length helps only a little" is not: 75.7 against 85.6 is ten points.

**What cannot be closed: training data.** GRID is old, famous and copied everywhere. Neither FLARE's paper nor the web sets it used rule GRID out. That the score does not follow GRID's grammar speaks a little against it. No stored score can settle it, and Hush's two models cannot either, because they share web sets with FLARE.

**Words that must stay:** (a) "repeated with other people and another camera, *same reader, same kind of sentence*"; (b) not "GRID is higher than Lombard Grid": the choice of recordings differs, so 82.5 and 75.0 are not two values of one measure; (c) "people differ" is not decided (+0.33, -0.03 to +0.65); (d) letter names, not words in speech; (e) after Hush's two: three readers, not three proofs.
Offered: *"Repeated on GRID with 33 other people and another camera: FLARE orders B/P and D/T rightly in 82.5% of pairs (80.2 to 84.7), every single person above chance, with the words on both sides of the letter exactly balanced. It is not merely the length of the letter. Whether GRID clips were among FLARE's web training videos is not known."*
**What would kill it:** the statement of a source that GRID was in the training data, or a balanced recording of new people, made after the readers were trained, that holds 50%.

## Attack on the plan "Two halves on GRID", before any score (24 December)

Attacked: `r7_halves_grid.md` at 2080fb8 on r6/corrector. Counted from names and word times (`eval/r7_scout_halves_check.py`); no video, no score seen. **The plan is sound: its yes rests on "wholly under 50%", which damage cannot give, and it fits no slope. Two changes and three rules before scoring.**

1. **The letter is short, and "after" reaches into the digit.** A letter lasts 5 to 6 pictures here (B 5.0, P 5.8, D 5.0, T 6.0 at the median); in 98 to 100% it is over before picture 9. So "after" (1 to 9) carries three or four pictures of the *next word*, and as planned the donor says another digit there in 91% of cases. Twin and partner share the fault, so it cannot give a false yes;
   it blurs both and can hide a true one. *Change:* choose the donor cell per half. For "after" and "late" a cell with the **same digit** (exists for 80% of the clips; else as planned), for "upto" one with the **same word before** (exists for all). Twin and partner still come from one cell. No extra reading.
2. **The late control begins too late to test this.** From picture 10 on the letter is long over. *Change:* begin it at the first picture after the letter ends in the clip and both donors, without the floor of 10. It then covers the pictures 6 to 9 that "after" also replaces, and shows that the turn does not come from the next word.
3. **Is frame 0 the same place for B and for P?** The picture check puts both letters into one median. If the word times start P a little later or earlier than B, a partner's film is shifted against a twin's, and a reader could follow the *shift*. The word times give no hint of it (silence before the letter differs by 0.01 +- 0.04 pictures), but they come from sound.
   *Rule:* before scoring, print the *mean* distance of the most closed picture from frame 0 for B and P apart, and their difference with an interval over people. Whatever it is, show the main table once more for clips where recipient, twin and partner are all closed within one picture of frame 0 (stored scores). If only the full table says AFTER, the verdict is "not settled".
4. **There is no word for failure.** If "after" from the partner lies wholly *over* 50% while its twin does too, Lombard Grid's result is **not repeated**; that must not read "not settled".
5. **Print the number of clips per variant** and letter. Grafts that do not fit are dropped; if that falls on one letter, it must be seen.

*Said, not to be changed:* frame 0 is the most closed picture, not the release; the lips may open one or two pictures later. Write "from just after the closure". And a turn says that the news is in that film, which includes when the letter ends and the digit begins: length is not excluded by this test (the tables with letters of equal length speak to that).

## Attack on "what in the picture" on GRID (Follow-up B), before any region is scored (24 December)

Attacked: `r7_halves_grid.md`, Follow-up B, f6baf4c on r6/corrector. Read: plan, code, the printed results before it. No score of a region exists. **Test (a) is safe. Test (b) is not, and needs one more reading per clip.**

1. **"Damage moves the order towards 50% and never past it" is false for (b).** That holds only if nothing else in the clip knows the letter. Here the frames up to the closure and after picture 9 stay the clip's *own*, and the plan's own table says that the first of them know something (the partner's film there costs 4 to 5 points in all three readers). If a patched mouth is so odd that the reader makes nothing of pictures 1 to 9,
   it falls back on the clip's own rest, and the order lies *over* 50% with no own lips needed. Then (b) says yes from damage alone, and "carries the letter" loses half its ground. (a) is safe: only the partner's film can bring the partner's letter.
   *Remedy:* one more variant, **blank**: pictures 1 to 9 all replaced by the clip's own picture 0 (mouth closed, no donor). Its order is what the rest of the clip knows. (b) then needs "everything but the region from the partner" wholly over 50% **and** wholly above *blank*, person by person, at the same 99.17%. 13 readings instead of 12.
   If blank itself holds 50%, the old rule was right all along and nothing is lost.
2. **Two verdicts have the wrong names.** (b) shows that the clip's own region *holds* its letter against everything else from the partner; it does not show that the region is *needed*. Say "holds it, does not turn it" for (b) only, and "outweighs all the rest, both ways" for (a) and (b). "Turns it, not alone" for (a) only should be "turns it; whether it also holds it is not shown".
3. **One box for 33 mouths.** The box comes from the average of 400 crops. In a person with a larger or lower mouth the lower lip hangs into "below", and "below turns it" would be the lip. *Without reading:* per person, the rows where the picture moves by more than 8 grey levels; print how many people leave rows 36 to 55, and show the table once without them. If a verdict on "below" or "rest" lives only with them, it is "not settled".
4. **"Lips" is more than lips:** the box holds teeth, tongue and the dark of the open mouth. Write "the mouth (lips and what shows between them)".

Not attacked: donors, seam, correction for six tests, the table by opening (described only). The main results (AFTER for FLARE and Hush second) are not touched by point 1: a turn below 50% can only come from the partner's film.
