# Human and machine together: a channel whose sender learns

Question (round 7, second line): the speaker wants to be read, sees the result and can change. What is the right theory of a channel whose sender learns too, and what reader follows from it?

## Answer: nothing here survives as a new principle

**The theory exists.** Reader and speaker minimise one error together; brain-computer interfaces have worked this out. In the ideal case a well chosen fixed reader and a learning speaker do as well as two that adapt to
each other (Merel 2015); who should move, how fast, and when the pair settles has a game theory and a test with people (Madduri, 2020 and later). Learning with cooperative users is a branch of machine learning (Levanon and
Rosenfeld 2022). Feedback codes were built into an interface for writing in 2011 (Omar). I looked for what they leave open for lips and tested the three best candidates. Only the second leaves anything:

| | Idea | Published before | Own test | Left |
|---|---|---|---|---|
| 1 | Judge a reader by its slope: evidence gained per effort of the speaker, read off passive recordings | parts, in motor learning and neural networks | **dead**: failed on size, and its one good number did not repeat | nothing |
| 2 | Read the *change* between a misread take and its repeat | mostly (Soltau 2005) | toy only: +0.2 to +0.6 points if the reply is as large as the noise (real sizes unknown) | a small gain for a new user who exaggerates strongly |
| 3 | Care is a message: words mouthed with care are the ones a listener would not guess | yes for typing (2014), in theory (2014) | **dead**: +0.1 and -1.9 points | nothing |

My advice: do not start a round on any of them. One measurement is worth keeping: *people who were pushed moved their lips by 0.6 to 1.3 of their usual spread more, and three modern readers gained next to nothing from it* (+0.02 nats
per word, on two separate sets of sentences). For Hush this means: telling users to mouth more strongly should not be expected to help by itself. Loud noise is not the same as being asked to be clear, and these people spoke aloud.

## 1. Judge a reader by its slope, not by its error

**Principle.** A reader for a cooperating speaker is a system with a response function: how much does its evidence rise when the speaker pushes? As in linear response theory, that response could be read off the spontaneous
fluctuations between ordinary takes, before anyone has been asked to help.

**Why today's systems do not do it.** All lip readers are trained and ranked by average error on people who are not trying. Two readers with equal error may differ in how far a user can carry them.

**Nearest relatives.** Spontaneous fluctuations along the task's direction predict how fast a network learns (Kurikawa and Kaneko, arXiv 2409.13597, Nature Communications 2025), and natural variability of movement predicts how fast
people learn (Wu et al., Nature Neuroscience 2014). Monkeys learn decoders that fit their natural activity patterns and not others (Sadtler et al., Nature 2014). Body-machine interfaces take their map from the main directions
of a person's free movement (De Santis and Mussa-Ivaldi 2020). That offline accuracy predicts poorly what users reach is a standing remark in that field. *Not found:* readers of speech compared by this slope, or the slope predicted
from passive recordings and checked against a real push. That is an application, not a principle.

**What it would give others:** a way to choose between interfaces (hands, muscles, brain) from recordings alone.

**The experiment, done** (Lombard Grid, 54 people, same sentences in quiet and with 80 dB of noise on headphones; plan below, fixed first). It had to predict each person's gain with a correlation of 0.3 and the mean gain better than
"no change".

| | Hush 1 | Hush 2 | FLARE | Mean of the three |
|---|---|---|---|---|
| Change of evidence per word when pushed (nats) | +0.02 | +0.03 | +0.02 | +0.02 (+0.01 to +0.04) |
| Predicted from quiet speech | +0.05 | +0.05 | +0.07 | +0.06 (+0.05 to +0.07) |
| Correlation over people | +0.13 | +0.39 | +0.33 | +0.42 (+0.17 to +0.63) |

It fails on size: the prediction is three times too large, worse than predicting no change. The gap between two readers, which is what one would use to choose, had its sign predicted in 56% of cases (my mark was 60%).

*The one good number did not repeat.* On 16 other sentences of each person (846 pairs, 53 people, slope taken unchanged from the first set) the correlation was +0.19 (-0.11 to +0.44), where 0.3 and an interval without zero were asked. The plain amount of extra
movement did as well (+0.19). The mean change was again +0.02 (+0.01 to +0.04), and again overpredicted (+0.05). One reason: how much a person gains is hardly a stable trait here; the true changes on the two sets of sentences
correlate at only +0.17 (-0.13 to +0.45). So this data could not have carried a per-person prediction well, but the error in size stands on its own, twice.


**A tempting story that is not shown.** On the same recordings a simple reader of 2018 trained on quiet speech rose from 41.3 to 45.9% of letters and digits right when people were pushed, and one trained on pushed speech reached
51.0% (Marxer et al. 2018). So the help is in the picture. Are modern readers deaf to it because they learned to ignore how people speak? On the letter alone (25 choices, about 28% not clearly read) ours gain 0.7 to 2.7 points of clips,
with intervals from about -3 to +5. Relative to the errors left that is close to the reader of 2018. And too much invariance as a fault of networks is published (Jacobsen et al., ICLR 2019).
*What would kill that story too, in under three hours:* train the same small reader on quiet speech with and without strong variation of mouth size and speed; if the slope under noise does not fall by half, it is wrong. I do not expect enough from it to recommend it.

## 2. The reply to a mistake is a direction

**Principle.** A repeat after a shown error is not a second copy of the word: it is pushed away from the wrong word. The difference of the two takes therefore points from the wrong word to the right one, and everything constant in the
face and the camera cancels in it, as in a differential measurement.

**Why today's systems do not do it.** They read the repeat on its own or average the two (`r6_retake.md`).

**Relatives.** Soltau's thesis (Karlsruhe 2005, chapter 5) has the principle for sound: a correction inverts the features that separate the spoken from the recognised word; 51% of the predicted changes occurred, 15% went the wrong way. He also
decoded with it: errors on the repeats fell from 21.5 to 19.4% using the recognised word, and to 17.0% knowing the right one. Levow (1999) and Zweig (2008) model repeats; robots learn aims from the change a person makes (Losey et al.).
*Left:* reading from the change alone, where the person's offset is unknown.

**Toy on invented data** (`eval/r7_together_reply_toy.py`; replies follow Soltau's counts). Right after misreading and repeat:

| Size of the reply | Known words of this person | Both takes | Both, reply understood |
|---|---|---|---|
| as large as the noise | 0 / 3 / 100 | 38.4 / 75.7 / 87.7% | 39.0 / 75.9 / 87.9% |
| twice | 0 / 3 / 100 | 41.4 / 78.0 / 87.0% | 44.2 / 79.5 / 88.3% |
| four times | 0 / 3 / 100 | 46.0 / 75.4 / 81.9% | 58.0 / 82.9 / 89.1% |

So it matters only when people exaggerate strongly. **What could kill it on real mouths:** nothing we have. No data here holds a person answering a misreading silently. It needs about 100 real corrections by the user: it dies if knowing the wrong word
improves the reading of the repeat by less than 3 points beyond both takes together.

## 3. Care is a message

**Principle.** A speaker who knows what a listener expects spends effort where the listener would guess wrong. So effort measures surprise, and tells the reader where not to trust its language model.

**Relatives, which cover it.** Bergen and Goodman (2014) have the theory (stress as buying less noise). ForceType (Weir et al., CHI 2014) built it for typing: pressing harder weakens the autocorrection; corrections fell from 19.5 to 10.9%
and writing was over 20% faster. That surprising words are longer in speech is well known (Clark 2025 and others).

**The experiment, done** (258 clips, 55 people, stored lists; `eval/r7_together_care.py`): **dead by both marks.**
- Words are not longer where Hush's language model finds them unlikely: -0.15% per nat (-0.90 to +0.50) at equal length and rarity. Choosing sentences with it: +0.1 points (-0.3 to +0.5), where 0.5 points of gain were asked.
- If a speaker deliberately marked the fifth of the words Hush finds least likely, with 10% of the marks wrong: -1.9 points (-2.6 to -1.3), where 2 were asked. And -1.6 of that comes from knowing how many words were said.
- *Limits:* the choice was among ten stored sentences only, the lengths come from a rough alignment, and conference speakers do not know Hush's language model.

## Thrown out after reading, not tested

- *Teach the person instead of the network* (use the other half of the gradient): algorithmic recourse, done for body poses (CARE, WACV 2024). *Steer the speaker by altered feedback:* done for vowels (Parrell and Niziolek 2020).
- *Pick words the reader can see:* done for noise (Chingacham et al. 2021). *Good guessing makes speakers careless:* close to what is known of typing with autocorrection (Banovic et al. 2019); testable only over weeks with people.

## What was read

Read by me, the parts that matter: Soltau 2005 (chapter 5), Marxer et al. 2018 (study on lips), Weir et al. 2014. Read in part (abstract, introduction, statements used here): Merel 2015, Levanon and Rosenfeld 2022, Kurikawa and Kaneko, Wu 2014, De Santis 2020,
Jacobsen 2019. **Known only from search summaries:** all others named here, among them Madduri, Omar, Sadtler, Bergen and Goodman, Levow, Zweig, Losey, CARE, Parrell, Chingacham, Clark, Banovic. About 20 searches in one evening are not proof that something is new.

Links: [Soltau](https://d-nb.info/1001657659/34), [Marxer](https://eprints.whiterose.ac.uk/130687/8/1-s2.0-S0167639317302674-main.pdf), [ForceType](http://darylweir.com/assets/uncertaintext.pdf),
[Merel](https://journals.plos.org/ploscompbiol/article?id=10.1371%2Fjournal.pcbi.1004288), [Madduri](https://www.biorxiv.org/content/10.1101/2024.05.23.595598v1.full), [Levanon](https://arxiv.org/abs/2202.04357),
[Omar](https://static1.squarespace.com/static/53d016d6e4b0e86a1a65f38a/t/55fe1c04e4b031e03bb1eef5/1442716676204/Omar2011.pdf), [Kurikawa and Kaneko](https://arxiv.org/html/2409.13597),
[Wu](https://groups.seas.harvard.edu/motorlab/Reprints/Wu%20et%20al.%20-%202014%20-%20Temporal%20structure%20of%20motor%20variability%20is%20dynamic.pdf), [Sadtler](https://pmc.ncbi.nlm.nih.gov/articles/PMC4393644),
[De Santis](https://zenodo.org/records/3823928), [Jacobsen](https://arxiv.org/abs/1811.00401), [Bergen and Goodman](https://cbmm.mit.edu/publications/strategic-use-noise-pragmatic-reasoning),
[Levow](http://faculty.washington.edu/levow/papers/ESCA_99/spoken_corrections.htm), [Zweig](https://www.isca-archive.org/interspeech_2008/zweig08_interspeech.html), [Losey](https://arxiv.org/abs/2107.02349),
[CARE](https://openaccess.thecvf.com/content/WACV2024/papers/Dittakavi_CARE_Counterfactual-Based_Algorithmic_Recourse_for_Explainable_Pose_Correction_WACV_2024_paper.pdf), [Parrell](https://pmc.ncbi.nlm.nih.gov/articles/PMC7948141),
[Chingacham](https://arxiv.org/abs/2107.08337), [Clark](https://onlinelibrary.wiley.com/doi/10.1111/cogs.70134), [Banovic](https://dl.acm.org/doi/10.1145/3338286.3340126).

---

# The plans, as written before the results

*Plan, written on 2026-12-24 at about 04:20 UTC, before any number below was computed. The ideas and the literature follow when they are ready.*

**Test S (slope).** Claim: for a sender who can move, a reader should be judged by how much its evidence grows per unit of the sender's effort, and that slope can be read off recordings in which nobody tried to help:
from the small, unintended differences between takes, as the response of a physical system to a push follows from its spontaneous fluctuations. Data: Lombard Grid, 54 people, the same 50 sentences each in quiet (free)
and with loud noise on headphones (pushed).
- Movement per clip: five numbers from the face landmarks (lip opening: mean and spread; mouth width: spread; speed of the lips; duration), scaled by face size. Evidence per clip: the log-probability a reader gives the true word
  against the other words the fixed grammar allows, mean over the six words. Readers: both Hush models and FLARE, each alone, untrained.
- Slope: regression of evidence on movement over the *quiet* clips only, within person, with the words' own effects taken out. Prediction for a person: slope, estimated without that person, times that person's change of movement.
- **It dies if** over the 54 people the correlation of predicted and true change of evidence is below 0.3 for the mean of the three readers, or if the mean change is predicted worse than by "no change".
- Second question, not deciding: is the change of the *gap* between two readers predicted (sign right for more than 60% of person-pairs-of-readers)?
- Expected: near the limit; I would not be surprised by a clear failure. 80 dB of noise may change how people move in ways that quiet speech never shows.

**Test D (care).** Claim: people take more care with words a listener would not guess, so how carefully a word was mouthed says how much to trust the language model there. Data: open benchmark dev (258 clips, 55 people), sentence
lists already stored, no new reading by any model of new clips.
- (a) Within words of the same length and frequency, is a word longer when Hush's own language model finds it less likely in its place? (b) A score for candidate sentences from that relation, fitted on other speakers: words wrong.
  (c) The best case, a sender who deliberately marks each surprising word, with 10% of the marks wrong: words wrong.
- **The natural form dies if** (b) gains less than 0.5 points. **The deliberate form dies if** (c) gains less than 2 points.

**Second look at test S, plan written at 05:20 UTC after the first result.** The first result (854 pairs, 16 sentences per person): correlation over people +0.42 (+0.17 to +0.63), above the limit; but the mean change was predicted
three times too large (+0.06 against +0.02), worse than "no change", so test S failed its rule. (At a crash after 656 pairs I had seen +0.25.) Is the correlation real? 16 other sentences of each person, the slope taken unchanged
from the first set. It is real if the correlation is above 0.3 again and its interval excludes zero; and it is only interesting if it beats the plain amount of extra movement as a predictor. This cannot undo the failure in size.

**Result of the second look:** correlation +0.19 (-0.11 to +0.44): not real by the rule above.
