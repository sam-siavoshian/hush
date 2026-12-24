# Look-alike words in fluent speech: which data, how many, and how to keep language out

One page for the coordinator, 2026-12-24. Paper only: no video was read. Counts from `eval/r7_word_pairs.py`, which prints numbers and no texts.

**Question.** Finished lip readers tell the letter names B/P and D/T apart in 72% of the pairs. Do they also tell *bill* from *pill* and *feed* from *feet* in ordinary talk?

## How many words are needed

Simulated with people of different strength, intervals over people, 95%:

| People x words | Half width | Shown if the truth is 55% | 60% | 70% |
|---|---|---|---|---|
| 40 x 3 = 120 | 10 points | 18% of studies | 49% | 95% |
| 55 x 4 = 220 | 7 | 26% | 73% | 100% |
| **55 x 8 = 440, or 100 x 5 = 500** | **5** | 52% | 96% | 100% |
| 100 x 8 = 800 | 4 | 68% | 100% | 100% |

So **about 500 words for +-5 points**, and for each position (start, end) separately. More people help more than more words of the same people.

## Which data hold them

A usable word becomes *another common word* when only the voicing of its first or last stop changes. Small words (to/do, but, at, good/could ...) are kept apart: they are weakly spoken.

| Set | Words | Start, full words | End, full words | Small words, start / end |
|---|---|---|---|---|
| open benchmark, dev (counted) | 3,320 | **71** (33 speakers) | **96** (39 speakers) | 216 / 110 |
| r6/opentrain, 36 held-out talks, 559 clips | about 7,200 | about 150 | about 210 | 470 / 240 |
| **r6/opentrain, all 3,341 clips** | about 43,000 | **about 920** | **about 1,240** | 2,800 / 1,420 |

The two lower rows are *estimates*: dev's rate per clip applied to the number of clips. The texts are on r6/opentrain's machine; the script gives the true count there in seconds (`PYTHONPATH` with the packages `cmudict` and `wordfreq`; its input needs
`speaker`, `text`, `kind`). Counted with partners of at least Zipf 3.0; at 3.5 dev keeps 61 and 77.

**Proposal: all clips of r6/opentrain.** The readers under test are finished and never saw our split, so "training" and "held-out" mean nothing to them. Only that set is large enough. Leave out what other studies hold in reserve. Dev and report stay untouched.

## Keeping language out

1. **Do not look for sentences where language does not decide.** That would throw away most words and favour odd sentences. Compare *evidence* instead, as in the letter test: e = log p(sentence | own video) - mean of log p(sentence | 8 foreign videos), for the true
   sentence and for the one with the partner word; s = e(voiceless) - e(voiced).
2. **Never count "the true word wins".** A reader that likes T would look good, because T-words are more common. Count pairs across sentences: is s higher where the voiceless word was *said*? Such pairs within one kind of place only (B/P with B/P).
   Few people have both kinds (14 of 33 in dev), so pairs must go across people, after taking off each person's mean from foreign videos.
3. **Check that it worked:** (a) the same number with one foreign video in place of the own one must be 50%; (b) three groups by how strongly an outside language model prefers one word: the result must not depend on the group.

## What to fix before anyone looks

- **Two main numbers: start and end, full words**, each at 97.5%. Small words, sounds and webcam against studio are shown, not decisive.
- **Expect less than 72%.** Letter names are clear and stressed. In English the start of a word carries the puff of air only when stressed. The [1988 study with people](https://pubmed.ncbi.nlm.nih.gov/3220185/) (abstract) found voicing visible at the end, not at the start.
- **Leave out ends where T and D merge:** before a vowel in the next word ("feed it", "feet are") both often become the same quick tap. After S there is no contrast (spill): the script's swap needs the stop to be the first sound, so these are not counted.
- **Positive control:** pairs with another place, same method (big/dig, pie/tie). If these are not clearly above 80%, the videos are too poor and nothing is concluded.
- **Few lip sounds at the end:** in dev 90 of the 96 end words are T/D. So the end result is about T/D only.
- **Seen in training?** FLARE learned from web video. Talks from FOSDEM's own server are unlikely to be in it, but talks are also put on video sites. Show the result for the oldest and the newest talks apart.
- **Texts** come from sound recognisers that agreed. Their mistakes are about sound, not lips, so they lower the number but cannot raise it.

**Cost.** Per usable word 2 texts x 9 videos. Texts share the video's encoding, and foreign encodings can be reused, so it is about one reading of each clip plus cheap scoring.

**What would be known afterwards.** If yes: the textbook limit of lip reading does not hold for machines in real speech, and part of today's errors is not forced by the lips. If the interval holds 50% at +-5 points: the letter result is about clear letter names, and we say so.

## Added with the script (`eval/r7_words.py`), before any clip was scored

**A leak this page had missed.** Taking off the foreign videos removes language only if a reader leans on language equally much with the right and the wrong video. It need not. In the letter test that did no harm, because the letters are nearly random; in real speech
language knows the answer. In a trial on *noise* instead of video, FLARE preferred the voiceless word by 6.1 where it was said and by -9.5 where it was not, from the sentence alone. Two remedies, both in the script:

- The part of the score that grows with the reader's own language preference is fitted among words of the *same* truth and taken off. On invented scores a reader that sees nothing but leans on language 1.6 times as much looks right clearly above chance without this, and falls to 50% with it.
- A second null: **the person's own video with only the tested word hidden** (its pictures frozen, 0.1 s more on each side). All language and all else stays; only the sight of the word goes. It must hold 50%.

**Rules, fixed now**

1. *The reader that counts:* FLARE Large if the machine has it, else Hush's main model. The others are shown. Never weights trained by r6/opentrain.
2. *Yes,* for starts and ends separately: the whole 97.5% interval above 50%.
3. *Void,* nothing concluded: the control (another place: big/dig, map/nap) is below 80%, or one of the two nulls does not hold 50% at 95%.
4. Otherwise *not shown*: "smaller than the upper end of the interval".
5. Full words with partners of at least Zipf 3.0; number words left out (FLARE writes digits); T and D at the end left out before a vowel. Small words, places, talks and films, and three groups by language are shown and decide nothing.
6. Left out: the open benchmark's reserved people, the "held" part, people of other studies.

With two nulls per position, each tested at 95%, a good run is called void by chance in roughly one case in ten. That is accepted.

**What it stores and prints:** numbers only. The stored lines carry clip names and scores and stay on the machine; the table has no clip names.

## Counts, and the portion that is scored (24 December, before any clip was scored)

r6/opentrain counted: 6,217 clips, 504 people; starts 2,063 (lips 782, tongue tip 688, tongue back 593), ends 1,670 (tip 1,475, back 155, lips 40); controls 3,453 and 2,211. My estimate above (920 and 1,240) was for its first 3,341 clips.

**Scored are 800 words and 400 controls per position,** to save machine time. The choice is made by the script (`portion`), by a hash of clip and word, never by a score; controls come first from clips that are already in. Foreign videos are taken from the same clips. Small words are not scored.
The result about ends is almost only about T and D. Per place, 40 lip words at the end say nothing and will not be quoted.

**What 800 words can show.** Roughly, before the spread between people: 97.5% interval +-4.6 points. A true 56 to 57% is found four times in five; "not shown" therefore means "below about 55 to 57%", not "nothing there".

**Two guards, because the first version assumed the full set:** every stored line carries the mark of its choice of words, and the table refuses a file made for another choice or a file that is not finished. An outside choice could have paired scores with the wrong words without a sound.

## First table: void, and why (24 December, 07:10 UTC)

r6/opentrain read the table once (FLARE, 800 starts and 800 ends). Main 89.3% and 91.8%, controls 99.7%, but the null "own video with only the tested word hidden" is at 76.9% (69.7 to 83.2) and 80.2% (74.2 to 85.2) instead of 50%. **By the rule written beforehand: void, for starts and ends. Nothing is concluded about fluent speech, and 89% must not be quoted.**

**The fault is in my correction for language.** It fits how the score grows with the mean of the foreign videos. That mean is a noisy measure of what the reader expects, and the score is own *minus* that mean, so its noise makes the slope negative; taking a negative slope off *adds* the expectation, and in real speech the expectation knows the answer.
On invented scores a reader that sees nothing gets 81 to 92% this way once the foreign videos are noisy (`test_first_correction_makes_language_look_like_sight`). My first test had almost no such noise, so it did not show this. It is the same kind of mistake as in my damage test for the grafting the same morning.
The table without the correction (51.0% and 48.3%) is no answer either: there the foreign videos' noise drowns everything. The null of the hidden word caught it, as it was meant to.

## Second look, rule written before it is computed

**Statistic** (`paired`): d = own video minus *own video with only this word hidden*. Sentence, context and language are the same in both. If hiding a word changes how much the reader leans on language, d still holds a share b of the hidden-word score; b is estimated with the foreign mean as an instrument only, where its noise does no harm.
On invented scores of a blind reader: mean 49.6 to 49.7% in 150 runs, whether it leans more, less or equally with the word hidden; a wrong yes in 4 to 5 of 100, more than the 1 or 2 it should be. That is one reason why one table is not enough.

**Rule.** The first table stays void whatever comes out.
1. `python eval/r7_words.py second` on the stored scores: exploratory, because the rule was made after a look at the first table. For a position whose 97.5% interval does not lie wholly above 50%, the question ends there: "not shown".
2. Only for a position that passes: the same statistic on **words not yet scored** (1,263 starts and 870 ends remain), once. *Yes* needs the whole 97.5% interval above 50% there. Two checks are added to that run: hiding a *neighbouring* word instead must hold 50%, and big/dig with the word hidden the same way must reach 80%; else void.
3. The slope b, the mean of d in score units, and the words where language speaks for and against the word are shown and decide nothing.

What it could still not exclude: a hidden word is frozen for its own length, so length is in both videos and is taken off; the number says what the *look* of the word adds beyond that.

### Result of the second look: passes by the letter of the rule, and proves nothing (24 December, 07:16 UTC)

FLARE, stored scores: starts 79.1% (67.5 to 87.4), ends 81.7% (73.4 to 88.1), both 97.5%. By rule 1 both would go on to new words. **I stop it here.** r6/opentrain, who ran it, saw the reason: *the whole effect comes from the slope b* (-0.21, -0.20). Without it the numbers are 42.0% and 43.1%, *below* 50%,
and the score towards the word said is not higher with the word visible (9.2 and 9.6) than hidden (9.7 and 9.9).

In these sentences language favours the right word in 95 and 97% of cases, by 9 to 10 units. Said and unsaid words hardly overlap, so b, fitted inside each group, is stretched across a gap where there is no data. `eval/r7_scout_second_toy.py`, with language that strong: a reader that sees **nothing** of the voicing gives 79% with b = -0.20 if strong expectations
are merely flattened once a word is visible, and 93% if only the liking for common words counts less. My toy before the run let language change by one common factor only; that was too kind. New words would repeat the same number and still prove nothing, so **step 2 is not asked for.**

**Verdict: with this design the question cannot be decided. Not "no", not "yes".** Neither 79 nor 82 may be quoted. Three corrections of this kind have now failed (one for the grafting, two here); the lesson is to choose a comparison that needs none.

**A design that needs none: words spoken both ways.** If "bill" is said in one clip and "pill" in another, cut out only the word (0.1 s more on each side) and score both clips against the *same two texts*, "bill" and "pill" alone. Language is then the same number for every clip and drops out of the order, as with the letters. Null: the same cut with the word frozen. Control: big/dig the same way.
Whether there are enough such pairs is not known: `python eval/r7_words.py pairs` counts them without a model. If the rarer words sum to less than about 150 clips per position, it is not worth starting.

### Counted, and closed (24 December, 07:17 UTC)

r6/opentrain ran `pairs` on all 6,217 clips. Full words spoken both ways, clips of the rarer word: **starts 65** (back 33, lips 22, tip 10), **ends 100** (tip 94, back 6, lips 0). The limit fixed before the count was about 150 per position. **Below it for both: the subject is closed, no test is run.**
The small words would have more (one pair with 405 clips of the rarer word, one with 105), but that is two pairs of words, and small words are spoken with different, weakened vowels, so an order there would not be about voicing. They are not used to save the test.

**What stands at the end of this page:** whether P/B, T/D and K/G can be told apart in fluent speech is *not decided*. Decided is only the spoken letter name (`r7_alike.md`). To decide it for words one needs sentences in which language does not know the word: read lists of words or sentences made for it ("say bill again", "say pill again"), or a corpus many times larger.
