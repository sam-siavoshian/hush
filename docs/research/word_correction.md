# Fixing one word instead of the whole sentence

Plan item H4 (`docs/research/plan.md`). Scripts: `eval/wc_lib.py`, `eval/wc_eval.py`, `eval/wc_sim.py`,
`eval/wc_time.py`, and for the flag test on fresh clips `eval/wc_nbest_c.py`, `eval/wc_flag.py`. Full output: `eval/wc_results.log`. Code in the app: `hush/wordnet.py`, `hush/app.py`.

## Summary

- A result comes with sentence alternatives on keys 1-3. The right words are often in the list, but spread
  over several sentences. A word-level confusion network puts them back together: one slot per word, with the
  other candidates' words for that position.
- On 200 held-out LRS3 sentences, the best sentence the 1-3 keys can reach has 17.3% of words wrong. The best
  path through the network with 3 words per slot has 12.6%. The first guess has 22.1%.
- The plan's own bar was "under 12%". 12.6% misses it. The network cannot offer words that are in no
  candidate: with every word of all 40 candidates the floor is 11.0%.
- In a simulated user, fixing a sentence completely costs 2.05 key presses per word today and 1.08 with word
  slots. Most of that gain comes from retyping one word instead of the sentence. The network's own share is
  0.21 keys per word (0.15 to 0.28).
- A low slot posterior does pick out wrong words (AUC 0.80 on B, 0.81 on fresh clips). Together with the
  sentence confidence it picks them out better: on 261 fresh sentences AUC 0.89 against 0.81 (+0.08, 0.05 to
  0.12), and at the same number of underlines 56% of them are right instead of 49%. But the simulated user
  presses as many keys either way (+0.003 per word, -0.006 to +0.011), which was the bar set before the test.
  The app keeps the slot posterior alone.
- It is in the preview window (Tab, `,` `.`, `x`, `e`) and in the app window (press a word). The first guess
  is unchanged. Building the network takes 2-4 ms.
- No person has used it yet. Every number below about effort is from a cost model.

## Data and protocol

Lists: `/home/user/data/mbr/nbest_0_200.jsonl` (split A, LRS3 test clips 0-199, 1,621 words) and
`nbest_300_200.jsonl` (split B, clips 300-499, 1,478 words), made by `eval/mbr_nbest.py`. They hold every
finished hypothesis of the app's own search: two models voting, beam 20, about 70 texts per sentence. The
experiments use that list, best first, with the search's score. No model is loaded.

Every choice was made on split A. Split B was then reported once. Intervals are 95% bootstrap intervals over
sentences (10,000 resamples), paired for differences. These are people speaking aloud on stage, not silent
speech; see Limits.

## The network

Each candidate sentence gets a probability: the softmax of the search scores, with a temperature. A slot
holds the first guess's word and the other candidates' words for that position. A word's posterior is the
sum of the probabilities of the candidates that have it there. Where a candidate has a word that the first
guess lacks, a gap slot is made; its first-guess entry is "no word".

Two ways to line the candidates up were tried:

- **pivot**: align each candidate to the first guess with Levenshtein alignment.
- **rover**: merge candidates one at a time into the growing network, as in ROVER (Fiscus 1997).

In both, a substitution costs 1 to 1.5 depending on how alike the two words are spelled, so that a tie between
alignments pairs SIR with SURE and not with YOU. The first guess is never changed: it is always the first
entry of every slot.

## Part 1: what the network holds

Sentence-level references, split B (word error rate):

| | B | 95% interval |
|---|---|---|
| First guess | 22.1% | 18.0 to 26.6 |
| Best of the top 3 sentences | 18.0% | 14.1 to 22.2 |
| Best of first guess + alternatives 1-3 (today's keys) | 17.3% | 13.4 to 21.4 |
| Best of the top 10 sentences | 14.8% | 11.3 to 18.6 |
| Best of the whole list | 13.9% | 10.4 to 17.6 |

Slot oracle, split B: the best path when each slot offers the first guess's word and its k-1 most probable
other words. Settings are the app's (pivot, 40 candidates, temperature 1.5; chosen on A, see part 2).

| Words per slot | B | 95% interval | Against today's keys (paired) | Against top-10 sentences (paired) |
|---|---|---|---|---|
| 1 (the first guess) | 22.1% | 18.0 to 26.6 | +4.9 | +7.3 |
| 2 | 14.7% | 11.3 to 18.4 | -2.6 (-4.0 to -1.3) | -0.1 (-1.1 to +0.8) |
| 3 | 12.6% | 9.5 to 16.0 | -4.7 (-6.3 to -3.3) | -2.2 (-3.4 to -1.2) |
| 5 | 11.4% | 8.4 to 14.7 | -5.9 (-7.7 to -4.3) | -3.5 (-4.7 to -2.4) |
| all | 11.0% | 8.1 to 14.2 | -6.2 (-8.1 to -4.6) | -3.8 (-5.1 to -2.7) |

Against the best of the top 3 sentences, 3 words per slot is 5.4 points lower (3.9 to 7.1).

Other settings on B, 3 words per slot:

| Setting | B |
|---|---|
| Lowest on A for this measure: pivot, whole list, temperature 2 | 12.6% (9.5 to 16.0) |
| Pivot, the 10 candidates the app kept before, temperature 1 | 13.4% (10.1 to 16.9) |
| Rover, 10 candidates, temperature 1 | 13.7% (10.4 to 17.3) |

What this shows:

- Two words per slot already match the best of 10 whole sentences. Three words beat it by 2.2 points.
- The two alignment methods are within 0.3 points of each other on both splits. Pivot is simpler and faster.
- A deeper list helps a little (13.4% with 10 candidates, 12.6% with 40). Beyond 40 the gain on A was 0.2
  points and the network takes longer to build.
- The floor is about 11%. Half of the first guess's errors cannot be fixed from the candidates at all.

### Does a low posterior find the wrong words?

Words of the first guess on B: 1,458, of which 262 are wrong (substituted or extra). 67 reference words are
missing from the first guess. App settings. AUC is the chance that a wrong word has a lower posterior than a
right one: 0.79 on A, 0.80 on B.

| Flag a word when its posterior is below | Words flagged | Precision | Recall |
|---|---|---|---|
| 0.5 | 5.6% (4 to 7) | 65% (52 to 76) | 20% (15 to 26) |
| 0.8 | 20.6% (18 to 24) | 53% (46 to 60) | 61% (54 to 68) |
| **0.9 (the app)** | 28.9% (26 to 32) | 44% (37 to 50) | 71% (62 to 79) |
| 0.95 | 36.5% (33 to 40) | 38% (32 to 44) | 77% (68 to 85) |
| 0.99 | 51.2% (48 to 55) | 29% (24 to 34) | 82% (74 to 89) |

At the app's threshold, 7 of 10 wrong words are underlined, and a bit under half of the underlined words are
wrong. Even at 0.99, 18% of the wrong words are not flagged: nearly every candidate agrees on them.

Missing words are found less well. At 0.9, 28 of the 67 have a flagged gap at their place, and the gap offers
the right word for 15.

### The sentence confidence is a better flag than the slot posterior

This was not expected. Give every word of a sentence that sentence's confidence (`hush/quality.py`, the mean
decoder log-probability per token) and use it as the word flag:

| Flag | AUC on A | AUC on B |
|---|---|---|
| Slot posterior | 0.788 | 0.804 |
| Sentence confidence, same for every word of the sentence | 0.846 | 0.864 |
| Both (logistic regression fitted on A) | 0.906 | 0.912 |

Errors cluster: a badly read sentence is wrong in many places, and the n-best list of such a sentence often
agrees with itself on the wrong words. When the 35% least sure words of B are flagged, the slot posterior
finds 76% of the wrong words at 39% precision, and both signals together find 90% at 46%.

The combined flag was found after B had been looked at, so the numbers above are a lead, not a result. The
test follows.

### The combined flag on fresh clips (split C)

Split C is the rest of the LRS3 test file: clips 200-299 and 500-660, 261 sentences, 1,919 words, never used
for any choice in this project's word work. `eval/wc_nbest_c.py` made its list the way `eval/mbr_nbest.py`
made A and B (both models voting, beam 20, the app's weights and 8-bit decoders, every ended hypothesis
kept). Only the fused search was run; the single-model lists and the rescoring of `mbr_nbest.py` are not in
the file, because nothing here reads them.

Frozen before C was decoded (`eval/wc_flag.py --freeze`, `eval/wc_flag_frozen.json`):

- The weights: a logistic fit on the 3,051 first-guess words of A and B together.
  Wrongness = 1.135 - 5.355 x slot posterior - 3.853 x sentence confidence.
- A rate threshold: the combined flag underlines the same share of words on A+B as the slot flag (27.4%).
- A keys threshold, the one that would ship: the fewest simulated keys on A+B over eight flag rates and two
  rules for gaps. It came out at 35% of words flagged, gaps flagged by posterior as today. Already on A+B the
  combined flag cost more keys at every setting tried than the slot flag (3,974 against 3,938 at best).
- The rule: ship if, on C, the AUC is higher with an interval that excludes zero, precision and recall are
  higher at the rate threshold, and the keys per word are not higher at the keys threshold.

C, read once (`eval/wc_flag.py --test`). 1,854 words in the first guesses, 386 wrong (20.8%). The first guess
is fully right in 102 of 261 sentences. 95% intervals, bootstrap over sentences, paired for differences.

| On split C | Slot posterior (the app) | Both, frozen | Difference (paired) |
|---|---|---|---|
| AUC | 0.813 (0.774 to 0.850) | 0.894 (0.869 to 0.917) | +0.081 (+0.047 to +0.115) |
| Words flagged, rate threshold | 29.2% | 28.2% | |
| Precision, rate threshold | 49.1% (42.9 to 55.2) | 55.7% (49.3 to 62.2) | +6.7 points (+2.0 to +11.5) |
| Recall, rate threshold | 68.9% (62.0 to 75.9) | 75.4% (68.0 to 82.2) | +6.5 points (-1.1 to +14.0) |
| Words flagged, keys threshold | 29.2% | 35.7% | |
| Precision, keys threshold | 49.1% | 50.8% (44.6 to 56.9) | +1.7 points (-2.8 to +6.4) |
| Recall, keys threshold | 68.9% | 87.0% (81.7 to 91.6) | +18.1 points (+10.5 to +25.7) |
| Simulated user, complete fix: keys per word | 1.411 (1.167 to 1.669) | 1.414 (1.172 to 1.669) | +0.003 (-0.006 to +0.011) |
| Looks at flagged words only: errors left | 7.0% (4.9 to 9.3) | 4.6% (3.2 to 6.2) | -2.5 points (-4.2 to -0.9) |
| Looks at flagged words only: keys per reference word | 0.945 | 1.122 | +0.177 (+0.072 to +0.291) |

The sentence confidence alone has AUC 0.825 (0.787 to 0.856) on C. That is level with the slot posterior, not
clearly above it as on A and B (0.85 and 0.86). The gain of the two together held: +0.081 on C, +0.11 on B.

Decision: **not shipped.** By the rule fixed beforehand the flag had to cost no more keys, and it costs 5 more
of 2,708 (the interval includes zero in both directions; it is flat). What the test shows:

- The combined flag is the better detector. The AUC and the precision at equal underlines win with intervals
  that exclude zero. The recall at equal underlines is 6.5 points higher, but its interval includes zero.
- It does not make the modelled correction cheaper. The simulated user sees every wrong word without help, so
  the flag only decides where Tab stops, and that is worth nothing here. The combined flag also puts its
  underlines into the badly read sentences, where this user visits every word anyway.
- For a user who looks only at underlined words, the frozen keys threshold leaves 2.5 points fewer errors and
  costs 0.18 more keys per word. That is a trade, not a win: more is flagged (35.7% against 29.2%).

So whether to ship it depends on how much real users lean on the underline to find errors, which the cost
model does not say. The frozen weights and thresholds are in `eval/wc_flag_frozen.json` if a user study says
they do. C is now used: a later variant of the flag needs other clips.

## Part 2: a simulated user

### The cost model

Stated plainly, because the result depends on it:

- The user knows what they mouthed, sees every wrong word at once, and never mistypes.
- Reading and deciding cost nothing. Real users pay for both. So key counts are a lower bound on effort for
  every flow, and the flows that put more choices on screen (word slots) are flattered by this.
- Every key press costs 1. Typed text costs one key per letter, space or apostrophe.
- **Keyboard only**: type the sentence.
- **Today, complete**: a right first guess costs 0. If one of the alternatives on 1-3 is exactly right, 1.
  Otherwise `t`, the whole sentence, Enter.
- **Today, pick only**: press 1-3 if that sentence has fewer wrong words. Never retype. Errors stay.
- **Word slots**: Tab goes to the next flagged slot. `.` and `,` move one slot. `x` shows the slot's next
  other word (r presses for the r-th of up to 3). `e`, text, Enter types what belongs in the slot (no word,
  one word or several): letters + 2. The cheapest set of fixes is found by dynamic programming, and the keys
  for moving are then counted exactly.
- **Word edit, no network (control)**: the same keys, but nothing is flagged and no words are offered. This
  separates the network's gain from the gain of being able to retype one word.
- **+ today's keys**: per sentence, the cheaper of that flow and today's. The old keys stay in the app.
- **Tab-only**: the user looks at flagged slots only. Errors elsewhere stay.
- Enter for a "Not sure" sentence costs the same in every flow and is left out.

Keys per correct word = key presses / (reference words - word errors left).

Method, list depth (10, 20, 40, all), temperature (0.5 to 3), flag threshold (0.5 to "flag everything") and
the smallest posterior offered were chosen on A for the fewest keys of the complete word-slot flow: pivot,
40 candidates, temperature 1.5, flag below 0.9, no lower limit. The surface is flat: on A the best 10-candidate
setting costs 2,196 keys against 2,163, and rover is within 1% of pivot.

### Result on split B

200 sentences, 1,478 words. The first guess is fully right in 102 sentences.

Flows that end with a correct sentence:

| Flow | Keys | Keys per correct word | Against today, per word (paired) |
|---|---|---|---|
| Keyboard only | 7,359 | 4.98 (4.87 to 5.09) | +2.93 (+2.51 to +3.33) |
| **Today: 1-3, else retype the sentence** | 3,033 | 2.05 (1.65 to 2.47) | |
| Word edit, no network (control) | 2,308 | 1.56 (1.28 to 1.86) | -0.49 (-0.75 to -0.24) |
| Word slots | 1,775 | 1.20 (0.95 to 1.47) | -0.85 (-1.14 to -0.58) |
| Word edit, no network + today's keys (control) | 1,913 | 1.29 (1.03 to 1.58) | -0.76 (-0.99 to -0.54) |
| **Word slots + today's keys (what the app now has)** | 1,602 | 1.08 (0.85 to 1.34) | -0.97 (-1.24 to -0.71) |

Flows that leave errors:

| Flow | Keys | Keys per correct word | Word errors left |
|---|---|---|---|
| Do nothing | 0 | 0 | 22.1% (18.0 to 26.6) |
| Today, pick only: 1-3, never retype | 54 | 0.04 | 17.3% (13.4 to 21.4) |
| Word slots, Tab and `x` only, never type | 345 | 0.27 | 14.5% (11.1 to 18.2) |
| Word slots, `x` in any slot, never type | 431 | 0.33 | 12.9% (9.8 to 16.2) |
| Word slots, Tab-only, `x` or type in flagged slots | 1,244 | 0.89 | 5.8% (3.8 to 8.2) |

What this shows:

- With word slots and the old keys together, a fully corrected sentence costs 47% fewer keys than today
  (1,602 against 3,033).
- Most of that is not the network. Being able to retype one word, with no network at all, already saves
  0.76 keys per word. The network adds 0.21 on top (0.15 to 0.28): 16% fewer keys than the control.
- Of the 98 sentences with a wrong first guess, `x` alone makes 36 fully right. Today's 1-3 keys do that
  for 25.
- A user who never types gets from 17.3% to 14.5% of words wrong with Tab and `x` (2.8 points, 1.7 to 3.9),
  for about 6 times the key presses (345 against 54). That is a real cost. Whether it is worth it depends
  on how much the reading costs, which this model does not count.
- Word slots are dearer than today's flow in 41 of the 98 sentences, mostly short ones where retyping is
  cheap, or ones where 1-3 has the answer. This is why the old keys stay.
- Of the 1,775 keys, 400 are for moving and 1,375 for fixing. 34% of the shown slots are flagged, 2.7 per
  sentence.

Sensitivity on B, shown only to describe the surface (nothing was chosen from it): a threshold of 0.8 to
0.95 costs 1,761 to 1,792 keys; 0.5 costs 1,924; flagging everything 2,004. Ten candidates instead of 40:
1,788. Rover: 1,790 to 1,809.

## Part 3: in the app

The offline bar set for shipping was: 3 words per slot well under the best of the top 3 sentences (12.6%
against 18.0%, 5.4 points, interval 3.9 to 7.1), and simulated cost clearly lower (-0.97 keys per word,
interval -1.24 to -0.71). Both hold, so it is in the preview window (`python -m hush.app`).

- **Tab** selects the next word in doubt. Words in doubt are underlined in orange. A likely missing word
  shows as an underlined `_`.
- **`,` and `.`** select the word to the left or right, flagged or not.
- **`x`** swaps the selected word for its next other guess, and round again. "(no word)" drops it.
- **`e`** types the word in the preview window. Enter keeps it, Esc cancels. While typing, every key is a
  letter, so `q`, `c`, `t` and space do not act.
- 1-3, Enter, Esc, `t`, space, `c` and `q` work as before. After 1-3 the word slots are rebuilt around the
  chosen sentence.

How it types: the app can only delete from the end of what it typed. A sentence alternative deletes the
whole sentence and types it again. A word fix keeps the start that did not change and retypes from the
changed word on (`Typist.replace_tail`). Fixing the last word of a sentence is a few key presses.

A "Not sure" sentence is not typed yet, so its word fixes only change what is shown. Enter types the fixed
sentence.

Training data: each word fix saves the clip with the fixed sentence in `~/.hush/calib`, the same way 1-3 and
`t` do. A second fix of the same sentence replaces the first file, so a clip never has two texts. The clip
kept from normal use is removed, as before. Words go into the vocabulary only from text typed with `e`, not
from words passed while pressing `x`. `--no-learn` saves nothing.

Time: the app now asks the recogniser for 40 texts instead of 10. The search already made them; turning 30
more into text takes 0.1 ms. Building the slots takes 2 to 4 ms (median; 95th percentile 9 to 13 ms, worst
of 200 sentences 21 to 31 ms, plain Python, one thread, on the shared test machine). Reading a sentence
takes 1 to 3 seconds.

One run with the real models (`eval/wc_real.py`, four CREMA-D sentences through the real app loop): the slots
were built in 1.8 to 2.5 ms per sentence, Tab and `x` changed one word and retyped from it, and each fix was
saved as one training pair. For "Don't forget a jacket", read as "Don't forget to check", the slot for "check"
offered "jack", "jacket" and "jackie". Three of the four first guesses were right, and two of those still had
underlined words: on easy sentences the underline is often a false alarm.

### The app window

`python -m hush.ui` shows the last sentence on Home word by word (`ui/src/screens/Home.tsx`), with the words in
doubt underlined. A press on a word opens its other guesses ("Remove this word" where a guess has no word
there) and "Type the word", which puts a field in the word's place (Enter keeps it, Esc cancels). Keyboard: Tab
goes to the next word in doubt, the arrow keys to any word, Enter opens the guesses. A word you changed is no
longer underlined, and its menu offers the first guess again.

The code is the preview window's: the page posts `history/word {id, slot, text}`, the server calls
`Hush.word_fix` (`hush/app.py`), which puts the text in the slot (`WordEdit.put`) and goes on through
`_apply_words`, as `x` and `e` do. So the retyping, the training pair (one per clip, replaced by a later fix),
the vocabulary rule (only typed words) and `--no-learn` are the same. `Hush.word_view` gives both windows the
words to show.

One thing differs. A word is fixed in Hush's own window, so no key press can reach the app the sentence was
typed in, and Hush cannot tell which app comes to the front next: backspaces sent then could delete text in
the wrong app. So here the fixed sentence is copied ("Copied. Paste it over the old sentence."), as the
sentence fixes on the same page do, and the training pair is saved at once. Only the changed tail is retyped
when the fix does not come from Hush's focused window (the preview window; `FocusAwareTypist.replace_tail`
falls through to `Typist.replace_tail`). Retyping the tail from the app window can come back if Hush can
confirm the frontmost app, for example with `NSWorkspace` on macOS; that is future work. The sentence fixes
(the other guesses, Fix) now replace an earlier word fix's training pair instead of adding a second one.

Only the last sentence has word slots, as in the preview window: it is the only one the keyboard can still
reach. The app window types unsure sentences too (marked "Not sure"), so there is no waiting sentence here.

Tests: seven in `tests/test_ui.py` (the server with the app's correction code, no model) and two in
`tests/test_e2e.py` that run the app window's app headless on real video and post what the page posts.

### Tests of the preview window

`tests/test_wordnet.py` (24 tests: network, edit state, typing, the simulator's counts) and five
end-to-end tests in `tests/test_e2e.py` that drive the real app loop headless with a stand-in recogniser.

## What did not work, or less than hoped

- **The plan's target.** "Top-3 slot oracle under 12%" was missed: 12.6% (9.5 to 16.0). The plan expected
  the network oracle to be "much lower" than the sentence oracle. It is 2.2 points lower than the top-10
  sentence oracle, not more.
- **ROVER-style alignment.** No better than aligning to the first guess: 13.7% against 13.4% at equal
  settings on B, and 1 to 2% more keys in the simulation. It is 2 to 5 times slower. It stays in
  `hush/wordnet.py` as an option and is not used.
- **The slot posterior as a confidence.** On A and B it is weaker than the sentence confidence the app
  already had (AUC 0.80 against 0.86 on B); on C the two are level (0.81 and 0.83). Together they are better
  on all three (0.89 on C).
- **The combined flag as a saving.** Tested on 261 fresh sentences, it finds wrong words better and saves
  the simulated user nothing: +0.003 keys per word (-0.006 to +0.011). Not shipped.
- **Flagging more.** Flagging every slot that has another word costs 13% more keys than the tuned threshold
  on B (2,004 against 1,775): Tab stops too often.
- **Missing words.** Only 15 of 67 left-out words are offered in a flagged gap. They have to be typed.
- **The network as the main gain.** Three quarters of the simulated saving comes from word-level retyping,
  which needs no network.

## Limits

- **No user has tried it.** The simulated user reads for free and sees every error at once. Real people
  miss errors, and reading 3 words per flagged slot takes time. A user study (plan H4: words per minute
  after correction, residual errors, workload) is what would settle it. Until then the claim is fewer key
  presses in a model, not faster typing.
- **Re-mouthing is not modelled.** For a short sentence, mouthing it again may be faster than any fix.
- **Editing in the target app is not modelled.** A user can also fix a word with the cursor in their own
  editor. The control flow is close to that in key count, but Hush learns nothing from such a fix.
- **LRS3, voiced.** Two splits of 200 sentences (and 261 more for the flag test) of people speaking aloud. Silent speech has more errors and
  maybe other kinds. The intervals are wide (first guess 18 to 27%).
- **Thresholds are for this recogniser's scores.** A personal adapter, `--context` re-ranking or a vocabulary
  changes the score scale a little; the temperature and the flag threshold were not re-tuned for those.
  With `--context` the posteriors use the lip-reading score, not the re-ranked one.
- **Long takes.** A take cut into pieces at pauses gets no word slots (its alternatives are built another
  way). A text changed by `--ollama` or typed with `t` gets none either.
- **The app window copies.** A word fix made there is copied for you to paste, not retyped: Hush cannot check
  which app is in front (see "The app window").
- **Retyping from the changed word.** Fixing the first word of a long sentence still retypes all of it.
  Doing better needs cursor keys, which do not act the same in every app.

## Next

1. Record a few people fixing real sentences, to replace the cost model with times. Include the combined
   flag as one arm: it finds wrong words better (split C), and only people can say whether that helps.
2. Done: the combined flag on fresh clips (not shipped), word slots in the app window.
