# Do P and B really look alike?

Textbooks and most lip reading papers say that some sounds are the same on the lips (B, P and M; D and T): voicing happens in the throat, so only context can tell them apart. "Homophenes" are the usual
explanation for the limit of lip reading. People were shown to tell most such pairs apart above chance (Files, Tjan, Jiang and Bernstein 2015, abstract read). A first search found no such test of today's machines on
fluent speech; a full search is still to be done. Question from the sceptic's list (`r7_related.md`, section 6).

## Plan, written on 2026-12-24 before any clip of this test has been read

- **Data:** Lombard Grid (CC BY 4.0): 54 people, sentences such as "bin blue at B nine now" with the letter drawn at random, about 215 recordings per letter. Language cannot tell the letter.
- **No training at all.** Finished lip readers score the true sentence and the same sentence with only the letter exchanged: s = log p(... P ... | video) - log p(... B ... | video), attention decoder only.
  None of them saw this data as far as their papers say.
- **The number:** for each person all pairs (one recording with B, one with P): how often is s higher for the P recording? 50% is chance. A model's general liking for one letter cancels out. Mean over all pairs of a person,
  then over people; 95% interval by drawing people. Nothing is fitted, no threshold is chosen.
- **What counts:** FLARE Large, pairs B/P and D/T. The claim "machines see it" needs the whole interval over 50% with 97.5% certainty for each of the two (two tests). Shown beside it: both Hush models.
- **Controls.** (1) *Foreign video:* the same scoring of the same sentences with the video of another recording of the same person that has neither letter must give 50%; if not, the words around the letter give it away.
  (2) *Positive:* B/D and M/N differ visibly and must come out high.
- **Also shown, not decisive:** Q/U and S/X (a sound inside the mouth is the only difference), plain against loud voice, each of the two voices alone.
- **Alignment is no trap here:** nothing is cut out by hand or by sound; the models get the whole silent clip.
- **Not decided by this test:** *where* the difference is (time or shape). If there is one, the next step is to blur time and shape separately.
- My guess: D/T at chance, B/P at 55 to 60%.
