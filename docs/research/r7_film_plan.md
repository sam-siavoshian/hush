# Is it the mouth or the filming? Plan, pushed on 2026-12-24 before any of these clips was read

The sceptic's attack (`r7_related.md` on r6/scout, 81f27cc) is right that W01 to W03 differ from the well-read people in their filming too. Here the well-read people are brought to that filming: in the **original picture**, before the face finder.

## What the originals look like (median of the first 25 test clips; measured, no lip reading)

| | face, pixels | brightness | contrast | face changes per second | grain | fine detail | words wrong (vote, earlier) |
|---|---|---|---|---|---|---|---|
| **W01** | 77 | 84 | 20 | 24 | 0.2 | 0.58 | 57% |
| **W02** | 60 | 146 | 24 | **10** | 1.2 | 0.53 | 72% |
| **W03** | 302 | **44** | 26 | 23 | 0.5 | **0.30** | 86% |
| S02 | 83 | 72 | 16 | 30 | 0.7 | 0.91 | 18% |
| S03 | 165 | 128 | 38 | 30 | 0.7 | 0.67 | 11% |
| S04 | 107 | 72 | 29 | 30 | 0.9 | 0.87 | 7% |
| S06 | 88 | 115 | 29 | 30 | 1.2 | 0.82 | 12% |
| S07 | 74 | 127 | 32 | 30 | 0.5 | 0.35 | 6% |
| S08 | 63 | 107 | 31 | 30 | 0.9 | 0.80 | 18% |
| S09 | 81 | 119 | 19 | 30 | 0.7 | 0.79 | 22% |
| S10 | 85 | 87 | 21 | 30 | 0.9 | 1.10 | 20% |

All numbers are of the lower half of the face; brightness and contrast in grey levels (0 to 255); grain is what changes from picture to picture; fine detail is structure below 1/12 of the face width against coarser structure. S12: 71 pixels, 124, 37, 30, 1.6, 0.73, 19%.

Seen already, without any reading: **face size alone cannot be the answer**. Most of the well-read people are as small in the picture as W01 and W02. And W02's face changes only ten times a second.

## The change

In this order, as light, camera and encoder would do it: *size* (scaled down to the target's face width; never up), *light* (brightness and contrast of the lower face moved to the target's), *grain* (added if the target has more), *frames* (held so that the face
changes as often as the target's), *compression* (H.264, at the quality at which fine detail comes out like the target's; none if it is already lower; not worse than quality 38, a very bad call, and blur for the rest; grain the encoder swallowed is added again at the end). The quality is found on four clips per person without reading them. Then the app's own face finder and crop, and the main lip model alone (beam 10, language-model weight 0.15).

- **All together:** all nine NASA people, as W01, as W02, as W03. 25 test clips each.
- **One at a time:** S03, S04, S07, each condition of each target that changes anything.
- W01, W02, W03 themselves: the same first 25 test clips, the same reader.

## What counts

Gap = words wrong of the badly read person minus the mean words wrong of the nine people filmed like that person.

- **Under 10 points: filming explains that person; no strange mouth. Over 20: the mouth is strange to the reader. Between: open.** Said for each of the three, and for their mean; the mean decides for "people" as a whole. Intervals from drawing clips and the nine people again.
- *Which condition costs most:* the largest rise in words wrong over the untouched clips, mean of S03, S04 and S07.
- The match is checked by measuring the changed clips. A measure that ends more than a fifth away from its target is reported beside the result, and that condition is not called matched.
- Clips where the face finder fails count as all words wrong, and their number is given.

**What I expect.** W01: the gap stays over 20, because its filming is hardly worse than that of S07 or S10. W02: ten pictures a second cost most, and the gap shrinks a lot. W03: open. Mean of the three: over 20.

**What this cannot show.** The measures do not see everything: direction of the light, head pose, what a video call did to the picture before the stream, the sound-picture lag. A gap that stays may still be filming of a kind not measured here. A gap that closes is the firmer result.

## Added before any changed clip was read (a condition of the sceptic, through the coordinator)

**The two outcomes are not equally safe:** damage that is too mild makes a bad camera pass for a strange mouth. So the changed clips are measured like the originals, and for each target the mean over the nine people is compared with it, before the words are looked at.

"Strange mouth" is a possible verdict for a person only if the changed clips are **at least as badly filmed**, up to one fifth:
mouth width in pixels, contrast and fine detail at most 1.2 times the target's; brightness within 15 grey levels; grain at most 0.3 grey levels under the target's (0.3 of 255 is nothing one sees). The rate of new pictures is set by holding pictures, so it is matched by construction.
Otherwise a gap over 20 points reads "not decided". The first settings used H.264 alone, up to its worst quality; they left S04 with too much detail and too few new pictures. They were thrown away; nothing had been read with them.

Mouth width in the original pictures, pixels: W01 30, W02 19, W03 97; S02 33, S03 61, S04 39, S06 32, S07 25, S08 22, S09 27, S10 30, S12 26.

## Second addition, after three sets of changed clips were read and seen (S07 as W01: 5% wrong, its light alone 6%; S04 as W01: 77%)

The match may also be too **harsh**. The last encoding of W01, W02 and W03 is mild: quantizer 16 to 18 around the face, the NASA files 19 to 25. Their missing detail was lost before: a soft picture, or an earlier call. H.264 at quality 38 reaches the same
measured detail in a cruder way. So there is a **second route**: the same conditions with blur alone and no H.264, matched to the same measures ("soft"), for all nine people and three targets.

**A verdict needs both routes.** If one says under 10 and the other over 20, or either is in between, it reads "not decided": then the measures do not hold what matters. "Filming explains it" also needs clips that are not worse filmed than the target by more than a
fifth in contrast and detail; the rule for "strange mouth" stays as it is.
