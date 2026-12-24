# A seven-billion-parameter judge beside Hush's vote

FLARE-LLM (Zhang et al. 2026, arXiv 2610.19559) feeds FLARE's lip features into Qwen2.5-7B. Alone it has the best published result on WildVSR, 34.3%. The vote of both Hush models and
FLARE reads 31.7% there (`r6_wildvsr.md`). Question: do they err in different places, so that together they are better still? Research only: the model takes 8 GB of memory, too much for the app today.

**How it runs here.** `eval/r6_flare_llm.py`, written from the paper and the authors' published settings, without their code: LoRA and projector from their checkpoint, Qwen's
weights in 8 bits (groups of 64), arithmetic in bf16. On Qwen2.5-0.5B it gives the same sentence scores as the standard library to about 0.1 (scores of -22 to -33).
It does not search for sentences of its own; it judges the vote's finished list: the log-probability of each sentence given the lips.

## Plan, written on 2026-12-24 before the judge has scored a clip

- **Data for every choice:** the open benchmark's dev part (258 clips, 55 speakers). Nothing is chosen on WildVSR, report, sealed, the outside webcams or W05 to W12, and none of them is read
  until one method is fixed in writing here.
- **Lists:** both Hush models + FLARE as in `r6_wildvsr.md`, all sentences of both sides (up to 20), 32-bit.
- **First check, is it wired right?** Picking by the judge alone from these lists must be about as good as FLARE alone on dev or better (39.3% there). If it is far worse, something is wrong
  (prompt, layer norm, scale), and nothing else is looked at until that is found.
- **Variants, all of them:** (A) vote + w x judge; (B) Hush + w x judge, without FLARE's own score; w in 0.3, 0.6, 0.9, 1.2. Eight in total.
- **Choice:** the best mean on dev, estimated fairly by choosing on nine tenths of the speakers and reading the rest (ten folds). That fair number is the one compared with the vote,
  paired, 95% interval over speakers.
- **Rule:** go on to one look at WildVSR only if the fair number is better than the vote's and the interval of the change stays below zero. Otherwise it is reported as no gain.
- WildVSR would then be read a second time by our group. That is said wherever the number is given; the first result (31.7%) stays as it is.
