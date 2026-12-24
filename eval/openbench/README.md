# Open lip-reading benchmark

Links, times and text only; `python eval/openbench.py fetch --split dev` cuts the clips from the makers' servers. How it was built, its
limits and the results: `docs/research/r6_openbench.md`.

- `dev.jsonl` (258 clips, 55 speakers): tune here. Settings chosen on the first clips (`dev_first130.txt`) can be checked once
  on the speakers added later: `score RUN --part new`.
- `report.jsonl` (185 clips, 41 speakers): **spent per method.** Fix everything first, look once, and add a line to `report_log.md`
  whatever comes out. A second look at the same method with other settings is tuning, and must be called that.
- `sealed.jsonl` (210 of its 222 clips, 42 of its 43 speakers): **used up on 2026-12-24**, one sitting for seven finished methods, and published afterwards. A look at it now is no
  longer a blind test. `sealed.sha256` holds the hash that was public before, and says why 12 clips are missing.
- `reserved.txt`: recordings and speakers nobody may train on (`from eval.openbench import is_reserved`).

Do not quote the WER as real-life accuracy. A sentence is in only if speech recognizers agree on it. That leaves out rare words (40% of the
left-out sentences have one, 19% of those kept), and everybody speaks aloud.
