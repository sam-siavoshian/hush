#!/bin/bash
# The one scoring of the test speakers, written down before it was run. Fixed on dev beforehand:
#  A. merging real extra frames (g:) against a single 25 fps stream, both phases pooled: expected no gain
#  B. the rate curve: 30, 22.5, 20, 15, 12.5, 10 fps against the 60 fps source read at 25 fps (mean of p0 and p.5)
#  C. uneven cameras: freeze of 0.2 s a second (w30:z), 25% repeated (w30:.25), 50% skipped (d30:.5), 10% lost (jh0)
#  D. total time / sum of squared gaps orders B and C by damage better than the median or the mean rate does
cd "$(dirname "$0")/.."
.venv/bin/python eval/r6_frames_run.py --part test --procs 4 --variants v:p0 v:p.5 g:p0+p.5 g:p.5+p1 v:h0 v:r22.5:0 v:r20:0 v:r15:0 v:r12.5:0 v:r10:0 v:w30:z v:w30:.25 v:d30:.5 v:jh0
.venv/bin/python eval/r6_frames_stats.py --part test v:p0 v:p.5 g:p0+p.5 g:p.5+p1 v:h0
.venv/bin/python eval/r6_frames_stats.py --part test --base 2 v:p0 v:p.5 g:p0+p.5 g:p.5+p1
.venv/bin/python eval/r6_frames_gaps.py --part test
