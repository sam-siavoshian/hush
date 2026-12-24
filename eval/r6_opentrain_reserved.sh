#!/usr/bin/env bash
# Fetch the newest list of reserved benchmark speakers and recordings; run before every training run and every report.
set -euo pipefail
cd "$(dirname "$0")/.."
git fetch -q origin r6/openbench:refs/remotes/origin/r6/openbench
git archive origin/r6/openbench eval/openbench.py eval/openbench | tar x      # an unchanged copy; r6/openbench is the source
wc -l eval/openbench/reserved.txt; .venv/bin/python eval/r6_opentrain_data.py leaks
