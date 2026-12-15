#!/bin/bash
cd /home/user/chaplin && source .venv/bin/activate
python eval/decode_sweep.py --n 40 --offset 100 --configs beam10,beam20,base,tta > eval/sweep.log 2>&1
python eval/e2e_cremad.py --n 60 --stride 3 --offset 1 --tag cremad60o1 > eval/e2e_o1.log 2>&1
python eval/e2e_cremad.py --n 60 --stride 3 --offset 2 --tag cremad60o2 > eval/e2e_o2.log 2>&1
echo ALLDONE >> eval/e2e_o2.log
