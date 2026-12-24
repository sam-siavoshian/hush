"""Runs r6/flare's eval/r6_flare_sealed.py unchanged, but stops the moment FLARE falls silent. The app goes on without FLARE when it fails, which is right
for a user and wrong for a measurement: the clips after the failure would be counted as FLARE's although it never voted on them.

  cd CHECKOUT_OF_r6/flare_add63a0; python .../eval/r6_openbench_sitting.py LIST.jsonl CROPS OUT.json     # same arguments as r6_flare_sealed.py
"""
import os, sys
sys.path.insert(0, os.getcwd())
import eval.r6_flare_sealed as S

make = S.recognizer


def guarded(arm, weights):
    r = make(arm, weights); second = r.voting

    def read(*a, **k):
        out = r(*a, **k)
        if arm != 'today' and (r.flare is None or not r.flare.active) or r.voting != second: raise SystemExit(f'{arm}: a model stopped voting; this clip and all after it are not counted')
        return out
    return read


S.read.__defaults__ = (guarded,)
S.main()
