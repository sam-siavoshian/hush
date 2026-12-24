"""How many candidates and which weight does the vote need? python eval/r6_flare_votesize.py REFS RUNDIR SYSTEM"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval.r6_flare_compare import *
S = Study(json.load(open(sys.argv[1])), sys.argv[2]); s = sys.argv[3]; h = S.best('hush'); H, F = S.total('hush'), S.total(s); full = dict(S.lists)
for part in ('tune', 'report'):
    if not S.keys[part]: continue
    for nh, nf in ((20, 20), (10, 10), (5, 5), (3, 3), (10, 1), (10, 3), (10, 0), (0, 10)):
        out = []
        for w in (.3, .6, .9, 1.3, 2):
            hyp = {k: max(full['hush'][k][:nh] + full[s][k][:nf] or [''], key=lambda t: H(k, t) + w * F(k, t)) for k in S.keys[part]}
            out.append(f'{100 * S.e(part, hyp).sum() / S.n(part).sum():.1f}')
        print(f'{part} top {nh:2d} of Hush + top {nf:2d} of {s}: weight .3 .6 .9 1.3 2 ->', ' '.join(out))
