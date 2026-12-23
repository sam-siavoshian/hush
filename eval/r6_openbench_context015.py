"""--context (true text before) at language-model weight 0.15 and 0.3, both models, 32-bit, dev. Needs `r6_openbench_fixed.py lm --split dev` and
`openbench.py context` on both runs."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval.openbench import DATA, read_run, boot, wer
R = {k: read_run(f'{DATA}/runs/dev_{k}.jsonl') for k in ('lm030_32bit', 'lm030_32bit_context', 'lm015_32bit', 'lm015_32bit_context')}
G = {'all': lambda r: True, 'webcam': lambda r: r['kind'] == 'webcam', 'studio': lambda r: r['kind'] != 'webcam', 'with a rare word': lambda r: r['rare'], 'without a rare word': lambda r: not r['rare'],
     'webcam, rare word': lambda r: r['rare'] and r['kind'] == 'webcam', 'later speakers only': None}
from eval.openbench import only
late = {r['id'] for r in only(R['lm030_32bit'], 'new')}; G['later speakers only'] = lambda r: r['id'] in late
for g, f in G.items():
    v = {k: [r for r in x if f(r)] for k, x in R.items()}; print(f"\n{g}: {len(v['lm030_32bit'])} clips, {len({r['speaker'] for r in v['lm030_32bit']})} speakers   " + '  '.join(f"{k.replace('_32bit', '')} {wer(x):.1f}" for k, x in v.items()))
    for a, b, t in (('lm030_32bit', 'lm015_32bit', '0.15 against 0.3, no context'), ('lm015_32bit', 'lm015_32bit_context', 'context at 0.15'), ('lm030_32bit', 'lm030_32bit_context', 'context at 0.3'), ('lm030_32bit_context', 'lm015_32bit_context', '0.15 against 0.3, both with context')):
        m = {r['id']: r['err'] for r in v[a]}; x = [dict(r, base=m[r['id']]) for r in v[b]]; q = lambda z: wer(z) - wer(z, 'base'); print('   %-38s %+.1f (%+.1f to %+.1f)' % (t, q(x), *boot(x, q)))
