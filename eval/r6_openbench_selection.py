"""How do the sentences that were kept differ from those that were not? Selection by agreement of two recognizers favours
clear speech, so a benchmark built that way may be easier than real life. Needs: pip install wordfreq (only for this script).

  python eval/r6_openbench_selection.py
"""
import sys, os, glob, collections
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from wordfreq import zipf_frequency
from eval.openbench import normalize, LISTS, meta, code
from eval.r6_openbench_build import B, jload

T = [r for f in sorted(glob.glob(f'{B}/text/*.json')) for r in jload(f)]
used = {c.get('was') or code(c['id']) for s in ('dev', 'report') if os.path.exists(f'{LISTS}/{s}.jsonl') for c in meta(s)}
if os.path.exists(f'{B}/sealed.jsonl'):
    import json; used |= {c.get('was') or code(c['id']) for l in open(f'{B}/sealed.jsonl') for c in [json.loads(l)]}
def row(name, R):
    if not R: return
    W = [normalize(r['text']).split() for r in R]; n = np.array([len(w) for w in W]); d = np.array([r['end'] - r['start'] for r in R])
    z = np.array([zipf_frequency(w.lower(), 'en') for x in W for w in x])
    print(f'{name:42s}{len(R):6d}{n.mean():8.1f}{d.mean():9.2f}{np.median(n / d):9.2f}{100 * (z < 4).mean():10.1f}%{100 * (z < 3).mean():9.1f}%{100 * np.mean([any(zipf_frequency(w.lower(), "en") < 3 for w in x) for x in W]):10.0f}%')
print(f"{'sentences':42s}{'n':>6s}{'words':>8s}{'seconds':>9s}{'words/s':>9s}{'uncommon':>11s}{'rare':>10s}{'with rare':>11s}")
row('recognizers agree', [r for r in T if r['agree']]); row('recognizers disagree (left out)', [r for r in T if not r['agree']])
row('agree, but captions differ (left out)', [r for r in T if r['agree'] and r['caption'] is False])
row('in the benchmark', [r for r in T if r['agree'] and code(f"{r['rec']}-{round(r['start'] * 100):06d}") in used])
print('words/s: for left-out sentences without the 0.3 s of padding on each side, so slightly too high. uncommon/rare: under 100 / 10 uses per million words.')
