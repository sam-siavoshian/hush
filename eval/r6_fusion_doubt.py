"""Do the words the app underlines as doubtful (hush/wordnet.py) stay as telling when the list comes from the search with context? No model.
  python eval/r6_fusion_doubt.py SPLIT SUFFIX"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval.r6_fusion_rep import *
from eval.r6_fusion_gate import D
from hush import wordnet
import difflib
split, suffix = sys.argv[1:3]; cl = load(split)
for a in (None, 'b', 'c0', 'x'):
    run = load_run(split, a + suffix) if a else None; n = [[0, 0], [0, 0]]
    for c in cl:
        if a and a in c['lp'] and D(c, a)[0] / max(1, c['nw'][0]) > 0.6: h = [(x['text'], x['am'] + x['f']) for x in run[c['i']]['nbest'][:10]]
        else: h = list(zip(c['text'], c['s'].tolist()))[:10]
        slots = [s for s in wordnet.build([t for t, _ in h], [s for _, s in h]) if s['top']]; ref = c['ref'].split()
        ok = set(); [ok.update(range(m.a, m.a + m.size)) for m in difflib.SequenceMatcher(None, [s['top'] for s in slots], ref, False).get_matching_blocks()]
        for k, s in enumerate(slots): n[wordnet.flagged(s)][k not in ok] += 1
    (r0, w0), (r1, w1) = n; print(f'{a or "plain search":13s} words underlined {100 * (r1 + w1) / (r0 + w0 + r1 + w1):.1f}%, of them wrong {100 * w1 / (r1 + w1):.0f}%, wrong words that are underlined {100 * w1 / (w0 + w1):.0f}%, errors among the rest {100 * w0 / (r0 + w0):.1f}%')
