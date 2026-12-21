"""Table of held-out results from cached decodes: per speaker, average, and a paired bootstrap (test sentences
resampled within each speaker, 2000 draws) of the change against a baseline tag.

  python eval/selfadapt_stats.py --tags m1,pl_ens,sup150 --base m1 [--sup sup150] [--set test]
"""
import argparse, json
import numpy as np
from selfadapt_lib import *

ap = argparse.ArgumentParser(); ap.add_argument('--tags', required=True); ap.add_argument('--base', default='m1')
ap.add_argument('--sup', default='', help='tag of the all-labels run: report the share of its gain that each tag recovers')
ap.add_argument('--actors', default=','.join(ACTORS)); ap.add_argument('--set', default='test'); ap.add_argument('--log', action='store_true')
a = ap.parse_args()


def table(tag):
    """{actor: (errors per clip, words per clip)} aligned by clip name."""
    out = {}
    for actor in a.actors.split(','):
        d = read_dec('M007' if a.set == 'lrs3' and tag == a.base else actor, a.set, tag)   # the unadapted model is the same for everyone
        if d:
            out[actor] = {n: (edit_ops(r['ref'], r['nbest'][0]['text'] if r['nbest'] else '')[1], len(r['ref'].split())) for n, r in d.items()}
    return out


def avg_wer(t, actors, pick=None):
    ws = []
    for ac in actors:
        names = pick[ac] if pick else sorted(t[ac])
        ws.append(sum(t[ac][n][0] for n in names) / sum(t[ac][n][1] for n in names))
    return float(np.mean(ws)), ws


base = table(a.base); sup = table(a.sup) if a.sup else None
rng = np.random.default_rng(0)
for tag in a.tags.split(','):
    t = table(tag)
    actors = [ac for ac in a.actors.split(',') if ac in t and ac in base and len(t[ac]) == len(base[ac]) and (not sup or ac in sup)]
    if not actors:
        print(f'{tag:>16}: no complete decodes'); continue
    m, ws = avg_wer(t, actors); mb, _ = avg_wer(base, actors)
    diffs, recs = [], []
    for _ in range(2000):
        pick = {ac: rng.choice(sorted(base[ac]), len(base[ac])) for ac in actors}
        x, b = avg_wer(t, actors, pick)[0], avg_wer(base, actors, pick)[0]
        diffs.append(x - b)
        if sup:
            s = avg_wer(sup, actors, pick)[0]
            recs.append((b - x) / (b - s) if b - s > 1e-9 else np.nan)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    d_sent = [t[ac][n][0] - base[ac][n][0] for ac in actors for n in base[ac]]   # errors per sentence, tag minus base
    counts = dict(sent_better=sum(d < 0 for d in d_sent), sent_worse=sum(d > 0 for d in d_sent), sent_same=sum(d == 0 for d in d_sent),
                  spk_better=sum(w < wb for w, wb in zip(ws, avg_wer(base, actors)[1])), spk_worse=sum(w > wb for w, wb in zip(ws, avg_wer(base, actors)[1])))
    line = f'{tag:>16}: avg {m:.1%} (base {mb:.1%}, change {100 * (m - mb):+.1f} pts, 95% CI {100 * lo:+.1f} to {100 * hi:+.1f}) | ' + ' '.join(f'{ac} {w:.1%}' for ac, w in zip(actors, ws))
    res = dict(step='result', tag=tag, base=a.base, set=a.set, actors=actors, wer=round(m, 4), base_wer=round(mb, 4), ci=[round(lo, 4), round(hi, 4)],
               per_actor=[round(w, 4) for w in ws], **counts)
    line += ' | sentences better/worse/same {sent_better}/{sent_worse}/{sent_same}, speakers better/worse {spk_better}/{spk_worse}'.format(**counts)
    if sup:
        ms = avg_wer(sup, actors)[0]
        rl, rh = np.nanpercentile(recs, [2.5, 97.5])
        line += f' | recovers {(mb - m) / (mb - ms):.0%} of the all-labels gain (CI {rl:.0%} to {rh:.0%})'
        res.update(recovered=round((mb - m) / (mb - ms), 3), recovered_ci=[round(rl, 3), round(rh, 3)], sup=a.sup)
    print(line)
    if a.log: log_result(**res)
