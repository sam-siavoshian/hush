"""Held-out results of the second voice study from cached decodes, exactly as eval/voice_stats.py computes them
(words wrong per speaker and averaged over speakers; change against a base tag with a paired bootstrap, test
sentences resampled within each speaker, 4000 draws), reading decodes of either study and logging to
eval/voice2_results.log.

  python eval/voice2_stats.py --tags ens_split,ens_d150e2 --base ens_d150 --vs ens_b20 --actors M009,W036,W038 [--log]
"""
import argparse
from voice2_lib import *

ap = argparse.ArgumentParser(); ap.add_argument('--tags', required=True); ap.add_argument('--base', default='a'); ap.add_argument('--vs', default='')
ap.add_argument('--actors', default=','.join(ACTORS)); ap.add_argument('--refs', default='truth'); ap.add_argument('--log', action='store_true')
ap.add_argument('--note', default='')
ap.add_argument('--disjoint', action='store_true', help='only test clips whose sentence is in no training clip (not among the 20 recorded either)')
a = ap.parse_args()
actors = a.actors.split(',')
T = truth() if a.refs == 'truth' or a.disjoint else {}


def table(tag):
    """{actor: {clip: (errors, words)}}"""
    out = {}
    for ac in actors:
        p = find('dec', f'{ac}_{tag}.jsonl')
        fz = json.load(open(f'{FROZEN}/{ac}.json'))
        if not os.path.exists(p):
            continue
        d = {r['name']: r for r in map(json.loads, open(p))}
        if not all(k in d for k in fz['test']):
            continue
        out[ac] = {}
        seen = {T.get(k) for k in split(ac)['rec20'] + split(ac)['voiced']} if a.disjoint else set()
        for k in fz['test']:
            if T.get(k) in seen:
                continue
            ref = T.get(k, fz['text'][k]) if a.refs == 'truth' else fz['text'][k]
            out[ac][k] = (dist(ref, norm(d[k]['nbest'][0]['text']) if d[k]['nbest'] else ''), len(ref.split()))
    return out


def avg(t, acs, pick=None):
    ws = [sum(t[ac][n][0] for n in (pick[ac] if pick else t[ac])) / sum(t[ac][n][1] for n in (pick[ac] if pick else t[ac])) for ac in acs]
    return float(np.mean(ws)), ws


def paired(t, b, acs, rng, draws=4000):
    ds = []
    for _ in range(draws):
        pick = {ac: rng.choice(sorted(b[ac]), len(b[ac])) for ac in acs}
        ds.append(avg(t, acs, pick)[0] - avg(b, acs, pick)[0])
    return np.percentile(ds, [2.5, 97.5])


tabs = {tag: table(tag) for tag in set(a.tags.split(',') + [a.base] + ([a.vs] if a.vs else []))}
for tag in a.tags.split(','):
    t = tabs[tag]
    for other in [a.base] + ([a.vs] if a.vs else []):
        b = tabs[other]
        acs = [ac for ac in actors if ac in t and ac in b]
        if not acs or other == tag:
            continue
        rng = np.random.default_rng(0)
        m, ws = avg(t, acs); mb, wb = avg(b, acs); lo, hi = paired(t, b, acs, rng)
        per = []
        for ac, w, w0 in zip(acs, ws, wb):
            l, h = paired(t, b, [ac], np.random.default_rng(1), 2000)
            per.append(f'{ac} {100 * w:.1f} ({100 * (w - w0):+.1f} [{100 * l:+.1f}, {100 * h:+.1f}])')
        better = sum(w < w0 for w, w0 in zip(ws, wb)); worse = sum(w > w0 for w, w0 in zip(ws, wb))
        print(f'{tag:>14} vs {other:<8}: {100 * m:.1f}% vs {100 * mb:.1f}%  {100 * (m - mb):+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]  speakers better/worse {better}/{worse} | ' + ' | '.join(per))
        if a.log:
            log2(step='result', tag=tag, vs=other, refs=a.refs, disjoint=a.disjoint, clips=sum(len(t[ac]) for ac in acs), actors=acs, wer=round(m, 4), vs_wer=round(mb, 4), change=round(m - mb, 4),
                       ci=[round(float(lo), 4), round(float(hi), 4)], per_actor=[round(w, 4) for w in ws], vs_per_actor=[round(w, 4) for w in wb],
                       speakers_better=better, speakers_worse=worse, **({'note': a.note} if a.note else {}))
