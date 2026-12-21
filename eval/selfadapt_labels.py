"""Make pseudo-label files from cached decodes and report how wrong they are (references are used for the report only).

  python eval/selfadapt_labels.py report --tag ens20            # pseudo-label quality by confidence / agreement
  python eval/selfadapt_labels.py make --tag ens20 --name pl_ens [--keep 0.5] [--min-conf -0.87]
  python eval/selfadapt_labels.py make --tag ens20 --name mask_ens --trust agree:m1,m2   # word trust for --loss masked
  python eval/selfadapt_labels.py make --tag X --name semi20 --labelled 20              # first 20 clips: true text
  --boundary (with --trust): also distrust the first and last word and the end-of-sentence token of every pseudo-label
"""
import json, argparse
import numpy as np
from selfadapt_lib import *


def align_same(a, b):
    """For each word of a: is it matched (same word) in the word alignment of a against b."""
    return edit_ops(b, a)[0]


def word_trust(actor, tag, spec, d, sets='pool'):
    """spec 'agree:t1,t2' -> a word of the label is trusted if the top guess of every other decode has it at the
    aligned place; 'nbest:0.8' -> if hypotheses holding >= 0.8 of the n-best posterior mass have it."""
    kind, arg = spec.split(':')
    out = {}
    if kind == 'agree':
        others = [{k: v for w in sets.split(',') for k, v in read_dec(actor, w, t).items()} for t in arg.split(',')]
        for n, r in d.items():
            top = r['nbest'][0]['text'] if r['nbest'] else ''
            ok = np.ones(len(top.split()), bool)
            for o in others:
                ot = o[n]['nbest'][0]['text'] if n in o and o[n]['nbest'] else ''
                ok &= np.array(align_same(top, ot), bool) if top else ok
            out[n] = ok.astype(int).tolist()
    else:
        thr = float(arg)
        for n, r in d.items():
            nb = r['nbest']
            top = nb[0]['text'] if nb else ''
            if not top:
                out[n] = []; continue
            s = np.array([h['score'] for h in nb]); p = np.exp(s - s.max()); p /= p.sum()
            m = np.zeros(len(top.split()))
            for h, pi in zip(nb, p):
                m += pi * np.array(align_same(top, h['text']), float)
            out[n] = (m >= thr).astype(int).tolist()
    return out


def report(a):
    for actor in a.actors.split(','):
        d = read_dec(actor, 'pool', a.tag)
        if not d: continue
        names = sorted(d, key=lambda n: -conf(d[n]['nbest'][0]) if d[n]['nbest'] else 9)
        refs = [d[n]['ref'] for n in names]; hyps = [d[n]['nbest'][0]['text'] if d[n]['nbest'] else '' for n in names]
        errs = [edit_ops(r, h)[1] for r, h in zip(refs, hyps)]; nw = [len(r.split()) for r in refs]
        line = f'{actor} {a.tag}: all {sum(errs) / sum(nw):.3f}'
        for frac in (0.25, 0.5, 0.75):
            k = int(len(names) * frac)
            line += f' | top{int(frac * 100)}% {sum(errs[:k]) / sum(nw[:k]):.3f} (conf>={conf(d[names[k - 1]]["nbest"][0]):.2f})'
        ins = sum(max(0, len(h.split()) - len(r.split())) for r, h in zip(refs, hyps)); dele = sum(max(0, len(r.split()) - len(h.split())) for r, h in zip(refs, hyps))
        line += f' | hyp words {sum(len(h.split()) for h in hyps)} vs ref {sum(nw)}'
        print(line)
        for spec in a.trust.split(';') if a.trust else []:
            tr = word_trust(actor, a.tag, spec, d)
            ok = tot = kept = right_all = 0
            for n in names:
                top = d[n]['nbest'][0]['text'] if d[n]['nbest'] else ''
                good = edit_ops(d[n]['ref'], top)[0]
                tot += len(good); right_all += sum(good); kept += sum(tr[n]); ok += sum(g and t for g, t in zip(good, tr[n]))
            print(f'   trust {spec}: label words right {right_all / tot:.3f}; trusted {kept / tot:.2f} of words, of which right {ok / max(1, kept):.3f}')


def make(a):
    for actor in a.actors.split(','):
        d, order = {}, []
        for which in a.sets.split(','):   # 'pool' (the 150 clips of the main study) and/or 'pool2' (extra clips)
            d.update(read_dec(actor, which, a.tag)); order += [n for n, _, _ in actor_data(actor, which)]
        assert all(n in d for n in order), f'{actor}: decode {a.tag} incomplete'
        lab_true = order[:a.labelled]; unl = order[a.labelled:]
        if a.unlabelled: unl = unl[:a.unlabelled]
        c = {n: conf(d[n]['nbest'][0]) if d[n]['nbest'] else -9 for n in unl}
        keep = sorted(unl, key=lambda n: -c[n])[:int(round(len(unl) * a.keep))]
        keep = [n for n in unl if n in set(keep) and c[n] >= a.min_conf and d[n]['nbest'][0]['text']]
        tr = word_trust(actor, a.tag, a.trust, d, a.sets) if a.trust else None
        out = {}
        for n in lab_true:
            out[n] = d[n]['ref'] if not tr else dict(text=d[n]['ref'], trust=[1] * len(d[n]['ref'].split()))
        for n in keep:
            t = d[n]['nbest'][0]['text']
            out[n] = t if not tr else dict(text=t, trust=tr[n])
            if tr and a.boundary and len(tr[n]) > 2:  # the model drops first/last words: do not teach it where sentences start and end
                out[n]['trust'] = [0] + tr[n][1:-1] + [0]; out[n]['eos'] = 0
        json.dump(out, open(f'{OUT}/labels/{actor}_{a.name}.json', 'w'))
        w = wer([d[n]['ref'] for n in keep], [d[n]['nbest'][0]['text'] for n in keep]) if keep else 0
        log_result(step='labels', actor=actor, name=a.name, teacher=a.tag, labelled=len(lab_true), pseudo=len(keep), pseudo_wer=round(w, 4),
                   trust=a.trust or None)


ap = argparse.ArgumentParser(); ap.add_argument('cmd'); ap.add_argument('--actors', default='M007,W040,M005'); ap.add_argument('--tag', required=True)
ap.add_argument('--name'); ap.add_argument('--keep', type=float, default=1.0); ap.add_argument('--min-conf', type=float, default=-99)
ap.add_argument('--trust', default=''); ap.add_argument('--boundary', action='store_true'); ap.add_argument('--sets', default='pool'); ap.add_argument('--labelled', type=int, default=0); ap.add_argument('--unlabelled', type=int, default=0)
a = ap.parse_args()
{'report': report, 'make': make}[a.cmd](a)
