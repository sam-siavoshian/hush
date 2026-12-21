"""Does a third lip-reading model lower Hush's word error rate? Reads the scores written by eval/third_score.py.

Baseline: the app's answer, i.e. the top of the two-model beam search (beam 20, 8-bit; cached in /home/user/data/mbr).
For each third model (and for both together), with weights tuned on split A (clips 0-199) and tested once on split B
(clips 300-499), 95% paired bootstrap interval over sentences, and sentences better / worse:

  alone      the third model's own beam search (beam 10, decoder + 0.1 CTC, no language model)
  rescore K  the top K of the app's list, re-ranked with  app score + w_att*decoder3 + w_ctc*ctc3 + w_len*words
  union      the app's list plus the third model's own top 10, re-ranked the same way (the closest a model with
             other word pieces gets to voting inside the beam; costs the third model's beam search and Hush's
             decoders on the new candidates)
  equal vote the same without tuning: the third model gets the weight each Hush model has (0.45 decoder, 0.05 CTC)

    python eval/third_eval.py                 # all models that have scores; appends to eval/third_results.log
"""
import sys, os, json, itertools, argparse, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from eval import third_lib as T
from eval.mbr_lib import fused

LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'third_results.log')
KS = (5, 10, 20, 100)                         # 100 = the whole list of the fused search


def log(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True)
    with open(LOG, 'a') as f: f.write(s + '\n')


def load(split, models):
    """Per clip: ref, app list (fused-beam order, exact beam scores), union extras per model, third-model scores."""
    cached = T.hush_lists(split)
    third = {m: T.read_jsonl(f'{T.OUT}/{m}_{split}.jsonl') for m in models}
    for m in models:                                               # scores for the other models' own candidates (cross step)
        for i, r in T.read_jsonl(f'{T.OUT}/{m}_{split}_x.jsonl').items():
            if i in third[m]: third[m][i]['sc'].update(r['sc'])
    extra = {m: T.read_jsonl(f'{T.OUT}/hush_{m}_{split}.jsonl') for m in models}
    rows = []
    for i in sorted(cached):
        if any(i not in third[m] for m in models): continue
        c = cached[i]
        app = sorted((u for u in c['hyps'] if 'fused' in u['rank'] and u['text'].strip()), key=lambda u: u['rank']['fused'])
        cand = {}                                                  # text -> dict(hush=score, rank=fused rank or None)
        for u in app:
            if 'sc' in u: cand[u['text']] = dict(text=u['text'], hush=u['beam']['fused'], rank=u['rank']['fused'], src='app')
        own = {}
        for m in models:
            tf = {u['text']: fused(u['sc']) for u in c['hyps'] if 'sc' in u}
            tf.update({t: fused(s) for t, s in extra[m].get(i, {}).get('sc', {}).items()})
            own[m] = [t for t in third[m][i]['own'] if t in tf]
            for t in own[m]:
                if t not in cand: cand[t] = dict(text=t, hush=tf[t], rank=None, src=m)   # teacher-forced fused score
        for x in cand.values():
            x['nw'] = len(x['text'].split())
            for m in models:
                s = third[m][i]['sc'].get(x['text'])
                x[m] = s                                           # [att, ctc, ntok] or None (candidate of the other model)
        top = app[0]['text'] if app else ''
        rows.append(dict(i=i, ref=c['ref'].strip(), top=top, cand=list(cand.values()), own=own,
                         alone={m: (third[m][i]['own'] or [''])[0] for m in models},
                         t={m: (third[m][i]['enc_s'], third[m][i]['score_s'], third[m][i]['n_scored'], third[m][i]['beam_s'], third[m][i]['frames']) for m in models}))
    return rows


def pick(rows, models, w, K=100, union=False, own_n=10):
    """w: per model (w_att, w_ctc), then w_len. Candidates: app list top K (+ the top own_n of the models' own lists when union)."""
    out = []
    for r in rows:
        best, bs = r['top'], -1e30
        allowed = None if own_n >= 10 else {t for m in models for t in r['own'][m][:own_n]}
        for x in r['cand']:
            if x['rank'] is None:
                if not union or (allowed is not None and x['text'] not in allowed): continue
            elif x['rank'] >= K: continue
            if any(x[m] is None for m in models): continue        # not scored by every model (rare: other model's own hyp)
            s = x['hush'] + w[-1] * x['nw'] + sum(wa * x[m][0] + wc * x[m][1] for m, (wa, wc) in zip(models, w[:-1]))
            if s > bs: best, bs = x['text'], s
        out.append(best)
    return out


def grid(models):
    one = [(a, c) for a in (0, 0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 1.0, 1.5) for c in (0, 0.05, 0.1, 0.2)]
    if len(models) == 2:
        one = [(a, c) for a in (0, 0.15, 0.3, 0.45, 0.7, 1.0) for c in (0, 0.05, 0.15)]
    return [tuple(g) for g in itertools.product(*([one] * len(models)), (0.0, 0.5, 1.0))]


def fmt(name, refs, base, new, tuned=''):
    p = {k: T.paired(refs[k], base[k], new[k]) for k in ('A', 'B')}
    b = p['B']
    return (f'{name:<52} A {p["A"]["wer"]:5.2f} ({p["A"]["delta"]:+.2f}, {p["A"]["better"]}/{p["A"]["worse"]})   B {b["wer"]:5.2f} ({b["delta"]:+.2f})  '
            f'CI95 [{b["lo"]:+.2f},{b["hi"]:+.2f}]  better/worse {b["better"]}/{b["worse"]}{tuned}')


def study(models):
    S = {k: load(k, models) for k in ('A', 'B')}
    refs = {k: [r['ref'] for r in S[k]] for k in S}
    base = {k: [r['top'] for r in S[k]] for k in S}
    tag = '+'.join(models)
    log(f'\n===== third model: {tag}   {time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime())}   LRS3 test, A = clips 0-199 ({len(S["A"])}), B = clips 300-499 ({len(S["B"])}) =====')
    log(f'{"app today: top of the two-model list":<52} A {T.wer(refs["A"], base["A"]) * 100:5.2f}                 B {T.wer(refs["B"], base["B"]) * 100:5.2f}')
    for m in models:
        log(fmt(f'{m} alone (own beam 10, no LM)', refs, base, {k: [r['alone'][m] for r in S[k]] for k in S}))
    orc = lambda f: {k: [min((x['text'] for x in r['cand'] if f(x)), key=lambda t: T.word_errors(r['ref'], t), default=r['top']) for r in S[k]] for k in S}
    for K in (10, 100):
        log(fmt(f'best entry of the app list, top {K}' if K < 100 else 'best entry of the whole app list', refs, base, orc(lambda x: x['rank'] is not None and x['rank'] < K)))
    log(fmt('best entry of app list + own top 10', refs, base, orc(lambda x: True)))
    G = grid(models); res = {}
    eq = tuple([(0.45, 0.05)] * len(models)) + (0.0,)
    for union in (False, True):
        for K in (KS if not union else (100,)):
            name = (f'rescore app top {K}' if K < 100 else 'rescore whole app list') if not union else 'union: app list + own top 10'
            if K == 10 or union:
                log(fmt(f'{name}, equal vote (no tuning)', refs, base, {k: pick(S[k], models, eq, K, union) for k in S}))
            err = lambda g, k: sum(T.word_errors(r, h) for r, h in zip(refs[k], pick(S[k], models, g, K, union)))
            ea = [err(g, 'A') for g in G]
            g = G[int(np.argmin(ea))]
            new = {k: pick(S[k], models, g, K, union) for k in S}
            log(fmt(f'{name}, tuned on A', refs, base, new, f'  <- {g}'))
            res[(union, K)] = (min(ea), g, new)
            # the other direction, as a check on the tuning: tuned on B, tested on A
            gb = G[int(np.argmin([err(g2, 'B') for g2 in G]))]
            pa = T.paired(refs['A'], base['A'], pick(S['A'], models, gb, K, union))
            log(f'{"   check: tuned on B, tested on A":<52} A {pa["wer"]:5.2f} ({pa["delta"]:+.2f})  CI95 [{pa["lo"]:+.2f},{pa["hi"]:+.2f}]  better/worse {pa["better"]}/{pa["worse"]}  <- {gb}')
    # what do the extra candidates do without the third model's scores? (its weights forced to zero, word bonus tuned on A)
    G0 = [tuple([(0.0, 0.0)] * len(models)) + (b,) for b in (0.0, 0.5, 1.0)]
    g0 = min(G0, key=lambda g: sum(T.word_errors(r, h) for r, h in zip(refs['A'], pick(S['A'], models, g, 100, True))))
    log(fmt('union, third-model scores NOT used (ablation)', refs, base, {k: pick(S[k], models, g0, 100, True) for k in S}, f'  <- {g0}'))
    # the one pre-registered comparison: the setting (K, union, weights) with the fewest errors on A, tested on B
    (union, K), (e, g, new) = min(res.items(), key=lambda kv: kv[1][0])
    b = T.paired(refs['B'], base['B'], new['B'])
    log(f'CHOSEN ON A: {"union" if union else "rescore"} K={K} weights {g}:  B {b["wer"]:.2f} ({b["delta"]:+.2f})  CI95 [{b["lo"]:+.2f},{b["hi"]:+.2f}]  '
        f'better/worse {b["better"]}/{b["worse"]}  => {"interval excludes zero" if b["hi"] < 0 or b["lo"] > 0 else "interval includes zero"}')
    # cheaper variant looked at after the fact (not part of the choice above): only the app's top 10 plus the own top 10
    err10 = lambda g: sum(T.word_errors(r, h) for r, h in zip(refs['A'], pick(S['A'], models, g, 10, True)))
    g10 = G[int(np.argmin([err10(g) for g in G]))]
    log(fmt('union of app top 10 + own top 10, tuned on A', refs, base, {k: pick(S[k], models, g10, 10, True) for k in S}, f'  <- {g10}  (post hoc)'))
    # how many of the own candidates are needed? (post hoc; they still come from a beam-10 search)
    gn = {}
    for n in (1, 3, 5):
        gn[n] = G[int(np.argmin([sum(T.word_errors(r, h) for r, h in zip(refs['A'], pick(S['A'], models, g, 10, True, n))) for g in G]))]
        log(fmt(f'union of app top 10 + own top {n}, tuned on A', refs, base, {k: pick(S[k], models, gn[n], 10, True, n) for k in S}, f'  <- {gn[n]}  (post hoc)'))
    # confirmation set C (261 clips never used for any tuning), weights from A
    if os.path.exists(f'{T.OUT}/nbest_C.jsonl') and all(os.path.exists(f'{T.OUT}/{m}_C.jsonl') for m in models):
        C = load('C', models); rc = [r['ref'] for r in C]; bc = [r['top'] for r in C]
        if len(C) >= 250:
            log(f'-- confirmation set C: clips 200-299 and 500-660 ({len(C)}), nothing tuned on it; weights are the ones tuned on A --')
            log(f'{"app today":<52} C {T.wer(rc, bc) * 100:5.2f}')
            def cline(name, newc, newb):
                p = T.paired(rc, bc, newc); q = T.paired(refs['B'] + rc, base['B'] + bc, newb + newc)
                log(f'{name:<52} C {p["wer"]:5.2f} ({p["delta"]:+.2f})  CI95 [{p["lo"]:+.2f},{p["hi"]:+.2f}]  better/worse {p["better"]}/{p["worse"]}   |  B+C ({len(rc) + len(refs["B"])}) '
                    f'{q["wer"]:5.2f} ({q["delta"]:+.2f})  CI95 [{q["lo"]:+.2f},{q["hi"]:+.2f}]  better/worse {q["better"]}/{q["worse"]}')
            for m in models: cline(f'{m} alone', [r['alone'][m] for r in C], [r['alone'][m] for r in S['B']])
            for (un, k), (_, gg, nw) in res.items():
                if k in (10, 100):
                    cline(('union' if un else f'rescore app top {k}' if k < 100 else 'rescore whole app list') + ', tuned on A', pick(C, models, gg, k, un), nw['B'])
            cline('union, equal vote (no tuning)', pick(C, models, eq, 100, True), pick(S['B'], models, eq, 100, True))
            cline('union, third-model scores NOT used (ablation)', pick(C, models, g0, 100, True), pick(S['B'], models, g0, 100, True))
            cline('union of app top 10 + own top 10, tuned on A', pick(C, models, g10, 10, True), pick(S['B'], models, g10, 10, True))
            for n in gn: cline(f'union of app top 10 + own top {n}, tuned on A', pick(C, models, gn[n], 10, True, n), pick(S['B'], models, gn[n], 10, True, n))
            cline(f'CHOSEN ON A ({"union" if union else "rescore"} K={K})', pick(C, models, g, K, union), new['B'])
            oc = [min((x['text'] for x in r['cand']), key=lambda t: T.word_errors(r['ref'], t), default=r['top']) for r in C]
            log(f'{"best entry of app list + own top 10":<52} C {T.wer(rc, oc) * 100:5.2f}')
    # two-fold pooled (each half scored with weights tuned on the other half), 400 sentences
    for union, K in ((False, 10), (False, 100), (True, 100)):
        err = lambda g, k: sum(T.word_errors(r, h) for r, h in zip(refs[k], pick(S[k], models, g, K, union)))
        ga = G[int(np.argmin([err(g, 'A') for g in G]))]; gb = G[int(np.argmin([err(g, 'B') for g in G]))]
        new = pick(S['A'], models, gb, K, union) + pick(S['B'], models, ga, K, union)
        p = T.paired(refs['A'] + refs['B'], base['A'] + base['B'], new)
        log(f'{"two-fold, A and B pooled (400): " + ("union" if union else f"rescore top {K}" if K < 100 else "rescore whole list"):<52} {p["wer"]:5.2f} ({p["delta"]:+.2f})  '
            f'CI95 [{p["lo"]:+.2f},{p["hi"]:+.2f}]  better/worse {p["better"]}/{p["worse"]}')
    for m in models:
        t = np.array([r['t'][m] for r in S['B']], dtype=float)   # split B (all run with the decoder cache of hush/fast.py)
        log(f'time, {m}, split B, 2 threads on the shared CPU, mean {t[:, 4].mean() / 25:.1f} s of video: encoder {t[:, 0].mean():.2f} s, scoring {t[:, 2].mean():.0f} candidates '
            f'{t[:, 1].mean():.2f} s ({t[:, 1].sum() / t[:, 2].sum() * 10:.2f} s per 10), own beam search {t[:, 3].mean():.2f} s per sentence')
    if os.path.exists(f'{T.OUT}/nbest_C.jsonl') and all(os.path.exists(f'{T.OUT}/{m}_C.jsonl') for m in models):
        latency(models)
    return res


def latency(models, today=2.62, enc_today=0.5):
    """Mac estimate by ratio: every step is timed on split C in this study with 2 threads on the same shared CPU, next to
    Hush's own fused search (8-bit) on the same clips; the Mac's fused search is today - 2 encoders = 1.62 s."""
    hc = T.hush_lists('C'); ids = sorted(hc)
    search = np.mean([hc[i]['sec']['fused'] for i in ids]); enc2 = np.mean([hc[i]['sec']['enc'] for i in ids])
    mac_search = today - 2 * enc_today
    log(f'-- latency, split C ({len(ids)} clips), here: Hush two encoders {enc2:.2f} s, fused search (beam 20, 8-bit) {search:.2f} s; Mac today {today} s = 2 x {enc_today} + {mac_search:.2f} --')
    tot_r = tot_u = today
    for m in models:
        t = T.read_jsonl(f'{T.OUT}/{m}_C.jsonl')
        e = np.mean([t[i]['enc_s'] for i in ids]); b = np.mean([t[i]['beam_s'] for i in ids])
        per10 = sum(t[i]['score_s'] for i in ids) / sum(t[i]['n_scored'] for i in ids) * 10
        me, mb, m10 = e / (enc2 / 2) * enc_today, b / search * mac_search, per10 / search * mac_search
        tf10 = 0.23 / 2.17 * mac_search            # Hush's decoders + LM on 10 new candidates: eval/mbr_results.log, 61 entries in 1.38 s vs 2.17 s search
        r, u = me + m10, me + mb + 2 * m10 + tf10
        tot_r += r; tot_u += u
        log(f'   {m}: here encoder {e:.2f} s, own beam 10 (full precision) {b:.2f} s, scoring 10 candidates {per10:.2f} s  => Mac CPU about: encoder {me:.2f} s, '
            f'own beam {mb:.2f} s, scoring 10 {m10:.2f} s, Hush scoring its 10 new candidates {tf10:.2f} s')
        log(f'   {m}: re-rank the app top 10: +{r:.2f} s;  union (encoder + own beam + score 20 + Hush on 10 new): +{u:.2f} s one after the other')
    log(f'   total per sentence: re-rank {tot_r:.2f} s, union {tot_u:.2f} s (budget 3 s; today {today} s). Assumes the Mac speeds every step up alike; nothing was run on a Mac.')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--models', default='braven,visper'); ap.add_argument('--both', action='store_true')
    a = ap.parse_args()
    ms = [m for m in a.models.split(',') if all(os.path.exists(f'{T.OUT}/{m}_{s}.jsonl') for s in 'AB')]
    for m in ms: study([m])
    if a.both and len(ms) > 1: study(ms)
