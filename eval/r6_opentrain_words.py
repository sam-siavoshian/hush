"""Does a lower loss turn into fewer wrong words? On my own held-out clips (never the benchmark), every setting on the same clips.

    python eval/r6_opentrain_words.py decode                # base and two recipes, alone and voting, language model 0.3 and 0.15, beam 20
    python eval/r6_opentrain_words.py report                # word error rates, change, 95% intervals over talks
    python eval/r6_opentrain_words.py tokens                # where the loss fell: word pieces that were right before, or wrong ones; attention, CTC
"""
import os, sys, json, glob
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [ROOT, os.path.join(ROOT, 'eval')]
from r6_opentrain_harvest import OT
RUNS = os.environ.get('RUNS', 's_norms_3e4 s_enc_3e5').split(); LM = tuple(map(float, os.environ.get('LM', '0.3 0.15').split())); CTC = tuple(map(float, os.environ.get('CTC', '0.1').split())); VOTE = tuple(map(int, os.environ.get('VOTE', '0 1').split())); W = int(os.environ.get('WORKERS', 3)); SET = os.environ.get('SET', 'dev'); OUT = f'{OT}/words' + ('' if SET == 'dev' else '_' + SET)


def weights(run):
    import torch
    return torch.load(max(glob.glob(f'{OT}/runs/{run}/ema_*.pt'), key=lambda f: int(f.split('_')[-1][:-3])), map_location='cpu')


def parts(run):
    """'A': main model's run A. 'A+B': also the second model's run B ('+B': only that). 'A@0.5': halfway between the original and A."""
    if run == 'base': return {}, {}, 1.0
    r, _, al = run.partition('@'); a, _, b = r.partition('+')
    return weights(a) if a else {}, weights(b) if b else {}, float(al or 1)


def ratio(err, n, group, B=4000):
    """100 * errors / words, and its 95% interval when whole talks are drawn again (the same draws for every setting)."""
    G = sorted(set(group)); g = np.array(group); e = np.array([err[g == x].sum() for x in G]); m = np.array([n[g == x].sum() for x in G])
    j = np.random.default_rng(0).integers(0, len(G), (B, len(G))); return 100 * err.sum() / n.sum(), *np.percentile(100 * e[j].sum(1) / m[j].sum(1), [2.5, 97.5])


def decode():
    import torch; torch.set_num_threads(1)
    from hush.adapt import normalize_text
    from hush.ensemble import SECOND_MODEL
    from hush.recognizer import Recognizer
    from hush.trainer import word_errors
    from r6_opentrain_train import eval_sets
    ev, group = eval_sets(with_clear=SET == 'clear'); ev, group = ev[SET], group[SET]; os.makedirs(OUT, exist_ok=True)
    rec = Recognizer(device='cpu', beam=20, second_model=SECOND_MODEL, quantize=True); vote = rec.beam_search, rec._set_second
    rec.voting = False; rec.set_vocabulary([]); alone = rec.beam_search; own, own2 = dict(rec.model.named_parameters()), dict(rec.model2.named_parameters())
    done = {(r['run'], r['i'], r['vote'], r['lm'], r.get('ctc', .1)) for g in glob.glob(f'{OUT}/*.jsonl') for r in map(json.loads, open(g))}; kids = []
    for w in range(W):
        pid = os.fork()
        if pid: kids.append(pid); continue
        try:
            f = f'{OUT}/{w}.jsonl'; x2 = {}
            with torch.no_grad(), open(f, 'a') as out:
                for run in ['base'] + RUNS:
                    sd, sd2, al = parts(run); keep = [(o[k], o[k].clone()) for o, z in ((own, sd), (own2, sd2)) for k in z]
                    for o, z in ((own, sd), (own2, sd2)):
                        for k, v in z.items(): o[k].lerp_(v.float(), al)
                    if sd2 or x2.get('own'): x2 = {'own': bool(sd2)}
                    for i in range(w, len(ev), W):
                        todo = [(v, l, q) for v in VOTE for l in LM for q in CTC if (run, i, v, l, q) not in done]
                        if not todo: continue
                        c, ref = ev[i]; ref = normalize_text(ref); x = rec.normalize(c); a = rec._run_encoder(rec.model, x)
                        if i not in x2: x2[i] = rec._run_encoder(rec.model2, x)
                        for v, l, q in todo:
                            rec.beam_search = vote[0] if v else alone; u = rec.beam_search.weights; u['lm'] = l; h2 = .5 if v else 1; u['decoder'], u['ctc'] = (1 - q) * h2, q * h2
                            if v: u['decoder2'], u['ctc2'] = u['decoder'], u['ctc']
                            vote[1](x2[i])
                            hs = rec.beam_search(a); h = normalize_text(rec.tokens_to_text(hs[0].yseq.tolist()) if hs else '')
                            out.write(json.dumps(dict(run=run, i=i, vote=v, lm=l, ctc=q, talk=group[i], err=word_errors(ref, h), n=len(ref.split()), ref=ref, hyp=h)) + '\n'); out.flush()
                    for o, v in keep: o.copy_(v)
        except BaseException:
            import traceback; traceback.print_exc(); os._exit(1)
        os._exit(0)
    print('workers that failed:', sum(os.waitpid(p, 0)[1] != 0 for p in kids))


def report():
    import r6_opentrain_data as D
    R = {}; others = D.study()
    for f in glob.glob(f'{OUT}/*.jsonl'):
        for r in map(json.loads, open(f)):
            if r['talk'] not in others and r['run'] in ['base'] + RUNS and r['vote'] in VOTE and r['lm'] in LM and r.get('ctc', .1) in CTC: R.setdefault((r['vote'], r['lm'], r.get('ctc', .1)), {}).setdefault(r['run'], {})[r['i']] = r
    def line(name, new, old, ids):
        n, e, b = (np.array([x[i][k] for i in ids]) for x, k in ((old, 'n'), (new, 'err'), (old, 'err'))); t = [old[i]['talk'] for i in ids]; d = ratio(e - b, n, t)
        print(f'  {name:36s} WER {100 * e.sum() / n.sum():.1f}%' + ('' if new is old else f'  change {d[0]:+.1f} [{d[1]:+.1f}, {d[2]:+.1f}]  clips better/worse {(e < b).sum()}/{(e > b).sum()}'))
    both = lambda S: sorted(set.intersection(*(set(x) for x in S)))
    for (v, l, q), S in sorted(R.items()):
        ids = both(S.values()); print(f"{'both models vote' if v else 'main model alone'}, language model {l}, CTC {q}: {len(ids)} clips, {len({S['base'][i]['talk'] for i in ids})} talks, {sum(S['base'][i]['n'] for i in ids)} words")
        for run in ['base'] + [r for r in RUNS if r in S]: line(run, S[run], S['base'], ids)
        if q == CTC[0] and len(CTC) > 1:
            for run in S:
                print(f'  -- {run}: other CTC weights against {q}')
                for q2 in CTC[1:]:
                    if run in R.get((v, l, q2), {}): line(f'CTC {q2}', R[v, l, q2][run], S[run], both([R[v, l, q2][run], S[run]]))


def tokens():
    import torch; torch.set_num_threads(4)
    from torchaudio.functional import forced_align
    from espnet.nets.pytorch_backend.transformer.add_sos_eos import add_sos_eos
    from espnet.nets.pytorch_backend.transformer.mask import target_mask
    from hush.adapt import to_input, normalize_text
    from hush.trainer import word_errors
    from r6_opentrain_fast import encode
    from r6_opentrain_train import eval_sets, base_model
    f = f'{OUT}/tokens.npz'
    if os.path.exists(f): z = np.load(f); R = {r: (z[f'{r}_tok'], z[f'{r}_greedy']) for r in ['base'] + RUNS}; group = eval_sets()[1]['dev']; return tokens_report(R, group)
    ev, group = eval_sets(); ev, group = ev['dev'], group['dev']; m, tok = base_model('main'); m.eval(); own = dict(m.named_parameters())
    from hush.recognizer import ROOT as R0
    units = ['<blank>'] + [w.split()[0] for w in open(os.path.join(R0, 'pipelines', 'tokens', 'unigram5000_units.txt')).read().splitlines()] + ['<eos>']; R = {}
    with torch.no_grad():
        for run in ['base'] + RUNS:
            sd = {} if run == 'base' else weights(run); keep = {k: own[k].clone() for k in sd}; rows = []; greedy = []
            for k, v in sd.items(): own[k].copy_(v.float())
            for i, (c, text) in enumerate(ev):
                y = tok(text)
                with torch.autocast('cpu', dtype=torch.bfloat16):
                    e = encode(m, to_input(c).unsqueeze(0)); yi, yo = add_sos_eos(torch.tensor([y]), m.sos, m.eos, m.ignore_id)
                    p = m.decoder(yi, target_mask(yi, m.ignore_id), e, None)[0].float().log_softmax(-1)[0]; q = m.ctc.ctc_lo(e).float().log_softmax(-1)
                a = p[range(len(y)), y]; ar = p[:len(y)].argmax(-1) == torch.tensor(y)
                al = forced_align(q, torch.tensor([y]))[0][0]; best = q[0].argmax(-1); cs = []; cr = []; j = 0; seg = []
                for t in range(len(al)):            # frames of each word piece in the best path through the true text
                    if al[t] and (t == 0 or al[t] != al[t - 1]): seg.append([])
                    if al[t]: seg[-1].append(t)
                for s, z in zip(seg, y): v = q[0, s, z]; cs.append(float(v.max())); cr.append(bool((best[s] == z).any()))
                assert len(seg) == len(y)
                rows += [(i, float(-a[k]), bool(ar[k]), -cs[k], cr[k]) for k in range(len(y))]
                g = [int(x) for x in torch.unique_consecutive(best) if x]; h = normalize_text(''.join(units[x] for x in g).replace('▁', ' ')); ref = normalize_text(text); greedy.append((word_errors(ref, h), len(ref.split())))
            R[run] = np.array(rows, float), np.array(greedy)
            for k, v in keep.items(): own[k].copy_(v)
    np.savez(f, **{f'{r}_{k}': v for r, x in R.items() for k, v in zip(('tok', 'greedy'), x)})
    tokens_report(R, group)


def tokens_report(R, group):
    b, bg = R['base']; g = np.array(group)[b[:, 0].astype(int)]
    from r6_opentrain_loss import interval
    print(f'{len(b)} word pieces, {len(set(g))} talks; loss = -log probability of the true piece, given the true pieces before it (attention) or at its best frame (CTC)')
    for run in RUNS:
        x, xg = R[run]
        for name, l, r in (('attention', 1, 2), ('CTC', 3, 4)):
            ok = b[:, r] > 0; d = x[:, l] - b[:, l]
            print(f'{run} {name}: right {100 * ok.mean():.1f}% -> {100 * x[:, r].mean():.1f}%, change ' + '%+.1f [%+.1f, %+.1f]' % tuple(100 * v for v in interval(x[:, r] - b[:, r], g)) + f' | wrong->right {int((~ok & (x[:, r] > 0)).sum())}, right->wrong {int((ok & (x[:, r] == 0)).sum())}')
            print(f'    loss {b[:, l].mean():.3f} -> {x[:, l].mean():.3f}; was right ({ok.mean():.0%}): {b[ok, l].mean():.3f}, ' + '%+.3f [%+.3f, %+.3f]' % interval(d[ok], g[ok]) + f'; was wrong: {b[~ok, l].mean():.3f}, ' + '%+.3f [%+.3f, %+.3f]' % interval(d[~ok], g[~ok]) + f'; share of the fall from wrong ones {d[~ok].sum() / d.sum():.0%}')
        w = ratio(xg[:, 0] - bg[:, 0], bg[:, 1], group); print(f'    CTC alone, no search, no language model: WER {100 * bg[:, 0].sum() / bg[:, 1].sum():.1f}% -> {100 * xg[:, 0].sum() / bg[:, 1].sum():.1f}%, change ' + '%+.1f [%+.1f, %+.1f]' % w)


if __name__ == '__main__':
    dict(decode=decode, report=report, tokens=tokens)[sys.argv[1]]()
