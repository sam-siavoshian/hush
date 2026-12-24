"""After the result of r7_signal_blood.py (exploratory, not in the plan): does the reader itself use what its encoder shows about P and B, T and D?
The model scores the clip's whole sentence with either letter; no sound, no time marks and no fitting are involved, so nothing can leak there.
  python eval/r7_signal_known.py score     # writes the score differences
  python eval/r7_signal_known.py test"""
import glob, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
IN, OUT = '/home/user/data/r7sig/lomb', '/home/user/data/r7sig/known.npz'
W = [dict(b='BIN', l='LAY', p='PLACE', s='SET'), dict(b='BLUE', g='GREEN', r='RED', w='WHITE'), dict(a='AT', b='BY', i='IN', w='WITH'), None,
     dict(zip('z0123456789', 'ZERO ZERO ONE TWO THREE FOUR FIVE SIX SEVEN EIGHT NINE'.split())), dict(a='AGAIN', n='NOW', p='PLEASE', s='SOON')]


def score():
    import torch, torch.nn.functional as F
    from hush.adapt import Tokenizer
    from hush.recognizer import Recognizer
    torch.set_num_threads(2); rec = Recognizer(beam=5, quantize=False); tok = Tokenizer(rec.token_list); m = rec.model; eos = len(rec.token_list) - 1; res = []
    from espnet.nets.pytorch_backend.transformer.mask import subsequent_mask
    def both(e, u):
        ids = [int(i) for i in tok(' '.join(w[c] if w else c.upper() for w, c in zip(W, u)))]
        lp = F.log_softmax(m.ctc.ctc_lo(e[None]), -1).transpose(0, 1); c = -F.ctc_loss(lp, torch.tensor([ids]), torch.tensor([len(e)]), torch.tensor([len(ids)]), blank=0, reduction='sum')
        y = torch.tensor([[eos] + ids]); out = m.decoder(y, subsequent_mask(y.shape[1])[None], e[None], None)[0]
        a = F.log_softmax(out, -1)[0, torch.arange(y.shape[1]), torch.tensor(ids + [eos])].sum(); return float(a), float(c)
    with torch.no_grad():
        for f in sorted(glob.glob(IN + '/*.npz')):
            n = os.path.basename(f)[:-4]; u = n.split('_')[2]
            if u[3] not in 'bptd': continue
            e = torch.tensor(np.load(f)['enc'].astype(np.float32)); x, y = ('p', 'b') if u[3] in 'pb' else ('t', 'd')
            p, q = both(e, u[:3] + x + u[4:]), both(e, u[:3] + y + u[4:]); res.append((n, u[3], p[0] - q[0], p[1] - q[1]))
    np.savez(OUT, n=[r[0] for r in res], l=[r[1] for r in res], a=[r[2] for r in res], c=[r[3] for r in res]); print(len(res), 'scored')


def test():
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()): import eval.r7_signal_blood as B
    z = np.load(OUT); at = {n: (a, c) for n, a, c in zip(z['n'], z['a'], z['c'])}; names = [d['name'] for d in B.D]; rng = np.random.default_rng(0)
    for a, b in (('p', 'b'), ('t', 'd')):
        k = np.flatnonzero(np.isin(B.L, [a, b])); y = B.L[k] == a; s = B.S[k]; E = np.stack([B.D[i]['enc'] for i in k]).reshape(len(k), 17, -1)
        M = np.array([at[names[i]] for i in k]); P = {'reader, attention': M[:, 0], 'reader, CTC': M[:, 1], 'reader, 0.9 + 0.1': .9 * M[:, 0] + .1 * M[:, 1], 'probe on the encoder': B.oof(E.reshape(len(k), -1), y.astype(float), s)}
        z1 = lambda v: v / v.std(); P['reader + probe'] = z1(P['reader, 0.9 + 0.1']) + z1(P['probe on the encoder']); ref = P['reader, 0.9 + 0.1']
        for t, i in (('6 to 3 pictures before', slice(0, 4)), ('2 before to 1 after', slice(4, 8)), ('2 to 5 after', slice(8, 12)), ('6 to 10 after', slice(12, 17))): P['probe, ' + t] = B.oof(E[:, i].reshape(len(k), -1), y.astype(float), s)
        u = np.unique(s); ids = [np.flatnonzero(s == v) for v in u]; Q = [np.concatenate([ids[i] for i in rng.integers(0, len(u), len(u))]) for _ in range(1000)]
        print(f'\n{a.upper()} from {b.upper()}: {len(k)} clips, {len(u)} people; order right, and against the reader')
        for n, p in P.items(): print('  %-34s%.3f (%.3f to %.3f)   %+.3f (%+.3f to %+.3f)' % (n, B.auc(p, y), *np.percentile([B.auc(p[w], y[w]) for w in Q], [2.5, 97.5]), B.auc(p, y) - B.auc(ref, y), *np.percentile([B.auc(p[w], y[w]) - B.auc(ref[w], y[w]) for w in Q], [2.5, 97.5])))
        for c in 'pl': w = np.array([B.D[i]['cond'] == c for i in k]); print('   ', dict(p='plain', l='Lombard')[c], 'reader %.3f, probe %.3f' % (B.auc(ref[w], y[w]), B.auc(P['probe on the encoder'][w], y[w])))


if __name__ == '__main__': dict(score=score, test=test)[sys.argv[1]]()
