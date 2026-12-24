"""Does personal training overfit? Loss per token on a person's test clips after every pass, by learning rate and number of
clips. Also, by loss and by words, on 40 spare clips of the training days (which the app could hold back): would they have shown
that training made things worse? Main model alone, beam 10. The recorded 20 come first, then the others in random order. Resumable; one JSON per cell in $HUSH_DATA/subspace/curve/.

--start FILE --tag T: train from a learned start (r6_subspace_dirs.py, r6_subspace_reptile.py); its loss before any training is
the cell n-1. The weights halfway back are then halfway to the original weights.

  python eval/r6_subspace_curve.py run --people S02 ; python eval/r6_subspace_curve.py report ; python eval/r6_subspace_curve.py compare
"""
from r6_subspace_lib import *
CELLS = [(20, 1e-4, 0), (20, 1e-4, 1), (50, 1e-4, 0), (50, 1e-4, 1), (20, 3e-5, 0), (50, 3e-5, 0), (20, 3e-5, 1), (50, 3e-5, 1), (5, 1e-4, 0), (0, 1e-4, 0), (0, 3e-5, 0)]   # clips (0 = all), rate, seed
# Is it the recordings with uncertain timing? The recorded 20 without them, and without as many others (control).
LATE = {'S02': 'R010', 'S03': 'R013'}; CELLS_LATE = [('late', 1e-4, 0), ('late', 1e-4, 1), ('other', 1e-4, 0), ('other', 1e-4, 1)]
OUT = f'{S}/curve'


@torch.no_grad()
def losses(P, data):
    """[(attention loss with label smoothing, the plain negative log likelihood, CTC loss, tokens)], sums over a clip."""
    m = P.model.eval(); out = []
    for c, ys in data:
        with torch.autocast('cpu', torch.bfloat16): enc, _ = m.encoder(A.to_input(c).unsqueeze(0), None)
        enc = enc.float(); y = torch.tensor(ys); a, b = A.add_sos_eos(y.unsqueeze(0), m.sos, m.eos, m.ignore_id)
        pred, _ = m.decoder(a, A.target_mask(a, m.ignore_id), enc, None); lp = A.F.log_softmax(m.ctc.ctc_lo(enc), -1).transpose(0, 1)
        ctc = A.F.ctc_loss(lp, y.unsqueeze(0), torch.tensor([enc.shape[1]]), torch.tensor([len(ys)]), blank=0, reduction='sum', zero_infinity=True)
        out.append([round(float(v), 4) for v in (m.criterion(pred, b), A.F.cross_entropy(pred[0], b[0], reduction='sum'), ctc)] + [len(ys) + 1])
    return out


def run(a):
    from eval import cohort as C
    from hush.recognizer import Recognizer
    torch.set_num_threads(1); P = Personal(); rec = Recognizer(beam=10); torch.set_num_threads(1)
    rec.model.load_state_dict(P.model.state_dict()); P.model = rec.model; q = dict(rec.model.named_parameters()); P.params = [q[n] for n in P.names]
    start = torch.load(f'{S}/{a.start}.pt')['m'].float() if a.start else None
    for spk in a.people.split(','):
        first, rest = cohort_clips(C, spk)
        sets = dict(test=C.load(spk, 'test'), spare=rest[-40:]); pool = first + rest[:-40]; rng = random.Random(5)
        late = [x for x in first if LATE.get(spk, '-') not in x[0]]; ok = rng.sample(late, len(late) - (len(first) - len(late))); drop = {x[0] for x in late} - {x[0] for x in ok}
        part = dict(late=late, other=[x for x in first if x[0] not in drop])
        def measure(which=('test', 'spare'), read=False):
            r = {w: losses(P, P.pairs([(c, t) for _, c, t in sets[w]])) for w in which}
            if read: r['read'] = {w: [(k, t, (rec(c, nbest=1) or [dict(text='')])[0]['text']) for k, c, t in sets[w]] for w in which}
            return r
        b = f'{OUT}/{spk}_start.json'
        if not os.path.exists(b):
            P.set(None); os.makedirs(OUT, exist_ok=True); json.dump(measure(read=True), open(b, 'w'))
        for n, lr, seed in ([(-1, 1e-4, 0), (5, 1e-4, 0), (20, 1e-4, 0), (20, 1e-4, 1)] if a.start else CELLS + (CELLS_LATE if spk in LATE else [])):
            f = f'{OUT}/{spk}_n{n}_lr{lr:g}_s{seed}{a.tag}.json'
            with claim(f) as mine:
                if not mine: continue
                clips = part[n] if n in part else [] if n == -1 else pool[:n or None]; t = time.time(); each = []; P.set(start)
                if clips: P.fit([(c, x) for _, c, x in clips], seed=seed, lr=lr, each=each)
                else: each = [start] * 5
                r = dict(n=len(clips), clips=[x[0] for x in clips], train_s=round(time.time() - t), passes=[])
                for i, d in enumerate(each + [each[-1] * 0.5]):   # the last entry: half way back to the original weights
                    P.set(d); r['passes'].append(dict(measure(('test', 'spare') if i > 3 else ('test',), read=i == 4 and n in (20, 50)), norm=float(d.norm())))
                json.dump(r, open(f + '.tmp', 'w')); os.replace(f + '.tmp', f)
                print(os.path.basename(f), r['n'], 'clips', r['train_s'], 's; test loss per token', [round(per(p['test']), 3) for p in r['passes']], flush=True)


per = lambda x, k=0: sum(r[k] for r in x) / sum(r[3] for r in x)


def report(a):
    for k, name in ((0, 'attention loss as trained'), (1, 'plain negative log likelihood'), (2, 'CTC loss')):
        print(f'\n{name}, per token: start, then the change after pass 1-5, and half way back')
        for f in sorted(glob.glob(f'{OUT}/S*_n*.json')):
            r = json.load(open(f)); b = json.load(open(f'{OUT}/{os.path.basename(f)[:3]}_start.json')); show = lambda w: f'{per(b[w], k):.3f} ' + ' '.join(f'{per(p[w], k) - per(b[w], k):+.3f}' for p in r['passes'] if w in p)
            d = np.array([x[k] - y[k] for x, y in zip(r['passes'][4]['test'], b['test'])]); w = np.array([x[3] for x in b['test']]); g = np.random.default_rng(0); i = g.integers(0, len(d), (2000, len(d)))
            lo, hi = np.percentile(d[i].sum(1) / w[i].sum(1), [2.5, 97.5]); print(f'{os.path.basename(f)[:-5]:<34}{r["n"]:4d} clips  test {show("test")}  pass 5 [{lo:+.3f} {hi:+.3f}] | spare {show("spare")}')


def compare(a):
    """Arms over people: seeds averaged, tokens (words) pooled over people; 95% by redrawing people and, inside them, clips.
    Only people who have every cell of a comparison are used. Words: errors at beam 10, main model alone."""
    from eval import cohort as C
    words = lambda x: np.array([(C.errors(t, h), len(C.norm(t).split())) for _, t, h in x], float)
    listed = {c['name'] for s in a.people.split(',') for c in C.clips(s)}; n_all = 'all'   # 5 and all clips: one seed, loss only
    def arm(spk, n, lr, last, tag=''):   # per clip: [mean over seeds of the loss sum, tokens, word errors, words]
        fs = [f'{OUT}/{spk}_start.json'] if not n else [f'{OUT}/{spk}_n{0 if n == n_all else n}_lr{lr:g}_s{s}{tag}.json' for s in ((0, 1) if n in (20, 50) else (0,))]
        if not all(map(os.path.exists, fs)): return None
        rs = [json.load(open(f)) for f in fs]; ps = rs if not n else [r['passes'][last] for r in rs]; rd = rs if not n else [r['passes'][4] for r in rs]
        ok = np.array([x[0] in listed for x in json.load(open(f'{OUT}/{spk}_start.json'))['read']['test']])   # clips taken off the list later (private content) do not count
        l = np.array([[x[:4] for x in p['test']] for p in ps]).mean(0); w = np.mean([words(p['read']['test']) for p in rd], 0) if 'read' in rd[0] else np.full((l.shape[0], 2), np.nan)
        return np.c_[l[:, 0], l[:, 3], w][ok]
    A0 = (0, 0, 4); g = np.random.default_rng(0)
    todo = [((5, 1e-4, 4), A0)] + [((n, lr, 4), A0) for n in (20, 50, n_all) for lr in (1e-4, 3e-5)] + [((n_all, 1e-4, 4), (50, 1e-4, 4)), ((n_all, 3e-5, 4), (n_all, 1e-4, 4)), ((n_all, 1e-4, 5), (n_all, 1e-4, 4))] + [((n, 3e-5, 4), (n, 1e-4, 4)) for n in (20, 50)] + [((50, lr, 4), (20, lr, 4)) for lr in (1e-4, 3e-5)] + [((n, 1e-4, 5), (n, 1e-4, 4)) for n in (20, 50)]
    if a.tag: todo = [((-1, 1e-4, 4, a.tag), A0), ((-1, 1e-4, 5, a.tag), A0)] + [((n, 1e-4, 4, a.tag), (n, 1e-4, 4)) for n in (5, 20)] + [((20, 1e-4, 4, a.tag), A0), ((20, 1e-4, 5, a.tag), (20, 1e-4, 5))]   # a learned start against none
    name = lambda x: 'untrained' if not x[0] else f'{max(x[0], 0) if x[0] != n_all else n_all} clips lr {x[1]:g}' + (' half way back' if x[2] == 5 else '') + ' '.join(x[3:]).replace('_', ' start ')
    for x, y in todo:
        D = {s: (arm(s, *x), arm(s, *y)) for s in a.people.split(',')}; D = {s: v for s, v in D.items() if v[0] is not None and v[1] is not None}
        def stat(ix, k): return sum((D[s][0][i, k] - D[s][1][i, k]).sum() for s, i in ix) / sum(D[s][0][i, k + 1].sum() for s, i in ix)
        full = [(s, slice(None)) for s in D]; draws = []
        for _ in range(4000):
            ix = [(s, g.integers(0, len(D[s][0]), len(D[s][0]))) for s in g.choice(list(D), len(D))]; draws.append((stat(ix, 0), 100 * stat(ix, 2)))
        (l0, w0), (l1, w1) = np.percentile(draws, [2.5, 97.5], axis=0); one = ' '.join(f'{s} {stat([(s, slice(None))], 0):+.3f}' for s in D)
        wer = '' if x[2] == 5 or x[0] in (-1, 5, n_all) else f' | WER {100 * stat(full, 2):+.2f} [{w0:+.2f} {w1:+.2f}]'
        print(f'{name(x):<30} against {name(y):<18} loss {stat(full, 0):+.3f} [{l0:+.3f} {l1:+.3f}]{wer} | {one}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('what', choices=['run', 'report', 'compare']); ap.add_argument('--people', default='S02,S03,S04,S06'); ap.add_argument('--start', default=''); ap.add_argument('--tag', default=''); a = ap.parse_args()
    dict(run=run, report=report, compare=compare)[a.what](a)
