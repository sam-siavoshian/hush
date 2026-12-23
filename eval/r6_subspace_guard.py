"""Should the app install a new personal model? Which rule errs least, and how many clips must be held back?

  python eval/r6_subspace_guard.py cross --people S02     # two half runs, each checked on the other half (needs a model)
  python eval/r6_subspace_guard.py report                 # seconds; uses the readings of r6_subspace_curve.py run

report draws k of the 40 spare clips many times, lets each rule decide, and compares with what the test clips (other days)
say. "worse kept" and "better dropped" are shares of all decisions; the gain is what a person gets on average on the test
clips if the original model stays whenever the rule says no.
"""
from r6_subspace_curve import *
from hush.trainer import word_errors
X = f'{S}/guard'


def cross(a):
    from eval import cohort as C
    from hush.recognizer import Recognizer
    torch.set_num_threads(1); P = Personal(); rec = Recognizer(beam=10); torch.set_num_threads(1)
    rec.model.load_state_dict(P.model.state_dict()); P.model = rec.model; q = dict(rec.model.named_parameters()); P.params = [q[n] for n in P.names]
    read = lambda clips: dict(loss=losses(P, P.pairs([(c, t) for _, c, t in clips])), read=[(k, t, (rec(c, nbest=1) or [dict(text='')])[0]['text']) for k, c, t in clips])
    for spk in a.people.split(','):
        first, rest = cohort_clips(C, spk); pool = first + rest[:-40]   # the same clips as in the curves
        for n in (20, 50):
            f = f'{X}/{spk}_cross_n{n}.json'
            with claim(f) as mine:
                if not mine: continue
                t = time.time(); order = list(range(n)); random.Random(3).shuffle(order); h = [[pool[i] for i in order[j::2]] for j in (0, 1)]
                r = dict(before=[], after=[])
                for j in (0, 1):   # train on half j, check on the other
                    P.set(None); r['before'].append(read(h[1 - j])); P.fit([(c, x) for _, c, x in h[j]], seed=0); P.model.eval(); r['after'].append(read(h[1 - j]))
                r['seconds'] = round(time.time() - t); json.dump(r, open(f + '.tmp', 'w')); os.replace(f + '.tmp', f); print(spk, n, r['seconds'], 's', flush=True)


def table(loss, read):
    """clip x (wrong words, words, loss, tokens)"""
    w = [(word_errors(A.normalize_text(t), A.normalize_text(h)), len(A.normalize_text(t).split())) for _, t, h in read]
    return np.array([[*u, v[0], v[3]] for u, v in zip(w, loss)], float)


def change(new, old, i=slice(None)):
    """(change of WER in points, change of loss per token)"""
    n, o = new[i].sum(-2), old[i].sum(-2)
    return 100 * (n[..., 0] - o[..., 0]) / o[..., 1], (n[..., 2] - o[..., 2]) / o[..., 3]


RULES = {'install always': lambda w, l: np.ones(np.shape(w), bool), "today's: WER at most +0.5": lambda w, l: w <= 0.5, 'WER not higher': lambda w, l: w <= 0, 'WER lower': lambda w, l: w < 0,
         'loss lower': lambda w, l: l < 0, 'loss lower by 0.005': lambda w, l: l < -0.005, 'loss lower by 0.01': lambda w, l: l < -0.01, 'loss lower and WER at most +0.5': lambda w, l: (l < 0) & (w <= 0.5)}


def report(a):
    cells = []
    for f in sorted(glob.glob(f'{OUT}/S??_n*_s?.json')):
        r = json.load(open(f)); p = r['passes'][4]
        if 'read' not in p or 'lr0.0001' not in f: continue
        b = json.load(open(f'{OUT}/{os.path.basename(f)[:3]}_start.json')); T, Q = [(table(p[w], p['read'][w]), table(b[w], b['read'][w])) for w in ('test', 'spare')]
        tw, tl = change(*T); sw, sl = change(*Q); cells.append((os.path.basename(f)[:-5], r['n'], T, Q, tw, tl))
        print(f'{cells[-1][0]:<22} test: WER {tw:+5.1f} loss {tl:+.3f}   40 spare clips: WER {sw:+5.1f} loss {sl:+.3f}')
    g = np.random.default_rng(0)
    for n in (20, 50):
        cc = [c for c in cells if c[1] == n]
        if not cc: continue
        print(f'\n{n} clips trained on, {len(cc)} models ({sum(c[5] > 0 for c in cc)} worse by test loss, {sum(c[4] > 0 for c in cc)} by test WER)')
        for k in (3, 6, 10, 15, 20, 40):
            for name, rule in RULES.items():
                e = []
                for _, _, _, (new, old), tw, tl in cc:
                    i = np.argsort(g.random((2000, len(new))), 1)[:, :k]; yes = rule(*change(new, old, i))
                    e.append([(yes & (tl > 0)).mean(), (~yes & (tl < 0)).mean(), (yes & (tw > 0)).mean(), (~yes & (tw < 0)).mean(), yes.mean() * tw, yes.mean() * tl])
                e = np.mean(e, 0); print(f'  {k:2d} held back  {name:<34} by loss: worse kept {e[0]:4.0%}, better dropped {e[1]:4.0%} | by WER: {e[2]:4.0%}, {e[3]:4.0%} | gain on test: WER {e[4]:+.2f} loss {e[5]:+.4f}')
    for f in sorted(glob.glob(f'{X}/*_cross_n*.json')):
        r = json.load(open(f)); new, old = [np.concatenate([table(x['loss'], x['read']) for x in r[k]]) for k in ('after', 'before')]; w, l = change(new, old)
        s, n = os.path.basename(f)[:3], int(f[:-5].split('_n')[-1]); true = [f'{c[4]:+.1f}/{c[5]:+.3f}' for c in cells if c[0].startswith(s) and c[1] == n]
        print(f'cross-check {s} {n} clips: WER {w:+.1f} loss {l:+.3f}, {r["seconds"]} s; full runs on the test clips (WER/loss): {" ".join(true)}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('what', choices=['cross', 'report']); ap.add_argument('--people', default='S02,S03,S04,S06'); a = ap.parse_args()
    cross(a) if a.what == 'cross' else report(a)
