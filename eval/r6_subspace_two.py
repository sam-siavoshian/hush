"""The app's check of a new personal model, as the app runs it: both models voting, beam 10, a person with 20 recorded clips.

Compares, on test clips of other days: train on all 20 and install unchecked | train on 14, check on the 6 held back
(held_six), install if it passes | the same check, but then install a model trained on all 20 with the same settings.

  python eval/r6_subspace_two.py run --people S02     # about 4.5 GB; resumable, one JSON per run in $HUSH_DATA/subspace/two/
  python eval/r6_subspace_two.py report
"""
import hashlib, types
from r6_subspace_curve import *
from r6_subspace_guard import table, change
O = f'{S}/two'


def held_six(names):
    """The rule that was tried and dropped: the app's 1 in 10, topped up to 6 clips."""
    held = {n for n in names if A.is_heldout(n)}; rest = sorted(set(names) - held, key=lambda n: hashlib.md5(n.encode()).hexdigest())
    return held | set(rest[:max(0, 6 - len(held))])


def run(a):
    from eval import cohort as C
    from hush.recognizer import Recognizer
    torch.set_num_threads(1); rec = Recognizer(device='cpu', beam=10, lm_weight=0.3, second_model=SECOND_MODEL)   # 0.3: the app's weight when the first people were run (now 0.15)
    torch.set_num_threads(1); tok = A.Tokenizer(rec.token_list)
    pairs = lambda clips: [(c, tok(t)) for _, c, t in clips]
    for spk in a.people.split(','):
        first, rest = cohort_clips(C, spk); names = held_six([k for k, _, _ in first])
        sets = dict(test=C.load(spk, 'test'), spare=rest[-40:], held=[x for x in first if x[0] in names])
        def measure():
            r = {f'{w}_{m}': losses(types.SimpleNamespace(model=model), pairs(s)) for w, s in sets.items() for m, model in (('main', rec.model), ('second', rec.model2))}
            return dict(r, read={w: [(k, t, (rec(c, nbest=1) or [dict(text='')])[0]['text']) for k, c, t in s] for w, s in sets.items()})
        for n, seed in [(0, 0), (14, 0), (20, 0), (14, 1), (20, 1)]:
            f = f'{O}/{spk}_n{n}_s{seed}.json'
            with claim(f) as mine:
                if not mine: continue
                t = time.time(); rec.unload_adapter()
                if n: A.adapt_models(rec, [(c, x) for k, c, x in first if n == 20 or k not in names], epochs=5, seed=seed, log=lambda *_: None)
                train = round(time.time() - t); r = dict(measure(), n=n, train_s=train); json.dump(r, open(f + '.tmp', 'w')); os.replace(f + '.tmp', f)
                print(os.path.basename(f), train, 's training', round(time.time() - t), 's in all', flush=True)


def report(a):
    get = lambda f: json.load(open(f)); tab = lambda r, w: table(r[f'{w}_main'], r['read'][w]); L = []
    for f in sorted(glob.glob(f'{O}/S??_n14_s?.json')):
        spk, s = os.path.basename(f)[:3], f[-6]; g = f'{O}/{spk}_n20_s{s}.json'
        if not os.path.exists(g): continue
        b, m14, m20 = get(f'{O}/{spk}_n0_s0.json'), get(f), get(g); held = change(tab(m14, 'held'), tab(b, 'held'))[0]; ok = held <= 0.5
        T = [tab(x, 'test') for x in (b, m14, m20)]; q, qb = tab(m14, 'spare'), tab(b, 'spare'); i = np.argsort(np.random.default_rng(0).random((2000, len(q))), 1)[:, :6]
        L.append((spk, T, ok, (change(q, qb, i)[0] <= 0.5).mean()))
        print(f'{spk} seed {s}: original WER {100 * T[0][:, 0].sum() / T[0][:, 1].sum():.1f}; change on test, 14 clips {change(T[1], T[0])[0]:+.1f}, 20 clips {change(T[2], T[0])[0]:+.1f}; on the 6 held clips {held:+.1f} -> {"install" if ok else "reject"}; passes with 6 of 40 spare clips {L[-1][3]:.0%} of the time')
    if not L: return
    arms = {'20 clips, unchecked': lambda T, ok: T[2], '14 clips, unchecked': lambda T, ok: T[1], 'check, install the 14': lambda T, ok: T[1] if ok else T[0], 'check, then train on all 20': lambda T, ok: T[2] if ok else T[0]}
    spks = sorted({x[0] for x in L}); g = np.random.default_rng(0)
    draws = [(None, None)] + [(g.choice(spks, len(spks)), {s: g.integers(0, 10**9, 2000) for s in spks}) for _ in range(2000)]
    def mean(new, old):   # mean over people of the change of WER, points; each resample draws people, then their sentences
        out = []
        for who, sent in draws:
            v = []
            for s in (spks if who is None else who):
                d = [(new(T, ok), old(T, ok)) for k, T, ok, _ in L if k == s]; n = len(d[0][0]); i = np.arange(n) if who is None else sent[s][:n] % n
                v.append(np.mean([change(x, y, i)[0] for x, y in d]))
            out.append(np.mean(v))
        return f'{out[0]:+.2f} [{np.percentile(out[1:], 2.5):+.2f}, {np.percentile(out[1:], 97.5):+.2f}]'
    print(f'\n{len(L)} pairs of runs, {len(spks)} people; change of WER in points: against the original | against 20 clips unchecked')
    for k, v in arms.items(): print(f'  {k:<30}{mean(v, lambda T, ok: T[0])} | {mean(v, arms["20 clips, unchecked"])}')
    loss = {}   # (person, clips, seed) -> per test clip: loss, tokens; mean of both models
    for s in spks:
        for n, seed in ((0, 0), (14, 0), (20, 0), (14, 1), (20, 1)):
            r = get(f'{O}/{s}_n{n}_s{seed}.json'); loss[s, n, seed] = np.mean([[(x[0], x[3]) for x in r[f'test_{m}']] for m in ('main', 'second')], 0)
    def diff(new, old, who, sent):
        v = lambda s, n, k: (lambda x: x[0] / x[1])(loss[s, n, k if n else 0][sent[s] % 50 if sent else slice(None)].sum(0))
        return np.mean([v(s, new, k) - v(s, old, k) for s in who for k in (0, 1)])
    for new, old in ((14, 0), (20, 0), (14, 20)):
        b = [diff(new, old, w, {s: i[:50] for s, i in t.items()}) for w, t in draws[1:]]
        print(f'  loss per token, {new} clips against {old}: {diff(new, old, spks, None):+.4f} [{np.percentile(b, 2.5):+.4f}, {np.percentile(b, 97.5):+.4f}]')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('what', choices=['run', 'report']); ap.add_argument('--people', default='S02,S03,S04,S06'); a = ap.parse_args()
    run(a) if a.what == 'run' else report(a)
