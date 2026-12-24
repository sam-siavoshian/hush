"""Does personal training survive another day? docs/research/r6_days.md
  python eval/r6_days_run.py encode P01,P02      untrained and three trainings per person (20 clips of day A, 20 of day B, 10 + 10), all test clips -> enc/P01.pt
  python eval/r6_days_run.py read P01,P02 [i/n]  the app's decoder from there: two models, beam 20, 8-bit, language-model weight 0.15, one thread -> read.jsonl
  python eval/r6_days_run.py other P03,P14 [threads]   control: the same test clips after training on ANOTHER person (donors()) -> enc/P03_O.pt; then: read P03,P14 0/1 .15 O
  python eval/r6_days_run.py control             the control's planned table (r6_days_counts.jsonl + r6_days_counts_other.jsonl)
  python eval/r6_days_run.py report              the planned table (from eval/r6_days_counts.jsonl if there are no readings here)"""
import os, sys, json, time, hashlib
sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.path.dirname(os.path.abspath(__file__))]
import numpy as np
D = '/home/user/data/days'; COUNTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'r6_days_counts.jsonl'); TRAIN = ('none', 'A', 'B', 'AB'); OTHER = COUNTS[:-6] + '_other.jsonl'
ALIKE = ({'P07', 'P08', 'P10'}, {'P04', 'P05'}, {'P03', 'P13'}, {'P02', 'P11'}, {'P09', 'P14'})   # same subject (conference room; MariaDB with MySQL)


def pools(p):
    """20 training clips for each condition; those of 'AB' are the first 10 of each day."""
    r = {y: [c for c in p[y] if c['split'] == 'rec20'] for y in 'AB'}; return dict(none=[], A=r['A'], B=r['B'], AB=r['A'][:10] + r['B'][:10])


def donors(P=tuple(f'P{i:02d}' for i in range(1, 16)), alike=ALIKE):
    """person -> the other person whose clips train the control: the next one in a ring ordered by hash; the first ring without a pair from `alike`."""
    for salt in range(1, 1000):
        r = sorted(P, key=lambda p: hashlib.sha256(f'other person {salt} {p}'.encode()).hexdigest()); d = {p: r[(i + 1) % len(r)] for i, p in enumerate(r)}
        if not any({p, o} <= a for p, o in d.items() for a in alike): return d


def other(who, threads=2):
    """As own training on the other day, but with another person's clips: their 2022 for the test clips of 2021, their 2021 for those of 2022."""
    import torch
    from hush.adapt import adapt_models
    from hush.recognizer import Recognizer
    from hush.ensemble import SECOND_MODEL
    torch.set_num_threads(int(threads)); L = json.load(open(f'{D}/list.json'))['people']; rec = Recognizer(beam=1, second_model=SECOND_MODEL); os.makedirs(f'{D}/enc', exist_ok=True); X = lambda c: np.load(f'{D}/crops/{c["name"]}.npy'); don = donors()
    for s in who.split(','):
        f = f'{D}/enc/{s}_O.pt'; E = {}; t = time.time()
        if os.path.exists(f): continue
        for y, z in ('AB', 'BA'):
            pool = pools(L[don[s]])[z]; assert len(pool) == 20; rec.unload_adapter(); adapt_models(rec, [(X(c), c['text']) for c in pool])
            for c in L[s][y]:
                if c['split'] == 'test': E[c['name']] = [x.half() for x in rec.encode(X(c))]
        torch.save(E, f + '.tmp'); os.replace(f + '.tmp', f); print(s, 'from', don[s], f'{time.time() - t:.0f} s', flush=True)


def encode(who, threads=2):
    import torch
    from hush.adapt import adapt_models
    from hush.recognizer import Recognizer
    from hush.ensemble import SECOND_MODEL
    torch.set_num_threads(int(threads)); L = json.load(open(f'{D}/list.json'))['people']; rec = Recognizer(beam=1, second_model=SECOND_MODEL); os.makedirs(f'{D}/enc', exist_ok=True); X = lambda c: np.load(f'{D}/crops/{c["name"]}.npy')
    for s in who.split(','):
        for k, pool in pools(L[s]).items():
            f = f'{D}/enc/{s}_{k}.pt'
            if os.path.exists(f): continue
            t = time.time(); rec.unload_adapter()
            if pool: adapt_models(rec, [(X(c), c['text']) for c in pool])
            t1 = time.time(); E = {}
            for c in L[s]['A'] + L[s]['B']:
                if c['split'] == 'test': E[c['name']] = [x.half() for x in rec.encode(X(c))]
            torch.save(E, f + '.tmp'); os.replace(f + '.tmp', f); print(s, k, len(pool), 'clips', f'training {t1 - t:.0f} s, encoding {time.time() - t1:.0f} s', flush=True)


def read(who, share='0/1', lm=.15, train=','.join(TRAIN)):
    import torch
    from r6_memory_lib import errors
    from hush.recognizer import Recognizer
    from hush.ensemble import SECOND_MODEL
    torch.set_num_threads(1); rec = Recognizer(beam=20, second_model=SECOND_MODEL, quantize=True, lm_weight=float(lm)); L = json.load(open(f'{D}/list.json'))['people']; out = f'{D}/read.jsonl'; i, n = map(int, share.split('/'))
    for s, k in [(s, k) for s in who.split(',') for k in train.split(',')][i::n]:
        f = f'{D}/enc/{s}_{k}.pt'
        while not os.path.exists(f): time.sleep(20)
        done = {(r['clip'], r['train']) for r in map(json.loads, open(out))} if os.path.exists(out) else set(); E = torch.load(f, weights_only=True); rows = []; t = time.time()
        for y in 'AB':
            for c in L[s][y]:
                if c['split'] != 'test' or (c['name'], k) in done: continue
                h = rec.decode(tuple(x.float() for x in E[c['name']])); h = h[0]['text'] if h else ''
                rows.append(dict(who=s, day=y, train=k, clip=c['name'], same=c['same'], err=errors(c['text'], h), words=len(c['text'].split()), ref=c['text'], hyp=h))
        with open(out, 'a') as g: g.write(''.join(json.dumps(r) + '\n' for r in rows))
        if rows: print(s, k, *(f'day {y} {100 * sum(r["err"] for r in rows if r["day"] == y) / max(1, sum(r["words"] for r in rows if r["day"] == y)):.1f}' for y in 'AB'), f'{(time.time() - t) / len(rows):.1f} s a clip', flush=True)


def table(R, boots=10000, seed=0):
    """R: rows with who, day, train, clip, err, words. Gains are errors saved against the untrained models on the same test clips.
    same = trained on the test day, other = trained on the other day, both = 10 clips of each. -> dict of lines"""
    who = sorted({r['who'] for r in R}); clips = {}
    for r in R: clips.setdefault((r['who'], r['clip'], r['day'], r['words']), {})[r['train']] = r['err']
    K = [k for k, v in clips.items() if len(v) == 4]; G = np.array([who.index(k[0]) for k in K]); other = dict(A='B', B='A')
    V = np.array([[k[3], (v := clips[k])['none'], v[k[2]], v[other[k[2]]], v['AB']] for k in K], float)
    S = np.array([V[G == g].sum(0) for g in range(len(who))]); rng = np.random.default_rng(seed)
    P = S[rng.integers(0, len(who), (boots, len(who)))].sum(1); idx = [np.where(G == g)[0] for g in range(len(who))]
    C = sum(V[i[rng.integers(0, len(i), (boots, len(i)))]].sum(1) for i in idx)   # clips drawn within each person
    f = dict(untrained=lambda s: 100 * s[..., 1] / s[..., 0], same=lambda s: 100 * (s[..., 2] - s[..., 1]) / s[..., 0], other=lambda s: 100 * (s[..., 3] - s[..., 1]) / s[..., 0], both=lambda s: 100 * (s[..., 4] - s[..., 1]) / s[..., 0],
             both_minus_other=lambda s: 100 * (s[..., 4] - s[..., 3]) / s[..., 0], both_minus_same=lambda s: 100 * (s[..., 4] - s[..., 2]) / s[..., 0], share=lambda s: 100 * (s[..., 1] - s[..., 3]) / (s[..., 1] - s[..., 2]))
    ci = lambda x: tuple(round(float(q), 1) for q in np.percentile(x, [2.5, 97.5]))
    return {k: (round(float(g(V.sum(0))), 1), ci(g(C)), ci(g(P)), [round(float(x), 1) for x in g(S)]) for k, g in f.items()}, who, len(K)


def control_table(R, boots=10000, seed=0):
    """R: rows of all trainings plus 'O' (another person). Points of WER; personal = own other day minus another person. -> {line: (value, over clips, over people, each)}"""
    who = sorted({r['who'] for r in R if r['train'] == 'O'}); clips = {}
    for r in R: clips.setdefault((r['who'], r['clip'], r['day'], r['words']), {})[r['train']] = r['err']
    K = [k for k, v in clips.items() if k[0] in who]; G = np.array([who.index(k[0]) for k in K]); z = dict(A='B', B='A')
    V = np.array([[k[3], (v := clips[k])['none'], v[k[2]], v[z[k[2]]], v['O']] for k in K], float); S = np.array([V[G == g].sum(0) for g in range(len(who))]); rng = np.random.default_rng(seed)
    P = S[rng.integers(0, len(who), (boots, len(who)))].sum(1); idx = [np.where(G == g)[0] for g in range(len(who))]; C = sum(V[i[rng.integers(0, len(i), (boots, len(i)))]].sum(1) for i in idx)
    d = lambda a, b: lambda s: 100 * (s[..., a] - s[..., b]) / s[..., 0]
    f = dict(own_same=d(2, 1), own_other=d(3, 1), other_person=d(4, 1), personal=d(3, 4), same_day_minus_other_person=d(2, 4), personal_share=lambda s: 100 * (s[..., 4] - s[..., 3]) / (s[..., 1] - s[..., 3]))
    ci = lambda x: tuple(round(float(q), 1) for q in np.percentile(x, [2.5, 97.5]))
    with np.errstate(divide='ignore', invalid='ignore'): return {k: (round(float(g(V.sum(0))), 1), ci(g(C)), ci(g(P)), [round(float(x), 1) for x in g(S)]) for k, g in f.items()}, who, len(K)


def control():
    R = [json.loads(l) for f in (COUNTS, OTHER) for l in open(f)]
    for name, Q in (('all test clips', R), ('without P07', [r for r in R if r['who'] != 'P07']), ('clips both recognizers heard alike', [r for r in R if r['same']]), ('tested on day A (2021)', [r for r in R if r['day'] == 'A']), ('tested on day B (2022)', [r for r in R if r['day'] == 'B'])):
        T, who, n = control_table(Q); print(f'=== {name}: {len(who)} people, {n} clips; value, over clips, over people, each of', *who)
        for k, v in T.items(): print(f'{k:28}', *v)


def report(*flags):
    R = [json.loads(l) for l in open(COUNTS)]   # all machines' counts, checked against the frozen list
    for name, Q in (('all test clips', R), ('clips both recognizers heard alike', [r for r in R if r['same']]), ('tested on day A (2021)', [r for r in R if r['day'] == 'A']), ('tested on day B (2022)', [r for r in R if r['day'] == 'B'])):
        T, who, n = table(Q); print(f'=== {name}: {len(who)} people, {n} clips\n{"":18}{"":>7}  over clips        over people       ' + ' '.join(f'{w:>6}' for w in who))
        for k, (v, a, b, each) in T.items(): print(f'{k:18}{v:7.1f}  [{a[0]:+.1f}, {a[1]:+.1f}]'.ljust(45) + f'[{b[0]:+.1f}, {b[1]:+.1f}]'.ljust(18) + ' '.join(f'{x:6.1f}' for x in each))


if __name__ == '__main__': globals()[sys.argv[1]](*sys.argv[2:])
