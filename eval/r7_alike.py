"""Do P and B look alike? Plan: docs/research/r7_alike.md. Lombard Grid (CC BY 4.0, Zenodo 3736465): front.zip and json.zip in $LOMBARD.

  python eval/r7_alike.py crops [--jobs 4]     # the app's own mouth crops of the sentences with the letters of the plan
  python eval/r7_alike.py score hush|flare [--jobs 4]
  python eval/r7_alike.py table"""
import hashlib, json, os, sys, tempfile, zipfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

SRC, OUT = os.environ.get('LOMBARD', '/home/user/data/lombardgrid'), os.environ.get('ALIKE', '/home/user/data/r7alike')
W = [dict(b='BIN', l='LAY', p='PLACE', s='SET'), dict(b='BLUE', g='GREEN', r='RED', w='WHITE'), dict(a='AT', b='BY', i='IN', w='WITH'), {c: c.upper() for c in 'abcdefghijklmnopqrstuvxyz'},
     dict(zip('z123456789', 'ZERO ONE TWO THREE FOUR FIVE SIX SEVEN EIGHT NINE'.split())), dict(a='AGAIN', n='NOW', p='PLEASE', s='SOON')]
PAIRS = ['bp', 'dt', 'bd', 'mn', 'qu', 'sx']; LETTERS = set(''.join(PAIRS))


def text(code, letter=None): return ' '.join(w[c] for w, c in zip(W, code[:3] + (letter or code[3]) + code[4:]))


def recordings():
    """[(id, person, voice, code)]: correct recordings with one of the letters."""
    v = {os.path.basename(n)[:-4] for n in zipfile.ZipFile(SRC + '/front.zip').namelist() if n.endswith('.mov')}; js = zipfile.ZipFile(SRC + '/json.zip'); out = set()
    for n in js.namelist():
        if n.endswith('.json') and 'MACOSX' not in n:
            s = os.path.basename(n)[:-5]; out |= {(f"{s}_{r['COND']}_{r['UTTERANCE']}", s, r['COND'], r['UTTERANCE']) for r in json.loads(js.read(n)) if r['STATUS'] == 'CORRECT' and r['UTTERANCE'][3] in LETTERS}
    return sorted(r for r in out if r[0] in v)


def fork(jobs, work):
    pids = []
    for j in range(jobs):
        p = os.fork()
        if p: pids.append(p); continue
        code = 1
        try: work(j); code = 0
        except BaseException:
            import traceback; traceback.print_exc()
        finally: os._exit(code)
    if [p for p in pids if os.waitpid(p, 0)[1]]: sys.exit('a process failed')
    print('done', flush=True)


def crops(jobs):
    os.makedirs(OUT + '/crops', exist_ok=True); todo = [r[0] for r in recordings() if not os.path.exists(f'{OUT}/crops/{r[0]}.npy')]
    def work(j):
        from eval.e2e_cremad import HushPipeline, read_video
        z = zipfile.ZipFile(SRC + '/front.zip'); where = {os.path.basename(n)[:-4]: n for n in z.namelist()}; pipe = HushPipeline()
        for i in todo[j::jobs]:
            with tempfile.NamedTemporaryFile(suffix='.mov') as t: t.write(z.read(where[i])); t.flush(); fr, fps = read_video(t.name)
            if not len(fr): print('unreadable video', i, flush=True); continue
            c = pipe.crops(fr, fps)
            if c is None: print('no face', i, flush=True)
            else: np.save(f'{OUT}/crops/.{i}.{j}.npy', c); os.replace(f'{OUT}/crops/.{i}.{j}.npy', f'{OUT}/crops/{i}.npy')
    fork(jobs, work)


def foreign(R):
    """recording -> up to 4 others of the same person and voice, chosen by hash, whose letter has nothing to do with this one (B, P, D and T count as one family)."""
    h = lambda *x: hashlib.sha256('|'.join(x).encode()).hexdigest(); fam = lambda c: next(f for f in ('bpdt', 'mn', 'qu', 'sx') if c[3] in f)
    return {i: sorted((r[0] for r in R if r[1] == s and r[2] == v and fam(r[3]) != fam(c)), key=lambda o: h(i, o))[:4] for i, s, v, c in R}


def score(name, jobs):
    import torch
    R = [r for r in recordings() if os.path.exists(f'{OUT}/crops/{r[0]}.npy')]; C = {r[0]: r[3] for r in R}; asked = {r[0]: [r[0]] for r in R}      # video -> sentences to score with it
    for i, o in foreign(R).items():
        for v in o: asked[v].append(i)
    p = f'{OUT}/{name}.jsonl'; done = {json.loads(l)['video'] for l in open(p)} if os.path.exists(p) else set(); todo = [r[0] for r in R if r[0] not in done]; torch.set_num_threads(1)
    if name == 'flare':
        from hush.flare import Flare
        m = Flare.load(os.environ['FLARE']).eval(); enc = lambda x: m.encode(m.normalize(x), None); systems = dict(flare=lambda e, t: [float(v) for v in m.score(e, [s.lower() for s in t])[0]])
    else:
        from hush.ensemble import SECOND_MODEL
        from hush.flare_vote import HushScores
        from hush.recognizer import Recognizer
        r = Recognizer(beam=20, second_model=SECOND_MODEL, quantize=False); h = HushScores(r); enc = r.encode
    def work(j):
        with open(p, 'a') as f, torch.no_grad():
            for v in todo[j::jobs]:
                e = enc(np.load(f'{OUT}/crops/{v}.npy')); T = [(i, x, text(C[i], x)) for i in asked[v] for x in sorted({x for q in PAIRS if C[i][3] in q for x in q})]; t = [q[2] for q in T]
                got = dict(flare=systems['flare'](e, t)) if name == 'flare' else (lambda q: {k: [float(z['scores'][k]) for z in q] for k in ('decoder', 'decoder2')})(h(e, t)); out = {}
                for n, (i, x, _) in enumerate(T):
                    for k in got: out.setdefault(i, {}).setdefault(k, {})[x] = got[k][n]
                f.write(json.dumps(dict(video=v, scores=out)) + '\n'); f.flush()
    fork(jobs, work)


def load(name):
    """{sentence: (person, voice, letter, own scores, [scores with the foreign videos])}"""
    R = [r for r in recordings() if os.path.exists(f'{OUT}/crops/{r[0]}.npy')]; Q = {(v['video'], i): x for v in map(json.loads, open(f'{OUT}/{name}.jsonl')) for i, x in v['scores'].items()}; F = foreign(R)
    return {i: (s, v, c[3], Q[i, i], [Q[o, i] for o in F[i]]) for i, s, v, c in R if (i, i) in Q and all((o, i) in Q for o in F[i])}


def right(D, pair, k, what, voice=None):
    """{person: share of pairs (one recording of each letter) ordered right}. what: main = own video minus the mean of the foreign ones; null = first foreign one minus the mean of the others;
    own = own video alone; foreign = mean of the foreign ones alone."""
    a, b = pair; g = lambda q: q[k][b] - q[k][a]; out = {}
    def s(d):
        f = [g(q) for q in d[4]]
        return g(d[3]) - np.mean(f) if what == 'main' else f[0] - np.mean(f[1:]) if what == 'null' else g(d[3]) if what == 'own' else np.mean(f)
    for w in sorted({d[0] for d in D.values()}):
        q = [[s(d) for d in D.values() if d[0] == w and d[2] == x and len(d[4]) > 1 and voice in (None, d[1])] for x in (a, b)]
        if q[0] and q[1]: out[w] = float(np.mean([(y > x) + .5 * (y == x) for x in q[0] for y in q[1]]))
    return out


def line(r, level):
    v = np.array(list(r.values())); g = np.random.default_rng(0); lo, hi = np.quantile(v[g.integers(len(v), size=(10000, len(v)))].mean(1), [(1 - level) / 2, (1 + level) / 2])
    return f'{100 * v.mean():5.1f}% ({100 * lo:.1f} to {100 * hi:.1f})'


def both(D, k, what, voice=None):
    a, b = (right(D, p, k, what, voice) for p in ('bp', 'dt')); return {w: (a[w] + b[w]) / 2 for w in a if w in b}


def table():
    for f, ks in (('flare', dict(flare='FLARE Large <- counts')), ('hush', dict(decoder='Hush main', decoder2='Hush second'))):
        if not os.path.exists(f'{OUT}/{f}.jsonl'): continue
        D = load(f)
        for k, name in ks.items():
            print(f'\n{name}: {len(D)} recordings, {len({d[0] for d in D.values()})} people. Columns: main | nothing to see (must hold 50%) | own video alone | foreign videos alone | main, plain voice | main, loud voice')
            for t, get, lv in [('VOICING (B/P and D/T)', lambda w, v=None: both(D, k, w, v), .95)] + [(p.upper()[0] + '/' + p.upper()[1], lambda w, v=None, p=p: right(D, p, k, w, v), .975 if p in ('bp', 'dt') else .95) for p in PAIRS]:
                print(f'  {t:22s}' + ' | '.join([line(get(w), lv) for w in ('main', 'null', 'own', 'foreign')] + [line(get('main', v), lv) for v in 'pl']))


if __name__ == '__main__':
    a = sys.argv[1:]; n = int(a.pop(a.index('--jobs') + 1)) if '--jobs' in a else 4; a = [x for x in a if x != '--jobs']
    crops(n) if a[0] == 'crops' else table() if a[0] == 'table' else score(a[1], n)
