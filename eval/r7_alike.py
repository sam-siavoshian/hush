"""Do P and B look alike? Plan: docs/research/r7_alike.md. Lombard Grid (CC BY 4.0, Zenodo 3736465): front.zip and json.zip in $LOMBARD.

  python eval/r7_alike.py crops [--jobs 4]     # the app's own mouth crops of the sentences with the letters of the plan
  python eval/r7_alike.py score hush|flare [--jobs 4]
  python eval/r7_alike.py table"""
import json, os, sys, tempfile, zipfile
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
    print('done' if not [p for p in pids if os.waitpid(p, 0)[1]] else 'a process failed', flush=True)


def crops(jobs):
    os.makedirs(OUT + '/crops', exist_ok=True); todo = [r[0] for r in recordings() if not os.path.exists(f'{OUT}/crops/{r[0]}.npy')]
    def work(j):
        from eval.e2e_cremad import HushPipeline, read_video
        z = zipfile.ZipFile(SRC + '/front.zip'); where = {os.path.basename(n)[:-4]: n for n in z.namelist()}; pipe = HushPipeline()
        for i in todo[j::jobs]:
            with tempfile.NamedTemporaryFile(suffix='.mov') as t: t.write(z.read(where[i])); t.flush(); fr, fps = read_video(t.name)
            c = pipe.crops(fr, fps)
            if c is None: print('no face', i, flush=True)
            else: np.save(f'{OUT}/crops/.{i}.{j}.npy', c); os.replace(f'{OUT}/crops/.{i}.{j}.npy', f'{OUT}/crops/{i}.npy')
    fork(jobs, work)


def foreign(R):
    """recording -> another one of the same person and voice (by turns) that shares no letter pair with it."""
    out = {}
    for i, s, v, c in R:
        no = {x for p in PAIRS if c[3] in p for x in p}; o = [r[0] for r in R if r[1] == s and r[2] == v and r[3][3] not in no]
        if o: out[i] = o[int.from_bytes(i.encode()[-4:], 'big') % len(o)]
    return out


def score(name, jobs):
    import torch
    R = [r for r in recordings() if os.path.exists(f'{OUT}/crops/{r[0]}.npy')]; F = foreign(R); p = f'{OUT}/{name}.jsonl'; done = {json.loads(l)['id'] for l in open(p)} if os.path.exists(p) else set(); todo = [r for r in R if r[0] not in done]; torch.set_num_threads(1)
    if name == 'flare':
        from hush.flare import Flare
        m = Flare.load(os.environ['FLARE']).eval(); systems = dict(flare=lambda x, t: [float(v) for v in m.score(m.encode(m.normalize(x), None), [s.lower() for s in t])[0]])
    else:
        from hush.ensemble import SECOND_MODEL
        from hush.flare_vote import HushScores
        from hush.recognizer import Recognizer
        r = Recognizer(beam=20, second_model=SECOND_MODEL, quantize=False); h = HushScores(r); a, b = r.models()
        systems = {k: (lambda x, t, k=k: [v['scores'][k] for v in h(r.encode(x), t)]) for k in ('decoder', 'decoder2')}
    def work(j):
        with open(p, 'a') as f, torch.no_grad():
            for i, s, v, c in todo[j::jobs]:
                ask = sorted({x for q in PAIRS if c[3] in q for x in q}); t = [text(c, x) for x in ask]; row = dict(id=i, spk=s, voice=v, letter=c[3])
                for w, clip in (('own', i), ('foreign', F.get(i))):
                    if clip: x = np.load(f'{OUT}/crops/{clip}.npy'); row[w] = {k: dict(zip(ask, g(x, t))) for k, g in systems.items()}
                f.write(json.dumps(row) + '\n'); f.flush()
    fork(jobs, work)


def right(D, pair, k, w, voice=None):
    """{person: (pairs ordered right, pairs)}"""
    a, b = pair; out = {}
    for s in sorted({d['spk'] for d in D}):
        q = [[d[w][k][b] - d[w][k][a] for d in D if d['spk'] == s and d['letter'] == x and w in d and (voice is None or d['voice'] == voice)] for x in (a, b)]
        n = len(q[0]) * len(q[1])
        if n: out[s] = np.mean([(y > x) + .5 * (y == x) for x in q[0] for y in q[1]])
    return out


def line(r, level=.975):
    v = np.array(list(r.values())); g = np.random.default_rng(0); m = [v[g.integers(len(v), size=len(v))].mean() for _ in range(10000)]; lo, hi = np.quantile(m, [(1 - level) / 2, (1 + level) / 2])
    return f'{100 * v.mean():5.1f}% ({100 * lo:.1f} to {100 * hi:.1f}), {len(v)} people'


def table():
    names = dict(flare='FLARE Large', decoder='Hush main', decoder2='Hush second'); D = {}
    for f in ('flare', 'hush'):
        if os.path.exists(f'{OUT}/{f}.jsonl'):
            q = [json.loads(l) for l in open(f'{OUT}/{f}.jsonl')]; D |= {k: q for k in (['flare'] if f == 'flare' else ['decoder', 'decoder2'])}
    for p in PAIRS:
        for k, q in D.items():
            print(f'{p.upper()[0]}/{p.upper()[1]}  {names[k]:12s} own video {line(right(q, p, k, "own"))}   foreign video {line(right(q, p, k, "foreign"))}   plain voice {line(right(q, p, k, "own", "p"))}   loud {line(right(q, p, k, "own", "l"))}')


if __name__ == '__main__':
    a = sys.argv[1:]; n = int(a.pop(a.index('--jobs') + 1)) if '--jobs' in a else 4; a = [x for x in a if x != '--jobs']
    crops(n) if a[0] == 'crops' else table() if a[0] == 'table' else score(a[1], n)
