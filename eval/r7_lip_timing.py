"""Round 7: how much of the letters' length can be SEEN? Plan, fixed before any video was opened: docs/research/r7_lip_timing.md. Lombard Grid (CC BY 4.0): front.zip, json.zip, alignment.zip in $LOMBARD.

  python eval/r7_lip_timing.py marks [--jobs 4]     # landmarks of every picture: time, gap, width, jaw -> $LOMBARD/marks/*.npy (never committed)
  python eval/r7_lip_timing.py table
"""
import json, os, sys, tempfile, zipfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from scipy.optimize import minimize
SRC = os.environ.get('LOMBARD', '/home/user/data/lombardgrid'); PAIRS = ('bp', 'dt', 'bd'); LAG = .05      # pictures run behind the sound; measured on closures in the other words
def recordings():
    """[{id, spk, voice, code, letter, mid: {letter, colour} in seconds}]; the middles are all that is taken from the sound."""
    js, al, fr = (zipfile.ZipFile(f'{SRC}/{n}.zip') for n in ('json', 'alignment', 'front')); has = lambda z, e: {n.split('/')[-1][:-len(e)]: n for n in z.namelist() if n.endswith(e) and 'MACOSX' not in n}; A, F = has(al, '.json'), has(fr, '.mov'); out = {}
    for n in has(js, '.json').values():
        for r in json.loads(js.read(n)):
            k = f"{r['SPKR']}_{r['COND']}_{r['UTTERANCE']}"
            if r['STATUS'] != 'CORRECT' or r['UTTERANCE'][3] not in 'bpdt' or k not in A or k not in F: continue
            w, words = [], []
            for p in json.loads(al.read(A[k]))[k]:
                if p['phone'].startswith('SIL'): continue
                w.append((p['offset'], p['offset'] + p['duration']))
                if p['phone'][-1] in 'ES': words.append((w[0][0], w[-1][1])); w = []
            if len(words) == 6: out[k] = dict(id=k, spk=r['SPKR'], voice=r['COND'], code=r['UTTERANCE'], letter=r['UTTERANCE'][3], mid=dict(letter=sum(words[3]) / 2, colour=sum(words[1]) / 2), file=F[k])
    return [out[k] for k in sorted(out)]
def marks(jobs):
    os.makedirs(SRC + '/marks', exist_ok=True); todo = [r for r in recordings() if not os.path.exists(f"{SRC}/marks/{r['id']}.npy")]; print(len(todo), 'to do', flush=True); pids = []
    for j in range(jobs):
        p = os.fork()
        if p: pids.append(p); continue
        code = 1
        try:
            import cv2; from hush.landmarks import FaceLandmarks68
            cv2.setNumThreads(1); lm = FaceLandmarks68(video_mode=False); z = zipfile.ZipFile(SRC + '/front.zip'); d = lambda a, b: float(np.linalg.norm(a - b))
            for r in todo[j::jobs]:
                with tempfile.NamedTemporaryFile(suffix='.mov') as t:
                    t.write(z.read(r['file'])); t.flush(); cap = cv2.VideoCapture(t.name); fps = cap.get(cv2.CAP_PROP_FPS); out = []; i = 0
                    while True:
                        ok, f = cap.read()
                        if not ok: break
                        m, _ = lm.track(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
                        if m is not None: e = d(m[36], m[45]); out.append((i / fps, d(m[62], m[66]) / e, d(m[48], m[54]) / e, d(m[33], m[8]) / e))
                        i += 1
                if i == 0 or len(out) < .9 * i: print('left out', r['id'], i, len(out), flush=True); continue
                np.save(f"{SRC}/marks/{r['id']}.tmp{j}.npy", np.array(out)); os.replace(f"{SRC}/marks/{r['id']}.tmp{j}.npy", f"{SRC}/marks/{r['id']}.npy")
            code = 0
        except BaseException:
            import traceback; traceback.print_exc()
        finally: os._exit(code)
    print('done' if not [p for p in pids if os.waitpid(p, 0)[1]] else 'a process failed', flush=True)
def cross(t, y, level, start, step):
    """time of the first crossing of level when walking from index start in direction step; None if there is none"""
    i = start
    while 0 <= i + step < len(y):
        a, b = y[i] - level, y[i + step] - level
        if a * b <= 0 and a != b: return t[i] + (t[i + step] - t[i]) * a / (a - b)
        i += step
def measure(M, mid, win=(.35, .05)):
    """-> dict of closed, rise, open, least (seconds; least = smallest gap), curves; None if the letter is not covered"""
    t, gap = M[:, 0], M[:, 1]; w = np.where((t >= mid - win[0]) & (t <= mid + win[1]))[0]
    if len(w) < 3 or t[-1] < mid + .15: return None
    e = w[gap[w].argmin()]; after = np.where((t > t[e]) & (t <= t[e] + .4))[0]
    if len(after) < 4: return None
    h = after[gap[after].argmax()]; lo, hi = gap[e], gap[h]
    if hi - lo < 1e-4: return None
    lv = lambda q: lo + q * (hi - lo); up, dn = cross(t, gap, lv(.5), e, 1), cross(t, gap, lv(.5), e, -1); a, b = cross(t, gap, lv(.2), e, 1), cross(t, gap, lv(.8), e, 1)
    end = cross(t, gap, lv(.5), h, 1); end = min(end if end is not None else up + .6, up + .6)
    g = t[e] + np.arange(-5, 11) * .04; return dict(closed=up - (dn if dn is not None else t[0]), rise=b - a, open=end - up, least=lo, curve=np.concatenate([np.interp(g, t, M[:, c]) for c in (1, 2, 3)]))
def order(R, s, pair, keep=lambda r: True):
    v = []
    for p in sorted({r['spk'] for r in R}):
        a, b = ([x for r, x in zip(R, s) if r['spk'] == p and r['letter'] == c and keep(r)] for c in pair)
        if a and b: v.append(np.mean([(y > x) + .5 * (y == x) for x in a for y in b]))
    v = np.array(v); g = np.random.default_rng(0); m = v[g.integers(len(v), size=(10000, len(v)))].mean(1); return f'{100 * v.mean():5.1f} ({100 * np.quantile(m, .025):.1f} to {100 * np.quantile(m, .975):.1f}) {len(v)}'
def learned(R, X, pair, ridge):
    S = np.array([r['spk'] for r in R]); L = np.array([r['letter'] for r in R]); X = np.array(X, float); ppl = sorted(set(S))
    for p in ppl: X[S == p] -= X[S == p].mean(0)
    X = np.c_[X / (X.std(0) + 1e-9), np.ones(len(X))]; out = np.zeros(len(R))
    for f in range(10):
        te = np.isin(S, ppl[f::10]); tr = ~te & np.isin(L, list(pair)); sg = np.where(L[tr] == pair[1], 1., -1.)
        def loss(w): z = sg * (X[tr] @ w); return np.logaddexp(0, -z).sum() + ridge * (w[:-1] ** 2).sum() / 2, X[tr].T @ (-sg / (1 + np.exp(z))) + ridge * np.r_[w[:-1], 0]
        out[te] = X[te] @ minimize(loss, np.zeros(X.shape[1]), jac=True).x
    return out
def report(R, Q, note):
    ok = [i for i, q in enumerate(Q) if q]; R, Q = [R[i] for i in ok], [Q[i] for i in ok]; T = ('closed', 'rise', 'open'); print(f'\n{note}: {len(R)} recordings')
    three, geo = {}, {}
    for p in PAIRS[:2]: three[p] = learned(R, [[q[k] for k in T] for q in Q], p, 1.); geo[p] = learned(R, [q['curve'] for q in Q], p, 10.)
    for p in PAIRS[:2]:
        print(f'  {p.upper()}  three times {order(R, three[p], p)}   without BY {order(R, three[p], p, lambda r: r["code"][2] != "b")}   plain {order(R, three[p], p, lambda r: r["voice"] == "p")}   all lip geometry {order(R, geo[p], p)}')
        print('      ' + '   '.join(f'{k} {order(R, [q[k] for q in Q], p)}' for k in T))
    print('  B/D by the smallest gap', order(R, [q['least'] for q in Q], 'bd')); return {r['id']: (three[p], geo[p]) for r in R for p in ()}
def table():
    R = [r for r in recordings() if os.path.exists(f"{SRC}/marks/{r['id']}.npy")]; M = [np.load(f"{SRC}/marks/{r['id']}.npy") for r in R]; rate = [1 / np.median(np.diff(m[:, 0])) for m in M]; print('pictures a second:', {round(float(k), 2): int((np.round(rate, 2) == k).sum()) for k in sorted(set(np.round(rate, 2)))})
    def read(where, win, shift=0, f=lambda m: m): return [measure(f(m), r['mid'][where] + LAG + s, win) for r, m, s in zip(R, M, np.zeros(len(R)) + shift)]
    best = []
    for win in [(a, b) for a in (.2, .15, .1) for b in (.05, .1)]:       # chosen by B against D alone
        Q = read('letter', win); ok = [i for i, q in enumerate(Q) if q]; o = order([R[i] for i in ok], [Q[i]['least'] for i in ok], 'bd'); best.append((float(o.split()[0]), win)); print('window', win, 'B/D by the smallest gap', o)
    win = max(best)[1]; print('chosen', win)
    if '--choose' in sys.argv: return
    report(R, read('letter', win), 'LETTER (main)'); report(R, read('colour', win), 'NULL: the colour word instead, letters as labels; must hold 50')
    report(R, read('letter', win, np.random.default_rng(0).uniform(-.04, .04, len(R))), 'search window moved at random by up to 40 ms')
if __name__ == '__main__': marks(int(sys.argv[sys.argv.index('--jobs') + 1]) if '--jobs' in sys.argv else 4) if sys.argv[1] == 'marks' else table()
