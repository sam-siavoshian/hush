"""Is it the mouth or the filming? Well-read people brought to the filming conditions of W01, W02 and W03, in the original picture, before the face finder.
Plan and limits: docs/research/r7_film_plan.md. Original frames are kept on this machine only (r7/raw, one lossless file per clip).
  python eval/r7_people_film.py measure W01 S03 ...        # what the originals look like
  python eval/r7_people_film.py set                        # find the settings that match, no lip reading
  python eval/r7_people_film.py run S03 W01 ...            # read them (main model)"""
import os, sys, json, io, glob
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, cv2, av
from eval import cohort as C
R7 = os.path.join(os.path.dirname(C.DATA), 'r7'); RAW = f'{R7}/raw'; OUT = f'{R7}/film'; os.makedirs(OUT, exist_ok=True); cv2.setNumThreads(1)
gray = lambda f: cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)


def raw(name):
    """(frames, times, landmarks per frame in the frame's pixels), untouched."""
    with av.open(f'{RAW}/{name}.mkv') as c: fr = [f.to_ndarray(format='bgr24') for f in c.decode(video=0)]
    ts = np.load(f'{RAW}/{name}.npy'); p = f'{RAW}/{name}.lms.npy'
    if not os.path.exists(p): l = C.track(fr, ts); np.save(p, np.stack([np.full((68, 2), np.nan) if x is None else x for x in l]))
    return fr, ts, np.load(p)


def look(fr, lms, ts):
    """Filming, measured on the lower half of the face. px, mouth: width of face and mouth; light, contrast: mean and spread of brightness; fps: how often the face really
    changes, a second (a picture counts as new if it differs by over 15% of what a lively one does); noise: grain that changes from picture to picture; fine: detail finer than 1/12 of the face, against coarser structure."""
    ok = ~np.isnan(lms[:, 0, 0]); px = np.median((lms[ok].max(1) - lms[ok].min(1)).max(1)); m = np.where(ok[:, None], np.nan_to_num(lms[:, 48:68].mean(1)), np.nanmedian(lms[:, 48:68].mean(1), 0)); r = .32 * px
    P = []
    for f, (cx, cy) in zip(fr, m): M = np.array([[1, 0, r - cx], [0, 1, r - cy]]); n = int(2 * r); P.append(cv2.warpAffine(gray(f).astype(np.float32), M, (n, n), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE))
    P = np.stack(P); g = np.stack([gray(f).astype(np.float32) for f in fr]); x0, y0 = np.maximum(0, np.nanmedian(lms.min(1), 0)).astype(int); x1, y1 = np.nanmedian(lms.max(1), 0).astype(int); G = g[:, y0:y1, x0:x1]
    d = np.abs(np.diff(G, axis=0)).mean((1, 2)); new = d > .15 * np.quantile(d, .9)
    D = np.diff(G, axis=0)[new]; hp = np.stack([cv2.Laplacian(x, cv2.CV_32F) for x in D[::3]]) if len(D) else np.zeros((1, 2, 2)); noise = np.median(np.abs(hp)) / .6745 / np.sqrt(20) / np.sqrt(2)
    s = px / 12; blur = np.stack([cv2.GaussianBlur(x, (0, 0), s / 2) for x in P[::5]]); fine = (P[::5] - blur).std((1, 2)).mean() / blur.std((1, 2)).mean()
    return dict(px=float(px), mouth=float(np.median(np.linalg.norm(lms[ok][:, 54] - lms[ok][:, 48], axis=1))), light=float(P.mean()), contrast=float(P.std((1, 2)).mean()), fps=float(new.mean() / np.median(np.diff(ts))), noise=float(noise), fine=float(fine))


def measure(who):
    p = f'{OUT}/look.json'
    for s in who:
        L = [look(*(lambda a: (a[0], a[2], a[1]))(raw(c['name']))) for c in C.clips(s, 'test')[:25]]; d = json.load(open(p)) if os.path.exists(p) else {}
        d[s] = {k: float(np.median([x[k] for x in L])) for k in L[0]}; json.dump(d, open(p, 'w')); print(s, {k: round(v, 2) for k, v in d[s].items()}, flush=True)


KEYS = ('size', 'light', 'noise', 'frames', 'compression')


def film(fr, lms, src, dst, do, crf=None, soft=0, grain=0, seed=0):
    """The clip as if filmed under dst's conditions (dicts of look()); do: which of KEYS. Light to camera to encoder: size, light,
    grain, frame rate, softness (blur, a share of the face width) where H.264 alone does not take enough detail, H.264; at last the grain the encoder has swallowed."""
    k = dst['px'] / src['px'] if 'size' in do else 1.
    if k < 1:
        h, w = fr[0].shape[:2]; h2, w2 = int(h * k) // 2 * 2, int(w * k) // 2 * 2; fr = [cv2.resize(f, (w2, h2), interpolation=cv2.INTER_AREA) for f in fr]
    if 'light' in do:
        a = dst['contrast'] / src['contrast']; b = dst['light'] - a * src['light']; out = []
        for f in fr: y = cv2.cvtColor(f, cv2.COLOR_BGR2YCrCb).astype(np.float32); y[..., 0] = y[..., 0] * a + b; y[..., 1:] = (y[..., 1:] - 128) * min(a, 1) + 128; out.append(cv2.cvtColor(np.clip(np.round(y), 0, 255).astype(np.uint8), cv2.COLOR_YCrCb2BGR))
        fr = out
    rng = np.random.default_rng(seed); add = lambda fr, g: [np.clip(np.round(f + rng.normal(0, g, f.shape[:2])[..., None]), 0, 255).astype(np.uint8) for f in fr]
    if 'noise' in do and dst['noise'] > src['noise']: fr = add(fr, (dst['noise'] ** 2 - src['noise'] ** 2) ** .5)
    if 'frames' in do and dst['fps'] < .97 * src['fps']:
        st = src['fps'] / dst['fps']; fr = [fr[int(int(i / st) * st)] for i in range(len(fr))]
    if 'compression' in do and soft: fr = [cv2.GaussianBlur(f, (0, 0), soft * src['px'] * min(k, 1)) for f in fr]
    if 'compression' in do and crf is not None: fr = squeeze(fr, crf)
    if 'noise' in do and grain: fr = add(fr, grain)
    return fr


def squeeze(fr, crf):
    """Through H.264, as a call or a stream would send it."""
    h, w = fr[0].shape[:2]; h, w = h // 2 * 2, w // 2 * 2; b = io.BytesIO()
    with av.open(b, 'w', format='matroska') as o:
        st = o.add_stream('libx264', rate=30, options=dict(crf=str(crf), preset='veryfast', tune='zerolatency', threads='1')); st.codec_context.width, st.codec_context.height, st.codec_context.pix_fmt = w, h, 'yuv420p'
        for f in fr:
            for q in st.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(f[:h, :w]), format='bgr24')): o.mux(q)
        for q in st.encode(): o.mux(q)
    b.seek(0)
    with av.open(b) as c: return [f.to_ndarray(format='bgr24') for f in c.decode(video=0)]


def settings():
    """Per well-read person and target: H.264 quality (and grain) at which fine detail (and grain) come out like the target's. Four clips each, no lip reading."""
    L = json.load(open(f'{OUT}/look.json')); 
    for s in sys.argv[2:]:
        p = f'{OUT}/settings_{s}.json'; S = json.load(open(p)) if os.path.exists(p) else {}
        clips = [raw(c['name']) for c in C.clips(s, 'test')[:25:7]]; clips = [(f[:90], l[:90], t[:90]) for f, t, l in clips]; own = L[s]
        for t in ('W01', 'W02', 'W03'):
            def out(do, crf, soft=0, grain=0):
                r = [look(film(f, l, own, L[t], do, crf, soft, grain), l * (min(1, L[t]['px'] / own['px']) if 'size' in do else 1), z) for f, l, z in clips]; return {k: float(np.median([x[k] for x in r])) for k in r[0]}
            res = {}
            for how in (('compression', 'all') if s in ('S03', 'S04', 'S07') else ('all',)):
                do = KEYS if how == 'all' else ('compression',); goal = L[t]['fine']; crf = None; soft = grain = 0.
                if out(do, None)['fine'] > goal:   # quality 10 to 38 (a very bad call); if that leaves too much detail, blur on top
                    a, b = 10., 38.
                    if out(do, 38)['fine'] > goal:
                        crf = 38; a, b = 0., .12
                        for _ in range(5): m = (a + b) / 2; a, b = (m, b) if out(do, crf, m)['fine'] > goal else (a, m)
                        soft = b
                    else:
                        for _ in range(5): m = (a + b) / 2; a, b = (m, b) if out(do, m)['fine'] > goal else (a, m)
                        crf = round(b)
                got = out(do, crf, soft)
                if how == 'all' and got['noise'] < L[t]['noise'] - .15: grain = (L[t]['noise'] ** 2 - got['noise'] ** 2) ** .5; got = out(do, crf, soft, grain)
                res[how] = dict(crf=crf, soft=soft, grain=grain, reached=got)
            S[f'{s}>{t}'] = res; print(s, t, {k: ([v['crf'], round(v['soft'], 3), round(v['grain'], 2)], {a: round(b, 2) for a, b in v['reached'].items()}) for k, v in res.items()}, flush=True); json.dump(S, open(p, 'w'))


def run(s, jobs):
    """jobs: 'clean', 'W01:all', 'W01:light' ... Words wrong per clip, and what the changed clips look like."""
    import torch
    from eval.r7_people_curve2 import reader
    torch.set_num_threads(1); L = json.load(open(f'{OUT}/look.json')); S = json.load(open(f'{OUT}/settings_{s}.json')) if s[0] == 'S' else {}; rec, H = reader('main')
    for job in jobs:
        p = f'{OUT}/{s}_{job.replace(":", "_")}.json'
        if os.path.exists(p): continue
        out = {}
        for c in C.clips(s, 'test')[:25]:
            n = c['name']; t = C.text(n).split(); fr, ts, lms = raw(n); seen = None
            if job != 'clean':
                w, how = job.split(':'); q = (json.load(open(f'{OUT}/soft_{s}.json')) if how == 'soft' else S)[f'{s}>{w}'].get(how, dict(crf=None, soft=0, grain=0)); do = KEYS if how in ('all', 'soft') else (how,)
                fr = film(fr, lms, L[s], L[w], do, q['crf'], q['soft'], q['grain'], seed=len(out)); k = min(1, L[w]['px'] / L[s]['px']) if 'size' in do else 1; seen = look(fr, lms[:len(fr)] * k, ts)
            x, _ = C.crop_frames(fr, list(ts), C.track(fr, list(ts))); h = (rec(x, nbest=1) or [{'text': ''}])[0]['text'] if x is not None else ''
            out[n] = dict(n=len(t), wrong=C.errors(' '.join(t), h) if x is not None else len(t), face=x is not None, look=seen)
        json.dump(out, open(p, 'w')); print(s, job, f"{100 * sum(o['wrong'] for o in out.values()) / sum(o['n'] for o in out.values()):.1f}% wrong, no face {sum(not o['face'] for o in out.values())}", flush=True)


def needed(s):
    """Which single conditions change anything for this person and target."""
    L = json.load(open(f'{OUT}/look.json')); S = json.load(open(f'{OUT}/settings_{s}.json')) if s[0] == 'S' else {}; r = []
    for t in ('W01', 'W02', 'W03'):
        q = S[f'{s}>{t}']; r.append(f'{t}:all')
        if s in ('S03', 'S04', 'S07'): r += [f'{t}:{k}' for k, on in (('size', L[t]['px'] < L[s]['px']), ('light', True), ('noise', L[t]['noise'] > L[s]['noise']), ('frames', L[t]['fps'] < .97 * L[s]['fps']), ('compression', q['compression']['crf'] is not None)) if on]
    return ['clean'] + r


def softly():
    """The second route: the same conditions, but lost detail by blur alone, no H.264."""
    L = json.load(open(f'{OUT}/look.json'))
    for s in sys.argv[2:]:
        p = f'{OUT}/soft_{s}.json'; S = {}; clips = [raw(c['name']) for c in C.clips(s, 'test')[:25:7]]; clips = [(f[:90], l[:90], t[:90]) for f, t, l in clips]; own = L[s]
        for t in ('W01', 'W02', 'W03'):
            def out(soft, grain=0):
                r = [look(film(f, l, own, L[t], KEYS, None, soft, grain), l * min(1, L[t]['px'] / own['px']), z) for f, l, z in clips]; return {k: float(np.median([x[k] for x in r])) for k in r[0]}
            soft = grain = 0.; goal = L[t]['fine']
            if out(0)['fine'] > goal:
                a, b = 0., .16
                for _ in range(5): m = (a + b) / 2; a, b = (m, b) if out(m)['fine'] > goal else (a, m)
                soft = b
            got = out(soft)
            if got['noise'] < L[t]['noise'] - .15: grain = (L[t]['noise'] ** 2 - got['noise'] ** 2) ** .5; got = out(soft, grain)
            S[f'{s}>{t}'] = dict(soft=dict(crf=None, soft=soft, grain=grain, reached=got)); print(s, t, round(soft, 3), round(grain, 2), {a: round(b, 2) for a, b in got.items()}, flush=True)
        json.dump(S, open(p, 'w'))


if __name__ == '__main__':
    if sys.argv[1] == 'measure': measure(sys.argv[2:])
    elif sys.argv[1] == 'set': settings()
    elif sys.argv[1] == 'run': [run(s, needed(s)) if s[0] == 'S' else run(s, ['clean']) for s in sys.argv[2:]]
    elif sys.argv[1] == 'soft': softly()
    elif sys.argv[1] == 'runsoft': [run(s, [f'{t}:soft' for t in ('W01', 'W02', 'W03')]) for s in sys.argv[2:]]
