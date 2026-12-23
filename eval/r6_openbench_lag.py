"""Are picture and sound in step? Online talks were mixed live from video calls, where one can lag the other. No lip-reading model is used:
lip opening and movement are matched with loudness over the whole stretch that holds a recording's clips (lag() and lip_speed() are from
r6/activity, eval/r6_activity_labels.py at e498264).

OUTCOME: nothing was changed. The rule was meant to be: a match that stands 5 standard deviations above the other shifts (r6/activity's
value) and lies more than 0.2 s from zero moves the pictures; a weak match away from zero takes the clip out. After 65 of 196 stretches the
second half went: it would have removed 14 stretches, at least 12 of them plainly in step (the text fits the lips at the original time). At the end
7 stretches of 196 were left with a "clear" shift, at 5.0 to 6.3 deviations: -0.32 to +0.40 s, one +2.44 s. The lip model's score of the text over
shifted pictures did not improve for any of the four that were checked, and fell for the 2.44 s (8.1 -> 5.3). So the seven are most likely
chance peaks among 196 x 151 shifts. Known limit: r6/opentrain finds the picture 0.1-0.15 s late in FOSDEM talks (its alignment method, calibrated on NASA).

  python eval/r6_openbench_lag.py run [jobs]     # -> build/lag.json, one entry per stretch
  python eval/r6_openbench_lag.py show
"""
import sys, os, json, subprocess, collections, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from eval.openbench import DATA, UA, code
from eval.r6_openbench_build import B, jload, jdump
P = f'{B}/lag.json'; CLEAR, NEAR, LONGEST, STILL = 5.0, 0.2, 3.0, 0.01; SR = 16000


def lip_speed(lm):
    l = lm[:, 48:68] - lm[:, 48:68].mean(1, keepdims=True); w = np.linalg.norm(lm[:, 54] - lm[:, 48], axis=1) + 1e-6
    return np.r_[0, np.abs(np.diff(l, axis=0)).mean((1, 2)) / w[1:]]


def lag(lm, x, fps, longest=LONGEST):
    """-> (shift with the best match in seconds, > 0: sound late; its correlation; standard deviations above the other shifts)"""
    n = int(min(len(lm) / fps, len(x) / SR) * 25); i = np.minimum((np.arange(n) / 25 * fps).round().astype(int), len(lm) - 1)
    w = np.linalg.norm(lm[:, 54] - lm[:, 48], axis=1) + 1e-6; o = (np.linalg.norm(lm[:, 66] - lm[:, 62], axis=1) / w)[i]; v = lip_speed(lm)[i]
    e = np.log(np.array([np.mean(x[k * 640:k * 640 + 640] ** 2) for k in range(n)]) + 1e-7)
    def clean(a):
        ok = np.isfinite(a); a = np.where(ok, a, 0.0); k = np.ones(50); m = np.convolve(a, k, 'same') / np.maximum(np.convolve(ok, k, 'same'), 1)
        a = np.where(ok, a - m, 0); a = np.convolve(a, np.ones(3) / 3, 'same'); return np.clip(a / (a.std() + 1e-9), -3, 3)
    m = clean(o) + clean(v); m /= m.std() + 1e-9; e = clean(e); L = int(longest * 25)
    c = np.array([np.mean(m[max(0, -d):n - max(0, d)] * e[max(0, d):n - max(0, -d)]) for d in range(-L, L + 1)]); b = int(c.argmax()); far = np.abs(np.arange(len(c)) - b) > 12
    return (b - L) / 25, float(c[b]), float((c[b] - c[far].mean()) / (c[far].std() + 1e-9))


def verdict(d, sd):
    return 'shift' if abs(d) > NEAR and sd >= CLEAR else 'keep'


def one(job):
    from hush.landmarks import FaceLandmarks68
    key, media, t0, t1 = job
    q = f'{B}/lag_{code(key)}.s16'
    p = subprocess.Popen(['ffmpeg', '-nostdin', '-v', 'error', '-user_agent', UA, '-ss', f'{t0:.3f}', '-t', f'{t1 - t0:.3f}', '-i', media, '-map', '0:v:0', '-vf',
                          'fps=25,scale=960:540:force_original_aspect_ratio=decrease:flags=area,pad=960:540', '-f', 'rawvideo', '-pix_fmt', 'rgb24', 'pipe:1',
                          '-map', '0:a:0', '-ac', '1', '-ar', str(SR), '-f', 's16le', '-y', q], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    tr, L = FaceLandmarks68(), []
    while len(f := p.stdout.read(960 * 540 * 3)) == 960 * 540 * 3: L.append(tr.track(np.frombuffer(f, np.uint8).reshape(540, 960, 3), len(L) * 40)[0])
    p.wait(); tr.close()
    if not L or not os.path.exists(q): return key, None
    x = np.fromfile(q, np.int16).astype(np.float32) / 32768; os.remove(q); lm = np.stack([np.full((68, 2), np.nan) if l is None else l for l in L])
    d, c, sd = lag(lm, x, 25.0); return key, dict(lag=round(d, 2), corr=round(c, 3), sd=round(sd, 1), secs=round(t1 - t0, 1), verdict=verdict(d, sd))


def stretches():
    """Every clip that passed the build's checks (all parts), grouped by recording and window. key -> (media, t0, t1)."""
    src = collections.defaultdict(list)
    for s in jload(f'{B}/sources.json'): src[s['key']].append(s)
    drafts = {json.loads(l).get('was') or code(json.loads(l)['id']) for s in ('dev', 'report', 'sealed') for l in open(f'{B}/draft_{s}.jsonl')}; G = collections.defaultdict(list)
    import glob
    for f in glob.glob(f'{B}/clip/*.json'):
        c = jload(f)
        if code(c['id']) in drafts: G[(c['rec'], c['win'])].append(c)
    return {f'{r}.{w}': (src[r][0]['media'], max(0, min(c['start'] for c in v) - 8), max(c['end'] for c in v) + 8) for (r, w), v in G.items()}


if __name__ == '__main__':
    st = jload(P, {})
    if sys.argv[1] == 'run':
        from multiprocessing import get_context
        J = [(k, *v) for k, v in stretches().items() if k not in st]; print(len(J), 'stretches', round(sum(j[3] - j[2] for j in J) / 60), 'min', flush=True); t = time.time()
        with get_context('spawn').Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 3, maxtasksperchild=4) as p:
            for k, r in p.imap_unordered(one, J):
                print(round(time.time() - t), k, r, flush=True)
                if r: st[k] = r; jdump(P, st)
    for r in st.values(): r['verdict'] = verdict(r['lag'], r['sd'])
    for v in ('keep', 'shift'): print(v, sum(r['verdict'] == v for r in st.values()))
    print('shifts:', sorted(r['lag'] for r in st.values() if r['verdict'] == 'shift')); print('kept without a clear peak:', sum(r['verdict'] == 'keep' and r['sd'] < CLEAR for r in st.values()))
