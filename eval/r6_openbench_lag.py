"""Are picture and sound in step? Online talks were mixed live from video calls, where one can lag the other. No lip-reading model is used:
lip opening and movement are matched with loudness over the whole stretch that holds a recording's clips (lag() and lip_speed() are from
r6/activity, eval/r6_activity_labels.py at e498264).

One rule for all parts, fixed before the first run and blind to WER and part. "Clear" = the best match stands 5 standard deviations
above the other shifts (r6/activity's value). Shifts up to 3 s are tried.
  clear, within 0.2 s          keep
  clear, further away          the pictures are taken from that much earlier or later (same text)
  not clear, within 0.2 s      keep (by chance this happens in about 7% of cases)
  not clear, further away      out: nothing shows that these lips belong to this sound
And: a clip is out if the mouth never moves (standard deviation of the lip opening under 0.01 of the mouth's width).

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
    if abs(d) <= NEAR: return 'keep'
    return 'shift' if sd >= CLEAR else 'out'


def one(job):
    import cv2
    from hush.landmarks import FaceLandmarks68
    from hush.roi import resample_to_25fps
    key, media, t0, t1 = job
    p = subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-user_agent', UA, '-ss', f'{t0:.3f}', '-t', f'{t1 - t0:.3f}', '-i', media, '-map', '0:v:0', '-vf',
                        'fps=25,scale=960:540:force_original_aspect_ratio=decrease:flags=area,pad=960:540', '-f', 'rawvideo', '-pix_fmt', 'rgb24', 'pipe:1',
                        '-map', '0:a:0', '-ac', '1', '-ar', str(SR), '-f', 's16le', '-y', f'{B}/lag_{key}.s16'.replace(' ', '_')], stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=600)
    V = np.frombuffer(p.stdout, np.uint8); V = V[:V.size // (960 * 540 * 3) * 960 * 540 * 3].reshape(-1, 540, 960, 3); q = f'{B}/lag_{key}.s16'.replace(' ', '_'); x = np.fromfile(q, np.int16).astype(np.float32) / 32768; os.remove(q)
    if not len(V): return key, None
    tr = FaceLandmarks68(); L = [tr.track(f, i * 40)[0] for i, f in enumerate(V)]; tr.close(); lm = np.stack([np.full((68, 2), np.nan) if l is None else l for l in L])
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
    for v in ('keep', 'shift', 'out'): print(v, sum(r['verdict'] == v for r in st.values()))
    print('shifts:', sorted(r['lag'] for r in st.values() if r['verdict'] == 'shift')); print('kept without a clear peak:', sum(r['verdict'] == 'keep' and r['sd'] < CLEAR for r in st.values()))
