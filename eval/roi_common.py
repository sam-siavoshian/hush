"""Shared helpers for the input-pipeline experiments (eval/roi_*): clip lists, frame reading, landmark caches,
scoring. Caches live in /home/user/data/roi (nothing personal: public CREMA-D / MEAD clips only)."""
import sys, os, glob, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = '/home/user/data/roi'
LOG = os.path.join(ROOT, 'eval', 'roi_results.log')
SENT = {'IEO': "IT'S ELEVEN O'CLOCK", 'TIE': 'THAT IS EXACTLY WHAT HAPPENED', 'IOM': "I'M ON MY WAY TO THE MEETING",
        'IWW': 'I WONDER WHAT THIS IS ABOUT', 'TAI': 'THE AIRPLANE IS ALMOST FULL', 'MTI': 'MAYBE TOMORROW IT WILL BE COLD',
        'IWL': 'I WOULD LIKE A NEW ALARM CLOCK', 'ITH': "I THINK I HAVE A DOCTOR'S APPOINTMENT", 'DFA': "DON'T FORGET A JACKET",
        'ITS': "I THINK I'VE SEEN THIS BEFORE", 'TSI': 'THE SURFACE IS SLICK', 'WSI': "WE'LL STOP IN A COUPLE OF MINUTES"}
ACTORS = ('M007', 'W040', 'M005')


def log(obj):
    s = json.dumps(obj) if not isinstance(obj, str) else obj
    print(s, flush=True)
    with open(LOG, 'a') as f:
        f.write(s + '\n')


def clip_list(which):
    """-> [(key, path, reference)]. 'cremad': 180 clips. 'mead_test': 3x50 held-out clips of eval/adapt_many.
    'mead_tune': the first 50 training clips of each actor (other sentences than mead_test)."""
    if which == 'cremad':
        return [(os.path.basename(f)[:-4], f, SENT[os.path.basename(f).split('_')[1]])
                for f in sorted(glob.glob('/home/user/data/cremad/*.flv'))]
    p = os.path.join(CACHE, 'mead_split.json')
    if not os.path.exists(p):
        from eval.adapt_many import split
        d = {}
        for a in ACTORS:
            tr, te, text = split(a, 150)
            d[a] = dict(test=[(k, text[k]) for k in te], tune=[(k, text[k]) for k in tr[:50]])
        json.dump(d, open(p, 'w'))
    d = json.load(open(p)); part = which.split('_')[1]
    out = []
    for i in range(50):  # interleave actors, so any prefix is balanced
        for a in ACTORS:
            if i < len(d[a][part]):
                k, t = d[a][part][i]
                out.append((k, f'/home/user/data/mead/{a}/{k}.mp4', t))
    return out


def read_frames(path, height=720, gray=False):
    """BGR frames (downscaled to `height` when taller, like the app's 1280x720 capture) and fps."""
    cap = cv2.VideoCapture(path); fps = cap.get(cv2.CAP_PROP_FPS); fr = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if height and f.shape[0] > height:
            f = cv2.resize(f, (round(f.shape[1] * height / f.shape[0]), height), interpolation=cv2.INTER_AREA)
        fr.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) if gray else f)
    return fr, fps


def mp_cache(key):
    """-> dict(lm=(T,478,2) pixel coords in the read_frames() image, nan rows when no face; fps; size=(w,h)) or None"""
    p = f'{CACHE}/mp/{key}.npz'
    return dict(np.load(p)) if os.path.exists(p) else None


def fan_cache(key):
    p = f'{CACHE}/fan/{key}.npz'
    return dict(np.load(p)) if os.path.exists(p) else None


def paired_bootstrap(err_a, err_b, nw, n=10000, seed=0):
    """Corpus WER difference (b - a) in points with a 95% CI from resampling sentences."""
    ea, eb, nw = map(np.asarray, (err_a, err_b, nw))
    rng = np.random.default_rng(seed); idx = rng.integers(0, len(nw), (n, len(nw)))
    d = (eb[idx].sum(1) - ea[idx].sum(1)) / nw[idx].sum(1) * 100
    return float((eb.sum() - ea.sum()) / nw.sum() * 100), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def word_errors(ref, hyp):
    a, b = ref.split(), hyp.split(); d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (x != y))
    return d[-1], len(a)


# ------------------------------------------------------------------ flexible cropper (defaults == hush.roi.mouth_crops)
def crops_from(frames_gray, lm68, window=12, zoom=1.0, dx=0.0, dy=0.0, stable=(28, 33, 36, 39, 42, 45, 48, 54),
               smooth='official', interp=cv2.INTER_LINEAR, subpixel=False, crop=96, ref=None, robust=True, aa=False, zx=1.0, zy=1.0):
    """frames_gray: list of HxW uint8; lm68: (T,68,2) float (nan rows = no face). zoom>1 magnifies the mouth
    (crop covers less of the face); dx,dy shift the crop window in aligned-face pixels (dy>0: window moves down)."""
    from hush.roi import REF, interpolate
    R = REF if ref is None else ref
    lm = interpolate([None if np.isnan(l).any() else l.astype(np.float64) for l in lm68])
    if lm is None:
        return None
    lm = np.stack(lm); T = len(frames_gray); out = []
    sref = np.vstack([R[i] for i in stable]).astype(np.float64)
    for i, frame in enumerate(frames_gray):
        if smooth == 'official':
            m = min(window // 2, i, T - 1 - i)
            s = lm[i - m:i + m + 1].mean(0)
            s += lm[i].mean(0) - s.mean(0)
        elif smooth == 'none':
            s = lm[i]
        elif smooth == 'mean':   # plain window mean without the per-frame recentring
            m = min(window // 2, i, T - 1 - i)
            s = lm[i - m:i + m + 1].mean(0)
        M = cv2.estimateAffinePartial2D(s[list(stable)], sref, method=cv2.LMEDS)[0] if robust else None
        if M is None:
            M = lsq_similarity(s[list(stable)], sref)
        tl = s @ M[:, :2].T + M[:, 2]
        cx, cy = tl[48:68].mean(0); cx += dx; cy += dy
        sc = float(np.hypot(M[0, 0], M[1, 0]))
        if aa and sc < aa:  # face larger than the model's scale: shrink with area averaging first (no aliasing)
            # only the region the 256x256 aligned image comes from
            Mi = cv2.invertAffineTransform(M); cn = np.array([[0, 0], [256, 0], [0, 256], [256, 256]]) @ Mi[:, :2].T + Mi[:, 2]
            x0, y0 = np.maximum(np.floor(cn.min(0)).astype(int), 0); x1, y1 = np.minimum(np.ceil(cn.max(0)).astype(int), frame.shape[1::-1])
            if x1 - x0 > 8 and y1 - y0 > 8:
                w2, h2 = max(1, int(round((x1 - x0) * sc))), max(1, int(round((y1 - y0) * sc)))
                frame = cv2.resize(frame[y0:y1, x0:x1], (w2, h2), interpolation=cv2.INTER_AREA)
                fx, fy = w2 / (x1 - x0), h2 / (y1 - y0)
                # small-image coords u = (x - x0) * fx  ->  x = u / fx + x0
                M = np.hstack([M[:, :2] @ np.diag([1 / fx, 1 / fy]), (M[:, :2] @ np.array([x0, y0]) + M[:, 2])[:, None]])
        if zoom == 1.0 and zx == 1.0 and zy == 1.0 and not subpixel:
            warped = cv2.warpAffine(frame, M, (256, 256), flags=interp, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            h = crop // 2
            x0 = int(round(np.clip(cx - h, 0, 256 - crop))); y0 = int(round(np.clip(cy - h, 0, 256 - crop)))
            out.append(warped[y0:y0 + crop, x0:x0 + crop])
        else:  # one warp straight to the crop, about the mouth centre
            A = np.array([[zoom * zx, 0, crop / 2 - zoom * zx * cx], [0, zoom * zy, crop / 2 - zoom * zy * cy]])
            M2 = np.hstack([A[:, :2] @ M[:, :2], (A[:, :2] @ M[:, 2] + A[:, 2])[:, None]])
            out.append(cv2.warpAffine(frame, M2, (crop, crop), flags=interp,
                                      borderMode=cv2.BORDER_CONSTANT, borderValue=0))
    return np.stack(out)


def lsq_similarity(src, dst):
    """Least-squares similarity transform (2x3) taking src points to dst points."""
    ms, md = src.mean(0), dst.mean(0); a, b = src - ms, dst - md
    den = (a ** 2).sum()
    c = (a * b).sum() / den; d = (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum() / den
    R = np.array([[c, -d], [d, c]])
    return np.hstack([R, (md - R @ ms)[:, None]])


def lm68_mp(c):
    """Hush's current 68 points from a MediaPipe cache entry (all frames)."""
    return c['lm'][:, mp_to_68()]


def mp_to_68():
    """hush.landmarks.MP_TO_68 without importing MediaPipe (200+ MB) into every scoring process."""
    p = f'{CACHE}/mp_to_68.npy'
    if os.path.exists(p):
        return np.load(p)
    from hush.landmarks import MP_TO_68
    return MP_TO_68


def trim():
    """Give freed memory back to the system (loading the model leaves ~700 MB of freed heap behind; the machine is
    shared and the kernel kills the largest process when memory runs out)."""
    try:
        import ctypes, gc
        gc.collect(); ctypes.CDLL('libc.so.6').malloc_trim(0)
    except Exception:
        pass


class Scorer:
    """Main model alone. nll(): teacher-forced loss of the reference (fast, no beam search). wer(): beam search."""
    def __init__(self, beam=10, threads=1):
        import torch
        torch.set_num_threads(threads)
        from hush.recognizer import Recognizer
        from hush.adapt import Tokenizer
        self.torch = torch
        self.rec = Recognizer(beam=beam)
        self.tok = Tokenizer(self.rec.token_list)
        trim()

    def encode(self, crops):
        return self.rec.encode(crops)

    def nll(self, enc, ref):
        """-> (attention NLL per token, CTC NLL per token)"""
        torch = self.torch; F = torch.nn.functional; m = self.rec.model
        from espnet.nets.pytorch_backend.transformer.add_sos_eos import add_sos_eos
        from espnet.nets.pytorch_backend.transformer.mask import target_mask
        with torch.no_grad():
            ys = self.tok(ref); y = torch.tensor(ys, dtype=torch.long)
            e = enc.unsqueeze(0)
            logp = F.log_softmax(m.ctc.ctc_lo(e), dim=-1).transpose(0, 1)
            ctc = F.ctc_loss(logp, y.unsqueeze(0), torch.tensor([e.shape[1]]), torch.tensor([len(ys)]), blank=0,
                             reduction='sum', zero_infinity=True)
            ys_in, ys_out = add_sos_eos(y.unsqueeze(0), m.sos, m.eos, m.ignore_id)
            pred, _ = m.decoder(ys_in, target_mask(ys_in, m.ignore_id), e, None)
            att = F.cross_entropy(pred[0], ys_out[0], reduction='sum')
        return float(att) / (len(ys) + 1), float(ctc) / len(ys)

    def run(self, crops, ref, decode=True):
        enc = self.encode(crops)
        att, ctc = self.nll(enc, ref)
        r = dict(att=att, ctc=ctc)
        if decode:
            hyp = self.rec.decode(enc, nbest=1)[0]['text']
            e, n = word_errors(ref, hyp)
            r.update(hyp=hyp, err=e, nw=n)
        return r


def lrs3_clips(n, offset=0):
    """Same clips as eval.bench.load_clips, from the per-clip cache made by eval/roi_lrs3_cache.py (little memory)."""
    labels = json.load(open(f'{CACHE}/lrs3/labels.json'))
    return [(np.load(f'{CACHE}/lrs3/{i}.npy'), labels[i]) for i in range(offset, offset + n)]
