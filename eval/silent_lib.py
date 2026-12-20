"""Silent-speech gap: test-time transforms that make reduced / slowed articulation look like voiced speech,
the simulation of that reduction on voiced clips, and the evaluation plumbing (resumable, paired bootstrap).

A transform chain is a string like "flow:0.6+rate:1.3" (applied left to right):
  flow:a    Lagrangian motion scaling on the 96x96 crop: dense optical flow (DIS) of every frame against the
            clip's own reference frame, displacement scaled by a (a<1 attenuates, a>1 magnifies)
  fb:a      the same with Farneback flow and a temporal-mean reference (a *different* estimator, for simulation)
  eul:a     Eulerian linear magnification: pixel deviation from the clip's temporal mean scaled by a
  eulb:a    the same, low spatial frequencies only (Gaussian sigma 2)
  rate:r    play r times faster (r>1 shortens), linear interpolation in time
  feat:a    (inside the model) scale the front-end features' deviation from the clip mean by a
  cmvn:w    (inside the model) move the clip's per-dimension feature std toward LRS3 voiced std, weight w
  auto      label-free: estimate the clip's motion amplitude and rate, map both to the LRS3 voiced median
"""
import os, sys, json, math
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, cv2, torch

DATA = '/home/user/data/silent'
EVAL = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------- data
def load_split(name, n=None):
    z = np.load(f'{DATA}/lrs3_{name}.npz')
    labels = [str(x) for x in z['labels']]
    n = n or len(labels)
    return [(z[f'v{i}'], labels[i]) for i in range(n)]


# ---------------------------------------------------------------- flow
_DIS = None


def _dis():
    global _DIS
    if _DIS is None:
        _DIS = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        _DIS.setFinestScale(0)
    return _DIS


def reference_frame(v):
    """The real frame closest to the clip's temporal median image: a sharp 'average mouth'."""
    med = np.median(v[::max(1, len(v) // 40)], axis=0)
    d = ((v.astype(np.float32) - med) ** 2).mean((1, 2))
    return v[int(np.argmin(d))]


_FIT = None


def _fit_basis(H, W):
    """Pixels that move with the head but not with the lips or jaw (nose, upper cheeks), and the affine basis there."""
    global _FIT
    if _FIT is None or _FIT[0] != (H, W):
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        mask = (yy < 0.30 * H) | ((yy < 0.60 * H) & ((xx < 0.14 * W) | (xx > 0.86 * W)))
        full = np.stack([np.ones_like(xx), xx / W - 0.5, yy / H - 0.5], -1).reshape(-1, 3)
        A = full[mask.reshape(-1)]
        _FIT = ((H, W), mask.reshape(-1), np.linalg.pinv(A), full)
    return _FIT[1:]


def flows_to_ref(v, ref=None, method='dis', rigid=True):
    """h[t] (H,W,2): I_t(z) ~ ref(z + h[t](z)). The head's own motion (an affine fit on nose and upper cheeks, or the
    median flow with rigid=False) is removed, so that only articulation is scaled, not head movement."""
    ref = reference_frame(v) if ref is None else ref
    H, W = v.shape[1:]
    mask, pinv, full = _fit_basis(H, W)
    out = np.empty(v.shape + (2,), np.float32)
    for t, f in enumerate(v):
        if method == 'dis':
            h = _dis().calc(f, ref, None)
        else:
            h = cv2.calcOpticalFlowFarneback(f, ref, None, 0.5, 3, 13, 3, 5, 1.1, 0)
        if rigid:
            flat = h.reshape(-1, 2)
            h = (flat - full @ (pinv @ flat[mask])).reshape(H, W, 2)
        else:
            h -= np.median(h.reshape(-1, 2), axis=0)
        out[t] = h
    return out


_GRID = {}


def _grid(H, W):
    if (H, W) not in _GRID:
        _GRID[(H, W)] = np.stack(np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32)), -1)
    return _GRID[(H, W)]


def warp_scale(v, h, a, iters=3):
    """Scale every frame's displacement from the reference by a. A point at z in frame t came from z+h in the
    reference, i.e. it is displaced by -h; it should sit at z - (a-1) h(z). Inverted by fixed-point iteration."""
    H, W = v.shape[1:]
    g = _grid(H, W)
    out = np.empty_like(v)
    for t in range(len(v)):
        z = g.copy()
        for _ in range(iters):
            hz = cv2.remap(h[t], z[..., 0], z[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            z = g + (a - 1.0) * hz
        out[t] = cv2.remap(v[t], z[..., 0], z[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return out


_WIN = {}


def mouth_window(H, W):
    """1 over the lips and jaw, falling smoothly to 0 toward the crop border: only the mouth is rescaled, so flow
    errors on the face outline, background or a microphone are not amplified."""
    if (H, W) not in _WIN:
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        _WIN[(H, W)] = np.exp(-(((xx - W / 2) / (0.31 * W)) ** 4 + ((yy - 0.54 * H) / (0.30 * H)) ** 4))[..., None]
    return _WIN[(H, W)]


def flow_mag(v, a, method='dis', window=False, smooth=0):
    if abs(a - 1.0) < 1e-6:
        return v
    if method == 'dis':
        h = flows_to_ref(v)
    else:
        ref = np.clip(v.mean(0), 0, 255).astype(np.uint8)   # Farneback variant: blurrier mean-image reference
        h = flows_to_ref(v, ref, 'fb')
    if smooth:
        h = np.stack([cv2.GaussianBlur(x, (0, 0), smooth) for x in h])
    if window:
        h = h * mouth_window(*v.shape[1:])
    return warp_scale(v, h, a)


def eul_mag(v, a, sigma=0.0):
    x = v.astype(np.float32)
    d = x - x.mean(0, keepdims=True)
    if sigma > 0:
        d = np.stack([cv2.GaussianBlur(f, (0, 0), sigma) for f in d])
    return np.clip(x + (a - 1.0) * d, 0, 255).astype(np.uint8)


def change_rate(v, r):
    """Play r times faster: resample in time with linear interpolation between neighbouring frames."""
    if abs(r - 1.0) < 1e-6:
        return v
    n = max(8, int(round(len(v) / r)))
    pos = np.linspace(0, len(v) - 1, n)
    i0 = np.floor(pos).astype(int); i1 = np.minimum(i0 + 1, len(v) - 1); w = (pos - i0)[:, None, None].astype(np.float32)
    return np.clip(v[i0] * (1 - w) + v[i1] * w + 0.5, 0, 255).astype(np.uint8)


def interp_frames(v, pos):
    """Frames at fractional positions `pos` by motion-compensated interpolation: both neighbours are warped along
    the optical flow between them to the wanted instant and cross-faded. Unlike picking the nearest frame (uneven
    motion) or cross-fading unwarped frames (ghosting), moving lips stay sharp and move evenly."""
    H, W = v.shape[1:]; g = _grid(H, W)
    out = np.empty((len(pos), H, W), np.uint8); cache = {}
    for k, p in enumerate(pos):
        i = int(min(np.floor(p), len(v) - 2)); w = float(p - i)
        if w < 0.02: out[k] = v[i]; continue
        if w > 0.98: out[k] = v[i + 1]; continue
        if i not in cache:
            cache.clear()
            cache[i] = (_dis().calc(v[i], v[i + 1], None), _dis().calc(v[i + 1], v[i], None))   # a(x) ~ b(x+f), b(x) ~ a(x+fb)
        f, fb = cache[i]
        # a point seen at y in the in-between frame sits at y - w f in a and at y - (1-w) fb in b (flow taken at y)
        a = cv2.remap(v[i], g[..., 0] - w * f[..., 0], g[..., 1] - w * f[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        b = cv2.remap(v[i + 1], g[..., 0] - (1 - w) * fb[..., 0], g[..., 1] - (1 - w) * fb[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        out[k] = np.clip((1 - w) * a.astype(np.float32) + w * b + 0.5, 0, 255).astype(np.uint8)
    return out


def change_rate_mc(v, r):
    if abs(r - 1.0) < 1e-6:
        return v
    n = max(8, int(round(len(v) / r)))
    return interp_frames(v, np.linspace(0, len(v) - 1, n))


def frame_motion(v, smooth=2):
    """Per-frame motion energy: mean absolute change of the mouth region to the next frame (cheap, no flow)."""
    w = mouth_window(*v.shape[1:])[..., 0]
    x = v.astype(np.float32)
    d = (np.abs(np.diff(x, axis=0)) * w).mean((1, 2))
    d = np.concatenate([d[:1], d])
    if smooth:
        k = np.ones(2 * smooth + 1) / (2 * smooth + 1)
        d = np.convolve(np.pad(d, smooth, mode='edge'), k, mode='valid')
    return d


def change_rate_motion(v, r, lam=0.7, nearest=False):
    """Play r times faster, but take the time out of where the mouth is still (holds, pauses) rather than uniformly:
    the clock advances by (1-lam) + lam * motion/mean(motion) per frame. lam=0 is uniform resampling."""
    m = frame_motion(v)
    step = (1 - lam) + lam * m / max(float(m.mean()), 1e-6)
    clock = np.concatenate([[0.0], np.cumsum(step[1:])])
    n = max(8, int(round(len(v) / r)))
    pos = np.interp(np.linspace(0, clock[-1], n), clock, np.arange(len(v)))
    if nearest:
        return v[np.round(pos).astype(int)]
    i0 = np.floor(pos).astype(int); i1 = np.minimum(i0 + 1, len(v) - 1); w = (pos - i0)[:, None, None].astype(np.float32)
    return np.clip(v[i0] * (1 - w) + v[i1] * w + 0.5, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- label-free motion statistics
MOUTH = (slice(28, 84), slice(16, 80))   # rows, cols of the crop where the lips are (crop is centred on the mouth)


def motion_stats(v, h=None):
    """Amplitude: RMS displacement (pixels) of the mouth region from the clip's reference frame.
    Rate: RMS frame-to-frame velocity / RMS displacement about the clip mean - for a sinusoid this is its angular
    frequency per frame, whatever the amplitude; multiplied by 25/(2 pi) it reads as Hz."""
    h = flows_to_ref(v) if h is None else h
    m = h[:, MOUTH[0], MOUTH[1]]
    m = m - m.mean(0, keepdims=True)
    amp = float(np.sqrt((m ** 2).sum(-1).mean()))
    vel = np.diff(m, axis=0)
    rate = float(np.sqrt((vel ** 2).sum(-1).mean()) / max(amp, 1e-6)) * 25 / (2 * math.pi)
    return amp, rate


# ---------------------------------------------------------------- chains
REF_STATS = {}     # filled from silent_ref.json: LRS3 voiced medians of amplitude and rate


def ref_stats():
    if not REF_STATS:
        p = os.path.join(EVAL, 'silent_ref.json')
        REF_STATS.update(json.load(open(p)))
    return REF_STATS


def parse(chain):
    ops = []
    for part in [p for p in (chain or '').split('+') if p and p != 'none']:
        k, _, a = part.partition(':')
        ops.append((k, float(a) if a else None))
    return ops


def apply_pixel(v, chain):
    """Apply the pixel-domain ops of a chain; returns (clip, [model-side ops])."""
    inside = []
    for k, a in parse(chain):
        if k == 'flow': v = flow_mag(v, a)
        elif k == 'fb': v = flow_mag(v, a, 'fb')
        elif k == 'flowm': v = flow_mag(v, a, window=True, smooth=1.5)
        elif k == 'fbm': v = flow_mag(v, a, 'fb', window=True)
        elif k == 'eul': v = eul_mag(v, a)
        elif k == 'eulb': v = eul_mag(v, a, 2.0)
        elif k == 'rate': v = change_rate(v, a)
        elif k == 'ratenn': v = v[np.round(np.linspace(0, len(v) - 1, max(8, int(round(len(v) / a))))).astype(int)]
        elif k == 'ratemc': v = change_rate_mc(v, a)
        elif k == 'mrate': v = change_rate_motion(v, a)
        elif k == 'mrate1': v = change_rate_motion(v, a, lam=1.0)
        elif k in ('auto', 'autoamp', 'autorate'):
            v = auto_normalise(v, amp=k != 'autorate', rate=k != 'autoamp', strength=a if a else 1.0)
        elif k in ('feat', 'cmvn', 'net', 'nrate'): inside.append((k, a))
        else: raise ValueError(k)
    return v, inside


def auto_normalise(v, amp=True, rate=True, strength=1.0, lim_a=(0.6, 2.5), lim_r=(0.6, 1.8)):
    """Label-free: bring the clip's motion amplitude and rate to the voiced reference (LRS3 medians).
    strength in (0,1] shrinks the correction in the log domain (1: full match)."""
    s = ref_stats()
    A, R = motion_stats(v)
    if rate:
        r = float(np.clip((s['rate'] / max(R, 1e-6)) ** strength, *lim_r))
        v = change_rate(v, r)
    if amp:
        a = float(np.clip((s['amp'] / max(A, 1e-6)) ** strength, *lim_a))
        v = flow_mag(v, a)
    return v


# ---------------------------------------------------------------- model
class Reader:
    """Main Auto-AVSR model alone. encode() with optional feature-space ops; CTC greedy and beam decoding."""

    def __init__(self, beam=10, threads=1, light=False):
        """light: encoder and CTC head only (no decoder, no language model): about half the memory, CTC decoding only."""
        torch.set_num_threads(threads)
        from hush.recognizer import Recognizer, B
        if light:
            import argparse
            from espnet.nets.pytorch_backend.e2e_asr_transformer import E2E
            rec = Recognizer.__new__(Recognizer)
            args = json.load(open(f'{B}/models/LRS3_V_WER19.1/model.json')); args = args if isinstance(args, dict) else args[2]
            units = os.path.join(os.path.dirname(EVAL), 'pipelines', 'tokens', 'unigram5000_units.txt')
            rec.token_list = ['<blank>'] + [w.split()[0] for w in open(units).read().splitlines()] + ['<eos>']
            rec.model = E2E(len(rec.token_list), argparse.Namespace(**args))
            sd = torch.load(f'{B}/models/LRS3_V_WER19.1/model.pth', map_location='cpu', mmap=True)
            rec.model.decoder = None                       # weights stay file-backed (mmap + assign): ~0.5 GB private memory
            rec.model.load_state_dict({k: v for k, v in sd.items() if not k.startswith('decoder.')}, assign=True)
            rec.model.eval()
            self.rec = rec
            import gc, ctypes
            gc.collect()
            try: ctypes.CDLL('libc.so.6').malloc_trim(0)   # give the freshly-initialised (now replaced) weights back
            except OSError: pass
        else:
            self.rec = Recognizer(beam=beam)
        self.feat_ref = None

    @torch.no_grad()
    def frontend(self, v):
        x = self.rec.normalize(v)
        return self.rec.model.encoder.frontend(x.unsqueeze(0))       # (1,T,512)

    @torch.no_grad()
    def encode(self, v, inside=()):
        enc = self.rec.model.encoder
        f = self.frontend(v)
        for k, a in inside:
            if k == 'net':
                if getattr(self, 'corrector', None) is None:
                    import silent_corrector
                    self.corrector = silent_corrector.load()
                f = self.corrector(f)
                continue
            mu = f.mean(1, keepdim=True)
            if k == 'feat':
                f = mu + a * (f - mu)
            elif k == 'cmvn':
                if self.feat_ref is None:
                    self.feat_ref = torch.load(f'{DATA}/feat_ref.pt')
                sd = f.std(1, keepdim=True).clamp_min(1e-4)
                g = (self.feat_ref['std'] / sd).clamp(0.5, 3.0) ** a
                f = mu + g * (f - mu)
        x = enc.embed(f)
        x, _ = enc.encoders(x, None)
        if isinstance(x, tuple): x = x[0]
        if enc.normalize_before: x = enc.after_norm(x)
        return x.squeeze(0)

    @torch.no_grad()
    def ctc(self, e, full=False):
        """Greedy CTC text and a confidence (mean log-prob of the best path). full=True also returns the number of
        tokens and the mean log-prob over the frames where a token (not blank) wins."""
        lp = self.rec.model.ctc.log_softmax(e.unsqueeze(0)).squeeze(0)
        best = lp.argmax(-1); mx = lp.max(-1).values
        toks, prev = [], 0
        for b in best.tolist():
            if b != 0 and b != prev: toks.append(b)
            prev = b
        text = ''.join(self.rec.token_list[i] for i in toks).replace('▁', ' ').strip()
        ent = float(-(lp.exp() * lp).sum(-1).mean())
        if full:
            nb = best != 0
            return text, float(mx.mean()), ent, len(toks), float(mx[nb].mean()) if nb.any() else -9.0
        return text, float(mx.mean()), ent

    def token_rate(self, v, inside=()):
        """Tokens per second of video (25 fps) in a first greedy CTC pass: a label-free speaking-rate estimate."""
        ntok = self.ctc(self.encode(v, inside), full=True)[3]
        return ntok / (len(v) / 25.0)

    def beam(self, e):
        nb = self.rec.decode(e, 1)
        if not nb: return '', -99.0
        return nb[0]['text'], nb[0]['score'] / max(1, nb[0]['ntok'] + 1)


# ---------------------------------------------------------------- scoring
def norm_text(t):
    return ' '.join(''.join(c for c in t.upper() if c.isalpha() or c in " '").split())


def word_errs(ref, hyp):
    a, b = norm_text(ref).split(), norm_text(hyp).split(); d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (x != y))
    return d[-1], len(a)


def corpus_wer(errs, words):
    return float(np.sum(errs)) / max(1, float(np.sum(words)))


def paired(errs_a, errs_b, words, n_boot=10000, seed=0):
    """WER(b) - WER(a) in points with a 95% paired bootstrap interval over sentences, and better/worse counts for b."""
    ea, eb, w = map(np.asarray, (errs_a, errs_b, words))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(w), (n_boot, len(w)))
    d = (eb[idx].sum(1) - ea[idx].sum(1)) / w[idx].sum(1) * 100
    return dict(diff=round(float((eb.sum() - ea.sum()) / w.sum() * 100), 2), lo=round(float(np.percentile(d, 2.5)), 2),
                hi=round(float(np.percentile(d, 97.5)), 2), better=int((eb < ea).sum()), worse=int((eb > ea).sum()))
