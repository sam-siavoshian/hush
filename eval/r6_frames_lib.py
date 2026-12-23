"""Shared by the r6_frames scripts: 25 fps streams cut out of ~60 fps crops, encoder cache, a beam search in which any
number of (model, stream) members vote, word errors and paired bootstrap intervals."""
import argparse, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
import numpy as np
D = '/home/user/data/fps'; RATE = 60000 / 1001
_seg = {}


def seg(name):
    if name not in _seg:
        if len(_seg) > 6: _seg.clear()
        z = np.load(f'{D}/win/{name}.npz'); _seg[name] = {k: z[k] for k in ('full', 'app60', 'app30')}
    return _seg[name]


def pick(n, k0, k1, phase=0.0, stride=1, fps=25.0):
    """Frame numbers of ticks (k + phase) / fps, k0 <= k < k1, nearest among every stride-th of n frames at RATE."""
    ix = np.arange(0, n, stride); t = (np.arange(k0, k1) + phase) / fps
    return ix[np.clip(np.floor(t * RATE / stride + .5).astype(int), 0, len(ix) - 1)]


def sharpness(F):
    """energy of the Laplacian of the middle of each crop: falls with motion blur and focus, rises with noise"""
    import cv2
    return np.array([cv2.Laplacian(f[16:80, 16:80], cv2.CV_32F).var() for f in F])


def sharpest(F, i):
    """for each chosen frame, the sharpest of itself and its two neighbours, never going back in time"""
    v = sharpness(F); out = []
    for a in i:
        near = [b for b in (a, a - 1, a + 1) if 0 <= b < len(F) and (not out or b > out[-1])] or [a]
        out.append(max(near, key=lambda b: v[b]))
    return np.array(out)


def between(a, b, w):
    """a picture w of the way from crop a to crop b: both pushed along the optical flow, then blended"""
    import cv2
    f = lambda p, q: cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(p, q, None)
    y, x = np.mgrid[0:96, 0:96].astype(np.float32); ab, ba = f(a, b), f(b, a)
    A = cv2.remap(a, x - w * ab[..., 0], y - w * ab[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    B = cv2.remap(b, x - (1 - w) * ba[..., 0], y - (1 - w) * ba[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return np.clip((1 - w) * A.astype(np.float32) + w * B + .5, 0, 255).astype(np.uint8)


def mend(F, k, t, how, limit=.08):
    """25 fps crops at times t (frames of F) when only pictures k arrived. Gaps up to `limit` seconds: nearest picture.
    Longer ones: blend = weighted mean of the pictures on either side, flow = between(), out = ticks without a picture
    within 20 ms are left out of the clip. true = the pictures the camera missed (a check of this code, not a repair)."""
    out = []
    for u in t:
        j = np.searchsorted(k, u); a, b = k[max(j - 1, 0)], k[min(j, len(k) - 1)]; near = a if u - a <= b - u else b
        if (b - a) / RATE <= limit + 1e-6: out.append(F[near]); continue
        if how == 'true': out.append(F[min(int(u + .5), len(F) - 1)]); continue
        w = float(np.clip((u - a) / (b - a), 0, 1))
        if how == 'out':
            if abs(near - u) / RATE <= .02: out.append(F[near])
        elif how == 'blend': out.append(np.clip((1 - w) * F[a] + w * F[b].astype(np.float32) + .5, 0, 255).astype(np.uint8))
        else: out.append(between(F[a], F[b], w))
    return np.stack(out)


def stream(c, name):
    """One 25 fps clip (T, 96, 96) of sentence c. Names: p0, p.5, p.333 (phase in ticks, from all 60 frames);
    h0, h.5 (the same from a 30 fps camera: every second frame); app60, app30 (hush.roi.mouth_crops itself);
    f.5 (made up: mean of the frames at 0 and 1); r15:0 (camera of 15 fps, nearest frame); s = sharpest of the nearest frame and its neighbours; jp0, jh0 (60 / 30 fps
    camera that loses one frame in ten), w30:.25 / d30:.25 / w30:z / d30:z (webcam that repeats or skips pictures), /~blend /~flow /~out /~true = its long gaps mended, jp15/! the same with stamps up to 15 ms late; suffix /x2 = crop moved 2 px, /b = each frame averaged with the one before."""
    s = seg(c['seg']); base, *mod = name.split('/'); F = s['full']; n = len(F)
    if base in ('app60', 'app30'): x = s[base][c['k0']:c['k1']]
    elif base[0] in 'ph': i = pick(n, c['k0'], c['k1'], float(base[1:]), 2 if base[0] == 'h' else 1); x = F[i]
    elif base[0] == 'f':   # made-up frame between two 25 fps frames half a tick away on either side: same computation, no new information
        g = [F[pick(n, c['k0'], c['k1'], float(base[1:]) + o)].astype(np.uint16) for o in (-.5, .5)]; x = ((g[0] + g[1] + 1) // 2).astype(np.uint8)
    elif base[0] == 'r':
        r, ph = base[1:].split(':'); t = (np.arange(c['k0'], c['k1']) + float(ph)) / 25; g = np.round(np.arange(0, n / RATE, 1 / float(r)) * RATE).astype(int); g = g[g < n]
        i = g[np.abs(t[:, None] * RATE - g[None]).argmin(1)]; x = F[i]
    elif base == 's': i = sharpest(F, pick(n, c['k0'], c['k1'])); x = F[i]
    elif base[0] == 'j':   # webcam with uneven gaps: every frame up to N ms late, one in ten lost; the true times are known
        rng = np.random.default_rng(c['k0']); tm = np.arange(n) / RATE; st = 1 if base[1] == 'p' else 2; ix = np.arange(0, n, st); ix = ix[rng.random(len(ix)) > .1]
        tm = tm[ix] + (rng.random(len(ix)) * float(base[2:]) / 1000 if '!' in mod else 0); i = ix[np.abs((np.arange(c['k0'], c['k1']) / 25)[:, None] - tm[None]).argmin(1)]; x = F[i]
    elif base[0] in 'wd':   # 30 fps webcam that fails to bring a new picture: w repeats the old one under a new time, d brings nothing
        q = base.split(':')[1]; g = np.arange(0, n, 2); rng = np.random.default_rng(c['k0'])
        new = (np.arange(len(g)) + rng.integers(30)) % 30 >= 6 if q == 'z' else rng.random(len(g)) >= float(q)   # z: stuck for 0.2 s once a second
        new[0] = True; t = np.arange(c['k0'], c['k1']) / 25 * RATE
        if base[0] == 'd': k = g[new]; i = k[np.abs(t[:, None] - k[None]).argmin(1)]
        else: last = np.maximum.accumulate(np.where(new, np.arange(len(g)), 0)); i = g[last[np.abs(t[:, None] - g[None]).argmin(1)]]
        x = F[i]; fix = [m[1:] for m in mod if m[0] == '~']
        if fix: x = mend(F, g[new], t, fix[0])
    for m in mod:
        if m[0] == '~': continue
        if m == 'b': x = ((F[i].astype(np.uint16) + F[np.maximum(i - 1, 0)] + 1) // 2).astype(np.uint8)
        elif m[0] in 'xy': x = np.roll(x, int(m[1:]), axis=2 if m[0] == 'x' else 1)
    return np.ascontiguousarray(x)


def words_err(ref, hyp):
    r, h = ref.split(), hyp.split(); d = np.arange(len(h) + 1)
    for i, a in enumerate(r, 1):
        p, d[0] = d[0], i
        for j, b in enumerate(h, 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (a != b))
    return int(d[-1])


def join(t):
    """the spelling fix the app applies"""
    import re
    return re.sub(r'\bTO (DAY|MORROW|NIGHT)\b', r'TO\1', t)


def boot(ea, eb, n, spk=None, B=10000, seed=0):
    """WER a - WER b in points, 95% interval; resamples speakers if given, else sentences"""
    ea, eb, n = map(np.asarray, (ea, eb, n)); rng = np.random.default_rng(seed)
    if spk is not None:
        u, inv = np.unique(spk, return_inverse=True); ea, eb, n = (np.bincount(inv, v) for v in (ea, eb, n))
    i = rng.integers(0, len(n), (B, len(n))); d = 100 * (ea[i] - eb[i]).sum(1) / n[i].sum(1)
    return 100 * (ea - eb).sum() / n.sum(), *np.percentile(d, [2.5, 97.5])


class Enc:
    """Encoder outputs per (clip, stream, model), cached on disk in full precision (half precision moved scores
    by 0.03 and changed some sentences)."""
    def __init__(self, rec): self.rec = rec; os.makedirs(f'{D}/enc', exist_ok=True)

    def __call__(self, c, name, m):
        import torch
        f = f"{D}/enc/{c['seg']}_{c['k0']}_{c['k1']}_{name.replace('/', '+')}_{m}.npy"
        if os.path.exists(f): return torch.from_numpy(np.load(f))
        with torch.no_grad():
            e = self.rec._run_encoder(self.rec.models()[m], self.rec.normalize(stream(c, name)))
        np.save(f, e.numpy()); return e


    def merged(self, c, names, m, align):
        """Front-end (ResNet) features of all streams brought to the first one's times and averaged, then the conformer."""
        import torch
        from hush.stream import frontend, encoder_tail
        E = self.rec.models()[m].encoder
        with torch.no_grad(): return encoder_tail(E, torch.stack([align(frontend(E, stream(c, n)), n) for n in names]).mean(0)[None])[0]


class Vote:
    """Beam search over any members [(model number, weight)]; weights add up to 1 and share the app's decoder (0.9) and
    CTC (0.1) weights as hush/ensemble.py does for two models."""
    def __init__(self, rec, members):
        from espnet.nets.batch_beam_search import BatchBeamSearch
        from hush.ensemble import OwnInputDecoder, OwnInputCTC
        from hush.fast import speed_up
        b = rec.beam_search; w = {k: v for k, v in b.weights.items() if k not in ('decoder', 'ctc', 'decoder2', 'ctc2')}
        sc = {k: v for k, v in b.scorers.items() if k in w}; self.own = []
        import copy; used = set()
        for i, (m, share) in enumerate(members):
            M = rec.models()[m]; dec = M.decoder
            if m in used:   # hush/fast.py keeps one clip's keys and values per decoder: a second stream gets its own copy
                dec = copy.deepcopy(dec, {id(p): p for p in dec.parameters()})
                for l in dec.decoders:   # copied bound methods still point at the original layer: bind them anew
                    l.src_attn.__dict__.pop('forward', None); l.src_attn.__dict__.pop('_plain_forward', None)
                speed_up(argparse.Namespace(decoder=dec))
            used.add(m); d, c = OwnInputDecoder(dec), OwnInputCTC(M.ctc, M.eos); self.own.append((d, c))
            sc[f'decoder{i or ""}'], w[f'decoder{i or ""}'] = d, .9 * share; sc[f'ctc{i or ""}'], w[f'ctc{i or ""}'] = c, .1 * share
        self.rec = rec
        self.bs = BatchBeamSearch(beam_size=b.beam_size, vocab_size=b.n_vocab, weights=w, scorers=sc, sos=b.sos, eos=b.eos, token_list=b.token_list, pre_beam_score_key='full').eval()

    def __call__(self, encs):
        import torch
        with torch.no_grad():
            for (d, c), e in zip(self.own, encs): d.x, c.x = e if isinstance(e, tuple) else (e, e)   # (what the decoder attends to, CTC's input)
            h = self.bs(self.own[0][1].x)
        return [(self.rec.tokens_to_text(x.yseq.tolist()), float(x.score)) for x in h[:10]]


def recognizer(beam=20):
    from hush.recognizer import Recognizer
    from hush.ensemble import SECOND_MODEL
    r = Recognizer(beam=beam, second_model=SECOND_MODEL, quantize=True); assert r.voting; return r
