"""Shared plumbing for the boundary experiments (eval/bound_*): how much word error comes from WHERE a clip is cut.

Data (all real video, nothing synthetic):
  CREMA-D  180 single takes, 15 speakers x 12 sentences, 480x360 at 30 fps. Each take has the speaker at rest
           before (median 0.6 s) and after (0.8 s) the sentence. The takes of one speaker played one after another
           are a continuous stream with ~1.4 s of rest between sentences.
  MEAD     3 actors x (50 tune + 50 test) takes, 720p at 30 fps. Takes start right at the first sound and end
           ~0.25 s after the last one, so the only real video before a sentence is the tail of the take recorded
           before it (kept for up to 1 s).
Oracle boundaries are the audio onset and offset of the sentence (eval/bound_align.py).

A Stream is consecutive camera frames with landmarks and timestamps, as hush/app.py's step() sees them; cut()
turns a time span of it into the model's input exactly as the app does (resample to 25 fps, hush.roi.mouth_crops).
N frames always means 25 fps model frames (40 ms each).
"""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

DATA = '/home/user/data/bound'
TAKES = f'{DATA}/takes'
EVAL = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(EVAL, 'bound_results.log')
FRAME = 0.04
MEAD_ACTORS = ('M007', 'W040', 'M005')


def log(s):
    s = s if isinstance(s, str) else json.dumps(s)
    print(s, flush=True)
    with open(LOG, 'a') as f:
        f.write(s + '\n')


# ---------------------------------------------------------------- clips
_ALIGN = None


def align():
    global _ALIGN
    if _ALIGN is None:
        _ALIGN = json.load(open(f'{DATA}/align.json'))
    return _ALIGN


def cremad_clips():
    """[(key, ref)] sorted; the speaker is key[:4]."""
    import glob
    from eval.roi_common import SENT
    return [(os.path.basename(f)[:-4], SENT[os.path.basename(f).split('_')[1]]) for f in sorted(glob.glob('/home/user/data/cremad/*.flv'))]


def mead_clips(part):
    """part 'tune' or 'test' (the frozen split of /home/user/data/selfadapt/splits: test, and the first 50 of pool)."""
    out = []
    for a in MEAD_ACTORS:
        sp = json.load(open(f'/home/user/data/selfadapt/splits/{a}.json'))
        keys = sp['test'] if part == 'test' else sp['pool'][:50]
        out += [(k, sp['text'][k]) for k in keys]
    return out


def half(key):
    """'tune' or 'test'. CREMA-D: by speaker (every other one). MEAD: the frozen split."""
    if key[0] in 'MW':
        raise ValueError('MEAD halves come from mead_clips()')
    speakers = sorted({k[:4] for k, _ in cremad_clips()})
    return 'tune' if speakers.index(key[:4]) % 2 == 0 else 'test'


def balanced(clips, speaker=lambda k: k[:4]):
    """The same clips ordered so that every prefix has all speakers and, for CREMA-D, a mix of sentences
    (decoding is slow on the shared test machine: a run may be stopped early and still be balanced)."""
    by = {}
    for c in clips:
        by.setdefault(speaker(c[0]), []).append(c)
    sps = sorted(by); n = max(len(v) for v in by.values()); out = []
    for j in range(n):
        for i, sp in enumerate(sps):
            v = by[sp]
            if j < len(v):
                out.append(v[(j + i) % len(v)] if len(v) == n else v[j])
    return out


def all_clips():
    """[(key, ref, dataset, half)] for every clip that has a cached take."""
    out = [(k, r, 'cremad', half(k)) for k, r in cremad_clips()]
    for part in ('tune', 'test'):
        out += [(k, r, 'mead', part) for k, r in mead_clips(part)]
    return [c for c in out if os.path.exists(f'{TAKES}/{c[0]}.npz')]


def prev_key(k):
    return k[:-3] + '%03d' % (int(k[-3:]) - 1)


# ---------------------------------------------------------------- streams
class Stream:
    """frames: list of HxW uint8 in one coordinate system; lms: list of (68,2) float64 or None; ts: seconds.
    sents: [dict(key, ref, on, off)] in stream time. cuts: times where two takes were joined."""
    def __init__(self):
        self.frames, self.lms, self.ts, self.sents, self.cuts = [], [], [], [], []
        self.cut_idx = set()   # first frame of every joined take
        self.t_end = 0.0

    def add(self, patch, lm, fps, key=None, ref=None, on=None, off=None):
        t0 = self.t_end
        if self.frames:
            self.cuts.append(t0); self.cut_idx.add(len(self.frames))
        for i in range(len(patch)):
            self.frames.append(patch[i])
            self.lms.append(None if np.isnan(lm[i]).any() else lm[i].astype(np.float64))
            self.ts.append(t0 + i / fps)
        self.t_end = t0 + len(patch) / fps
        if key is not None:
            self.sents.append(dict(key=key, ref=ref, on=t0 + on, off=t0 + off, t0=t0, t1=self.t_end))
        return t0

    def done(self):
        self.ts = np.array(self.ts)
        return self

    def index(self, t0, t1):
        """Camera frames whose timestamp lies in [t0, t1] (half a frame of tolerance)."""
        return np.flatnonzero((self.ts >= t0 - 1e-6) & (self.ts <= t1 + 1e-6))

    def cut(self, t0, t1):
        """Model input for the span, as hush/app.py makes it. -> (T,96,96) uint8 or None"""
        return crops_of(self, self.index(t0, t1))


def crops_of(stream, idx):
    from hush.roi import mouth_crops, resample_to_25fps
    if len(idx) < 3:
        return None
    sel = resample_to_25fps(stream.ts[idx])
    return mouth_crops([stream.frames[idx[i]] for i in sel], [stream.lms[idx[i]] for i in sel])


def load_take(key):
    z = np.load(f'{TAKES}/{key}.npz')
    return {k: z[k] for k in z.files}


def unit(key, ref, context=True):
    """The take with the real video around it. CREMA-D: the speaker's previous and next take (whole). MEAD: the
    last second of the take recorded before it. -> Stream with one sentence (stream.sents[0]) plus
    stream.rest_before / rest_after: seconds of speech-free video available on each side."""
    al = align(); s = Stream(); z = load_take(key); fps = float(z['fps'])
    if key[0] in 'MW':
        rest_b = 0.0
        if context and len(z['pre_patch']):
            s.add(z['pre_patch'], z['pre_lm'], fps)
            # how much of the tail of the previous take is after its last word
            pk = prev_key(key); n = len(z['pre_patch'])
            tail_start = float(z['pre_n']) / fps - n / fps   # time in the previous take where the kept tail starts
            rest_b = max(0.0, n / fps - max(0.0, al[pk]['off'] - tail_start)) if pk in al else 0.0
        a = al[key]
        s.add(z['patch'], z['lm'], fps, key, ref, a['on'], a['off'])
        se = s.sents[0]
        s.rest_before = rest_b + a['on']; s.rest_after = s.t_end - se['off']
    else:
        ks = [k for k, _ in cremad_clips() if k[:4] == key[:4]]; i = ks.index(key)
        rest_b = rest_a = 0.0
        if context and i > 0:
            p = load_take(ks[i - 1]); s.add(p['patch'], p['lm'], float(p['fps']))
            rest_b = len(p['patch']) / float(p['fps']) - al[ks[i - 1]]['off']
        a = al[key]
        s.add(z['patch'], z['lm'], fps, key, ref, a['on'], a['off'])
        se = s.sents[0]
        take_end = s.t_end
        if context and i + 1 < len(ks):
            nx = load_take(ks[i + 1]); s.add(nx['patch'], nx['lm'], float(nx['fps']))
            rest_a = al[ks[i + 1]]['on']
        s.rest_before = rest_b + a['on']; s.rest_after = rest_a + (take_end - se['off'])
    return s.done()


def cremad_stream(speaker, rest_s=None):
    """All 12 takes of one speaker, one after another: continuous video with real rest between sentences
    (median 1.2 s from the end of one sentence's sound to the start of the next).
    rest_s: a user who waits for each sentence to be typed pauses longer than that, so every take's rest after
    the sentence is lengthened to rest_s seconds by playing its own last rest frames (the stillest 3 to 10)
    backwards and forwards. Real frames with real landmark jitter and no jump; the only place in
    these experiments where video is repeated."""
    al = align(); s = Stream()
    for k, ref in cremad_clips():
        if k[:4] == speaker and os.path.exists(f'{TAKES}/{k}.npz'):
            z = load_take(k); fps = float(z['fps']); patch, lm = z['patch'], z['lm']
            n = len(patch); off = al[k]['off']
            if rest_s is not None and n / fps - off < rest_s:
                # the stillest run of 3-10 frames that ends on the take's last frame (and starts after the sound)
                from hush.quality import lip_motion
                mot = lip_motion([None if np.isnan(l).any() else l for l in lm])
                k_max = int(np.clip(n - np.ceil((off + 0.3) * fps), 3, 10))
                k_rest = min(range(3, k_max + 1), key=lambda k: (round(float(mot[n - k + 1:].mean()), 4), -k))
                src = list(range(n - k_rest, n)); loop = src[-2::-1] + src[1:]      # b-1 .. a, a+1 .. b, repeated
                need = int(np.ceil((rest_s - (n / fps - off)) * fps))
                ext = [loop[i % len(loop)] for i in range(need)]
                patch = np.concatenate([patch, patch[ext]]); lm = np.concatenate([lm, lm[ext]])
            s.add(patch, lm, fps, k, ref, al[k]['on'], off)
    return s.done()


# ---------------------------------------------------------------- recognizer
def make_rec(beam=20, threads=2, ensemble=True, quantize=True):
    """The app's recognizer (two models voting, beam 20, 8-bit decoders), with the weights file-backed so the
    process stays small (mmap + assign, as eval/selfadapt_lib does)."""
    import torch
    torch.set_num_threads(threads)
    orig_load, orig_lsd = torch.load, torch.nn.Module.load_state_dict

    def load(*a, **k):
        k.setdefault('mmap', True)
        try:
            return orig_load(*a, **k)
        except Exception:
            k.pop('mmap'); return orig_load(*a, **k)

    def lsd(self, sd, strict=True, assign=False):
        try:
            return orig_lsd(self, sd, strict=strict, assign=True)
        except Exception:
            return orig_lsd(self, sd, strict=strict)
    torch.load, torch.nn.Module.load_state_dict = load, lsd
    try:
        from hush.recognizer import Recognizer
        from hush.ensemble import SECOND_MODEL
        rec = Recognizer(beam=beam, second_model=SECOND_MODEL if ensemble else None, quantize=quantize)
    finally:
        torch.load, torch.nn.Module.load_state_dict = orig_load, orig_lsd
    from eval.roi_common import trim
    trim()
    return rec


def word_errors(ref, hyp):
    from eval.roi_common import word_errors as we
    import re
    hyp = re.sub(r'\bTO MORROW\b', 'TOMORROW', hyp.upper())   # the app joins it too (hush/llm.py)
    return we(ref, hyp)


class Results:
    """Append-only jsonl of decodes, keyed by (clip, condition); a rerun skips what is there."""
    def __init__(self, name):
        self.path = f'{DATA}/res_{name}.jsonl'; self.d = {}
        if os.path.exists(self.path):
            for line in open(self.path):
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                self.d[(r['key'], r['cond'])] = r

    def has(self, key, cond):
        return (key, cond) in self.d

    def put(self, key, cond, **r):
        r = dict(key=key, cond=cond, **r); self.d[(key, cond)] = r
        with open(self.path, 'a') as f:
            f.write(json.dumps(r) + '\n')
        return r

    def get(self, key, cond):
        return self.d.get((key, cond))


def decode(rec, crops, ref):
    """-> dict(hyp, err, nw, T, sec, conf, score). An unusable clip (None / under 10 frames) reads as nothing."""
    from hush import quality
    nw = len(ref.split())
    if crops is None or len(crops) < 10:
        return dict(hyp='', err=nw, nw=nw, T=0 if crops is None else len(crops), sec=0.0, conf=-9.0, score=-99.0)
    t = time.time()
    nb = rec(crops, nbest=1)
    sec = time.time() - t
    hyp = nb[0]['text'] if nb else ''
    e, n = word_errors(ref, hyp)
    return dict(hyp=hyp, err=e, nw=n, T=len(crops), sec=round(sec, 3), conf=round(quality.confidence(nb[0]), 4) if nb else -9.0,
                score=round(nb[0]['score'], 3) if nb else -99.0)


# ---------------------------------------------------------------- statistics
def wer(rows):
    e = sum(r['err'] for r in rows); n = sum(r['nw'] for r in rows)
    return 100.0 * e / max(1, n)


def paired(a, b, n_boot=10000, seed=0):
    """b against a on the same clips: (difference in WER points, CI low, CI high, sentences better, worse)."""
    ea = np.array([r['err'] for r in a]); eb = np.array([r['err'] for r in b]); nw = np.array([r['nw'] for r in a])
    rng = np.random.default_rng(seed); idx = rng.integers(0, len(nw), (n_boot, len(nw)))
    d = (eb[idx].sum(1) - ea[idx].sum(1)) / nw[idx].sum(1) * 100
    return (float((eb.sum() - ea.sum()) / nw.sum() * 100), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)),
            int((eb < ea).sum()), int((eb > ea).sum()))


def fmt_paired(a, b):
    d, lo, hi, better, worse = paired(a, b)
    return f'{wer(b):5.1f}%  {d:+5.1f} [{lo:+5.1f}, {hi:+5.1f}]  better/worse {better}/{worse}'


# ---------------------------------------------------------------- the app's boundary logic, replayed on a Stream
def handsfree_segments(stream, act, preroll=18, min_take_s=0.6, tail_s=None, on_frame=None):
    """Replay hush/app.py step() in --handsfree mode over the stream. -> [dict(i0, i1, t_start, t_stop, t_active)]
    i0..i1 are the camera frames of the take (inclusive): `preroll` frames up to the start event, through the frame
    before the stop event. tail_s (a fix under test): keep only tail_s seconds after the last frame with lip
    movement instead of the whole wait. Takes the app drops ('discard', under min_take_s) are returned with
    dropped=True. Joins between takes are hidden from the segmenter (see feed)."""
    out, rec, i0 = [], False, 0
    n = len(stream.ts)
    for i in range(n):
        t = float(stream.ts[i])
        ev = feed(act, stream, i)
        if on_frame is not None:
            on_frame(i, act)
        if ev == 'start' and not rec:
            rec, i0, t_start = True, max(0, i - preroll + 1), t
        elif ev in ('stop', 'discard') and rec:
            rec = False
            out.append(_seg(stream, i0, i - 1, t_start, t, act.t_last_active, ev == 'discard', min_take_s, tail_s))
    if rec:  # end of the video: the app stops the take there
        out.append(_seg(stream, i0, n - 1, t_start, float(stream.ts[-1]), act.t_last_active, False, min_take_s, None))
    return out


def feed(act, stream, i):
    """One frame into MouthActivity. Where two takes were joined the face jumps, which a camera never shows:
    the segmenter is not shown that one frame-to-frame difference."""
    if i in stream.cut_idx:
        act.prev = None
    return act.update(stream.lms[i], float(stream.ts[i]))


def _seg(stream, i0, i1, t_start, t_stop, t_active, discard, min_take_s, tail_s):
    if tail_s is not None:
        while i1 > i0 + 2 and stream.ts[i1] > t_active + tail_s + 1e-6:
            i1 -= 1
    dropped = discard or i1 - i0 < 1 or stream.ts[i1] - stream.ts[i0] < min_take_s
    return dict(i0=int(i0), i1=int(i1), t_start=t_start, t_stop=t_stop, t_active=float(t_active), dropped=bool(dropped))


def read_take(rec, stream, idx):
    """hush/app.py _crops() + _recognize() for the camera frames idx: face-coverage check, resampling, cropping,
    long takes cut at pauses. -> dict(hyp, T, sec, conf, pieces, read: frames given to the model)"""
    from hush import quality
    from hush.roi import mouth_crops, resample_to_25fps
    sel = resample_to_25fps(stream.ts[idx])
    lms = [stream.lms[idx[i]] for i in sel]
    if quality.face_coverage(lms) < 0.6:
        return dict(hyp='', T=len(sel), sec=0.0, conf=-9.0, pieces=0)
    crops = mouth_crops([stream.frames[idx[i]] for i in sel], lms)
    if crops is None:
        return dict(hyp='', T=len(sel), sec=0.0, conf=-9.0, pieces=0)
    pieces = [crops[a:b] for a, b in quality.read_spans(lms)]   # (until the pause fix: np.split at quality.split_points)
    t = time.time()
    nbs = [rec(p, nbest=1) for p in pieces if len(p) >= 10]
    sec = time.time() - t
    nbs = [nb for nb in nbs if nb and nb[0]['text']]
    return dict(hyp=' '.join(nb[0]['text'] for nb in nbs), T=len(crops), sec=round(sec, 3), read=sum(len(p) for p in pieces),
                conf=round(min([quality.confidence(nb[0]) for nb in nbs], default=-9.0), 4), pieces=len(pieces))


def sentence_errors(refs, hyp_words):
    """Word errors of a running transcript against the sentences that were said, per sentence: one alignment of
    all hypothesis words to all reference words; an inserted word counts for the sentence it falls in (or the next
    one, between sentences). -> [errors per sentence]"""
    import re
    hyp = re.sub(r'\bTO MORROW\b', 'TOMORROW', ' '.join(hyp_words).upper()).split()
    ref = [w for r in refs for w in r.split()]
    owner = [i for i, r in enumerate(refs) for _ in r.split()]
    R, H = len(ref), len(hyp)
    d = np.zeros((R + 1, H + 1), np.int32); d[:, 0] = np.arange(R + 1); d[0, :] = np.arange(H + 1)
    for i in range(1, R + 1):
        for j in range(1, H + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]))
    err = [0] * len(refs); i, j = R, H
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i, j] == d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            err[owner[i - 1]] += int(ref[i - 1] != hyp[j - 1]); i -= 1; j -= 1
        elif i > 0 and d[i, j] == d[i - 1, j] + 1:
            err[owner[i - 1]] += 1; i -= 1
        else:
            err[owner[min(i, R - 1)]] += 1; j -= 1
    return err
