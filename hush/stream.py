"""Read the video while it is being mouthed: mouth crops and the encoders' ResNet front-ends are computed frame by
frame during the take, so after the talk key is released only the conformer layers (and the last few frames) are
left before the beam search.

Why this is possible (checked in the code, not assumed):

* The encoder is Conv3dResNet -> linear -> conformer layers (espnet Encoder.forward). The front-end is
  Conv3d(1, 64, kernel (5, 7, 7), stride (1, 2, 2), padding (2, 3, 3), no bias), BatchNorm3d, Swish,
  MaxPool3d((1, 3, 3)) - temporal kernel 1 -, then a 2-D ResNet-18 trunk on every frame separately (batch-norm in
  eval mode is a fixed per-channel scale and shift, so frames never mix). Front-end output t therefore depends on
  the normalized crops t-2 .. t+2 only, with zero frames standing in for crops outside the clip. That is 64% of the
  encoder's multiply-adds (20.6 of 32.2 billion for a 2.6 s sentence, eval/accel_estimate.py). Only the conformer
  layers need the whole clip.
* A crop (hush/roi.py) depends only on its camera frame and its smoothed landmarks: the 25 fps tick it belongs to
  (nearest camera frame by timestamp; final once a later frame has arrived), and the landmarks of up to 6 ticks on
  each side (interpolated across frames without a face; the 6 ticks before the end of a take are averaged over
  fewer frames). So crop i is final about 6 ticks (0.24 s) after it was filmed, except near the end of the take.

Correct by construction, not by bookkeeping: every crop made during the take is stored under the exact inputs it
was made from (the camera frame object and the bytes of its smoothed landmarks); every front-end row under the
crops it was made from (ids of crops t-2 .. t+2, or "clip edge"). When the take ends, the crops are computed the
offline way (hush.roi.mouth_crops) except that a crop whose inputs match a stored one is taken from the store, and
the same for front-end rows. Whatever differs - the last frames, a take shortened by hands-free mode, the edges of
pieces a long take is split into, landmarks that changed because a face reappeared - is simply recomputed. So crops
are bit-identical to the offline ones. Front-end rows are the same computation on fewer frames at a time, and
PyTorch's CPU convolutions (oneDNN) do not always round alike for different batch sizes: a row can differ from the
whole-clip one by about 1e-7, as much as running with a different thread count does. Calls on fewer than 8 frames
did so often on this project's x86 machine, so the stream never calls the front-end on fewer than MIN_FRAMES
frames. With the stream's own chunk sizes, both encoders' outputs were bit-identical on 300 LRS3 clips
(eval/stream_parity.py); forced into chunks of 1-3 rows, 1 clip in 10 differed by float rounding (up to 5e-5 at the
encoder output), which reordered a few near-tied alternatives but kept the best text. Another CPU (a Mac's) may
round batches differently: eval/stream_parity.py checks it there; tests/test_stream.py allows 1e-5.

Steady crops (steady=True, hush.roi.steady_offset; off by default): the crop above is only looked at, to measure how far
the picture jumped; the crop that is read is cut again, moved by an average over 20 crops on each side. It is final
STEADY_REACH + 6 = 26 ticks (1.04 s) after it was filmed instead of 6, so the last second of a take is cut again and goes
through the front-end after the key is released. The crops are still exactly the offline ones.

Scope: the plain PyTorch encoders on the CPU (what the app uses on a Mac and on this machine). An encoder that
hush/accel.py runs with another engine (ONNX Runtime, Core ML, buckets on the Mac GPU), or that sits on the GPU,
runs whole as before: the stream does not compute its front-end at all. `--no-stream` turns all of this off.
"""
import threading, time

import numpy as np
import torch

from hush import roi
from hush.roi import crop_mouth, interpolate, resample_to_25fps, smoothed_landmarks

WINDOW = 12          # hush.roi.mouth_crops window_margin: landmarks are averaged over WINDOW // 2 ticks each side
LOOK = WINDOW // 2
K = 2                # half the temporal kernel of the front-end's 3-D convolution (kernel 5, padding 2)
MIN_CHUNK = 4        # front-end rows per call during the take (fewer rows per call cost more per row)
MIN_FRAMES = 8       # frames per front-end call at least (extra neighbours are computed and dropped): on this
                     # project's x86 CPU, calls on fewer than 8 frames rounded differently (1e-7) from whole clips
MAX_CHUNK = 12       # ... and at most this many, so the end of a take never waits long for the stream worker
CROP_UNIT = 8        # crops per unit of work between checks for the end of the take
EDGE = -1            # crop id standing for the 3-D convolution's zero padding beyond the clip


def streamable(encoder):
    """An espnet Encoder with the Conv3dResNet front-end and a plain linear embedding (both Auto-AVSR models)."""
    from espnet.nets.pytorch_backend.backbones.conv3d_extractor import Conv3dResNet
    from espnet.nets.pytorch_backend.transformer.subsampling import Conv2dSubsampling
    return (isinstance(getattr(encoder, 'frontend', None), Conv3dResNet)
            and not isinstance(getattr(encoder, 'embed', None), Conv2dSubsampling)
            and hasattr(encoder, 'encoders') and hasattr(encoder, 'normalize_before'))


def frontend(encoder, crops):
    """crops (n, 96, 96) uint8 -> front-end output (n, 512), with zero padding at both ends as in a whole clip."""
    from hush.recognizer import Recognizer
    x = Recognizer.normalize(crops)                    # (1, n, 88, 88), exactly as Recognizer.encode
    return encoder.frontend(x.unsqueeze(0))[0]         # input (B=1, C=1, T, H, W), as Encoder.forward gets it


def encoder_tail(encoder, feats):
    """The rest of espnet Encoder.forward after the front-end: feats (1, T, 512) -> (1, T, D)."""
    xs = encoder.embed(feats)
    xs, _ = encoder.encoders(xs, None)
    if isinstance(xs, tuple):
        xs = xs[0]
    if encoder.normalize_before:
        xs = encoder.after_norm(xs)
    return xs


def window_keys(ids):
    """Per frame, the ids of the crops its front-end output depends on (EDGE beyond the clip)."""
    n = len(ids)
    return [tuple(ids[t + d] if 0 <= t + d < n else EDGE for d in range(-K, K + 1)) for t in range(n)]


def runs(positions):
    """Sorted positions -> [(start, end)] of consecutive runs."""
    out = []
    for p in positions:
        if out and p == out[-1][1]:
            out[-1][1] = p + 1
        else:
            out.append([p, p + 1])
    return [tuple(r) for r in out]


def stream_encoders(rec):
    """The encoders whose front-ends are worth computing during the take: plain PyTorch on the CPU, used for
    decoding (the second model only while it votes), not handed to a faster engine by hush/accel.py."""
    out = []
    try:
        for m in rec.models() if rec.voting else [rec.model]:
            e = m.encoder
            if next(e.parameters()).device.type != 'cpu' or not streamable(e):
                continue
            if getattr(rec, 'accel', None) is not None and rec.accel.chosen.get(id(e)) is not None:
                continue
            out.append(e)
    except Exception:  # not a Recognizer as we know it: crops only
        return []
    return out


class TakeStream:
    """One take. push() camera items (t, gray, landmarks) as they arrive (camera thread); the Streamer's worker
    turns them into crops and front-end rows; mouth_crops() and features() (decoding thread) finish the job."""

    def __init__(self, rec, items, cond, encoders=None, steady=False):
        self.rec, self.cond, self.steady = rec, cond, steady
        self.raw, self.steps, self.cut = [], [], []   # steady: crop ids of the crops looked at, their steps, their (frame, landmarks)
        self.items = list(items)
        self.encoders = stream_encoders(rec) if encoders is None else list(encoders)
        self.version = getattr(rec, 'weights_version', 0)
        self.lock = threading.Lock()     # held by whoever computes (worker during the take, decoder after it)
        self.closed = False
        self.seen = 0                    # items looked at by the last crop scan
        self.crop_ids = {}               # (id(frame), smoothed landmark bytes, offset bytes) -> crop id
        self.crops = []                  # crop id -> (96, 96) uint8
        self.frames = []                 # crop id -> the camera frame it was cut from
        self.order = []                  # crop ids of ticks 0, 1, 2 ... made during the take
        self.fe = {id(e): {} for e in self.encoders}     # encoder -> {window key: (512,) row}
        self.fe_done = {id(e): 0 for e in self.encoders}  # ticks whose front-end rows the worker made
        self.ids = None                  # crop ids of the final crops (mouth_crops)
        # crops / front-end rows of the final clip that were made during the take; seconds the worker computed
        self.stats = dict(crops_streamed=0, crops=0, rows_streamed=0, rows=0, busy_s=0.0)

    # ---- camera thread
    def push(self, item):
        with self.cond:
            if not self.closed and not (self.items and self.items[-1] is item):  # a take started on it holds it
                self.items.append(item)
                self.cond.notify_all()

    def pending(self):
        return not self.closed and len(self.items) != self.seen

    # ---- worker thread
    def work(self):
        """Do units of work until there is none left or the take has ended."""
        with torch.no_grad():
            while True:
                with self.lock:
                    if self.closed:
                        return
                    t = time.perf_counter()
                    did = self._unit()
                    self.stats['busy_s'] += time.perf_counter() - t
                    if not did:
                        return

    def _unit(self):
        n_items = len(self.items)
        if self._stream_crops(n_items):
            return True
        self.seen = n_items
        if getattr(self.rec, 'weights_version', 0) != self.version:  # new weights: the rows would be thrown away
            return False
        for e in self.encoders:
            done, ready = self.fe_done[id(e)], len(self.order) - K   # row t needs crops up to t + K
            if ready - done >= MIN_CHUNK:
                self._rows(e, self.order, done, min(ready, done + MAX_CHUNK))
                self.fe_done[id(e)] = min(ready, done + MAX_CHUNK)
                return True
        return False

    def _stream_crops(self, n_items):
        """Make up to CROP_UNIT crops that are final already. Returns whether it made any."""
        items = self.items[:n_items]
        if len(items) < 2:
            return False
        ts = np.array([it[0] for it in items], dtype=np.float64)
        sel = resample_to_25fps(ts)
        rel = ts - ts[0]
        # tick k has picked its nearest camera frame for good once a frame at or after its time has arrived
        final = int((np.searchsorted(rel, np.arange(len(sel)) / 25.0) < len(rel)).sum())
        lms = [items[sel[k]][2] for k in range(final)]
        valid = [k for k, l in enumerate(lms) if l is not None]
        if not valid:
            return False
        last = valid[-1]                       # interpolated landmarks are final up to the last face seen
        ready = min(final, last + 1) - LOOK    # crop i averages ticks up to i + LOOK
        start = len(self.raw) if self.steady else len(self.order)
        if ready <= start:
            return False
        lm = np.stack(interpolate(lms))
        for i in range(start, min(ready, start + CROP_UNIT)):
            sm = smoothed_landmarks(lm, i, WINDOW, T=1 << 30)   # the take goes on past i + LOOK
            c = self._crop(items[sel[i]][1], sm)[0]
            if self.steady:
                self.raw.append(c); self.cut.append((items[sel[i]][1], sm)); self.steps.append(self._step(i))
            else:
                self.order.append(c)
        if self.steady:
            for i in range(len(self.order), len(self.raw) - roi.STEADY_REACH):
                self.order.append(self._crop(*self.cut[i], roi.steady_offset(self.steps, i))[0])
        return True

    def _step(self, i, ids=None):
        ids = self.raw if ids is None else ids
        return roi.steady_step(self.crops[ids[i - 1]], self.crops[ids[i]]) if i else (0.0, 0.0)

    def _crop(self, frame, smoothed, offset=None):
        """-> (crop id, was it stored). Keys hold the frame's identity: the stream keeps every frame it keyed
        alive, so an equal id is the same frame."""
        key = (id(frame), smoothed.tobytes(), None if offset is None else offset.tobytes())
        cid = self.crop_ids.get(key)
        if cid is not None:
            return cid, True
        self.frames.append(frame)  # keeps the id taken
        self.crops.append(np.ascontiguousarray(crop_mouth(frame, smoothed, offset=offset)))
        cid = self.crop_ids[key] = len(self.crops) - 1
        return cid, False

    def _rows(self, encoder, ids, a, b):
        """Front-end rows of ticks a..b-1 of a clip whose crop ids are ids, computed from crops a-2 .. b+1 (and
        more neighbours, up to MIN_FRAMES). Where those run past an end of ids, the convolution's zero padding stands
        in, as for the whole clip. (During the take ids is the take so far and b + 2 <= len(ids): only the start of
        the take is an edge.)"""
        lo, hi = max(0, a - K), min(len(ids), b + K)
        if hi - lo < MIN_FRAMES:
            lo = max(0, hi - MIN_FRAMES); hi = min(len(ids), lo + MIN_FRAMES)
        out = frontend(encoder, np.stack([self.crops[c] for c in ids[lo:hi]]))
        keys = window_keys(ids[lo:hi])
        cache = self.fe[id(encoder)]
        for t in range(a, b):
            cache[keys[t - lo]] = out[t - lo]
        return out

    # ---- decoding thread
    def finish(self):
        """End of the take: stop the worker (waits for its current unit, a few tens of ms at most)."""
        with self.cond:
            self.closed = True
        with self.lock:
            pass

    def mouth_crops(self, frames_gray, landmarks):
        """Exactly hush.roi.mouth_crops(frames_gray, landmarks, steady=self.steady), reusing the crops made during the take."""
        self.finish()
        lm = interpolate(landmarks)
        if lm is None:
            self.ids = None
            return None
        lm = np.stack(lm)
        T = len(frames_gray)
        ids, hits = [], 0
        for i, frame in enumerate(frames_gray):
            cid, hit = self._crop(frame, smoothed_landmarks(lm, i, WINDOW, T))
            ids.append(cid); hits += hit
        if self.steady:
            same = next((i for i, (a, b) in enumerate(zip(ids, self.raw)) if a != b), min(len(ids), len(self.raw)))
            steps = self.steps[:same] + [self._step(i, ids) for i in range(same, T)]
            ids, hits = [], 0
            for i, frame in enumerate(frames_gray):
                cid, hit = self._crop(frame, smoothed_landmarks(lm, i, WINDOW, T), roi.steady_offset(steps, i))
                ids.append(cid); hits += hit
        self.ids = ids
        self.stats.update(crops_streamed=hits, crops=T)
        return np.stack([self.crops[c] for c in ids])

    def features(self, s=0, e=None):
        """For the piece crops[s:e] of the last mouth_crops(): a function encoder -> its front-end output (n, 512),
        or None for an encoder the stream does not cover (Recognizer.encode then runs it whole). None if the
        encoder weights changed since the take began (a personal model was loaded)."""
        if self.ids is None or not self.encoders or getattr(self.rec, 'weights_version', 0) != self.version:
            return None
        ids = self.ids[s:e]

        def get(encoder):
            cache = self.fe.get(id(encoder))
            if cache is None or len(ids) == 0:
                return None
            keys = window_keys(ids)
            missing = [t for t, k in enumerate(keys) if k not in cache]
            for a, b in runs(missing):
                self._rows(encoder, ids, a, b)
            self.stats['rows_streamed'] += len(keys) - len(missing); self.stats['rows'] += len(keys)
            return torch.stack([cache[k] for k in keys])
        return get


class Streamer:
    """The app's stream worker: one thread, one take at a time."""

    def __init__(self, rec, steady=False):
        self.rec, self.steady = rec, steady
        self.cond = threading.Condition()
        self.take = None
        threading.Thread(target=self._loop, daemon=True, name='hush-stream').start()

    def begin(self, items):
        """A take starts with these camera items (the pre-roll). Returns its TakeStream. Crops are made during
        the take in any case; front-end rows only for the encoders stream_encoders() picks (maybe none)."""
        take = TakeStream(self.rec, items, self.cond, steady=self.steady)
        with self.cond:
            if self.take is not None:
                self.take.closed = True
            self.take = take
            self.cond.notify_all()
        return take

    def end(self, take):
        """The take is over (its frames are queued for decoding, or dropped)."""
        if take is None:
            return
        with self.cond:
            take.closed = True
            if self.take is take:
                self.take = None

    def _loop(self):
        try:
            from hush import tune
            tune.apply_threads()  # the decoding thread's count: front-end rows then round the same way
        except Exception:
            pass
        while True:
            with self.cond:
                while self.take is None or not self.take.pending():
                    self.cond.wait()
                take = self.take
            try:
                take.work()
            except Exception as e:  # the decoding thread recomputes whatever is missing
                print('Reading while you mouth stopped for this sentence:', e, flush=True)
                with self.cond:
                    take.closed = True
