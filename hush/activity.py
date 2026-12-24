"""Is the person in view mouthing words, and is the sentence over? A small learned detector that runs next to the
camera, used in hands-free mode with --mouth-detector learned; the default is the hand-made rule of hush/segmenter.py.

Everything here is causal and works on 25 ticks a second whatever the camera delivers. The same code makes the inputs
for training (eval/r6_activity_*.py) and live, so the two cannot drift apart. No sound is used anywhere: sound only made
the training labels."""
import collections, os
import numpy as np

# blendshapes (MediaPipe's own order is alphabetical in our caches) that say something about the mouth
BS_NAMES = ('jawForward', 'jawLeft', 'jawOpen', 'jawRight', 'mouthClose', 'mouthDimpleLeft', 'mouthDimpleRight', 'mouthFrownLeft',
            'mouthFrownRight', 'mouthFunnel', 'mouthLeft', 'mouthLowerDownLeft', 'mouthLowerDownRight', 'mouthPressLeft',
            'mouthPressRight', 'mouthPucker', 'mouthRight', 'mouthRollLower', 'mouthRollUpper', 'mouthShrugLower',
            'mouthShrugUpper', 'mouthSmileLeft', 'mouthSmileRight', 'mouthStretchLeft', 'mouthStretchRight',
            'mouthUpperUpLeft', 'mouthUpperUpRight')
POINTS = list(range(48, 68)) + [8]        # lips and chin
N_LM = 4 * len(POINTS) + 6
N_BS = 2 * len(BS_NAMES)
FPS = 25.0
SCALE_KEEP = 0.9


class Features:
    """One tick after another: landmarks (68, 2) in pixels (None: no face) and mouth blendshapes (27,) -> a vector.
    Lips and chin in a frame fixed to the eyes and nose, in units of the face's size; how they moved since the last
    tick; and what tells jitter from movement: the mouth's size in pixels, head turn, head movement."""

    def __init__(self):
        self.scale = None; self.prev = None; self.prev_nose = None; self.prev_bs = None; self.last = None

    def cut(self):
        """The next tick does not follow from this one (another take was joined on): no movement across it."""
        self.prev = self.prev_nose = self.prev_bs = None

    def step(self, lm, bs=None):
        if lm is None or not np.isfinite(lm[0, 0]):
            self.cut()
            out = np.zeros(N_LM + N_BS, np.float32) if self.last is None else self.last.copy()
            n = len(POINTS); out[2 * n:4 * n] = 0; out[4 * n + 4] = 0; out[4 * n + 5] = 0; out[N_LM + N_BS // 2:] = 0
            return out
        le, re, nose = lm[36], lm[45], lm[33]
        ex = re - le; size = float(np.hypot(*ex)); up = (le + re) / 2 - nose
        s = float(np.sqrt(size ** 2 + up @ up)) + 1e-6
        # a new face, or the camera moved: start over rather than drift there
        if self.scale is None or abs(np.log(s / self.scale)) > 0.3: self.scale = s; self.cut()
        self.scale = SCALE_KEEP * self.scale + (1 - SCALE_KEEP) * s
        c, d = ex / (size + 1e-6); R = np.array([[c, d], [-d, c]])
        if self.prev_nose is not None and np.hypot(*(nose - self.prev_nose)) > 0.5 * self.scale: self.cut()
        p = ((lm[POINTS] - nose) @ R.T / self.scale).ravel()
        dp = np.zeros_like(p) if self.prev is None else p - self.prev
        head = 0.0 if self.prev_nose is None else float(np.hypot(*(nose - self.prev_nose))) / self.scale
        width = float(np.hypot(*(lm[54] - lm[48]))); inner = float(np.hypot(*(lm[66] - lm[62])))
        turn = float((nose - (le + re) / 2) @ R[0] / self.scale)
        self.prev, self.prev_nose = p, nose.copy()
        b = np.zeros(len(BS_NAMES)) if bs is None or not np.isfinite(bs[0]) else np.asarray(bs, np.float64)
        db = np.zeros_like(b) if self.prev_bs is None else b - self.prev_bs
        self.prev_bs = b
        out = np.concatenate([2 * p, 25 * dp, [np.log(width / 60), 2 * inner / (width + 1e-6), 2 * turn, 10 * min(head, 0.3), 1.0, 1.0], 2 * b, 8 * db])
        self.last = out.astype(np.float32)
        return self.last.copy()


class Ticker:
    """Camera frames (any rate, real timestamps) -> 25 ticks a second, by interpolating between the last two frames."""

    def __init__(self):
        self.t0 = None; self.k = 0; self.prev = None

    def push(self, t, lm, bs=None):
        """-> [(tick time, landmarks or None, blendshapes or None)] that are now known."""
        lm = None if lm is None or not np.isfinite(lm[0, 0]) else np.asarray(lm, np.float64)
        if self.t0 is None or (self.prev is not None and t - self.prev[0] > 1.0):   # first frame, or the camera stalled
            self.t0, self.k, self.prev = t, 1, (t, lm, bs)
            return [(t, lm, bs)]
        pt, pl, pb = self.prev; out = []
        while self.t0 + self.k / FPS <= t + 1e-9:
            q = self.t0 + self.k / FPS; a = (q - pt) / max(t - pt, 1e-9)
            if lm is None or pl is None:
                l, b = (lm, bs) if a >= 0.5 else (pl, pb)
            else:
                l = pl + a * (lm - pl); b = bs if bs is None or pb is None else pb + a * (np.asarray(bs) - pb)
            out.append((q, l, b)); self.k += 1
        self.prev = (t, lm, bs)
        return out


def tick_features(lm, bs, ts, cuts=()):
    """A whole recording: lm (T, 68, 2), nan where no face; bs (T, 27); ts seconds -> (ticks, features).
    cuts: camera frames where another take was joined on."""
    tk, f, out, times = Ticker(), Features(), [], []
    cuts = set(cuts)
    for i in range(len(lm)):
        if i in cuts: f.cut()
        for q, l, b in tk.push(float(ts[i]), lm[i], None if bs is None else bs[i]):
            out.append(f.step(l, b)); times.append(q)
    return np.array(times), np.array(out, np.float32).reshape(-1, N_LM + N_BS)


class TinyGRU:
    """The network in plain numpy: standardise, one linear layer, one GRU layer (PyTorch's equations), one output."""

    def __init__(self, w):
        self.w = {k: np.asarray(v, np.float32) for k, v in w.items()}
        self.n = self.w['gru.bias_ih_l0'].size // 3; self.d = self.w['mu'].size
        self.h = np.zeros(self.n, np.float32)

    def step(self, x):
        w, n = self.w, self.n
        x = np.clip((x[:self.d] - w['mu']) / w['sd'], -6, 6)
        z = np.maximum(w['inp.weight'] @ x + w['inp.bias'], 0)
        i = w['gru.weight_ih_l0'] @ z + w['gru.bias_ih_l0']; g = w['gru.weight_hh_l0'] @ self.h + w['gru.bias_hh_l0']
        r = 1 / (1 + np.exp(-(i[:n] + g[:n]))); u = 1 / (1 + np.exp(-(i[n:2 * n] + g[n:2 * n])))
        self.h = (1 - u) * np.tanh(i[2 * n:] + r * g[2 * n:]) + u * self.h
        return float(w['out.weight'][0] @ self.h + w['out.bias'][0])


class LearnedActivity:
    """Same interface as hush.segmenter.MouthActivity: update() -> 'start', 'stop', 'discard' or None; t_last_active.
    on, off: log-odds of speaking above which a take starts / goes on. start_s: how long it has to last to start one.
    stop_after_s: the wait after the last tick of speaking.
    rest: the stop threshold follows the user's own resting face. While no take runs the log-odds are remembered (not
    the last half second before a take: that is the mouth getting ready). A take goes on while the log-odds are more
    than `rest` above the 95th percentile of those, but at least `off` and at most `on`. The start threshold stays: a
    higher one cut the first words off (eval/r6_activity_results.log). None: fixed thresholds."""
    REST_S, REST_KEEP_S, GONE_S = 3.0, 20.0, 0.3
    PRE_ROLL = 30   # camera frames the app keeps from before 'start' (the rule: 18). This detector is surer and so later: with 18
    #                 frames a take had a median 0.39 s of video before the first sound (the rule 0.85) and first words were lost

    def __init__(self, weights, on=1.0, off=0.0, start_s=0.12, stop_after_s=0.8, min_len_s=0.4, rest=None):
        self.net = TinyGRU(weights); self.feat = Features(); self.tick = Ticker()
        self.on, self.off, self.start_s, self.stop_after_s, self.min_len_s = on, off, start_s, stop_after_s, min_len_s
        self.rest = rest; self.idle = collections.deque(maxlen=int(self.REST_KEEP_S * FPS)); self.off_now = off
        self.active = False; self.t_start = self.t_last_active = 0.0; self.t_on = None; self.logit = -9.0; self.gone = 10 ** 6   # ticks without a face; none seen yet

    prev = property(lambda self: None, lambda self, v: self.feat.cut())   # as MouthActivity: hides a join (tests)

    def update(self, lm68, t, bs=None):
        ev = None
        for q, l, b in self.tick.push(t, lm68, bs):
            z = self.net.step(self.feat.step(l, b)); self.gone = 0 if l is not None else self.gone + 1
            if self.gone > self.GONE_S * FPS: z = -9.0   # no face: not speaking (the network would keep its last opinion)
            self.logit = z
            ev = self._decide(z, q) or ev
            if self.rest is not None and not self.active and l is not None:
                self.idle.append(z)
        return ev

    def _decide(self, z, q):
        if not self.active:
            if z < self.on: self.t_on = None; return None
            if self.t_on is None: self.t_on = q
            if q - self.t_on < self.start_s - 1e-6: return None
            self.active, self.t_start, self.t_last_active = True, self.t_on, q
            if self.rest is not None:
                for _ in range(min(len(self.idle), int(0.5 * FPS))): self.idle.pop()
                if len(self.idle) >= self.REST_S * FPS:
                    self.off_now = float(np.clip(np.percentile(self.idle, 95) + self.rest, self.off, max(self.off, self.on)))
            return 'start'
        if z > self.off_now:
            self.t_last_active = q
        elif q - self.t_last_active > self.stop_after_s:
            self.active = False; self.t_on = None
            return 'stop' if self.t_last_active - self.t_start >= self.min_len_s else 'discard'
        return None


WEIGHTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'activity_weights.npz')


def make_activity(args=None, wait_for_commas=False):
    """The detector for hands-free mode. With the app's arguments: what --mouth-detector says, the movement rule unless
    `learned` was asked for. Without arguments (experiments, tests): the learned one. The rule too if the weights are
    missing or unusable. wait_for_commas: training mode, where a sentence may have pauses in it."""
    from hush.segmenter import MouthActivity
    if args is None or getattr(args, 'mouth_detector', 'rule') == 'learned':
        try:
            with np.load(WEIGHTS) as z:
                act = LearnedActivity({k: z[k] for k in z.files}, stop_after_s=1.3 if wait_for_commas else 0.7, rest=0.0)
            act.net.step(np.zeros(N_LM + N_BS, np.float32)); act.net.h[:] = 0
            return act
        except Exception as e:
            print('Learned mouth detector not used:', e, '- using the movement rule')
    return MouthActivity(stop_after_s=1.3) if wait_for_commas else MouthActivity()
