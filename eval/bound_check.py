"""Check that the replays used in the boundary experiments cut takes exactly as hush/app.py does now: the real
Hush.step / start / release / stop are run over CREMA-D streams (landmarks from the cache instead of MediaPipe)
and the camera frames of every take are compared with eval/bound_lib.handsfree_segments and eval/bound_ptt.take.

  python eval/bound_check.py
"""
import sys, os, queue, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from eval import bound_lib as L, bound_ptt
from hush import app as happ
from hush.segmenter import MouthActivity


class Cached:
    """Stands in for MediaPipe: the stream's cached landmarks, frame by frame."""
    def __init__(self, stream):
        self.s, self.i = stream, -1

    def track(self, rgb, t_ms=None):
        self.i += 1
        return self.s.lms[self.i], None


def app_for(stream, handsfree):
    h = happ.Hush.__new__(happ.Hush)
    h.a = argparse.Namespace(video='', post_roll=happ.POST_ROLL_S, handsfree=handsfree)
    h.lm = Cached(stream); h.act = MouthActivity() if handsfree else None
    h.recording = False; h.key_down = False; h.stop_at = None
    h.buf = []; h.preroll = []; h.jobs = queue.Queue(); h.dark_frames = 0; h.train = None
    h.status = 'ready'; h.warn = ''; h.warn_until = 0
    h.say = lambda *a, **k: None
    return h


def frames_of(h, stream):
    out = []
    while not h.jobs.empty():
        fr = h.jobs.get_nowait()
        out.append([int(np.argmin(np.abs(stream.ts - f[0]))) for f in fr])
    return out


if __name__ == '__main__':
    blank = np.zeros((8, 8, 3), np.uint8); bad = n = 0
    for sp in sorted({k[:4] for k, _ in L.cremad_clips()})[:5]:
        # hands-free: one stream per speaker, no joins shown to the app either (one take at a time)
        for k, ref in [c for c in L.cremad_clips() if c[0][:4] == sp][:4]:
            s = L.unit(k, ref, context=False)
            h = app_for(s, True)
            for i in range(len(s.ts)):
                h.step(float(s.ts[i]), blank)
            if h.recording: h.stop()     # the video ends: the app stops the take there
            got = frames_of(h, s)
            want = [list(range(g['i0'], g['i1'] + 1)) for g in
                    L.handsfree_segments(s, MouthActivity(), preroll=happ.PRE_ROLL_HF, tail_s=happ.TAIL_S) if not g['dropped']]
            n += 1; bad += got != want
            if got != want and '-v' in sys.argv: print('hands-free', k, [(g[0], g[-1], len(g)) for g in got], [(g[0], g[-1], len(g)) for g in want])
            # push-to-talk: key pressed and let go at the frames the timing model gives
            cond = f'rand/{happ.PRE_ROLL}/{round(happ.POST_ROLL_S * 30)}'
            dp, dr = bound_ptt.timing(k, 'rand'); se = s.sents[0]
            press, release = se['on'] + dp, max(se['off'] + dr, se['on'] + dp + 0.3)
            ip = int(np.searchsorted(s.ts, press + 1e-6) - 1); ir = int(np.searchsorted(s.ts, release + 1e-6) - 1)
            if ip < 0:      # the key would go down before this take's video starts
                continue
            h = app_for(s, False)
            for i in range(len(s.ts)):
                h.step(float(s.ts[i]), blank)
                if i == ip: h.start()
                if i == ir: h.release()
            if h.recording: h.stop()
            got = frames_of(h, s)
            s.rest_before, s.rest_after = se['on'], s.t_end - se['off']
            want = bound_ptt.take(s, k, cond)[0].tolist()
            n += 1; bad += (got[0] if got else []) != want
            if (got[0] if got else []) != want and '-v' in sys.argv: print('push-to-talk', k, ip, ir, [(g[0], g[-1], len(g)) for g in got], (want[0], want[-1], len(want)))
    L.log(f'\n== replay check: {n - bad} of {n} takes have exactly the frames hush/app.py records '
          f'(pre-roll {happ.PRE_ROLL} / {happ.PRE_ROLL_HF}, post-roll {happ.POST_ROLL_S} s, tail {happ.TAIL_S} s)')
