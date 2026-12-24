"""`r6_activity_silent.py record` end to end without a person: spoken CREMA-D sentences as camera video (sound never read), the mouth
held still where the // is, SPACE pressed by a script. Everything else is the real thing: face tracking, both detectors, the app's takes and
crops, the lip models, joining, the printed block. It shows that the test runs; its verdict says nothing about silent speech.

  python eval/r6_activity_standin.py [sentences, default 34] [speakers, default 1015,1048]
"""
import os, sys, tempfile, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, cv2
from eval import e2e_harness as H, r6_activity_silent as S, r6_join as J

LEAD = S.QUIET_S + 2.0


class Video:
    """Frames one after another at 30 a second, as hush.capture.VideoFileCamera gives them; a picture is only made when it is asked for."""
    def __init__(self, frames, fps): self.f, self.fps, self.i, self.done = frames, fps, 0, False
    def read(self, seq=0):
        if self.i >= len(self.f): self.done = True; return seq, 0.0, None
        self.i += 1; return self.i, (self.i - 1) / self.fps, self.f[self.i - 1].copy()


def build(n, sps):
    al, r = J.align('test'), np.random.default_rng(5); out, P, press, fps = [], [], [], None; keys = [k for sp in sps for k in J.clips(sp) if k in al]
    def add(k, hold):
        nonlocal fps
        fr, f = H._read(f'{H.CREMAD}/{k}.flv'); fps = fps or f; a = al[k]; w = a['words']; words = J.SENT[k.split('_')[1]].split()
        if not out: out.extend(H._rest(fr, k, int(LEAD * fps), fps, False, max(0.0, a['on'] - 0.3)))
        if hold and len(w) >= 4 and len(w) == len(words):
            j = int(r.integers(1, len(w) - 1)); b = int(np.clip(round((w[j - 1][2] + w[j][1]) / 2 * fps), 3, len(fr) - 3)); out.extend(fr[:b + 1] + [fr[b]] * int(r.uniform(1.0, 2.0) * fps) + fr[b + 1:]); text = ' '.join(words[:j]) + ' // ' + ' '.join(words[j:])
        else: out.extend(fr); text = ' '.join(words)
        return fr, len(out) / fps - (len(fr) / fps - a['off']), text, a
    i = 0
    while len(P) < n:
        kind = ('inside', 'inside', 'between', 'plain')[len(P) % 4]; k = keys[i % len(keys)]; i += 1; fr, off, text, a = add(k, kind == 'inside')
        if kind == 'inside' and '//' not in text: kind = 'plain'
        if kind == 'between':
            out.extend(H._rest(fr, k, int(0.9 * fps), fps, True, a['off'] + 0.3)); k = keys[i % len(keys)]; i += 1; fr, off, t2, a = add(k, False); text += ' // ' + t2
        P.append((kind, text)); press.append(off + 0.3); out.extend(H._rest(fr, k, int((S.REST_S + 1.0) * fps), fps, True, a['off'] + 0.3))
    return out, fps, P, press


if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 34; sps = (sys.argv[2] if len(sys.argv) > 2 else '1015,1048').split(',')
    S.OWN = tempfile.mkdtemp(prefix='hush-standin-') + '/session'; frames, fps, P, press = build(n, sps); cam = Video(frames, fps); todo = [0.5] + press; shots = []
    print(f'{len(frames) / fps:.0f} s of stand-in video, {fps:.0f} frames a second', flush=True)

    def screen(frame, lm, title, text, note):
        t = (cam.i - 1) / fps; show, S.cv2.imshow, wait = S.cv2.imshow, lambda w, x: shots.append((title, x)) if not shots or shots[-1][0] != title else None, S.cv2.waitKey; S.cv2.waitKey = lambda d: -1
        try: S.window(frame, lm, title, text, note)
        finally: S.cv2.imshow, S.cv2.waitKey = show, wait
        if len(shots) > 6: shots.pop()
        if todo and t >= todo[0]: todo.pop(0); return ord(' ')
        return -1
    t = time.time(); S.own_session(cam, screen, P); print(f'took {time.time() - t:.0f} s; kept: {len(os.listdir(S.OWN))} files, {sum(os.path.getsize(f"{S.OWN}/{f}") for f in os.listdir(S.OWN)) / 1e6:.1f} MB')
    if os.environ.get('SHOTS'): [cv2.imwrite(f"{os.environ['SHOTS']}/screen{i}.png", x) for i, (_, x) in enumerate(shots)]
    import shutil; shutil.rmtree(os.path.dirname(S.OWN))
