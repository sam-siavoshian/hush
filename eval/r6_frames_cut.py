"""Sentences in the windows: Whisper large-v3-turbo (local, 8-bit) with word times -> one JSON line per sentence that lies
inside one unbroken look at one face, plus how well the lips' opening follows the sound (voice-over and listeners fail).
  python eval/r6_frames_cut.py --threads 2          (resumes; run again as windows arrive)
"""
import argparse, glob, json, os, re, sys, time
import numpy as np
D = '/home/user/data/fps'; RATE = 60000 / 1001


def norm(t):
    return re.sub(r"\s+", ' ', re.sub(r"[^A-Z' ]", ' ', t.upper().replace('’', "'").replace('%', ' PERCENT ').replace('&', ' AND '))).strip()


def sentences(words, longest=8.0):
    """[(start, end, text, prob)] -> lists of words, cut at . ? ! and at pauses over 0.5 s; long ones at the widest gap"""
    out, cur = [], []
    for w in words:
        if cur and (w[0] - cur[-1][1] > .5): out.append(cur); cur = []
        cur.append(w)
        if re.search(r'[.?!]["”]?$', w[2].strip()): out.append(cur); cur = []
    if cur: out.append(cur)
    k = 0
    while k < len(out):
        s = out[k]
        if s[-1][1] - s[0][0] > longest and len(s) >= 8:
            g = [(s[i][0] - s[i - 1][1] + (.3 if re.search('[,;:]$', s[i - 1][2]) else 0), -abs(i - len(s) / 2), i) for i in range(4, len(s) - 3)]
            i = max(g)[2]; out[k:k + 1] = [s[:i], s[i:]]
        else: k += 1
    return out


def follows(lm, wav, t0, t1, a):
    """lip opening over eye distance: spread, and best correlation with the sound's loudness within +-0.2 s"""
    f0, f1 = int((t0) * RATE) - a, int((t1) * RATE) - a
    L = lm[max(0, f0):f1]
    if len(L) < 45: return 0., 0.   # under 0.75 s: too short to judge
    op = np.linalg.norm(L[:, 62] - L[:, 66], axis=1) / np.linalg.norm(L[:, 36:42].mean(1) - L[:, 42:48].mean(1), axis=1)
    hop = 16000 / RATE; x = wav.astype(np.float32) / 32768
    env = np.array([np.sqrt((x[int(i * hop):int(i * hop) + 800] ** 2).mean() + 1e-9) for i in range(a + max(0, f0), a + max(0, f0) + len(L))])
    env = np.log(env + 1e-4); k = np.ones(7) / 7; op2, env = np.convolve(op, k, 'same'), np.convolve(env, k, 'same')
    c = [np.corrcoef(op2[12 + s:len(op2) - 12 + s], env[12:len(env) - 12])[0, 1] for s in range(-12, 13, 2)]
    return float(op.std()), float(np.nan_to_num(np.max(np.nan_to_num(c, nan=-1.0))))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--threads', type=int, default=2); ap.add_argument('--secs', type=float, default=1e9); a = ap.parse_args()
    from faster_whisper import WhisperModel
    m = WhisperModel('large-v3-turbo', device='cpu', compute_type='int8', cpu_threads=a.threads, download_root=f'{D}/whisper')
    out = f'{D}/meta/sent.jsonl'; done = {json.loads(l)['k'] for l in open(out)} if os.path.exists(out) else set(); t0 = time.time()
    while time.time() - t0 < a.secs:
        todo = [f for f in glob.glob(f'{D}/win/*.json') if os.path.basename(f)[:-5] not in done]
        if not todo:
            if os.path.exists(f'{D}/harvest.done'): break
            time.sleep(10); continue
        for f in todo:
            w = json.load(open(f)); k = w['k']; done.add(k); rows = []
            if w['segs']:
                wav = np.load(f'{D}/win/{k}.wav.npy')
                if len(wav) > 16000:
                    S, info = m.transcribe(wav[16000:16000 * 31 - 160].astype(np.float32) / 32768, beam_size=1,   # one 30 s pass of the encoder
                                            word_timestamps=True, condition_on_previous_text=False, language=None)
                    ws = [(x.start + 1, x.end + 1, x.word, x.probability) for s in S for x in (s.words or [])]
                    if info.language == 'en' and info.language_probability > .8:
                        for s in sentences(ws):
                            t = ''.join(x[2] for x in s).strip(); b, e = s[0][0], s[-1][1]
                            for j, (fa, fb) in enumerate(w['segs']):
                                if fa / RATE <= b - .1 and e + .1 <= fb / RATE:
                                    lm = np.load(f'{D}/win/{k}_{j}.npz')['lm']; sp, co = follows(lm, wav, b, e, fa)
                                    s0 = fa / RATE; n25 = int((fb - fa - 1) / RATE * 25) + 1
                                    k0 = max(0, int((b - .3 - s0) * 25)); k1 = min(n25 - 1, int(np.ceil((e + .3 - s0) * 25)))
                                    rows.append(dict(id=w['id'], seg=f'{k}_{j}', k0=k0, k1=k1, raw=t, ref=norm(t), digits=bool(re.search(r'\d', t)), b=round(b, 2), e=round(e, 2),
                                                     p=round(float(np.mean([x[3] for x in s])), 3), pmin=round(min(x[3] for x in s), 3), spread=round(sp, 4), corr=round(co, 3),
                                                     words=[(round(x[0], 2), round(x[1], 2), x[2].strip()) for x in s]))
            with open(out, 'a') as fo: fo.write(json.dumps(dict(k=k, s=rows)) + '\n')
            if time.time() - t0 > a.secs: break
    print('done', len(done), round(time.time() - t0))
