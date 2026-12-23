"""Build the open benchmark (eval/openbench.py reads the result). Stages, each resumable, state in $OPENBENCH_DATA/build:

  python eval/r6_openbench_build.py scan SOURCES.json    # windows of each recording: sound, and where one large frontal face is
  python eval/r6_openbench_build.py text SOURCES.json    # sentences on which two recognizers agree (and captions, if any)
  python eval/r6_openbench_build.py third SOURCES.json   # a third recognizer settles some of the disagreements
  python eval/r6_openbench_build.py clips SOURCES.json   # cut each sentence from the source, check every frame, crop, embed the face
  python eval/r6_openbench_build.py lips                 # do lips and sound belong together?
SOURCES.json: list of {key, source, media, page, licence, date, credit, title, kind, windows: [[t0, t1], ...], speakers?, srt?}
Speaker clustering, splitting and publishing: eval/r6_openbench_split.py.
"""
import sys, os, re, json, glob, subprocess, difflib, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from eval.openbench import DATA, UA, as_camera, cut, fingerprint, normalize

B = f'{DATA}/build'
MIN_MOUTH, MAX_YAW = 25, 0.25
PER_REC = 16   # sentences tried per recording


def jload(p, d=None): return json.load(open(p)) if os.path.exists(p) else d
def jdump(p, x): json.dump(x, open(p + '.tmp', 'w')); os.replace(p + '.tmp', p)


# ---------------------------------------------------------------- 1. where is one large frontal face
_lm = None
def all_faces(bgr, video=False):
    """Landmarks (68x2) of every face, largest mouth first."""
    global _lm
    import mediapipe as mp
    from hush.landmarks import FaceLandmarks68, MP_TO_68
    if _lm is None: _lm = FaceLandmarks68(video_mode=False)
    h, w = bgr.shape[:2]
    r = _lm.lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(bgr[:, :, ::-1])))
    return sorted((np.array([[p[i].x * w, p[i].y * h] for i in MP_TO_68]) for p in r.face_landmarks), key=lambda f: -mouth(f))


def mouth(f): return float(np.linalg.norm(f[48] - f[54]))


def good_face(F, max_yaw=MAX_YAW):
    from hush.quality import yaw
    return bool(F) and mouth(F[0]) >= MIN_MOUTH and abs(yaw(F[0])) < max_yaw and (len(F) < 2 or mouth(F[1]) < 0.5 * mouth(F[0]))


def scan(job):
    src, w = job; t0, t1 = src['windows'][w]; out = f'{B}/scan/{src["key"]}.{w}'
    if os.path.exists(out + '.json'): return out, 'have'
    p = subprocess.Popen(['ffmpeg', '-nostdin', '-v', 'error', '-user_agent', UA, '-ss', f'{t0}', '-t', f'{t1 - t0}', '-i', src['media'],
                          '-map', '0:a:0', '-ac', '1', '-ar', '16000', '-y', out + '.wav',
                          '-map', '0:v:0', '-vf', 'fps=5,scale=1280:720:force_original_aspect_ratio=decrease:flags=area,pad=1280:720', '-f', 'rawvideo', '-pix_fmt', 'bgr24', 'pipe:1'],
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    tl, last = [], None
    while True:
        b = p.stdout.read(1280 * 720 * 3)
        if len(b) < 1280 * 720 * 3: break
        F = all_faces(np.frombuffer(b, np.uint8).reshape(720, 1280, 3)); ok = good_face(F); jump = False
        if ok:
            c = F[0][48:68].mean(0); jump = last is not None and np.linalg.norm(c - last) > 1.5 * mouth(F[0]); last = c
        tl.append([int(ok), int(jump), round(mouth(F[0]), 1) if F else 0])
    err = p.stderr.read().decode()[-200:]; p.wait()
    if not tl and not err: jdump(out + '.json', dict(runs=[], good=0)); return out, 'empty'
    if not tl: return out, 'FAILED ' + err
    runs, i = [], 0   # stretches with a good face, one missed sample allowed, broken at jumps (cuts)
    while i < len(tl):
        if not tl[i][0]: i += 1; continue
        j = i + 1
        while j < len(tl) and (tl[j][0] or (j + 1 < len(tl) and tl[j + 1][0])) and not tl[j][1]: j += 1
        if j - i >= 10: runs.append([round(t0 + i / 5, 2), round(t0 + j / 5, 2)])
        i = j
    jdump(out + '.json', dict(runs=runs, good=round(float(np.mean([x[0] for x in tl])), 3))); return out, f'ok {sum(b - a for a, b in runs):.0f}s'


# ---------------------------------------------------------------- 2. sentences two recognizers agree on
def wav(p):
    from scipy.io import wavfile
    return wavfile.read(p)[1].astype(np.float32) / 32768


def words_parakeet(m, x):
    """[(word, start)] from token times; onnx-asr gives the start of every token."""
    r = m.recognize(x, sample_rate=16000); out = []
    for t, s in zip(r.tokens, r.timestamps):
        if t.startswith((' ', '\u2581')) or not out: out.append([t.strip(' \u2581'), float(s), float(s)])
        else: out[-1][0] += t; out[-1][2] = float(s)
    return [w for w in out if w[0]]


def srt_words(path):
    out = []
    for blk in re.split(r'\n\s*\n', open(path, errors='ignore').read().replace('\r', '')):
        m = re.search(r'(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)\n(.*)', blk, re.S)
        if not m: continue
        g = list(map(int, m.groups()[:8])); t = g[0] * 3600 + g[1] * 60 + g[2] + g[3] / 1000
        out += [(w, t) for w in normalize(re.sub(r'<[^>]+>|\[[^\]]*\]|\([^)]*\)|>>|^[A-Z .]+:', ' ', m.group(9))).split()]
    return out


def matched(sent, other, t, slack=6.0):
    """Index range in other [(WORD, time)] that equals sent exactly (as one block) near time t, or None."""
    n = len(sent)
    for i in range(len(other) - n + 1):
        if abs(other[i][1] - t) <= slack and other[i][0] == sent[0] and [w for w, *_ in other[i:i + n]] == sent: return i, i + n
    return None


def pieces(ii, P, most=8.5):
    """A sentence of over 8.5 s is cut at commas and pauses into pieces of 2 to 8.5 s; shorter ones stay whole."""
    if P[ii[-1]][2] - P[ii[0]][1] <= most: return [ii]
    out, cur, clause = [], [], []
    for i in ii:
        clause.append(i)
        if P[i][0][-1] in ',;:' or i == ii[-1] or P[i + 1][1] - P[i][2] > 0.6:
            if cur and P[clause[-1]][2] - P[cur[0]][1] > most: out.append(cur); cur = []
            cur = cur + clause; clause = []
    return [q for q in out + [cur] if 2 <= P[q[-1]][2] - P[q[0]][1] <= most and len(q) >= 5]


def text(src, para, whis):
    out = f'{B}/text/{src["key"]}.json'
    if os.path.exists(out): return 'have'
    rows, srt = [], srt_words(src['srt']) if src.get('srt') and os.path.exists(src['srt']) else []
    for w, (t0, t1) in enumerate(src['windows']):
        s = jload(f'{B}/scan/{src["key"]}.{w}.json')
        if not s or not s['runs']: continue
        x = wav(f'{B}/scan/{src["key"]}.{w}.wav'); P = []
        for a in range(0, len(x), 120 * 16000): P += [[t, q + a / 16000 + t0, e + a / 16000 + t0] for t, q, e in words_parakeet(para, x[a:a + 120 * 16000])]
        S, cur = [], []
        for i, p in enumerate(P):
            cur.append(i)
            if p[0][-1] in '.?!' and not re.fullmatch(r'(Dr|Mr|Mrs|Ms|St|U\.S|[A-Z])\.', p[0]): S.append(cur); cur = []
        if cur: S.append(cur)   # no punctuation at all happens with strong accents
        cand = []
        for ii in (q for z in S for q in pieces(z, P)):
            t = ' '.join(P[i][0] for i in ii); a, b = P[ii[0]][1], P[ii[-1]][2] + 0.15
            if re.search(r'[0-9$%#@/]', t) or not 1.5 <= b - a + 0.4 <= 10 or len(normalize(t).split()) < 3: continue
            if any(P[j][1] - P[i][2] > 1.2 for i, j in zip(ii[:-1], ii[1:])): continue   # a long word gap hides an "um" or a pause
            if not any(r[0] <= a - 0.1 and b + 0.1 <= r[1] for r in s['runs']): continue
            cand.append((ii, t, a, b))
        if not cand: continue
        # second recognizer, only over the stretches that hold candidates
        W, lo = [], None
        spans = []
        for _, _, a, b in cand:
            if spans and a - spans[-1][1] < 4 and b - spans[-1][0] < 28: spans[-1][1] = b
            else: spans.append([a, b])
        most = max(2, 6 // len(src['windows']))   # stretches of up to 28 s per window, spread evenly: the recognizer is the slow part
        if len(spans) > most: spans = [spans[i] for i in np.linspace(0, len(spans) - 1, most).astype(int)]
        cand = [c for c in cand if any(a <= c[2] and c[3] <= b for a, b in spans)]
        for a, b in spans:
            a, b = a - 1.0, b + 1.0; seg = x[max(0, int((a - t0) * 16000)):int((b - t0) * 16000)]
            for sg in whis.transcribe(seg, language='en', beam_size=1, word_timestamps=True, condition_on_previous_text=False)[0]:
                for q in sg.words:
                    for u in normalize(q.word).split(): W.append((u, max(a, t0) + q.start, max(a, t0) + q.end))
        for ii, t, a, b in cand:
            ref = normalize(t).split(); m = matched(ref, W, a, 1.5); cap = matched(ref, srt, a) is not None if srt else None
            r = dict(rec=src['key'], win=w, text=t, start=a, end=b, agree=m is not None, caption=cap)
            if m: r['start'], r['end'] = min(a, W[m[0]][1]) if a - W[m[0]][1] < 0.5 else a, max(b, W[m[1] - 1][2])
            nxt = P[ii[-1] + 1][1] if ii[-1] + 1 < len(P) else t1; prv = P[ii[0] - 1][2] + 0.1 if ii[0] else t0
            # lips move before and after the sound (docs/research/boundaries.md): up to 0.3 s, never past half the gap to the neighbour
            r['start'] = round(max(t0, a - 0.05, r['start']) if prv > a - 0.05 else max(t0, r['start'] - min(0.3, max(0.04, (r['start'] - prv) / 2))), 3)
            r['end'] = round(min(t1, max(b, min(r['end'] + 0.3, max(r['end'], (r['end'] + nxt) / 2)))), 3)
            r['context'] = ' '.join(' '.join(p[0] for p in P[:ii[0]]).split()[-100:])
            rows.append(r)
    jdump(out, rows); return f"{sum(r['agree'] for r in rows)}/{len(rows)}"


def third(src, big, most=3):
    """Agreement of two recognizers favours sentences without rare words. A third one (Whisper large-v3-turbo) settles up to
    three disagreements per recording: the sentence comes in when it writes the same words as the first."""
    p = f'{B}/text/{src["key"]}.json'; R = jload(p, [])
    if any('third' in r for r in R): return 'have'
    no = [r for r in R if not r['agree'] and 'context' in r]
    for r in (no if len(no) <= most else [no[i] for i in np.linspace(0, len(no) - 1, most).astype(int)]):
        t0 = src['windows'][r['win']][0]; x = wav(f'{B}/scan/{src["key"]}.{r["win"]}.wav')[max(0, int((r['start'] - t0) * 16000)):int((r['end'] - t0) * 16000)]
        r['third'] = ' '.join(s.text.strip() for s in big.transcribe(np.pad(x, 4000), language='en', beam_size=2, condition_on_previous_text=False)[0])
        r['agree'] = normalize(r['third']) == normalize(r['text'])
    jdump(p, R); return f"{sum(r['agree'] for r in R if 'third' in r)}/{sum('third' in r for r in R)}"


# ---------------------------------------------------------------- 3. final clips
_face = None
def embed(bgr, f):
    """Face vector (OpenCV SFace, Apache 2.0): only used to keep one person out of two splits; never published."""
    global _face
    import cv2
    if _face is None: _face = cv2.FaceRecognizerSF.create(f'{DATA}/models/sface.onnx', '')
    p = np.concatenate([[0, 0, 1, 1], f[36:42].mean(0), f[42:48].mean(0), f[30], f[48], f[54], [1]]).astype(np.float32)
    v = _face.feature(_face.alignCrop(bgr, p)).ravel(); return v / np.linalg.norm(v)


def clip(job):
    import cv2
    from hush.landmarks import FaceLandmarks68
    from hush.roi import mouth_crops, resample_to_25fps
    from hush.quality import yaw
    src, r, cid = job; out = f'{B}/clip/{cid}'
    if os.path.exists(out + '.json'): return cid, 'have'
    def no(why): jdump(out + '.json', dict(r, id=cid, drop=why)); return cid, 'drop: ' + why
    try: frames, fps = cut(src['media'], r['start'], r['end'], f'{DATA}/clips/{cid}.mp4')
    except Exception as e: return cid, 'FAILED ' + str(e)[:100]
    if fps < 24.9: return no(f'{fps:.1f} fps')
    src_fps, mark = fps, fingerprint(frames); frames, fps = as_camera(frames, fps)
    tr, ts, L, G, extra = FaceLandmarks68(video_mode=True), np.arange(len(frames)) / fps, [], [], 0
    for i, f in enumerate(frames):
        L.append(tr.track(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), ts[i] * 1000)[0]); G.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
    tr.close(); ok = [l for l in L if l is not None]
    if len(ok) < 0.98 * len(L): return no('face lost')
    m = float(np.median([mouth(l) for l in ok])); y = float(np.median([abs(yaw(l)) for l in ok]))
    if m < MIN_MOUTH: return no('mouth too small')
    if y > 0.35: return no('not frontal')
    if any(not good_face(all_faces(frames[i]), 0.4) for i in np.linspace(0, len(frames) - 1, 5).astype(int)): return no('more than one large face')
    c = np.array([l[27:48].mean(0) for l in ok]); w = np.array([np.linalg.norm(l[36] - l[45]) for l in ok])
    if (np.linalg.norm(np.diff(c, axis=0), axis=1) > 0.35 * w[1:]).any(): return no('cut inside')
    E = np.stack([embed(frames[i], L[i]) for i in np.linspace(0, len(frames) - 1, 6).astype(int) if L[i] is not None])
    if (E @ E.mean(0) / np.linalg.norm(E.mean(0))).min() < 0.5: return no('face changes')
    sel = resample_to_25fps(ts); x = mouth_crops([G[i] for i in sel], [L[i] for i in sel])
    d = np.abs(np.diff(x.astype(np.float32), axis=0)).mean((1, 2)); live = float(np.mean(d > 0.25))   # webcams deliver repeated frames
    if live < 0.6: return no('under 15 different pictures per second')
    # steadiness: how far the lips move inside the crop from frame to frame (pixels of the 96x96 crop), found by
    # matching pictures (phase correlation), so that it does not depend on the landmarks that made the crop
    win = cv2.createHanningWindow((96, 96), cv2.CV_32F)
    sh = [np.hypot(*cv2.phaseCorrelate(np.float32(p), np.float32(q), win)[0]) for p, q in zip(x[:-1], x[1:])]
    sharp = float(np.median([cv2.Laplacian(q, cv2.CV_32F).var() for q in x[::5]]))
    np.save(f'{DATA}/clips/{cid}.npy', x)
    ap = np.array([np.linalg.norm(l[61:64].mean(0) - l[65:68].mean(0)) / mouth(l) if l is not None else np.nan for l in L])[sel]
    jdump(out + '.json', dict(r, id=cid, fps=round(src_fps, 3), mouth_px=round(m, 1), yaw=round(y, 3), live_fps=round(25 * live, 1), shake=round(float(np.mean(np.minimum(sh, 10))), 3), sharpness=round(sharp, 1),
                              fingerprint=mark, emb=E.mean(0).tolist(), aperture=np.nan_to_num(ap).round(4).tolist()))
    return cid, 'ok'


# ---------------------------------------------------------------- 4. lips and sound
def lips():
    """Does the text fit the lips better than other sentences do? The main lip model's CTC score of the clip's own
    text is compared with 60 sentences of similar length from other recordings; margin = how many standard deviations
    better it is. A voice-over, or a listener on screen, gives a margin near 0; genuine clips lie far above. Also: correlation of mouth opening
    with loudness, which uses no lip model."""
    import torch
    from eval.openbench import recognizer
    from hush.adapt import Tokenizer
    rec = recognizer('main'); tok = Tokenizer(rec.token_list); st = jload(f'{B}/lips.json', {})
    C = [c for c in map(jload, sorted(glob.glob(f'{B}/clip/*.json'))) if not c.get('drop')]
    T = [(r['rec'], tok(r['text'])) for f in sorted(glob.glob(f'{B}/text/*.json')) for r in jload(f) if r['agree']]
    for c in C:
        if c['id'] in st: continue
        own = tok(c['text']); enc = rec.encode(np.load(f'{DATA}/clips/{c["id"]}.npy')); lp = rec.model.ctc.log_softmax(enc[None])[0]
        near = sorted((t for k, t in T if k != c['rec'] and t != own), key=lambda t: abs(len(t) - len(own)))[:60]   # the 60 nearest in length
        Y = [own] + near; n = torch.tensor([len(t) for t in Y])
        s = -torch.nn.functional.ctc_loss(lp[:, None].expand(-1, len(Y), -1), torch.tensor(sum(Y, [])), torch.full((len(Y),), len(lp)), n, reduction='none').detach().numpy() / n.numpy()
        s, o = s[0], s[1:]; o = o[np.isfinite(o)]
        a = np.frombuffer(subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-i', f'{DATA}/clips/{c["id"]}.mp4', '-ac', '1', '-ar', '16000', '-f', 's16le', '-'], capture_output=True).stdout, np.int16).astype(np.float32)
        ap = np.array(c['aperture']); n = min(len(ap), len(a) // 640); e = np.log(np.sqrt((a[:n * 640].reshape(n, 640) ** 2).mean(1)) + 30); ap = ap[:n]
        cc = {}
        for k in range(-12, 13):
            u, v = (ap[k:], e[:n - k]) if k >= 0 else (ap[:n + k], e[-k:]); cc[k] = float(np.corrcoef(u, v)[0, 1]) if u.std() > 0 and v.std() > 0 else 0.
        st[c['id']] = dict(rank=float((o >= s).mean()), margin=round(float((s - o.mean()) / (o.std() + 1e-6)), 2), corr={k: round(v, 3) for k, v in cc.items()}, pitch=pitch(a))
        st[c['id']]['voice'] = voice(a); jdump(f'{B}/lips.json', st)
    m = np.array([v['margin'] for v in st.values()]); print(len(st), 'clips; own text at least 4 deviations better than other texts:', round(float((m >= 4).mean()), 3), '; under 2:', round(float((m < 2).mean()), 3))


_voice = None
def voice(a):
    """Voice vector (WeSpeaker ResNet34, CC BY 4.0): tells whether the person on screen is the one heard; never published."""
    global _voice
    import onnxruntime, torch, torchaudio
    if _voice is None: _voice = onnxruntime.InferenceSession(f'{DATA}/models/voice.onnx')
    f = torchaudio.compliance.kaldi.fbank(torch.tensor(a.copy())[None], num_mel_bins=80, frame_length=25, frame_shift=10, sample_frequency=16000, window_type='hamming', dither=0)
    v = _voice.run(None, {'feats': (f - f.mean(0))[None].numpy()})[0].ravel(); return (v / np.linalg.norm(v)).round(5).tolist()


def get_models():
    import requests
    for n, u in (('sface.onnx', 'https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx'),
                 ('voice.onnx', 'https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM/resolve/main/voxceleb_resnet34_LM.onnx')):
        p = f'{DATA}/models/{n}'; os.makedirs(os.path.dirname(p), exist_ok=True)
        if not os.path.exists(p): open(p, 'wb').write(requests.get(u, timeout=300).content)


def pitch(a, sr=16000):
    """Median voice pitch in Hz (autocorrelation of loud 40 ms frames)."""
    n = 640; f = a[:len(a) // n * n].reshape(-1, n); f = f - f.mean(1, keepdims=True); e = (f ** 2).mean(1); out = []
    for g in f[e > np.percentile(e, 60)]:
        r = np.correlate(g, g, 'full')[n - 1:]; k = np.arange(sr // 350, sr // 65); i = k[np.argmax(r[k])]
        if r[i] > 0.5 * r[0]: out.append(sr / i)
    return round(float(np.median(out)), 1) if out else 0.0


if __name__ == '__main__':
    step = sys.argv[1]
    for d in ('scan', 'text', 'clip'): os.makedirs(f'{B}/{d}', exist_ok=True)
    os.makedirs(f'{DATA}/clips', exist_ok=True); t = time.time(); from multiprocessing import get_context
    get_models()
    if step == 'lips': lips(); sys.exit()
    S = json.load(open(sys.argv[2])); jobs = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    if step == 'scan':
        J = [(s, w) for s in S for w in range(len(s['windows']))]
        with get_context('spawn').Pool(jobs, maxtasksperchild=30) as p:
            for n, r in enumerate(p.imap_unordered(scan, J)): print(n + 1, len(J), round(time.time() - t), os.path.basename(r[0]), r[1], flush=True)
    elif step == 'text':
        import onnx_asr
        from faster_whisper import WhisperModel
        para = onnx_asr.load_model('nemo-parakeet-tdt-0.6b-v2', quantization='int8').with_timestamps(); whis = WhisperModel('small.en', device='cpu', compute_type='int8', cpu_threads=jobs)
        while S:   # may run next to scan: recordings are taken up once all their windows are scanned
            ready = [s for s in S if all(os.path.exists(f'{B}/scan/{s["key"]}.{w}.json') for w in range(len(s['windows'])))]
            if not ready and time.time() - t > 7200: break
            for s in ready[:1]: r = text(s, para, whis); print(round(time.time() - t), s['key'], r, flush=True); S.remove(s)
            if not ready: time.sleep(10)
    elif step == 'third':
        from faster_whisper import WhisperModel
        big = WhisperModel('large-v3-turbo', device='cpu', compute_type='int8', cpu_threads=jobs)
        for s in S: r = third(s, big); print(round(time.time() - t), s['key'], r, flush=True)
    elif step == 'clips':
        J = []
        for s in S:
            R = [r for r in jload(f'{B}/text/{s["key"]}.json', []) if r['agree'] and r['caption'] is not False]
            if len(R) > PER_REC: R = [R[i] for i in np.linspace(0, len(R) - 1, PER_REC).astype(int)]
            J += [(s, r, f'{s["key"]}-{round(r["start"] * 100):06d}') for r in R]
        with get_context('spawn').Pool(jobs, maxtasksperchild=40) as p:
            for n, r in enumerate(p.imap_unordered(clip, J)): print(n + 1, len(J), round(time.time() - t), *r, flush=True)
