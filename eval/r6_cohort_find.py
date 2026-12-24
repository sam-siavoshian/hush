"""How the clip list of eval/cohort.py was made (docs/research/r6_cohort.md). Only needed to extend or audit the list.
Needs `pip install faster-whisper onnx-asr` (MIT) besides the usual environment. Work files: /home/user/data/cohort/find.

  text  NASA_ID...    stretches with one face in view -> Whisper base.en -> sentences confirmed word for word by NASA's
                      captions or by a second recognizer (Parakeet TDT 0.6b v2, CC BY 4.0)
  follow              video for every recording as its text gets ready (start several)
  video NASA_ID...    mouth crops and checks of those sentences (one face, whose, how frontal, do the lips move with the sound)
  fit NASA_ID...      does each recording's text belong to its lips (run after video; safe to repeat)
Recordings come from find/plan.json: {nasa_id: {'video', 'small', 'srt', ...}}.
"""
import sys, os, io, re, gc, json, time, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault('OPENCV_LOG_LEVEL', 'ERROR')
import numpy as np
from eval.cohort import DATA, AGENT, RangeIO, Video, crop_frames, norm, rank, track
F = f'{DATA}/find'
plan = lambda: json.load(open(f'{F}/plan.json'))


def fetch(url):
    import requests
    for k in range(5):
        try:
            r = requests.get(url, headers={'User-Agent': AGENT}, timeout=120); r.raise_for_status(); return r.content
        except Exception:
            if k == 4: raise
            time.sleep(2 ** k)


def solo_stretches(data, fps=2.0, min_face=55, min_len=4.0, enough=1e9):
    """Seconds with exactly one face of at least min_face pixels (at 1280 wide), from the smallest version of the video."""
    import av, cv2
    det = cv2.FaceDetectorYN.create(f'{DATA}/models/yunet.onnx', '', (640, 360), 0.7)
    ok, last, n_ok = [], -9, 0
    with av.open(io.BytesIO(data)) as c:
        s = c.streams.video[0]; s.codec_context.thread_type = 'AUTO'
        for f in c.decode(s):
            t = float(f.pts * s.time_base)
            if t - last < 1 / fps: continue
            last = t; im = f.to_ndarray(format='bgr24'); im = cv2.resize(im, (640, round(640 * im.shape[0] / im.shape[1]))); det.setInputSize(im.shape[1::-1])
            _, B = det.detect(im); w = [] if B is None else [b[2] * 2 for b in B if b[2] * 2 > 28]
            ok.append((t, len(w) == 1 and w[0] >= min_face)); n_ok += ok[-1][1]
            if n_ok / fps > enough: break
    out = []; a = None
    for i, (t, g) in enumerate(ok):
        near = [x for _, x in ok[max(0, i - 2):i + 3]]; g = sum(near) >= 0.6 * len(near)
        if g and a is None: a = t
        if a is not None and (not g or i == len(ok) - 1):
            if t - a >= min_len: out.append((a, t))
            a = None
    return out


def audio(data):
    import av
    rs, x = av.AudioResampler('s16', 'mono', 16000), []
    with av.open(io.BytesIO(data)) as c:
        for f in c.decode(audio=0): x += [g.to_ndarray()[0] for g in rs.resample(f)]
    return np.concatenate(x).astype(np.float32) / 32768


def captions(srt):
    """[(seconds, word)], normalized, a word's time spread over its line; '>>' (a new speaker) is kept as a word."""
    out = []
    for m in re.finditer(r'(\d+):(\d+):(\d+)[,.](\d+) --> (\d+):(\d+):(\d+)[,.](\d+)\s*\n(.*?)(?=\n\s*\n|\Z)', srt.replace('\r', ''), re.S):
        g = [int(x) for x in m.groups()[:8]]; a = g[0] * 3600 + g[1] * 60 + g[2] + g[3] / 1e3; b = g[4] * 3600 + g[5] * 60 + g[6] + g[7] / 1e3
        ws = [w for w in norm(re.sub(r'<[^>]+>|\[[^\]]*\]|\([^)]*\)', ' ', m[9])).split()]
        out += [(a + (b - a) * i / max(1, len(ws)), w) for i, w in enumerate(ws)]
    return out


def best_match(ref, cap):
    """Fewest word errors between ref and any run of consecutive caption words -> (errors, that run)."""
    n = len(cap); D = np.zeros((len(ref) + 1, n + 1), int); S = np.tile(np.arange(n + 1), (len(ref) + 1, 1)); D[:, 0] = np.arange(len(ref) + 1); S[:, 0] = 0
    for i in range(1, len(ref) + 1):
        for j in range(1, n + 1):
            o = [(D[i - 1, j - 1] + (ref[i - 1] != cap[j - 1]), S[i - 1, j - 1]), (D[i - 1, j] + 1, S[i - 1, j]), (D[i, j - 1] + 1, S[i, j - 1])]
            D[i, j], S[i, j] = min(o)
    j = int(np.argmin(D[-1])); return int(D[-1, j]), cap[S[-1, j]:j]


def sentences(words):
    """[(start, end, text)] from Whisper's words [(start, end, word)], cut after . ? ! (over 10 s also at commas)."""
    out, cur = [], []
    for i, (a, b, w) in enumerate(words):
        cur.append((a, b, w))
        if re.search(r'[.?!]["\u201d]?$', w.strip()) and not re.search(r'\b(Mr|Mrs|Ms|Dr|St|U\.S|a\.m|p\.m|[A-Z])\.$', w.strip()):
            out.append(cur); cur = []
    def split(s):
        """A sentence of more than 10 s is cut at its longest pause after a comma (at least 0.2 s, 3 words on each side), again if need be."""
        if s[-1][1] - s[0][0] <= 9.6: return [s]
        g = [(s[i][0] - s[i - 1][1], i) for i in range(3, len(s) - 2) if re.search(r'[,;:\u2014-]$', s[i - 1][2].strip())]
        if not g or max(g)[0] < 0.2: return [s]
        i = max(g)[1]; return split(s[:i]) + split(s[i:])
    out = [t for s in out for t in split(s)]; res = []
    for s in out:
        i = words.index(s[0]); j = words.index(s[-1])
        a = max(s[0][0] - 0.15, words[i - 1][1] if i else 0); b = min(s[-1][1] + 0.2, words[j + 1][0] if j + 1 < len(words) else 1e9)
        res.append((round(a, 2), round(b, 2), ''.join(w for _, _, w in s).strip(), round(max([y[0] - x[1] for x, y in zip(s, s[1:])] or [0]), 2)))
    return res


def confirmed(r):
    """Whisper's sentence stands word for word in NASA's captions or is heard the same by the second recognizer."""
    return r['err_cap'] == 0 or r['err_asr'] == 0


MODELS = {}


def follow():
    """Recordings whose text is ready and whose video nobody has started, first people first, until all are done."""
    while True:
        todo = [k for k in plan() if not os.path.exists(f'{F}/video/{k}.json')]; go = False
        for k in todo:
            if os.path.exists(f'{F}/text/{k}.json'):
                try: os.close(os.open(f'{F}/video/{k}.busy', os.O_CREAT | os.O_EXCL))
                except FileExistsError: continue
                go = True; yield k; break
        if not go:
            if all(os.path.exists(f'{F}/text/{k}.json') for k in todo): return
            time.sleep(5)


def text_step(ids, model='base.en', minutes=60):   # minutes per person, shared by their recordings
    import onnx_asr, onnxruntime
    from faster_whisper import WhisperModel
    from hush.trainer import word_errors
    so = onnxruntime.SessionOptions(); so.intra_op_num_threads = int(os.environ.get('OMP_NUM_THREADS', 1)); m, m2 = MODELS.get('m'), MODELS.get('m2'); P = plan(); recs = [p['recs'] for p in json.load(open(f'{F}/people.json')).values()]
    for k in ids:
        cap_minutes = min(15, max([minutes / len(r) for r in recs if k in r] or [12])); out = f'{F}/text/{k}.json'
        if os.path.exists(out): continue
        t0 = time.time(); d = fetch(P[k]['small']); st = solo_stretches(d, enough=cap_minutes * 60 * 1.1); x = audio(d); cap = captions(fetch(P[k]['srt']).decode('utf8', 'replace')); t1 = time.time()
        m2 = m2 or onnx_asr.load_model('nemo-parakeet-tdt-0.6b-v2', quantization='int8', sess_options=so)
        m = m or WhisperModel(model, device='cpu', compute_type='int8', cpu_threads=int(os.environ.get('OMP_NUM_THREADS', 1)))
        MODELS.update(m=m, m2=m2); words, used = [], 0.0; rows = []
        for a, b in st:
            if used >= cap_minutes * 60: break
            b = min(b, a + cap_minutes * 60 - used); used += b - a; W = []
            seg, _ = m.transcribe(x[int(a * 16000):int(b * 16000)], language='en', beam_size=1, word_timestamps=True, vad_filter=True, condition_on_previous_text=False)
            for s in seg: W += [(w.start + a, w.end + a, w.word) for w in s.words]
            for s0, s1, t, gap in sentences(W):
                n = norm(t).split()
                if not 1.5 <= s1 - s0 <= 10 or len(n) < 3 or re.search(r'\d', norm(t)) or gap > 1.5: continue
                near = [w for u, w in cap if s0 - 60 <= u <= s1 + 40]   # some caption files run 30 s early
                e, c = best_match(n, near) if near else (99, [])
                h = norm(m2.recognize(x[int(s0 * 16000):int(s1 * 16000)], sample_rate=16000))   # a recognizer of another family hears the same clip
                rows.append(dict(start=s0, end=s1, text=norm(t), raw=t, err_cap=e, err_asr=word_errors(' '.join(n), h), words=len(n), cap=' '.join(c), asr=h))
        json.dump(dict(stretches=st, transcribed=used, rows=rows), open(out + '.tmp', 'w')); os.replace(out + '.tmp', out)
        g = [sum(f(r) for r in rows) for f in (lambda r: r['err_cap'] == 0, lambda r: r['err_asr'] == 0, confirmed)]
        print(f'{k[:60]}: one face {sum(b - a for a, b in st) / 60:.1f} min, {len(rows)} sentences, word for word as the captions {g[0]}, as the second recognizer {g[1]}, as either {g[2]}; {t1 - t0:.0f}+{time.time() - t1:.0f}s', flush=True)


def window(b, W, H, wide=5):
    """The part of the picture to look for landmarks in: five face widths wide, 16:9, around every place the face was seen."""
    x0, y0 = b[:, 0].min(), b[:, 1].min(); x1, y1 = (b[:, 0] + b[:, 2]).max(), (b[:, 1] + b[:, 3]).max()
    w = min(W, max(wide * np.median(b[:, 2]), 1.5 * (x1 - x0), 1.5 * (y1 - y0) * 16 / 9)); h = min(H, w * 9 / 16)
    x = np.clip((x0 + x1 - w) / 2, 0, W - w); y = np.clip((y0 + y1 - h) / 2, 0, H - h)
    return [int(x), int(y), int(w), int(h)]


def lips_and_sound(op, x, t0, reach=15):
    """{frames by which the lips come after the sound: how well lip opening follows loudness there}, level and change together."""
    z = lambda u: (u - u.mean()) / (u.std() + 1e-9); sm = lambda u: np.convolve(u, [.25, .5, .25], 'same'); o = sm(op); out = {}
    for L in range(-reach, reach + 1):
        a = int(t0 * 16000) - 640 * L; y = x[max(0, a):max(0, a + 640 * len(o))]
        if a < 0 or len(y) < 640 * len(o): out[L] = 0.0; continue
        e = sm(np.log(np.sqrt((y.reshape(-1, 640) ** 2).mean(1)) + 1e-3)); out[L] = float(np.mean(z(o) * z(e)) + np.mean(z(np.diff(o)) * z(np.diff(e)))) / 2
    return out


SAME, MOTION, OPEN = 0.65, 0.095, 0.03   # see talking()


def motion(c):
    """How much the mouth moves from frame to frame (lighting taken out)."""
    c = c.astype(np.float32)[:, 40:90, 18:78]; c = (c - c.mean((1, 2), keepdims=True)) / (c.std((1, 2), keepdims=True) + 1)
    return float(np.median(np.abs(np.diff(c, axis=0)).mean((1, 2))))


def talking(q, person):
    """'' or why the clip is not this person speaking. When the caller speaks, the person in the picture only listens: over the first
    188 clips mouth motion had two clear humps with a gap near 0.09, and the clips under it were the caller's sentences. Between two
    clips of one person the identity vectors have a cosine of 0.85 and more, between crew mates about 0.5."""
    if 'still' in q: return 'only listens'
    if 'T' not in q: return 'several faces, or none'
    if np.dot(q['emb'], person) / np.linalg.norm(q['emb']) < SAME: return 'someone else'
    if q['motion'] < MOTION or q['open_std'] < OPEN: return 'only listens'
    if q['yaw'] > 0.25 or q['yawmax'] > 0.45: return 'turned away'
    return ''


def look(fr, ts, det, rec, still=0.06, wide=5):
    """The picture side of one clip: faces, window, whose, pose, crops, lip opening. 'T' is there only if it has usable crops."""
    import cv2
    from eval.r6_cohort_repair import jump
    q = {}
    nf, em, w, yaw, bx = [], [], [], [], []
    for i, f in enumerate(fr[::max(1, len(fr) // 5)]):
        g = cv2.resize(f, (640, round(640 * f.shape[0] / f.shape[1])), interpolation=cv2.INTER_AREA); u = f.shape[1] / 640; s = 1280 / f.shape[1]
        det.setInputSize(g.shape[1::-1]); _, B = det.detect(g); B = [np.r_[b[:14] * u, b[14:]].astype(np.float32) for b in (B if B is not None else []) if b[2] * 2 > 28]; nf.append(len(B))
        if len(B) == 1:
            b = B[0]; pt = b[4:14].reshape(5, 2); ed = max(1, np.linalg.norm(pt[1] - pt[0])); yaw.append(float((pt[2, 0] - (pt[0, 0] + pt[1, 0]) / 2) / ed)); w.append(float(b[2] * s)); bx.append(b[:4])
            if i in (1, 3): e = rec.feature(rec.alignCrop(f, b))[0]; em.append(e / np.linalg.norm(e))
    c = lm = None
    if nf and max(nf) == 1 and min(nf) == 1 and len(fr) >= 10 and em:
        bx = np.array(bx); q['box'] = window(bx, *fr[0].shape[1::-1], wide); half = fr[:45]
        if len(fr) > 75 and (h := crop_frames(half, ts[:45], track(half, ts[:45], q['box']))[0]) is not None and motion(h) < still: q['still'] = True; return q
        c, lm = crop_frames(fr, ts, track(fr, ts, q['box']))
    q['faces'] = nf
    if c is not None:
        ok = [l for l in lm if l is not None]; size = np.mean([np.linalg.norm(l[36:42].mean(0) - l[42:48].mean(0)) for l in ok])
        op = np.array([np.nan if l is None else np.linalg.norm(l[62] - l[66]) / size for l in lm]); op = np.where(np.isnan(op), np.nanmean(op), op)
        q.update(T=len(c), mean=round(float(c.mean()), 2), face=float(np.median(w)), yaw=float(np.median(np.abs(yaw))), yawmax=float(np.max(np.abs(yaw))), emb=[round(float(e), 4) for e in np.mean(em, 0)],
                 open_std=float(op.std()), jump=jump(np.stack([np.full((68, 2), np.nan) if l is None else l for l in lm])), motion=motion(c), crops=c, open=op)
    return q


def video_step(ids):
    import cv2
    cv2.setNumThreads(1)
    det = cv2.FaceDetectorYN.create(f'{DATA}/models/yunet.onnx', '', (1280, 720), 0.7); rec = cv2.FaceRecognizerSF.create(f'{DATA}/models/sface.onnx', '')
    P = plan(); people = json.load(open(f'{F}/people.json')).values()
    for k in ids:
        gc.collect(); who = next(p for p in people if k in p['recs']); enough = -(-320 // len(who['recs'])); kept = 0
        out = f'{F}/video/{k}.json'
        if os.path.exists(out) or not os.path.exists(f'{F}/text/{k}.json'): continue
        T = json.load(open(f'{F}/text/{k}.json')); os.makedirs(f'{F}/crops/{k}', exist_ok=True); t0 = time.time(); res = []
        rows = sorted((r for r in T['rows'] if confirmed(r)), key=lambda r: rank(f'{k}@{r["start"]}'))   # hash order: stopping early favours nothing
        if rows:
            v = Video(P[k]['video']); x = audio(fetch(P[k]['small']))
        for r in rows:
            if kept >= enough: break
            fr, ts = v.frames(r['start'], r['end']); q = dict(r, **look(fr, ts, det, rec))
            if 'T' in q:
                c = q.pop('crops'); q['corr'] = {str(i): round(u, 3) for i, u in lips_and_sound(q.pop('open'), x, ts[0]).items()}
                np.save(f'{F}/crops/{k}/{int(r["start"] * 100):07d}.npy', c)
            kept += not talking(q, who['emb']); res.append(q)
        json.dump(res, open(out + '.tmp', 'w')); os.replace(out + '.tmp', out)
        print(f'{k[:60]}: {len(rows)} sentences, {len(res)} looked at, {kept} good, {time.time() - t0:.0f}s', flush=True)


def lip_model():
    """The first lip model alone, without beam search or language model (1 GB, file-backed) -> (model, tokenizer)."""
    import torch
    from espnet.nets.pytorch_backend.e2e_asr_transformer import E2E
    from hush.adapt import Tokenizer
    from hush.recognizer import B, ROOT
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', 1))); a = json.load(open(f'{B}/models/LRS3_V_WER19.1/model.json')); a = a if isinstance(a, dict) else a[2]
    names = ['<blank>'] + [w.split()[0] for w in open(f'{ROOT}/pipelines/tokens/unigram5000_units.txt').read().splitlines()] + ['<eos>']
    m = E2E(len(names), argparse.Namespace(**a)); m.load_state_dict(torch.load(f'{B}/models/LRS3_V_WER19.1/model.pth', map_location='cpu', mmap=True), assign=True)
    return m.eval(), Tokenizer(names)


def fit_step(ids, rivals=4):
    """Do these lips say these words? For every clip: how much likelier (mean log-probability per word piece) the first lip model finds
    its text than the likeliest of the 4 texts nearest in length from the same recording -> {start: margin}. Used for two things: a
    recording in which few clips win is dubbed, and a clip that loses clearly is one in which somebody else speaks while the person
    nods or smiles. (The first try, correlating lip opening with loudness, failed on one speaker whose lips and text match perfectly.)"""
    import torch
    from espnet.nets.pytorch_backend.transformer.add_sos_eos import add_sos_eos
    from espnet.nets.pytorch_backend.transformer.mask import target_mask
    from hush.adapt import to_input
    m, tok = lip_model()
    people = json.load(open(f'{F}/people.json'))
    for k in ids:
        for who, p in people.items():
            out = f'{F}/fit/{k}@{who.replace(" ", "_")}.json'
            if k not in p['recs'] or os.path.exists(out) or not os.path.exists(f'{F}/video/{k}.json'): continue
            R = [r for r in json.load(open(f'{F}/video/{k}.json')) if not talking(r, p['emb'])]; Y = [tok(r['text']) for r in R]; res = {}
            for i, r in enumerate(R if len(R) >= 5 else []):
                with torch.no_grad(): e = m.encoder(to_input(np.load(f'{F}/crops/{k}/{int(r["start"] * 100):07d}.npy')).unsqueeze(0), None)[0]
                def loss(y):
                    u, v = add_sos_eos(torch.tensor([y]), m.sos, m.eos, m.ignore_id)
                    with torch.no_grad(): return float(torch.nn.functional.cross_entropy(m.decoder(u, target_mask(u, m.ignore_id), e, None)[0][0], v[0]))
                own = loss(Y[i]); res[str(r['start'])] = round(min(loss(Y[j]) for j in sorted((j for j in range(len(R)) if Y[j] != Y[i]), key=lambda j: abs(len(Y[j]) - len(Y[i])))[:rivals]) - own, 3)
            json.dump(res, open(out + '.tmp', 'w')); os.replace(out + '.tmp', out)
            if res: print(f'{k[:60]} {who}: own text wins in {np.mean([x > 0 for x in res.values()]):.0%} of {len(res)}, losers {sorted(x for x in res.values() if x <= 0.3)}', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('step', choices=['text', 'video', 'follow', 'fit']); ap.add_argument('ids', nargs='*'); ap.add_argument('--share', default='0/1', help='i/n: every n-th recording')
    a = ap.parse_args(); [os.makedirs(f'{F}/{d}', exist_ok=True) for d in ('text', 'video', 'crops', 'fit')]
    i, n = map(int, a.share.split('/')); ids = (a.ids or list(plan()))[i::n]
    if a.step == 'follow': video_step(follow())
    else: dict(text=text_step, video=video_step, fit=fit_step)[a.step](ids)
