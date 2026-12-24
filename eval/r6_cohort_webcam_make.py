"""How the second list of eval/cohort.py (speakers W..: people at home webcams) was made; see docs/research/r6_cohort.md.
FOSDEM 2021 online talks, video.fosdem.org, CC BY 2.0 BE; credit: the speaker named on each talk's page.

  index                 FOSDEM 2021 talks by one person, not used by the open benchmark -> web/index.json
  choose                by face size, minutes and hash, before any lip model has read them -> web/plan.json, fill.json
  make [--share i/n]    per talk: download, text, crops, lag -> web/talks/ID.json; the video is deleted afterwards
  lag                   picture against sound, per talk -> web/lag.json
  dry | freeze-tune | freeze   who has enough clips | the 4 tuning people | everyone -> eval/r6_cohort_webcam.json

Same rules as for the NASA list (one face, the same person, mouth moving, two recognizers agree), with six differences. The talk ends for us
where a second face stays in the picture: that is the video call with the host, whose voice can be heard over the speaker's picture. Mouth
motion is compared with the person's own, because a smooth webcam picture moves less than NASA's (72 clips of a person plainly speaking fell
under the fixed limit). Speech is cut at
pauses, the text is Parakeet's, and Whisper may differ in one word in ten. Split by time: test = last third of the talk, training = first two thirds, 30 s apart, because one recording per person is all
there is. The lip model is not asked whether it can read a clip: on hard speakers that would keep the clips Hush reads well. It is used to
measure the lag between picture and sound (r6/opentrain's place() and word_lags()), and a steady lag is corrected.
"""
import sys, os, re, gc, json, time, argparse, collections, hashlib
sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.path.dirname(os.path.abspath(__file__))]
os.environ.setdefault('OPENCV_LOG_LEVEL', 'ERROR')
import numpy as np
from eval import cohort as C
import eval.r6_cohort_find as F
W = f'{C.DATA}/web'
N_TUNE, GAP, FACE, LISTEN, STILL = 4, 30, 58, 45, 0.03   # FACE chose talks from sample frames; clips are cut down to 0.85 of it, 49 pixels


def index():
    import requests, xml.etree.ElementTree as ET
    from eval.openbench import is_reserved
    out, drop, names = [], collections.Counter(), {}
    for e in ET.fromstring(requests.get('https://fosdem.org/2021/schedule/xml', headers={'User-Agent': C.AGENT}, timeout=60).content).iter('event'):
        slug = e.findtext('slug'); page = f'https://fosdem.org/2021/schedule/event/{slug}/'; who = [p.text for p in e.iter('person')]
        mp4 = [l.get('href') for l in e.iter('link') if (l.get('href') or '').endswith('.mp4') and '/validate.' not in l.get('href')]
        h, m = map(int, e.findtext('duration').split(':'))
        why = 'no video' if not mp4 else 'not one person' if len(who) != 1 else 'short' if h * 60 + m < 25 else 'reserved' if any(map(is_reserved, [page, mp4[0], *who])) else ''
        drop[why or 'kept'] += 1
        if not why: names[slug] = who[0]; out.append(dict(id=slug, page=page, url=mp4[0], minutes=h * 60 + m, person=hashlib.sha256(who[0].encode()).hexdigest()[:12]))
    json.dump(out, open(f'{W}/index.json', 'w'), indent=0); json.dump(names, open(f'{W}/names.json', 'w')); print(dict(drop))


def choose():
    """web/minutes.json: {talk id: [minutes alone in view with a face of 130 pixels or more, the same with 58 or more]}, from r6/opentrain's
    table of processed talks (none read by a model of theirs, one named speaker, not frozen) and 16 sampled frames of each other talk.
    First choice: 15 minutes with a large face, as somebody at a desk has. Spares: 25 minutes with a small one beside the slides."""
    M = json.load(open(f'{W}/minutes.json')); I = {t['id']: t for t in json.load(open(f'{W}/index.json'))}; seen, out = set(), dict(large=[], inset=[])
    for kind, col, least in (('large', 0, 15), ('inset', 1, 25)):
        for k in sorted((k for k in M if k in I and M[k][col] >= least), key=C.rank):
            if I[k]['person'] not in seen: seen.add(I[k]['person']); out[kind].append(dict(I[k], kind=kind, minutes_alone=round(M[k][col])))
    json.dump(out['large'], open(f'{W}/plan.json', 'w'), indent=0); json.dump(out['inset'], open(f'{W}/fill.json', 'w'), indent=0)
    print({k: [t['id'] for t in v] for k, v in out.items()})


SR = 16000


# The next three functions are r6/opentrain's (eval/r6_opentrain_harvest.py): cut speech where the sound really pauses. Speakers who are
# not reading talk in long runs that a recognizer does not punctuate, so cutting at sentence ends alone loses most of a talk.
def words_of(res, off):
    """Parakeet word pieces with their start times -> [(word, start, last piece start)]."""
    ws = []
    for tok, t in zip(res.tokens, res.timestamps):
        if tok.startswith(' ') or not ws:
            ws.append([tok.strip(), off + t, off + t])
        else:
            ws[-1][0] += tok; ws[-1][2] = off + t
    return [w for w in ws if w[0]]


def pauses(x, hop=0.02):
    """Quiet stretches (start, end) of a sound, from its short-time energy."""
    n = int(hop * SR); e = np.sqrt((x[:len(x) // n * n].reshape(-1, n) ** 2).mean(1) + 1e-10)
    db = 20 * np.log10(e); lo, hi = np.percentile(db, 5), np.percentile(db, 90)
    quiet = db < lo + 0.3 * (hi - lo)
    out, s = [], None
    for i, q in enumerate(np.append(quiet, False)):
        if q and s is None: s = i
        if not q and s is not None:
            if (i - s) * hop >= 0.18: out.append((s * hop, i * hop))
            s = None
    return out


def sentences(words, quiet, t_end, lo=1.6, hi=8.0):
    """Cut the word stream where the sound really pauses; pieces of lo to hi seconds, with the pause edges as clip edges."""
    cuts = []                                    # (pause start, pause end, index of the first word after it)
    for a, b in quiet:
        k = sum(w[1] < (a + b) / 2 for w in words)
        if k == 0 or k == len(words) or words[k][1] >= a - 0.05:      # a word may not start inside the quiet part's beginning
            cuts.append((a, b, k))
    out, i = [], 0
    while i < len(cuts) - 1:
        best = None
        for j in range(i + 1, len(cuts)):
            d = cuts[j][0] - cuts[i][1]
            if d > hi: break
            if d >= lo and cuts[j][2] - cuts[i][2] >= 4:
                end = words[cuts[j][2] - 1][0][-1:] in '.?!'
                score = min(d, 5.0) + (2.5 if end else 0) + min(cuts[j][1] - cuts[j][0], .6)
                if best is None or score > best[0]: best = (score, j)
        if best is None:
            i += 1; continue
        j = best[1]
        s, e = max(cuts[i][0], cuts[i][1] - 0.30), min(cuts[j][1], cuts[j][0] + 0.30)
        out.append((s, e, words[cuts[i][2]:cuts[j][2]]))
        i = j
    return out


def bridge(st, gap=10.0):
    """Join stretches with short gaps: the face finder loses a face for a moment; each clip's picture is checked again later."""
    out = []
    for a, b in st:
        if out and a - out[-1][1] < gap: out[-1] = (out[-1][0], b)
        else: out.append((a, b))
    return out


def sound(path):
    """Mono, 16 kHz. By ffmpeg: in some talks the sound changes its format on the way, which PyAV's resampler refuses."""
    import subprocess
    b = subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-i', path, '-vn', '-ac', '1', '-ar', str(SR), '-f', 's16le', '-'], capture_output=True, check=True).stdout
    return np.frombuffer(b, np.int16).astype(np.float32) / 32768


def alone(path, min_face):
    """[(from, to)] with one face of at least min_face pixels (at 1280 wide), from the key frames only: 20 times faster than all frames.
    Ends where two faces or more are in 3 of 5 key frames in a row: the call with the host."""
    import av, cv2
    det = cv2.FaceDetectorYN.create(f'{C.DATA}/models/yunet.onnx', '', (640, 360), 0.7); at = []
    with av.open(path) as c:
        s = c.streams.video[0]; s.codec_context.skip_frame = 'NONKEY'; last = -9
        for f in c.decode(s):
            t = float(f.pts * s.time_base)
            if t - last < 2: continue
            last = t; g = f.to_ndarray(format='bgr24'); g = cv2.resize(g, (640, round(640 * g.shape[0] / g.shape[1])), interpolation=cv2.INTER_AREA); det.setInputSize(g.shape[1::-1]); _, B = det.detect(g)
            w = [] if B is None else [b[2] * 2 for b in B if b[2] * 2 > 28]; at.append((t, len(w) == 1 and w[0] >= min_face, len(w) > 1))
    two = [a[2] for a in at]; end = next((i for i in range(len(at)) if two[i] and sum(two[i:i + 5]) >= 3), len(at)); at = at[:end]; out = []
    for (t, ok, _), (u, ok2, _) in zip(at, at[1:]):
        if ok and ok2 and u - t < 15:
            if out and out[-1][1] == t: out[-1] = (out[-1][0], u)
            else: out.append((t, u))
    return out


def text_of(path, min_face):
    """Pieces of speech between real pauses, 1.6 to 8 s, from the stretches with one face, taken evenly over the talk: Parakeet's words, and
    how many of them Whisper base.en hears differently ('err_asr')."""
    import onnx_asr, onnxruntime
    from faster_whisper import WhisperModel
    from hush.trainer import word_errors
    so = onnxruntime.SessionOptions(); so.intra_op_num_threads = 1; so.enable_cpu_mem_arena = False; so.enable_mem_pattern = False   # the arena only grows
    m = F.MODELS.get('m') or WhisperModel('base.en', device='cpu', compute_type='int8', cpu_threads=1)
    m2 = F.MODELS.get('m2') or onnx_asr.load_model('nemo-parakeet-tdt-0.6b-v2', quantization='int8', sess_options=so).with_timestamps()
    F.MODELS.update(m=m, m2=m2); st = bridge(alone(path, min_face), 15); x = sound(path); rows = []
    win = [(u, min(u + 60, b)) for a, b in st for u in np.arange(a, b - 5, 60)]; keep = max(1, LISTEN)
    if len(win) > keep: win = [win[int(i)] for i in np.linspace(0, len(win) - 1, keep)]   # evenly over the talk
    for a, b in win:
        y = x[int(a * SR):int(b * SR)]; q = pauses(y); ws = []; s = 0.0
        while s < len(y) / SR - 1:   # recognize in stretches of up to 25 s, cut in pauses
            e = [(u + v) / 2 for u, v in q if s + 8 < (u + v) / 2 < s + 25]; e = e[-1] if e and len(y) / SR - s > 25 else min(s + 25, len(y) / SR)
            ws += words_of(m2.recognize(y[int(s * SR):int(e * SR)], sample_rate=SR), s); s = e
        for s, e, w in sentences(ws, q, len(y) / SR):
            t = F.norm(' '.join(z[0] for z in w)); n = len(t.split())
            if n < 3 or re.search(r'\d', t) or not 1.2 <= n / (e - s) <= 5.5: continue
            h = F.norm(' '.join(z.text for z in m.transcribe(y[int(s * SR):int(e * SR)], beam_size=1, language='en', without_timestamps=True, condition_on_previous_text=False, temperature=0.0)[0]))
            rows.append(dict(start=round(a + s, 2), end=round(a + e, 2), text=t, err_asr=word_errors(t, h), words=n, asr=h, timed=[[z[0], round(z[1] - s, 2)] for z in w]))
    return st, x, rows


def make(talk):
    import cv2, requests
    out = f'{W}/talks/{talk["id"]}.json'
    if os.path.exists(out): return
    cv2.setNumThreads(1); t0 = time.time(); p = f'{W}/tmp/{talk["id"]}.mp4'; os.makedirs(f'{W}/tmp', exist_ok=True); os.makedirs(f'{W}/crops/{talk["id"]}', exist_ok=True)
    if not os.path.exists(p):
        with requests.get(talk['url'], headers={'User-Agent': C.AGENT}, stream=True, timeout=120) as r, open(p + '.part', 'wb') as f:
            r.raise_for_status(); [f.write(b) for b in r.iter_content(1 << 20)]
        os.replace(p + '.part', p)
    tj = f'{W}/tmp/{talk["id"]}.text.json'
    fresh = not os.path.exists(tj)
    if not fresh: z = json.load(open(tj)); st, rows, x = z['stretches'], z['rows'], sound(p)   # stopped after the text part last time
    else: st, x, rows = text_of(p, 0.85 * FACE); json.dump(dict(stretches=st, rows=rows), open(tj + '.tmp', 'w')); os.replace(tj + '.tmp', tj)
    good = [r for r in rows if r['err_asr'] <= 0.1 * r['words']]
    print(f'{talk["id"]}: one face {sum(b - a for a, b in st) / 60:.0f} min, {len(rows)} pieces, {sum(r["err_asr"] == 0 for r in rows)} heard the same, {len(good)} within one word in ten, {time.time() - t0:.0f}s', flush=True)
    if fresh: return   # the pictures are for the next process, without the 2 GB of the two recognizers
    det = cv2.FaceDetectorYN.create(f'{C.DATA}/models/yunet.onnx', '', (640, 360), 0.7); rec = cv2.FaceRecognizerSF.create(f'{C.DATA}/models/sface.onnx', ''); v = C.Video.__new__(C.Video)
    import av
    v.io = None; v.c = av.open(p); v.s = v.c.streams.video[0]; res = []
    for r in good:
        fr, ts = v.frames(r['start'], r['end']); q = F.look(fr, ts, det, rec, STILL); q = dict(r, **q)
        if 'T' in q:
            c = q.pop('crops'); q['corr'] = {str(k): round(u, 3) for k, u in F.lips_and_sound(q.pop('open'), x, ts[0]).items()}; np.save(f'{W}/crops/{talk["id"]}/{int(r["start"] * 100):07d}.npy', c)
        res.append(q)
    json.dump(dict(stretches=st, sentences=len(rows), rows=res), open(out + '.tmp', 'w')); os.replace(out + '.tmp', out); os.remove(p); gc.collect()
    print(f'{talk["id"]}: {sum("T" in q for q in res)} clips with one face, {time.time() - t0:.0f}s', flush=True)


# The next two functions are r6/opentrain's (eval/r6_opentrain_lag.py).
def place(logp, y, blank=0):
    """First frame of every label on the best CTC path (Viterbi). logp: (T, V)."""
    T, S = len(logp), 2 * len(y) + 1; lab = np.full(S, blank); lab[1::2] = y; e = logp[:, lab]; s = np.full(S, -np.inf); s[:2] = e[0, :2]; back = np.zeros((T, S), np.int8)
    skip = np.zeros(S, bool); skip[3::2] = lab[3::2] != lab[1:-2:2]
    for t in range(1, T):
        c = np.stack([s, np.r_[-np.inf, s[:-1]], np.where(skip, np.r_[-np.inf, -np.inf, s[:-2]], -np.inf)]); back[t] = c.argmax(0); s = c.max(0) + e[t]
    k = S - 1 if s[-1] > s[-2] else S - 2; at = np.zeros(len(y), int); score = s.max()
    for t in range(T - 1, -1, -1):
        if k % 2: at[k // 2] = t
        k -= back[t, k]
    return at, score / T


def word_lags(logp, words, tok):
    """(lip time - sound time) for every word the recognizer timed. words: [(text, start in s)]."""
    from hush.adapt import normalize_text
    from hush.voice import SMALL_NUMBERS
    y, first, ts = [], [], []
    for w, t in words:
        b = w.strip('.,?!:;'); c = normalize_text(SMALL_NUMBERS[int(b)] if b.isdigit() and int(b) < 13 else w); p = tok(c) if c else []
        if p: first.append(len(y)); ts.append(t); y += p
    if len(ts) < 4 or 2 * len(y) + 1 > 2 * len(logp): return None
    at, _ = place(logp, np.array(y)); return at[first] / 25 - np.array(ts)


def usable(talk):
    """The clips of the person who is seen most, speaking -> [clip]."""
    R = [q for q in json.load(open(f'{W}/talks/{talk}.json'))['rows'] if 'T' in q]
    if not R: return []
    E = np.array([np.array(q['emb']) / np.linalg.norm(q['emb']) for q in R]); who = E[(E @ E.T > F.SAME).sum(1).argmax()]; who = E[E @ who > F.SAME].mean(0); who /= np.linalg.norm(who)
    typical = np.median([q['motion'] for q in R])   # under 0.6 of it: only listens
    return [q for q in R if not F.talking(dict(q, motion=q['motion'] / typical * F.MOTION / 0.6), who)]


def lag(n=12):
    """web/lag.json: {talk: [median lag in s, median distance from it, clips]}. Zero is in step: r6/opentrain read 0.00 s on my NASA clips."""
    import torch
    from hush.adapt import to_input
    p = f'{W}/lag.json'; L = json.load(open(p)) if os.path.exists(p) else {}; m, tok = F.lip_model()
    for f in sorted(os.listdir(f'{W}/talks')):
        t = f[:-5]; v = []
        if t in L: continue
        for q in sorted((q for q in usable(t) if q['words'] >= 5), key=lambda q: C.rank(f'{t}@{q["start"]}'))[:n]:
            with torch.no_grad(): lp = m.ctc.ctc_lo(m.encoder(to_input(np.load(f'{W}/crops/{t}/{int(q["start"] * 100):07d}.npy')).unsqueeze(0), None)[0]).log_softmax(-1)[0].numpy()
            d = word_lags(lp, q['timed'], tok)
            if d is not None: v.append(float(np.median(d)))
        L[t] = [round(float(np.median(v)), 3), round(float(np.median(np.abs(np.array(v) - np.median(v)))), 3), len(v)] if v else [0, 9, 0]
        json.dump(L, open(p, 'w')); print(t, 'lag %+.2f s, spread %.2f, %d clips' % tuple(L[t]), flush=True)


def split(cl, n_test=(30, 50), n_rec=20, n_train=(20, 150)):
    """cl: [{'name', 'start', 'end', 'text', 'same'}] of one talk -> {name: split} or None. Test: the end of the talk, about a third of the clips;
    'same' clips (both recognizers heard every word alike) first. Training: what lies at least GAP seconds before, minus test sentences."""
    cl = sorted(cl, key=lambda c: c['start']); k = max(n_test[0], round(len(cl) / 3))
    if len(cl) < n_test[0] + n_rec + n_train[0]: return None
    late = cl[-k:]; t0 = late[0]['start']; test, seen = [], set()
    for c in sorted(late, key=lambda c: (not c['same'], C.rank(c['name']))):
        if c['text'] not in seen and len(test) < n_test[1]: test.append(c); seen.add(c['text'])
    early, used = [], set()
    for c in sorted((c for c in cl if c['end'] <= t0 - GAP), key=lambda c: C.rank(c['name'])):
        if c['text'] not in seen | used: early.append(c); used.add(c['text'])
    if len(test) < n_test[0] or len(early) < n_rec + n_train[0]: return None
    return {c['name']: 'test' for c in test} | {c['name']: 'rec20' if i < n_rec else 'train' for i, c in enumerate(early[:n_rec + n_train[1]])}


DROP = {'hypercore': [51.58, 286.12], 'tims_webrtc_history': [339.55, 347.55]}   # sentences that name a person (r6/memory deleted 8 more from its talks); no host was heard in any test text


def cut(t, d, cl, det, rec):
    """The clips with their final times (moved by the lag d), picture window and crops' numbers. Where the landmark tracker jumps off the
    face, narrower windows are tried (eval/r6_cohort_repair.py). Clips without a usable picture are gone. Kept in web/cut."""
    from eval.r6_cohort_repair import JUMP
    p = f'{W}/cut/{t["id"]}.json'; os.makedirs(f'{W}/cut', exist_ok=True)
    if os.path.exists(p) and (z := json.load(open(p)))['lag'] == d: return z['clips']
    v = C.Video(t['url']); out, fixed = [], 0
    for c in sorted(cl, key=lambda c: c['start']):
        a, b = round(c['start'] + d, 2), round(c['end'] + d, 2); fr = v.frames(a, b)
        tries = []
        for wide in (5, 3, 2.5, 2):
            q = F.look(*fr, det, rec, STILL, wide)
            if 'T' in q: tries.append((q['jump'], -wide, q))
            if 'T' not in q or q['jump'] <= JUMP: break
        jump, wide, q = min(tries, key=lambda z: z[:2]) if tries else (0, 0, None)
        if q is None or jump > 1.5: print('  lost', c['name'], 'no usable picture' if q is None else f'jump {jump:.1f}', flush=True); continue   # with a mouth 18 pixels wide, head movement alone reaches 1.3; true faults start at 2
        fixed += wide != -5; out.append(dict(name=c['name'], start=a, end=b, text=c['text'], same=c['same'], box=q['box'], T=q['T'], mean=q['mean'], face=q['face']))
    print(f'{t["id"]}: {len(out)} of {len(cl)} clips left after cutting with lag {d:+.2f} s, {fixed} with a narrower window', flush=True)
    json.dump(dict(lag=d, clips=out), open(p, 'w')); return out


def freeze(dry=False, only_tune=False, only_cut=None):
    """Tuning: the first 4 people who pass, in the order of plan.json and then fill.json (a hash, fixed before any clip was cut).
    Reporting: everyone after them. People already in the list stay as they are."""
    import cv2
    from eval.r6_cohort_freeze import named
    names = json.load(open(f'{W}/names.json'))   # stays on the machine: a sentence with the speaker's own name is left out
    L = json.load(open(f'{W}/lag.json')); ok = []
    for t in json.load(open(f'{W}/plan.json')) + json.load(open(f'{W}/fill.json')):
        if not os.path.exists(f'{W}/talks/{t["id"]}.json') or t['id'] not in L: continue
        d, spread, n = L[t['id']]; own = named([names[t['id']]]); cl = [dict(q, name=f'{t["id"]}@{q["start"]}', same=q['err_asr'] == 0) for q in usable(t['id']) if not own(q['text'])]; steady = n >= 5 and spread <= 0.2; full = split(cl); s = full if steady else None
        print(f'{t["id"][:44]:44} face {np.median([c["face"] for c in cl] or [0]):3.0f} {len(cl):3} clips, {sum(c["same"] for c in cl):3} heard the same; lag {d:+.2f} s' + f' spread {spread:.2f} on {n}' + (' LEFT OUT ONLY FOR ITS LAG' if full and not steady else ''), dict(collections.Counter(s.values())) if s else 'TOO FEW')
        if s: ok.append((t, d if abs(d) >= 0.06 else 0.0, cl))
    if dry: print(len(ok), 'people'); return
    det = cv2.FaceDetectorYN.create(f'{C.DATA}/models/yunet.onnx', '', (640, 360), 0.7); rec = cv2.FaceRecognizerSF.create(f'{C.DATA}/models/sface.onnx', '')
    if only_cut: [cut(t, d, cl, det, rec) for t, d, cl in ok if t['id'] in only_cut.split(',')]; return
    old = C.cohort(C.WEBCAM); speakers, recs = dict(old['speakers']), dict(old['recordings']); have = [v['video'] for v in recs.values()]; i = 0
    for t, d, cl in ok:
        if only_tune and i == N_TUNE: break
        cl = cut(t, d, cl, det, rec); cl = [c for c in cl if float(c['name'].split('@')[1]) not in DROP.get(t['id'], [])]; s = split(cl)
        if not s: print(t['id'], 'TOO FEW after cutting', flush=True); continue
        i += 1; code, rid = f'W{i:02d}', f'V{i:03d}'
        if i <= len(have): assert have[i - 1] == t['url'], 'the people already listed are not the first who pass'; continue
        recs[rid] = dict(date='2021-02-06', video=t['url'], page=t['page'], licence='CC BY 2.0 BE', lag=d)
        rows = [dict(name=f'{code}_{rid}_{int(round(c["start"] * 100)):07d}', rec=rid, start=c['start'], end=c['end'], text=c['text'], split=s[c['name']], same=c['same'], box=c['box'], T=c['T'], mean=c['mean']) for c in cl if c['name'] in s]
        speakers[code] = dict(group='tune' if i <= N_TUNE else 'test', face_px=round(float(np.median([c['face'] for c in cl if c['name'] in s]))), clips=rows); print(code, t['id'], dict(collections.Counter(s.values())), flush=True)
    C.save(C.WEBCAM, dict(complete=not only_tune, source='FOSDEM 2021 online talks, video.fosdem.org, CC BY 2.0 BE (https://creativecommons.org/licenses/by/2.0/be/). Credit: the speaker named on each page.',
                   recordings=recs, speakers=speakers))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument('step', choices=['index', 'choose', 'make', 'lag', 'freeze', 'dry', 'freeze-tune', 'cut']); ap.add_argument('--share', default='0/1'); ap.add_argument('--plan', default='plan'); ap.add_argument('--only')
    a = ap.parse_args(); os.makedirs(f'{W}/talks', exist_ok=True); i, n = map(int, a.share.split('/'))
    if a.step == 'index': index()
    elif a.step == 'choose': choose()
    elif a.step == 'lag': lag()
    elif a.step == 'cut': freeze(only_cut=a.only)   # ahead of freeze, for talks in parallel: --only ID,ID
    elif a.step in ('freeze', 'dry', 'freeze-tune'): freeze(a.step == 'dry', a.step == 'freeze-tune')
    elif a.only: make(next(t for t in json.load(open(f'{W}/{a.plan}.json')) if t['id'] == a.only))
    else:   # two processes per talk, text and then pictures, so that memory never adds up
        import subprocess
        for t in json.load(open(f'{W}/{a.plan}.json'))[i::n]:
            for _ in range(6):
                if not os.path.exists(f'{W}/talks/{t["id"]}.json'): subprocess.run([sys.executable, __file__, 'make', '--plan', a.plan, '--only', t['id']])
