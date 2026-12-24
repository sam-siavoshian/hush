"""Turn openly licensed talks into labelled lip clips, one talk at a time; the video is deleted after each talk.

    python eval/r6_opentrain_harvest.py index                 # FOSDEM 2021 + 2022 (CC BY 2.0 BE), minus reserved -> $OT/idx/fosdem.json
    python eval/r6_opentrain_harvest.py run --workers 5       # resumable: a finished talk has $OT/done/<id>.json
    python eval/r6_opentrain_harvest.py status
    python eval/r6_opentrain_harvest.py run --reverse         # a second machine, from the end of the list; then there: export --segments FILE
    python eval/r6_opentrain_harvest.py run --segments FILE   # cut the segments that machine found (no recognizers: about half the time)

Per talk: download -> find where one face stays put (YuNet on key frames) -> transcribe up to a few minutes of those
parts (Parakeet TDT 0.6B v2, CC BY 4.0) -> cut sentences at pauses -> a second recognizer (Whisper base.en) must agree
-> Hush's own landmarks and mouth crops at 25 fps -> $OT/clips/<talk>.npz with, per clip, the mouth crops (96x96 grey,
lossless), a face crop (128x128 grey, JPEG 92, jaw to brow with margin), the text, word times and source times.
"""
import os, sys, json, time, argparse, subprocess, traceback, shutil, random, hashlib
os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np
import cv2
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'eval')]
OT = os.environ.get('OT', '/home/user/data/ot')
SR = 16000
MIN_FACE = 58            # face box width in pixels; the mouth is about 0.4 of it
MAX_CLIPS = {'full': 26, 'inset': 14}      # per talk: large faces first, small insets too (they exist in real use as low quality)
MAX_LISTEN = {'full': 420, 'inset': 200}   # seconds transcribed per kind


def free(t, **k):
    from r6_opentrain_data import free as f
    return f(t, **k)


def index():
    import requests, xml.etree.ElementTree as ET
    out = []
    for y in (2021, 2022):
        r = ET.fromstring(requests.get(f'https://fosdem.org/{y}/schedule/xml', timeout=60).content)
        for e in r.iter('event'):                             # links to validate.* are leftovers of the conference and are gone
            mp4 = [l.get('href') for l in e.iter('link') if (l.get('href') or '').endswith('.mp4') and '/validate.' not in l.get('href')]
            if mp4:
                out.append(dict(id=f'f{y}_{e.findtext("slug")}', source=f'FOSDEM {y}', licence='CC BY 2.0 BE', url=mp4[0],
                                page=f'https://fosdem.org/{y}/schedule/event/{e.findtext("slug")}/', room=f'{y}/{e.findtext("room")}',
                                title=e.findtext('title'), persons=[p.text for p in e.iter('person')]))
    os.makedirs(f'{OT}/idx', exist_ok=True)
    out = [t for t in out if t['persons'] and free(t)]
    json.dump(out, open(f'{OT}/idx/fosdem.json', 'w'), indent=0)
    print(len(out), 'talks,', len({p for t in out for p in t['persons']}), 'named speakers')


def index_more():
    """NOT FOR TRAINING: r6/speed tests on these events, so data.free() refuses them. Kept because it finds their files.
    Other online conferences: State of the Map 2021 (CC BY 3.0 or later, from its call for papers; files on media.ccc.de)
    and DebConf 20 and 21 (MIT/Expat licence, from their calls for proposals; files on Debian's archive)."""
    import requests, re, xml.etree.ElementTree as ET
    out = []
    api = 'https://api.media.ccc.de/public'
    for e in requests.get(f'{api}/conferences/sotm2021', timeout=60).json()['events']:
        v = [r for r in requests.get(e['url'], timeout=60).json()['recordings'] if r['mime_type'] == 'video/mp4']
        if v: out.append(dict(id='s2021_' + e['slug'][-60:], source='State of the Map 2021', licence='CC BY 3.0 or later', url=max(v, key=lambda r: r['width'])['recording_url'],
                              page=e['link'], room='sotm2021', title=e['title'], persons=e['persons']))
    for y in (20, 21):
        r = ET.fromstring(requests.get(f'https://debconf{y}.debconf.org/schedule/pentabarf.xml', timeout=60).content)
        base = f'https://meetings-archive.debian.net/pub/debian-meetings/20{y}/DebConf{y}/'
        files = re.findall(r'href="([^"]+[.]webm)"', requests.get(base, timeout=60).text)
        for e in r.iter('event'):
            slug = re.sub(r'[ _]+', '-', re.sub(r"[^a-z0-9 _-]", '', e.findtext('title').lower()))          # by title: the numbers differ
            f = [f for f in files if '.lq.' not in f and re.sub('-+', '-', re.sub(r'^(debconf[0-9]+-)?[0-9]+-', '', f)[:-5])[:40] == re.sub('-+', '-', slug)[:40]]
            if f:
                out.append(dict(id=f'd20{y}_{f[0][:-5][:60]}', source=f'DebConf {y}', licence='MIT (Expat)', url=base + f[0], page=f'https://debconf{y}.debconf.org/schedule/',
                                room=f'debconf{y}', title=e.findtext('title'), persons=[p.text for p in e.iter('person')]))
    seen, keep = set(), []
    for t in out:
        if t['id'] not in seen and t['persons'] and free(t, test_events=True): seen.add(t['id']); keep.append(t)
    json.dump(keep, open(f'{OT}/idx/more.json', 'w'), indent=0)
    print(len(keep), 'talks,', len({p for t in keep for p in t['persons']}), 'named speakers (of', len(out), 'talks before leaving out reserved speakers)')


# ------------------------------------------------------------------ layout: where does one face stay put?
def key_frames(path, step=6):
    """(time, 1280-wide BGR frame) about every `step` s."""
    info = json.loads(subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=width,height:format=duration',
                                      '-of', 'json', path], capture_output=True, text=True).stdout)
    W, H = info['streams'][0]['width'], info['streams'][0]['height']
    dur = float(info['format']['duration'])
    p = subprocess.Popen(['ffmpeg', '-v', 'error', '-threads', '1', '-skip_frame', 'nokey', '-i', path, '-vf', f'fps=1/{step}:round=near', '-f', 'rawvideo',
                          '-pix_fmt', 'bgr24', '-'], stdout=subprocess.PIPE)
    i = 0
    while True:
        b = p.stdout.read(W * H * 3)
        if len(b) < W * H * 3:
            break
        yield i * float(step), np.frombuffer(b, np.uint8).reshape(H, W, 3), dur
        i += 1
    p.wait()


def layout(path, det, step=6, least=11):
    """Runs of key frames whose largest face stays in place: [dict(t0, t1, box, kind)]."""
    runs, cur, dur = [], None, 0
    for t, f, dur in key_frames(path, step):
        det.setInputSize((640, 360))                                  # half size: enough for faces of 64 px and 6 times faster
        faces = det.detect(cv2.resize(f, (640, 360), interpolation=cv2.INTER_AREA))[1]
        if faces is not None: faces[:, :14:2] *= f.shape[1] / 640; faces[:, 1:14:2] *= f.shape[0] / 360
        box = None
        if faces is not None:
            faces = sorted((x for x in faces if x[14] > 0.75), key=lambda x: -x[2])
            if faces and faces[0][2] >= MIN_FACE and (len(faces) == 1 or faces[1][2] < 0.6 * faces[0][2]):
                box = faces[0][:4]
        if cur is not None and box is not None and abs((box[0] + box[2] / 2) - (cur['c'][0])) < 0.7 * cur['w'] \
                and abs((box[1] + box[3] / 2) - cur['c'][1]) < 0.7 * cur['w'] and 0.7 < box[2] / cur['w'] < 1.4:
            cur['boxes'].append(box); cur['t1'] = t
            cur['w'] = float(np.median([b[2] for b in cur['boxes'][-5:]]))
            cur['c'] = (box[0] + box[2] / 2, box[1] + box[3] / 2)
        else:
            if cur is not None:
                runs.append(cur)
            cur = None if box is None else dict(t0=t, t1=t, boxes=[box], w=float(box[2]), c=(box[0] + box[2] / 2, box[1] + box[3] / 2))
    if cur is not None:
        runs.append(cur)
    out = []
    for r in runs:
        if r['t1'] - r['t0'] < least:
            continue
        b = np.array(r['boxes']); w = float(np.median(b[:, 2]))
        out.append(dict(t0=r['t0'] + 1, t1=min(r['t1'], dur), w=w, kind='full' if w >= 130 else 'inset',
                        x0=float(b[:, 0].min() - w * .7), x1=float((b[:, 0] + b[:, 2]).max() + w * .7),
                        y0=float(b[:, 1].min() - w * .7), y1=float((b[:, 1] + b[:, 3]).max() + w * .7)))
    return out, dur


# ------------------------------------------------------------------ speech
def audio(path, t0, t1):
    b = subprocess.run(['ffmpeg', '-v', 'error', '-ss', f'{t0:.3f}', '-t', f'{t1 - t0:.3f}', '-i', path, '-vn', '-ac', '1', '-ar', str(SR),
                        '-f', 's16le', '-'], capture_output=True).stdout
    return np.frombuffer(b, np.int16).astype(np.float32) / 32768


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


# ------------------------------------------------------------------ pictures
def grey_frames(path, t0, t1, box, scale):
    """Grey frames of the box, resampled by time to 25 fps (nearest frame, as the app does)."""
    x0, y0, w, h = box
    b = subprocess.run(['ffmpeg', '-v', 'error', '-threads', '1', '-ss', f'{t0:.3f}', '-i', path, '-t', f'{t1 - t0:.3f}', '-an', '-vf',
                        f'fps=25:round=near,crop={w}:{h}:{x0}:{y0},scale={int(w * scale)}:{int(h * scale)}:flags=bicubic', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'],
                       capture_output=True).stdout
    W, H = int(w * scale), int(h * scale); n = len(b) // (W * H * 3)
    return np.frombuffer(b[:n * W * H * 3], np.uint8).reshape(n, H, W, 3)


def face_crop(grey, lm, size=128):
    """Whole face with some margin, upright by the eyes, scale and place fixed by the clip's median face (LRS3-like)."""
    med = np.median(lm, 0); eyes = med[42:48].mean(0) - med[36:42].mean(0)
    ang = np.degrees(np.arctan2(eyes[1], eyes[0])); mouth = med[48:68].mean(0); mid = med[36:48].mean(0)
    span = 3.1 * max(np.linalg.norm(eyes), 0.9 * np.linalg.norm(mouth - mid))
    out = []
    for g, l in zip(grey, lm):
        c = 0.5 * (l[36:48].mean(0) + l[48:68].mean(0))
        M = cv2.getRotationMatrix2D((float(c[0]), float(c[1])), ang, size / span); M[:, 2] += size / 2 - c
        out.append(cv2.warpAffine(g, M, (size, size), flags=cv2.INTER_AREA if size < span else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
    return np.stack(out)


def pack(frames, ext, args=()):
    enc = [cv2.imencode(ext, f, list(args))[1].ravel() for f in frames]
    return np.concatenate(enc), np.cumsum([0] + [len(e) for e in enc]).astype(np.int32)


def unpack(buf, off):
    return np.stack([cv2.imdecode(buf[a:b], cv2.IMREAD_GRAYSCALE) for a, b in zip(off[:-1], off[1:])])


class Tools:
    def __init__(self):
        import onnx_asr, onnxruntime as ort
        from faster_whisper import WhisperModel
        so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1; so.enable_cpu_mem_arena = False; so.enable_mem_pattern = False   # 1 GB less per worker
        self.asr = onnx_asr.load_model('nemo-parakeet-tdt-0.6b-v2', quantization='int8', sess_options=so, providers=['CPUExecutionProvider']).with_timestamps()
        self.whisper = WhisperModel('base.en', device='cpu', compute_type='int8', cpu_threads=1)
        self.det = cv2.FaceDetectorYN.create(f'{OT}/models/yunet.onnx', '', (640, 360), 0.7)


def one_face_tracker():
    """Hush's landmark tracker limited to one face: the picture is already cut to one, and with room for three
    MediaPipe searches every frame for the other two (twice the time)."""
    from hush import landmarks as L
    t = L.FaceLandmarks68.__new__(L.FaceLandmarks68)
    t.lm = L.vision.FaceLandmarker.create_from_options(L.vision.FaceLandmarkerOptions(
        base_options=L.mp_python.BaseOptions(model_asset_path=L.DEFAULT_MODEL), running_mode=L.vision.RunningMode.VIDEO, num_faces=1,
        min_face_detection_confidence=0.5, min_face_presence_confidence=0.5, min_tracking_confidence=0.5))
    t.video_mode, t._last_t, t.stay, t._last = True, -1, False, None
    return t


def process(talk, tools, path):
    from hush.voice import clean
    from hush.trainer import word_errors
    if 'segments' in talk:
        if any('box' not in c for c in talk['segments']):                      # cut before boxes were kept: found again, always the same
            runs = layout(path, cv2.FaceDetectorYN.create(f'{OT}/models/yunet.onnx', '', (640, 360), 0.7))[0]
            for c in talk['segments']:
                for r in runs:
                    if r['kind'] == c['kind'] and r['t0'] <= c['t0'] and c['t1'] <= r['t1'] + 1: c.update(box=box_of(r), face=float(r['w'])); break          # not rounded: it sets the enlargement
            talk['segments'] = [c for c in talk['segments'] if 'box' in c]
        if tools: talk['segments'] = [c for c in talk['segments'] if 'text' in c or hear(c, path, tools)]
        return cut(talk, path, talk['segments'], dict(id=talk['id'], clips=0, drop={}, via='segments'), time.time())
    st = dict(id=talk['id'], clips=0, drop={}); T = time.time()
    if talk['source'].startswith('NASA'):
        z = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=width,height', '-of', 'csv=p=0', path], capture_output=True, text=True).stdout.strip().strip(',')
        if z != '1280,720': return dict(st, drop={f'picture size {z}': 1})
    def drop(k): st['drop'][k] = st['drop'].get(k, 0) + 1
    edited = talk['source'].startswith('NASA')                                  # edited films change the picture every few seconds, talks do not
    runs, dur = layout(path, tools.det, 2, 4) if edited else layout(path, tools.det); short = 3 if edited else 6
    st.update(dur=dur, runs=[[round(r['t0']), round(r['t1']), round(r['w']), r['kind']] for r in runs]); st['t_layout'] = round(time.time() - T, 1)
    rng = random.Random(talk['id']); cand = []
    for kind in ('full', 'inset'):
        # windows of at most 60 s spread over the kind's runs
        win = [(t, min(t + 60, r['t1']), r) for r in runs if r['kind'] == kind for t in np.arange(r['t0'], r['t1'] - short, 60)]
        rng.shuffle(win); left = 200 if edited else MAX_LISTEN[kind]; most = 12 if edited else MAX_CLIPS[kind]; got = 0
        for a, b, r in win:
            if left <= 0 or got >= most * 1.3: break
            left -= b - a
            x = audio(path, a, b)
            if len(x) < SR * (2.5 if edited else 4) or np.sqrt((x ** 2).mean()) < 0.002: drop('silent'); continue
            q = pauses(x); ws = []; s = 0.0                                   # recognize in stretches of up to 25 s cut in pauses
            while s < len(x) / SR - 1:
                e = [(u + v) / 2 for u, v in q if s + 8 < (u + v) / 2 < s + 25]
                e = e[-1] if e and len(x) / SR - s > 25 else min(s + 25, len(x) / SR)
                ws += words_of(tools.asr.recognize(x[int(s * SR):int(e * SR)], sample_rate=SR), s); s = e
            for s, e, w in sentences(ws, q, len(x) / SR):
                text, why = clean(' '.join(z[0] for z in w))
                if text is None: drop('text: ' + why); continue
                n = len(text.split())
                if not 1.2 <= n / (e - s) <= 5.5: drop('rate'); continue
                got += 1; cand.append((kind, r, a, s, e, w, text, x[int(s * SR):int(e * SR)]))
    st['t_asr'] = round(time.time() - T, 1)
    def agreed():                                 # one at a time, so that no more is transcribed twice than is kept
        for kind, r, a, s, e, w, text, snd in cand:
            if keep[kind] >= (12 if edited else MAX_CLIPS[kind]): continue
            c = agree_on(kind, r, a, s, e, w, text, snd)
            if c: yield c
    def agree_on(kind, r, a, s, e, w, text, snd):
        other = ' '.join(z.text for z in tools.whisper.transcribe(snd, beam_size=1, language='en', without_timestamps=True, condition_on_previous_text=False,
                                                                  temperature=0.0)[0])
        o, _ = clean(other); n = len(text.split())
        agree = 1 - word_errors(text, o or '') / n
        if agree < 0.7: drop('recognizers disagree'); return None
        return dict(kind=kind, t0=round(a + s, 2), t1=round(a + e, 2), box=box_of(r), face=round(float(r['w']), 1), text=text, whisper=o or other,
                    agree=round(agree, 3), words=[[z[0], round(z[1] - s, 2)] for z in w])
    keep = {'full': 0, 'inset': 0}
    return cut(talk, path, agreed(), st, T, keep)


def box_of(r):
    x0, y0 = max(0, int(r['x0'])) // 2 * 2, max(0, int(r['y0'])) // 2 * 2
    return [x0, y0, int(min(1280, r['x1']) - x0) // 2 * 2, int(min(720, r['y1']) - y0) // 2 * 2]


def hear(c, path, tools):
    """Public lists hold times, not what was said: recognize the segment again here. False if the two recognizers disagree."""
    from hush.voice import clean
    from hush.trainer import word_errors
    x = audio(path, c['t0'], c['t1']); w = words_of(tools.asr.recognize(x, sample_rate=SR), 0.0); text, _ = clean(' '.join(z[0] for z in w))
    if text is None: return False
    o = clean(' '.join(z.text for z in tools.whisper.transcribe(x, beam_size=1, language='en', without_timestamps=True, condition_on_previous_text=False, temperature=0.0)[0]))[0] or ''
    agree = 1 - word_errors(text, o) / len(text.split()); c.update(text=text, whisper=o, agree=round(agree, 3), words=[[z[0], round(z[1], 2)] for z in w])
    return agree >= 0.7


def cut(talk, path, segments, st, T, keep=None):
    """Mouth and face crops of the segments (from this machine's recognizers or from another machine's list) -> $OT/clips/<talk>.npz"""
    from hush.roi import interpolate, mouth_crops
    keep = {'full': 0, 'inset': 0} if keep is None else keep; out, meta = {}, []
    def drop(k): st['drop'][k] = st['drop'].get(k, 0) + 1
    for c in segments:
        kind, t0, t1 = c['kind'], c['t0'], c['t1']
        scale = max(1.0, 200 / c['face'])                                      # small insets are enlarged for the landmark model
        fr = grey_frames(path, t0, t1, c['box'], scale)
        if len(fr) < 25 * (t1 - t0) * .8 or len(fr) < 30: drop('short video'); continue
        trk = one_face_tracker(); lm = [trk.track(f, i * 40)[0] for i, f in enumerate(fr)]; trk.close()
        miss = sum(l is None for l in lm) / len(lm)
        if miss > 0.1: drop('no face'); continue
        lm = interpolate(lm); L = np.stack(lm)
        eye = np.linalg.norm(L[:, 36:42].mean(1) - L[:, 42:48].mean(1), axis=1)
        jump = np.linalg.norm(np.diff(L.mean(1), axis=0), axis=1).max() / np.median(eye)
        if jump > 0.6: drop('cut or jump'); continue
        g = np.stack([cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in fr])
        gap = float(np.median(np.linalg.norm(L[:, 62] - L[:, 66], axis=1) / eye)); move = float(np.std(np.linalg.norm(L[:, 62] - L[:, 66], axis=1) / eye))
        same = float((np.abs(np.diff(g[:, ::4, ::4].astype(np.int16), axis=0)).mean((1, 2)) < 0.02).mean())     # frozen picture
        if same > 0.5: drop('frozen picture'); continue
        if move < 0.012: drop('mouth still'); continue
        crops = mouth_crops(list(g), lm)
        if crops is None: drop('no crop'); continue
        k = c.get('k', len(meta))                                              # a shared list keeps its clip numbers
        out[f'm{k}'], out[f'mo{k}'] = pack(crops, '.png', (cv2.IMWRITE_PNG_COMPRESSION, 6))
        out[f'f{k}'], out[f'fo{k}'] = pack(face_crop(g, L), '.jpg', (cv2.IMWRITE_JPEG_QUALITY, 92))
        yaw = float(np.median((L[:, 30, 0] - L[:, 36:48, 0].mean(1)) / eye))
        meta.append(dict(c, k=k, n=len(crops), mouth=round(float(np.median(np.linalg.norm(L[:, 48] - L[:, 54], axis=1))) / scale, 1),
                         yaw=round(yaw, 3), gap=round(gap, 3), move=round(move, 4), jump=round(float(jump), 3), light=round(float(crops.mean()), 1),
                         same=round(same, 2)))
        keep[kind] += 1
    if meta:
        out['meta'] = np.frombuffer(json.dumps(meta).encode(), np.uint8)
        np.savez(f'{OT}/clips/{talk["id"]}.tmp.npz', **out); os.replace(f'{OT}/clips/{talk["id"]}.tmp.npz', f'{OT}/clips/{talk["id"]}.npz')
    st.update(clips=len(meta), kinds=keep, secs=round(sum(m['n'] for m in meta) / 25, 1), t_total=round(time.time() - T, 1))
    return st


def large_faces(least=130):
    """Talks with one large face in at least a third of 16 sampled frames (r6/cohort's eval/r6_cohort_webcam_screen.tsv, if it is here)."""
    f, out = f'{OT}/idx/webcam_screen.tsv', set()
    for l in open(f) if os.path.exists(f) else []:
        c = l.rstrip('\n').split('\t')
        if l[0] == '#' or c[0] == 'talk' or len(c) < 3: continue
        frames = [[int(x) for x in q.split(',')] for q in c[2].split(';') if q]                       # frames split by ';', faces in one by ','
        if sum(len(q) == 1 and q[0] >= least for q in frames) >= 5: out.add('f2021_' + c[0])
    return out


def claim(tid):
    """One worker per talk, also after a crash: the claim file holds the process id and is void once that process is gone."""
    f = f'{OT}/tmp/{tid}.claim'
    try:
        with open(f, 'x') as h: h.write(str(os.getpid()))
        return True
    except FileExistsError:
        pid = open(f).read().strip()
        if pid and os.path.exists(f'/proc/{pid}'): return False
        os.remove(f)
        return claim(tid)


def worker(i, n, talks):
    import signal
    cv2.setNumThreads(1); tools = None if talks and all('text' in c for t in talks for c in t.get('segments', [{}])) else Tools(); tmp = f'{OT}/tmp/w{i}'
    os.makedirs(tmp, exist_ok=True)
    for t in talks:
        fin = f'{OT}/done/{t["id"]}.json'
        if os.path.exists(fin) or not claim(t['id']): continue
        if os.path.exists(fin): continue
        if shutil.disk_usage(OT).free < 6e9: print('disk nearly full: stopping', flush=True); return
        if t.get('segments') == []: json.dump(dict(id=t['id'], clips=0, via='segments'), open(fin, 'w')); continue      # nothing usable, says the list
        f = f'{tmp}/v.mp4'; a = time.time()
        try:
            signal.alarm(900)
            for k in range(3):
                if subprocess.run(['curl', '-sSL', '--fail', '-m', '600', '--max-filesize', '2000000000', '-o', f, t['url']], capture_output=True).returncode == 0: break
                time.sleep(5 * (k + 1))
            else:
                raise RuntimeError('download failed')
            d = time.time() - a; st = process(t, tools, f); st['t_download'] = round(d, 1); st['mb'] = round(os.path.getsize(f) / 1e6)
        except Exception as e:
            st = dict(id=t['id'], clips=0, error=f'{type(e).__name__}: {e}', tb=traceback.format_exc()[-600:])
        finally:
            signal.alarm(0)
            if os.path.exists(f): os.remove(f)
        json.dump(st, open(fin + '.tmp', 'w')); os.replace(fin + '.tmp', fin)
        print(time.strftime('%H:%M:%S'), t['id'], {k: st.get(k) for k in ('clips', 'kinds', 'drop', 't_download', 't_layout', 't_asr', 't_total', 'error')}, flush=True)


def plain_text(t, c):
    """No speaker of the talk is named in the segment: only such segments go in a public list."""
    import re, unicodedata
    fold = lambda x: set(re.findall(r'[a-z]{3,}', unicodedata.normalize('NFKD', x).encode('ascii', 'ignore').decode().lower()))
    return not fold(' '.join(t['persons'])) & fold(c['text'] + ' ' + c['whisper'] + ' ' + ' '.join(w[0] for w in c['words'])) and ' NAME IS ' not in f" {c['text']} "


def export(path):
    """What another machine needs to cut the same segments: talk id, times, face box. No crops, no words: public lists hold no spoken sentences. Talks without clips
    are listed too (empty), so that nobody works through them again."""
    import glob
    T = {t['id']: t for t in json.load(open(f"{OT}/idx/fosdem.json"))}; n = 0
    with open(path, 'w') as f:
        for d in sorted(glob.glob(f'{OT}/done/*.json')):
            d = json.load(open(d)); z = f'{OT}/clips/{d["id"]}.npz'
            if 'error' in d or d['id'] not in T: continue
            m = [{k: c[k] for k in ('kind', 't0', 't1', 'box', 'face')} for c in json.loads(np.load(z)['meta'].tobytes())
                 if 'box' in c and plain_text(T[d['id']], c)] if os.path.exists(z) else []
            n += len(m); f.write(json.dumps(dict(id=d['id'], segments=m)) + '\n')
    print(n, 'segments ->', path)


def load(path, faces=False):
    """[(meta, mouth crops (T,96,96) or face crops (T,128,128))] of one talk."""
    z = np.load(path); a, b = ('f', 'fo') if faces else ('m', 'mo')
    return [(m, unpack(z[f'{a}{m["k"]}'], z[f'{b}{m["k"]}'])) for m in json.loads(z['meta'].tobytes())]


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cmd'); ap.add_argument('--workers', type=int, default=5); ap.add_argument('--limit', type=int)
    ap.add_argument('--index', default='fosdem'); ap.add_argument('--only', type=int); ap.add_argument('--reverse', action='store_true', help='from the end of the list, to share it with another machine')
    ap.add_argument('--segments', help='run: cut only the segments of this list; export: write it'); a = ap.parse_args()
    if a.cmd == 'index':
        index()                                       # index_more(): test events of r6/speed, not for training
    elif a.cmd == 'worker':
        talks = []                                    # the indexes in turn; inside each a mixed order, so that any prefix is a fair sample
        for x in a.index.split(','): talks += sorted(json.load(open(f'{OT}/idx/{x}.json')), key=lambda t: hashlib.md5(t['id'].encode()).hexdigest())
        from r6_opentrain_data import held                # talks held back come first: their faces are needed to leave look-alikes out
        kept = held(); big = large_faces(); talks.sort(key=lambda t: (t['id'] not in kept, t['id'] not in big))     # then talks with a large live face
        if a.reverse: talks = talks[::-1]
        if a.segments:                                  # talks that are not in this machine's index (reserved ones) are never cut
            S = {x['id']: x['segments'] for x in map(json.loads, open(a.segments))}; talks = [dict(t, segments=S[t['id']]) for t in talks if t['id'] in S]
        worker(a.only, a.workers, talks[:a.limit])
    elif a.cmd == 'run':
        for d in ('clips', 'done', 'tmp', 'log'): os.makedirs(f'{OT}/{d}', exist_ok=True)
        start = lambda i: subprocess.Popen([sys.executable, __file__, 'worker', '--only', str(i), '--index', a.index] + (['--limit', str(a.limit)] if a.limit else []) + ['--reverse'] * a.reverse + (['--segments', a.segments] if a.segments else []),
                                           stdout=open(f'{OT}/log/w{i}.log', 'a'), stderr=subprocess.STDOUT)
        ps = {i: start(i) for i in range(a.workers)}
        while ps:                                     # a worker that died (memory) is started again
            time.sleep(5)
            for i, p in list(ps.items()):
                if p.poll() is not None:
                    del ps[i]
                    if p.returncode != 0: ps[i] = start(i)
    elif a.cmd == 'export': export(a.segments)
    elif a.cmd == 'status':
        import glob, collections
        s = [json.load(open(f)) for f in glob.glob(f'{OT}/done/*.json')]; c = collections.Counter()
        for x in s: c.update(x.get('drop') or {})
        print(len(s), 'talks done;', sum(x['clips'] > 0 for x in s), 'gave clips;', sum(x['clips'] for x in s), 'clips,', round(sum(x.get('secs', 0) for x in s) / 3600, 2), 'h;',
              sum('error' in x for x in s), 'errors; dropped:', dict(c.most_common()))
