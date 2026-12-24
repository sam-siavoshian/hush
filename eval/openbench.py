"""Open lip-reading benchmark: sentences cut from video that its makers publish as public domain or CC BY.

  python eval/openbench.py fetch --split dev               # download and crop the clips (needs ffmpeg; resumable)
  python eval/openbench.py decode --split dev --setup both # main | second | both; app defaults: beam 20, 8-bit decoder
  python eval/openbench.py context RUN.jsonl               # re-rank a run with the true text before (the app's --context; see contexts())
  python eval/openbench.py score RUN.jsonl                 # WER, 95% interval over speakers, by group
  python eval/openbench.py compare BASE.jsonl NEW.jsonl    # paired change with 95% interval

From your own script:
  from eval.openbench import load, wer_table, normalize
  for c in load('dev'): c['id'], c['crops'], c['text'], c['speaker'], c['video']
8-bit runs change a little with the number of threads: keep OPENBENCH_THREADS equal on both sides of a comparison, or use 32-bit.
A run is a JSON-lines file, one clip per line: {"id": ..., "nbest": [{"text": ..., "score": ...}, ...]}; only id and
nbest[0].text are needed for scoring. Tune on dev. Use report once per finished method. sealed was used up on 2026-12-24 and published after.
Not real-life accuracy: a sentence is in only if speech recognizers agree on it, which leaves out rare words (40% of the left-out
sentences have one, 19% of those kept). `score` therefore also prints
sentences with and without a rare word (under 10 uses per million). Everybody in the clips speaks aloud.
Data lives in $OPENBENCH_DATA (default /home/user/data/openbench). Clip lists with sources, licences and credits:
eval/openbench/{dev,report}.jsonl. Write-up: docs/research/r6_openbench.md.
"""
import sys, os, re, json, time, argparse, subprocess, collections, hashlib, glob, urllib.parse
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
DATA = os.environ.get('OPENBENCH_DATA', '/home/user/data/openbench')
LISTS = os.path.join(ROOT, 'eval', 'openbench')
UA = 'hush-openbench/0.1 (open research benchmark)'
MAX_H = 720   # the app's camera height: taller video is scaled down to it before anything else


# ---------------------------------------------------------------- addresses without names of people
# NASA puts names into its file names, so the lists hold a hash of each NASA id plus its centre and year. That is enough to
# find it again in NASA's own catalogue (all 141 were found this way).
def code(text): return hashlib.sha256(text.encode()).hexdigest()[:12]


def nasa_id(url):
    m = re.search(r'images(?:-assets)?\.nasa\.gov/(?:details|video)/([^/]+)', url); return urllib.parse.unquote(m.group(1)) if m else None


def nasa_find(wanted):
    """wanted: {(code, centre, year)} -> {code: NASA id}, from NASA's catalogue; remembered in $OPENBENCH_DATA/nasa_ids.json."""
    import requests
    path = f'{DATA}/nasa_ids.json'; known = json.load(open(path)) if os.path.exists(path) else {}; s = requests.Session(); s.headers['User-Agent'] = UA
    need = collections.defaultdict(set)
    for k, c, y in wanted:
        if k not in known: need[(c, y)].add(k)
    for (c, y), ks in need.items():
        page = 1
        while ks - set(known):
            q = dict(media_type='video', year_start=y, year_end=y, page_size=100, page=page, **({'center': c} if c else {}))
            r = s.get('https://images-api.nasa.gov/search', params=q, timeout=60); r.raise_for_status(); items = r.json()['collection']['items']
            known.update({code(i['data'][0]['nasa_id']): i['data'][0]['nasa_id'] for i in items if code(i['data'][0]['nasa_id']) in ks})
            if len(items) < 100: break
            page += 1; time.sleep(0.2)
        if ks - set(known): print('not found at NASA any more:', ks - set(known))
    if need: os.makedirs(DATA, exist_ok=True); json.dump(known, open(path, 'w'))
    return known


def locate(clips):
    """Fill in the real addresses of NASA clips."""
    N = [c for c in clips if c['media'].startswith('nasa:')]
    if not N: return clips
    ids = nasa_find({(c['media'].split(':')[1], c['nasa_centre'], c['date'][:4]) for c in N}); out = []
    for c in clips:
        k = ids.get(c['media'].split(':')[1]) if c['media'].startswith('nasa:') else None
        if k: q = urllib.parse.quote(k); c = dict(c, media=f'https://images-assets.nasa.gov/video/{q}/{q}~{c["nasa_size"]}.mp4', page=f'https://images.nasa.gov/details/{q}')
        out.append(c)
    return out


def is_reserved(x):
    """Is this recording (page or file address, NASA id) or person (name as in the FOSDEM schedule) used or tried by the benchmark?"""
    R = {w for l in open(f'{LISTS}/reserved.txt') if not l.startswith('#') for w in l.split()}
    f = re.search(r'fosdem\.org/2021/(?:schedule/event/([^/]+)|[^/]+/([^/]+)\.\w+$)', x)
    if f: return 'fosdem21:' + (f.group(1) or f.group(2)) in R
    return 'nasa:' + code(nasa_id(x) or x) in R or 'person:' + code(' '.join(x.lower().split())) in R


def adopt(clips):
    """Clips fetched before 2026-12-23 08:00 had other ids: link the files to the new ones."""
    old = {c['was']: c['id'] for c in clips if c.get('was')}
    for f in glob.glob(f'{DATA}/clips/*.*'):
        a, ext = os.path.splitext(os.path.basename(f)); new = f'{DATA}/clips/{old.get(code(a))}{ext}'
        if code(a) in old and not os.path.exists(new): os.link(f, new)


# ---------------------------------------------------------------- text and scoring
SAME = {'OK': 'OKAY', "'CAUSE": 'BECAUSE', 'CAUSE': 'BECAUSE', "'EM": 'THEM', 'GONNA': 'GOING TO', 'WANNA': 'WANT TO', 'GOTTA': 'GOT TO',
        'ALRIGHT': 'ALL RIGHT', 'COLOUR': 'COLOR', 'FAVOURITE': 'FAVORITE', 'CENTRE': 'CENTER', 'MR': 'MISTER', 'DR': 'DOCTOR', 'VS': 'VERSUS'}


def normalize(text):
    """Upper case, words and apostrophes only, a few spellings of the same spoken word made equal."""
    t = text.upper().replace('\u2019', "'").replace('&', ' AND ').replace('%', ' PERCENT ')
    t = re.sub(r"\b([A-Z])\.(?=[A-Z]\b)", r'\1', t)                 # U.S. -> US.
    t = re.sub(r"[^A-Z0-9' ]+", ' ', t)
    t = re.sub(r'\bTO MORROW\b', 'TOMORROW', t)                     # the lip models' training text splits it
    return ' '.join(SAME.get(w, w) for w in t.split() if w.strip("'"))


def edits(ref, hyp):
    r, h = ref.split(), hyp.split(); d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1])); prev, d[j] = d[j], cur
    return d[len(h)]


def boot(rows, stat, n=2000, seed=0):
    """95% interval of stat(rows) from resampling speakers (all of a speaker's clips move together)."""
    by = collections.defaultdict(list)
    for r in rows: by[r['speaker']].append(r)
    by = list(by.values()); rng = np.random.default_rng(seed)
    v = [stat([r for i in rng.integers(0, len(by), len(by)) for r in by[i]]) for _ in range(n)]
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def wer(rows, key='err'):
    return 100 * sum(r[key] for r in rows) / max(1, sum(r['words'] for r in rows))


def contexts(split):
    """{clip id: what was said before it}, from $OPENBENCH_DATA/context_{split}.json; {} without that file. It is not published:
    people name colleagues and tell personal things there. eval/r6_openbench_build.py makes it from the videos."""
    p = f'{DATA}/context_{split}.json'; return json.load(open(p)) if os.path.exists(p) else {}


def meta(split):
    C = contexts(split); R = [json.loads(l) for l in open(os.path.join(LISTS, split + '.jsonl'))]
    return [dict(r, context=C[r['id']]) if r['id'] in C else r for r in R]


def only(rows, part):
    """part 'first': the 130 dev clips published first; 'new': dev clips by speakers who are not among those."""
    if not part: return rows
    first = set(open(os.path.join(LISTS, 'dev_first130.txt')).read().split()); seen = {c['speaker'] for c in meta('dev') if c['id'] in first}
    return [r for r in rows if (r['id'] in first if part == 'first' else r['speaker'] not in seen)]


def read_run(path, clips=None):
    hyp = {}
    for l in open(path):
        r = json.loads(l); hyp[r['id']] = normalize(r['nbest'][0]['text']) if r['nbest'] else ''
    new = {c['was']: c['id'] for s in ('dev', 'report') if os.path.exists(os.path.join(LISTS, s + '.jsonl')) for c in meta(s) if c.get('was')}
    hyp = {new.get(code(k), k): v for k, v in hyp.items()}   # runs made with the first ids
    if clips is None:
        clips = [c for s in ('dev', 'report') if os.path.exists(os.path.join(LISTS, s + '.jsonl')) for c in meta(s)]
        clips = [c for c in clips if c['id'] in hyp]
        missing = [c['id'] for s in {c['split'] for c in clips} for c in meta(s) if c['id'] not in hyp]
        if missing: print(f'WARNING: {len(missing)} clips of the split are missing from {os.path.basename(path)}; they are not scored')
    out = []
    for c in clips:
        ref = normalize(c['text']); out.append(dict(c, words=len(ref.split()), err=edits(ref, hyp[c['id']]), hyp=hyp[c['id']], ref=ref))
    return out


def groups(rows):
    yield 'all', rows
    for g in ('kind', 'voice'):
        for v in sorted({r[g] for r in rows}): yield f'{g}: {v}', [r for r in rows if r[g] == v]
    for k, a, b in (('rare', 'with a rare word', 'without a rare word'), ('settled', 'text settled by a third recognizer', 'text agreed by the first two')):
        if any(k in r for r in rows): yield a, [r for r in rows if r.get(k)]; yield b, [r for r in rows if not r.get(k)]
    for lo, hi in ((25, 40), (40, 60), (60, 90), (90, 9999)):
        yield f'mouth {lo}-{hi if hi < 9999 else ""} px', [r for r in rows if lo <= r['mouth_px'] < hi]


def wer_table(rows, base=None):
    """Print WER per group; with base (rows of another run, same clips) also the paired change."""
    if base is not None:
        b = {r['id']: r['err'] for r in base}; rows = [dict(r, base=b[r['id']]) for r in rows if r['id'] in b]
    print(f"{'group':36s}{'speakers':>9s}{'clips':>7s}{'words':>7s}{'WER':>8s}  95% interval" + ('      change  95% interval' if base else ''))
    for name, rs in groups(rows):
        ns = len({r['speaker'] for r in rs})
        if not rs: continue
        lo, hi = boot(rs, wer) if ns > 1 else (float('nan'),) * 2
        s = f"{name:36s}{ns:9d}{len(rs):7d}{sum(r['words'] for r in rs):7d}{wer(rs):7.1f}%  {lo:4.1f} to {hi:4.1f}"
        if base is not None and ns > 1:
            f = lambda x: wer(x) - wer(x, 'base'); a, z = boot(rs, f); s += f'   {f(rs):+8.1f}  {a:+.1f} to {z:+.1f}'
        print(s)
    by = collections.defaultdict(list)
    for r in rows: by[r['speaker']].append(r)
    v = sorted((wer(x), k, len(x)) for k, x in by.items())
    if len(v) > 3:
        q = np.percentile([a for a, *_ in v], [0, 25, 50, 75, 100]); print('WER per speaker: lowest %.0f, quarter %.0f, median %.0f, three quarters %.0f, highest %.0f%%' % tuple(q))
        print('  ' + ', '.join(f'{k} {a:.0f}% ({n})' for a, k, n in v))


# ---------------------------------------------------------------- video
def cut(url, t0, t1, save=None):
    """Decode [t0, t1) of a remote or local video. -> frames (list of BGR, at most 720 high), fps. The seek is
    frame-accurate, so everybody gets the same frames. save: also write the piece with its sound to this mp4."""
    p = subprocess.run(['ffprobe', '-v', 'error', *(['-user_agent', UA] if url.startswith('http') else []), '-select_streams', 'v:0', '-show_entries',
                        'stream=width,height,avg_frame_rate', '-of', 'json', url], capture_output=True, timeout=90)
    st = json.loads(p.stdout)['streams'][0]; a, b = st['avg_frame_rate'].split('/'); fps = float(a) / float(b)
    w, h = st['width'], st['height']
    if h > MAX_H: w, h = 2 * round(w * MAX_H / h / 2), MAX_H
    cmd = ['ffmpeg', '-nostdin', '-v', 'error', *(['-user_agent', UA] if url.startswith('http') else []), '-ss', f'{t0:.3f}', '-t', f'{t1 - t0:.3f}', '-i', url,
           '-map', '0:v:0', '-vf', f'scale={w}:{h}:flags=area', '-fps_mode', 'passthrough', '-f', 'rawvideo', '-pix_fmt', 'bgr24', 'pipe:1']
    if save:
        cmd += ['-map', '0:v:0', '-map', '0:a:0?', '-vf', f'scale={w}:{h}:flags=area,format=yuv420p', '-c:v', 'libx264', '-crf', '12', '-preset', 'veryfast', '-c:a', 'aac', '-b:a', '160k', '-y', save]
    raw = subprocess.run(cmd, capture_output=True, timeout=240)
    x = np.frombuffer(raw.stdout, np.uint8); n = x.size // (w * h * 3)
    if not n: raise RuntimeError(raw.stderr.decode()[-300:] or 'no frames')
    return list(x[:n * w * h * 3].reshape(n, h, w, 3)), fps


def as_camera(frames, fps):
    """50 and 60 fps video at half rate, like the app's 30 fps camera. The saved .mp4 keeps the source's rate."""
    k = max(1, round(fps / 30)); return frames[::k], fps / k


def fingerprint(frames):
    """8x8 grey thumbnails of the first, middle and last frame: tells whether you got the same video as we did."""
    import cv2
    return [cv2.resize(cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY), (8, 8), interpolation=cv2.INTER_AREA).ravel().tolist() for i in (0, len(frames) // 2, -1)]


def same_video(a, b, tol=6):
    return float(np.abs(np.array(a, float) - np.array(b, float)).mean()) <= tol


def _fetch(c):
    out = f'{DATA}/clips/{c["id"]}'
    if os.path.exists(out + '.npy') and os.path.exists(out + '.mp4'): return c['id'], 'have'
    from eval.e2e_cremad import HushPipeline
    for k in range(4):
        try:
            frames, fps = cut(c['media'], c['start'], c['end'], out + '.part.mp4'); break
        except Exception as e:
            err = str(e)[:200]; time.sleep(5 * 2 ** k)
    else: return c['id'], 'FAILED ' + err
    if not same_video(fingerprint(frames), c['fingerprint']): return c['id'], 'CHANGED: the source is not the video this clip was cut from'
    x = HushPipeline().crops(*as_camera(frames, fps))
    if x is None: return c['id'], 'FAILED no face'
    np.save(out + '.part.npy', x); os.replace(out + '.part.npy', out + '.npy'); os.replace(out + '.part.mp4', out + '.mp4')
    return c['id'], 'ok'


def load(split='dev', crops=True):
    """The clips of a split, each with: id, crops (T,96,96 uint8, 25 fps), text, speaker,
    context (true text before, only if you have it: contexts()),
    video (path of the full-face clip with sound), kind, voice, mouth_px, source page, licence, credit."""
    out = []; adopt(meta(split))
    for c in meta(split):
        p = f'{DATA}/clips/{c["id"]}'
        if not os.path.exists(p + '.npy'): raise SystemExit(f'{c["id"]} is missing. Run: python eval/openbench.py fetch --split {split}')
        out.append(dict(c, video=p + '.mp4', **(dict(crops=np.load(p + '.npy')) if crops else {})))
    return out


# ---------------------------------------------------------------- the app's models
def recognizer(setup='both', beam=20, lm_weight=None):
    """The app's settings. lm_weight None: the app's choice (0.15 with both models since 4701166, 0.3 before and for one model)."""
    import torch; torch.set_num_threads(int(os.environ.get('OPENBENCH_THREADS', os.cpu_count())))
    from hush.recognizer import Recognizer
    from hush.ensemble import SECOND_MODEL, load_second_model
    if setup == 'second':
        r = Recognizer(beam=beam, quantize=False, lm_weight=0.3 if lm_weight is None else lm_weight)
        r.model = load_second_model(SECOND_MODEL, len(r.token_list), r.train_args)
        from hush.fast import speed_up
        from hush.recognizer import _quantize
        speed_up(r.model); _quantize(r.model.decoder); r.quantize = True; r.set_vocabulary([])
        return r
    r = Recognizer(beam=beam, second_model=SECOND_MODEL if setup == 'both' else None, quantize=True, lm_weight=lm_weight)
    assert setup != 'both' or r.voting, 'second model missing: bash setup_hush.sh'
    return r


def decode(split, setup, out, clips=None, nbest=10, lm_weight=None):
    done = {json.loads(l)['id'] for l in open(out)} if os.path.exists(out) else set()
    rec, t0, n = recognizer(setup, lm_weight=lm_weight), time.time(), 0
    with open(out, 'a') as f:
        for c in clips or load(split):
            if c['id'] in done: continue
            h = rec(c['crops'], nbest=nbest); n += 1
            f.write(json.dumps(dict(id=c['id'], nbest=h)) + '\n'); f.flush()
    if n: print(f'{n} clips, {(time.time() - t0) / n:.2f} s per clip ({setup})')


def rerank(run, out, clips):
    by = {c['id']: c for c in clips}; ids = [json.loads(l)['id'] for l in open(run)]
    if any('context' not in by[i] for i in ids if i in by): raise SystemExit(f'The text before the clips is not published. It belongs in {DATA}/context_dev.json (or _report), see contexts().')
    from hush.llm import NBestRescorer
    lm = NBestRescorer()
    with open(out, 'w') as f:
        for l in open(run):
            r = json.loads(l)
            if r['id'] in by: f.write(json.dumps(dict(id=r['id'], nbest=lm.rerank(r['nbest'], by[r['id']]['context']))) + '\n')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('step', choices=['fetch', 'decode', 'context', 'score', 'compare']); ap.add_argument('runs', nargs='*')
    ap.add_argument('--split', default='dev'); ap.add_argument('--setup', default='both', choices=['main', 'second', 'both'])
    ap.add_argument('--lm-weight', type=float, default=None, help="default: the app's (0.15 with both models since 4701166); the first baselines used 0.3")
    ap.add_argument('--part', default='', choices=['', 'first', 'new'], help='dev only: the first 130 clips, or the clips of speakers added later')
    ap.add_argument('--jobs', type=int, default=6); ap.add_argument('--out', default=''); a = ap.parse_args()
    os.makedirs(f'{DATA}/clips', exist_ok=True); os.makedirs(f'{DATA}/runs', exist_ok=True)
    if a.step == 'fetch':
        from multiprocessing import get_context
        adopt(meta(a.split)); C = locate(meta(a.split))
        with get_context('spawn').Pool(a.jobs, maxtasksperchild=40) as p:
            st = collections.Counter()
            for i, s in p.imap_unordered(_fetch, C):
                st[s.split()[0]] += 1
                if s.split()[0] not in ('ok', 'have'): print(i, s, flush=True)
        print(dict(st))
    elif a.step == 'decode':
        w = a.lm_weight if a.lm_weight is not None else 0.15 if a.setup == 'both' else None   # in the name, so that runs at the old 0.3 are not taken for today's
        out = a.out or f'{DATA}/runs/{a.split}_{a.setup}{"" if w is None else f"_lm{w:g}"}.jsonl'; decode(a.split, a.setup, out, lm_weight=a.lm_weight); print(out); wer_table(read_run(out))
    elif a.step == 'context':
        out = a.out or a.runs[0].replace('.jsonl', '_context.jsonl')
        rerank(a.runs[0], out, [c for s in ('dev', 'report') if os.path.exists(f'{LISTS}/{s}.jsonl') for c in meta(s)]); print(out)
        wer_table(read_run(out), read_run(a.runs[0]))
    elif a.step == 'score': wer_table(only(read_run(a.runs[0]), a.part))
    else: wer_table(only(read_run(a.runs[1]), a.part), only(read_run(a.runs[0]), a.part))
