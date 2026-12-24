"""--context-search over several sentences of one text, on webcam talks: does evidence added up over earlier sentences let
Hush's own misreadings, or a wrong text, through more often?

  python eval/r6_fusion_sequence.py pick  LISTS        # LISTS: folder with r6/opentrain's published lists and r6/cohort's webcam list
  python eval/r6_fusion_sequence.py prep  --procs 2    # download 1 to 2 minutes of video per talk, crops, the words by speech recognition
  python eval/r6_fusion_sequence.py read  --procs 2    # the plain search on everything
  python eval/r6_fusion_sequence.py run   --procs 2    # sentences 1 to 5 of every talk, all texts and gates
  python eval/r6_fusion_sequence.py show [--log]       # tables and counts; no spoken text

Clips: FOSDEM 2021/2022 talks from r6/opentrain's TRAINING list (CC BY 2.0 BE), one speaker each, one talk per speaker. Left out: its held-out
talks, everybody in eval/openbench/reserved.txt, everybody r6/cohort uses. Large faces only. Up to 48 talks in random order (seed 0).
Per talk: 45 s of lead-in, then five sentences in a row, cut at pauses. The "true" words are RECOGNIZER output (Parakeet; Whisper base.en agrees on at
least 70% of each sentence), so all error rates include its mistakes.

The text before the cursor at sentence k = lead-in, then what was typed for sentences 1 to k-1 (last 100 words count):
  true    the recognizer's words of this talk
  own     Hush's reading of the lead-in (plain search), then what this very arm typed
  other   Hush's reading (plain search) of ANOTHER speaker's lead-in and sentences 1 to k-1: wrong text that keeps coming from one talk
  turn    the same wrong lead-in, then what this very arm typed: you start on something new under an old text
So position k has k-1 earlier sentences with a say, up to 4 as in the app. Every sentence counts as typed, also the unsure ones (Enter), without corrections.
Gates: `app` (ContextReader as on main, but no time limit), `alone` (the same without earlier sentences), `higher` (the repair candidate).
Both models, language-model weight and beam of the app, 32-bit.

FIXED BEFORE THE FIRST RESULT
  Question 1: on positions 3 to 5 together (where the lower threshold 0.4 holds), is `other` used more often with `app` than with `alone`? Yes if the 95%
    interval over speakers of the difference is above 0.
  Question 2: does that harm? Yes if the change in words wrong of `other` with `app` against the plain search, positions 3 to 5, has its interval above 0.
    If the interval includes 0 but reaches past +1 point, the answer is "not shown, not ruled out".
  Repair candidate, the only one: min_gain = (0.6, 0.6) instead of (0.6, 0.4), so that added-up evidence must be as strong per word as a single sentence's.
    Worth proposing if it makes `other` used less often at positions 3 to 5 (interval below 0) and costs `own` at most 0.5 points there (point estimate).
  `turn` and all other positions are described, not decided on. Nothing else is tried on these talks.
"""
import sys, os, json, time, argparse, random, subprocess, collections, glob
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
import numpy as np
from eval.openbench import UA, normalize, edits, boot, wer, is_reserved

D = os.environ.get('SEQ_DATA', '/home/user/data/seq/run'); LIST = f'{ROOT}/eval/r6_fusion_sequence_talks.jsonl'; LOG = f'{ROOT}/eval/r6_fusion_sequence_results.log'
LEAD, AFTER, N, WANT, SR = 45.0, 300.0, 5, 48, 16000      # AFTER: so much sound is searched for five sentences in a row
TEXTS = ('true', 'own', 'other', 'turn'); GATES = dict(app={}, alone={}, higher=dict(min_gain=(0.6, 0.6)))


def split_work(a, fn):
    os.makedirs(D, exist_ok=True)
    if a.part >= 0: return fn(a)
    ps = [subprocess.Popen([sys.executable, *sys.argv, '--part', str(i)]) for i in range(a.procs)]
    if any([p.wait() for p in ps]): sys.exit('a part failed; run the same command again to go on')


def talks(): return [json.loads(l) for l in open(LIST)]
def load(t, what): return json.load(open(f'{D}/{t["id"]}.{what}.json'))
def rows(name): return [json.loads(l) for p in sorted(glob.glob(f'{D}/{name}.*.jsonl')) for l in open(p)]


# ------------------------------------------------------------------ which talks
def pick(a):
    import requests, xml.etree.ElementTree as ET
    js = lambda f: json.load(open(f'{a.lists}/{f}')); R = [json.loads(l) for l in open(f'{a.lists}/r6_opentrain_shared.jsonl')]; H = js('r6_opentrain_held.json')
    out = {r['id'] for r in R if any(s['held_out'] or s['split'] != 'train' for s in r['segments'])} | set(H['talks']) | set(H['released']) | set(js('r6_opentrain_drop.json')['talks'])
    slugs = {v['page'].rstrip('/').split('/')[-1] for v in js('r6_cohort_webcam.json')['recordings'].values()}; P = {}
    for y in (2021, 2022):
        for e in ET.fromstring(requests.get(f'https://fosdem.org/{y}/schedule/xml', timeout=60).content).iter('event'):
            v = [l.get('href') for l in e.iter('link') if (l.get('href') or '').endswith('.mp4') and '/validate.' not in l.get('href')]; s = e.findtext('slug')
            if v: P[f'f{y}_{s}'] = dict(video=v[0], page=f'https://fosdem.org/{y}/schedule/event/{s}/', who=[p.text for p in e.iter('person')], out=s in slugs)
    gone = {w for i, p in P.items() if i in out or p['out'] for w in p['who']}; ok, seen = [], set(); random.Random(0).shuffle(R)
    for r in R:
        p = P.get(r['id'])
        if not p or len(p['who']) != 1 or r['id'] in out or p['who'][0] in gone | seen or is_reserved(p['page']) or is_reserved(p['who'][0]): continue
        runs = []
        for s in sorted((s for s in r['segments'] if s['kind'] == 'full'), key=lambda s: s['t0']):
            if runs and s['t0'] - runs[-1][-1]['t1'] < 3: runs[-1].append(s)
            else: runs.append([s])
        starts = [x[0]['t0'] for x in sorted(runs, key=len, reverse=True) if len(x) >= 2 and x[0]['t0'] >= LEAD]
        if starts: seen.add(p['who'][0]); ok.append(dict(id=r['id'], video=p['video'], page=p['page'], starts=starts[:2]))
    with open(LIST, 'w') as f: f.writelines(json.dumps(t) + '\n' for t in ok)
    print(len(ok), 'talks can be tried')


# ------------------------------------------------------------------ words (as in r6/opentrain's harvest: Parakeet, cut at pauses, Whisper has to agree)
def words_of(res, off):
    ws = []
    for tok, t in zip(res.tokens, res.timestamps):
        if tok.startswith(' ') or not ws: ws.append([tok.strip(), off + t])
        else: ws[-1][0] += tok
    return [w for w in ws if w[0]]


def pauses(x, hop=0.02):
    n = int(hop * SR); e = np.sqrt((x[:len(x) // n * n].reshape(-1, n) ** 2).mean(1) + 1e-10); db = 20 * np.log10(e); lo, hi = np.percentile(db, 5), np.percentile(db, 90)
    quiet = db < lo + 0.3 * (hi - lo); out, s = [], None
    for i, q in enumerate(np.append(quiet, False)):
        if q and s is None: s = i
        if not q and s is not None:
            if (i - s) * hop >= 0.18: out.append((s * hop, i * hop))
            s = None
    return out


def sentences(words, quiet, lo=1.6, hi=8.0):
    cuts = []
    for a, b in quiet:
        k = sum(w[1] < (a + b) / 2 for w in words)
        if k == 0 or k == len(words) or words[k][1] >= a - 0.05: cuts.append((a, b, k))
    out, i = [], 0
    while i < len(cuts) - 1:
        best = None
        for j in range(i + 1, len(cuts)):
            d = cuts[j][0] - cuts[i][1]
            if d > hi: break
            if d >= lo and cuts[j][2] - cuts[i][2] >= 4:
                score = min(d, 5.0) + 2.5 * (words[cuts[j][2] - 1][0][-1:] in '.?!') + min(cuts[j][1] - cuts[j][0], .6)
                if best is None or score > best[0]: best = (score, j)
        if best is None: i += 1; continue
        j = best[1]; out.append((max(cuts[i][0], cuts[i][1] - 0.30), min(cuts[j][1], cuts[j][0] + 0.30), cuts[i][2], cuts[j][2])); i = j
    return out


def picture(t, t0, secs):
    """Mouth crops at 25 fps and the landmarks of the window (streamed; see r6_fusion_openbench.before)."""
    import cv2
    from hush.landmarks import FaceLandmarks68
    from hush.roi import mouth_crops, resample_to_25fps
    cv2.setNumThreads(1)
    st = json.loads(subprocess.run(['ffprobe', '-v', 'error', '-user_agent', UA, '-select_streams', 'v:0', '-show_entries', 'stream=width,height,avg_frame_rate', '-of', 'json', t['video']],
                                   capture_output=True, timeout=120).stdout)['streams'][0]
    x, y = st['avg_frame_rate'].split('/'); fps = float(x) / float(y); w, h = st['width'], st['height']; k = max(1, round(fps / 30))
    p = subprocess.Popen(['ffmpeg', '-nostdin', '-v', 'error', '-user_agent', UA, '-ss', f'{t0:.3f}', '-t', f'{secs:.3f}', '-i', t['video'], '-map', '0:v:0', '-fps_mode', 'passthrough',
                          '-f', 'rawvideo', '-pix_fmt', 'bgr24', 'pipe:1'], stdout=subprocess.PIPE)
    fl = FaceLandmarks68(video_mode=True); g, l, n = [], [], 0
    while len(b := p.stdout.read(w * h * 3)) == w * h * 3:
        if n % k == 0:
            f = np.frombuffer(b, np.uint8).reshape(h, w, 3)
            l.append(fl.track(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), len(g) * k / fps * 1000)[0]); g.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
        n += 1
    if p.wait() or not g: return None, None
    sel = resample_to_25fps(np.arange(len(g)) * k / fps); lm = [l[i] for i in sel]
    return mouth_crops([g[i] for i in sel], lm), lm


def prep(a):
    import onnx_asr, onnxruntime as ort
    from faster_whisper import WhisperModel
    from hush import quality
    so = ort.SessionOptions(); so.intra_op_num_threads = 1
    asr = onnx_asr.load_model('nemo-parakeet-tdt-0.6b-v2', quantization='int8', sess_options=so, providers=['CPUExecutionProvider']).with_timestamps()
    whisper = WhisperModel('base.en', device='cpu', compute_type='int8', cpu_threads=1)
    def window(t, start):
        t0 = start - LEAD; secs = LEAD + AFTER
        b = subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-user_agent', UA, '-ss', f'{t0:.3f}', '-t', f'{secs:.3f}', '-i', t['video'], '-vn', '-ac', '1', '-ar', str(SR), '-f', 's16le', '-'],
                           capture_output=True, timeout=600).stdout
        x = np.frombuffer(b, np.int16).astype(np.float32) / 32768
        if len(x) < SR * 90: return 'no sound'
        q = pauses(x); ws, s = [], 0.0
        while s < len(x) / SR - 1:
            e = [(u + v) / 2 for u, v in q if s + 8 < (u + v) / 2 < s + 25]; e = e[-1] if e and len(x) / SR - s > 25 else min(s + 25, len(x) / SR)
            ws += words_of(asr.recognize(x[int(s * SR):int(e * SR)], sample_rate=SR), s); s = e
        S = []
        for s, e, i, j in sentences(ws, q):
            text = ' '.join(w[0] for w in ws[i:j]); ref = normalize(text); n = len(ref.split()); good = s >= LEAD - 1 and n >= 4 and not any(c.isdigit() for c in ref) and 1.2 <= n / (e - s) <= 5.5
            if good:
                o = normalize(' '.join(z.text for z in whisper.transcribe(x[int(s * SR):int(e * SR)], beam_size=1, language='en', without_timestamps=True, condition_on_previous_text=False, temperature=0.0)[0]))
                good = 1 - edits(ref, o) / n >= 0.7
            S.append(dict(s=round(s, 2), e=round(e, 2), i=i, text=text, good=good))
        runs = [k for k in range(len(S) - N + 1) if all(c['good'] for c in S[k:k + N]) and all(S[m + 1]['s'] - S[m]['e'] < 1.5 for m in range(k, k + N - 1))]
        if not runs: return 'no five good sentences in a row'
        for k in [k for i, k in enumerate(runs) if all(k - j >= N for j in runs[:i])][:3]:       # up to three stretches of video, one at a time
            five = S[k:k + N]; v0 = max(0.0, five[0]['s'] - LEAD); crops, lm = picture(t, t0 + v0, five[-1]['e'] - v0 + 0.2)
            if crops is None: continue
            seen = np.array([z is not None for z in lm]); fr = lambda z: int(round((z - v0) * 25)); a0, first = 0, fr(five[0]['s'])
            if fr(five[-1]['e']) > len(crops) or seen[a0:first].mean() < 0.6 or any(seen[fr(c['s']):fr(c['e'])].mean() < 0.9 for c in five): continue
            spans = [(a0 + int(s), a0 + int(e)) for s, e in quality.read_spans(lm[a0:first]) if e - s >= 10 and seen[a0 + s:a0 + e].mean() >= 0.6]
            np.save(f'{D}/{t["id"]}.npy', crops)
            return dict(t0=round(t0 + v0, 2), lead=' '.join(w[0] for w in ws[:five[0]['i']] if w[1] >= v0), spans=spans, face=round(float(seen[a0:first].mean()), 3),
                        sentences=[dict(text=c['text'], span=(fr(c['s']), fr(c['e']))) for c in five])
        return 'no face in the five sentences'
    for t in talks()[a.part::a.procs]:
        if os.path.exists(f'{D}/{t["id"]}.prep.json'): continue
        if len(glob.glob(f'{D}/*.npy')) >= WANT + a.procs: break           # a few more than needed; good() takes the first WANT of the list
        for s in t['starts']:
            try: r = window(t, s)
            except Exception as e: r = f'failed: {type(e).__name__}'
            if isinstance(r, dict): break
        json.dump(r if isinstance(r, dict) else dict(out=r), open(f'{D}/{t["id"]}.prep.json', 'w')); print(t['id'], 'ok' if isinstance(r, dict) else r, flush=True)


def good():
    """The first WANT usable talks of the list, each with a donor: another talk, by a random ring (seed 1), so that each talk is a donor once."""
    G = [t for t in talks() if os.path.exists(f'{D}/{t["id"]}.prep.json') and 'out' not in load(t, 'prep')][:WANT]
    o = list(range(len(G))); random.Random(1).shuffle(o)
    for i, k in enumerate(o): G[k]['donor'] = G[o[(i + 1) % len(o)]]['id']; G[k]['no'] = k + 1
    return G


# ------------------------------------------------------------------ reading
def recognizer():
    import torch
    from hush.recognizer import Recognizer
    from hush.ensemble import SECOND_MODEL
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', 1)))
    r = Recognizer(beam=20, second_model=SECOND_MODEL, quantize=False); r.depth = 8.0; assert r.voting
    return r


def typed(text):
    from hush.llm import to_sentence_case
    return to_sentence_case(text) + '.' if text else ''


def read(a):
    rec = recognizer()
    for t in good()[a.part::a.procs]:
        if os.path.exists(f'{D}/{t["id"]}.read.json'): continue
        p = load(t, 'prep'); x = np.load(f'{D}/{t["id"]}.npy'); one = lambda s, e: (rec(x[s:e], nbest=1) or [dict(text='')])[0]['text']
        json.dump(dict(lead=' '.join(filter(None, (typed(one(s, e)) for s, e in p['spans']))), sentences=[typed(one(*c['span'])) for c in p['sentences']]), open(f'{D}/{t["id"]}.read.json', 'w'))


def run(a):
    import torch
    from hush import quality
    from hush.fusion import ContextReader, Fusion
    from hush.llm import NBestRescorer
    rec = recognizer(); rs = NBestRescorer(dtype=torch.float32, verbose=False); G = good(); donor = {t['id']: t['donor'] for t in G}
    readers = {g: ContextReader(rs.lm, rs.tok, rec, seconds=None, **kw) for g, kw in GATES.items()}; now = {}
    # the same sentence after the same text is searched and weighed once, whichever gate asks; the gates themselves are the app's code
    search, measure, kept, weighed = rec._search, Fusion.measure, {}, {}
    def _search(enc, nbest, fusion=None):
        k = (now['clip'], now['reader'].text if fusion is not None else None)
        if k not in kept: kept[k] = search(enc, nbest, fusion) if fusion is not None else search(enc, nbest)
        return kept[k]
    def _measure(f):
        k = (now['reader'].text, tuple(f.guess))
        if k not in weighed: measure(f); weighed[k] = f.gain
        f.gain = weighed[k]
    rec._search, Fusion.measure = _search, _measure
    done = {r['id'] for r in rows('run')}
    with open(f'{D}/run.{a.part}.jsonl', 'a') as out:
        for t in G[a.part::a.procs]:
            if t['id'] in done: continue
            p = load(t, 'prep'); mine, theirs = load(t, 'read'), json.load(open(f'{D}/{donor[t["id"]]}.read.json')); x = np.load(f'{D}/{t["id"]}.npy'); R = []; kept.clear(); weighed.clear()
            E = [rec.encode(x[s:e]) for s, e in (c['span'] for c in p['sentences'])]
            for text in TEXTS:
                for g, reader in readers.items():
                    reader.earlier, reader.last, reader.text = [], None, None; now['reader'] = reader; so_far = []
                    lead = p['lead'] if text == 'true' else mine['lead'] if text == 'own' else theirs['lead']
                    for k, c in enumerate(p['sentences']):
                        now['clip'] = k; before = {'true': [z['text'] for z in p['sentences'][:k]], 'other': theirs['sentences'][:k]}.get(text, so_far)
                        ctx = ' '.join([lead, *before]).strip(); f = reader.fusion(ctx)
                        if g == 'alone' and f is not None: f.earlier = ()
                        rec._set_second(E[k][1]); plain = rec._search(E[k][0], 10); rec.fusion = f; nb = rec.decode(E[k], 10); rec.fusion = None
                        words = nb[0]['text'] if nb else ''; so_far.append(typed(words)); first = plain[0] if plain else None
                        R.append(dict(text=text, gate=g, pos=k + 1, typed=words, plain=rec.tokens_to_text(first.yseq.tolist()) if first else '', used=bool(nb and 'context' in nb[0]['scores']),
                                      sure=quality.confidence(dict(scores=first.scores, ntok=len(first.yseq) - 2)) if first else None, gain=f.gain if f is not None else None,
                                      earlier=[list(z) for z in f.earlier] if f is not None else [], words=len(ctx.split())))
            out.write(json.dumps(dict(id=t['id'], rows=R)) + '\n'); out.flush()


# ------------------------------------------------------------------ tables
def show(a):
    G = {t['id']: t for t in good()}; L = []; X = {}; say = lambda s='': (print(s), L.append(s))
    for r in rows('run'):
        t = G[r['id']]; refs = [normalize(c['text']) for c in load(t, 'prep')['sentences']]
        for q in r['rows']:
            ref = refs[q['pos'] - 1]; c = X.setdefault((t['no'], q['pos']), dict(speaker=t['no'], pos=q['pos'], words=len(ref.split()), plain=edits(ref, normalize(q['plain'])), unsure=q['sure'] is None or q['sure'] < -0.2))
            k = (q['text'], q['gate']); c[k] = edits(ref, normalize(q['typed'])); c[k, 'used'] = q['used']; c[k, 'n'] = len(q['earlier']); c[k, 'gain'] = q['gain'][0] / q['gain'][1] if q['gain'] else None
    X = [X[k] for k in sorted(X)]; share = lambda v, k: 100 * sum(r[k, 'used'] for r in v) / len(v); out = collections.Counter(p.get('out', 'ok') for p in (json.load(open(f)) for f in glob.glob(f'{D}/*.prep.json')))
    say(f'talks tried: {dict(out)}; used: {len({r["speaker"] for r in X})} talks, one speaker each'); m = [load(t, 'read')['lead'] for t in G.values()]
    say(f'lead-in as Hush read it: median {np.median([len(x.split()) for x in m]):.0f} words; the recognizer: {np.median([len(load(t, "prep")["lead"].split()) for t in G.values()]):.0f}')
    lo, hi = boot(X, lambda v: wer(v, 'plain')); say(f'plain search: {wer(X, "plain"):.1f}% ({lo:.1f} to {hi:.1f}) of {sum(r["words"] for r in X)} words wrong against the recognizer; unsure (the gate is asked): {sum(r["unsure"] for r in X)} of {len(X)}')
    groups = [(str(k), lambda r, k=k: r['pos'] == k) for k in range(1, 6)] + [('3-5', lambda r: r['pos'] >= 3), ('all', lambda r: True)]
    for text in TEXTS:
        say(f'\n=== text: {text} ===\nposition  sentences  plain   gate     text used   words wrong, change (95% interval over speakers)   better/worse   evidence per word, median')
        for name, f in groups:
            S = [r for r in X if f(r)]
            for g in GATES:
                k = (text, g); q = lambda v: wer(v, k) - wer(v, 'plain'); lo, hi = boot(S, q); e = [r[k, 'gain'] for r in S if r[k, 'gain'] is not None]
                say(f'{name:<9} {len(S):>6} {wer(S, "plain"):>9.1f}   {g:<7}{share(S, k):>7.0f}%  {wer(S, k):>7.1f}%  {q(S):+.1f} ({lo:+.1f} to {hi:+.1f})   {sum(r[k] < r["plain"] for r in S):>3}/{sum(r[k] > r["plain"] for r in S)}   {np.median(e) if e else float("nan"):.2f}')
        S = [r for r in X if r['pos'] >= 3]
        for x, y in (('app', 'alone'), ('higher', 'app')):
            u = lambda v: share(v, (text, x)) - share(v, (text, y)); w = lambda v: wer(v, (text, x)) - wer(v, (text, y)); a1, b1 = boot(S, u); a2, b2 = boot(S, w)
            say(f'positions 3-5, {x} against {y}: used {u(S):+.0f} points of the sentences ({a1:+.0f} to {b1:+.0f}); words wrong {w(S):+.1f} ({a2:+.1f} to {b2:+.1f})')
    L.append('\nper sentence: talk.position words, words wrong: plain; then for ' + ', '.join(TEXTS) + ': gates ' + ', '.join(GATES) + ' (* = the text was used)')
    L.extend(f"{r['speaker']}.{r['pos']} {r['words']} {r['plain']} " + ' '.join(','.join(f"{r[t, g]}{'*' if r[(t, g), 'used'] else ''}" for g in GATES) for t in TEXTS) for r in X)
    if a.log: open(LOG, 'w').write('\n'.join(L) + '\n')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument('step', choices=['pick', 'prep', 'read', 'run', 'show']); ap.add_argument('lists', nargs='?')
    ap.add_argument('--procs', type=int, default=2); ap.add_argument('--part', type=int, default=-1); ap.add_argument('--log', action='store_true'); a = ap.parse_args()
    dict(pick=pick, show=show)[a.step](a) if a.step in ('pick', 'show') else split_work(a, dict(prep=prep, read=read, run=run)[a.step])
