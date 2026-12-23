"""--context-search (hush/fusion.py) on the open benchmark's dev part, once, with the settings frozen on TED clips.

  python eval/openbench.py fetch --split dev
  python eval/r6_fusion_openbench.py before  --procs 4     # the video before each clip: download, crop, cut like the app
  python eval/r6_fusion_openbench.py read    --procs 3     # Hush reads it: context 'own'
  python eval/r6_fusion_openbench.py decode  --procs 2     # all arms, every clip
  python eval/r6_fusion_openbench.py show [--log]          # tables; prints no spoken text

Contexts, all fixed before the first result:
  true    the words spoken before the clip, from the benchmark's transcript (field `context`)
  own     what Hush itself reads in the BEFORE seconds of video before the clip, cut at pauses by the app's own rule
          (quality.read_spans), every piece kept, as the app window types it. Plain search, no context.
  other   the true text before a clip of another speaker in another recording, drawn at random (seed: the clip's id)
  ownother Hush's own reading of the video before a clip of another speaker in another recording. Added AFTER the results of the three
          above were seen, as a control: does the gate recognise a fitting text, or only one that sounds like Hush? (step `control`)
Arms: plain; pick (--context, picks among 10); search (--context-search with its gate, each sentence on its own).
The words before the clips are not published (openbench.contexts()); without $OPENBENCH_DATA/context_dev.json only the own reading can be made (`read`).
The run was made on the list of 265 clips; 7 were taken out for privacy while it ran. `show` counts the 258 left and, if the
old list is there (dev_before_3f8de92.jsonl), all 265 too.
A clip without the context keeps the plain sentence and counts. 32-bit throughout; language-model weight 0.15; depth 8 as in the app.
"""
import sys, os, json, time, argparse, random, subprocess, collections, glob
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from eval.openbench import DATA, MAX_H, UA, load, locate, meta, normalize, edits, boot, wer

BEFORE = 45.0       # seconds; 100 words, all that the language model reads, take about 40 s to say
R = f'{DATA}/fusion'; CTX = ('true', 'own', 'other')
LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'r6_fusion_openbench_results.log')


def split_work(a, fn):
    """Run the step in a.procs processes; a.part is one of them."""
    os.makedirs(R, exist_ok=True)
    if a.part >= 0: return fn(a)
    ps = [subprocess.Popen([sys.executable, *sys.argv, '--part', str(i)]) for i in range(a.procs)]
    if any(p.wait() for p in ps): sys.exit('a part failed; run the same command again to go on')


def before(a):
    """Frames are read one by one: 45 s of 720p video would not fit in memory as a list of colour pictures."""
    import cv2
    from hush.landmarks import FaceLandmarks68
    from hush.roi import mouth_crops, resample_to_25fps
    from hush import quality
    cv2.setNumThreads(1)
    for c in locate(meta('dev'))[a.part::a.procs]:
        out = f'{R}/{c["id"]}'
        if os.path.exists(out + '.json'): continue
        t0, t1 = max(0.0, c['start'] - BEFORE), c['start']
        if t1 - t0 < 1.0: json.dump(dict(seconds=0, face=0, spans=[]), open(out + '.json', 'w')); continue
        st = json.loads(subprocess.run(['ffprobe', '-v', 'error', '-user_agent', UA, '-select_streams', 'v:0', '-show_entries', 'stream=width,height,avg_frame_rate',
                                        '-of', 'json', c['media']], capture_output=True, timeout=120).stdout)['streams'][0]
        x, y = st['avg_frame_rate'].split('/'); fps = float(x) / float(y); w, h = st['width'], st['height']
        if h > MAX_H: w, h = 2 * round(w * MAX_H / h / 2), MAX_H
        k = max(1, round(fps / 30))
        p = subprocess.Popen(['ffmpeg', '-nostdin', '-v', 'error', '-user_agent', UA, '-ss', f'{t0:.3f}', '-t', f'{t1 - t0:.3f}', '-i', c['media'], '-map', '0:v:0',
                              '-vf', f'scale={w}:{h}:flags=area', '-fps_mode', 'passthrough', '-f', 'rawvideo', '-pix_fmt', 'bgr24', 'pipe:1'], stdout=subprocess.PIPE)
        fl = FaceLandmarks68(video_mode=True); g, l, n = [], [], 0
        while True:
            b = p.stdout.read(w * h * 3)
            if len(b) < w * h * 3: break
            if n % k == 0:
                f = np.frombuffer(b, np.uint8).reshape(h, w, 3)
                l.append(fl.track(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), len(g) * k / fps * 1000)[0]); g.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
            n += 1
        if p.wait() or not g: print(c['id'], 'FAILED, not saved', flush=True); continue
        sel = resample_to_25fps(np.arange(len(g)) * k / fps); lm = [l[i] for i in sel]; seen = np.array([x is not None for x in lm])
        crops = mouth_crops([g[i] for i in sel], lm); spans = []
        if crops is not None:     # the app refuses a take with a face in under 60% of it; here each piece is held to that
            spans = [(int(s), int(e)) for s, e in quality.read_spans(lm) if e - s >= 10 and seen[s:e].mean() >= 0.6]
            np.save(out + '.npy', crops)
        json.dump(dict(seconds=round(t1 - t0, 2), face=round(float(seen.mean()), 3), spans=spans), open(out + '.json', 'w'))


def recognizer():
    import torch
    from hush.recognizer import Recognizer
    from hush.ensemble import SECOND_MODEL
    torch.set_num_threads(int(os.environ.get('OPENBENCH_THREADS', 1)))
    r = Recognizer(beam=20, second_model=SECOND_MODEL, quantize=False); r.depth = 8.0
    assert r.voting and abs(r.beam_search.weights['lm'] - 0.15) < 1e-9
    return r


def read(a):
    from hush.llm import to_sentence_case
    rec = recognizer(); path = f'{R}/own.{a.part}.jsonl'; done = {json.loads(l)['id'] for p in glob.glob(f'{R}/own.*.jsonl') for l in open(p)}
    with open(path, 'a') as f:
        for c in meta('dev')[a.part::a.procs]:
            if c['id'] in done or not os.path.exists(f'{R}/{c["id"]}.json'): continue
            m = json.load(open(f'{R}/{c["id"]}.json')); x = np.load(f'{R}/{c["id"]}.npy') if m['spans'] else None; got = []
            for s, e in m['spans']:
                nb = rec(x[s:e], nbest=1)
                if nb and nb[0]['text']: got.append(to_sentence_case(nb[0]['text']) + '.')
            f.write(json.dumps(dict(id=c['id'], text=' '.join(got), face=m['face'], seconds=m['seconds'], pieces=len(got))) + '\n'); f.flush()


def contexts():
    own = {r['id']: r['text'] for p in glob.glob(f'{R}/own.*.jsonl') for r in map(json.loads, open(p))}; C = meta('dev'); out = {}
    for c in C:
        pool = [d for d in C if d['speaker'] != c['speaker'] and d['media'] != c['media'] and len(d['context'].split()) >= 60]
        out[c['id']] = dict(true=c['context'], own=own.get(c['id'], ''), other=random.Random(c['id']).choice(pool)['context'])
    return out


def decode(a):
    import torch
    from hush.fusion import ContextReader
    from hush.llm import NBestRescorer
    rec = recognizer(); rs = NBestRescorer(dtype=torch.float32, verbose=False); reader = ContextReader(rs.lm, rs.tok, rec); X = contexts()
    assert reader.settings == ContextReader.SETTINGS
    done = {json.loads(l)['id'] for p in glob.glob(f'{R}/arms.*.jsonl') for l in open(p)}
    with open(f'{R}/arms.{a.part}.jsonl', 'a') as f:
        for c in load('dev')[a.part::a.procs]:
            if c['id'] in done: continue
            t = time.time(); e = rec.encode(c['crops']); t_enc = time.time() - t
            t = time.time(); plain = rec.decode(e, 10); r = dict(id=c['id'], t_enc=t_enc, plain=dict(text=plain[0]['text'] if plain else '', sec=time.time() - t))
            for k in CTX:
                x = X[c['id']][k]; words = len(NBestRescorer.last_words(x).split()); r[k] = dict(words=words)
                if not words or not plain: continue
                rs.prime(x); t = time.time(); r[k]['pick'] = dict(text=rs.rerank([dict(h) for h in plain], x)[0]['text'], sec=time.time() - t)
                reader.earlier, reader.last, reader.text = [], None, None        # this sentence alone
                reader.prime(x); t = time.time(); rec.fusion = reader.fusion(x)
                nb = rec.decode(e, 10); gain, fus = rec.fusion.gain, rec.fusion; rec.fusion = None
                r[k]['search'] = dict(text=nb[0]['text'] if nb else '', sec=time.time() - t, used=bool(nb and 'context' in nb[0]['scores']),
                                      gain=gain[0] / gain[1] if gain else None)
            f.write(json.dumps(r) + '\n'); f.flush()


def control(a):
    """Search with the wrong own reading, on the published list. Donor: at least 60 words read, drawn at random (seed: 'own' + the clip's id)."""
    import torch
    from hush.fusion import ContextReader
    from hush.llm import NBestRescorer
    rec = recognizer(); rs = NBestRescorer(dtype=torch.float32, verbose=False); reader = ContextReader(rs.lm, rs.tok, rec); C = load('dev')
    assert reader.settings == ContextReader.SETTINGS
    own = {r['id']: r['text'] for p in glob.glob(f'{R}/own.*.jsonl') for r in map(json.loads, open(p))}
    done = {json.loads(l)['id'] for p in glob.glob(f'{R}/control.*.jsonl') for l in open(p)}
    with open(f'{R}/control.{a.part}.jsonl', 'a') as f:
        for c in C[a.part::a.procs]:
            if c['id'] in done: continue
            x = own[random.Random('own' + c['id']).choice([d['id'] for d in C if d['speaker'] != c['speaker'] and d['media'] != c['media'] and len(own.get(d['id'], '').split()) >= 60])]
            e = rec.encode(c['crops']); reader.earlier, reader.last, reader.text = [], None, None
            reader.prime(x); t = time.time(); rec.fusion = reader.fusion(x); nb = rec.decode(e, 10); gain = rec.fusion.gain; rec.fusion = None
            f.write(json.dumps(dict(id=c['id'], search=dict(text=nb[0]['text'] if nb else '', sec=time.time() - t, used=bool(nb and 'context' in nb[0]['scores']),
                                                            gain=gain[0] / gain[1] if gain else None))) + '\n'); f.flush()


def show(a):
    lines = []; old = f'{DATA}/dev_before_3f8de92.jsonl'; now = meta('dev')
    lists = [('the published dev list', now, True)]
    if os.path.exists(old): lists.append(('the list the run was made on, 7 more clips', [json.loads(l) for l in open(old)], False))
    for name, C, each in lists:
        lines.append(f'=== {name} ({len(C)} clips) ==='); print(lines[-1]); table(C, lines, each); lines.append(''); print()
    if a.log: open(LOG, 'w').write('\n'.join(lines))


def table(C, lines, each):
    A = {r['id']: r for p in sorted(glob.glob(f'{R}/arms.*.jsonl')) for r in map(json.loads, open(p))}
    K = {r['id']: r for p in glob.glob(f'{R}/control.*.jsonl') for r in map(json.loads, open(p))}; full = all(c['id'] in K for c in C); ctx = CTX + (('ownother',) if full else ())
    own = {r['id']: r for p in glob.glob(f'{R}/own.*.jsonl') for r in map(json.loads, open(p))}
    def say(s=''): print(s); lines.append(s)
    say(f"{sum(c['id'] in A for c in C)} of {len(C)} clips decoded"); rows = []
    for c in C:
        if c['id'] not in A: continue
        r = dict(A[c['id']], ownother=K.get(c['id'], {})); ref = normalize(c['text']); d = dict(id=c['id'], speaker=c['speaker'], kind='webcam' if c['kind'] == 'webcam' else 'studio', words=len(ref.split()))
        err = lambda t: edits(ref, normalize(t)); d['plain'] = err(r['plain']['text'])
        for k in ctx:
            d[k, 'has'] = 'search' in r[k]
            for m in ('pick', 'search'): d[k, m] = err(r[k][m]['text']) if m in r[k] else d['plain']
            s = r[k].get('search', {}); d[k, 'used'] = bool(s.get('used')); d[k, 'gain'] = s.get('gain'); d[k, 'sec'] = s.get('sec'); d[k, 'psec'] = r['plain']['sec'] + r[k].get('pick', {}).get('sec', 0)
        d['sec'] = r['plain']['sec']; d['enc'] = r['t_enc']; rows.append(d)
    for g, f in (('webcam', lambda r: r['kind'] == 'webcam'), ('studio', lambda r: r['kind'] == 'studio'), ('all', lambda r: True)):
        S = [r for r in rows if f(r)]; lo, hi = boot(S, lambda x: wer(x, 'plain'))
        say(f"\n{g}: {len(S)} clips, {len({r['speaker'] for r in S})} speakers, {sum(r['words'] for r in S)} words; plain {wer(S, 'plain'):.1f}% ({lo:.1f} to {hi:.1f}), exactly right {sum(r['plain'] == 0 for r in S)}")
        for k in ctx:
            H = [r for r in S if r[k, 'has']]
            say(f"  context {k}: there for {len(H)} clips; gate uses it for {sum(r[k, 'used'] for r in S)} ({100 * sum(r[k, 'used'] for r in H) / max(1, len(H)):.0f}%)")
            for m in (('search',) if k == 'ownother' else ('pick', 'search')):
                q = lambda x: wer(x, (k, m)) - wer(x, 'plain'); lo, hi = boot(S, q)
                say(f"    {m:<7}{wer(S, (k, m)):5.1f}%  {q(S):+.1f} ({lo:+.1f} to {hi:+.1f})   better/worse {sum(r[k, m] < r['plain'] for r in S)}/{sum(r[k, m] > r['plain'] for r in S)}"
                    f"   made right/broken {sum(r[k, m] == 0 < r['plain'] for r in S)}/{sum(r['plain'] == 0 < r[k, m] for r in S)}")
            if k == 'ownother': q = lambda x: wer(x, ('own', 'search')) - wer(x, (k, 'search')); lo, hi = boot(S, q); say(f'    right own reading against wrong one {q(S):+.1f} ({lo:+.1f} to {hi:+.1f})')
            else: q = lambda x: wer(x, (k, 'search')) - wer(x, (k, 'pick')); lo, hi = boot(S, q); say(f'    search against pick {q(S):+.1f} ({lo:+.1f} to {hi:+.1f})')
            G = [r[k, 'gain'] for r in H if r[k, 'gain'] is not None]
            if G: say('    the gate\'s evidence per word (0.6 needed): quarter %.2f, median %.2f, three quarters %.2f' % tuple(np.percentile(G, [25, 50, 75])))
            u = [r[k, 'sec'] for r in H if r[k, 'used']]; n = [r[k, 'sec'] for r in H if not r[k, 'used']]
            say(f"    seconds, mean: used {np.mean(u or [0]):.1f}, not used {np.mean(n or [0]):.1f}" + ('' if k == 'ownother' else f", pick {np.mean([r[k, 'psec'] for r in H]):.1f}"))
        for x, y in (('true', 'other'), ('own', 'true')) + ((('own', 'ownother'), ('ownother', 'other')) if full else ()):
            q = lambda v: 100 * (sum(r[x, 'used'] for r in v) - sum(r[y, 'used'] for r in v)) / len(v); lo, hi = boot(S, q)
            say(f'  gate use, {x} minus {y}: {q(S):+.0f} points of the clips ({lo:+.0f} to {hi:+.0f})')
        say(f"  seconds: encoders {np.mean([r['enc'] for r in S]):.1f}, plain search {np.mean([r['sec'] for r in S]):.1f}")
    # does the gate still tell a fitting context from a wrong one when the first guess is bad?
    say('\nby how wrong the plain sentence is (all clips): share where the gate uses the context')
    for lo, hi in ((0, 0), (0.001, 0.34), (0.34, 0.67), (0.67, 9)):
        S = [r for r in rows if lo <= r['plain'] / r['words'] <= hi]
        say(f'  {"over " if lo else ""}{100 * lo:.0f}-{100 * min(hi, 1):.0f}% wrong ({len(S)} clips): ' + ', '.join(f"{k} {sum(r[k, 'used'] for r in S)}/{sum(r[k, 'has'] for r in S)}" for k in ctx))
    for g in ('webcam', 'studio'):
        S = [r for r in rows if r['kind'] == g]
        for k in ('true', 'own'):
            p = [r[k, 'gain'] for r in S if r[k, 'gain'] is not None]; q = [r['other', 'gain'] for r in S if r['other', 'gain'] is not None]
            if k == 'own' and full: q = [r['ownother', 'gain'] for r in S if r['ownother', 'gain'] is not None]
            sort = 'a wrong own reading' if k == 'own' and full else 'a wrong true text'
            if p and q: say(f"  {g}: chance that the {k} context shows more evidence than {sort}: {np.mean([(x > np.array(q)).mean() for x in p]):.2f}")
        O = [own[c['id']] for c in C if c['id'] in own and ('webcam' if c['kind'] == 'webcam' else 'studio') == g]
        if O:
            e = n = 0
            for c in C:
                h = normalize(own.get(c['id'], {}).get('text', '')).split(); t = normalize(c['context']).split()[-100:]
                if ('webcam' if c['kind'] == 'webcam' else 'studio') != g or len(h) < 10 or len(t) < 10: continue
                e += edits(' '.join(t), ' '.join(h[-len(t):])); n += len(t)
            say(f"  {g}, own reading: median {np.median([len(o['text'].split()) for o in O]):.0f} words from {np.median([o['pieces'] for o in O]):.0f} pieces, under 20 words in {sum(len(o['text'].split()) < 20 for o in O)} of {len(O)}, "
                f"face in view {100 * np.mean([o['face'] for o in O]):.0f}%, about {100 * e / max(1, n):.0f}% of its words wrong (against the last 100 true ones; the ends do not line up exactly)")
    if each:
        lines.append('\nper clip: id, words, words wrong: plain; then for the contexts true, own, other (and ownother, search only): pick, search (* = the gate used the context)')
        lines.extend(' '.join([r['id'], str(r['words']), str(r['plain'])] + [f"{r[k, 'pick']},{r[k, 'search']}{'*' if r[k, 'used'] else ''}" for k in ctx]) for r in rows)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument('step', choices=['before', 'read', 'decode', 'control', 'show'])
    ap.add_argument('--procs', type=int, default=3); ap.add_argument('--part', type=int, default=-1); ap.add_argument('--log', action='store_true'); a = ap.parse_args()
    show(a) if a.step == 'show' else split_work(a, dict(before=before, read=read, decode=decode, control=control)[a.step])
