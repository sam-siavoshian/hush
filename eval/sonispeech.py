"""How much worse does Hush read silent mouthing than speech aloud? Measured on SoniSpeech, on your own computer.

SoniSpeech (Zhang et al., Interspeech 2026, https://doi.org/10.7298/xjjr-9m85, CC BY-NC 4.0: research only) has one
person saying the same sentences aloud and silently in front of a laptop camera. Download a zip in a browser, then:

  uv run python eval/sonispeech.py ~/Downloads/SoniSpeech_05_of_09.zip          # the sessions recorded both ways
  uv run python eval/sonispeech.py ZIP [ZIP ...] --list                         # only show what is inside
  uv run python eval/sonispeech.py ZIP --sessions silent_train_074,voiced_eval_016    # chosen sessions
  uv run python eval/sonispeech.py ZIP --prepare                                # only cut the clips a training test needs
  uv run python eval/sonispeech.py --clean                                      # delete everything it saved

It reads the zip as it is (one session video at a time is unpacked to a temporary folder and deleted again), uses the
original models without anybody's personal training, and sends nothing anywhere. Mouth crops and results are kept in
~/.cache/hush-sonispeech, so a run that was stopped goes on where it was. Never reads or writes ~/.hush.
"""
import argparse, collections, contextlib, json, os, re, shutil, sys, tempfile, time, zipfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

OUT = os.path.expanduser('~/.cache/hush-sonispeech')
PATH = re.compile(r'(?:^|/)SoniSpeech_(voiced|silent)_(train|eval)/session_(\d+)/(video\.mp4|transcript\.json)$')


@contextlib.contextmanager
def quiet():
    """MediaPipe writes some twenty log lines for every face tracker, straight to the terminal: hold them back."""
    sys.stderr.flush(); old, null = os.dup(2), os.open(os.devnull, os.O_WRONLY); os.dup2(null, 2)
    try:
        yield
    finally:
        os.dup2(old, 2); os.close(old); os.close(null)


def sessions(zips):
    """'silent_eval_013' -> dict(zip, mode, split, number, video, transcript, bytes)"""
    out = {}
    for z in zips:
        with zipfile.ZipFile(z) as f:
            for i in f.infolist():
                m = None if '__MACOSX' in i.filename else PATH.search(i.filename)
                if not m: continue
                s = out.setdefault(f'{m[1]}_{m[2]}_{m[3]}', dict(zip=z, mode=m[1], split=m[2], number=m[3]))
                s['video' if m[4] == 'video.mp4' else 'transcript'] = i.filename
                if m[4] == 'video.mp4': s['bytes'] = i.file_size
    return {k: s for k, s in sorted(out.items()) if 'video' in s and 'transcript' in s}


def both_ways(S):
    """Names of the sessions whose number is there aloud and silently, evaluation sessions first, silent and aloud in turn."""
    return [f'{m}_{sp}_{n}' for sp in ('eval', 'train') for n in sorted({s['number'] for s in S.values() if s['split'] == sp})
            if f'silent_{sp}_{n}' in S and f'voiced_{sp}_{n}' in S for m in ('silent', 'voiced')]


def training_set(S, aloud=6):
    """Sessions a training test needs: all silent ones, and some spoken ones that no silent session repeats."""
    repeated = {(s['split'], s['number']) for s in S.values() if s['mode'] == 'silent'}
    spoken = [k for k, s in S.items() if s['mode'] == 'voiced' and s['split'] == 'train' and (s['split'], s['number']) not in repeated]
    return [k for k, s in S.items() if s['mode'] == 'silent'] + spoken[:aloud]


def utterances(s):
    with zipfile.ZipFile(s['zip']) as f:
        d = json.loads(f.read(s['transcript']).decode('utf-8'))
    return sorted(((float(v['start']), float(v['end']), k, v['transcript']) for k, v in d.items()), key=lambda u: u[0])


def crop_session(name, s):
    """Mouth crops of every sentence of a session, by the app's own pipeline. Returns the sentences' records."""
    import cv2
    from hush.landmarks import FaceLandmarks68
    from hush.roi import mouth_crops, resample_to_25fps
    index = f'{OUT}/{name}.json'
    if os.path.exists(index):
        return json.load(open(index))
    U, recs, t0 = utterances(s), [], time.time()

    def finish(u, grays, lms, ts, black):
        start, end, uid, text = u; crops = None
        seen = sum(l is not None for l in lms)
        if len(grays) >= 10 and seen >= 0.8 * len(lms):
            sel = resample_to_25fps(np.array(ts) - ts[0]); crops = mouth_crops([grays[i] for i in sel], [lms[i] for i in sel])
        r = dict(id=uid, session=name, mode=s['mode'], split=s['split'], text=text, seconds=round(end - start, 3), camera_frames=len(grays),
                 black_frames=black, face_seen=round(seen / max(1, len(lms)), 3), file=None if crops is None else f'{name}_{uid}.npy')
        if crops is not None: np.save(f'{OUT}/{r["file"]}', crops)
        recs.append(r); print(f'\r  {name}: {len(recs)}/{len(U)} sentences cut out ({time.time() - t0:.0f} s)', end='', flush=True)

    with tempfile.TemporaryDirectory(prefix='hush-soni-') as tmp:
        with zipfile.ZipFile(s['zip']) as f, f.open(s['video']) as a, open(f'{tmp}/v.mp4', 'wb') as b:
            shutil.copyfileobj(a, b, 1 << 22)
        cap = cv2.VideoCapture(f'{tmp}/v.mp4'); fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        k, n, fl, grays, lms, ts, black = 0, 0, None, [], [], [], 0
        while k < len(U):
            ok = cap.grab(); t = n / fps; n += 1
            if ok and t < U[k][0]: continue
            if not ok or t >= U[k][1]:
                finish(U[k], grays, lms, ts, black); k += 1
                if fl:
                    with quiet(): fl.close()
                fl, grays, lms, ts, black = None, [], [], [], 0
                if not ok or k == len(U) or t < U[k][0]: continue
            ok, f = cap.retrieve()
            if not ok: continue
            if f[::16, ::16].mean() < 3:                     # frames between sentences are blacked out
                black += 1; continue
            if f.shape[0] > 720: f = cv2.resize(f, (round(f.shape[1] * 720 / f.shape[0]), 720), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
            if fl is None:                                   # a fresh tracker for every sentence
                with quiet(): fl = FaceLandmarks68(video_mode=True); xy, _ = fl.track(rgb, t * 1000)
            else: xy, _ = fl.track(rgb, t * 1000)
            grays.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)); lms.append(xy); ts.append(t)
        cap.release()
    print()
    json.dump(recs, open(index + '.tmp', 'w')); os.replace(index + '.tmp', index)
    return recs


def recognizer():
    from hush import tune
    from hush.ensemble import SECOND_MODEL
    from hush.recognizer import Recognizer
    q8 = tune.choose()
    two = SECOND_MODEL if os.path.exists(SECOND_MODEL) else None
    print('Original models, no personal training' + ('' if two else ' (one model only: ./setup_hush.sh gets the second)'), flush=True)
    return Recognizer(device='cpu', beam=20, lm_weight=0.3, second_model=two, quantize=q8)   # 0.3 as in the first run, to stay comparable


def interval(rows, f, n=5000):
    """95% interval of f(rows), drawing sentences with replacement."""
    rng = np.random.default_rng(0); v = [f(rows[rng.integers(0, len(rows), len(rows))]) for _ in range(n)]
    return np.percentile(v, [2.5, 97.5])


def report(R):
    """R: records with 'errors' and 'words'."""
    wer = lambda a: 100 * a[:, 0].sum() / a[:, 1].sum()
    print('\n===== Result (paste from here) =====')
    for mode in ('voiced', 'silent'):
        r = [x for x in R if x['mode'] == mode]
        if not r: print(f'{mode}: no sentences'); continue
        a = np.array([(x['errors'], x['words']) for x in r]); lo, hi = interval(a, wer)
        print(f'{"aloud " if mode == "voiced" else "silent"}: {wer(a):5.1f}% of words wrong [{lo:.1f}, {hi:.1f}], {len(r)} sentences, {a[:, 1].sum()} words, '
              f'{100 * np.mean(a[:, 0] == 0):.0f}% of sentences perfect, {a[:, 1].sum() / sum(x["seconds"] for x in r):.1f} words a second, '
              f'best of 10 guesses {100 * sum(x["errors10"] for x in r) / a[:, 1].sum():.1f}%')
        print(f'        inserted {sum(len(x["read"].split()) for x in r) - a[:, 1].sum():+d} words net, no mouth found in {sum(x["file"] is None for x in r)}, '
              f'face seen in {100 * np.mean([x["face_seen"] for x in r]):.0f}% of frames, sessions {", ".join(sorted({x["session"] for x in r}))}')
    by = collections.defaultdict(dict)
    for x in R: by[x['id'], x['ref']][x['mode']] = x
    P = [p for p in by.values() if len(p) == 2]
    if P:
        a = np.array([(p['voiced']['errors'], p['silent']['errors'], p['silent']['words']) for p in P])
        d = lambda a: 100 * (a[:, 1].sum() - a[:, 0].sum()) / a[:, 2].sum(); lo, hi = interval(a, d)
        print(f'same {len(P)} sentences both ways: silent minus aloud = {d(a):+.1f} points [{lo:+.1f}, {hi:+.1f}] (plus: silent is worse)')
        print('examples (true / read aloud / read silent):')
        for p in P[::max(1, len(P) // 5)][:5]:
            print('   ', p['silent']['ref'], '\n      a:', p['voiced']['read'], '\n      s:', p['silent']['read'])
    else:
        print('No sentence is there both ways, so aloud and silent are compared on different sentences.')
    print('One speaker: the intervals cover the choice of sentences, not of people.\n===== to here =====')


def main():
    ap = argparse.ArgumentParser(description='Hush on real silent speech (SoniSpeech)')
    ap.add_argument('zips', nargs='*'); ap.add_argument('--list', action='store_true'); ap.add_argument('--sessions')
    ap.add_argument('--prepare', action='store_true', help='cut the clips of all silent and six spoken sessions, read nothing')
    ap.add_argument('--clean', action='store_true'); ap.add_argument('--out'); a = ap.parse_args()
    global OUT
    if a.out: OUT = os.path.abspath(os.path.expanduser(a.out))
    if a.clean:
        shutil.rmtree(OUT, ignore_errors=True); print('Deleted', OUT); return
    zips = [os.path.expanduser(z) for z in a.zips]
    if not zips: ap.error('which zip? For example ~/Downloads/SoniSpeech_05_of_09.zip')
    for z in zips:
        if not os.path.exists(z): sys.exit(f'No such file: {z}')
        if not zipfile.is_zipfile(z): sys.exit(f'{z} is not a complete zip file. Has the download finished?')
    S = sessions(zips); pairs = both_ways(S)
    print(f'{len(S)} sessions: {sum(s["mode"] == "voiced" for s in S.values())} aloud, {sum(s["mode"] == "silent" for s in S.values())} silent; '
          f'recorded both ways: {", ".join(pairs) or "none"}')
    if not S: sys.exit('No SoniSpeech sessions found in there.')
    if a.list:
        for k, s in S.items():
            u = utterances(s); print(f'  {k}: {len(u)} sentences, {u[-1][1] / 60:.1f} min, {s["bytes"] / 1e6:.0f} MB, starts "{u[0][3][:60]}"')
        return
    if a.sessions:
        todo = a.sessions.split(',')
        if set(todo) - set(S): sys.exit('Not in there: ' + ', '.join(sorted(set(todo) - set(S))))
    else:
        todo = pairs or [next((k for k in S if k.startswith(m)), None) for m in ('silent_eval', 'silent', 'voiced_eval', 'voiced')]
        todo = list(dict.fromkeys(k for k in todo if k))
    os.makedirs(OUT, exist_ok=True)
    if a.prepare:
        todo = a.sessions.split(',') if a.sessions else training_set(S); n = 0
        for i, name in enumerate(todo):
            print(f'{i + 1} of {len(todo)}', end='\r'); recs = crop_session(name, S[name]); n += sum(r['file'] is not None for r in recs)
        print(f'Ready: {n} sentences from {len(todo)} sessions in {OUT}'); return
    from hush.adapt import normalize_text
    from hush.trainer import word_errors
    done_file, done = f'{OUT}/results.jsonl', {}
    if os.path.exists(done_file):
        for line in open(done_file):
            try: r = json.loads(line); done[r['session'], r['id']] = r
            except ValueError: pass                          # the last line of a run that was stopped
    rec, R = None, []
    for name in todo:
        recs = crop_session(name, S[name]); t0 = time.time(); e = w = 0
        with open(done_file, 'a') as log:
            for i, r in enumerate(recs):
                if (name, r['id']) not in done:
                    if rec is None: rec = recognizer()
                    ref = normalize_text(r['text'])
                    nb = [normalize_text(h['text']) for h in rec(np.load(f'{OUT}/{r["file"]}'), nbest=10)] if r['file'] else []
                    r = dict(r, ref=ref, read=nb[0] if nb else '', words=len(ref.split()), errors=word_errors(ref, nb[0] if nb else ''),
                             errors10=min(word_errors(ref, h) for h in nb or ['']))
                    log.write('\n' * (log.tell() > 0 and i == 0) + json.dumps(r) + '\n'); log.flush(); done[name, r['id']] = r
                r = done[name, r['id']]; R.append(r); e += r['errors']; w += r['words']
                print(f'\r  {name}: {i + 1}/{len(recs)} read, {100 * e / max(1, w):.0f}% of words wrong so far ({time.time() - t0:.0f} s) ', end='', flush=True)
        print()
        if len({x['mode'] for x in R}) == 2 and name != todo[-1]: report(R); print('(more sessions follow; stop with Ctrl+C whenever you like)\n')
    report(R)


if __name__ == '__main__':
    main()
