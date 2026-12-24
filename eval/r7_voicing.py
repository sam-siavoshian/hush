"""Can P and B, T and D still be told apart from your lips when you make no sound? A 15-minute recording, on your own computer.

  python eval/r7_voicing.py                # records what is still missing (q stops, the same command goes on), then scores and prints the result
  python eval/r7_voicing.py --camera 1     # another camera
  python eval/r7_voicing.py --score        # score what is there now, even if the session is not complete

80 short sentences such as SET WHITE AT B NINE NOW, each said aloud once and mouthed without any sound once, eight at a time. Only pictures of the
mouth (96x96, grey) are kept, in ~/.hush/study/voicing, never sound and never your face. Nothing is sent anywhere, nothing is ever deleted (a sentence
you do again keeps the old take beside the new one), nothing is trained on it, and only shares and intervals are printed.
What is measured, what counts and what must hold first: docs/research/r7_silent_voicing.md.
"""
import argparse, glob, hashlib, json, os, random, re, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

LETTERS, REPEATS, BLOCK, SEED = 'BPDT', 20, 8, 7
WAYS = ('aloud', 'silent')
VOICING, OPEN = (('B', 'P'), ('D', 'T')), (('B', 'D'), ('P', 'T'))      # look alike | visibly different
FRAME = [('BIN', 'LAY', 'PLACE', 'SET'), ('BLUE', 'GREEN', 'RED', 'WHITE'), ('AT', 'IN'), None,
         ('ZERO', 'ONE', 'TWO', 'THREE', 'FOUR', 'FIVE', 'SIX', 'SEVEN', 'EIGHT', 'NINE'), ('AGAIN', 'NOW', 'PLEASE', 'SOON')]      # no BY: its B would stand right before the letter


def folder():
    from hush.prompts import HOME
    return os.path.join(HOME, 'study', 'voicing')


def text(words, letter=None): return ' '.join(letter or w if i == 3 else w for i, w in enumerate(words))


def make_plan(seed=SEED):
    """80 sentences: every letter equally often with every other word, so no word gives the letter away. In each block of 8 every letter comes twice, and
    each block is done both ways, starting with the other way every time: stopping after any block leaves a balanced session."""
    rng = random.Random(seed); by = {}
    for l in LETTERS:
        cols = [rng.sample(list(o) * (REPEATS // len(o)), REPEATS) if o else [l] * REPEATS for o in FRAME]; by[l] = [list(w) for w in zip(*cols)]
    steps, n = [], 0
    for b in range(REPEATS * len(LETTERS) // BLOCK):
        s = [w for l in LETTERS for w in by[l][2 * b:2 * b + 2]]; rng.shuffle(s)
        for way in WAYS if b % 2 == 0 else WAYS[::-1]: steps += [dict(i=n + j, words=w, mode=way, text=text(w)) for j, w in enumerate(s)]
        n += len(s)
    return steps


def load_plan(d):
    p = os.path.join(d, 'plan.json')
    if not os.path.exists(p):
        os.makedirs(d, exist_ok=True)
        with open(p, 'x') as f: json.dump(make_plan(), f, indent=1)
    return json.load(open(p))


def clip(d, s): return os.path.join(d, f"{s['i']:03d}_{s['mode']}.npy")


def keep(d, s, crops):
    """Save a take; an older take of the same sentence is renamed, never lost."""
    p = clip(d, s); t = p + '.part'
    with open(t, 'wb') as f: np.save(f, crops)
    set_aside(p); os.replace(t, p)


def set_aside(p):
    if os.path.exists(p):
        k = 1
        while os.path.exists(q := f'{p[:-4]}.old{k}.npy'): k += 1
        os.rename(p, q)


# ---------------------------------------------------------------- recording: Hush's own camera, face tracking, start and stop, and mouth crops
def recorder(argv, camera=None):
    """The app in its study mode, without any reading model. -> the app; .run() records."""
    from hush import app, study

    class Nothing:                      # stands where the lip reader would be
        flare = vocab = accel = model2 = None; voting = adapter_loaded = False
        def __init__(self, **k): pass
        def load_adapter(self, p): pass
        def enable_accel(self, **k): pass
        def warm_up(self): pass
        def models(self): return []

    class Session(study.StudySession):
        def __init__(self, a_, a):
            self.app, self.a, self.name, self.dir = a_, a, 'voicing', folder(); self.steps = load_plan(self.dir)
            self.saved, self.skipped, self.read, self.right, self.total = [], set(), None, 0, 0
            self.last_stop, self.paused, self.proc, self.train_line, self.report = 0.0, False, None, '', None; self._advance()
            print(f'{self.done()} of {len(self.steps)} recordings done. Kept in {self.dir}, pictures of the mouth only.', flush=True)

        def done(self): return sum(os.path.exists(clip(self.dir, s)) for s in self.steps)

        def _advance(self):
            self.cur = next((s for s in self.steps if not os.path.exists(clip(self.dir, s)) and (s['i'], s['mode']) not in self.skipped), None)
            self.prompt = self.cur['text'] if self.cur else None; self.pack = self.cur['mode'] if self.cur else ''

        def on_clip(self, crops):
            s = self.cur
            if s is None: return
            if not 1.0 <= len(crops) / 25 <= 7.0:
                self.app.status = 'ready'; self.app.say('Too short - the whole sentence' if len(crops) < 25 else 'Too long - the sentence in one go, please'); return
            keep(self.dir, s, crops); self.saved.append(s); self.app.status = f'saved {self.done()}/{len(self.steps)}'; self._advance()
            if self.cur is None: self.app.say('All done - thank you! Press q: the scoring starts', 15)
            elif self.cur['mode'] != s['mode']: self.app.say('Now ' + ('OUT LOUD' if self.cur['mode'] == 'aloud' else 'WITHOUT ANY SOUND, no whisper'), 6)

        def redo(self):
            if self.saved: set_aside(clip(self.dir, self.saved.pop())); self._advance(); self.app.status = 'redo: do it again'

        def draw(self, frame):
            import cv2
            h, w = frame.shape[:2]; top = h - 170; frame[top:] = (frame[top:] * .25).astype(frame.dtype)
            if self.cur is None: cv2.putText(frame, 'All done! Press q: the scoring starts', (12, top + 40), 0, .8, (80, 220, 80), 2); return
            loud = self.cur['mode'] == 'aloud'; cv2.putText(frame, 'SAY IT OUT LOUD, normally:' if loud else 'MOUTH IT: NO SOUND, NO WHISPER:', (12, top + 32), 0, .8, study.COLOR[self.cur['mode']], 2)
            cv2.putText(frame, self.cur['text'], (12, top + 80), 0, 1.0 if w > 900 else .75, (255, 255, 255), 2)
            cv2.putText(frame, f'{self.done()} of {len(self.steps)}    r redo   s skip   space pause   q quit (goes on next time)', (12, h - 14), 0, .5, (180, 220, 255), 1)

    class Recorder(app.Hush):
        def _setup_hotkey(self): pass
        @staticmethod
        def _fast_settings(dev): return True

    app.Recognizer, study.StudySession = Nothing, Session
    if camera is not None: app.Camera = camera
    a = app.parse_args(['--train', '--study', 'voicing', '--device', 'cpu', '--single-model', *argv]); a.flare = ''
    return Recorder(a)


# ---------------------------------------------------------------- scoring
def recorded(d):
    """Sentences that exist both ways: {(i, mode): step}"""
    S = {(s['i'], s['mode']): s for s in load_plan(d) if os.path.exists(clip(d, s))}; return {k: s for k, s in S.items() if all((k[0], w) in S for w in WAYS)}


def foreign(S):
    """(i, mode) -> four other videos of the same way of speaking, one per letter; which letter comes first goes round, so the first is unrelated to the true letter."""
    out = {}
    for m in WAYS:
        for l in LETTERS:
            for r, i in enumerate(sorted(i for (i, w), s in S.items() if w == m and s['words'][3] == l)):
                q = [min((j for (j, w), s in S.items() if w == m and s['words'][3] == x and j != i), key=lambda j: hashlib.sha256(f'{i} {j}'.encode()).hexdigest(), default=None) for x in LETTERS]
                if None not in q: out[i, m] = q[r % 4:] + q[:r % 4]
    return out


def readers():
    """[(file name, make)]: the original models that are on this computer. No personal training, nothing is fetched."""
    from hush.ensemble import SECOND_MODEL
    from hush.prompts import HOME
    def hush():
        from hush.flare_vote import HushScores
        from hush.recognizer import Recognizer
        r = Recognizer(device='cpu', beam=20, second_model=SECOND_MODEL if os.path.exists(SECOND_MODEL) else None, quantize=False); h = HushScores(r)
        return r.encode, lambda e, t: [{n: float(q['scores'][k]) for k, n in (('decoder', 'Hush main'), ('decoder2', 'Hush second')) if k in q['scores']} for q in h(e, t)]
    def flare(p, n):
        def make():
            from hush.flare import Flare
            m = Flare.load(p).eval(); return (lambda x: m.encode(m.normalize(x), None)), (lambda e, t: [{n: float(v)} for v in m.score(e, [s.lower() for s in t])[0]])
        return make
    F = [(p, n) for p, n in ((os.environ.get('FLARE') or f'{HOME}/flare/large/flare.pt', 'FLARE Large'),) if os.path.exists(p)]
    return [('hush', hush)] + [('flare', flare(p, n)) for p, n in F]


def score(d, makers=None):
    """Scores of all four letters for each sentence with its own and its foreign videos. Kept in the folder (numbers only), so a stopped run goes on. -> {reader: {(i, mode): [own, foreign x 4]}}"""
    import torch
    S, out = recorded(d), {}; F = foreign(S); asked = {k: {k[0]} for k in S}
    for (i, m), q in F.items():
        for j in q: asked[j, m].add(i)
    W = {i: s['words'] for (i, _), s in S.items()}
    for name, make in makers or readers():
        p = os.path.join(d, f'scores_{name}.jsonl'); got = {}
        stamp = {k: int(os.path.getmtime(clip(d, s)) * 1000) for k, s in S.items()}                     # a take done again is scored again
        for l in open(p) if os.path.exists(p) else []:
            try: r = json.loads(l)
            except ValueError: continue
            if stamp.get((r['video'], r['mode'])) == r['take']: got.setdefault((r['video'], r['mode']), {}).update({int(i): v for i, v in r['scores'].items()})
        todo = [k for k in S if not asked[k] <= set(got.get(k, {}))]; t0 = time.time()
        if todo:
            print(f'Scoring with {name}: {len(todo)} videos', flush=True); enc, say = make()
            with open(p, 'a') as f, torch.no_grad():
                for n, k in enumerate(todo, 1):
                    I = sorted(asked[k]); q = say(enc(np.load(clip(d, S[k]))), [text(W[i], l) for i in I for l in LETTERS]); r = {}
                    for x, i in enumerate(I): r[i] = {v: {l: q[4 * x + y][v] for y, l in enumerate(LETTERS)} for v in q[0]}
                    got.setdefault(k, {}).update(r); f.write(json.dumps(dict(video=k[0], mode=k[1], take=stamp[k], scores=r)) + '\n'); f.flush()
                    if n % 10 == 0: print(f'  {n} of {len(todo)}, about {(time.time() - t0) / n * (len(todo) - n) / 60:.0f} min left', flush=True)
        for (i, m), q in F.items():
            rows = [got[j, m][i] for j in [i, *q]]
            for v in rows[0]: out.setdefault(v, {})[i, m] = [r[v] for r in rows]
    if {'Hush main', 'Hush second'} <= set(out): out['both Hush models'] = {k: [{l: a[l] + b[l] for l in LETTERS} for a, b in zip(out['Hush main'][k], out['Hush second'][k])] for k in out['Hush main']}
    return out


def shares(R, L, pairs, n=4000, seed=0):
    """{(way, 'video' or 'nothing')}: share of pairs of sentences (one of each letter) in the right order, mean over the letter pairs: first the value, then n draws of sentences (the same for both ways)."""
    rng = np.random.default_rng(seed); I = {l: sorted({i for i, _ in R if L[i] == l}) for l in LETTERS}; draw = {l: np.vstack([np.arange(len(v)), rng.integers(len(v), size=(n, len(v)))]) for l, v in I.items()}; out = {}
    for m in WAYS:
        for what in ('video', 'nothing'):
            acc = []
            for a, b in pairs:
                def s(i):
                    g = [q[b] - q[a] for q in R[i, m]]; return g[0] - np.mean(g[1:]) if what == 'video' else g[1] - np.mean(g[2:])
                x, y = (np.array([s(i) for i in I[l]]) for l in (a, b)); M = (y[None] > x[:, None]) + .5 * (y[None] == x[:, None])
                acc.append(np.array([M[np.ix_(p, q)].mean() for p, q in zip(draw[a], draw[b])]))
            out[m, what] = np.mean(acc, 0)
    return out


def interval(v, level=.95): return v[0], *np.quantile(v[1:], [(1 - level) / 2, (1 + level) / 2])


def verdict(voice, open_):
    """The rule written down before any recording (docs/research/r7_silent_voicing.md)."""
    (_, lo, hi), aloud = interval(voice['silent', 'video']), interval(voice['aloud', 'video'])
    for m in WAYS:
        q = interval(voice[m, 'nothing'], .99)          # 99%: two checks, and a false alarm costs the whole session
        if not q[1] <= .5 <= q[2]: return f'NO ANSWER: with foreign videos ({m}) the order should be a coin toss and is not. Something is wrong with the measurement.'
    if interval(open_['silent', 'video'])[0] < .9: return 'NO ANSWER: mouthed, even B/D and P/T, which look different, are not told apart. Silence, camera or face stop the reading before voicing matters.'
    if aloud[1] <= .5: return 'NO ANSWER: even aloud the difference is not found in this person, so its absence in silence would mean nothing.'
    if lo > .5: return 'IT SURVIVES: also without any sound P/B and T/D are told apart better than by chance.'
    if hi < .6: return 'PRACTICALLY GONE: without sound at most a trace of the difference is left.'
    return 'NOT KNOWN: the interval holds both chance and a real difference. No sentences are added after looking.'


def report(R, L, full=True):
    main = next(n for n in ('FLARE Large', 'both Hush models', 'Hush main') if n in R); f = lambda v: '%5.1f%% (%.1f to %.1f)' % tuple(100 * x for x in interval(v)); res = {}
    print(f'\n{len(L)} sentences both ways{"" if full else " - NOT COMPLETE, so not the planned result"}. Share of pairs in the right order, 50% is chance, 95% intervals over sentences; one person.')
    for n in [main] + [x for x in R if x != main]:
        v, o = shares(R[n], L, VOICING), shares(R[n], L, OPEN); res[n] = v, o; print(f'\n{n}' + (' <- counts' if n == main else ''))
        for t, q, w in (('B/P and D/T, look alike', v, 'video'), ('B/D and P/T, look different', o, 'video'), ('foreign videos, must hold 50%', v, 'nothing')): print(f'  {t:32s}aloud {f(q["aloud", w])}   mouthed {f(q["silent", w])}')
        print(f'  {"B/P and D/T, aloud minus mouthed":34s}{"%+.1f points (%+.1f to %+.1f)" % tuple(100 * x for x in interval(v["aloud", "video"] - v["silent", "video"]))}')
        for p in VOICING: q = shares(R[n], L, (p,)); print(f'    only {"/".join(p):27s}aloud {f(q["aloud", "video"])}   mouthed {f(q["silent", "video"])}')
    out = verdict(*res[main]); print('\n' + (out if full else 'If this were all: ' + out)); return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument('--score', action='store_true'); a, rest = ap.parse_known_args()
    d = folder(); left = lambda: sum(not os.path.exists(clip(d, s)) for s in load_plan(d))
    if not a.score and left():
        print(__doc__.split('\n\n')[2]); import cv2
        app = recorder(rest); app.run(); app.jobs.join()
        try: cv2.destroyAllWindows()
        except cv2.error: pass
    if left() and not a.score: print(f'{left()} recordings to go. The same command goes on where you stopped.'); return
    S = recorded(d); L = {i: s['words'][3] for (i, _), s in S.items()}
    if min(sum(v == l for v in L.values()) for l in LETTERS) < 4: print('Too few sentences recorded both ways: at least four per letter are needed (two blocks).'); return
    R = score(d); report(R, L, full=not left()); print('\nThese lines hold no pictures and no sentences; they are all that is worth passing on.')


if __name__ == '__main__': main()
