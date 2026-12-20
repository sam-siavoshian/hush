"""Research sessions: measure, don't train. Clips recorded here are never used for training, and their sentences
are never offered as training prompts, so the numbers stay honest (docs/research/plan.md).

  python -m hush.train --study diagnostic   # 30 sentences, each said ALOUD once and MOUTHED SILENTLY once (~10 min)
  python -m hush.train --study test         # 60 sentences mouthed silently: a fixed test set for later (~12 min)
  python -m hush.study                      # decode them all and print the results

The diagnostic separates two causes of errors: this camera and face (aloud is also bad) versus silent mouthing
itself (aloud is fine, silent is not). That decides which research direction is worth it. With the diagnostic's
sentence pairs the report also measures how your silent mouthing moves compared with your speech, and whether undoing
the difference helps (hush/silent.py, docs/research/silent_gap.md).
"""
import os, sys, json, glob, random, time

import numpy as np
import cv2

from hush.prompts import PromptBank, key, HOME
from hush.trainer import TrainingSession, wrap, ascii_only, word_errors

STUDY_DIR = os.path.join(HOME, 'study')
PLANS = {'diagnostic': (30, ('aloud', 'silent')), 'test': (60, ('silent',))}
SCALES = (0.7, 0.8, 0.9, 1.0, 1.15)  # duration factors for the speaking-rate check


def plan_path(name):
    return os.path.join(STUDY_DIR, name, 'plan.json')


def make_plan(name, seed=7):
    """The fixed list of (sentence, mode) steps for a session: unrecorded prompts of 5-14 words."""
    n, modes = PLANS[name]
    bank = PromptBank(seed=seed)
    rng = random.Random(seed)
    pool = [s for s, _ in bank.remaining() if 5 <= len(key(s).split()) <= 14]
    rng.shuffle(pool)
    steps = []
    for i, s in enumerate(pool[:n]):
        order = modes if i % 2 == 0 else modes[::-1]  # alternate which comes first: practice effects cancel out
        steps += [dict(i=i, text=s, mode=m) for m in order]
    return steps


def load_plan(name):
    p = plan_path(name)
    if os.path.exists(p):
        return json.load(open(p))
    os.makedirs(os.path.dirname(p), exist_ok=True)
    steps = make_plan(name)
    json.dump(steps, open(p, 'w'), indent=1)
    return steps


def step_file(name, st):
    return os.path.join(STUDY_DIR, name, f"{st['i']:03d}_{st['mode']}")


class StudySession(TrainingSession):
    """Shows each step's sentence and whether to say it aloud or mouth it silently; saves to ~/.hush/study/NAME."""

    def __init__(self, app, a):
        if a.study not in PLANS:
            raise SystemExit(f"Unknown study {a.study!r}. Choose: {', '.join(PLANS)}")
        self.app, self.a, self.name = app, a, a.study
        self.steps = load_plan(self.name)
        self.saved = []; self.read = None; self.right = self.total = 0
        self.last_stop = 0.0; self.paused = False; self.proc = None; self.train_line = ''; self.report = None
        self.skipped = set()
        self._advance()
        done = sum(os.path.exists(step_file(self.name, s) + '.npy') for s in self.steps)
        print(f'Study "{self.name}": {done} of {len(self.steps)} recordings done. Saved to {os.path.join(STUDY_DIR, self.name)} '
              '(never used for training).', flush=True)

    def _advance(self):
        self.cur = next((s for s in self.steps if not os.path.exists(step_file(self.name, s) + '.npy')
                         and (s['i'], s['mode']) not in self.skipped), None)
        self.prompt = self.cur['text'] if self.cur else None
        self.pack = self.cur['mode'] if self.cur else ''

    def on_clip(self, crops):
        st = self.cur
        if st is None:
            return
        words = len(key(st['text']).split()); secs = len(crops) / 25.0
        if secs < max(0.8, words / 6.0):
            self.app.status = 'ready'; self.app.say('Too short for that sentence - all of it, at a natural pace'); return
        if secs > 3.0 + 1.5 * words:
            self.app.status = 'ready'; self.app.say('That took much longer than the sentence - try it again in one go'); return
        f = step_file(self.name, st)
        np.save(f + '.npy', crops)
        with open(f + '.txt', 'w') as fh:
            fh.write(st['text'].strip().rstrip('.?!'))
        self.saved.append(st)
        done = sum(os.path.exists(step_file(self.name, s) + '.npy') for s in self.steps)
        self.app.status = f'saved {done}/{len(self.steps)}'
        print(f"saved {done}/{len(self.steps)} [{st['mode']}] {st['text']}", flush=True)
        self._advance()
        if self.cur is None:
            self.app.say('All done - thank you! Now run: python -m hush.study', 15)

    def redo(self):
        if not self.saved:
            return
        st = self.saved.pop()
        for ext in ('.npy', '.txt'):
            try: os.remove(step_file(self.name, st) + ext)
            except OSError: pass
        self._advance(); self.app.status = 'redo: do it again'

    def skip(self):
        if self.cur:
            self.skipped.add((self.cur['i'], self.cur['mode'])); self._advance()
        return True

    def start_training(self):
        self.app.say('Study clips are for measuring only - training is off here')

    def draw(self, frame):
        h, w = frame.shape[:2]
        top = h - 200
        overlay = frame[top:].copy(); overlay[:] = (overlay * 0.25).astype(overlay.dtype); frame[top:] = overlay
        y = top + 28
        if self.cur is None:
            cv2.putText(frame, 'All done! Quit (q) and run: python -m hush.study', (12, y), 0, 0.7, (80, 220, 80), 2)
            return
        aloud = self.cur['mode'] == 'aloud'
        label = 'SAY IT OUT LOUD, normally:' if aloud else 'MOUTH IT SILENTLY, no sound at all:'
        cv2.putText(frame, label, (12, y), 0, 0.7, (80, 220, 80) if aloud else (0, 165, 255), 2)
        for line in wrap(ascii_only(self.cur['text']), w - 24, 0.85, 2)[:3]:
            y += 32; cv2.putText(frame, line, (12, y), 0, 0.85, (255, 255, 255), 2)
        done = sum(os.path.exists(step_file(self.name, s) + '.npy') for s in self.steps)
        cv2.putText(frame, f'{done} of {len(self.steps)} recordings', (12, h - 40), 0, 0.5, (255, 255, 255), 1)
        keys = 'r redo   s skip   q quit' + ('   space pause' if self.app.act is not None else '')
        cv2.putText(frame, keys, (12, h - 12), 0, 0.5, (180, 220, 255), 1)


# ---------------------------------------------------------------- report
def load_session(name):
    out = []
    for f in sorted(glob.glob(os.path.join(STUDY_DIR, name, '*.npy'))):
        base = os.path.basename(f)[:-4]
        i, mode = base.split('_', 1)
        out.append(dict(i=int(i), mode=mode, crops=np.load(f), text=open(f[:-4] + '.txt').read().strip()))
    return out


def stretch(crops, factor):
    """Resample a clip in time so it lasts `factor` times as long (factor < 1: faster)."""
    n = max(10, int(round(len(crops) * factor)))
    return crops[np.round(np.linspace(0, len(crops) - 1, n)).astype(int)]


def wer(pairs):
    errs = sum(word_errors(key(r), key(h)) for r, h in pairs); words = sum(len(key(r).split()) for r, _ in pairs)
    return errs / max(1, words)


def build(adapter):
    from hush.recognizer import Recognizer
    from hush.ensemble import SECOND_MODEL
    from hush.bias import load_words
    from hush import tune
    q8 = tune.choose()
    two = SECOND_MODEL if os.path.exists(SECOND_MODEL) else None
    return Recognizer(device='cpu', beam=20, adapter_path=adapter, vocabulary=load_words(), second_model=two, quantize=q8)


def read(rec, crops):
    nb = rec(crops, nbest=1)
    return nb[0]['text'] if nb else ''


def paired_clips(clips):
    """[(aloud clip, silent clip), ...] for sentences recorded both ways."""
    by = {}
    for c in clips:
        by.setdefault(c['i'], {})[c['mode']] = c
    return [(p['aloud'], p['silent']) for _, p in sorted(by.items()) if 'aloud' in p and 'silent' in p]


def silent_gap(rec, label, pairs, results, folds=5):
    """How does this person's silent mouthing differ from their speech, and does undoing the difference help?
    (hush/silent.py, docs/research/silent_gap.md.) Uses the sentence pairs of the diagnostic; no training."""
    from hush import silent as S
    words = lambda c: len(key(c['text']).split())
    med = lambda xs: float(np.median(xs))
    st = {m: [S.motion_stats(c['crops']) for c in cs] for m, cs in (('aloud', [a for a, _ in pairs]), ('silent', [b for _, b in pairs]))}
    out = dict(n_pairs=len(pairs))
    for k, m in enumerate(('aloud', 'silent')):
        out[m] = dict(words_per_s=med([words(p[k]) / (len(p[k]['crops']) / 25.0) for p in pairs]),
                      movement_px=med([x['amp'] for x in st[m]]), speed_px_per_frame=med([x['speed'] for x in st[m]]))
    ratio = {k: med([b[k] / max(a[k], 1e-6) for a, b in zip(st['aloud'], st['silent'])]) for k in ('amp', 'speed')}
    out['silent_over_aloud'] = dict(movement=ratio['amp'], speed=ratio['speed'])
    print(f"  how you move: aloud {out['aloud']['words_per_s']:.1f} words/s, silent {out['silent']['words_per_s']:.1f} "
          f"(the model's training speech: {S.VOICED['words_per_s']:.1f}); silent mouth movement is {ratio['amp']:.2f}x as large "
          f"and {ratio['speed']:.2f}x as fast per frame as aloud", flush=True)
    silent = [b for _, b in pairs]
    base = [(c['text'], read(rec, c['crops'])) for c in silent]
    rows = {'as recorded': wer(base)}
    # 1. movement size: scale the silent clip's mouth movement to this person's own aloud size, and a fixed step each way
    match = float(np.clip(1.0 / max(ratio['amp'], 1e-6), 0.5, 2.5))
    for name, f in ((f'movement matched to aloud (x{match:.2f})', match), ('movement x1.4', 1.4), ('movement x0.7', 0.7)):
        if abs(f - 1.0) > 0.05:
            rows[name] = wer([(c['text'], read(rec, S.magnify(c['crops'], f))) for c in silent])
    # 2. mode map: silent features -> this person's voiced features, fitted on other sentence pairs (cross-validated)
    feats = [(S.frontend_features(rec, a['crops']), S.frontend_features(rec, b['crops'])) for a, b in pairs]
    n_models = len(feats[0][0]) if feats else 0
    for kind in ('mean', 'linear'):
        hyps = []
        for i, (_, b) in enumerate(pairs):
            tr = [j for j in range(len(pairs)) if j % folds != i % folds]
            maps = [S.fit_mode_map([feats[j][1][k] for j in tr], [feats[j][0][k] for j in tr], kind) for k in range(n_models)]
            nb = rec.decode(S.encode_mapped(rec, feats[i][1], maps), 1)
            hyps.append((b['text'], nb[0]['text'] if nb else ''))
        rows[f'silent-to-aloud feature map ({kind}), fitted on your other pairs'] = wer(hyps)
    out['silent_wer'] = rows
    for name, v in rows.items():
        print(f'    silent, {name:<62} {v:6.1%} of words wrong', flush=True)
    results['silent_gap/' + label] = out


def main():
    sessions = [n for n in PLANS if glob.glob(os.path.join(STUDY_DIR, n, '*.npy'))]
    if not sessions:
        raise SystemExit('No study recordings yet. Start with: python -m hush.train --study diagnostic')
    adapter = os.path.join(HOME, 'adapter.pt')
    models = [('original model', None)] + ([('your trained model', adapter)] if os.path.exists(adapter) else [])
    results = {}
    t0 = time.time()
    for label, path in models:
        rec = build(path)
        for name in sessions:
            clips = load_session(name)
            for mode in sorted({c['mode'] for c in clips}):
                cs = [c for c in clips if c['mode'] == mode]
                pairs = [(c['text'], read(rec, c['crops'])) for c in cs]
                results[f'{name}/{mode}/{label}'] = dict(wer=wer(pairs), n=len(cs), examples=pairs[:5])
                print(f'  {name:<10} {mode:<6} {label:<18} {wer(pairs):6.1%} of words wrong  ({len(cs)} sentences)', flush=True)
        # speaking rate: silent mouthing is often slower; would the model read it better sped up or slowed down?
        if path == models[-1][1]:
            silent = [c for n in sessions for c in load_session(n) if c['mode'] == 'silent']
            if silent:
                sweep = {}
                for f in SCALES:
                    sweep[f] = wer([(c['text'], read(rec, stretch(c['crops'], f))) for c in silent])
                results['rate_sweep/' + label] = sweep
                print(f'  speaking-rate check on silent clips ({label}): '
                      + '  '.join(f'x{f}: {v:.1%}' for f, v in sweep.items()), flush=True)
    diag = load_session('diagnostic') if 'diagnostic' in sessions else []
    if len(paired_clips(diag)) >= 5:
        try:
            silent_gap(rec, label, paired_clips(diag), results)
        except Exception as e:  # research extras must never cost the main numbers above
            print(f'  (silent-gap analysis skipped: {e})')
    pairs = {}
    for c in diag:
        pairs.setdefault(c['i'], {})[c['mode']] = len(c['crops'])
    ratio = [p['silent'] / p['aloud'] for p in pairs.values() if 'silent' in p and 'aloud' in p]
    if ratio:
        results['silent_over_aloud_duration'] = float(np.median(ratio))
        print(f'  silent takes {np.median(ratio):.2f}x as long as aloud (median of {len(ratio)} pairs)')
    out = os.path.join(STUDY_DIR, 'results.json')
    json.dump(results, open(out, 'w'), indent=1, default=str)
    print(f'Done in {time.time() - t0:.0f}s. Saved to {out}. Paste the lines above into the chat.')


if __name__ == '__main__':
    main()
