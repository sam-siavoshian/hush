"""WildVSR, one look with settings fixed beforehand (docs/research/r6_wildvsr.md). Nothing may be chosen on it, nothing trained on it.

  python eval/r6_wildvsr.py read FOLDER OUT.jsonl [--jobs 4] [--first N]     # FOLDER: videos/*.mp4 and labels.json as published; resumable
  python eval/r6_wildvsr.py plain FOLDER OUT.jsonl [--jobs 4]                # Auto-AVSR alone as published, on 600 clips (--sample 2854: all)
  python eval/r6_wildvsr.py score FOLDER OUT.jsonl [COUNTS.json]             # words wrong; COUNTS: wrong words per clip, no text
  python eval/r6_wildvsr.py merge COUNTS.json ...                            # the parts of several machines (read --part 1/6), one table
OUT holds what was read: it stays outside git."""
import argparse, hashlib, json, os, re, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

ARMS = dict(vote='both Hush models + FLARE', option='main model + FLARE (the app\'s option)', hush='both Hush models', flare='FLARE alone', plain='Auto-AVSR alone, as published')


COMMON = 10


def crops(path):
    import cv2
    v, out = cv2.VideoCapture(path), []
    while True:
        ok, f = v.read()
        if not ok: return np.stack(out)
        out.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))


def make(plain, weights):
    from hush.ensemble import SECOND_MODEL
    from hush.flare_vote import KEEP, WEIGHT, FlareVoter
    from hush.recognizer import Recognizer
    if plain: return Recognizer(beam=40, lm_weight=0.0, quantize=False), None
    flare = FlareVoter(weights); assert (KEEP, WEIGHT, flare.beam) == (10, 0.9, 20)
    both, one = (Recognizer(beam=20, second_model=m, quantize=False, flare=flare) for m in (SECOND_MODEL, None))
    assert both.cfg['lm_weight'] == one.cfg['lm_weight'] == 0.15 and both.voting and not one.voting
    return both, one


def read_one(x, both, one):
    """Every system's sentences for one clip. The same steps as Recognizer.__call__, with what each part says kept."""
    if one is None: return dict(plain=(both(x, nbest=1) or [dict(text='')])[0]['text'])
    from hush.flare_vote import HushScores
    f = both.flare; heard = f.listen(x); enc = both.encode(x); own = both.decode(enc, f.keep); alone = one.decode(enc[0], f.keep)
    judge = both._judge = getattr(both, '_judge', None) or HushScores(both), getattr(one, '_judge', None) or HushScores(one); one._judge = judge[1]; both._judge = judge[0]
    f.judge = judge[0]; vote = f(both, enc, own, heard, 40); f.judge = judge[1]; option = f(one, enc[0], alone, heard, 40)
    first = lambda l: l[0]['text'] if l else ''
    return dict(vote=first(vote), option=first(option), hush=first(own), flare=heard[1][0][0] if heard[1] else '',
                lists=dict(vote=[[h['text'], h['score'], h['scores']] for h in vote], flare=[list(h) for h in heard[1]]))


def read(folder, out, jobs, plain, first=0, part=None, sample=600):
    import torch
    from hush.flare_get import FINGERPRINT, fingerprint, get
    weights = os.environ.get('FLARE') or get('large'); assert fingerprint(weights) == FINGERPRINT['large']
    names = sorted(json.load(open(f'{folder}/labels.json')), key=lambda n: hashlib.sha256(n.encode()).hexdigest())      # a random order: stopping early would leave a fair sample
    names = names[:sample] if plain else names; names = names[:first] if first else names
    if part: i, n = map(int, part.split('/')); names = names[:COMMON] + names[COMMON:][i - 1::n]      # the first ten on every machine: do they agree?
    done = {json.loads(l)['id'] for l in open(out)} if os.path.exists(out) else set(); todo = [n for n in names if n not in done]
    torch.set_num_threads(1); recs = make(plain, weights); print(len(done), 'read before,', len(todo), 'to go', flush=True); pids = []
    for j in range(jobs):          # the models are loaded once and shared between the processes
        pid = os.fork()
        if pid: pids.append(pid); continue
        code = 1
        try:
            t0 = time.time()
            with open(out, 'a') as f, torch.no_grad():
                for k, n in enumerate(todo[j::jobs], 1):
                    r = dict(id=n, **read_one(crops(f'{folder}/videos/{n}'), *recs)); f.write(json.dumps(r) + '\n'); f.flush()
                    if j == 0 and k % 10 == 0: print(f'{k} of {len(todo[j::jobs])} here, {(time.time() - t0) / k:.1f} s each', flush=True)
            code = 0
        except BaseException:
            import traceback; traceback.print_exc()
        finally: os._exit(code)
    bad = [p for p in pids if os.waitpid(p, 0)[1]]; print('all read' if not bad else f'{len(bad)} processes failed', flush=True); return not bad


def spelled(t, numbers=True):
    from hush.flare_vote import _ending, say, year
    t = t.lower().replace('\u2019', "'").replace(',', '').replace('%', ' percent ')
    if numbers:
        t = re.sub(r'(\d+)(st|nd|rd|th|s)\b', lambda m: _ending(int(m[1]), m[2]), t)
        t = re.sub(r'\d+', lambda m: ' ' + (year(int(m[0])) if len(m[0]) == 4 else say(int(m[0])) if len(m[0]) < 13 else m[0]) + ' ', t)
    t = re.sub(r"[^a-z0-9' ]+", ' ', t).upper()
    return re.sub(r'\bTO MORROW\b', 'TOMORROW', ' '.join(t.split()))          # the only word Hush's models are taught to write in two


def wrong(ref, hyp):
    from eval.openbench import edits
    return edits(ref, hyp)


def score(folder, out, counts=None):
    """Wrong words per clip, for the table and for COUNTS."""
    L = json.load(open(f'{folder}/labels.json')); R = {}
    for l in open(out): x = json.loads(l); R.setdefault(x['id'], {}).update(x)
    res = {}
    for numbers, end in ((True, ''), (False, ', digits kept')):
        for n in R:
            t = spelled(L[n], numbers); c = res.setdefault(n, {}); c['words' + end] = len(t.split())
            for a in ARMS:
                if a in R[n]: c[a + end] = wrong(t, spelled(R[n][a], numbers))
    if counts: json.dump(res, open(counts, 'w'), sort_keys=True)
    table(res)


def merge(*files):
    res, seen = {}, {}
    for f in files:
        for n, c in json.load(open(f)).items():
            if n in res and any(res[n].get(k, v) != v for k, v in c.items()): print('NOT THE SAME on two machines:', n, f, seen[n], res[n], c)
            res.setdefault(n, {}).update(c); seen.setdefault(n, f)
    table(res); return res


def table(res):
    rng, ids = np.random.default_rng(0), sorted(res)
    def rate(e, w, B=5000):
        i = rng.integers(0, len(w), (B, len(w))); return 100 * e.sum() / w.sum(), *np.percentile(100 * e[i].sum(1) / w[i].sum(1), [2.5, 97.5])
    for end in ('', ', digits kept'):
        print(f'\n{len(ids)} clips, {sum(res[n]["words" + end] for n in ids)} words' + (end and '; numbers as written'))
        for a, name in ARMS.items():
            C = [res[n] for n in ids if a + end in res[n]]
            if not C: continue
            e, w = (np.array([c[k + end] for c in C], float) for k in (a, 'words')); s = '%5.1f%% (%.1f to %.1f)' % rate(e, w)
            D = [c for c in C if 'vote' in c and a != 'vote']
            if D: s += '   the vote is %+.1f (%+.1f to %+.1f)' % rate(*(np.array(x, float) for x in ([c['vote' + end] - c[a + end] for c in D], [c['words' + end] for c in D])))
            print(f'  {name:42s}{s}, {len(C)} clips')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('what', choices=['read', 'plain', 'score', 'merge']); ap.add_argument('files', nargs='+')
    ap.add_argument('--jobs', type=int, default=4); ap.add_argument('--first', type=int, default=0); ap.add_argument('--part', default='', metavar='I/N'); ap.add_argument('--sample', type=int, default=600, help='plain: on so many clips'); a = ap.parse_args()
    if a.what in ('score', 'merge'): globals()[a.what](*a.files)
    else: sys.exit(0 if read(*a.files, a.jobs, a.what == 'plain', a.first, a.part, a.sample) else 1)
