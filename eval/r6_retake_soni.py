"""Does an extra take help on real silent speech? An upper-bound check on the clips eval/sonispeech.py left in
~/.cache/hush-sonispeech (SoniSpeech, CC BY-NC 4.0, research only; one speaker). Run that script first, then

  python eval/r6_retake_soni.py                # about 5 s per sentence pair; prints numbers only, writes nothing

SoniSpeech has every silent sentence once, so the "second take" here is the ALOUD version of the sentence. How to read it:
  both against silent        says little by itself: the aloud take alone reads much better than the silent one
  both against aloud         THE question: does a silent take add information that one good take does not have?
  both against better of two what pooling adds over choosing a take by confidence
  silent twice               control: the same silent clip, mirrored and shifted by 3 pixels, pooled with itself
It does not say how much a second SILENT take would help: two silent takes share whatever silence does to the lips.
"""
import argparse
from r6_retake_lib import *
import r6_retake_joint as retake

ap = argparse.ArgumentParser(); ap.add_argument('--dir', default=os.path.expanduser('~/.cache/hush-sonispeech')); ap.add_argument('--limit', type=int, default=0)
a = ap.parse_args()
by = collections.defaultdict(dict)
for l in open(f'{a.dir}/results.jsonl'):
    r = json.loads(l)
    if r.get('file') and os.path.exists(f"{a.dir}/{r['file']}"): by[r['id'], r['ref']][r['mode']] = r
P = [p for _, p in sorted(by.items()) if len(p) == 2]
random.Random(0).shuffle(P); P = P[:a.limit or None]
if not P: sys.exit('No sentence is there both aloud and silently. Run eval/sonispeech.py first.')
from hush import tune
from hush.recognizer import Recognizer
from hush.ensemble import SECOND_MODEL
rec = Recognizer(beam=20, second_model=SECOND_MODEL, quantize=tune.choose()); R = []
for i, p in enumerate(P):
    ref = p['silent']['ref']; T = {}
    s = np.load(f"{a.dir}/{p['silent']['file']}")
    for k, c in (('silent', s), ('aloud', np.load(f"{a.dir}/{p['voiced']['file']}")), ('moved', np.roll(s, (3, -3), (1, 2))[:, :, ::-1].copy())):
        e = rec.encode(c); T[k] = (e, rec.decode(e, nbest=20))
    top = {k: nb[0] if nb else dict(text='', scores=dict(decoder=-99), ntok=0) for k, (_, nb) in T.items()}
    x = {k: top[k]['text'] for k in ('silent', 'aloud')}
    x['better of two'] = top[max(('silent', 'aloud'), key=lambda k: conf(top[k]))]['text']
    for name, other in (('both', 'aloud'), ('silent twice', 'moved')):
        nb = retake.pool(rec, [T['silent'], T[other]]); x[name] = nb[0]['text'] if nb else ''
    R.append(dict(n=len(ref.split()), **{k: dist(ref, v) for k, v in x.items()}))
    print(f'\r{i + 1}/{len(P)}', end='', flush=True)
n = sum(r['n'] for r in R); print(f'\n===== paste from here =====\n{len(R)} sentences, {n} words, one speaker (intervals over sentences)')
for k in ('silent', 'aloud', 'better of two', 'both', 'silent twice'):
    line = f'{k:<14}{100 * sum(r[k] for r in R) / n:6.1f}% wrong, {100 * np.mean([r[k] == 0 for r in R]):3.0f}% perfect'
    for b in ('silent', 'aloud', 'better of two'):
        if k != b: m, lo, hi = boot(R, b, k); line += f' | vs {b} {m:+.1f} ({lo:+.1f} to {hi:+.1f})'
    print(line)
print('===== to here =====')
