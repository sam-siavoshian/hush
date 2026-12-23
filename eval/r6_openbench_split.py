"""Group the finished clips by speaker, split speakers into dev / report / sealed, and write the public lists.

  python eval/r6_openbench_split.py SOURCES.json [--publish dev,report]
Public: eval/openbench/{dev,report}.jsonl, sealed.sha256 (hash of the sealed list), reserved.txt (all recordings and
speakers in use or tried, without their split, so that nobody trains on them). Private, on the benchmark machine only:
build/sealed.jsonl and build/private.json (which speaker went where; stays fixed when the benchmark grows).
"""
import sys, os, json, glob, hashlib, argparse, collections, random
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from eval.openbench import DATA, LISTS, normalize
from eval.r6_openbench_build import B, jload, jdump

SAME_FACE = 0.42      # SFace cosine; the maker's threshold for "same person" is 0.363, single linkage over clip averages
PER_SPEAKER = 12
SHARE = dict(dev=0.4, report=0.3, sealed=0.3)

ap = argparse.ArgumentParser(); ap.add_argument('sources'); ap.add_argument('--publish', default='dev')
ap.add_argument('--share', default='', help='e.g. 1,0,0: only for the first small version, which went to dev whole'); a = ap.parse_args()
if a.share: SHARE = dict(zip(SHARE, map(float, a.share.split(','))))
src = {s['key']: s for s in json.load(open(a.sources))}; lips = jload(f'{B}/lips.json', {})
C, drop = [], collections.Counter()
for f in sorted(glob.glob(f'{B}/clip/*.json')):
    c = jload(f)
    if c['rec'] not in src: drop['source withdrawn'] += 1
    elif c.get('drop'): drop[c['drop'].split(' fps')[0] if ' fps' not in c['drop'] else 'under 25 fps'] += 1
    elif c['id'] not in lips: drop['lips not checked yet'] += 1
    elif lips[c['id']]['rank'] >= 0.5: drop['text does not fit the lips'] += 1
    else: C.append(c)

# speakers: single linkage on the faces, over all recordings
E = np.array([c['emb'] for c in C]); E /= np.linalg.norm(E, axis=1, keepdims=True); G = E @ E.T
lab = list(range(len(C)))
def root(i):
    while lab[i] != i: lab[i] = lab[lab[i]]; i = lab[i]
    return i
for i, j in zip(*np.where(np.triu(G, 1) > SAME_FACE)): lab[root(j)] = root(i)
by = collections.defaultdict(list)
for i, c in enumerate(C): by[root(i)].append(c)

# recordings that share a speaker, and speakers that share a recording, stay together
comp = {}
def croot(k):
    while comp.setdefault(k, k) != k: k = comp[k]
    return k
for r, cs in by.items():
    for c in cs: comp[croot('R' + c['rec'])] = croot(f'S{r}')
unit = collections.defaultdict(list)
for r in by: unit[croot(f'S{r}')].append(r)

priv = jload(f'{B}/private.json', dict(split={}, name={}, next=1)); rng = random.Random(priv.setdefault('seed', int.from_bytes(os.urandom(6), 'big')))
n = collections.Counter()
def old(u): return [priv['split'][c['rec']] for r in unit[u] for c in by[r] if c['rec'] in priv['split']]
U = sorted(unit, key=lambda u: (min(c['rec'] for r in unit[u] for c in by[r]))); rng.shuffle(U); U.sort(key=lambda u: not old(u))
out = collections.defaultdict(list)
for u in U:
    o = old(u); cs = [c for r in unit[u] for c in by[r]]; kind = src[cs[0]['rec']]['kind']
    if o: sp = next(s for s in ('dev', 'report', 'sealed') if s in o)      # once published in dev, a speaker stays in dev
    else: sp = max(SHARE, key=lambda s: SHARE[s] * (sum(n[(kind, t)] for t in SHARE) + len(unit[u])) - n[(kind, s)])
    n[(kind, sp)] += len(unit[u])
    for c in cs: priv['split'].setdefault(c['rec'], sp)
    for r in unit[u]:
        cs = sorted(by[r], key=lambda c: c['id']); k = next((priv['name'][c['id']] for c in cs if c['id'] in priv['name']), None)
        if k is None: k = f"spk{priv['next']:03d}"; priv['next'] += 1
        for c in cs: priv['name'].setdefault(c['id'], k)
        f0 = float(np.median([lips[c['id']]['pitch'] for c in cs]))
        cs = [c for c in cs if len(o) == 0 or priv['split'][c['rec']] == sp]
        if len(cs) > PER_SPEAKER: cs = [cs[i] for i in np.linspace(0, len(cs) - 1, PER_SPEAKER).astype(int)]
        for c in cs:
            s = src[c['rec']]
            out[sp].append(dict(id=c['id'], split=sp, speaker=k, text=normalize(c['text']), written=c['text'], context=c.get('context', ''), start=c['start'], end=c['end'],
                                media=s['media'], page=s['page'], source=s['source'], title=s['title'], licence=s['licence'], date=s['date'], credit=s['credit'], kind=s['kind'],
                                voice='lower pitch' if f0 < 155 else 'higher pitch', mouth_px=c['mouth_px'], yaw=c['yaw'], fps=c['fps'], live_fps=c['live_fps'], shake=c['shake'], sharpness=c['sharpness'], captions_agree=c['caption'], fingerprint=c['fingerprint']))
jdump(f'{B}/private.json', priv); print('left out:', dict(drop))
for sp in SHARE:
    R = sorted(out[sp], key=lambda c: c['id']); txt = ''.join(json.dumps(c, ensure_ascii=False) + '\n' for c in R)
    k = collections.Counter(c['kind'] for c in R); v = {c['speaker']: c['voice'] for c in R}
    print(f"{sp:7s}{len(R):5d} clips {len(v):4d} speakers {len({c['page'] for c in R}):4d} recordings {sum(c['end'] - c['start'] for c in R) / 60:5.1f} min  {dict(k)}  {dict(collections.Counter(v.values()))}")
    if sp == 'sealed':
        open(f'{B}/sealed.jsonl', 'w').write(txt); h = hashlib.sha256(txt.encode()).hexdigest()
        if 'sealed' in a.publish: open(f'{LISTS}/sealed.sha256', 'w').write(f'{h}  sealed.jsonl  {len(R)} clips, {len(v)} speakers\n')
    elif sp in a.publish.split(','): open(f'{LISTS}/{sp}.jsonl', 'w').write(txt)
with open(f'{LISTS}/reserved.txt', 'w') as f:
    f.write('# Recordings used or tried for the open benchmark (dev, report and sealed together). Do not train on them or on their speakers.\n# page<TAB>speakers named by the source\n')
    for s in sorted(src.values(), key=lambda s: s['page']): f.write(s['page'] + '\t' + ', '.join(s.get('speakers', [])) + '\n')
