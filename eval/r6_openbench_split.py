"""Group the finished clips by speaker, split speakers into dev / report / sealed, and write the public lists.

  python eval/r6_openbench_split.py SOURCES.json [--publish dev,report]
Public: eval/openbench/{dev,report}.jsonl, sealed.sha256 (hash of the sealed list), reserved.txt (all recordings and
speakers in use or tried, without their split, so that nobody trains on them). Private, on the benchmark machine only:
build/sealed.jsonl and build/private.json (which speaker went where; stays fixed when the benchmark grows).
"""
import sys, os, json, glob, hashlib, argparse, collections, random
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from wordfreq import zipf_frequency   # pip install wordfreq
from eval.openbench import DATA, LISTS, normalize, code, nasa_id, adopt
from eval.r6_openbench_build import B, jload, jdump

SAME_FACE = 0.42      # SFace cosine between groups of clips; the maker's threshold for two pictures is 0.363
SURE, SAME_VOICE = 4, 0.45
PER_SPEAKER = 12
SHARE = dict(dev=0.4, report=0.3, sealed=0.3)

ap = argparse.ArgumentParser(); ap.add_argument('sources'); ap.add_argument('--publish', default='dev')
ap.add_argument('--share', default='', help='e.g. 1,0,0: only for the first small version, which went to dev whole'); a = ap.parse_args()
if a.share: SHARE = dict(zip(SHARE, map(float, a.share.split(','))))
ALL = json.load(open(a.sources)); twice = {k for k, n in collections.Counter(s['key'] for s in ALL).items() if n > 1}   # two recordings under one key: neither can be trusted
src = {s['key']: s for s in ALL if s['key'] not in twice}; lips = jload(f'{B}/lips.json', {})
C, drop = [], collections.Counter()
PUBLISHED = {json.loads(l)['was'] if json.loads(l).get('was') else code(json.loads(l)['id']) for f in ('dev', 'report') if os.path.exists(f'{LISTS}/{f}.jsonl') for l in open(f'{LISTS}/{f}.jsonl')}
for f in sorted(glob.glob(f'{B}/clip/*.json')):
    c = jload(f)
    if c['rec'] in twice: drop['two recordings under one key'] += 1
    elif c['rec'] not in src: drop['source withdrawn'] += 1
    elif c.get('drop'): drop[c['drop'].split(' fps')[0] if ' fps' not in c['drop'] else 'under 25 fps'] += 1
    elif c['id'] not in lips: drop['lips not checked yet'] += 1
    elif np.std(c['aperture']) < 0.01: drop['mouth never moves (photo, listener)'] += 1
    else: C.append(c)

# faces: average linkage. (Single linkage chained blurred webcam faces: ten people became one.)
from scipy.cluster.hierarchy import linkage, fcluster
E = np.array([c['emb'] for c in C]); E /= np.linalg.norm(E, axis=1, keepdims=True); G = E @ E.T
lab = fcluster(linkage(E, 'average', metric='cosine'), 1 - SAME_FACE, 'distance')
face = collections.defaultdict(list)
for i, c in enumerate(C): face[int(lab[i])].append(c)

# is the person on screen the one heard? Clips whose text fits the lips far better than other texts (4 deviations) tie a
# voice to a face. All other clips of that face are judged by the voice alone, never by how well the lips can be read.
by = {}
for i, cs in face.items():
    V = {c['id']: np.array(lips[c['id']]['voice']) for c in cs}; sure = [c['id'] for c in cs if lips[c['id']]['margin'] >= SURE]
    keep = []
    for c in cs:
        own = [V[k] for k in sure if k != c['id']]; v = float(np.mean(own, 0) @ V[c['id']] / np.linalg.norm(np.mean(own, 0))) if own else None
        if c['id'] in sure and (v is None or v >= SAME_VOICE - 0.15): keep.append(c)
        elif v is not None and v >= SAME_VOICE: keep.append(c)
        else: drop['another voice than this face (listener on screen, voice-over)' if v is not None else 'no clip ties this face to a voice'] += 1
    if keep: by[i] = keep

# one person seen sharp here and blurred there: merge when the voices are the same and the faces do not contradict it
def unit_mean(x): m = np.mean(x, 0); return m / np.linalg.norm(m)
def about(cs): return unit_mean([lips[c['id']]['voice'] for c in cs]), unit_mean([np.array(c['emb']) / np.linalg.norm(c['emb']) for c in cs])
merged = True
while merged:
    merged = False; A = {k: about(v) for k, v in by.items()}; P = sorted(((float(A[i][0] @ A[j][0]), i, j) for i in A for j in A if i < j and A[i][0] @ A[j][0] >= 0.65 and A[i][1] @ A[j][1] >= 0.3), reverse=True)
    if P: _, i, j = P[0]; by[i] += by.pop(j); merged = True

# recordings that share a speaker, and speakers that share a recording, stay together
comp = {}
def croot(k):
    while comp.setdefault(k, k) != k: k = comp[k]
    return k
for r, cs in by.items():
    for c in cs: comp[croot('R' + c['rec'])] = croot(f'S{r}')
A = {k: about(v) for k, v in by.items()}   # possibly the same person (weaker evidence): not merged, but never in two parts
for i in A:
    for j in A:
        if i < j and ((A[i][0] @ A[j][0] >= 0.5 and A[i][1] @ A[j][1] >= 0.2) or A[i][1] @ A[j][1] >= 0.45): comp[croot(f'S{i}')] = croot(f'S{j}')
unit = collections.defaultdict(list)
for r in by: unit[croot(f'S{r}')].append(r)

priv = jload(f'{B}/private.json', dict(split={}, name={}, next=1)); rng = random.Random(priv.setdefault('seed', int.from_bytes(os.urandom(6), 'big')))
n = collections.Counter()
def old(u): return [priv['split'][c['rec']] for r in unit[u] for c in by[r] if c['rec'] in priv['split']]
U = sorted(unit, key=lambda u: (min(c['rec'] for r in unit[u] for c in by[r]))); rng.shuffle(U); U.sort(key=lambda u: not old(u))
out = collections.defaultdict(list); taken = set()
for u in U:
    o = old(u); cs = [c for r in unit[u] for c in by[r]]; kind = src[cs[0]['rec']]['kind']
    if o: sp = next(s for s in ('dev', 'report', 'sealed') if s in o)      # once published in dev, a speaker stays in dev
    else: sp = max(SHARE, key=lambda s: SHARE[s] * (sum(n[(kind, t)] for t in SHARE) + len(unit[u])) - n[(kind, s)])
    n[(kind, sp)] += len(unit[u])
    for c in cs: priv['split'].setdefault(c['rec'], sp)
    for r in unit[u]:
        cs = sorted(by[r], key=lambda c: c['id']); k = next((x for x, _ in collections.Counter(priv['name'][c['id']] for c in cs if c['id'] in priv['name']).most_common() if x not in taken), None)
        if k is None: k = f"spk{priv['next']:03d}"; priv['next'] += 1
        taken.add(k); priv['name'].update({c['id']: k for c in cs})
        f0 = float(np.median([lips[c['id']]['pitch'] for c in cs]))
        cs = [c for c in cs if len(o) == 0 or priv['split'][c['rec']] == sp]
        if len(cs) > PER_SPEAKER:   # published clips first, then spread over the recordings
            old_ids = [c for c in cs if code(c['id']) in PUBLISHED][:PER_SPEAKER]; new = [c for c in cs if code(c['id']) not in PUBLISHED]; m = min(PER_SPEAKER - len(old_ids), len(new))
            cs = old_ids + ([new[i] for i in np.linspace(0, len(new) - 1, m).astype(int)] if m else [])
        for c in cs:
            s = src[c['rec']]; k9 = nasa_id(s['page']); nasa = dict(nasa_centre=s['credit'].partition('/')[2], nasa_size=s['media'].rsplit('~', 1)[1][:-4], was=code(c['id'])) if k9 else {}
            out[sp].append(dict(id=f"nasa-{code(k9)[:8]}-{c['id'].rsplit('-', 1)[1]}" if k9 else c['id'], split=sp, speaker=k, text=normalize(c['text']), written=c['text'], context=c.get('context', ''), start=c['start'], end=c['end'],
                                media='nasa:' + code(k9) if k9 else s['media'], page='nasa:' + code(k9) if k9 else s['page'], source=s['source'], title='' if k9 else s['title'], licence=s['licence'], date=s['date'], credit=s['credit'] if s['source'].startswith('NASA') else 'the speakers named on the page, and FOSDEM', kind=s['kind'],
                                voice='lower pitch' if f0 < 155 else 'higher pitch', mouth_px=c['mouth_px'], yaw=c['yaw'], fps=c['fps'], live_fps=c['live_fps'], shake=c['shake'], sharpness=c['sharpness'], captions_agree=c['caption'], rare=any(zipf_frequency(w.lower(), 'en') < 3 for w in normalize(c['text']).split()), settled='third' in c, fingerprint=c['fingerprint'], **nasa))
jdump(f'{B}/private.json', priv); print('left out:', dict(drop))
for sp in SHARE:
    R = sorted(out[sp], key=lambda c: c['id']); txt = ''.join(json.dumps(c, ensure_ascii=False) + '\n' for c in R)
    k = collections.Counter(c['kind'] for c in R); v = {c['speaker']: c['voice'] for c in R}
    print(f"{sp:7s}{len(R):5d} clips {len(v):4d} speakers {len({c['page'] for c in R}):4d} recordings {sum(c['end'] - c['start'] for c in R) / 60:5.1f} min  {dict(k)}  {dict(collections.Counter(v.values()))}")
    open(f'{B}/draft_{sp}.jsonl', 'w').write(txt)
    if sp == 'sealed':
        open(f'{B}/sealed.jsonl', 'w').write(txt); h = hashlib.sha256(txt.encode()).hexdigest()
        if 'sealed' in a.publish: open(f'{LISTS}/sealed.sha256', 'w').write(f'{h}  sealed.jsonl  {len(R)} clips, {len(v)} speakers\n')
    elif sp in a.publish.split(','): open(f'{LISTS}/{sp}.jsonl', 'w').write(txt)
with open(f'{LISTS}/reserved.txt', 'w') as f:
    f.write('# Recordings used or tried for the open benchmark (dev, report and sealed together), then hashes of their speakers. Do not train on them.\n'
            '# To test an address, a NASA id or a name: from eval.openbench import is_reserved\n')
    f.write(''.join(sorted({w for s in ALL for w in ((f"nasa:{code(nasa_id(s['page']))}\n",) if nasa_id(s['page']) else
            (f"fosdem21:{s['page'].rstrip('/').split('/')[-1]}\n", f"fosdem21:{os.path.basename(s['media'])[:-4]}\n"))})))
    for h in sorted({code(' '.join(n.lower().split())) for s in ALL for n in s.get('speakers', [])}): f.write(f'person:{h}\n')
for sp in out: adopt(out[sp])
