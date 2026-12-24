"""Which people and recordings eval/r6_cohort_find.py works on (the rule was fixed before any clip was read by a model).
Input: people.json, assets.json (NASA library search and file lists) and scan.jsonl (12 frames of each interview: faces,
size, identity vector), all in /home/user/data/cohort. Output: find/plan.json, find/people.json.

Rule. The person = the face seen alone in most of the recordings that name them. A recording counts when that face is alone
in at least 3 of its 12 frames and it is in English (an English Whisper
model turns French into fluent English without a word) and not dubbed by an interpreter. Eligible: at least 4 different days and 40 minutes. Order: hash of the name, women and men
apart; 1-3 of each are 'tune', 4-6 'test', the others 'background'. Up to 7 days each, most minutes alone first.
"""
import sys, os, json, collections, hashlib
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from faster_whisper import WhisperModel
from eval.r6_cohort_find import audio, captions, fetch
D = '/home/user/data/cohort'
WOMEN = set(json.load(open(f'{D}/women.json')))   # names stay on the machine; as NASA's biographies refer to them
by = json.load(open(f'{D}/people.json')); A = json.load(open(f'{D}/assets.json')); R = {}
for l in open(f'{D}/scan.jsonl'):
    j = json.loads(l)
    if j['r'] and 'frames' in j['r']: R[j['k']] = j['r']
el = []; lang = WhisperModel('tiny', device='cpu', compute_type='int8', cpu_threads=2)
P = f'{D}/captions.json'; W = json.load(open(P)) if os.path.exists(P) else {}
def english(k):
    """Proper English captions, or (many events since 2023 have a stub such as "[ambient]") English heard in 4 of 5 places."""
    if any(w in (info[k] + k).upper().replace('_', ' ') for w in ('ESA ASTRONAUT', 'JAXA ASTRONAUT', 'EUROPEAN MEDIA', 'JAPANESE')): return False   # an interpreter speaks over them
    if k not in W:
        c = captions(fetch(next(u for u in A[k] if u.endswith('.srt')).replace(' ', '%20')).decode('utf8', 'replace'))
        W[k] = [len(c) / max(1, R[k]['dur'] / 60), sum(w in ('THE', 'AND', 'TO', 'OF', 'THAT', 'IS') for _, w in c) / max(1, len(c))]
    if W[k][0] >= 60 and W[k][1] > 0.1: return True
    if len(W[k]) < 3:
        x = audio(fetch(next(u for u in A[k] if u.endswith('~mobile.mp4')).replace(' ', '%20')))
        W[k].append(sum(lang.detect_language(x[int(len(x) * q):][:480000])[0] == 'en' for q in (.25, .4, .5, .6, .75)))
    return W[k][2] >= 4
info = {k: v['title'] for d in by.values() for k, v in d.items()}
from concurrent.futures import ThreadPoolExecutor
def once(k):
    try: english(k)
    except Exception as e: print('language check failed', k, e)
need = {k for d in by.values() for k in d if k in R and sum(len(f['faces']) == 1 and f['faces'][0]['w'] >= 60 for f in R[k]['frames']) >= 3}
with ThreadPoolExecutor(4) as ex: list(ex.map(once, need))
json.dump(W, open(P, 'w'))
for n, d in by.items():
    F_ = [(k, f['faces'][0]) for k in d if k in R for f in R[k]['frames'] if len(f['faces']) == 1 and f['faces'][0]['w'] >= 60]
    if len(F_) < 6: continue
    E = np.array([x[1]['e'] for x in F_]); S = E @ E.T > 0.45
    i = max(range(len(F_)), key=lambda i: len({F_[j][0] for j in np.flatnonzero(S[i])}) * 100 + S[i].sum())
    m = [F_[j] for j in np.flatnonzero(S[i])]; c = collections.Counter(x[0] for x in m); c = {k: v for k, v in c.items() if v >= 3 and english(k)}
    mins = {k: R[k]['dur'] / 60 * v / 12 for k, v in c.items()}; days = collections.defaultdict(list)
    for k in c: days[d[k]['date']].append(k)
    if len(days) >= 4 and sum(mins.values()) >= 40:
        e = E[[j for j in np.flatnonzero(S[i])]].mean(0); el.append(dict(name=n, sex='F' if n in WOMEN else 'M', emb=[round(float(x), 4) for x in e / np.linalg.norm(e)], days=days, mins=mins, d=d))
json.dump(W, open(P, 'w'))
el.sort(key=lambda p: hashlib.sha256(('hush-r6:' + p['name']).encode()).hexdigest())
people, plan, seen = {}, {}, set()
for sex in 'FM':
    for i, p in enumerate([p for p in el if p['sex'] == sex]):
        g = 'tune' if i < 3 else 'test' if i < 6 else 'background'
        ds = sorted(p['days'], key=lambda q: -sum(p['mins'][k] for k in p['days'][q]))[:7]; ks = [k for q in ds for k in p['days'][q]]
        people[p['name']] = dict(sex=sex, group=g, order=i, emb=p['emb'], recs=ks)
        print(f'{g:10} {sex} {p["name"]:18} {len(ds)} days of {len(p["days"])}, {sum(p["mins"][k] for k in ks):.0f} min alone in {len(ks)} recordings')
        for k in ks:
            u = {x.rsplit('~', 1)[-1] if '~' in x.rsplit('/', 1)[1] else x[-4:]: x.replace(' ', '%20') for x in A[k]}
            plan[k] = dict(video=u['medium.mp4'], small=u['mobile.mp4'], srt=u['.srt'], date=p['d'][k]['date'], title=p['d'][k]['title'], dur=round(R[k]['dur']), page='https://images.nasa.gov/details/' + k.replace(' ', '%20'))
os.makedirs(f'{D}/find', exist_ok=True); json.dump(plan, open(f'{D}/find/plan.json', 'w'), indent=0); json.dump(people, open(f'{D}/find/people.json', 'w'), indent=0)
todo = [k for g in ('tune', 'test', 'background') for p in people.values() if p['group'] == g for k in p['recs']]
plan = {k: plan[k] for k in todo}; json.dump(plan, open(f'{D}/find/plan.json', 'w'), indent=0)
try:   # nobody and nothing that the open benchmark uses (branch r6/openbench, cf86289 or later)
    from eval.openbench import is_reserved
    taken = [k for k in plan if is_reserved(k)] + [n for n in people if is_reserved(n)]
    if taken: raise SystemExit(f'reserved by the open benchmark: {taken}')
    print('open benchmark: nothing of this is reserved')
except ImportError:
    print('NOT CHECKED against the open benchmark (eval/openbench.py is not here)')
print(len(people), 'people', len(plan), 'recordings', round(sum(p['dur'] for p in plan.values()) / 3600, 1), 'hours')
