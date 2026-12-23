"""Pick sentences and split them by speaker into dev (tune), test (once per finished method) and train.
  python eval/r6_frames_split.py --dev 150 --test 350 --cap 12"""
import argparse, json, collections, random
D = '/home/user/data/fps'
ap = argparse.ArgumentParser(); ap.add_argument('--dev', type=int, default=150); ap.add_argument('--test', type=int, default=350); ap.add_argument('--cap', type=int, default=12)
ap.add_argument('--spread', type=float, default=.02); ap.add_argument('--corr', type=float, default=0.0); a = ap.parse_args()
spk = json.load(open(f'{D}/meta/spk.json')); S = [s for l in open(f'{D}/meta/sent.jsonl') for s in json.loads(l)['s']]; why = collections.Counter(); G = collections.defaultdict(list); seen = set()
for s in S:
    r = ('no speaker' if s['seg'] not in spk else 'digits' if s['digits'] else 'under 4 words' if len(s['ref'].split()) < 4 else 'unsure text' if s['p'] < .85 or s['pmin'] < .3 else
         'over 9 s' if s['k1'] - s['k0'] > 225 else 'lips do not follow the sound' if s['spread'] < a.spread or s['corr'] < a.corr else 'repeated' if s['ref'] in seen else 'kept')
    why[r] += 1
    if r == 'kept': seen.add(s['ref']); G[spk[s['seg']]].append(dict(s, spk=spk[s['seg']]))
print(len(S), 'sentences', dict(why), len(G), 'speakers')
# speakers already placed stay where they are when more data arrives
try: place = json.load(open(f'{D}/meta/place.json'))
except FileNotFoundError: place = {}
rng = random.Random(5); order = sorted(G, key=lambda k: min(x['seg'] for x in G[k])); rng.shuffle(order); parts = dict(dev=[], test=[], train=[]); video = {}
for k in order:
    segs = {x['seg'] for x in G[k]}; old = [place[s] for s in segs if s in place]
    take = G[k][:]; rng.shuffle(take); take = take[:a.cap]
    p = collections.Counter(old).most_common(1)[0][0] if old else 'dev' if len(parts['dev']) < a.dev else 'test' if len(parts['test']) < a.test else 'train'
    parts[p] += take if p != 'train' else G[k]
    for s in segs: place[s] = p
json.dump(place, open(f'{D}/meta/place.json', 'w'))
for p, x in parts.items():
    x.sort(key=lambda s: (s['seg'], s['k0'])); open(f'{D}/meta/{p}.jsonl', 'w').writelines(json.dumps(s) + '\n' for s in x)
    print(p, len(x), 'sentences', len({s['spk'] for s in x}), 'speakers', len({s['id'] for s in x}), 'videos', sum(len(s['ref'].split()) for s in x), 'words')
